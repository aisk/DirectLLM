# Qwen4: ds4 and strata cross-checked against llama.cpp

> **Status (2026-12-11):** The two gaps noted here are closed. The MTP row ("not used by DirectLLM yet") now drafts tokens: `GpuMtpHead`/`CpuMtpHead` with `MtpSpeculator`, and `--speculative auto` speculates on Qwen4 by default. The ds4 fusions that the GPU section calls missing now exist: the fused mixer `hc_pre.hlsl` + `hc_mixf.hlsl`, and the MoE combine fused with the hyper-connection combine (`moe_combine.hlsl` `HC`). `GpuBackend.FuseHyperConnections` turns them off. The cross-check tables are still accurate.

Read-only references used while adding Qwen4 to DirectLLM (see [qwen4-llamacpp.md](qwen4-llamacpp.md) for the
llama.cpp side). `ds4.c:N` is a line of `ds4\ds4.c`; its CPU reference for Qwen4 is `ds4.c:70536-71066`. "llama.cpp"
is `src\models\qwen4exp.cpp` and `src\llama-memory-hybrid-idx.cpp`.

## Agreement

The math is the same in ds4 and llama.cpp, and DirectLLM follows both.

| Part | ds4 | Same as llama.cpp | Notes |
|---|---|---|---|
| Hyper-connections | `qwen4_ref_hc_mix` :70618, `hc_combine` :70648 | yes | Per-stream RMSNorm (gamma already 1+w), `lo = silu(down·xn / hc)`, `gate = up·lo`, `mixed = mean_s(sigmoid(gate)·xn)`, `inject = 2·sigmoid(inject·xn / hc)`; llama.cpp scales the merged `down_inject` once (qwen4exp.cpp:384-389). The head is a mixer without inject, then `output`, with no output_norm. |
| Gated DeltaNet | :70737 | yes | Qwen3.5's, with the output gate `sigmoid(z)` instead of `silu(z)`. V-head j reads k-head `j % Hk`. |
| QSA selection | `qwen4_ref_select` :70804, boundary :1082 | yes | Pools of 4 from position 0. The pooled key is `rope(rmsnorm(mean of raw keys)·k_norm)` at the pool's first position. The score is `Σ_h relu(q·k)`, the top 512 visible pools are kept, plus the `(pos+1) % 4` newest cells. It is dense up to position 2050 and sparse from 2051 = (512+1)·4−1. |
| PLE (n-gram embedding) | `qwen4_ple_step` :70657, `qwen4_ref_ple` :70679, metadata :7409-7441 | yes | uint64 `XOR_j(ctx[j]·mult[j]) % vocab[h] + offset[h]`, cut at EOS 248044, missing predecessors read as EOS. Gate `sigmoid(sign(s)·sqrt(max(|s|,1e-6)))`. Conv K=4 with dilation 3 and silu. `R += gated + conv`, on layer 1 before its attention mixer. |
| MTP | `qwen4_ref_mtp` :71022 | yes (qwen4exp.cpp:642-685) | Not used by DirectLLM yet. |
| Template | :46121-46177, ds4_server.c:3683-3771 | yes | First turn `<|im_start|>system\nReasoning effort is set to {effort}.`, then compact `<think>{r}</think>{a}` kept in every turn, a native `tool` role, and the prompt `<|im_start|>assistant\n<think>`, plus `</think>` when thinking is off. |

## Differences, none of which change results

- **QSA score scale.** ds4 does not divide by sqrt(128). The scale is monotonic, so top-k is the same.
- **QSA tail.** llama.cpp counts `(p - pos_min + 1) % 4` (llama-memory-hybrid-idx.cpp ~979), while ds4 counts from position 0. They agree for a sequence that starts at 0, which is the only case DirectLLM has.
- **QSA ties.** ds4 keeps the lower pool index: strict `>` on the CPU, and an exact radix select on the GPU (`ds4_qwen4_index.cuh:22-70`). llama.cpp's `ggml_top_k` leaves the order of ties to the implementation, and ties are common because many relu scores are 0. DirectLLM keeps the lower index, as ds4 does.
- **Sampling defaults (ds4 :75756-75790).**
  - Thinking: T 1.0, top_p 0.95, top_k 20.
  - Non-thinking: T 0.7, top_p 0.8, top_k 20, presence 1.5.
  - The CLI adds no default system prompt.
  - DirectLLM keeps its Qwen3 defaults; a request can set these values.
- **Batch split (llama.cpp #33751).** In llama.cpp the sparse selection depends on how the batch is split. ds4 forces one chunk shape for one-shot and session runs (`qwen4_prefill_chunk_resolve` :1099). It does not drop indexer queries across the sparse boundary (:1079-1093), and it found chunk 128 and chunk 2048 byte-identical for the trunk. DirectLLM selects per token, so the batch size does not change the result (`Qwen4ModelTests.BatchSplitDoesNotChangeTheLogits`). Parity runs use llama.cpp's micro-batch of 512 for both engines.

## The bartowski Q4_K_M file

Tensor names and merged layouts match what both expect:
- `hc_*_down_inject`: the first 256 rows are down, the last 4 are inject.
- `attn_qkv_gate` and `ssm_beta_alpha` are merged tensors; ds4 splits them with `qwen4_bind_pair` :8064.
- `ffn_gate_inp_shexp` is 1-D.

llama.cpp loads the file. ds4 refuses it for three reasons:
- Dense weights must be Q8_0, Q4_0, F16, BF16 or F32 (:5770). This file has Q4_K, Q5_K and Q6_K dense matrices.
- The n-gram table must be BF16 and be the last tensor of the file. Here it is Q5_0, `per_layer_token_embd` [128, 160003584], 14.08 GB.
- `ffn_gate_inp` must be F32. This one passes.

DirectLLM loads the file as it is.

## GPU kernels (phase 2)

DirectLLM's GPU path follows ds4's CUDA kernels; the mapping and the differences (fusions DirectLLM does not have yet) are in [qwen4-llamacpp.md section 8](qwen4-llamacpp.md#8-phase-2-the-gpu-path-2026-12-09). In short:
- Mixer: `hc_norm` `ds4_qwen4_cuda.cuh:1691`, `hc_lo` :1800, `hc_mix` :1752 (fused silu, up projection and mix), `hc_rows` :1805, `hc_combine` :1791, and `moe_reduce` :648 (MoE reduction fused with the combine).
- QSA: `block_key` :77 (pooled fp16 keys), `idx_score` :95, `idx_select` `ds4_qwen4_index.cuh:26-70` (exact radix select, ties to the lower pool), `idx_expand` :121, sparse `attention` :132.
- DeltaNet output gate `gdn_out` :1893; n-gram `ngram_gate` :1902 and `ngram_conv` :1928.
- The ROCm port (`rocm\ds4_rocm_qwen4.cuh`) has the same kernels.

## Lazy n-gram rows

ds4 reads the n-gram table lazily (:60069-60237; file open :2965-2994; `model_preload_ngrams` :2998):
- It unmaps the table and reads it through its own fd, with `FADV_RANDOM` / `F_NOCACHE`.
- It issues one 256-byte `pread` per BF16 row and keeps no row cache of its own.
- Batches of 256 rows or more are sorted, deduplicated and read by 16 threads.
- Prefill gathers rows every 8192 tokens, with a prefetch thread (`qwen4_ple_gather` :61613).
- `--ngrams-in-ram` reads the whole table in 16 MiB chunks; the result is bit-identical to the disk mode.

DirectLLM works the same way through its mmap:
- 16 rows per token (Q5_0, 88 bytes per row) are dequantized straight from the mapped pages (on the GPU path into a staging buffer the queue copies in).
- The table is never read whole, and the OS page cache keeps the hot rows.
- Nothing is pinned, so a 37 GB file runs in 32 GB of RAM.

## strata: GLM sparse prefill as prior art for QSA

Source: `strata\docs\glm53-prefill-handover.md` and `strata\apps\strata_glm53_attnbench.cpp`.

- **Same threshold.** GLM's k-pool indexer also has top_k 2048. Below it the selection is everything, so strata runs the dense path there and does not count measurements below 2048. DirectLLM does the same: dense attention below position 2051, and the parity and batch-split tests use 2560 to 3072 tokens.
- **How strata runs the sparse path.**
  - It is exact: rows run in parallel, the reduction order inside a row is fixed, and softmax runs on the host without FMA.
  - Rows whose selections overlap form groups, and each group expands the union of its selections once.
  - Group fragmentation was the bottleneck (126× more expansion at 8K than at 2.6K).
- **What applies to QSA.** QSA's K/V are not latent, so it has no expansion cost. Two things carry over to a GPU kernel: parallel rows with an order-preserving reduction, and gathering a page-level union.
