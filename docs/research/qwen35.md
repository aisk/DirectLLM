# Qwen3.5 (qwen35 / qwen35moe) research and DirectLLM design

> **Status (2026-12-11):** Both phases shipped, and both later targets run: Qwen3.5-9B and Qwen3.5-35B-A3B on the CPU and the GPU. Changed since the text: the blocks are bodies under a pre-norm wrapper. `CpuDeltaNetBlock` and `CpuGatedAttnBlock` became `CpuDeltaNetBody` and `CpuGatedAttention` (GPU: `GpuDeltaNetBody`, `GpuGatedAttention`), `GpuMoeBlock` became `GpuMoeBody`, and the template is `Qwen35ChatTemplate`. The MTP layer (sections 1-2: "not run") now drafts tokens for speculative decoding (`MtpSpeculator`, `GpuMtpHead`/`CpuMtpHead`). It is on by default when the head is on the GPU (`da630ac`). Image input through an mmproj also shipped (see vision.md).

GitHub issue #1. Sources: llama.cpp at `C:\Users\asaka\Source\llama.cpp` (commit b40e0def7): `src/models/qwen35.cpp`, `qwen35moe.cpp`, `delta-net-base.cpp`, `models.h` (`build_gdn_l2_norm`), `src/llama-model.cpp` (rope type), `src/llama-memory-recurrent.cpp`, `src/llama-context.cpp` (`rs_replay`), `src/unicode.cpp` (`unicode_regex_split_custom_qwen35`), `ggml/src/ggml-cpu/ops.cpp` (`ssm_conv`, `gated_delta_net`, rope), `ggml/src/ggml-cuda/gated-delta-net-mma.cu`, `ggml/src/ggml-vulkan/vulkan-shaders/gated_delta_net*.comp`, `conversion/qwen.py` (`Qwen3NextModel`, `_LinearAttentionVReorderBase`, `Qwen3_5TextModel`), `tools/server/server-context.cpp` (context checkpoints). The HF configs of Qwen/Qwen3.5-9B and Qwen3.5-35B-A3B. The GGUF read here is ggml-org/Qwen3.5-0.8B-GGUF `Qwen3.5-0.8B-Q8_0.gguf`.

## 1. Architecture

Qwen3.5 is Qwen3-Next's hybrid design at more sizes, dense and MoE: three Gated DeltaNet (linear attention) layers, then one gated full-attention layer, repeated. Every layer is pre-norm attention-or-DeltaNet, residual, pre-norm FFN (dense SwiGLU, or MoE with a gated shared expert), residual. One extra multi-token-prediction (MTP, "nextn") block follows the trunk; plain decoding ignores it.

```
x = embd(tok)
for each layer l:
    h = rms_norm(x) * attn_norm
    x += recurrent(l) ? gated_delta_net(h) : gated_attention(h)
    h = rms_norm(x) * post_attention_norm
    x += ffn(h)                      # dense SwiGLU, or MoE + sigmoid-gated shared expert
logits = output(rms_norm(x) * output_norm)   # output tied to token_embd in the small models
```

### Hyperparameters (GGUF keys `qwen35.*`)
| key | meaning | 0.8B | 9B | 35B-A3B (qwen35moe) |
|---|---|---|---|---|
| block_count | trunk + MTP layers | 25 (24 + 1) | 33 (32 + 1) | 41 (40 + 1) |
| nextn_predict_layers | MTP layers after the trunk | 1 | 1 | 1 |
| embedding_length | n_embd | 1024 | 4096 | 2048 |
| feed_forward_length | dense n_ff | 3584 | 12288 | (expert 512, shared 512) |
| attention.head_count / head_count_kv | full attention | 8 / 2 | 16 / 4 | 16 / 2 |
| attention.key_length = value_length | head dim | 256 | 256 | 256 |
| rope.dimension_count | rotated dims (partial_rotary_factor 0.25) | 64 | 64 | 64 |
| rope.dimension_sections | M-RoPE sections | [11, 11, 10, 0] | same | same |
| rope.freq_base | | 1e7 | 1e7 | 1e7 |
| attention.layer_norm_rms_epsilon | | 1e-6 | | |
| ssm.conv_kernel | conv1d taps | 4 | 4 | 4 |
| ssm.state_size | DeltaNet head dim (k and v) | 128 | 128 | 128 |
| ssm.group_count | q/k heads | 16 | 16 | 16 |
| ssm.time_step_rank | v heads | 16 | 32 | 32 |
| ssm.inner_size | v heads x head dim | 2048 | 4096 | 4096 |
| attention.recurrent_layers | bool per block (MTP false) | 3 of every 4 | | |
| full_attention_interval | fallback when the array is absent | 4 | 4 | 4 |
| expert_count / expert_used_count | | - | - | 256 / 8 |

Vocabulary 248320 (`tokenizer.ggml.pre = qwen35`), context 262144.

### Tensors of one layer (0.8B shapes, GGUF `{ne0, ne1}` = {in, out})
Gated DeltaNet layer:
| tensor | shape | notes |
|---|---|---|
| attn_norm | {1024} | |
| attn_qkv_gate | {1024, 8192} | q (2048) \| k (2048) \| v (2048) \| z (2048) rows; older GGUFs: attn_qkv {1024, 6144} + attn_gate {1024, 2048} |
| ssm_conv1d | {4, 6144} F32 | per channel 4 taps, oldest input first; no bias |
| ssm_beta_alpha | {1024, 32} | beta (16) \| alpha (16); older GGUFs: ssm_beta + ssm_alpha |
| ssm_dt.bias | {16} F32 | |
| ssm_a | {16} F32 | already -exp(A_log) |
| ssm_norm | {128} F32 | shared by all heads; stored as is (not +1) |
| ssm_out | {2048, 1024} | |
| post_attention_norm | {1024} | the FFN's pre-norm (converter adds 1 to Qwen's (1 + w) norms) |
| ffn_gate / ffn_up / ffn_down | {1024, 3584} / {1024, 3584} / {3584, 1024} | |

Full-attention layer: attn_q {1024, 4096} holds per head [q (256) | gate (256)]; attn_k, attn_v {1024, 512}; attn_q_norm, attn_k_norm {256}; attn_output {2048, 1024}.

The value heads are stored in tiled order: when v has more heads than q/k (9B, 35B: 32 vs 16), the converter permutes v-head-indexed rows/columns (qkv's v part, z, beta, alpha, A_log, dt_bias, the conv's v channels, ssm_out's input columns) so that value head h uses key head `h % n_k_heads` (ggml broadcasting) instead of HF's `h / (n_v / n_k)`. Engines reading the GGUF must use `h % n_k_heads`.

MTP block (`blk.24` in 0.8B): a full-attention layer plus `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`. Not run for normal decoding (llama.cpp loads it only for speculative MTP drafting).

### Gated DeltaNet layer (`build_layer_attn_linear`)
Per token, with `d = 128`, `Hk` key heads, `Hv` value heads:
1. `qkv | z = W_qkvz · h`; `beta | alpha = W_ba · h`.
2. Causal depthwise conv1d over the 6144 q|k|v channels with the last `kernel - 1 = 3` inputs as history (`ggml_ssm_conv`), then SiLU.
3. q, k per head: L2 norm as `rms_norm(x, eps/d) / sqrt(d)` = `x / sqrt(sum x^2 + eps)` (`build_gdn_l2_norm`).
4. `beta = sigmoid(b)`, `g = softplus(alpha + dt_bias) * ssm_a` (a negative log-decay; ggml softplus is `x > 20 ? x : log1p(exp(x))`).
5. The gated delta rule per value head (state `S` [d x d], key index i, value index j):
   ```
   S      *= exp(g_t)
   delta   = beta_t (v_t - S^T k_t)
   S      += k_t delta^T
   o_t     = S^T q_t / sqrt(d)
   ```
6. Gated RMSNorm per head: `rms_norm(o) * ssm_norm * silu(z)`, then `ssm_out`.

State per layer and sequence: conv `(kernel - 1) x channels` fp32 (3 x 6144 = 72 KiB) and delta `Hv x d x d` fp32 (0.8B: 1 MiB; 9B/35B: 2 MiB). Constant in the context length.

### Chunked form (prefill on a GPU)
For a chunk of C tokens from state S0, with `A_t = exp(g_1 + ... + g_t)` inside the chunk (A_t / A_s <= 1 for s < t, so no overflow):
```
(I + L) Delta = diag(beta) (V - diag(A) K S0),   L[t,s] = beta_t (A_t/A_s) (k_t . k_s) for s < t (strictly lower)
o_t  = scale (A_t S0^T q_t + sum_{s<=t} (A_t/A_s) (k_s . q_t) delta_s)
S_C  = A_C S0 + sum_s (A_C/A_s) k_s delta_s^T
```
`(I + L)^-1 diag(beta)` does not depend on S0 (the WY / UT form of the FLA kernels), so a chunk is: the C x C Gram matrices `K K^T` and `Q K^T` with the decay mask, one triangular solve (forward substitution or a blocked inverse), and C x d by d x d matrix products for the S0 terms and the state update. `DeltaNetReference.Chunked` (in the tests) implements it in double precision, and `DeltaNetKernelTests.ChunkedMatchesSequential` checks it against the recurrence across chunk boundaries (1e-9).

### Gated full-attention layer (`build_layer_attn`)
Qwen3 attention with: Q projection twice as wide ([q | gate] per head); q_norm / k_norm per head; RoPE on the first 64 of 256 dims; `attn * sigmoid(gate)` before `attn_output`. RoPE type is IMROPE (interleaved M-RoPE, sections [11, 11, 10, 0]); for text llama.cpp sets the positions to `[p, p, p, 0]`, and with n_dims = 64 every one of the 32 rotated pairs falls in a t/h/w sector (sector 30 → t, 31 → h), so text RoPE is plain NEOX over the first 64 dims with theta_scale = base^(-2/64). Scale 1/sqrt(256).

### MoE variant (qwen35moe)
Same mixer layers; the FFN is softmax top-k routing over 256 experts (8 used, normalized weights, SwiGLU experts of 512) plus a shared expert (SwiGLU 512) scaled by `sigmoid(ffn_gate_inp_shexp · h)` (one scalar per token). Expert tensors as in qwen3moe (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, possibly a fused `ffn_gate_up_exps`).

### Tokenizer and chat template
- Pre-tokenizer `qwen35`: the qwen2 regex with combining marks in letter runs: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` and ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` (llama.cpp's hand-written `unicode_regex_split_custom_qwen35`). Same BPE otherwise; no BOS; EOS `<|im_end|>` (248046).
- Chat template: ChatML. Differences from Qwen3: message contents are trimmed; past assistant replies keep their reasoning only when they come after the last user message; the generation prompt is `<|im_start|>assistant\n<think>\n` when `enable_thinking` is true and `<think>\n\n</think>\n\n` otherwise (so thinking is off unless asked for). Tool calls use an XML-ish `<tool_call><function=...>` format (out of scope).

## 2. What llama.cpp does
- **Graph.** `llama_model_qwen35::graph` builds both layer kinds; `build_inp_mem_hybrid` gives a KV cache for the attention layers and a recurrent-state cache (`llama_memory_recurrent`) for the DeltaNet layers (`n_embd_r` = conv state, `n_embd_s` = delta state per sequence).
- **CPU op.** `ggml_compute_forward_gated_delta_net_f32` runs the recurrence token by token for prefill too (state transposed so rows are contiguous; one (head, sequence) per work item); there is no chunked CPU path. `ggml_ssm_conv` is the dot of the window with the taps, in float.
- **GPU ops.** CUDA has a recurrent kernel (`gated_delta_net.cu`) and a chunked tensor-core kernel (`gated-delta-net-mma.cu`: chunks with a lower-triangular inverse, bf16 hi/lo splits to keep fp32 accuracy). Vulkan has a recurrent kernel (`gated_delta_net.comp`: one workgroup per (head, column group), lanes per column) and cooperative-matrix chunked ones (`gated_delta_net_cm*.comp`, chunk 16).
- **Rollback.** A recurrent state cannot drop tokens. `llama_memory_recurrent::seq_rm` refuses a partial removal except a small rollback within the last ubatch: `rs_replay` (QWEN35 and a few others, with `n_rs_seq > 0`, for speculative decoding) keeps the committed state plus the inputs of the last short ubatch and replays the kept ones. For prompt reuse, the server keeps **context checkpoints** (`--ctx-checkpoints`, default 32 per slot, at least 8192 tokens apart): full copies of the recurrent state taken at the start of the last user message and 4 and 4 + n_ubatch tokens before the end of each prompt (the last tokens are processed as separate batches to create them). A new prompt resumes from the last checkpoint inside the common prefix, else re-processes the prompt.
- **MTP.** Loaded only with `load_mtp`; a separate `LLM_GRAPH_TYPE_DECODER_MTP` graph drafts tokens.

## 3. DirectLLM design

### Phase 1 (implemented): CPU path, dense qwen35
- **Config** (`Model/Qwen35Config.cs`, hook in `ModelConfig`). `LinearAttentionConfig` holds conv kernel, head dim, key/value heads and the recurrent-layer flags; `ModelConfig.LayerCount` excludes the MTP layers (`block_count - nextn_predict_layers`); partial RoPE is accepted for hybrid models; `FfnNormName` is `post_attention_norm.weight`.
- **Blocks** (`Cpu/Qwen35Blocks.cs`). The seam stays "attention block + FFN block": a DeltaNet layer's attention block is `CpuDeltaNetBlock`, a full-attention layer's is `CpuGatedAttnBlock`; the FFN is the existing `CpuFfnBlock`. Both fused (`attn_qkv_gate`, `ssm_beta_alpha`) and separate tensor layouts load. Kernels in `Cpu/DeltaNet.cs`: conv1d + SiLU vectorized over channels (taps transposed at load), L2 norm, and the recurrence with one pass per state row for decay + k projection and one for the rank-1 update + q projection (AVX2/FMA), one value head per work item. Activations of the matmuls are quantized like Qwen3's (Q8 for Q8_0/K-quant weights).
- **Recurrent state** (`Cpu/DeltaNetState.cs`). The DeltaNet block's `CreateKvLayer` returns a `DeltaNetStateLayer`, so a session's `KvCache` holds KV for attention layers and conv + delta state for DeltaNet layers with no new plumbing. The block checks that the batch starts at the state's position and advances it.
- **Truncate / rewind.** `IKvLayer.RestorableLength(length)` (default: `length`) is the one new seam method. A state layer can return to its position, to 0, and to its checkpoints (at most 4, the newest kept), which the block takes after every multi-token batch (decode steps take none; a snapshot is a 1-2 MiB memcpy per layer). `KvCache.Truncate` settles on the longest length every layer can restore, so `Session.Sync` may reuse fewer tokens than the common prefix and re-evaluates from there. `Session.Sync` on a recurrent model runs the last 4 prompt tokens as their own batch, so a checkpoint sits just before the generation prompt's think block: the next chat turn re-renders the previous reply without it and resumes there (the llama.cpp server's "4 tokens before the end" checkpoint). A forward pass that fails part-way (cancellation) may have advanced some DeltaNet layers past the cache length; `Session` then truncates to the cache length, which rolls those layers back to the last chunk's checkpoint.
- **Tokenizer and template.** The `qwen35` pre-tokenizer is the qwen2 matcher with a combining-mark flag (`UnicodeFlags.Mark`, regenerated from llama.cpp's tables). `ChatTemplateKind.Qwen35` renders the Qwen3.5 template (trimmed contents, `<think>\n` generation prompt with thinking on); the engine picks it by architecture (or by the template text); the server passes it through.
- **GPU.** Phase 1 forced the CPU for hybrid models; phase 2 (below) removed that.

Quant types: the test model is ggml-org Q8_0 (all matrices Q8_0, embedding Q8_0 and tied to the output; norms, conv, dt, A in F32). Every CPU type DirectLLM supports works for the matrices; the conv taps, ssm_a, ssm_dt and the norms must be F32 (as all converters write them).

### Phase 2: GPU (implemented; the design notes below are the plan it started from)
- **Kernels** (`Gpu/GpuKernels.Qwen35.cs`, `Gpu/Shaders/gdn_*.hlsl`, `gated_qk_norm_rope.hlsl`, `sigmoid_gate.hlsl`, `shexp_scale.hlsl`): `gdn_conv` (one thread per channel, sequential over the batch, 3-row history in VRAM), `gdn_prep` (L2 norm of q/k in place, gates), `gdn_recurrent` (one group of 128 threads per (value head, column slice), LANES = 4 lanes per state column, the state slice in registers for the whole batch: decode and prefill use the same kernel), `gdn_norm_gate` (gated RMSNorm), `gated_qk_norm_rope` (q from [q | gate], q/k norm, NEOX RoPE over the first 64 dims, fp16 KV store), `sigmoid_gate`. Attention itself is the existing kernel / DirectML MHA with head dim 256. Q5_K matvec and GEMM were added (Qwen3.5-9B Q4_K_M has Q5_K `attn_qkv` / `ssm_out`).
- **Prefill is sequential-in-batch, not chunked.** Profile of a 2140-token 0.8B prefill (4580 tok/s): `gdn_recurrent` 38 ms and `gdn_conv` 9 ms of ~360 ms GPU time; the matmuls dominate. A chunked kernel would save at most ~6% on 0.8B and less on 9B (more weight bytes per layer), so it was not written; `DeltaNetReference.Chunked` stays the reference if it becomes worth it.
- **State in VRAM** (`GpuDeltaNetStateLayer`): conv history + state in one buffer per layer and session; checkpoints (at most 4) are separate VRAM buffers copied on the GPU after multi-token batches; `Truncate` copies a checkpoint back or zeroes. Same semantics as the CPU layer (rewind to 0 / to checkpoints, rollback after a cancelled prefill); device loss resets sessions and rebuilds the model as for Qwen3.
- **Planner.** `ModelInventory.SessionBytes(layer, ctx)` gives KV bytes for full-attention layers and `(conv + state) x 5` for DeltaNet layers; `PlacementSolver` sums it per GPU layer. `dllm plan`, `-ngl` and `--hog` work; the CPU suffix uses the phase 1 blocks. Prefill streaming (`GpuLayerStream`) is disabled for hybrid models (stream bytes 0): the CPU layers prefill on the CPU.
- **qwen35moe.** `CpuSharedExpertBlock` / `GpuSharedExpertBlock` wrap the existing `CpuMoeBlock` / `GpuMoeBlock` (every expert mode, cache, arena) and add the shared expert: SwiGLU on the normed input, gated by `sigmoid(ffn_gate_inp_shexp . x)` (on the GPU, `shexp_scale` scales the SwiGLU output, so the down projection comes out gated and accumulates into the hidden state after the routed experts). The MoE norm hooks read `ModelConfig.FfnNormName`.

**Decode (recurrent step) kernel**, `gdn_step.hlsl`: state in VRAM as [Hv x d x d] fp32 with row j = S[:, j]. One thread group per (value head, slice of 32 rows) fills the GPU (16-32 heads x 4 slices on 60 CUs); within a group, 4 lanes per row each own 32 of its 128 floats (read once into registers, written once), q and k broadcast from LDS: decay, partial dots with k reduced across the 4 lanes (wave intrinsics), delta_j, the rank-1 update, partial dots with q reduced the same way. Per token it reads and writes the state once (1 MiB x 18 layers = 36 MiB of traffic per token for 0.8B, 2 x 48 MiB for 9B: ~0.2 ms at 500 GB/s, small against the weights). The conv step (3-row history + 4 taps per channel) and the L2 norms, gates (softplus, sigmoid) and the gated RMSNorm are small elementwise kernels, or one fused prologue / epilogue kernel each. The projections reuse the existing matvec kernels (`attn_qkv_gate` and `ssm_beta_alpha` share the normed input; `ssm_out` with the fused residual add).

**Prefill (chunked) kernel**, `gdn_chunk.hlsl`: per (head, chunk of 64 tokens), sequential over chunks within a head:
1. Gram `K K^T` and `Q K^T` (64 x 64 each, d = 128) with the decay mask `exp(gamma_t - gamma_s)`; 2. forward substitution for `(I + L)^-1 diag(beta)` (64 x 64, in LDS); 3. `U = T (V - diag(A) K S0)` and the outputs `A Q S0 + (QK^T ⊙ mask) U`; 4. state update `A_C S0 + (K ⊙ decay)^T U`. The S0 products are 64 x 128 x 128 GEMMs per chunk; fp32 on RDNA2 (no matrix cores to use), so the win over the recurrent kernel is turning 64 serial rank-1 updates into GEMMs with the state read once per chunk instead of per token. The recurrent kernel is the fallback for short batches and the reference for the chunked one (`DeltaNetReference` gives both on the CPU for the kernel tests).

**Full-attention layers** reuse `GpuAttnBlock`'s kernels with three changes: a wider Q projection with [q | gate] per head (a strided q view or a split in `qk_norm_rope.hlsl`), partial RoPE (rotate the first `rope_dims`, pass the rest; `qk_norm_rope` takes the rotated count as a constant), head dim 256 in `attn.hlsl` (today's kernels assume HD as a define: 256 needs its own compile and LDS budget), and a `sigmoid(gate) *` epilogue before `attn_output` (fused into a small kernel or the matvec's input). DirectML attention works unchanged (head dim 256 is supported by MHA1).

**State placement and VRAM.** The recurrent state lives on the device of its layer, like KV (`IKvLayer` created by the block): a GPU DeltaNet block creates a VRAM state layer with checkpoints as VRAM copies (copy-queue or a copy kernel, 1-2 MiB each) or host copies (download on checkpoint: 36-48 MiB per checkpoint set, acceptable after a prefill, never during decode). The planner adds per session: KV bytes only for the full-attention layers (a quarter of the layers: Qwen3.5-9B at 32K context = 8 layers x 4 heads x 256 x 2 x 2 B x 32K = 1 GiB instead of 4 GiB for 32 layers) plus `(state + conv) x (1 + checkpoints)` per DeltaNet layer (9B: 24 x 2.07 MiB x 5 = 250 MiB). `ModelInventory` needs per-layer bytes for both layer kinds (DeltaNet: qkv_gate + beta_alpha + out + conv + small vectors; attention: q (2x), k, v, o, norms) and a decode cost per layer (the state traffic above).

**GPU prefix / CPU suffix** works as for Qwen3: the hidden state crosses once; each layer's state lives on its device. The prefill stream (`GpuLayerStream`) would need streamed DeltaNet blocks (weights streamed like attention's; the state uploaded and downloaded around the batch, 1-2 MiB per layer) — after the resident path works.

**MoE (qwen35moe).** The routed experts are qwen3moe's (softmax top-k, normalized weights), so `MoeRouting`, `MoePlan`, `GpuMoeBlock`, the expert cache, the arena and the planner's expert modes apply as they are. New: the shared expert (a dense SwiGLU of 512 run for every token, scaled by `sigmoid(w · h)`, one scalar per token), which fits the combine kernel as one more always-selected "expert" with a sigmoid weight, or a dense FFN block added to the MoE block's output; and the possibly fused `ffn_gate_up_exps` tensor (the slot layout already fuses gate|up when the types match). The later target Qwen3.5-35B-A3B Q4_K_M is 20.5 GiB (vs 17.3 GiB for Qwen3-30B-A3B): with 40 layers of 256 experts, the same cache / CPU-expert / arena tiers as Qwen3-30B-A3B.

### Later targets
- Qwen3.5-9B Q4_K_M (unsloth, 5.29 GiB): 24 DeltaNet layers with 32 value heads over 16 key heads (exercises the `h % Hk` mapping), 8 attention layers with 16 / 4 heads.
- Qwen3.5-35B-A3B Q4_K_M (unsloth, 20.5 GiB): qwen35moe, phase 2.

## 4. Phase 1 results
Machine as in design.md (Ryzen 7 5700X, 8 threads), Qwen3.5-0.8B Q8_0 (ggml-org).
- **Parity** (`dllm parity`, llama-perplexity `--kl-divergence-base`, 2 chunks of 256): top-1 98.03%, KL mean 7.8e-4, median 1.6e-4, max 9.4e-3, mean |dlogp| 0.065. Qwen3-0.6B Q8_0 on the same corpus: top-1 99.2%, KL mean 2.4e-3, median 3.5e-4. The test (`Qwen35ModelTests.TeacherForcedLogits`) keeps Qwen3's KL thresholds and asks 97% top-1 (5 of 254 positions are near-ties).
- **Tokenizer**: the llama-tokenize corpus (`Data/tokenizer_qwen35.json`, including Devanagari, Thai and combining-mark cases) matches exactly.
- **Speed** (CPU, 8 threads, measured while another agent benchmarked on the same machine, so noisy): 772-token prompt 122-140 tok/s, decode 18-26 tok/s; llama-bench at the same time pp474 172 ± 57, tg128 19 ± 7. Decode is dominated by the 248K x 1024 Q8_0 tied output head (258 MiB per token), not by the recurrence (37 MFLOP per token over 18 layers).

## 5. Phase 2 results
Machine as in design.md (Ryzen 7 5700X, 8 threads; RX 6800 16 GB), llama.cpp CPU build as the reference.

**Parity** (`dllm parity` against llama-perplexity `--kl-divergence-base`, chunks of 256 tokens):

| Model | Path | Top-1 | KL mean | KL median |
|---|---|---|---|---|
| 0.8B Q8_0 (254 pos.) | CPU | 98.03% | 7.8e-4 | 1.6e-4 |
| | GPU, all layers | 98.03% | 1.22e-3 | 2.0e-4 |
| | GPU 14 layers + CPU | 97.24% | 1.39e-3 | 2.4e-4 |
| 9B Q4_K_M (127 pos.) | CPU | 95.28% | 3.8e-3 | 1.0e-4 |
| | GPU, all layers | 95.28% | 5.1e-3 | 1.9e-4 |
| | GPU 18 layers + CPU | 95.28% | 5.8e-3 | — |
| 35B-A3B Q4_K_M (127 pos.) | CPU | 97.64% | 5.1e-3 | 3.4e-4 |
| | GPU (experts on CPU, the planner default before the Q5_K expert kernels) | 96.85% | 4.2e-3 | 2.4e-4 |
| | GPU 20 layers + CPU | 97.64% | 3.7e-3 | 2.8e-4 |

The 9B's top-1 is 95.28% on the CPU path too (6 near-ties among 127 positions), so its GPU test asks 94% instead of Qwen3-8B's 97%; the KL medians stay under Qwen3's 1e-3 bound everywhere.

**Speed** (1115-token raw prompt, batch 512, 128 decoded tokens, greedy; medians of 3 runs alternating the configurations; llama-bench pp512 / tg128, 8 threads):

| Model | Configuration | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| 0.8B Q8_0 | GPU, 24/24 layers | 4889 | 290 |
| | GPU, `--hog 13.8` (9/24 layers) | 314 | 42 |
| | CPU | 219 | 33 |
| | llama.cpp CPU | 251 | 34 |
| 9B Q4_K_M | GPU, 32/32 layers | 674 | 68 |
| | GPU, `--hog 11` (25/32 layers) | 9.2 | 5.4 |
| | CPU | 1.9 | 1.4 |
| | llama.cpp CPU | 52 | 5.9 |

The 9B CPU rows are limited by the scalar Q5_K CPU dot product (`VecDot.Q5_KScalar`; the 9B's `attn_qkv` and `ssm_out` are Q5_K), which is the CPU-kernel work's area; the partial-offload row inherits it for its CPU suffix. Qwen3.5-35B-A3B on the GPU with the experts on the CPU from a cold RAM arena: about 2 tok/s on the first request, as for Qwen3-30B-A3B (the experts tiers are unchanged).

**Review fixes** (`reviews/qwen35-cpu-decode-review.md`). The planner put 35B-A3B's experts on the CPU although 11 GiB of VRAM were free: its down experts are Q5_K and the expert kernels covered Q8_0/Q4_K/Q6_K only, so `ExpertGpuSupported` was false (and `--experts cache` silently fell back). `matvec_expert` / `gemm_expert` now take Q5_K (the dense `mv_q5_k` row code and the GEMM's Q5_K loads work on paged slots as they are). With a 444-token prompt and 512 tokens: before, 7.7 prefill / 4.8 decode (experts on the CPU, cold arena); now the default is a VRAM cache of 6060 slots (est. 71 tok/s, 98% hits), 13.8 / 38-41 from a cold arena, 117-152 / 31-42 with the mmap the planner now picks (warm page cache; the decode spread is the machine, shared with other agents). `--experts cpu`: 13.2 / 5.2.
