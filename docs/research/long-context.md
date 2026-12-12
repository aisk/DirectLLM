# Long context: status and plan (2026-12-10)

> **Status (2026-12-12):** `--ctx N` (default 4096, silently clamped) is gone. `--context auto|max|N` (`-c`, `CliOptions.Ctx`) replaced it, with auto as the default: since 2026-12-12 the largest context up to the trained length, at most 128K, that costs no GPU layer and with the context full keeps 75% of the decode estimate at 4K (section 5.8; before, at most 32K within 10% at half full). Done (section 5): `dllm dev ctxbench`, the needle tests (`LongContextTests`), the Qwen4 DirectML reservation capped at the dense range (`DmlKeyCapacity`), attention in the cost model, GQA-grouped decode and prefill attention (`attn_group.hlsl`), and DirectML attention only for shapes that kernel does not cover (LC-0.1-0.3, LC-1.1-1.4, LC-2.1, LC-2.2). Still open: chunked DeltaNet prefill (LC-2.3), the rest of phase 3 (q8 KV, Qwen4 tiered KV, a prefill stream for hybrid models; on-demand KV is done, section 5.9) and all of phase 4 (session save and restore, a disk prefix cache, YaRN and context shift). Sections 1-4 predate this work.

The question: how well does long context work today, per model family, and what should be done to make it good?

This is static analysis. Other agents were using the GPU, so nothing was run except `dllm inspect` (GGUF headers) and `dllm plan` (no model load). Every speed figure is either a measurement already in the docs (cited) or an extrapolation from one, and is marked as such. The benchmarks that would replace the extrapolations are work items in the plan.

Sources: `docs/design.md`, `docs/history.md`, `docs/reviews/dml-evaluation.md`, `docs/reviews/options-review.md`, `docs/research/qwen35.md`, `docs/research/qwen4-llamacpp.md`, `docs/research/qwen4-models.md`; the code under `src/DirectLLM` (`Model/KvCache.cs`, `Gpu/GpuBlocks.cs`, `Gpu/GpuQsaKvLayer.cs`, `Gpu/GpuKernels.cs`, `Gpu/Shaders/attn.hlsl`, `Runtime/Planning/PlacementSolver.cs`, `Runtime/ModelBuilder.cs`); llama.cpp and ds4 checkouts next to the repository.

## Summary
- **Second pass, measured (section 5):** `dllm dev ctxbench` gives the prefill/decode matrix per model and context. Grouped decode attention (LC-2.1) doubles Qwen3 decode at 32K (8B 21.5 → 42.0, 30B-A3B 18.6 → 44.4 tok/s) and Qwen3.5-35B-A3B's at 64K (+61%). The decode estimate has its attention term and `--context auto` now stops at 8K on dense Qwen3. Qwen4's decode is flat past 2K up to its expert hit rate. A needle is found at 16K and 32K, and DirectML's fp16 attention stays within 2e-3 of the own kernel at 40K keys.
- **It works, up to the GGUF's context, and it is untested past 8K.** `--ctx` (default 4096) is clamped to `context_length` without a message. The longest tested contexts are 8K (Qwen3, GPU vs CPU prefill), 4K (llama.cpp parity) and 3K (Qwen4, QSA engaged). The longest measured runs are 8K (Qwen3-8B) and 11K (Qwen4).
- **KV is fp16, allocated in full when the session is created, on the device of its layer.** Qwen3 costs 96-144 KiB per token. Qwen3.5 and Qwen4 cost 12-32 KiB per token, 5-7x less, because only one layer in four keeps KV.
- **On Qwen3, decode slows down linearly with the context and the planner does not know it.** Qwen3-8B measured 67 → 45 tok/s from 1K to 8K. The fit gives about 21 tok/s at 32K. `dllm plan` prints 75.0 tok/s at every context.
- **Long prefill is quadratic.** Qwen3-8B at 32K is estimated at about 7.5 minutes on the own kernel and 3-4 minutes with DirectML attention. Qwen4 stays near-linear thanks to QSA (328-364 tok/s measured at 11K).
- **Three defects found by reading:**
  1. The DirectML attention reservation of a Qwen4 plan is sized for the whole context, although DirectML only runs in the dense range (up to 2050 keys). At 32K that is 344 MiB, about 117 expert slots, for nothing (LC-1.1).
  2. The decode estimate has no attention term, so `--context auto` as decided (10% decode rule) is vacuous on dense models (LC-1.2).
  3. Dense decode attention uses one thread group per query head, so every K/V row is read once per head of its GQA group: 4x on Qwen3-8B, 8x on Qwen3-30B, Qwen3.5 and Qwen4. The batched sparse kernel already shares the rows (`attn_sparse_group.hlsl`, 0.8 → 4.3 TFLOPS). The dense paths do not (LC-2.1).
- **Top work items:** a long-context benchmark matrix and correctness tests first; then the three fixes above; then an own tiled prefill attention kernel, q8 KV, on-demand KV and a disk prefix cache.

## 1. Current support per model family

### 1.1 What the GGUF allows and what DirectLLM allows
`dllm inspect` on the test models (`d:\downloads`):

| Model | Arch | `context_length` | Layers (with KV) | Heads q / kv x dim | RoPE |
|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | `qwen3` | 40,960 | 28 (28) | 16 / 8 x 128 | full, base 1e6 |
| Qwen3-8B Q4_K_M | `qwen3` | 40,960 | 36 (36) | 32 / 8 x 128 | full, base 1e6 |
| Qwen3-30B-A3B Q4_K_M | `qwen3moe` | 40,960 | 48 (48) | 32 / 4 x 128 | full, base 1e6 |
| Qwen3.5-0.8B Q8_0 | `qwen35` | 262,144 | 24 (6) | 8 / 2 x 256 | 64 of 256 dims, base 1e7 |
| Qwen3.5-9B Q4_K_M | `qwen35` | 262,144 | 32 (8) | 16 / 4 x 256 | same |
| Qwen3.5-35B-A3B Q4_K_M | `qwen35moe` | 262,144 | 40 (10) | 16 / 2 x 256 | same |
| Qwen4-35B-A3B Q4_K_M | `qwen4exp` | 1,048,576 | 40 (10, QSA) | 16 / 2 x 256 | same |

What the engine does with it:
- `--ctx N`, default 4096 (`EngineOptions.ContextSize`). `ModelBuilder` clamps it to `[16, context_length]` silently (`ModelBuilder.cs:101`). `--context auto|max|N` is decided (`options-review.md` section 7) and not implemented.
- Qwen3's 40,960 is 32,768 trained positions plus 8,192 of output. Nothing beyond the GGUF value is reachable: there is no RoPE scaling (no `rope.scaling.*` key is read, no YaRN).
- A prompt longer than the context throws `ContextOverflowException`. Generation that fills the context stops with finish reason `length`. There is no context shift.
- `Session.Sync` reuses the longest common prefix of the cached tokens. The server has one session, so a second conversation evicts the first.
- A session allocates every layer's KV at full capacity when it is created (`KvCache` → `IAttentionBlock.CreateKvLayer(capacity)`). A 40K context costs its VRAM even for a 200-token chat.

### 1.2 KV layout and bytes per token
All families store K and V as fp16, one K buffer and one V buffer per layer, `[capacity x n_kv_head x head_dim]` each (`GpuKvLayer`, `CpuKvLayer`). Slot i holds position i. Rotated K is stored (RoPE is applied before the store), with round-to-nearest-even.

Per layer and token: `KvDim x 4` bytes, where `KvDim = n_kv_head x head_dim`.

| Model | KV per layer-token | KV per token | Constant state | KV + state at 4K | 32K | 131K | max |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 4 KiB | 112 KiB | - | 448 MiB | 3584 MiB | - | 4480 MiB (40,960) |
| Qwen3-8B | 4 KiB | 144 KiB | - | 576 MiB | 4608 MiB | - | 5760 MiB |
| Qwen3-30B-A3B | 2 KiB | 96 KiB | - | 384 MiB | 3072 MiB | - | 3840 MiB |
| Qwen3.5-0.8B | 2 KiB | 12 KiB | 96 MiB | 144 MiB | 480 MiB | 1632 MiB | 3168 MiB (262,144) |
| Qwen3.5-9B | 4 KiB | 32 KiB | 252 MiB | 380 MiB | 1276 MiB | 4348 MiB | 8444 MiB |
| Qwen3.5-35B-A3B | 2 KiB | 20 KiB | 315 MiB | 395 MiB | 955 MiB | 2875 MiB | 5435 MiB |
| Qwen4-35B-A3B | 2368 B | 23.1 KiB | 315 MiB | 408 MiB | 1055 MiB | 3275 MiB | 6235 MiB at 262K; 23.4 GiB at 1M |

- The Qwen3 rows and the Qwen3.5-0.8B row are `dllm plan` output from today. The Qwen4 32K figure is too. The others are computed with the same formulas and checked against partial plans (the per-layer figures match).
- **Constant state** is the Gated DeltaNet state: conv history plus delta state, fp32, about 1.07 MiB (0.8B) or 2.1 MiB (9B, 35B) per layer, times 5 (the live state and 4 checkpoints, `GpuDeltaNetStateLayer`). It does not grow with the context. `dllm plan` prints it inside the "KV" figure.
- **Qwen4** adds the QSA indexer keys next to K/V (`GpuQsaKvLayer`): raw keys 128 dims fp16 (256 B per token) and pooled keys (one per 4 tokens, 64 B per token). That is 16% on top of K/V.
- **Per 1K tokens of context:** Qwen3-8B 141 MiB, Qwen3-30B 94 MiB, Qwen3.5-35B 19.5 MiB, Qwen4-35B 22.6 MiB. The hybrid 35B models hold a token for a fifth of what Qwen3-30B pays.

Context-sized scratch is small: the RoPE table and the QSA score buffers take the plan's scratch from 84 to 102 MiB (8B, 4K → 40K) and from 178 to 240 MiB (Qwen4, 4K → 131K).

### 1.3 Where KV lives
- **Each layer's KV is on the device that runs the layer** (`IKvLayer`). GPU layers keep it in VRAM, CPU layers in host RAM (`NativeBuffer`, fp16 too). So "KV in RAM for CPU layers" already exists. Placement is static: no KV moves between devices during a session.
- **Prefill stream** (Qwen3 dense, partial offload): the KV of a streamed CPU layer stays in host RAM. Each streamed batch copies the prefix `[0, pos0)` into one VRAM KV buffer of the context size (55 MiB reserved at 4K and 167 MiB at 32K for 8B). At 32K positions that copy is about 128 MiB per layer and batch.
- **One buffer per K and per V.** The largest single buffer is 1 GiB (Qwen4 at 1M) or 512 MiB (Qwen3.5-9B at 262K). Both are under the 4 GiB limit of a raw buffer view. Windows places buffers whole, and buffers of 1.5 GiB and more were demoted to system memory when other programs held VRAM (`design.md`, expert pages). KV buffers stay below that size today.
- **VRAM budget check.** A KV cache that cannot be allocated when a session is created releases expert-cache pages one at a time and retries (`Transformer.CreateKvCache`).
- Not verified here: whether the plan's RAM figure counts the KV of CPU layers (LC-0.4).

### 1.4 How the planner trades KV against the expert cache
KV is reserved first, for `Sessions` sessions at the full context. The expert cache gets what is left. So context is paid in expert slots:

| Qwen3-30B-A3B (slot 2988 KiB) | 4096 | 16384 | 32768 | 40960 |
|---|---|---|---|---|
| KV | 384 MiB | 1536 MiB | 3072 MiB | 3840 MiB |
| Expert slots | 4138 | 3685 | 3259 | 2995 |
| Est. decode hit rate | 99% | 98% | 97% | 96% |
| Est. decode | 72.8 tok/s | 68.3 | 63.1 | 59.5 |
| DirectML attention | 256 rows, 150 MiB | 128 rows, 304 MiB | off (334 MiB short) | off (417 MiB short) |

`dllm plan` today, 13.9 GiB usable (another process held about 2 GiB). `options-review.md` has the idle-machine pair: 4047 slots / 72.0 tok/s at 4096 against 3172 slots / 61.9 tok/s at 32768.

- On Qwen3-30B, 1K tokens of context cost 32 expert slots.
- On Qwen4 (slot 3016 KiB), 1K tokens cost 7.7 slots. The one clean Qwen4 plan of today (32K, 13.1 GiB usable): 2878 slots, hit rate 89%, KV 1055 MiB, DirectML attention 344 MiB, est. 43.9 tok/s. The default at 4096 on an idle machine is 3490 slots (`design.md`).
- Dense models pay nothing while the KV fits: Qwen3-8B at 40,960 plans 36/36 layers with 12.0 GiB of 13.9 in use (weights 4602, KV 5760, DirectML 1508 MiB).
- **The estimate ignores attention.** The cost model is weights / bandwidth + kernels + syncs. It has no term for the KV read by decode attention, so the estimate of a dense model is the same at every context (75.0 tok/s for 8B from 4K to 40K), and a MoE model's only moves through its slots. Section 2.1 shows the real curve.
- **Defect: Qwen4's DirectML reservation.** `PlacementSolver.DmlAttentionReserve` and `HardwareInfo.WithDmlAttention` size the temporary for `KeyBucket(contextSize)`. A QSA layer only runs dense attention below position 2051 (`GpuQsaIndexer`: `pos0 + n - 1 < SparseFrom`), so its largest DirectML pass has about 2.5K keys. At 32K the plan reserves 344 MiB (128 rows) where about 40 MiB would do. At 131K the plan says "needs 810 MiB at the smallest row cap" and turns DirectML attention off, although the dense range would fit in a few dozen MiB.

### 1.5 What is tested
| Test | Length |
|---|---|
| llama.cpp parity, Qwen3-8B, own and DirectML attention | `-c 4096` |
| Qwen3 prefill, GPU vs CPU (slow) | 8K |
| Qwen4 tiny-wide, GPU vs CPU, QSA engaged | 2560 |
| Qwen4-35B against llama.cpp, QSA engaged | 3072 |
| Measured runs | 8B to 8K; Qwen4 to 11K |

Nothing checks correctness or speed at 16K or beyond, on any family. DirectML's coarser key buckets (1024 past 8K, 2048 past 16K) and its fp16 arithmetic have never run at those lengths under a test.

## 2. Behaviour as the context grows

### 2.1 Decode
**Kernel.** `attn.hlsl` with `attn_combine.hlsl`: flash-decoding split-K. In decode the key range is cut into chunks of 128 slots, one thread group per (query head, chunk), online softmax per group, then a merge. So split-K for long KV is already there. Work is O(context) per token and layer.

**Measured, Qwen3-8B, all on the GPU** (`dml-evaluation.md`, decode after prompts of 1016 / 1980 / 3966 / 7888 tokens): 67 / 63 / 55 / 45 tok/s, against 73-74 tok/s on a short prompt.

**Fit.** `t = 13.5 ms + 1.06 ms x (context / 1K)` reproduces all five points within 2 tok/s. That is 29 µs per layer per 1K keys.

**Why it is that slow.** At 8K the kernel reads 1.15 GiB of KV per token in 8.7 ms: 130 GB/s, against 450-500 GB/s for the matvec kernels. One group per query head means each K/V row is read by all 4 heads of its GQA group. Counting those repeats, the kernel is already at the card's bandwidth. This is a hypothesis from the numbers (the Infinity Cache may absorb part of the repeats); LC-0.3 checks it.

**Extrapolation** (same coefficient per layer; the q dimension is 4096 for every model here):

| Model | Base | 8K | 16K | 32K | 131K | 262K | Basis |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 74 | 45 (measured) | 32 | 21 | - | - | fit above |
| Qwen3-30B-A3B | 70 | 39 | 27 | 17 | - | - | 48 layers x 29 µs; measured anchor: 39-41 at 4K on a shared machine, so this may be optimistic |
| Qwen3.5-35B-A3B | 46 | 42 | 38 | 32 | 17 | 10 | 10 layers x 29 µs |
| Qwen4-35B-A3B | 50-52 | 40 at 11K (measured) | flat | flat | flat | flat, +0.4 ms per token | below |

- **Qwen3.5:** 10 attention layers instead of 40-48, so the slope is a quarter of Qwen3's. Still linear: 262K would decode at about 10 tok/s.
- **Qwen4:** past position 2050 each token reads at most 2051 K/V rows per QSA layer, whatever the context. By the coefficient above that is about 0.6 ms per token in total. The part that grows is pool scoring: one 256-byte pooled key per 4 tokens, so 16 MiB per layer at 262K and 64 MiB at 1M. That is about 0.4 ms and 1.6 ms per token at VRAM bandwidth, plus a radix select over 65K or 262K pools.
- **Qwen4's measured drop is not explained by that.** 50-52 → 40 tok/s at 11K is 5-6 ms per token, ten times the K/V bytes. Candidates: the extra dispatches of the sparse path per QSA layer (query, score, select, sparse attention, combine), and the expert cache's state after a long prefill (the measurement decoded 64 tokens). LC-0.3 profiles it. If the cost is constant, Qwen4 decodes at about 40 tok/s from 2K to 1M.

**CPU layers.** A CPU layer reads its KV at host bandwidth (34 GB/s calibrated). For Qwen3-8B at 32K that is 128 MiB, about 3.8 ms, per CPU layer and token. A partial offload therefore degrades faster with context than the GPU figures above. Unmeasured.

### 2.2 Prefill
**Own kernel.** The same split-K kernel, with a batch sliced so a pass stays under 2^25 query-key pairs (TDR and desktop smoothness). It runs at about 0.8 TFLOPS in long prefill. At 8K it costs 42 ms per layer per 256-token chunk, more than the layer's GEMMs.

**DirectML MultiheadAttention** (`--dml-attention auto`, the default): about 2 TFLOPS, computing the whole masked rectangle. Thresholds: at least 64 query rows and 1536 keys; key buckets of 512 from 2048 (1024 past 8K, 2048 past 16K); row cap 256, stepping down to 128 and 64 when VRAM is short; off when the reservation would cost a layer, the head, resident experts, or more than 2% of a cache's decode estimate.

**The reservation grows with the context:** rows x context. 8B: 158 MiB at 4K, 608 MiB at 16K, 1208 MiB at 32K, 1508 MiB at 40K. Qwen3.5-0.8B at 262K: 2853 MiB, more than three times the model's weights. Qwen3-30B loses DirectML attention from 32K, and every polluted plan of today (partial offloads) ran without it.

**Measured, Qwen3-8B, prompt tok/s** (`dml-evaluation.md`): own 505 / 440 / 335 / 227 at 1K / 2K / 4K / 8K; DirectML 505 / 488 / 478 / 382 (later run: 401 / 335 at 8K).

**Fit.** `time(N) = N / 520 + a x N²` with `a = 3.6e-7 s` (own) and `1.0-1.5e-7 s` (DirectML). It gives 208 tok/s (own) and 320-400 (DirectML) at 8K, matching the measurements.

**Extrapolation** (whole-prompt time and average tok/s):

| Model, prompt | Own kernel | DirectML | An own kernel at 8 TFLOPS |
|---|---|---|---|
| Qwen3-8B, 16K | 128 s, 128 tok/s | 58-72 s, 230-280 | 42 s, 390 |
| Qwen3-8B, 32K | 450 s, 73 tok/s | 170-225 s, 145-195 | 106 s, 310 |
| Qwen3-30B-A3B, 32K (base 220 tok/s, 48 layers) | 660 s, 49 tok/s | 290-360 s (not planned today: the reservation does not fit) | 200 s |
| Qwen3.5-35B-A3B, 32K (base 135 tok/s, 10 layers) | 350 s, 94 tok/s | 280 s, 117 | 255 s |
| Qwen3.5-35B-A3B, 131K | 45 min, 49 tok/s | 26 min (needs a 0.8-2.9 GiB temporary) | 19 min |
| Qwen3.5-35B-A3B, 262K | 2.4 h | 72 min | 45 min |
| Qwen4-35B-A3B, 131K | about 6-7 min, near-linear | not used past 2050 keys | - |

- **Qwen4** measured 328-364 tok/s on 4.4K-11K prompts, with sparse attention at 0.68 s of a 10.8K prompt (4.3 TFLOPS). Long prefill is bound by expert uploads (`moe.resolve`), not by attention. Pool scoring is the only quadratic term: about 1280 x N² flops, 5 s at 131K, 22 s at 262K, 6 minutes at 1M (on a 50-minute prompt).
- **Qwen3.5** has the long trained context but dense attention, so it is the family where the prefill kernel matters most.

**Other prefill limits:**
- **Qwen3.5 and Qwen4 have no chunked prefill kernel.** The DeltaNet recurrence runs sequentially within a batch (about 10% of prefill GPU time on 0.8B).
- **Qwen3.5 and Qwen4 have no prefill stream.** In a partial offload their CPU layers prefill on the CPU (a Qwen3-8B layer is about 1 ms per token there). A long prompt on a small card is CPU-bound.
- **Recurrent state cannot drop tokens.** A hybrid session returns only to 0, its position, or one of 4 checkpoints. An edit early in a long conversation re-evaluates from the checkpoint before it, possibly from 0.
- **Qwen4 at 11K:** the n-gram rows cost 2.2 s on a cold page cache, 28 ms warm (`history.md`).

## 3. Candidate optimizations
Gains marked "est." come from the fits above. Every one of them is to be re-measured with the matrix of LC-0.1.

### 3.1 GQA-grouped decode attention
- **What:** one group per (KV head, chunk) instead of per (query head, chunk): stage each K/V row once in groupshared memory as fp16 and score it for the 4 or 8 query heads of its group. `attn_sparse_group.hlsl` does this for sparse batches. Port it to the contiguous range and to decode.
- **Gain (est.):** up to 4x (Qwen3-8B) or 8x (30B, Qwen3.5) fewer KV bytes per token. If the bandwidth hypothesis holds, 8B at 32K goes from about 21 to 40 tok/s and Qwen3.5-35B at 131K from 17 to 35.
- **Cost:** one kernel and its variants (HD 128 / 256), about the size of the sparse grouped kernel. Decode has few groups, so chunking must keep the GPU busy (the present kernel uses 128-key chunks for that reason).
- **Risk:** low. The summation order changes, so parity tolerances apply, not bitwise equality. Short contexts are latency-bound (24-39 µs per layer) and must not regress.

### 3.2 Own tiled prefill attention
- **What:** the dense causal version of the grouped kernel for batches: K/V tiles staged once per KV head, Q tiles in registers, causal tiles skipped. Already listed under "Next" in `design.md`.
- **Gain (est.):** the sparse grouped kernel reaches 4.3 TFLOPS against DirectML's 2 and the own dense kernel's 0.8. At 4-8 TFLOPS: 2-4x over DirectML on the attention part, 8B at 32K from 73 (own) or 145-195 (DirectML) to about 300 tok/s.
- **It also removes:** the VRAM reservation (1.2 GiB for 8B at 32K, 2.9 GiB for Qwen3.5 at 262K), the shape buckets and their first-use cost, the zeroing of padded keys, the fp16 rounding of Q and the output, and the cases where the plan drops DirectML (30B from 32K, every partial offload). It is the precondition for quantized KV (3.3).
- **Cost:** the largest kernel item here. DirectML attention stays as a fallback and as the baseline to beat.
- **Risk:** medium. Shader codegen is fragile on this card (`history.md`), and the kernel must win at every (rows, keys) point of the `dmlsweep` table before it replaces DirectML.

### 3.3 KV quantization (llama.cpp `-ctk` / `-ctv`)
- **What:** store K and V as int8 with one scale per (token, KV head) row, written by the store kernels, read by the attention kernels. This is simpler than GGUF's Q8_0 blocks of 32 and costs 8.1 bits per value instead of 16. llama.cpp offers `f16`, `q8_0`, `q4_0` and others for each of K and V (`common/arg.cpp`, `--cache-type-k`, `--cache-type-v`).
- **Gain:** KV VRAM halves. Qwen3-8B at 40K: 5760 → about 2900 MiB. Qwen3-30B at 32K: 3072 → 1550 MiB, which is 510 expert slots and room for prefill attention scratch. Qwen4 at 262K: 5920 → 3000 MiB, about 930 slots. If decode attention is bandwidth-bound, its time halves as well, on top of 3.1.
- **q4:** a quarter of the bytes, with a visible quality cost in llama.cpp user reports, K being more sensitive than V. Only worth a look as "V q4, K q8" after q8 is in and measured.
- **Cost:** variants of `qk_norm_rope`, the gated and QSA stores, the attention kernels, the CPU attention, the prefill stream's KV copy, and the planner's KV formula. One flag: `--kv-type f16|q8`.
- **Conflict with DirectML attention:** MHA reads fp16 tensors. An int8 KV would need a Dequantize into a temporary, which DirectML does at about 24 GB/s. So q8 KV needs 3.2 first, or DirectML attention is off when it is on.
- **Risk:** medium. Parity against llama.cpp is defined with an fp16 cache, so the gate is a KL increase against the engine's own fp16 KV (and a needle test), plus one comparison against llama.cpp with `-ctk q8_0 -ctv q8_0`.

### 3.4 On-demand (paged) KV
> **Done (2026-12-12, section 5.9)** with a third mechanism: whole buffers reallocated in 4096-position steps, the rows copied on the GPU, VRAM taken from the expert cache's pages through the memory governor.

- **What:** allocate KV as the conversation grows instead of at session creation. Two mechanisms to evaluate:
  - reserved (tiled) buffers: one virtual buffer per K and V, physical tiles mapped from a heap pool as positions are written. The kernels bind the same buffer, so no shader changes.
  - pages bound as separate buffers, like the expert cache's page table. This needs kernel changes.
- **Gain:** `--context` stops costing VRAM up front. The context can default to the model's maximum, and the expert cache keeps the VRAM until the conversation needs it: at 4K of use, a 262K Qwen3.5-35B session holds 395 MiB instead of 5.4 GiB. The governor already drops expert pages (`GpuExpertCache.DropPage`) and can trade them for KV tiles at step boundaries.
- **Cost:** medium to high: the allocator, the governor rule, the planner (plan for a typical fill, state the worst case), and device-loss and truncate paths.
- **Risk:** reserved buffers under DirectML bindings and under Windows' demotion are unknown; a spike decides between the two mechanisms. Growth during decode must not stall a token.

### 3.5 Tiered KV for Qwen4 (VRAM hot, RAM cold)
- **What:** QSA reads at most 2051 K/V rows per token and layer. So K/V past a hot window can live in host RAM, with only the pooled indexer keys (64 B per token and layer) kept in VRAM for scoring, and selected cold rows uploaded on demand into a row cache. The raw indexer keys (256 B per token, read only to rebuild pools after a truncate) can go to host RAM at once.
- **Gain:** this is what makes the 1M context reachable on a 16 GB card: K/V at 1M is 20 GiB, the pooled keys 640 MiB. Moving the raw keys alone saves 10% of Qwen4's KV VRAM.
- **Cost:** high. A selected-row cache with a GPU-side map (the expert cache's design applied to KV rows), uploads of up to 4 MiB per layer and token when nothing hits, and prefill handling.
- **Risk:** high; selection locality is unknown. Measure the reuse of selected pools between consecutive tokens first (LC-0.3 can log it).

### 3.6 Prefill for partial offloads of hybrid models
- **What:** the two known limits: a chunked DeltaNet prefill kernel (the chunk-parallel form of the delta rule), and the prefill stream for Qwen3.5 and Qwen4 (or prefill-only VRAM use for their CPU layers).
- **Gain:** the DeltaNet part is about 10% of prefill GPU time on 0.8B. The stream is the large one for small cards: Qwen3-8B at `--hog 12` went from 51 to 411 prefill tok/s with it.
- **Cost:** medium (kernel) and high (stream for bodies and wrappers, recurrent state readback).
- **Risk:** medium; the recurrence order changes results slightly, so parity gates apply.

### 3.7 RoPE scaling (YaRN) for Qwen3 beyond 32K
- **What:** the Qwen3 model cards give 32,768 native and 131,072 with YaRN for the larger models, with the llama.cpp flags `--rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768` (to be re-checked against the card when this is picked up). llama.cpp's `rope_yarn` (`ggml-cpu/ops.cpp`) interpolates each frequency between the extrapolated and the scaled angle with a ramp over the dimensions, and multiplies cos/sin by `1 + 0.1 ln(scale)`.
- **Cost:** low. RoPE cos/sin already come from a CPU-built table, so it is a table change plus the flags and reading `rope.scaling.*`.
- **Gain:** small on this hardware. Qwen3-8B at 131K needs 18.4 GiB of fp16 KV and would decode at about 6 tok/s with today's kernel. Static YaRN also changes short-context behaviour, so it must be opt-in.
- **Verdict:** last. Qwen3.5 and Qwen4 are the long-context models (262K and 1M native, a fifth of the KV per token).

### 3.8 Prefix caching: session snapshots and a disk cache (ds4)
- **ds4** (`ds4_kvstore.h`, `docs/SERVER.md`): `--kv-disk-dir` with a space budget (default 4096 MB). A file is named by the SHA-1 of the rendered byte prefix and holds the tokens and the model state. The server tries the live token prefix first, then compatible prefixes on disk, then prefills the suffix. Files are written when a slot goes cold, at intervals while a conversation continues, on eviction and on shutdown. Eviction weighs hits with a 6-hour half-life. Token-boundary trim and align options avoid saving fragile boundaries.
- **Why it fits DirectLLM:** the server has one session, so an agent that alternates between two conversations prefills each one again on every switch. And a hybrid model cannot rewind (4 checkpoints), so an edit in a long conversation can cost a full prefill.
- **Payload** is KV per token (section 1.2) plus one copy of the recurrent state:

  | Model | 32K-token snapshot | Read at 562 MB/s (SATA) | Prefill it replaces (est.) |
  |---|---|---|---|
  | Qwen3-8B | 4.6 GiB | 8 s | 3-7.5 min |
  | Qwen3.5-35B-A3B | 700 MiB | 1.3 s | 5-6 min |
  | Qwen4-35B-A3B | 800 MiB | 1.5 s | 1.5 min |

- **Steps:** (1) `Session.Save` / `Restore` (KV rows `[0, length)`, recurrent state, QSA keys, tokens; VRAM readback at about 14 GB/s); (2) parking sessions in host RAM so the server keeps N conversations; (3) the disk store with ds4's naming and budget.
- **Cost:** medium for each step. **Risk:** low for correctness (a restored state is bitwise the saved one). Files hold prompt text, so the directory is private data. With q8 KV (3.3) the files halve.

### 3.9 Sliding window and sparse options
- **Context shift for Qwen3** (keep the system prompt, drop the oldest turns, continue): RoPE is relative, so the kept K rows can be re-rotated by the shift with one small kernel, as llama.cpp's K-shift does. The kept V and K contents were computed with the dropped tokens in view, so the result is an approximation, the same one llama.cpp makes. Useful for the server's `length` case. Low cost, opt-in.
- **Hybrid models cannot shift:** the DeltaNet state cannot forget tokens, and QSA pools are fixed groups of 4 positions. Their answer is the larger native context.
- **Sparse attention for dense models** (a QSA-style top-k over Qwen3 or Qwen3.5 keys, or a window with attention sinks): it changes the model's output with no reference to judge it against. Not recommended.

### 3.10 `--context auto`
- **Decided rule:** the largest context whose estimated decode stays within 10% of the estimate at 4096, never below 4096, capped at the trained length.
- **Problems found:**
  - The estimate has no attention term (1.4), so on dense models the rule always returns the maximum, and on MoE models it only sees the slots.
  - The DirectML reservation grows with the context (2.2) and is taken "from what is left", so a larger context silently costs prefill speed.
  - KV is allocated up front, so the choice is a real VRAM cost at load.
- **Proposal:**
  - v1 (with LC-1.2): keep the rule, with the estimate taken at a stated fill (decode at 50% of the context) and printed for 0%, 50% and 100%. Print the effective context and what it cost ("context 32768: KV 3072 MiB = 990 expert slots").
  - v2 (with 3.4): `auto` is the model's maximum, allocated on demand; the rule moves to run time (the governor trades expert pages for KV tiles).

### 3.11 Planner modelling of decode and prefill cost against context
- **What:** add `attention layers x (c0 + c1 x keys)` to the decode estimate, with `c1` measured by `dllm calibrate` (one decode pass at 4K keys) and the CPU's coefficient for CPU layers. Add a prefill estimate for a full-context prompt (GEMM rate + the quadratic attention term of the chosen kernel).
- **Gain:** honest numbers in `dllm plan`; a working `--context auto`; a DirectML reservation rule that can weigh minutes of prefill against a percent of decode (today's 2% rule turns DirectML attention off on Qwen3-30B at 32K, where it would save an estimated 5 minutes per full prompt for about 110 slots).
- **Cost:** low. **Risk:** low; the estimate tolerance tests need new expectations.

### 3.12 Long-context correctness tests
- **Self-consistency at length:** own kernel vs DirectML vs CPU, chunk by chunk (`PairedEval`, which avoids holding the logits), at 16K and 32K on Qwen3-0.6B and 8B, and at 32K and 131K on Qwen3.5-0.8B.
- **DirectML's fp16 arithmetic is the specific concern.** With 32K keys a uniform attention weight is 3e-5, below fp16's smallest normal number (6.1e-5), and a sum accumulated in fp16 stops absorbing terms below 2^-11 of its value. Parity at 4K is unchanged (95.19% against 95.24% top-1), but nothing shows what MHA does at 16K-262K keys. This test decides whether DirectML attention needs a key cap.
- **llama.cpp parity at 32K:** `llama-perplexity -c 32768 --kl-divergence-base` on Qwen3-0.6B (cheap on the CPU) and once on 8B. A 32K chunk scores 16K positions, about 5 GB of base file at Qwen3's vocabulary, so compare a slice or keep the file out of the repository.
- **Needle in a haystack:** a fact ("the code for X is 73914") planted at 5 / 25 / 50 / 75 / 95% depth of the long corpus, greedy decode, contexts 4K / 16K / 32K (all), 131K (hybrids). Report the pass rate per (model, context, depth, mode). It is the only test that exercises what QSA's top-512 selection and the DeltaNet layers are for, and it is the acceptance test for q8 KV and for any new attention kernel.
- **Rewind at length:** truncate and edit at 16K on a hybrid model (checkpoint behaviour), and a session restore once 3.8 exists.

## 4. Phased plan
Items are sized for one agent each. "Gate" is what must hold before the item counts as done.

### Phase 0: measure (no behaviour change)
| Id | Item | Output / gate |
|---|---|---|
| LC-0.1 | **Benchmark matrix.** Hidden `dllm dev ctxbench`: one ascending pass per model that prefills to each fill point, records per-chunk prefill time (so the quadratic term shows), decodes 64 tokens there, and continues. Fill points 1K, 2K, 4K, 8K, 16K, 32K, and 64K, 131K, 262K for the hybrids. Modes: DirectML attention auto and off. Columns: prefill tok/s per chunk and average, decode tok/s, `DLLM_PROFILE` shares (attention, GEMM, `moe.resolve`, QSA), VRAM, expert hits. Models: Qwen3-8B, Qwen3-30B-A3B, Qwen3.5-9B, Qwen3.5-35B-A3B, Qwen4-35B-A3B | `docs/reviews/long-context-bench.md` with the model x context x prefill/decode table, replacing the extrapolations of section 2. Needs an idle GPU; a full run is about an hour |
| LC-0.2 | **Correctness at length** (3.12): `PairedEval` own vs DirectML vs CPU at 16K and 32K; llama.cpp parity on 0.6B at 32K; the needle harness as slow tests | The tests exist and pass, or the failing mode is documented with numbers |
| LC-0.3 | **Two profiles.** (a) 8B decode attention at 8K: bytes read against time, to confirm the GQA duplication. (b) Qwen4 decode at 11K and 32K: where the 5-6 ms go, and how many selected pools repeat between consecutive tokens | A paragraph each in the bench document; go / no-go input for LC-2.1 and LC-3.3 |
| LC-0.4 | **Plan audit at long context:** `dllm plan` for the seven models at 4K / 32K / max on an idle machine, checked against section 1.2; confirm the RAM figure counts CPU-layer KV | The table of 1.4 completed for every model |

### Phase 1: cheap fixes
| Id | Item | Gate |
|---|---|---|
| LC-1.1 | **Cap the DirectML reservation at the dense range for QSA models** (`DmlAttentionReserve`, `WithDmlAttention`, the `KeyCapacity` passed in `ModelBuilder`): keys = min(context, `SparseFrom` rounded to its bucket) | Qwen4 plans at 32K and 131K keep DirectML attention with a reservation under 64 MiB; the freed VRAM shows as expert slots |
| LC-1.2 | **Attention in the cost model** (3.11): calibrated coefficient, decode estimate at 0 / 50 / 100% fill, a prefill estimate for a full prompt, both printed by `dllm plan` | Estimates within 15% of LC-0.1 at 8K and 32K |
| LC-1.3 | **`--context auto|max|N`** (options-review item 6) on the new estimate; print the effective context and its cost; no silent clamp | Plan diffs on the seven test models reviewed |
| LC-1.4 | **DirectML reservation rule at long context:** weigh estimated prefill time saved against decode lost (like the prefill-stream rule), and cap the keys DirectML is used for when LC-0.2 finds an fp16 limit | Qwen3-30B at 32K plans DirectML attention, or the plan states why not with both numbers |

### Phase 2: kernels
| Id | Item | Gate |
|---|---|---|
| LC-2.1 | **GQA-grouped decode attention** (3.1) | At least 2x less attention time per token at 8K and 32K on 8B and 30B; no regression at short context; parity unchanged |
| LC-2.2 | **Own tiled prefill attention** (3.2) | Faster than DirectML at every point of the `dmlsweep` table from 1K keys; then DirectML attention becomes the fallback and its reservation is no longer planned by default |
| LC-2.3 | **Chunked DeltaNet prefill kernel** (3.6) | Prefill parity; the recurrence share of prefill GPU time halves |

### Phase 3: memory
| Id | Item | Gate |
|---|---|---|
| LC-3.1 | **q8 KV** (3.3), `--kv-type f16|q8`, own kernels only (after LC-2.2) | KL against the fp16-KV run below the own-vs-DirectML level; needle pass rate unchanged; KV bytes halve in `dllm plan` |
| LC-3.2 | **On-demand KV** (3.4): a spike on reserved buffers first, then the allocator and the governor rule; `--context auto` v2 | A 262K session of Qwen3.5-35B starts with under 500 MiB of KV and reaches 32K without a stall over one token time |
| LC-3.3 | **Qwen4 tiered KV** (3.5): raw indexer keys to host RAM first; the cold K/V tier only if LC-0.3 shows selection locality | Qwen4 at 262K keeps at least 3000 expert slots; a design note for 1M |
| LC-3.4 | **Prefill stream for hybrid models** (3.6) | Partial-offload prefill of Qwen3.5-9B at 8K several times faster than the CPU layers |

### Phase 4: sessions
| Id | Item | Gate |
|---|---|---|
| LC-4.1 | **Session save / restore** and RAM parking of N server conversations (3.8) | A restored session continues bitwise like the original; switching conversations costs a copy, not a prefill |
| LC-4.2 | **Disk prefix cache** with ds4's naming, budget and eviction | A restarted server resumes a 32K conversation of Qwen3.5-35B in seconds |
| LC-4.3 | **Optional, Qwen3 only:** context shift (K re-rotation) and YaRN (3.7, 3.9), both opt-in | Parity against llama.cpp with the same flags |

Order of value on the dev machine: LC-0.1 and LC-0.2 (without them every number in this document is a fit), LC-1.1 (a few lines, frees slots today), LC-1.2 with LC-1.3, LC-2.1, LC-2.2, LC-4.1, LC-3.1, LC-3.2.

## 5. Results (2026-12-10, second pass)
LC-0.1 (the matrix), LC-0.2 (the needle and DirectML tests), LC-0.3 (b: Qwen4 decode), LC-1.2 with LC-1.3 (the attention term and `--context auto` on it) and LC-2.1 (grouped decode attention) are done. RX 6800, Ryzen 7 5700X, 32 GB; one model loaded at a time.

### 5.1 The benchmark: `dllm dev ctxbench`
`dllm dev ctxbench -m model --text docs` fills one session with this repository's `docs/*.md` (real prose and tables, 217K tokens with Qwen3's tokenizer), prefills up to each fill point, decodes 64 or 128 tokens greedily there and continues from the session's tokens. It prints per point the prefilled segment's tok/s, the average from 0 and the decode tok/s (with the decode expert hit rate). The context is the last point plus room for the decoded tokens; the planner chooses everything else, as `dllm run` would. One run per model and binary; the A/B pairs were built the same way (Release, copied side by side) and alternated.

Caveats: another agent's tests used the GPU and CPU at times during these runs. One 30B pair was thrown out for that (8K decode at 4.7 tok/s); the 30B numbers below are two alternated pairs with 128 decoded tokens, which agreed within 4%. The first prefill of a MoE model after boot reads the experts from the SSD (Qwen3-30B 1K: 39 tok/s cold, 288 warm), so the first fill point is not comparable across runs.

### 5.2 The matrix
Prefill: average tok/s from 0 to the point. Decode: tok/s at the point. "Before" is master fbb4628; "after" adds the grouped decode attention (5.4), which changes no other path.

| Model | | 1K | 4K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|---|---|
| Qwen3-8B (dense, 36 KV layers) | prefill before / after | 490 / 677 | 536 / 586 | 467 / 488 | 341 / 348 | 218 / 219 | - (40K trained) |
| | decode before / after | 70.2 / 75.2 | 57.6 / 70.8 | 46.9 / 64.8 | 33.8 / 53.0 | 21.5 / 42.0 | - |
| Qwen3-30B-A3B (MoE, 48 KV layers) | prefill before / after | - | 248 / 400 | 176 / 388 | 107 / 322 | 59 / 224 | - |
| | decode before / after | - | 46.6 / 58.6 | 39.6 / 57.0 | 29.5 / 58.6 | 18.6 / 44.4 | - |
| Qwen3.5-35B-A3B (hybrid, 10 KV layers) | prefill before / after | 290 / 296 | 394 / 407 | 403 / 410 | 375 / 378 | 312 / 314 | 233 / 233 |
| | decode before / after | 50.0 / 50.8 | 49.7 / 53.2 | 45.0 / 50.6 | 43.4 / 53.4 | 34.0 / 46.3 | 25.8 / 41.5 |
| Qwen4-35B-A3B (hybrid, 10 QSA layers) | prefill before / after | 256 / 268 | 342 / 347 | 368 / 371 | 381 / 382 | 382 / 381 | 373 / 373 |
| | decode before / after | 39.7 / 40.2 | 42.8 / 45.5 | 40.1 / 43.5 | 44.8 / 47.3 | 37.4 / 39.5 | 39.0 / 38.9 |

- **Qwen3-8B** reproduces the fit of section 2.1 (21.5 tok/s at 32K, the fit said 21). Prefill at 8K-32K runs on DirectML attention in both columns; at 1K (below its 1536-key threshold) the own kernel prefills 38% faster with the grouped kernel. With `--debug dml-attention=off` the grouped own kernel prefills as fast as DirectML or faster (32K: 228 against 219 average), so at these lengths the DirectML reservation no longer buys anything on 8B (a follow-up for LC-1.4/LC-2.2).
- **Qwen3-30B-A3B** plans no DirectML attention at a 33K context (its reservation would cost expert slots), so its long prefill ran on the own kernel: the grouped kernel lifts the 32K average from 59 to 224 tok/s. Decode with grouped attention stays near 58 tok/s up to 16K (the experts dominate) and drops to 44 at 32K.
- **Qwen3.5-35B-A3B** keeps KV in 10 of its 40 layers, so its decode falls more slowly than Qwen3's, but it falls: 50 → 26 tok/s from 1K to 64K, the per-head kernel reading each KV row for 8 query heads. With grouped attention it holds 50-53 tok/s to 16K and 41.5 at 64K. Its prefill (DirectML attention from 1536 keys) is unchanged. The first run after loading another model reads the experts its decode misses from the SSD (decode 3-12% slower at every point, prefill 31 tok/s at 1K); "before" is a warm run, taken after an "after" run.
- **Qwen4-35B-A3B** prefills at 370-380 tok/s from 8K to 64K and decodes at 37-47 tok/s at every length: QSA caps the attention at 2051 selected rows. The grouped kernel changes its decode little (+0-6%; the sparse layers already read a bounded set). Its decode follows the expert hit rate of the point, not the context (5.3).

### 5.3 Qwen4 decode past 2K (LC-0.3 b)
Decode by fill point, Qwen4-35B-A3B, two warm runs (master / grouped attention), with the decode expert hit rate:

| | 1K | 2K | 4K | 8K | 11K | 16K | 32K | 64K |
|---|---|---|---|---|---|---|---|---|
| decode tok/s | 39.7 / 40.2 | 47.4 / 48.9 | 42.8 / 45.5 | 40.1 / 43.5 | 43.5 / 43.5 | 44.8 / 47.3 | 37.4 / 39.5 | 39.0 / 38.9 |
| expert hits | 84% | 92% | 89% | 83-88% | 86-88% | 90% | 82% | 82% |

The drop is not the attention. With `--debug profile=all` at 2K and 11K (64 decoded tokens each) the attention-side kernels (`attention.sparse`, `qsa_query`, `qsa_score`, `qsa_select`, `qsa_store`) take 0.66 and 0.76 ms per token for all 10 QSA layers, and 1.0 ms at 32K (`qsa_select` grows with the pooled keys): 0.1 ms per token from 2K to 11K. The expert misses grow instead: CPU expert calls 1005 → 1487 per 64 tokens, `moe.cpu-experts` +0.9 ms and the GPU's wait on the route +1.6 ms per token. Decode tracks the hit rate across the whole matrix (16K, at 90%, decodes faster than 4K and 8K), and the hit rate depends on what the text at that point routes to, not on its length. The 52 → 40 tok/s seen before (52 at 2K of chat, 40 after an 11K prompt) is the same effect: the long prompt's experts take the cache slots that the short chat's decode had to itself. So past 2K Qwen4's decode is flat, as QSA promises, up to the expert cache's hit rate; that is a matter for the expert cache, not for the attention.

### 5.4 GQA-grouped decode attention (LC-2.1)
`attn_group.hlsl` (the former `attn_sparse_group.hlsl` with a dense causal key range next to `SPARSE`) now runs every attention of a shape it covers: head dim 128 or 256 and 4 or 8 query heads per KV head, which is every test model except Qwen3-0.6B (2 per KV head). One thread group per (KV head, chunk, token) stages each K/V row once in groupshared memory for the whole GQA group. Decode cuts the key range so a token has about 256 groups in flight (one 32-key tile per chunk at short context, up to 512 keys per chunk); batches chunk as before. Qwen4's sparse decode uses it too.

Kernel, cold KV (`GpuBench attndecode`, ms per layer per token; 512 MiB of KV rotated so the Infinity Cache does not hold it):

| Shape | 1K | 4K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|---|
| Qwen3-8B (32/8 x 128) per head / grouped | 0.040 / 0.018 | 0.137 / 0.053 | 0.248 / 0.094 | 0.477 / 0.171 | 0.942 / 0.326 | 1.915 / 0.62 |
| Qwen3-30B-A3B (32/4 x 128) | 0.032 / 0.015 | 0.126 / 0.042 | 0.227 / 0.062 | 0.430 / 0.108 | 0.840 / 0.197 | 1.659 / 0.379 |
| Qwen3.5/Qwen4-35B-A3B (16/2 x 256) | 0.050 / 0.018 | 0.226 / 0.066 | 0.346 / 0.087 | 0.567 / 0.126 | 0.988 / 0.202 | 1.822 / 0.354 |

- The grouped kernel streams K/V at 340-410 GB/s from 16K on, against 405 GB/s for the calibrated matvec. The old kernel read each row once per query head; counting the repeats it was already near the card's bandwidth, which confirms the hypothesis of section 2.1 (LC-0.3 a). Short contexts gain too (2-3x at 1K), since a token's work is spread over more groups.
- Model gains (5.2): Qwen3-8B decode +38% at 8K, +57% at 16K, +95% at 32K (21.5 → 42.0 tok/s); Qwen3-30B-A3B +44% at 8K, +99% at 16K, +139% at 32K (18.6 → 44.4); Qwen3.5-35B-A3B +12% at 8K, +23% at 16K, +36% at 32K, +61% at 64K (25.8 → 41.5). Short context does not regress (8B 1K 70.2 → 75.2). The own prefill kernel gains the same way (30B 32K average 59 → 224 tok/s).
- Gate: against the per-head kernel the outputs agree to fp32 rounding (rel. error under 1e-5, max |diff| about 1e-7 to 4e-7 up to 64K keys; `GpuKernelTests.GroupedAttentionMatchesPerHead`, decode at tile and chunk edges up to 40K keys, verify batches, causal batches, head dim 128 and 256, groups 4 and 8). Not bitwise: the summation order changed. The grouped path won everywhere it was measured, so the old one is kept only for the shapes the new one does not cover (no debug key).

### 5.5 Correctness at long context (LC-0.2)
- **Needle in a haystack** (`LongContextTests.Qwen3FindsTheNeedle`, slow): Qwen3-0.6B, a fact planted at 10%, 50% and 90% of a 16K and a 32K prompt of real text (the docs), asked for at the end, greedy without thinking. It answers 73914 at all six positions (16K: 38 s for the three prompts, prefill 1313 tok/s; 32K: 150 s, 669 tok/s). The existing `LongPrefillAt8KMatchesCpu` still passes (top-1 equal, max |logit diff| 0.51).
- **DirectML fp16 at long key counts** (`DmlAttentionTests.MatchesOwnKernelAtLongContext`): MHA against the own kernel at 16K, 32K and 40K keys, with peaked scores and with near-flat ones (every key weighs about the same, the worst case for an fp16 sum). The relative error grows with the keys, 1.0e-3 at 16K, 1.6e-3 at 32K and 2.0e-3 at 40K keys (flat scores; peaked ones 1.2e-3), against 3-4.5e-4 for rounding the own output to fp16 once: four to five fp16 roundings, growing slowly, with no sign of a breakdown up to Qwen3's trained length. The test allows 3e-3; the short-context ones keep 2e-3.

### 5.6 Attention in the cost model and `--context auto` (LC-1.2, LC-1.3)
- `PlacementSolver.DecodeAttentionBytes`: a decoded token reads `KvDim x 4` bytes per cached key and full-attention layer; nothing in a DeltaNet layer; in a QSA layer at most 2051 selected rows plus the pooled indexer keys it scores (128 fp16 dims per 4 keys). GPU layers read them at the calibrated VRAM bandwidth (times the GQA group where the per-head kernel still runs), CPU layers at the CPU bandwidth. Fitted against 5.2: Qwen3-8B with grouped attention reads its KV at 445 GB/s against 405 GB/s calibrated for the matvecs, so no separate coefficient is needed.
- Plans are estimated with the context half full (`PlanOptions.DecodeKeys`); `dllm plan` prints the estimate there and with an empty and a full cache. Against 5.2 (`dllm plan -c 32768`: empty, half full, full; measured with grouped attention):

  | Model | estimate 0 / 16K / 32K keys (tok/s) | measured 1K / 16K / 32K |
  |---|---|---|
  | Qwen3-8B | 75.0 / 51.8 / 39.6 | 75.2 / 53.0 / 42.0 |
  | Qwen3-30B-A3B | 56.7 / 46.3 / 39.1 | 58.6 (4K) / 58.6 / 44.4 |
  | Qwen3.5-35B-A3B | 60.1 / 57.2 / 54.6 | 50.8 / 53.4 / 46.3 |
  | Qwen4-35B-A3B | 42.9 / 42.6 / 42.6 | 40.2 / 47.3 / 39.5 |

  The dense model is within 2-6% at every point (also 4K: 67.5 against 70.8; 8K: 61.3 against 64.8), the estimate a little low. The MoE models scatter around theirs by the expert hit rate of the text at each point (5.3), which the estimate takes as fixed; Qwen3.5-35B-A3B's estimate is 10-18% high at every length, the context term included, so the gap is in its expert model, not in the attention.
- **The expert model, refitted (2026-12-11).** ctxbench now prints next to the estimate the estimate at the measured hit rate and the share of MoE layers that ran a CPU expert (`ExpertStats.CpuLayers`), which splits the error into the hit-rate curve and the rest. Slot sweeps (`expert-slots=` 900-4500, points 1K/4K and 2K/8K, 128 decoded tokens, warm) showed two errors:
  - The hit-rate curve, one for every family (`1 − exp(−5.7 f^0.75)`, fitted on Qwen3-30B-A3B), was 5-20 points high for Qwen3.5-35B-A3B (f 0.15: 74% est., 61% measured; default f 0.58: 98% est., 91-94% measured) and for Qwen3-30B-A3B at small caches (f 0.15: 74% est., 57%). Each family now has its own (`IModelArchitecture.ExpertHitCurve`): Qwen3 (5.9, 1.04), Qwen3.5 (4.0, 0.77), Qwen4 (5.2, 0.81).
  - At the measured hit rate the cost was too slow: a layer that misses pays a CPU call (67 µs) and a background upload, and the model counted `1 − hit^k` such layers. Misses cluster in layers: measured 34% of the layers at 91% hits on Qwen3.5 (independent: 53%), 54% at 85% on Qwen3-30B (73%), 47% at 88% on Qwen4 (64%), i.e. independent misses over about 0.6 k experts. With `1 − hit^(0.6 k)` the estimate at the measured hit rate is within 1.6% (mean of 20 points, 54-99% hits) on Qwen3-30B and Qwen3.5 (before: 7.5%, too slow everywhere). Qwen4 was then 8-10% fast at its measured hit rate at every cache size. Two terms close it. The n-gram embedding reads 16 rows a token from its 13 GiB table in the mmap on the forward thread (`ple.gather` 0.8-1.0 ms a token, 1K-31K): `CostModel.MappedRowSeconds` (55 µs, not calibrated) per row (`ModelInventory.PleRowsPerToken`). And each layer on the CPU expert path costs Qwen4 about 75 µs more than the calibrated call (its warmer's router input over the four hyper-connection streams takes 41-52 µs a layer against Qwen3.5's 35; the rest did not show in a section): `IModelArchitecture.CpuExpertLayerSeconds`, fitted per family like the hit curve, 0 for Qwen3 and Qwen3.5. Qwen4-35B-A3B, default plan at 32K (3191 slots), `--speculative off`, 256 tokens, measured / estimate at the measured hit rate: 1K 45.8 / 44.0 (−3.9%), 8K 45.7 / 44.5 (−2.6%), 31K 41.6 / 39.9 (−4.1%); a second run (8K 43.2, 31K 41.9) gives +5.3% and −3.3% with the same terms (before: +17% and +8%). The planner's own estimate moves from 42.1 / 41.5 / 40.1 to 37.8 / 37.2 / 35.9 at 1K / 8K / 32K (`dllm plan --vram-limit 12G`); its remaining gap is the hit rate (86.8% estimated, 85-89.5% measured). The Qwen3-30B and Qwen3.5-35B plans are unchanged to the printed digit. The estimate itself is of plain decoding; the plan gives the estimate with speculation (on by default for Qwen4 on the GPU) beside it, at an assumed draft acceptance (docs/design.md, Planner and calibration), and `--context auto` keeps to the plain one.

  The default plan (ctx 33312, the same plan from both binaries), measured in the second of two runs (the first point of a fresh load is cold) and estimated with `--speculative off`; est. = the estimate at the point plus half the decoded tokens, then at the measured hit rate:

  | Model | Point | Measured tok/s (hits) | Est. before | Est. after | At measured hits, before / after |
  |---|---|---|---|---|---|
  | Qwen3-30B-A3B (3240 slots) | 1K | 55.2 (92.0%) | 62.9 (+14%) | 60.8 (+10%) | 45.3 (−18%) / 51.5 (−7%) |
  | | 8K | 61.5 (96.9%) | 56.7 (−8%) | 55.0 (−11%) | 55.8 (−9%) / 60.6 (−1%) |
  | | 32K | 42.3 (96.3%) | 42.3 (0%) | 41.4 (−2%) | 40.5 (−4%) / 43.4 (+3%) |
  | Qwen3.5-35B-A3B (5646 slots) | 1K | 58.0 (91.4%) | 67.1 (+16%) | 58.2 (0%) | 52.1 (−10%) / 57.1 (−2%) |
  | | 8K | 58.0 (92.2%) | 65.5 (+13%) | 57.0 (−2%) | 52.4 (−10%) / 57.2 (−1%) |
  | | 32K | 53.0 (91.6%) | 60.6 (+14%) | 53.2 (0%) | 48.4 (−9%) / 52.6 (−1%) |
  | Qwen4-35B-A3B (3187 slots) | 1K | 40.0 (81.8%) | 46.6 (+17%) | 46.2 (+16%) | 39.1 (−2%) / 42.2 (+6%) |
  | | 8K | 43.6 (86.4%) | 46.4 (+6%) | 46.1 (+6%) | 42.1 (−3%) / 45.8 (+5%) |
  | | 32K | 45.7 (91.0%) | 46.4 (+2%) | 46.0 (+1%) | 46.7 (+2%) / 49.9 (+9%) |

  Qwen3.5-35B-A3B's 13-16% overestimate is gone. Qwen3-30B-A3B and Qwen4 are within ±10% where the text's hit rate is near the curve; the outliers are points whose text routes off the cache (30B at 1K: 92% against 96-97% at 8K and 32K; Qwen4 at 1K: 82% against 86-91%): at these hit rates a point of hits is 2-3% of decode, so the estimate cannot be closer than the text's spread. On the slot sweeps the estimate's mean error is 6.0% (Qwen3-30B and Qwen3.5, 20 points; before 15.3%) and 9.6% for Qwen4 (8 points). `--context auto` picks the same contexts as before (8B and 30B 8192, Qwen3.5 and Qwen4 32768); `dllm plan` now gives Qwen3.5-35B-A3B 55.7 tok/s at 32K half full (before 63.9).
- `--context auto` keeps its rule (the largest context whose plan keeps the 4096 plan's layers, head, expert mode and DirectML attention and stays within 10% of its decode estimate) on this estimate. With the attention term it stops at 8192 for Qwen3-8B (was 32768) and for Qwen3-30B-A3B (was 16384): at 16K half full the dense model estimates 61.3 against 71.0 at 4096. Qwen3.5-35B-A3B and Qwen4-35B-A3B still get 32768 (their estimates move by 5% and 1%). A user who wants more context than auto picks asks for it (`-c 32K`); the plan prints what it costs.
- A prefill estimate is not in yet (the stream decision has its own per-batch model; a full-prompt estimate needs the attention term per kernel, and the own grouped kernel now changes the DirectML trade-off, see 5.2).

### 5.7 DirectML prefill attention against the grouped kernel (LC-1.4, LC-2.2)
After LC-2.1 the own prefill attention reads each K/V row once per GQA group. `dllm dev ctxbench --points 2K,8K,16K,32K --decode 32`, a fixed copy of the docs as text, `--speculative off`, two alternated pairs per model (the first run after another model reads experts from the SSD, so its first points are left out); average prefill tok/s from 0 to the point, the own kernel (`dml-attention=off`) against DirectML (`on` for Qwen3-30B-A3B, whose plan at 33K gives DirectML no room, with the expert slots pinned at 2800 in both modes; for the others `auto` as it was before this change, which reserved from spare VRAM):

| Model | 2K own / DML | 8K | 16K | 32K | DirectML reservation at 33K | decode at 32K own / DML |
|---|---|---|---|---|---|---|
| Qwen3-8B | 687 / 667 | 496 / 494 | 359 / 350 | 228 / 221 | 1226 MiB (no experts; 308 MiB at 8K) | 41.9 / 41.7 |
| Qwen3-30B-A3B | 348 / 336 | 369 / 333 | 305 / 252 | 216 / 165 | not planned by auto at 33K (1161 MiB = 402 slots with `on`); 292 MiB = 104 slots at 8K | 36.9 / 36.6 (same slots) |
| Qwen3.5-35B-A3B | 382 / 371 | 463 / 445 | 443 / 422 | 399 / 369 | 344 MiB = 195 slots (5658 → 5463) | 49.6 / 47.2 |
| Qwen4-35B-A3B | 326 / 318 | 386 / 383 | 395 / 394 | 393 / 393 | 56 MiB = 22 slots (dense window only) | 42.0 / 42.0 |

- The own kernel ties or wins at every point: by 1-3% on Qwen3-8B, Qwen3.5 and Qwen4 (whose attention past 2051 keys is sparse and never ran on DirectML), and by 4-31% on Qwen3-30B-A3B, whose 32 query heads share 4 KV heads (a GQA group of 8, where reading each row once per group gains the most). Runs of one mode agreed within 1-2%.
- The reservation buys nothing and costs the MoE models expert slots: Qwen3.5-35B-A3B decodes 5% slower at 32K with it (87.8% against 89.8% expert hits).
- **Qwen3-0.6B is the exception:** 16 query heads on 8 KV heads (groups of 2) is a shape `attn_group.hlsl` does not cover, so its prefill runs the per-head kernel. With DirectML off its 32K needle test (`LongContextTests.Qwen3FindsTheNeedle`) took 8.5 minutes instead of 2.5 (16K: 2.1 minutes).
- **Decision (threshold by shape):** `dml-attention=auto`, the default, plans DirectML attention only for attention shapes the grouped kernel does not cover (`PlacementSolver.DmlAttentionUnavailable` with `GpuKernels.GroupedShape`), still under the spare-VRAM rule; for every test model but Qwen3-0.6B the plan says "own kernel (DirectML: the own grouped kernel is as fast here; dml-attention=on forces it)". `HardwareInfo.DmlAttentionBeatsGroupedKernel` (false here) is where a per-adapter calibration on a GPU with matrix units (dml-opportunities.md, D2.1) would turn it back on; `--debug dml-attention=on` forces it today.
- Plans (`dllm plan`, default context): no reservation for the grouped shapes, so the freed VRAM goes to the expert cache (Qwen3-30B-A3B at its auto context 8192: 3954 → 4058 slots; Qwen3.5-35B-A3B at 32768: 5463 → 5658; Qwen4-35B-A3B: 3172 → 3194). `--context auto` picks the same contexts as before on all seven test models (0.6B 4K, 8B 8K, 30B 8K, Qwen3.5 0.8B 16K, 9B and 35B 32K, Qwen4 32K): its rule is driven by the decode estimate, and the DirectML condition it keeps (the 4096 plan's DirectML choice) no longer changes with the context.

### 5.8 `--context auto` per model: up to the trained length (2026-12-12)
The fixed ceiling of 32768 went: auto now tries the doublings of 4096 up to the trained length, at most `ContextSize.AutoCeiling` (131072), and takes the largest whose plan keeps the 4096 plan's GPU layers, head, expert mode and DirectML attention and whose decode estimate *with the context full* keeps `AutoFullDecodeShare` (75%) of the 4096 plan's estimate (before: 90% with the context half full). The rule has no family check: the attention bytes per cached key come from the architecture (`IModelArchitecture.DecodeAttentionBytes`) and the slots the KV cache takes from the expert cache enter through the hit curve. KV was still preallocated per session here, so the slots were lost for short chats too (on-demand KV, 5.9, gave them back); `dllm plan` gives the estimate at 4096 and the chosen context's empty and full estimates on its `Context:` line, and the next size it rejected.

`dllm plan` on the RX 6800 (14.3 GiB usable, idle):

| Model | Trained | Before | Now | Est. at 4096 / chosen empty / chosen full (tok/s) | Next size rejected |
|---|---|---|---|---|---|
| Qwen3-0.6B, Llama-3.2-1B, Qwen2.5-0.5B, Granite-4.2-3B | 40K-128K | 4096 | 4096 | 0.6B: 254.3 / - / - | 8192 full: 53-70% |
| Qwen3-8B | 40,960 | 8192 | 8192 | 72.1 / 76.1 / 62.0 (86%) | 16384 full: 73% |
| Qwen3-30B-A3B | 40,960 | 8192 | 16384 | 72.9 / 70.5 / 55.2 (76%) | 32768 full: 57% |
| Qwen3.5-0.8B | 262,144 | 16384 | 32768 | 308.7 / 314.7 / 239.7 (78%) | 65536 full: 63% |
| Qwen3.5-9B | 262,144 | 32768 | 32768 | 69.2 / 70.0 / 59.0 (85%) | 65536 full: 74% |
| Qwen3.5-35B-A3B | 262,144 | 32768 | 65536 | 59.7 / 56.6 / 47.8 (80%) | 131072 full: 66% |
| Qwen4-35B-A3B | 1,048,576 | 32768 | 131072 | 42.1 / 35.0 / 34.9 (83%) | - (the ceiling) |

- 75% keeps the dense models where the old rule had them (Qwen3-8B at 16K is 73% full) and bounds the slowdown at the end of a full context to a quarter, about an eighth averaged over a conversation that fills it. Qwen3-30B-A3B moves to 16K (76%).
- Qwen4's estimate is flat in the keys (QSA reads at most 2051 rows); what it pays for 128K is the 3.4 GiB of KV, about 1100 expert slots (2136 with the MTP head on the GPU against 3191 at 32K), so even an empty cache is estimated 17% slower than the 4096 plan (est. hit rate 77%).
- Prefill memory is in the plan: the context-sized scratch (RoPE table, QSA score rows of a batch) grows the plan's scratch, the own attention walks the keys in chunks with fixed partials, and DirectML's reservation stops at QSA's dense window. Prefill of 64K-token segments at the 128K context ran without a memory error (below).

`dllm dev ctxbench --text docs --decode 64 --speculative off`, the context of auto's plan, first run after loading (the first point reads experts from the SSD); est. = the plan's estimate at the point:

| Model, context | Point | Prefill tok/s (segment) | Decode tok/s | Est. | Est. at measured hits | Expert hits (est.) |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B, 131072 (2413 slots) | 8K | 118 (cold) | 36.3 | 36.6 | 35.2 | 77.4% (80.1%) |
| | 32K | 258 | 41.3 | 36.6 | 40.2 | 85.3% |
| | 64K | 259 | 39.4 | 36.5 | 40.8 | 86.1% |
| | 127K | 278 | 36.1 | 36.3 | 37.2 | 81.5% |
| Qwen3.5-35B-A3B, 65536 (5294 slots) | 8K | 143 (cold) | 51.4 | 55.3 | 51.7 | 88.5% (91.0%) |
| | 32K | 357 | 55.0 | 51.7 | 53.7 | 92.4% |
| | 63K | 264 | 44.9 | 47.8 | 44.3 | 87.6% |

- Qwen4 decodes 36-41 tok/s from 8K to 127K, within 0-13% of the estimate and following the text's hit rate as in 5.3; at 127K it is 0.6% under it. Qwen3.5-35B-A3B falls 51-55 → 45 tok/s at 63K, within 6% of the estimate at every point.
- Needle at the ceiling (`LongContextTests.Qwen4FindsTheNeedleAtTheAutoCeiling`, slow): Qwen4-35B-A3B at 131072, the fact in the middle of a 130,975-token prompt of the docs, answers 73914 (prefill 232 tok/s, 9.5 minutes).

### 5.9 On-demand KV (LC-3.2, 2026-12-12)
With KV allocated for the whole context, the 128K context of 5.8 cost Qwen4-35B-A3B about 1000 expert slots from the first token, and a short chat was estimated 17% slower than with a 4096 context (42.1 → 35.0 tok/s). Now the KV grows as the conversation fills it (`KvCache.Reserve`), and the expert cache holds its VRAM until then:

- **Growth.** A GPU KV layer (`GpuKvLayer`, `GpuQsaKvLayer` with its indexer keys) starts with 4096 positions and grows before the forward pass that needs it, by at least an eighth and in steps of 4096, up to the context: new buffers, the valid rows copied on the GPU, then a wait until the old buffers are gone, one layer at a time. A truncation to under half of what a layer holds (a new conversation in the session) shrinks it again. CPU KV needs nothing: the OS commits it page by page. Kernels check the allocated positions; the RoPE table stays sized for the context.
- **Where the VRAM comes from.** The planner decides layers, head, expert mode and DirectML attention with the KV of the full context, as before, and then lends a slot cache the VRAM between that KV and the KV of 4096 positions. A KV layer that would cross the share of KV and cache (`GpuBackend.KvShareBytes`: the start KV, the plan's spare less the cache's reserve, and the cache) asks the memory governor for cache pages (`MemoryGovernor.Release`, through `KvMemory`), and a shrinking KV cache grows them back (`MemoryGovernor.GrowBack`); the governor's own growth stays inside the share. The lending cache's pages are sized so the slots kept with the context full are whole pages (`LendingPageSlots`). The first try, 16 pages of 640 MiB, prefilled 3x and decoded 15% slower than 1 GiB pages, so the pages stay as large as possible.
- **Failure.** A growth that finds no VRAM after the cache is gone tries the exact size, then throws `ContextOverflowException` before anything is recorded: a reply ends with `FinishReason.Length` at the length reached, a prompt gets the error, and the cache keeps what it held. Session sync and rewind, checkpoints, speculation (the MTP head's own cache grows the same way), layer rebuilds (`Restore` grows first) and device-loss recovery go through the same paths.
- **Plan.** `dllm plan` prints the KV at the start and with the context full, and the cache's slots at both: for Qwen4-35B-A3B at 131072, KV 597 MiB at the start and 3465 MiB full, 3008 slots at the start and 2034 full (MTP head on the GPU); est. 41.5 tok/s at 4096, 40.9 empty and 34.3 full (before: 35.0 empty, 34.9 full). The golden plans keep every context choice; the summary line's slots are now those at the start (Qwen3-30B-A3B 16K at 14G: 3420 → 3814) with the half-full estimate within 0.3% of before.

Measured (`dllm dev ctxbench --text docs --speculative off`, RX 6800, nothing else on the GPU):

| Qwen4-35B-A3B | Points (decode 128) | Decode tok/s | Est. | Slots |
|---|---|---|---|---|
| `-c 4096` | 2K, 3K, 3.5K | 48.3, 40.1, 47.4 (median 47.4) | 43.0 | 3418 |
| `-c 131072`, on-demand | 2K, 3K, 3.5K | 47.5, 40.1, 45.9 (median 45.9; an earlier run 48.0) | 42.8 | 3386 |
| `-c 131072`, preallocated (5.8, 8K point) | 8K | 36.3 | 36.6 | 2413 |

| Point (decode 64) | Prefill tok/s (segment) | Decode tok/s | Est. | Est. at measured hits | Expert hits (est.) | Cache pages |
|---|---|---|---|---|---|---|
| 8K | 379 | 40.7 | 41.0 | 39.7 | 84.6% (83.4%) | 10/10 |
| 32K | 396 | 43.8 | 40.9 | 43.6 | 88.8% | 9/10 |
| 64K | 351 | 37.3 | 38.6 | 40.4 | 85.6% | 8/10 |
| 127K | 320 | 34.1 | 36.3 | 35.7 | 78.9% | 7/10 |

- Short chats are back at the 4096 plan's speed (within run-to-run noise), and decode degrades with the context as the estimates say: within 0-8% of the estimate at the measured hit rate at every point. Each growth past the spare released one 1 GiB page.
- The first version kept every layer's old storage until the forward pass ended; during a growth the VRAM held old and new KV of all 40 layers, Windows moved buffers to system memory, and decode fell to 19-31 tok/s at 32K-127K (est. at measured hits 39-46). Waiting for each layer's old storage fixed it.
- Prefill is faster than in 5.8 (320-396 against 258-278 tok/s), with about 1000 more slots until the context fills.

### 5.10 Long prefill: the 16-minute needle and the expert uploads (2026-12-12)
The 128K needle test (`Qwen4FindsTheNeedleAtTheAutoCeiling`) took 16 minutes in the `slow` chunk against 9.5 before. Alone it takes 6.8 minutes on the same build (406 s, prefill 331 tok/s): the chunk's other tests (8B and 9B parity, the CPU tests) ran beside it and took RAM, page cache and memory bandwidth from a model larger than RAM. KV growth was not the cause, as the main KV is reserved for a prompt's whole length before its first chunk. A profiled 127K ctxbench on master (281 tok/s, 470 s) found three costs:

- The expert uploads: `moe.resolve` 242 s, of which the memcpy from the page cache 227 s (about 10 GB/s), and the route wait 95 s, the GPU idle during each layer's memcpy. The GEMMs now run in passes between the uploads (`design.md`, Pipelined passes; `history.md`, Pipelined MoE prefill).
- The PLE table: Qwen4's n-gram rows are random 4 KiB reads from the 14 GB table, which the expert uploads keep evicting from the page cache: `ple.gather` 106 s, 0.8 ms a token on the SATA SSD. The next chunk's rows are now prefetched in the background (`PleTable.Prefetch`): 1.3 s.
- The MTP head's KV grew chunk by chunk and took a fourth cache page, which the governor grew back and gave away again. It is now reserved with the prompt.

| Qwen4-35B-A3B (decode 64, `--speculative off`) | 8K | 32K | 64K | 127K | Whole 127K prompt |
|---|---|---|---|---|---|
| master, prefill tok/s of the segment | 444-461 | 360 | 353 | 338 | 352 |
| after | 487 | 502 | 481 | 437 | 410 |

The needle test alone after: 377-408 s (prefill 335-356 tok/s), inside master's spread, while one 127K ctxbench call with speculation on prefills 411 tok/s. Why the test gains less is open. In the `slow` chunk it now takes 7.0 minutes (the whole chunk 14.1).
