# Where DirectML could be used: re-evaluation and plan (2026-12-10)

> **Status (2026-12-11):** The plan here is not started: no metacommand A/B, no `GpuBench dmlreport`, no `docs/bench/` reports, no calibrated per-adapter choice, and DirectML is still 1.15.2 (D0-D5 open). What changed: the "2.5x from 2K keys" verdict in section 2.3 compared DirectML with the old per-head kernel. Since `4d97ed6` the own grouped kernel (`attn_group.hlsl`) ties or beats DirectML (section 7). So `dml-attention=auto` plans DirectML only for head layouts that `GpuKernels.GroupedShape` does not cover, such as Qwen3-0.6B (`PlacementSolver.DmlAttentionUnavailable`), on top of the spare-VRAM rule in section 4.2. The vision tower (D6) was built with the engine's own shaders (`GpuVisionEncoder`, `vit_*.hlsl`), not with DirectML.

The policy: use DirectML where benchmarks show it wins, and also where a DML-native precision matches the weights; the engine's own HLSL everywhere else. One path uses it: prefill attention over long contexts. Since 2026-12-10 (second pass) only for attention shapes the own grouped kernel does not cover: on the RX 6800 that kernel matches or beats it (section 7). [`reviews/dml-evaluation.md`](../reviews/dml-evaluation.md) found the own kernels ahead or level for linear layers on every supported type.

This note goes through every operator the engine runs, names the DirectML operator that could replace it, and says where a win is possible and on which hardware. It is analysis: nothing was run (other agents were using the GPU). All numbers are from the evaluation and the spike (RX 6800, DirectML 1.15.2). The new measurements are work items.

## Summary
- **On the dev GPU (RX 6800, RDNA2) DirectML no longer wins anything by default.** It won long-prefill attention only until the own grouped attention kernel (`attn_group.hlsl`) read each K/V row once per GQA group; now the own kernel ties or wins at 2K-32K keys on all four test models (section 7), so DirectML attention runs only for the shapes that kernel does not cover (GQA groups of 2: Qwen3-0.6B), and `--debug dml-attention=on` forces it elsewhere.
- **The open question is other hardware.** RDNA2 has no matrix unit. RDNA3 and RDNA4 (WMMA), NVIDIA RTX (tensor cores) and Intel Arc (XMX) do, and HLSL up to Shader Model 6.9 cannot reach it. DirectML can, through driver metacommands, which it uses by default. Its feature level 6.3 notes list an "INT4 Dequantize + GEMM fusion metacommand" and a "Multihead Attention fusion", both tagged LLM. Whether a given driver implements them is only knowable by measuring on that driver.
- **So the candidates are prefill operators with dense fp16 math:** MultiheadAttention (shipped; its thresholds are fitted to one card), and GEMM for weights DirectML can express without losing precision: F16, Q4_0, and Q4_K through an exact two-GEMM form. Decode has no candidate on any hardware: it is bound by memory bandwidth and per-dispatch latency, and its shapes change every token.
- **DirectML is in sustained engineering.** 1.15.x and feature level 6.4 are the end of the line; new feature work moved to Windows ML. Nothing new will arrive (no FP8, no RotaryEmbedding, no gather-GEMM).
- **The premise "SM 6.9 cooperative vectors" is out of date.** Cooperative vectors did not ship in SM 6.9. They were folded into the D3D12 LinAlg API of Shader Model 6.10, in preview since April 2026. LinAlg is the long-term way to use matrix hardware from the engine's own kernels, with fused dequantization kept. DirectML is the bridge until it is retail.
- **Evaluation plan:** extend `tools/GpuBench` with a metacommand inventory, a metacommand on/off A/B, real-model shapes and a JSON report per adapter and driver; then let `dllm calibrate` choose own or DirectML per operator class and cache the choice per adapter, driver and DirectML version.

## 1. Facts about DirectML (checked 2026-12-10)
| Fact | Source |
|---|---|
| **Sustained engineering:** "DirectML continues to be supported, but new feature development has moved to Windows ML for Windows-based ONNX Runtime deployments." | [Introduction to DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/dml) |
| Latest version 1.15.4, feature level 6.4, redistributable only (not in the OS). The engine bundles 1.15.2 through Vortice.DirectML | [DirectML version history](https://learn.microsoft.com/en-us/windows/ai/directml/dml-version-history) |
| **FL 6.3** (1.15.0): `MEAN_VARIANCE_NORMALIZATION2`, `MULTIHEAD_ATTENTION1`, `QUANTIZE`, `DEQUANTIZE`; the `UINT4` / `INT4` tensor types, supported by Quantize and Dequantize only. Optimizations: "(LLM) Added INT4 Dequantize + GEMM fusion metacommand and DXIL lowerings", "(LLM) Added Multihead Attention fusion", "Added Gemm fusion optimizations". Intel: "FP16 GemmWave emulated on FP32" | [DirectML feature level history](https://learn.microsoft.com/en-us/windows/ai/directml/dml-feature-level-history) |
| **FL 6.4** (1.15.0): `RESAMPLE3`, `FOLD`, `UNFOLD`, wrap padding. Nothing for LLMs | same |
| **FL 6.2** (1.13): `ACTIVATION_SWISH`, `ACTIVATION_HARD_SWISH`, `MATRIX_MULTIPLY_INTEGER_TO_FLOAT`. **FL 6.1** (1.12): `MULTIHEAD_ATTENTION`; GEMM fused activation accepts softmax | same |
| `MATRIX_MULTIPLY_INTEGER`, `QUANTIZED_LINEAR_MATRIX_MULTIPLY`, `CONVOLUTION_INTEGER`, `TOP_K1`, `GATHER_ND`, `CUMULATIVE_SUMMATION` date from FL 2.1 | same |
| **Metacommands are on by default.** `DML_EXECUTION_FLAG_DISABLE_META_COMMANDS`: "Forces DirectML execute the operator using DirectCompute instead of meta commands. DirectML uses meta commands by default, if available." `ALLOW_HALF_PRECISION_COMPUTATION` lets it compute in fp16 where the device supports it | [DML_EXECUTION_FLAGS](https://learn.microsoft.com/en-us/windows/win32/api/directml/ne-directml-dml_execution_flags) |
| A driver's metacommands can be listed | [ID3D12Device5::EnumerateMetaCommands](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device5-enumeratemetacommands) |
| Tensor types are float 16 / 32 / 64, integers of 8-64 bits, and INT4 / UINT4. **There is no FP8 type** and no rotary-embedding operator | feature level history; `dmlinfo` probe in the evaluation |

Found by the evaluation on the RX 6800 (DirectML 1.15.2), for reference:
- fp16 GEMM runs at 8-10 TFLOPS, the rate of the own fp32 GEMM. `AllowHalfPrecisionComputation` changed nothing. No fp16-rate metacommand appears on RDNA2.
- Dequantize takes block-wise scales (`[N, K/32]`) for int8, uint8, int4 and uint4. A zero point must be of the quantized type, so an fp16 zero point is refused.
- uint4 + zero point is fused into the GEMM for small M (no temporary, 250-500 GB/s at M=1). int8 is not fused: it materializes fp16 weights at about 24 GB/s.
- Signed int4 with scale only gives wrong results for M ≤ 16. Use uint4 with a zero point.
- A graph takes 6-50 ms to compile and initialize per shape when done in isolation, about 1 ms when recorded into the open list. Each distinct binding needs its own binding set: 10 descriptors for a linear graph, 34 for attention.
- CPU cost of a 4096x4096 matvec: own dispatch 0.86 µs, DirectML bind + record 7.1 µs.
- From NaiveDiffusion's notes: an fp16 GEMM with a constant weight keeps a hidden second copy unless rows % 64 == 0; AMD's fp16 MVN2 has a first-dispatch rounding quirk.

### LinAlg replaces cooperative vectors
- Shader Model 6.9 went retail in February 2026 (Agility SDK 1.619, DXC 1.9.2602.16) with long vectors and **without** cooperative vectors, which were deprecated in favor of a design that unifies matrix-matrix and vector-matrix operations in Shader Model 6.10 ([SM 6.9 retail](https://devblogs.microsoft.com/directx/shader-model-6-9-retail-and-more/), [the September 2025 announcement](https://devblogs.microsoft.com/directx/shader-model-6-9-and-the-future-of-cooperative-vector/))
- **D3D12 LinAlg** is in preview since April 2026 ([D3D12 LinAlg preview](https://devblogs.microsoft.com/directx/d3d12-linalg-preview/)): Shader Model 6.10, Agility SDK 1.720.1-preview, DXC 1.10.2605.2, enabled with `D3D12EnableExperimentalFeatures`.
  - HLSL: `dx::linalg::Matrix<ComponentType, M, N, Use, Scope>` with `Multiply`, `MultiplyAdd`, `OuterProduct`, accumulate and `Load` / `Store`.
  - Scopes: `Thread` (matrix-vector, what cooperative vectors were), `Wave` (small matrix-matrix, tiled by hand) and `ThreadGroup` (larger matrices, tiled by the driver).
  - Component types shown: `F16`, `F32` and `F8_E4M3FN`. Matrix layouts are converted on the device (`ConvertLinearAlgebraMatrix`, `MUL_OPTIMAL`).
  - Drivers: AMD Radeon RX 9000 through a developer preview driver; NVIDIA on request through developer relations; Intel planned (XMX); WARP for correctness.
- **What it means here:**
  - It works in compute shaders, so a GEMM kernel can dequantize a Q4_K tile into an fp16 matrix and multiply it on the matrix unit. The 4-bit weights stay the only copy in VRAM. DirectML cannot do that for K-quants.
  - `F8_E4M3FN` is the only Windows path to FP8 weights (Qwen4 has an official FP8 repository).
  - It is experimental: it needs developer mode and a preview driver, so it cannot ship yet. The RX 6800 has no matrix unit, so on the dev machine only WARP can run it.

## 2. Operator inventory
The engine's operators are the kernel table of `design.md`. "Fit" is whether DirectML can compute the same numbers. "Shape cost" is what its fixed shapes and compilation cost on that path.

### 2.1 Linear layers
| Engine operator | DirectML operator | Precision fit | Can it beat the fused own kernel? | Shape cost | Where it could win | Verdict |
|---|---|---|---|---|---|---|
| Decode matvec, F16 / F32 (`matvec_f16`, `matvec_f32`) | `GEMM` fp16 / fp32 | exact | No. Bandwidth-bound; level within ±10% on RDNA2. Record costs 7.1 µs against 0.86 | one graph per weight shape; fixed | a vendor where the own shapes (tuned for 60 CUs and 64-wide waves) are poor | no; fallback through auto-selection at most |
| Decode matvec, Q8_0 | `DEQUANTIZE` int8, block scales → `GEMM` | exact | No: not fused, 15-20x slower (24 GB/s) | fp16 temporary of N x K x 2 bytes | none known; re-probe per vendor | no |
| Decode matvec, Q4_K / Q5_K / Q6_K | none direct. Q4_K: uint4 `DEQUANTIZE` (scale) + a second small GEMM for the min term (2.2). Q5_K / Q6_K need an int8 container | Q4_K: exact up to fp16 rounding of the scales. Q5_K / Q6_K: exact but unfused | No. DirectML's fused uint4 GEMV only ties own Q4_K at the same bytes | a repacked copy of the weights | none | no |
| Decode matvec, Q4_0 (CPU only today) | uint4 + zero point 8, block scales | exact (this is Q4_0's encoding) | tie (±15%) | none beyond the graph | - | an own Q4_0 kernel is simpler |
| Prefill GEMM, F16 / F32 | `GEMM` | exact | RDNA2: no at M=512 (0-50% slower); small shapes fixed by the own tile choice. **Matrix hardware: possibly several times**, if the driver's GEMM metacommand runs fp16 on it | one graph per (M bucket, shape); M padded to a bucket | RTX, Arc, RDNA3+ | **candidate A** (F16 models) |
| Prefill GEMM, Q4_0 | uint4 `DEQUANTIZE` + `GEMM` | exact | RDNA2: 8-20% slower at M=512. The FL 6.3 "INT4 Dequantize + GEMM fusion metacommand" is the path that could win | as above | drivers that implement the metacommand | **candidate B** |
| Prefill GEMM, Q4_K | two-GEMM form (2.2) | exact up to fp16 scales | as B, plus a correction GEMM of 1/32 the size | as above, and a planar copy of the weights unless decode reads the planes too | as B | **candidate B'**, conditional |
| Prefill GEMM, Q8_0 / Q5_K / Q6_K | int8 `DEQUANTIZE` + `GEMM` | exact | RDNA2: 1.3-2.7x slower (dequant into a temporary) | fp16 temporary per weight | unknown; one probe per vendor | no, unless a vendor fuses int8 |
| Any linear layer | `QUANTIZED_LINEAR_MATRIX_MULTIPLY`, `MATRIX_MULTIPLY_INTEGER`, `MATRIX_MULTIPLY_INTEGER_TO_FLOAT` | **no fit.** They take per-tensor or per-row scales and int8 activations. GGUF scales are per block of 32, and the GPU keeps activations fp32. Re-quantizing weights per row and activations to int8 changes the model | - | - | - | no. The missing Vortice binding for `MatrixMultiplyIntegerToFloat` is not worth adding |
| MoE expert matvec / grouped GEMM (`matvec_expert`, `gemm_expert`) | none: no gather-GEMM | - | No: every (token, expert) pair would be its own dispatch and binding; the own kernel does all pairs in one dispatch through the slot table | - | - | no |
| Output head (151,936 or 248,320 rows) | `GEMM` | as its type | No: one row of activations, bandwidth-bound, level | - | - | no |
| Qwen4 fused mixers (`hc_pre`, `hc_mixf`) | MVN2 + GEMM + activations as a graph | exact for F32, not Q8_0 | No: 2 own dispatches against a graph of 5+ operators in decode | - | - | no |

### 2.2 Q4_K through DirectML, exactly
A Q4_K weight in sub-block b of 32 is `w = s_b · q − m_b`, with q a 4-bit code, `s_b = d · scale_b` and `m_b = dmin · min_b`. Dequantize cannot subtract a non-integer zero point, which is why the evaluation calls K-quants inexpressible. The product still splits exactly:

`y = W x = Σ_b s_b (q_b · x_b) − Σ_b m_b (Σ x_b)`

- The first term is uint4 `DEQUANTIZE` with block scales (no zero point), fused into a GEMM: the path the metacommand covers.
- The second is a GEMM of the per-block sums of X (`[M, K/32]`, one `REDUCE` or pooling over K) with the min matrix (`[K/32, N]`, fp16): 1/32 of the main GEMM.
- Extra storage: the scale and min planes, 1 bit per weight together, which the Q4_K blocks hold already in another layout. So it is a repack of the same bits, not a larger format.
- Rounding: `d · scale_b` is rounded to fp16, about 1e-3 relative, the level DirectML attention already runs at.

The evaluation judged this unable to beat own Q4_K, and on RDNA2 that holds: DirectML's uint4 path is 8-20% slower at M=512 before the correction. It becomes interesting only where the fused int4 metacommand runs on matrix hardware. It is a benchmark variant to add (D1), not a recommendation.

Q5_K and Q6_K have no 4-bit container and go through int8, which is unfused. In a Q4_K_M file the Q6_K matrices (part of the attention and FFN weights, and Qwen4's up/down experts) would stay on the own kernels either way.

### 2.3 Attention
| Engine operator | DirectML operator | Fit | Beat the own kernel? | Shape cost | Verdict |
|---|---|---|---|---|---|
| **Prefill attention, dense, GQA** (`attn` + `attn_combine`) | `MULTIHEAD_ATTENTION1` with a Boolean mask, K/V read in place from the fp16 cache | fp16 inside (1e-3 relative); parity unchanged at 4K | **Yes on RDNA2: 2.5x from 2K keys** (0.8 against 2 TFLOPS). Loses below 64 rows and below about 1.3K keys | shapes bucketed (rows 64-256, keys by 512-2048); temporary of rows x keys (300 MiB at 256 x 8K, 1.5 GiB at 40K) | **shipped**; thresholds to be calibrated per adapter (candidate C). An own tiled kernel is expected to replace it on RDNA2 (`long-context.md`, LC-2.2) |
| Gated attention (Qwen3.5, Qwen4 dense range) | same; the sigmoid gate stays an own kernel | same | same | same | shipped |
| Decode attention (1-4 queries, growing keys) | MHA1 with key buckets | fp16 | No: at 32 rows DirectML loses at every key count (6.0 against 18.7 ms at 8K keys); padded keys are read; 7 µs of record per layer on a path that is latency-bound at 24-39 µs | a shape per key bucket; padded slots zeroed | no |
| Sparse attention (QSA, past 2050 keys) | MHA1 with a mask computes the full rectangle; or `GATHER` of the selected rows into `[tokens, 2051, kv_dim]` and a batched MHA | fp16 | No: the mask form is O(context); the gather form materializes 2 MiB of K and of V per token, and the own grouped kernel already runs at 4.3 TFLOPS | - | no |
| QSA scoring and selection (`qsa_score`, `qsa_select`) | `GEMM` + ReLU + `REDUCE`, then `TOP_K1` | fp16 or fp32 | No: the top-k has a tie rule (lower index) and a per-token causal limit that `TOP_K1` does not express; the own radix select is one dispatch | - | no |

### 2.4 Small operators
None of these is a compute hot spot. Each own kernel is one dispatch (3.7 µs calibrated), often fused with its neighbour. DirectML adds a binding set and about 7 µs of CPU per call, and fp16 graphs add two casts.

| Engine operator | DirectML operator | Fit | Verdict |
|---|---|---|---|
| RMSNorm (`rmsnorm`, grouped for Qwen4) | `MEAN_VARIANCE_NORMALIZATION2`, `UseMean=false` (probed OK), fp32 | exact in fp32 | no: fused with q/k norm + RoPE or with the mixer in the hot paths |
| RoPE (`qk_norm_rope`, `gated_qk_norm_rope`) | none in 1.15; slices, multiplies and adds | exact | no: 4+ operators for what is one fused store kernel that also writes the fp16 cache |
| SiLU x up (`silu_mul`), sigmoid gates, SwiGLU | `ACTIVATION_SWISH` + `ELEMENT_WISE_MULTIPLY`, `ACTIVATION_SIGMOID` | exact | no: two operators for one own dispatch |
| Router softmax + top-k + renormalize (`moe_topk`) | `ACTIVATION_SOFTMAX1`, `TOP_K1`, divide | exact | no: 128-256 logits per token; the own kernel also sets the non-finite status word and feeds `moe_map` |
| Gather (token embedding; slot map) | `GATHER` | exact | no: the embedding is read from the mmap on the CPU by design; the slot map is a uint lookup |
| DeltaNet short conv (`gdn_conv`: depthwise, 4 taps, causal, with history) | `CONVOLUTION` with groups, plus `JOIN` for the history | exact | no: 4 multiply-adds per output, bound by bandwidth; token count varies per batch. Convolution metacommands pay off on dense 2-D convolutions |
| PLE conv (`ple_conv`: normed dilated causal conv with history) | `CONVOLUTION` with dilation, MVN2 | exact | no, same reason; it runs on one layer |
| Gated DeltaNet recurrence (`gdn_recurrent`) | **none.** No scan or loop; the RNN / GRU / LSTM operators cannot express the delta rule | - | no. A chunk-parallel form is an own-kernel item (`long-context.md`, LC-2.3) |
| KV store with rounding, `zero`, `attn_mask`, residency probe | - | - | engine plumbing, stays own |

### 2.5 Not in the engine yet
| Future operator | DirectML operator | Why it fits |
|---|---|---|
| **Vision tower** (Qwen4: 27 ViT blocks, hidden 1152, patch 16) | `CONVOLUTION` (patch embedding), `MULTIHEAD_ATTENTION1`, `GEMM`, MVN, GELU | Fixed shapes per image size, fp16-native weights, dense non-causal attention, no KV cache, no decode loop. This is the workload DirectML was built for, and NaiveDiffusion runs such graphs with no custom HLSL. **Candidate D** when image input is added |
| FP8 weights (Qwen4's official FP8 repository) | none | Only LinAlg has `F8_E4M3FN`; otherwise an own fp8 load path |

## 3. Hardware
| Hardware | Matrix unit | What the own HLSL uses | What DirectML may add |
|---|---|---|---|
| RX 6800 (RDNA2, dev machine) | none | all of it: about 512 GB/s, 10-12 TFLOPS fp32 GEMM | nothing for GEMM (measured). MHA wins by algorithm, not by hardware |
| RDNA3 (RX 7000), RDNA4 (RX 9000) | WMMA (fp16, bf16) | shader ALUs only | metacommands if the driver implements GEMM / MHA on WMMA: unmeasured. LinAlg preview driver exists for RX 9000 |
| NVIDIA RTX | tensor cores | shader ALUs only | GEMM and convolution metacommands are the usual route to tensor cores from D3D12: unmeasured here |
| Intel Arc (Alchemist, Battlemage), Xe iGPUs | XMX | shader ALUs only | the FL 6.3 notes mention Intel's "GemmWave" and Arc metacommand fixes, so Intel wires GEMM to its matrix path; integrated GPUs are UMA, where bandwidth dominates anyway |

Consequences:
- The own kernels' tuning is specific to RDNA2: tile sizes from an assumed 60 compute units (`DLLM_GPU_COMPUTE_UNITS`), 64-wide waves, `MatVecShape` per type. On another vendor the own kernels may be far from their best. DirectML's operators carry each vendor's tuning.
- A matrix unit helps compute-bound work: prefill GEMM and prefill attention. It does nothing for decode, which reads every weight once per token at memory bandwidth.
- Prefill GEMM is where the engine spends long prompts: 10-12 TFLOPS on a card whose fp32 peak is 16. A matrix unit running fp16 at several times the shader rate is the one thing on the table that the own HLSL cannot match before LinAlg ships.
- The cost of taking it through DirectML is the weight format: fp16 is 3.6x the VRAM of Q4_K, and the uint4 path needs planes. Low VRAM is the engine's first goal, so a DirectML GEMM path is only acceptable where it reads the same bits (2.2) or where VRAM is spare.

## 4. Evaluation method
### 4.1 Harness: `GpuBench dmlreport`
`tools/GpuBench` has `dmlinfo`, `dmllinear`, `dmlint4`, `dmlmha`, `dmlsweep`, `dmlrecord` and `gemmtune`. One new section runs the lot and writes a report. Additions:

1. **Inventory.** Adapter name, vendor and device id, driver version, dedicated memory, UMA flag; DirectML.dll version and feature level; D3D12 options that matter (wave lane count min / max, native 16-bit shader ops, highest shader model); the driver's metacommand list from `ID3D12Device5::EnumerateMetaCommands` (Vortice.Direct3D12 binds it).
2. **Metacommand A/B.** Every DirectML measurement runs twice: default flags, and `DML_EXECUTION_FLAG_DISABLE_META_COMMANDS` (`DmlLinear` and `DmlGemm` already take the flags; `DmlAttention` compiles with `None`). A difference shows that a metacommand is in use for that operator and shape, which the inventory alone cannot. A third run with `ALLOW_HALF_PRECISION_COMPUTATION` covers fp32 graphs.
3. **Fixed shapes from the real models.** The evaluation used Qwen3 0.6B / 8B / 30B. Add the shapes of the newer families:

   | Model | Shapes (n_out x n_in) |
   |---|---|
   | Qwen3-8B | q/o 4096x4096, k/v 1024x4096, gate/up 12288x4096, down 4096x12288, head 151936x4096 |
   | Qwen3-30B-A3B | q 4096x2048, k/v 512x2048, o 2048x4096, expert gate+up 1536x2048, expert down 2048x768 |
   | Qwen3.5-9B | gated q 8192x4096, k/v 1024x4096, o 4096x4096, DeltaNet in/out projections, FFN 12288x4096 |
   | Qwen3.5 / Qwen4 35B-A3B | gated q 8192x2048, k/v 512x2048, expert gate+up 1024x2048, expert down 2048x512, head 248320x2048, hyper-connection low-rank 256 |
   | Attention heads | 32/8 x 128, 32/4 x 128, 16/4 x 256, 16/2 x 256 |

   M ∈ {1, 16, 64, 128, 256, 512, 1024}. Formats: F16, Q8_0, Q4_K, Q6_K, uint4 (Q4_0), and the two-GEMM Q4_K form. Attention: the `dmlsweep` grid (rows 32-256 x keys 1K-8K) extended to 16K and 32K keys.
4. **Method, as in the evaluation.** Weights rotated over copies of at least 512 MiB so no cache holds them; the median of 5 timed regions of back-to-back calls; own and DirectML alternated; casts included (the engine's activations are fp32); compile + initialize time, temporary bytes and CPU record cost as columns.
5. **Accuracy columns.** Relative error against an fp64 reference for every cell. A DirectML cell counts only with an error at the fp16 level (2e-3 relative) or better. This is what caught the signed-int4 bug.
6. **Report.** `gpubench-<vendor>-<device>-<driver>-<dml>.json` plus a markdown summary that names the winner per cell with its margin. Reports are kept under `docs/bench/`, one per adapter and driver.
7. **One null run.** MVN2, Swish, `TOP_K1` and a depthwise convolution at the engine's shapes, measured once per vendor, so section 2.4 rests on numbers rather than on argument.

### 4.2 Decision rules
- An operator class moves to DirectML on an adapter when it is at least 15% faster end to end (prefill tok/s on a real model, not only the microbenchmark), with unchanged llama.cpp parity. The margin pays for the dependency, the reservation and the first-use compile.
- Weights are never duplicated in VRAM for it unless the plan has the VRAM to spare after layers, head and expert cache: the rule DirectML attention follows today.
- Every DirectML path keeps its own kernel as the fallback, as attention does (one warning, then own).

### 4.3 Runtime auto-selection
The constants of today (`DmlAttention.DefaultMinKeys` 1536, `MinQueries` 64, `MinKeyBucket` 2048, the row floor at 3K keys) were fitted on the RX 6800 with DirectML 1.15.2. The design replaces them, and any later choice, with a calibrated table.

- **`dllm calibrate`** gains an operator pass (about 5-15 s, skipped without DirectML):
  - attention: own against DirectML at rows {64, 128, 256} x keys {1K, 2K, 4K, 8K} for the head layouts of the families, giving a crossover table (minimum keys per row count, or "never");
  - GEMM: own against DirectML at M ∈ {64, 256, 512} on three shapes, only for the formats DirectML expresses exactly (F16, uint4; int8 as one probe);
  - a correctness check on random data for each DirectML candidate; a candidate whose error exceeds the tolerance is rejected whatever its speed.
- **Cache.** The result is a `KernelChoices` section of the existing calibration file, whose key (adapter + driver + CPU + threads) gains the DirectML.dll version. A new driver or a new DirectML recalibrates.
- **Shape of a choice:** (operator class, format, shape bucket, M or rows x keys bucket) → own or DirectML, with the measured ratio. The choice is static per weight and phase and is made in `ModelBuilder.Plan`, because DirectML needs compiled operators, binding sets and possibly a repacked weight before the first token.
- **Without a calibration:** own kernels everywhere, and DirectML attention with today's constants only on the adapter class they were measured on (AMD without a matrix unit); elsewhere conservative thresholds. `dllm plan` prints a "Kernel choices" line with their source (calibrated, default, or forced).
- **Planner.** Each DirectML choice declares its VRAM (temporary, mask, planes), reserved the way the attention temporary is.
- **Override.** `DLLM_DML_OPS=off|attention|gemm-f16|gemm-uint4|...` forces the set for experiments, next to the existing `--dml-attention`.
- **Tests.** The selection is a pure function over a calibration record (synthetic records in `TestSupport/PlannerInputs`), and each selectable class has a kernel-parity test against the own kernel.

## 5. Ranked opportunities
| Rank | Opportunity | Hardware | Expected gain | Cost | Risk |
|---|---|---|---|---|---|
| 1 | **Calibrated choice of DirectML attention** (candidate C): own against MHA per adapter at calibration, instead of off everywhere | every GPU that is not the dev card | on RDNA2 none for the grouped shapes (section 7); on a matrix-unit GPU MHA may win (`HardwareInfo.DmlAttentionBeatsGroupedKernel`) | low-medium | low; the own kernel is the default |
| 2 | **Metacommand inventory and A/B in GpuBench, reports per vendor** | all | no speed by itself; it decides ranks 3-5 | low | none |
| 3 | **Prefill GEMM for F16 weights** (candidate A) | RTX, Arc, RDNA3+ | possibly several times on F16 models; nothing on RDNA2 | medium: `DmlGemm` exists; M buckets, binding sets per layer, planner VRAM | F16 models are not a target, so the audience is small |
| 4 | **Prefill GEMM for uint4-expressible weights:** Q4_0 directly, Q4_K by the two-GEMM form (candidates B, B') | drivers with the int4 fusion metacommand | prefill of Q4_K models past 10-12 TFLOPS: the largest possible DirectML win | high: a planar weight layout shared with decode (a new own matvec over planes) or a second copy; Q6_K matrices stay own | high: may not exist on any driver; fp16 scale rounding; VRAM |
| 5 | **Vision tower through DirectML** (candidate D) | all | avoids writing conv, GELU and non-causal attention kernels | medium, when multimodal input is taken up | low |
| 6 | **LinAlg (SM 6.10) in the own kernels** | RX 9000 today, RTX and Arc later | matrix hardware with fused dequant and 4-bit weights; FP8 | prototype on WARP, then hardware | preview only; needs a test card |
| - | DirectML 1.15.4 instead of 1.15.2 | all | bug fixes only | one Vortice change and a re-run of the evaluation | low |

Not candidates, with the reason in section 2: decode matvec of any type, decode attention, sparse attention, MoE experts, RMSNorm, RoPE, activations, routing top-k, gather, the 1-D convolutions, the DeltaNet recurrence, and the quantized-linear and integer matmul operators.

## 6. Phased plan
| Id | Item | Output / gate |
|---|---|---|
| D0.1 | `GpuBench dmlinfo`: add the metacommand list and the D3D12 options; add the `DISABLE_META_COMMANDS` and half-precision variants to `dmllinear`, `dmlmha`, `dmlsweep` | On the RX 6800 the A/B shows whether any metacommand is active (expected: none for GEMM) |
| D0.2 | `GpuBench dmlreport`: shapes of 4.1, accuracy columns, JSON + markdown | `docs/bench/` holds the RX 6800 baseline. Needs an idle GPU |
| D0.3 | The null run of the small operators (4.1 item 7) | A table that closes section 2.4 |
| D1.1 | Two-GEMM Q4_K graph in `DmlLinear` (benchmark only), with error against own Q4_K | Exactness confirmed at the fp16 level; RDNA2 timing recorded (expected: slower) |
| D1.2 | DirectML 1.15.4: update the bundled DLL on the Vortice branch (with its change log), re-run D0.2 and `dmlint4` | Differences against 1.15.2 noted; the signed-int4 bug re-checked |
| D2.1 | **Calibrated attention choice** (4.3): the calibrate pass (grouped own kernel against MHA), `KernelChoices` in the cache, `TryDmlAttention` reading the table, `dllm plan` line | On the RX 6800 the calibration chooses the own kernel everywhere (section 7); prefill tok/s unchanged |
| D2.2 | Calibration-time correctness check and the `DLLM_DML_OPS` override | A deliberately wrong DirectML result in a test is rejected |
| D3.1 | **Multi-vendor capture:** a one-page instruction to run `dmlreport`, for an RTX card, an Arc card and an RDNA3 or RDNA4 card | Three reports, or a stated lack of hardware |
| D3.2 | **Decision gate** for candidates A and B from D3.1: go only at ≥ 1.3x on GEMM at M ≥ 256 with a metacommand shown by the A/B | A decision recorded in `reviews/dml-evaluation.md` |
| D4 (conditional) | DirectML prefill GEMM behind the per-operator choice: F16 first; uint4 planes only with a plan for one weight copy | Parity unchanged; end-to-end prefill ≥ 15% faster on the adapter that motivated it |
| D5 | LinAlg watch: when SM 6.10 nears retail, a WARP prototype of the Q4_K GEMM with `dx::linalg` (thread-group scope) for correctness, then a run on a matrix-unit card | A go / no-go note; DXC and Agility SDK requirements for the build |
| D6 | Vision tower design on DirectML, with the multimodal work | Out of scope until images are planned |

D0 and D2 are useful on the dev machine alone. D3 and everything after depend on hardware the project does not have: without at least one matrix-unit GPU, candidates A, B and LinAlg stay hypotheses.

## 7. Result: prefill attention, own grouped kernel against DirectML (2026-12-10, second pass)
Measured on the RX 6800 with `dllm dev ctxbench` at 2K, 8K, 16K and 32K (long-context.md 5.7 has the table): the grouped own kernel prefills as fast as MultiheadAttention or faster on Qwen3-8B (+1-3%), Qwen3-30B-A3B (+4-31%), Qwen3.5-35B-A3B (+3-8%) and Qwen4-35B-A3B (equal; only its dense window ran on DirectML). The reservation took 195 expert slots from Qwen3.5-35B-A3B at 32K (decode 5% slower there) and 1.2 GiB on Qwen3-8B at 32K. So `dml-attention=auto` now plans DirectML attention only for shapes the grouped kernel does not cover: Qwen3-0.6B (groups of 2), whose per-head prefill is still 3.4x slower at 32K. `--debug dml-attention=on` forces it for experiments and for GPUs with matrix units, until D2.1 measures the choice per adapter and sets `HardwareInfo.DmlAttentionBeatsGroupedKernel`.

## Sources
- [Introduction to DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/dml) (support status)
- [DirectML version history](https://learn.microsoft.com/en-us/windows/ai/directml/dml-version-history)
- [DirectML feature level history](https://learn.microsoft.com/en-us/windows/ai/directml/dml-feature-level-history)
- [DML_EXECUTION_FLAGS](https://learn.microsoft.com/en-us/windows/win32/api/directml/ne-directml-dml_execution_flags)
- [ID3D12Device5::EnumerateMetaCommands](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device5-enumeratemetacommands)
- [D3D12 LinAlg preview](https://devblogs.microsoft.com/directx/d3d12-linalg-preview/) (April 2026)
- [Shader Model 6.9 retail](https://devblogs.microsoft.com/directx/shader-model-6-9-retail-and-more/) (February 2026)
- [Shader Model 6.9 and the future of Cooperative Vector](https://devblogs.microsoft.com/directx/shader-model-6-9-and-the-future-of-cooperative-vector/) (September 2025)
- In the repository: `docs/reviews/dml-evaluation.md`, `docs/spike-results.md`, `docs/design.md` (kernel table, DirectML prefill attention), `docs/research/naivediffusion-dml.md`
