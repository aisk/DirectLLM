# DirectML evaluation (2026-12-09)

> **Status (2026-12-11):** of the 6 recommendations, 1, 2, 4 (own Q4_0 kernels, 294012e) and 6 are done or settled, 5 (Vortice operator descriptions) was never needed, and 3 was done and then superseded. Stale: section 4's "Default since 2026-12-09" subsection and recommendation 3. Since 4d97ed6, `dml-attention` is a debug key whose `auto` uses DirectML only for head layouts the own grouped kernel (`attn_group.hlsl`, c5668c7) does not cover (GQA groups other than 4 or 8, e.g. Qwen3-0.6B); elsewhere the own kernel is as fast and the reservation goes to the expert cache.

The question: where does DirectML measurably beat the engine's own HLSL kernels, and for which weight formats? This follows the user's policy of using DML where it wins and the own shaders everywhere else.

Machine: RX 6800 16 GB (RDNA2), driver as of 2026-12, DirectML.dll 1.15.2 (bundled with Vortice.DirectML), Release builds. Another agent shared the GPU at times, so every number is a median of 5 timed regions of many back-to-back calls. Runs were alternated and repeated, and the repeats agree within a few percent.

Reproduce with `tools/GpuBench`:

```
dotnet run -c Release --project tools/GpuBench -- dmlinfo dmllinear dmlmha dmlrecord --fp16io
dotnet run -c Release --project tools/GpuBench -- dmllinear --ms 1,128,512 --models 8B --all   # also int8+zp, elementwise, int4
dotnet run -c Release --project tools/GpuBench -- dmlint4                                         # int4 packing / correctness
dotnet run -c Release --project tools/GpuBench -- dmlmha --models 8B --attn "256,0;256,1792;256,7936"
BENCH_GEMM_TILE=32,64[,splitk] dotnet run -c Release --project tools/GpuBench -- gemm --m 128      # own GEMM tile experiment
```

## Summary
| Format × phase | Winner | Margin | Recommendation |
|---|---|---|---|
| Q8_0, decode (M=1) | **own** | DML is 15-20x slower: 24 GB/s against 450-500 | Own kernels |
| Q8_0, prefill (M=128/512) | **own** | DML is 1.3-2.7x slower | Own kernels |
| Q4_K / Q6_K, any phase | **own** | DML can't express the K-quant min term | Own kernels |
| Q4_0-style uint4, decode | tie | DML fused uint4 GEMV runs within ±15% of own Q4_K at the same bytes | No Q4_0 models in use. An own Q4_0 kernel would be simpler |
| Q4_0-style uint4, prefill | own at M=512 | DML is 8-20% slower at M=512 and wins only where own tiles under-fill (see below) | Own kernels |
| F16, decode | tie | within ±10% (DML is a little better on 30B q/o and 8B k/v) | Own kernels. F16 models are not a target |
| F16, prefill M=512 | tie / own | DML 0-50% slower | Own kernels |
| F16 or uint4, prefill M=128 with n_out ≤ 1536 | **DML** | 1.7-3.3x | A tiling problem in the own GEMM. Fix that kernel instead (see below) |
| **Prefill attention, ≥ ~1.3K keys** | **DML MultiheadAttention** | **2.5x at 2K-8K keys** | **Prototype `DLLM_DML_ATTENTION=1536`: +11% (2K), +43% (4K), +68% (8K) prefill tok/s on 8B; +39% at 4K on 30B-A3B; parity unchanged** |
| Prefill attention, < 1K keys | own | DML is 1.5-2x slower | Own kernels (the threshold handles this) |
| Decode attention | own | DML has no fused path for growing KV with n=1 | Own kernels |

DML wins clearly in exactly one place: **causal prefill attention over long contexts**. That is because our split-K attention kernel is weak there (about 0.8 TFLOPS), not because DML is fast (about 2 TFLOPS, computing the whole masked square). The long-term answer is a better own flash-attention kernel. Until then the prototype is a cheap win.

## 1. Inventory

### Device and library
- **DirectML.dll 1.15.2** (`1.15.2+240822-1847`). `IDMLDevice.HighestFeatureLevel` = **6.4**.
- `CheckTensorDataTypeSupport` reports every type as supported, including **Int4 / Uint4** and the 64-bit ones.

### Operator probes
Each operator was created and compiled (`GpuBench dmlinfo`):

| Operator | Result |
|---|---|
| GEMM fp16 / fp32 | ok |
| `DML_OPERATOR_DEQUANTIZE` (FL 6.3), block-wise (scale tensor [N, K/32]), input int8 / uint8 / int4 / uint4, scale only or scale + same-type zero point | ok |
| Dequantize uint4 with an **fp16 zero point** (what Q4_K's `- dmin*m` would need) | **E_INVALIDARG**. Zero points must be the quantized type, so Q4_K / Q5_K / Q6_K (signed 6-bit with super-block scales) can't be expressed. An exact Q4_K would need Dequantize(scale) + a second [M, K/32]x[K/32, N] min GEMM + a block-sum reduction of X, and it still couldn't beat own Q4_K (see the uint4 numbers) |
| ElementWiseDequantizeLinear with broadcast (stride-0) block scales | ok (slower than Dequantize) |
| MatrixMultiplyInteger int8×int8→int32 | ok. Per-tensor/row zero points only, so not Q8_0's per-block scales |
| MatrixMultiplyIntegerToFloat (FL 6.2) | **not in the Vortice binding**. It is also per-row scaled, not block-scaled, so it can't express Q8_0 exactly |
| MultiheadAttention1 (FL 6.3), fp16, GQA (32/8, 32/4, 16/8 heads), Boolean causal mask | ok |
| MeanVarianceNormalization2 with `UseMean=false` (= RMSNorm) | ok |
| ActivationSwish (SiLU) | ok |
| RotaryEmbedding | does not exist in DirectML 1.15 |

### Vortice.DirectML binding gaps
These are not patched here. A later task can fix them on a branch with a change log.
1. There are no managed descriptions for `MatrixMultiplyIntegerToFloat`, `Quantize`, `ActivationHardSwish`, `Resample2/3`, `Fold/Unfold` and `QuantizedLinearAveragePooling`. The enum values exist; the `*OperatorDescription` structs don't.
2. `BufferTensorDescription.CalculateMinimumImpliedSize` returns **0 for Int4/Uint4**, because the element size table has no 4-bit entry. Callers must compute `ceil(n/2)` themselves (`DmlLinear.WeightBytes` does).
3. Everything else this evaluation needed is bound: Dequantize, MHA1, MVN2, graphs, `CheckFeatureSupport` helpers.

### DirectML bugs and behaviour found
- **Signed int4 + scale-only Dequantize fused into GEMM returns wrong results for M ≤ 16.**
  - Every negative nibble comes out as `nib - 24` instead of `nib - 16`.
  - M = 32 and 64 are correct.
  - Uint4 with a zero point is correct at every M.
  - `GpuBench dmlint4` reproduces it.
  - Use uint4 + zero point 8, which is also exactly Q4_0's encoding.
- **Int8 Dequantize is not fused and is slow.**
  - The graph materializes the fp16 weights into the temporary (temp = N×K×2 bytes) at about 24 GB/s.
  - Scale + zero point and ElementWiseDequantizeLinear are no better.
- **Uint4 + zero point is fused for small M.**
  - At M=1 the temporary is 0 and it runs at 250-500 GB/s.
  - At M ≥ 128 it materializes fp16 like int8, but with a faster dequant shader.
- **Per-shape algorithm choice.**
  - MHA time isn't monotonic in the key count: 1024 keys is slower than 2048 (table in section 4).
  - Compile + initialize takes 6-50 ms per shape.
- **Binding tables are written on the CPU.**
  - `IDMLBindingTable.Bind*` writes descriptors immediately, and the GPU reads them when the work executes.
  - One table rebound for each layer before the earlier layer has executed silently gives wrong results. The first prototype run got 0.17% top-1 because of this.
  - Each distinct binding needs its own table, which `DmlOperator` binding sets provide. Shared temporaries can only be rebound after a flush.

### CPU recording cost
For a 4096×4096 matvec: own dispatch 0.86 µs, DML graph record 4.6 µs, DML bind + record 7.1 µs. A DML binding set has 10 descriptors for a linear graph and 34 for MHA1. Across 252 matvecs per 8B token, DML would add about 1 ms of CPU per token. That is hidden behind the GPU while recording stays ahead, but it isn't free.

## 2. Linear layers: decode (M = 1, cold weights)
Setup:
- Weights rotate over copies totalling ≥ 512 MiB, so the 128 MiB Infinity Cache can't hold them.
- The DML graph is: Cast fp32→fp16 → Dequantize → fp16 GEMM → Cast fp16→fp32. These are the engine's fp32 activations, so the casts are part of the cost. The "fp16 io" columns drop the casts.
- Times are in µs per call.
- The int8 and uint4 planes hold the same values as the Q8_0 / Q4_0 blocks, split into a quant plane, a scale plane and (uint4) a zero-point plane.
- Errors against an fp64 reference are about 1e-3 relative (fp16 output). Own kernels are about 1e-6.

| model | shape | own F16 | DML F16 | DML F16 (fp16 io) | own Q8_0 | DML int8 dequant+GEMM | own Q4_K | DML uint4 (Q4_0) | DML uint4 (fp16 io) |
|---|---|---|---|---|---|---|---|---|---|
| 0.6B | q 2048x1024 | 10.4 | 11.8 | 9.6 | 4.7 | 93.8 | 4.0 | 4.9 | 3.1 |
| 0.6B | k/v 1024x1024 | 4.3 | 5.0 | 3.4 | 2.5 | 48.7 | 3.3 | 3.8 | 2.1 |
| 0.6B | o 1024x2048 | 13.2 | 12.4 | 10.3 | 4.9 | 93.1 | 4.0 | 4.7 | 2.9 |
| 0.6B | gate/up 3072x1024 | 13.9 | 15.7 | 13.5 | 8.5 | 138.4 | 5.0 | 5.9 | 4.1 |
| 0.6B | down 1024x3072 | 14.3 | 16.6 | 14.5 | 8.6 | 138.6 | 6.4 | 5.5 | 3.7 |
| 0.6B | head 151936x1024 | 620.0 | 621.7 | 616.8 | 330.1 | 6881.1 | 176.9 | 179.4 | 176.3 |
| 8B | q/o 4096x4096 | 76.2 | 70.9 | 68.7 | 38.2 | 712.3 | 25.4 | 29.0 | 26.3 |
| 8B | k/v 1024x4096 | 26.6 | 21.5 | 19.3 | 10.9 | 183.3 | 7.6 | 7.7 | 5.8 |
| 8B | gate/up 12288x4096 | 208.5 | 203.1 | 200.8 | 109.2 | 2120.5 | 63.2 | 64.2 | 62.1 |
| 8B | down 4096x12288 | 227.5 | 204.7 | 202.5 | 110.0 | 2121.4 | 69.5 | 62.7 | 60.3 |
| 30B-A3B | q 4096x2048 | 52.7 | 37.5 | 35.2 | 19.8 | 359.6 | 13.6 | 17.2 | 15.2 |
| 30B-A3B | k/v 512x2048 | 5.5 | 5.3 | 3.4 | 2.7 | 47.8 | 3.3 | 4.0 | 2.2 |
| 30B-A3B | o 2048x4096 | 43.2 | 37.8 | 35.7 | 20.1 | 359.9 | 14.6 | 17.7 | 15.7 |
| 30B-A3B | expert gate+up 1536x2048 | 20.9 | 16.2 | 14.1 | 8.7 | 138.4 | 5.0 | 5.7 | 3.9 |
| 30B-A3B | expert down 2048x768 | 8.2 | 11.0 | 9.1 | 3.3 | 71.5 | 3.6 | 4.8 | 3.0 |
| 30B-A3B | head 151936x2048 | 1338.2 | 1237.2 | 1232.7 | 660.2 | 13895.0 | 354.2 | 365.6 | 361.4 |

Reading:
- **Q8_0 through DML is out.** It is 15-20x slower in decode because the int8 dequant runs into a temporary at about 24 GB/s.
- **F16:**
  - The two are even on the big shapes. DML is ahead on 30B q/o (37.5 against 52.7 µs, where own F16's (128,1,1) shape is weak at K=2048) and on the 8B k/v.
  - Own F16 decode is not a target format, so this doesn't justify DML. If F16 models matter later, the cheaper fix is tuning `MatVecShape` for F16 at K=2048.
- **Uint4:**
  - DML's fused uint4 GEMV is a real fast path, within ±15% of own Q4_K at the same bytes.
  - With fp16 activations it is 10-30% faster on the small matrices. That is mostly the two Cast dispatches, so it shows DML's GEMV has less per-dispatch overhead than ours on small shapes.
  - Our models are Q4_K_M, which DML can't express. For a Q4_0 GGUF, an own Q4_0 matvec (simpler than Q4_K) is the expected match.
- The MoE expert matvecs run as one dispatch over all (token, expert) pairs through a slot table. DML has no gather-GEMM, so every expert would be a separate dispatch with a separate binding. That rules DML out for routed experts regardless of format.

## 3. Linear layers: prefill GEMM
Times in ms per call.

#### M = 128
| model | shape | own F16 | DML F16 | DML F16 (fp16 io) | own Q8_0 | DML int8 dequant+GEMM | own Q4_K | DML uint4 (Q4_0) | DML uint4 (fp16 io) |
|---|---|---|---|---|---|---|---|---|---|
| 0.6B | q 2048x1024 | 0.087 | 0.079 | 0.074 | 0.078 | 0.165 | 0.085 | 0.090 | 0.085 |
| 0.6B | k/v 1024x1024 | 0.078 | 0.045 | 0.041 | 0.077 | 0.088 | 0.084 | 0.051 | 0.047 |
| 0.6B | o 1024x2048 | 0.165 | 0.078 | 0.073 | 0.152 | 0.164 | 0.165 | 0.089 | 0.085 |
| 0.6B | gate/up 3072x1024 | 0.092 | 0.118 | 0.085 | 0.085 | 0.246 | 0.085 | 0.134 | 0.129 |
| 0.6B | down 1024x3072 | 0.249 | 0.109 | 0.105 | 0.242 | 0.238 | 0.246 | 0.126 | 0.121 |
| 8B | q/o 4096x4096 | 0.538 | 0.559 | 0.547 | 0.512 | 1.247 | 0.539 | 0.642 | 0.634 |
| 8B | k/v 1024x4096 | 0.340 | 0.143 | 0.137 | 0.330 | 0.315 | 0.345 | 0.166 | 0.160 |
| 8B | gate/up 12288x4096 | 1.599 | 1.459 | 1.444 | 1.319 | 3.530 | 1.401 | 1.743 | 1.728 |
| 8B | down 4096x12288 | 1.549 | 1.634 | 1.617 | 1.525 | 3.677 | 1.613 | 1.902 | 1.867 |
| 30B-A3B | q 4096x2048 | 0.294 | 0.276 | 0.270 | 0.256 | 0.621 | 0.272 | 0.319 | 0.312 |
| 30B-A3B | k/v 512x2048 | 0.150 | 0.046 | 0.041 | 0.151 | 0.088 | 0.163 | 0.051 | 0.047 |
| 30B-A3B | o 2048x4096 | 0.343 | 0.271 | 0.265 | 0.326 | 0.614 | 0.353 | 0.314 | 0.308 |
| 30B-A3B | expert gate+up 1536x2048 | 0.172 | 0.116 | 0.084 | 0.162 | 0.246 | 0.164 | 0.133 | 0.128 |
| 30B-A3B | expert down 2048x768 | 0.063 | 0.060 | 0.057 | 0.059 | 0.126 | 0.064 | 0.069 | 0.065 |

#### M = 512
| model | shape | own F16 | DML F16 | DML F16 (fp16 io) | own Q8_0 | DML int8 dequant+GEMM | own Q4_K | DML uint4 (Q4_0) | DML uint4 (fp16 io) |
|---|---|---|---|---|---|---|---|---|---|
| 0.6B | q 2048x1024 | 0.270 | 0.275 | 0.261 | 0.265 | 0.360 | 0.275 | 0.286 | 0.273 |
| 0.6B | k/v 1024x1024 | 0.130 | 0.156 | 0.149 | 0.132 | 0.200 | 0.137 | 0.161 | 0.154 |
| 0.6B | o 1024x2048 | 0.260 | 0.317 | 0.312 | 0.258 | 0.412 | 0.271 | 0.331 | 0.318 |
| 0.6B | gate/up 3072x1024 | 0.339 | 0.372 | 0.355 | 0.338 | 0.501 | 0.359 | 0.388 | 0.372 |
| 0.6B | down 1024x3072 | 0.385 | 0.452 | 0.438 | 0.390 | 0.580 | 0.408 | 0.471 | 0.452 |
| 8B | q/o 4096x4096 | 1.827 | 1.857 | 1.821 | 1.635 | 2.527 | 1.735 | 1.931 | 1.904 |
| 8B | k/v 1024x4096 | 0.521 | 0.806 | 0.786 | 0.516 | 0.973 | 0.541 | 0.830 | 0.804 |
| 8B | gate/up 12288x4096 | 4.608 | 5.104 | 5.013 | 4.181 | 7.155 | 4.444 | 5.393 | 5.295 |
| 8B | down 4096x12288 | 5.265 | 5.362 | 5.293 | 4.897 | 7.407 | 5.192 | 5.638 | 5.559 |
| 30B-A3B | q 4096x2048 | 0.959 | 0.952 | 0.926 | 0.820 | 1.297 | 0.868 | 0.996 | 0.970 |
| 30B-A3B | k/v 512x2048 | 0.174 | 0.168 | 0.158 | 0.167 | 0.211 | 0.177 | 0.177 | 0.165 |
| 30B-A3B | o 2048x4096 | 1.069 | 1.058 | 1.037 | 1.022 | 1.409 | 1.079 | 1.099 | 1.077 |
| 30B-A3B | expert gate+up 1536x2048 | 0.273 | 0.473 | 0.344 | 0.259 | 0.602 | 0.275 | 0.491 | 0.478 |
| 30B-A3B | expert down 2048x768 | 0.193 | 0.208 | 0.197 | 0.196 | 0.274 | 0.205 | 0.218 | 0.206 |

Reading:
- **At M=512 the own fused-dequant GEMM is the same speed as DML's fp16 GEMM or faster, for every format.** DML F16 GEMM runs at 8-10 TFLOPS. `AllowHalfPrecisionComputation` changed nothing in the phase 0 spike, and no fp16-rate metacommand appears.
- **At M=128 DML wins by 1.7-3.3x wherever n_out ≤ 1536:** k/v, 0.6B o/down, the 30B expert gate+up.
  - This is an own-kernel occupancy problem. M=128 with the 64×128 tile gives (n_out/128)×2 thread groups: 16 for n_out=1024, on 60 CUs.
  - The engine's default prefill batch is 256, so M=128-256 chunks and the remainders of short prompts hit it.
  - Quick check with a fixed tile (`BENCH_GEMM_TILE`, 8B Q4_K at M=128):

    | tile | k/v | q/o | down |
    |---|---|---|---|
    | default | 0.345 | 0.539 | 1.613 |
    | 32×64 | 0.209 | | |
    | 32×128 | | 0.494 | 1.470 |

  - So choosing the tile by thread-group count, plus split-K for small n_out, should close most of the gap to DML F16's 0.143 ms while keeping 4-bit weights. **Recommendation: fix the own GEMM tile selection (and add split-K) rather than route these shapes through DML**, which would need an fp16 or Q4_0 copy of the weights.
  - **Done:** `GpuKernels.ChooseGemmTile` now picks the tile by group count and splits K (`gemm_reduce.hlsl`, fixed summation order). 8B Q4_K at M=128: k/v 0.44 → 0.13 ms, q/o 0.69 → 0.40 ms, down 1.8 → 1.1 ms (`GpuBench gemmtune`, same run). k/v is now at DML F16's speed.

## 4. Prefill attention
Causal GQA over the fp16 KV cache, 8B heads (32 q / 8 kv × 128), ms per pass. Own = `attn.hlsl` + `attn_combine.hlsl` (split-K flash-decoding). DML = MultiheadAttention1 fp16 with a Boolean mask over [queries, keys]. DML matches own to about 1e-3 relative (fp16 output).

| queries @ pos0 (keys) | own | DML MHA1 | DML compile+init | DML temp |
|---|---|---|---|---|
| 256 @ 0 (256) | 0.62 | 0.98 | 37 ms | 37 MiB |
| 256 @ 256 (512) | 1.87 | 2.73 | 14 ms | 66 MiB |
| 256 @ 512 (768) | 3.08 | 2.31 | 6 ms | 95 MiB |
| 256 @ 768 (1024) | 4.35 | 6.62 | 7 ms | 124 MiB |
| 256 @ 1024 (1280) | 5.94 | 3.66 | 8 ms | 153 MiB |
| 256 @ 1536 (1792) | 8.67 | 4.99 | 11 ms | 211 MiB |
| 256 @ 1792 (2048) | 10.03 | 3.74 | 13 ms | 241 MiB |
| 256 @ 2816 (3072) | 15.31 | 5.35 | 18 ms | 357 MiB |
| 256 @ 3840 (4096) | 20.61 | 8.08 | 22 ms | 474 MiB |
| 256 @ 5888 (6144) | 31.28 | 12.76 | 33 ms | 707 MiB |
| 256 @ 7936 (8192) | 42.04 | 16.74 | 45 ms | 940 MiB |
| 512 @ 0 (512) | 2.50 | 5.39 | 7 ms | 122 MiB |
| 512 @ 1536 (2048) | 18.57 | 7.40 | 22 ms | 442 MiB |
| 512 @ 3584 (4096) | 39.99 | 15.36 | 39 ms | 868 MiB |

0.6B (16/8) and 30B-A3B (32/4) scale the same way: at 512 @ 1536, 10.0 / 17.0 ms own against 3.7 / 8.0 ms DML.

What the numbers say:
- Own attention runs at about 0.8 TFLOPS in long prefill. DML runs at about 2 TFLOPS even though it computes the full masked rectangle.
- At 8K context, own attention alone costs about 42 ms per layer per 256-token chunk, which is more than all of that layer's GEMMs.
- The DML temporary grows with queries × keys: about 0.9 GiB at 256 × 8K.

### Prototype: `DLLM_DML_ATTENTION=<min keys>` (superseded, see the next section)
- **Code:**
  - `Gpu/Dml/DmlAttention.cs`.
  - `GpuKernels.DmlAttention` hook in `AttentionPass`.
  - `Shaders/attn_mask.hlsl`, which writes the causal mask on the GPU.
  - Knob in `EnvKnobs`. `ModelBuilder` enables DML on the device only when the knob is set.
- **Graph:** Cast(fp32 Q → fp16) → MHA1 (K/V read in place from the fp16 cache, Boolean mask) → Cast(fp16 → fp32) into the `Att` buffer.
- **Shape caching:**
  - Query rows are padded to multiples of 64 and keys to multiples of 256, bounded by the buffers. That keeps the number of compiled shapes small.
  - Every shape shares one temporary. It is grown with a flush first.
  - Each shape has 48 binding sets, one per distinct binding (layer).
- **Scope:** used for passes with n ≥ 16 and pos0 + n ≥ min keys. Decode and short prompts stay on the own kernel.

End to end, Qwen3-8B Q4_K_M, all on the GPU, `--ctx 8192`, default batch 256, prompt tok/s. Each cell is 2 alternated runs (identical to ±0.3%). The DML compile time is included:

| prompt tokens | own | DML ≥ 1536 keys | change |
|---|---|---|---|
| 1016 | 505 | 505 | 0 (not used) |
| 1980 | 440 | 488 | **+11%** |
| 3966 | 335 | 478 | **+43%** |
| 7888 | 227 | 382 | **+68%** |

Decode tok/s is unchanged (67 / 63 / 55 / 45 at those contexts), because decode attention stays on the own kernel.

Qwen3-30B-A3B Q4_K_M, 3966-token prompt, all on the GPU:
- Own: 238 prompt tok/s. A first cold run read 95 tok/s from a cold page cache, so the warm run is the comparison.
- DML: 330 tok/s in both runs, **+39%**.
- Decode is unchanged at 39-41 tok/s.

**Parity** (`dllm parity`, 8B, llama-perplexity reference at `-c 4096`, 2 chunks, 4094 positions):

| | top-1 | KL mean | KL median | max \|dlogp\| | wall time |
|---|---|---|---|---|---|
| own | 95.24% | 5.32e-3 | 3.75e-3 | 8.46 | 36.2 s |
| DML ≥ 1536 | 95.19% | 5.33e-3 | 3.77e-3 | 8.57 | 27.6 s |

The difference is in the noise. Q is rounded to fp16 for every DML pass, where the own path rounds only batches under 64 tokens.

**Before it could become a default:**
- The planner doesn't count the DML temporary (up to about 1 GiB at 8K context with a 256 batch). It would need a scratch reservation, or a cap on queries × keys per pass.
- 6-50 ms of compile per new shape at first use. There are at most about ctx/256 × 4 shapes.
- The per-shape performance cliff at 1024 keys, so the threshold must stay ≥ about 1.3K.
- It depends on DirectML.dll's algorithm choice, which may change between driver and DML versions. It needs re-measuring on other GPUs.
- A good own flash-attention kernel (LDS-tiled Q·K, causal tile skipping) should beat both. The own kernel runs at 0.8 TFLOPS against a 16 TFLOPS fp32 peak.

### Default since 2026-12-09 (`--dml-attention auto`)
The prototype became a default-on feature; [design.md](../design.md#directml-prefill-attention) has the rules. What changed against the prototype, and why:
- **VRAM is planned.** The planner reserves the temporary of the largest pass plus its mask, using the sizes DirectML reports when it compiles those shapes at plan time (about a millisecond each, nothing allocated). Weights come first: Auto only takes VRAM the plan leaves over, steps the row cap down (256 → 128 → 64) when that is short, and otherwise turns DML attention off. `on` reserves it like weights. `dllm plan` shows it.
- **The engine's graph needs a third of the bare operator's temporary.** Cast → MHA1 → Cast reports 300 MiB at 256 × 8192 (8B heads), where the bare MHA1 above reported 940 MiB. Reserved at 8K context: 308 MiB on 8B, 292 MiB on 30B-A3B; 158 MiB at 4K.
- **Shapes.** A sweep of rows × keys (`GpuBench dmlsweep`, 8B heads, ms per pass, own kernel at the same causal position):

  | rows | 1024 | 1536 | 1792 | 2048 | 3072 | 4096 | 6144 | 8192 keys |
  |---|---|---|---|---|---|---|---|---|
  | 32 own / DML | 1.05 / 1.55 | 1.75 / 2.44 | 1.82 / 1.51 | 2.14 / 2.11 | 2.30 / 2.64 | 4.09 / 4.56 | 5.53 / 8.26 | 6.04 / 18.68 |
  | 64 | 4.95 / 15.67 | 3.94 / 12.12 | 5.03 / 15.77 | 7.06 / 4.92 | 4.02 / 2.33 | 5.39 / 3.39 | 8.05 / 4.71 | 10.86 / 6.57 |
  | 128 | 2.48 / 3.68 | 4.05 / 4.87 | 4.61 / 6.30 | 5.33 / 3.45 | 7.97 / 4.31 | 11.01 / 5.73 | 15.92 / 7.80 | 21.30 / 11.06 |
  | 256 | 4.38 / 5.67 | 7.37 / 5.28 | 8.72 / 5.23 | 10.15 / 3.84 | 15.42 / 5.50 | 20.72 / 8.03 | 31.51 / 12.81 | 42.32 / 17.51 |

  So: no DML below 64 queries; key buckets start at 2048 (faster than 1024-1792 at 128 and 256 rows, which also avoids the 1024-key cliff); 64-row passes only from 3072 keys; keys are rounded to 512 (13 shapes for an 8K prompt). Rows are powers of two up to 256: per row, 256-row passes are 20% faster than 128 at 8K keys.
- **First use.** Compiling a shape takes about 1 ms. The prototype initialized each shape on an isolated list and waited for it, behind the queued prefill work, and grew the temporary with a flush: 1.83 s for the 13 shapes of an 8K prompt (`DLLM_PROFILE` section `dml-attention.build`). The initializer is now recorded into the open list ahead of the first pass (with descriptors of its own) and the temporary is allocated once at its planned size: 150 ms for the 13 shapes, included in the numbers below.
- **Robustness.** Any DML failure but device loss logs one warning and falls back to the own kernel; recovery from device loss builds a new instance; shapes whose temporary exceeds the reservation run on the own kernel.

End to end, all layers on the GPU, `--ctx 8192`, batch 256, `-n 64`, prompt tok/s (two alternated runs each, final code; the 1K and 30B rows are from the run before the first-use fix). Another agent shared the GPU and its VRAM, so single runs dip: decode tok/s, which DML does not touch, matched where both runs were undisturbed (8B: 65 / 63 at 2K, 44 / 45 at 8K) and varied 20-70 otherwise.

| model | prompt tokens | own | DML (default) | change |
|---|---|---|---|---|
| 8B | 1018 | 467 / 408 | 393 / 417 | not used (below 1536 keys) |
| 8B | 2016 | 420 / 435 | 480 / 489 | **+14%** |
| 8B | 4009 | 289 / 286 | 411 / 479 | **+42-68%** |
| 8B | 7994 | 212 / 210 | 401 / 335 | **+60-89%** |
| 30B-A3B | 1018 | 169 / 165 | 170 / 167 | not used |
| 30B-A3B | 2016 | 191 / 198 | 206 / 205 | **+6%** |
| 30B-A3B | 4009 | 182 | 234 | **+29%** |

The 30B runs cap the expert cache at 3600 slots (`--expert-slots`, both modes) because the other process took several GB of VRAM during the runs; its 8K runs and the second 4K pair ran with video memory over budget (demoted to system memory: 62 against 74 tok/s) and are not comparable. The 30B plan at 8K context keeps the cache (3971 slots, est. 98% hit rate) and reserves 292 MiB for DML, within the 2% decode-estimate tolerance.

Parity at `-c 4096` (same reference as above): own 95.24% top-1, KL mean 5.321e-3, median 3.752e-3, max |dlogp| 8.46, 47.5 s; DML default 95.24%, 5.318e-3, 3.778e-3, 8.46, 40.8 s.

## 5. Recommendations
1. **Keep own kernels for all linear layers** in every GGUF type the GPU supports: Q8_0, Q4_K, Q6_K, F16. DML has no fused path for int8 and can't express K-quants. Its fp16 GEMM doesn't beat the own fused-dequant GEMM at M=512.
2. **Fix the own GEMM's small-n_out occupancy at M ≤ 256** (tile choice by thread-group count, split-K). Done, see section 3. DML F16 showed the headroom there: 1.7-3.3x on k/v, o and down at M=128.
3. **Prefill attention:** done as (a): DML attention is on by default with a planned VRAM reservation (previous section). (b) remains the long-term goal: an own tiled flash-attention for prefill, benchmarked against DML (no VRAM reservation, no per-shape setup, no DML dependency).
4. **Q4_0 GGUFs:** an own Q4_0 matvec/GEMM is the simpler path. DML's uint4 GEMV only matches own Q4_K.
5. **Vortice:** add the missing operator descriptions (MatrixMultiplyIntegerToFloat, Quantize, ...) and fix `CalculateMinimumImpliedSize` for 4-bit types on a branch, if they are ever needed. Nothing here depends on them.
6. **No download of an 8B Q8_0 or F16 model was needed:** the kernel tables already rule DML out for those formats.

## Code added
- `src/DirectLLM/Gpu/Dml/DmlOperator.cs`: a compiled DML operator or graph with N binding sets, an optional shared temporary, and recording into the engine's command list.
- `src/DirectLLM/Gpu/Dml/DmlLinear.cs`: the Cast → Dequantize (int8 / int4 / uint4 + zp / elementwise) → GEMM → Cast graph, used by the benchmark.
- `src/DirectLLM/Gpu/Dml/DmlAttention.cs`, `Shaders/attn_mask.hlsl` and `GpuKernels.Dml.cs`: the prefill attention (default since 2026-12-09).
- `tools/GpuBench/DmlBench.cs`: the `dmlinfo`, `dmllinear`, `dmlint4`, `dmlmha`, `dmlsweep` and `dmlrecord` sections. `BENCH_GEMM_TILE` and `GpuKernels.GemmTileOverride` are the tuning hook.
