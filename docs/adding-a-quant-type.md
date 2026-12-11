# Adding a quant type

How to make DirectLLM read weights of a new GGML type. The low-bit types (Q4_1 to MXFP4) were added this way: the CPU in 5c78c87, the GPU in 4d05194, parity in 28e986d. The design is in [Low-bit quant types](design.md#low-bit-quant-types). Weights stay in GGUF's block layout on both devices: no repack.

## Where a type is decided

A type is supported where these lists say so. `QuantConsistencyTests.PredicatesAgree` checks that they agree, so a type added to some of them fails the build's tests instead of throwing at run time:

| Place | What it says |
|---|---|
| `Gguf/GgmlType.cs` | The enum value (ggml's type id), `GgmlTypeInfo`: block size and bytes per block |
| `Quant/Dequant.cs` | `IsSupported`, and the scalar dequantization, operation for operation as ggml's `dequantize_row_*` |
| `Cpu/VecDot.cs`, `VecDot.LowBit.cs` | `HasDirect`, the AVX2 dot against quantized activations and its scalar twin (`DotScalar`) |
| `Quant/ActivationQuant.cs` | `VecDotType`: what the activations are quantized to for the dot, as ggml's `vec_dot_type` (Q8_0 for 32-element blocks, Q8_K for 256-element ones) |
| `Gpu/GpuKernels.MatMul.cs` | `SupportsMatMul` (`IsLowBit` for the types of `matvec_wtype.hlsl`), `MatVecInfo` (file, work unit, `WTYPE`), `MatVecShape` |
| `Gpu/GpuKernels.Moe.cs` | `SupportsExperts`: the expert kernels |
| `Gpu/GpuBlocks.cs` | `GpuWeight.StoredType`: a type the GPU stores as another (BF16 widened to F32, Q4_0 converted to Q8_0) |
| `Gpu/Shaders/mv_wtype.hlsl`, `gemm_body.hlsl` | The `WTYPE` branches; an unknown `WTYPE` is a compile error |

## Steps

1. **Geometry.** Add the type to `GgmlTypeInfo` (block size and bytes) if it is not there.
2. **CPU.** Dequantize in `Dequant` bit-exactly with ggml, then the AVX2 dot in `VecDot.LowBit.cs` with its scalar twin, and the activation type in `ActivationQuant.VecDotType`. Lookup tables come from llama.cpp's `ggml-common.h`: extend `tools/gen_iq_tables.py`, which writes `Quant/IqTables.cs` and `Gpu/Shaders/iq_tables.hlsl` together.
3. **Golden data.** Add the type to `tests/DirectLLM.Tests/Data/gen_quant_golden.c` (built against llama.cpp's ggml) and regenerate `quant_golden.bin`: random blocks, ggml's dequantized values and its `vec_dot`. `QuantGoldenTests` then checks the dequantization bit for bit and both dots within 2e-5 relative.
4. **GPU matvec.** Write `mv_<type>.hlsl`, the row code (one block per call, or 64-element units for 256-element blocks), and add its `WTYPE` branch to `mv_wtype.hlsl`; byte loads come from `wload_bytes.hlsl`, 16-level tables and sign helpers from `quant_lowbit.hlsl`. `matvec_wtype.hlsl` and `matvec_expert.hlsl` include the same row code, so the expert matvec comes with it.
5. **GPU GEMM.** Add the type's `dequant8` branch (8 elements per call) to `gemm_body.hlsl`, which the dense and the expert GEMMs share, and include the helpers only for the types that use them: merely declaring unused helpers in the GEMM made it about 20% slower once.
6. **Dispatch.** Add the type to `IsLowBit` (or give it its own matvec file in `MatVecInfo`), and to `SupportsExperts` if the expert kernels cover it. Tune `MatVecShape` with `tools/GpuBench` if the default shape is slow.
7. **Tests.**
   - `QuantRandom` (TestSupport) makes random valid blocks of the type; `GpuKernelTests` and `ExpertKernelsMatchReference` then check the matvec, GEMM and expert kernels against the CPU reference, and `QuantConsistencyTests` the lists and a synthetic model with every type (`SyntheticModels.Qwen3QuantMix`).
   - Parity on a real model: quantize Qwen3-0.6B with `llama-quantize` (imatrix from `parity_corpus.txt`) into `<models>\qwen3-0.6b-quants` and add it to `QuantParityTests`, with bounds that scale with the bit width (llama.cpp against itself with flash attention on and off is the yardstick).
8. **Docs.** The quant-type lists in `design.md` (goals and low-bit section) and the three READMEs, the parity line, and the "not supported" limit if the type was listed there.

A type the CPU runs needs a GPU kernel too, directly or through `StoredType` (`PredicatesAgree` checks it): a model whose layers fit in VRAM should not fall back to the CPU for one tensor.
