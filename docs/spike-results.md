# Phase 0 GPU spike: results and decisions

Machine: AMD Radeon RX 6800 16 GB (RDNA2, 60 CU, 128 MiB Infinity Cache, ~512 GB/s GDDR6, ~16.2 fp32 TFLOPS), Ryzen 7 5700X, PCIe 4.0, Windows 11.
DXGI budget 15569 MiB. dxcompiler 1.9 (Vortice.Dxc.Native 1.0.5). Timestamp frequency 100 MHz.

Reproduce: `dotnet run -c Release --project tools/GpuSpike -- [--quick] [--only upload,matvec,stream,gemm,hog,timing] [--debug] [--adapter N] [--out file.md]`.
Full raw output of the run these numbers come from: [`spike-raw-rx6800.md`](spike-raw-rx6800.md) (all 23 matvec variants x 4 sizes x 3 layouts).

Every GPU result was checked against a scalar C# reference (llama.cpp dequant code ported verbatim, fp64 accumulation) on random but valid blocks. All custom kernels: max relative error (max abs error / max |y|) <= 4e-6. DirectML fp16 GEMM: ~1e-3 (fp16 output).

## Headline numbers

| what | result |
|---|---|
| Q8_0 matvec, best | **~490 GB/s** cold (96% of peak) on 12288x4096; ~500 GB/s on the 151936x1024 LM head |
| Q4_K matvec, best | **~410 GB/s** cold (80%) on 12288x4096; ~380 GB/s on 151936x1024 |
| Infinity Cache ("hot", same weights every call) | up to 1.1-1.2 TB/s effective |
| Matvec launch floor | ~25-40 µs for a 4096x4096 matvec incl. barrier (small matrices are latency-, not bandwidth-bound) |
| Own Q4_K GEMM (fp32 acc) | 9-11.4 TFLOPS at M=512; 5-8.8 TFLOPS at M=64 |
| DirectML fp16 GEMM | 8-9.7 TFLOPS; same as own kernel at M=512, faster only at M=64 |
| PCIe upload | 14.2 GB/s GPU copy, 16-17 GB/s CPU memcpy into WC memory; 7.5 GB/s when done back to back |
| Shader reading weights in system memory | 13.9 GB/s (= PCIe rate) |
| Shader compile | 43-310 ms per kernel uncached; 0.8 ms from the disk cache |
| Longest single dispatch | 5.7 ms (GEMM M=512, 4096x12288) |

Decode estimate: Qwen3-8B Q4_K_M streams ~4.7 GB of weights per token; at ~400 GB/s that is ~12 ms/token (~80 tok/s) before attention and overheads.

## Matvec (decode)

`y[o] = sum_i W[o,i] x[i]`, W in GGUF row layout, fp32 x/y. One kernel driver (`matvec_main.hlsl`) parameterized by:
- `TPR` threads cooperating on a row group (1 = one thread per row),
- `NR` rows per thread: each thread accumulates NR rows so every activation it loads from cache is reused NR times,
- `RPG` row groups per thread group,
- `USE_WAVE` reduction by `WaveActiveSum` instead of a groupshared tree.

"Cold" rotates over weight copies totalling >= 384 MiB so the 128 MiB Infinity Cache cannot hold them, which is the real decode situation. Selected rows (GB/s cold, sizes n_out x n_in):

| variant | Q8_0 GGUF 12288x4096 | Q8_0 repacked 12288x4096 | Q4_K 12288x4096 | Q4_K 4096x12288 | Q4_K 151936x1024 |
|---|---|---|---|---|---|
| one thread per row | 327 | 33 | 241 | 203 | 189 |
| TPR 64 NR 1 (tree) | 413 | 403 | 221 | 192 | 165 |
| TPR 64 NR 4, 64 threads (tree) | **486** | 302 | **406** | **383** | 223 |
| TPR 64 NR 4, 64 threads (wave) | 486 | 301 | 417 | 387 | 229 |
| TPR 32 NR 4 x4, 128 threads (tree) | 446 | 188 | 409 | 344 | **379** |
| TPR 128 NR 4 (tree) | 485 | 467 | 335 | 363 | 131 |
| TPR 256 NR 4 (wave) | 495 | 495 | 248 | 357 | 81 |

Findings:
1. **Rows per thread is the big lever.** NR=1 kernels are bound by activation loads and ALU, not DRAM (Q4_K NR=1 tops out at ~220 GB/s). NR=4 nearly doubles Q4_K and lifts Q8_0 to the bandwidth limit.
2. **Reduction style does not matter**: the groupshared tree and `WaveActiveSum` are within noise everywhere. Decision: groupshared tree (no wave-size dependence), as the design already assumed.
3. **One thread per row loses** (1.5-2x slower; 10x slower on the repacked layout because neighbouring threads read 4 KB apart). Rejected.
4. **Q8_0 VRAM layout: keep the GGUF 34-byte blocks.** Aligned dword loads plus 16-bit funnel shifts reach the same ~490 GB/s as the repacked 4-byte-aligned SoA layout, and are more robust across variants (the repacked layout loses with small TPR*NR because its scales live far from the quants). The same technique should carry over to Q6_K (210 bytes, also 2 mod 4); repacking stays an option but is not needed.
5. **Q4_K** is still ~20% below peak; it is ALU/L1-bound (nibble unpack, scale decode, activation loads). Next steps if needed: NR=8, precomputed per-32 activation sums, fp16 activations, or llama.cpp's integer-dot approach (Q8_1-quantized activations).
6. The best TPR depends on the row length in work units: Q4_K units are 64 values, so n_in=1024 has only 16 units per row; TPR=32 NR=4 with 4 row groups per 128-thread group wins there (379 GB/s) while TPR 64-256 collapse. Q8_0 units are 32 values and saturate with TPR 32-128.

Recommended defaults for phase 2:
- Q4_K: TPR=64, NR=4, 64 threads per group; for n_in/64 < 64 work units use TPR=32 (or 16), NR=4, RPG=4.
- Q8_0: TPR=64, NR=4, 64 threads (GGUF layout); TPR=128 NR=4 for very long rows.
- Pick per shape with a tiny table (n_in -> TPR), not per device, until another GPU says otherwise.

## Upload and system-memory weights

| size | method | CPU memcpy GB/s | GPU copy GB/s | sequential total GB/s |
|---|---|---|---|---|
| 64 MiB | custom heap WC/L0 (UAV-capable) | 17.1 | 14.2 | 7.6 |
| 64 MiB | UPLOAD heap | 17.2 | 14.2 | 7.6 |
| 256 MiB | custom heap WC/L0 | 16.0 | 14.2 | 7.4 |
| 256 MiB | UPLOAD heap | 16.2 | 14.2 | 7.5 |
| 256 MiB | readback (VRAM -> READBACK heap -> host) | 15.3 | 13.9 | - |

(The 64 MiB readback row in the raw file shows 1.1 GB/s CPU: first-touch page faults of the managed destination array; ignore.)

Q4_K 12288x4096 matvec with weights in a custom-heap (WC, L0) buffer: **13.9 GB/s reading directly from the shader**, 13.8 GB/s for CopyBufferRegion into a VRAM window + matvec. Both are the PCIe limit.

Recommendations:
- The two upload methods are identical in speed. Use the custom-heap WC/L0 buffer (`GpuBufferKind.HostVisible`) as the one staging type: it is also UAV/SRV-capable, so a shader can read it in place.
- Sequential memcpy-then-copy halves throughput. For model load, double-buffer in chunks (CPU fills chunk n+1 while the GPU copies chunk n) to approach ~14 GB/s; an 8B Q4_K_M model then loads in ~0.35 s + file read time.
- For streamed weights in decode (each weight read once per token), a matvec can read the host buffer directly; no VRAM window needed. Prefill GEMMs re-read weights per tile, so they still need the copy (NaiveDiffusion measured 4x slower otherwise). PCIe caps a fully streamed layer at ~14 GB/s, ~30x slower than VRAM: streaming is a capacity fallback, not a speed path.

## Prefill GEMM and DirectML

`Y[M,N] = X[M,K] W[N,K]^T`. Own kernel (`gemm_q4_k.hlsl`): 256 threads, BMxBN output tile, K step of 32 (one Q4_K sub-block = one scale/min pair), X and dequantized W staged in groupshared memory, fp32 accumulate. DirectML: `GeneralMatrixMultiply` on fp16 X/W/Y, W = the same weights dequantized to fp16 (3.6x the bytes of Q4_K), TransformB = Transpose, inputs bound at execute (not owned by DML).

| shape (M, N, K) | own best (tile) | ms | TFLOPS | DML fp16 ms | DML TFLOPS |
|---|---|---|---|---|---|
| 64, 4096, 4096 | 64x64 | 0.43 | 5.0 | 0.27 | 8.0 |
| 512, 4096, 4096 | 64x128 | 1.86 | 9.2 | 1.92 | 9.0 |
| 64, 12288, 4096 | 64x128 | 0.73 | 8.8 | 0.86 | 7.5 |
| 512, 12288, 4096 | 128x128 | 4.54 | 11.4 | 5.31 | 9.7 |
| 64, 4096, 12288 | 64x64 | 1.26 | 5.1 | 0.79 | 8.1 |
| 512, 4096, 12288 | 64x128 | 5.54 | 9.3 | 5.68 | 9.1 |

`ExecutionFlags.AllowHalfPrecisionComputation` changed nothing (no fp16-rate path or metacommand appears to be used on this driver). Errors: own kernel <= 4e-6 relative, DML ~1e-3 (fp16 output).

Mixed command list (own GEMM -> DML GEMM -> own GEMM, one submission): works; both own results are correct and bit-identical. What had to be re-done after the DML dispatch:
- `SetDescriptorHeaps` is set by DML (its binding table lives in a shader-visible heap); custom kernels use only root constants and root SRV/UAV GPU addresses, so the heap can simply stay set.
- The compute root signature and PSO must be set again: `GpuDevice.RecordDml` calls `InvalidateComputeState()` and the next `Dispatch` re-binds both lazily. Root constants and root descriptors are re-set on every dispatch anyway.
- Buffers DML touches must be in UNORDERED_ACCESS (the device transitions them), and a UAV barrier is needed before consumers.

Decision: **DirectML GEMM is not worth it for v1.** At prefill sizes (M=512) the own fused-dequant kernel matches or beats it while reading 4-bit weights; DML only wins at M=64 with small N (0.27 vs 0.43 ms), and would need a resident fp16 copy of every weight (3.6x VRAM). Keep `DmlGemm` in the foundation for the phase 6 revisit (e.g. small-M prefill, or if a driver exposes a fast metacommand), but plan nothing on it. Own GEMM next steps: 8x8 per thread register tiles, double-buffered LDS, choose tile by M (64x64 for M <= 64, 64x128/128x128 for M >= 512).

## TDR and timing

- Longest single dispatch: 5.7 ms (GEMM M=512, N=4096, K=12288). One Qwen3-8B layer of 512-token prefill is ~7 GEMMs, ~30 ms: per-layer submission as planned keeps each Execute far below the ~2 s TDR limit; even 8 layers per submission is safe. Matvecs are 25-400 µs.
- No TDR, device removal or hang occurred in any run, including the debug-layer run.
- Timestamps: `GpuDevice.Time()` regions are bracketed by global UAV barriers. Even so, a region can come out **one dispatch short** on this driver (a lone 0.42 ms M=64 GEMM read as 0.006 ms; wall-clock slope confirmed 0.42 ms per dispatch). A one-thread "fence" dispatch before the timestamp and resolving queries in a separate submission did not fix it. All benchmark numbers therefore time many iterations per region (error <= 1/iterations). For per-layer profiling in the engine, treat region times as +-1 dispatch, or time N layers per region.

## Vortice / environment notes

- No binding gaps hit: D3D12 root signature 1.1, root descriptors, query heaps, `ResolveQueryData`, custom heap properties, residency (`MakeResident`, `SetResidencyPriority`), DXGI budget, DirectML GEMM / binding tables / initializer and Vortice.Dxc (`IDxcCompiler3`, `IDxcVersionInfo2`) are all bound.
- Wart: `ID3D12GraphicsCommandList.SetComputeRoot32BitConstants<T>(index, ReadOnlySpan<T>, destOffset)` treats `destOffset` as bytes (divides by 4) while the other overloads take dwords. The foundation calls the raw pointer overload.
- `CreateDXGIFactory2(debug: true)` fails with DXGI_ERROR_SDK_COMPONENT_MISSING without the Windows "Graphics Tools" optional feature; the device now falls back to a normal factory (and to a non-debug DML device if DirectML.Debug.dll is missing). D3D12 debug-layer messages are not captured yet (no `ID3D12InfoQueue1` callback).
- Building from a git worktree: `Directory.Build.props` resolves `VorticeRoot` relative to the checkout, so worktree builds need `VorticeRoot=C:\Users\asaka\Source\Vortice.Windows\src\` in the environment.
- dxcompiler.dll + dxil.dll load from `runtimes\win-x64\native` (Vortice.Dxc's resolver); `Directory.Build.targets` only strips the DirectML runtimes, so the dxc tree is copied for every RID (harmless, could be trimmed).

## The `DirectLLM.Gpu` foundation (API for phase 2)

Files: `src/DirectLLM/Gpu/{GpuDevice,GpuBuffer,ShaderCompiler,ComputeKernel,DmlGemm,GpuExceptions}.cs`, `Gpu/Shaders/{common,matvec_main,matvec_q8_0,matvec_q4_k,gemm_q4_k}.hlsl`.

```csharp
using var gpu = new GpuDevice(new GpuDeviceOptions { AdapterIndex = -1, DebugLayer = false, EnableDirectML = true });
GpuDevice.EnumerateAdapters();                       // high-performance order, WARP flagged
(ulong usage, ulong budget, ulong shared) = gpu.VideoMemory();
using IDisposable hog = gpu.HoldVideoMemory(8UL << 30); // simulate a smaller card

// Buffers: Device (VRAM, UAV), HostVisible (WC/L0 custom heap, mapped, UAV), Upload, Readback.
// Size rounded to 16, < 4 GiB enforced, allocation failures -> OutOfVideoMemoryException.
GpuBuffer w = gpu.CreateBuffer(bytes, GpuBufferKind.Device, "blk.0.ffn_up");
gpu.Upload(w, span);                                 // sync; staging in 64 MiB chunks
float[] y = gpu.Readback<float>(yBuf, n);            // sync; submits what is recorded
gpu.SetResidencyPriority(w, ResidencyPriority.High);

// Kernels: embedded HLSL compiled at runtime, disk-cached (%LOCALAPPDATA%\DirectLLM\shaders).
var compiler = new ShaderCompiler();                 // optional sourceDirectory to hot-edit shaders
ComputeKernel k = ComputeKernel.Create(gpu, compiler, "matvec_q4_k.hlsl",
    new Dictionary<string, string> { ["TPR"] = "64", ["NR"] = "4", ["RPG"] = "1" });

// Recording: one always-open command list; state transitions are automatic.
using (gpu.Time("ffn_up"))
{
    gpu.Dispatch(k, gx, gy, 1, [nIn, nOut, gx, 0u], [w, x], [yBuf]);   // constants b0, SRV t0.., UAV u0..
    gpu.UavBarrier(yBuf);
}
gpu.Copy(dst, 0, src, 0, bytes);
IReadOnlyList<GpuTiming> t = gpu.ExecuteAndWait("layer 0"); // MakeResident, submit, wait, device-removed check

// DirectML in the same list.
using var gemm = new DmlGemm(gpu, m, n, k, TensorDataType.Float16);
gemm.Record(x16, w16, y16);                          // re-binding of root signature/PSO is handled
```

Binding contract for every custom kernel (`ComputeBinding`): one shared root signature, `cbuffer Constants : register(b0)` with up to 16 dwords, `ByteAddressBuffer` t0..t3 and `RWByteAddressBuffer` u0..u3 as root descriptors (GPU VA + 4-aligned byte offset via `GpuBufferRange`/`buffer.Slice(offset)`). No hardware bounds checks: callers validate shapes; weight buffers get 16 bytes of padding. Matvec dispatches use a 2-D grid (`groups_x` constant) because one dimension is limited to 65535 groups (the 151936-row LM head needs it). Exceptions: `OutOfVideoMemoryException` (device still usable), `DeviceRemovedException` (recreate the device).

Not done yet (phase 2): Q6_K/F16 matvec, the remaining ops (rmsnorm, rope, attention, ...), async/double-buffered upload, a buffer pool, InfoQueue debug messages, real GGUF weights in the spike (random blocks only).
