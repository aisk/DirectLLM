# NaiveDiffusion DirectML stack notes

> **Status (2026-12-11):** Reference notes on NaiveDiffusion; not re-checked against its current source. DirectLLM took a different route: its own HLSL kernels for everything except DirectML prefill attention for the head layouts the grouped kernel does not cover (`Gpu/Dml/DmlAttention.cs`). It also takes `DirectML.dll` from the Microsoft.AI.DirectML package, not from Vortice's `runtimes` folder.

Root: `C:\Users\asaka\Source\NaiveDiffusion\src\NaiveDiffusion\`. GPU layer is `Dml\` (~2.5k lines).

## Build
- net10.0, AllowUnsafeBlocks, x64/ARM64. Vortice via ProjectReference to `..\..\..\Vortice.Windows\src\` (Vortice.DirectML, Direct3D12, DXGI); NuGet 3.8.3 lacks MHA/Gelu/Softmax1/Dequantize/etc.
- DirectML.dll + DirectML.Debug.dll copied from `Vortice.DirectML\runtimes\win-x64\native\` as Content with Link (csproj 50-59).
- `NaiveDiffusion\Directory.Build.targets` strips Vortice's 4-arch `runtimes\**` tree. Copy it.
- Only other dep: System.Numerics.Tensors (half conversions).

## Device (Dml\DmlDevice.cs) — synchronous: record, execute, wait.
- Adapter: IDXGIFactory6.EnumAdapterByGpuPreference(HighPerformance), skip WARP. D3D12CreateDevice(Level_11_0). QI IDXGIAdapter3 (budget), ID3D12Device1 (residency priority). One compute queue/allocator/list/fence. DMLCreateDevice<IDMLDevice1>.
- ExecuteAndWait (908-957): Close, MakeResident(set) (failure -> OutOfVideoMemoryException), Execute, Signal, wait, check DeviceRemovedReason, reset. Copy it.
- Buffer pool (DmlBufferPool.cs): staging = custom heap (CpuPageProperty.WriteCombine, MemoryPool.L0) + UAV, CPU writes, GPU reads directly over PCIe (UPLOAD heap can't be UAV). Readback heap for outputs. Default-heap UAV for outputs/temps. Sizes grown pow2 to 256 MiB then 256 MiB steps (2.1 GiB -> 4 GiB rounding removed the device).
- One shader-visible CBV_SRV_UAV heap, grows pow2.

## Ops
- No custom HLSL at all. GEMM = DML GeneralMatrixMultiply. Int8 block-32 quant via DML Dequantize (FL 6.3) into temp then fp16 GEMM (halves persistent memory only). No int4.
- Attention = fused MultiheadAttention (no KV cache usage). RMSNorm = MVN2 UseMean=false. RoPE composed of slices/mul.
- Its Qwen3 text encoder runs on the CPU (`Text\Qwen\Qwen3TextModel.cs`, `Tensors\CpuMath.cs`) because DML graphs are compiled for a fixed sequence length.

## Weights / VRAM
- SafetensorsFile: MemoryMappedFile + AcquirePointer, zero-copy MemoryManager windows; validate offsets (AV past mapping end is uncatchable).
- GraphChain splits model into graphs, each persistent resource < 4 GiB.
- Low-VRAM streaming: weights live in a system-memory L0 buffer; per dispatch CopyBufferRegion into one VRAM window. Rejected: dispatching straight from system memory (4x slower: GEMM re-reads weights per tile); Evict/MakeResident paging (~1 GB/s).
- Budget: DXGI QueryVideoMemoryInfo budget - usage - scratch - margins. `HoldVideoMemory` (`--hog`) occupies VRAM at max residency priority to simulate a smaller card.

## Pitfalls
- 16-byte tensor alignment; DML rounds sizes to 4 bytes, zero the padding.
- Max 4 GiB per buffer; near-4 GiB allocations can remove the device.
- Graph input never read by any node => device removed on first dispatch.
- TDR/DEVICE_HUNG from demand paging mid-dispatch; make the whole set resident before submit, keep wide budget margin. DXGI budget shrinks under pressure (15.2 -> 13.4 GiB measured).
- fp16 GEMM with constant weight keeps a hidden second copy unless rows % 64 == 0.
- AMD fp16 MVN2 first-dispatch rounding quirk.
- Failed binding-table Reset isn't checked: call .CheckError().
