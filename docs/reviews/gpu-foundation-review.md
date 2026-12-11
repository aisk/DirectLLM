# GPU foundation review (fable, 2026-12-09)

> **Status (2026-12-11):** all 9 bugs fixed by the phase 2 rework (9cfb17f: async submit, automatic barriers, range checks), as gpu-phase2-review.md confirms; the HLSL hazards and phase 2 design points went into the same rework. The partial leftovers are tracked in gpu-phase2-review.md.

Scope: src/DirectLLM/Gpu/** from the phase 0 spike. Line numbers refer to the spike commit `2a89146`. Fix these in phase 2.

## Bugs
1. **State tracking desync on failed submit** (GpuDevice.cs:500-513). When MakeResident fails, ResetList drops recorded barriers, but GpuBuffer.State was already changed during recording. Fix: track pending states per submission; commit them on success, roll back on failure.
2. **Use-after-free when a buffer is disposed after recording but before execution** (GpuBuffer.cs:99-113, DmlGemm.cs:176-182). Root descriptors are raw GPU VAs, so the list holds no reference. Fix: fence-based deferred release queue.
3. **Same buffer bound as SRV and UAV** (GpuDevice.cs:365-382). The SRV ends up read in UAV state, which is illegal; arena or KV slices will hit this. Fix: detect it and either throw or bind both sides as UAV.
4. **No UAV barrier after RecordDml** (GpuDevice.cs:745-754), and UAV->UAV dependencies between custom dispatches (in-place rmsnorm, rope) depend on the caller remembering a barrier. Fix: a per-buffer "last written as UAV" flag that inserts barriers automatically.
5. **Dispatch doesn't validate ranges** (GpuDevice.cs:414-425). It only checks offset < Size. Fix: GpuBufferRange carries a length, and each kernel declares the bytes it needs per binding.
6. **Inconsistent state after device removal** (GpuDevice.cs:542-546). The list stays closed. Fix: a `_lost` flag, and every entry point throws DeviceRemovedException.
7. **Implicit flushes.**
   - Readback, Upload and new DmlGemm submit whatever the caller has already recorded.
   - On multi-chunk transfers over 64 MiB, the next chunk overwrites LastTimings.
   - A TimingScope that spans an ExecuteAndWait produces garbage.
8. **DML descriptors are never returned** (GpuDevice.cs:722-738). Also, DmlGemm.Check doesn't validate DML's 16-byte offset alignment.
9. **Shader cache content isn't validated** (ShaderCompiler.cs:77-81). A corrupt or empty cache file fails forever. Fix: on PSO failure, delete the cache entry and recompile; an "unknown" compiler version must still invalidate the cache.

## HLSL hazards (latent with current parameters)
- gemm_q4_k.hlsl:56,77: if BM/BN aren't multiples of 64, tiles silently aren't loaded. K must be a multiple of 256. Add #error checks.
- matvec_main.hlsl:97-100: requires NR <= TPR, otherwise rows are silently dropped. Add #error.
- The USE_WAVE path assumes wave lanes map to contiguous gi ranges. Keep it experimental only.
- matvec_q8_0 LAYOUT 0 reads up to 2 bytes past the block end. Guarantee >= 4 bytes of tail padding per tensor (needed for Q6_K too).
- n_in not a multiple of the block size is silently truncated. Reject it in C#.

## Phase 2 design issues
1. Async submission:
   - Submit() returns a fence value, with 2-3 rotating allocators.
   - Deferred release by fence, and Wait(fence) with a timeout.
   - Wait only at the logits readback.
2. TDR and desktop smoothness: split submissions per layer or by a time budget; signal without waiting.
3. Sub-allocation: large weight arenas with offset views, ranges with lengths, and slice-level SRV/UAV conflict rules.
4. Binding slots:
   - Don't bind a dummy that is in COMMON state as both SRV and UAV.
   - Fewer root constants than the shader declares leaves stale values; validate the count.
5. Kernel/PSO cache keyed by (file, defines). Add an ID3D12InfoQueue callback for debug-layer messages.
6. DML (fp16) vs custom kernels (fp32): mixing them needs conversions. Per-call-site DmlGemm is error prone.
7. MakeResident without any Evict is overhead only. Implement real residency for experts, or remove it.
8. Thread safety: GpuDevice and GpuBuffer are single-threaded. Document it or assert it.

## Nits
- Readback from a HostVisible (write-combined) buffer is very slow.
- A Readback buffer can be passed as an SRV.
- #include inlining loses #line, so compile error lines are off.
- SetDescriptorHeaps and SetResidencyPriority allocate arrays on every call.
- SubmissionCount reuses _fenceValue.
- The 4 GiB limit only needs to apply per tensor, not per buffer, because addressing is relative to the root SRV base.
