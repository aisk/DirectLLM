# GPU phase 2 review (fable, 2026-12-09)

> **Status (2026-12-11):** 6 of 6 bugs fixed (4f41e49: split long-prefill attention, simulated VRAM arena, device-loss recovery, submit-timeout and discarded-work handling, the qk_norm_rope guard). The 6 MoE blockers were resolved by the MoE phase (8593609, 5dec30c, c7d5fca: staging ring, expert kernels, GPU slot map, expert-cache planner). Leftovers: 3 of 4 fixed (own submission counter, cached residency arrays, bindings parsed after preprocessing); GPU thread safety is still documented, not asserted (the engine gate covers the public API). The matvec leads were followed in 827ca99 and 81ee0ba.

Static review of 5a377a0..15a0b3d. No bug found that gives wrong results with default parameters. The risks are long-context TDR, VRAM under-planning and error paths. All items of the previous foundation review are fixed, except the partial items listed under "Leftovers".

## Bugs
1. **Long-context prefill attention is one unsplittable dispatch** (Gpu/GpuKernels.cs:232, GpuBackend.cs:96,221).
   - Estimated 0.3-0.5 s at n=256, ctx=32768.
   - With `--batch 2048 --ctx 32768` it is about 3-4 s, which triggers TDR. Slower cards are at risk even with defaults.
   - Fix: add a token base constant to attn.hlsl and split the work into several dispatches by an n × lenMax × heads budget, submitting in between.
2. **GpuModel.Plan underestimates VRAM.**
   - It ignores the waste at the end of each arena block (GpuBuffer.cs:270-277 vs GpuModel.cs:158-166); if the output head doesn't fit the current block, it eats the 512 MiB reserve.
   - Dedicated buffers for very large tensors don't reduce ExpectedBytes.
   - Only one session's KV is counted.
   - Nothing checks usage against budget after load.
   - The head tensor's type is not checked up front.
   - Fix: simulate the arena in Plan, or allocate large tensors first / give them their own buffers.
3. **A Submit wait timeout corrupts device state** (GpuDevice.cs:987-998): the list has been closed but not reset. Fix: mark `_lost` on timeout, or wait and reset before switching state.
4. **After cancellation or an exception, the open list keeps recorded work** (Transformer.cs:69-83, GpuDevice.cs:463-468). Disposing the KV is deferred until the next Submit. Fix: try/finally DiscardPendingWork or Submit in Forward. Session.Eval after a cancelled multi-chunk prefill writes to the wrong positions (Sync is safe).
5. **No recovery after device loss.** Add an engine-level path: rebuild the device and re-upload weights, or fall back to the CPU. Sessions lose their KV and must clear `_tokens`.
6. **The qk_norm_rope.hlsl tree reduction needs a power-of-two thread count (HD/4)**, but the guard only checks HD % 8. Tighten the check.

## Leftovers from the previous review
- Thread safety is documented only, never asserted. Disposing the Engine during GenerateAsync on another thread frees COM objects that are still in use.
- SetResidencyPriority still allocates on every call. SubmissionCount still equals the fence value.
- Readback from a HostVisible buffer still reads write-combined memory directly (GpuDevice.cs:1255-1258).
- ShaderCompiler.ParseBindings counts constants by semicolons, so float4, arrays, block comments and #if around registers are miscounted.

## Blockers for phase 4 (MoE)
1. **The upload path is too fine-grained**: one ExecuteCommandLists plus fence per tensor, and only 2 staging slots. A target buffer used by the open list throws, because the check is per buffer, not per range. Fix: a HostVisible staging ring plus a `Device.Copy` recorded into the open list, batching all of a layer's misses.
2. **A router readback per layer means a Submit+Wait per layer.** Resident experts should keep their ids on the GPU, with the whole `*_exps` tensor bound and offsets computed in the shader. Read back only for slot-cache miss detection.
3. **GpuArena is bump-only.** The slot cache needs its own fixed-slot allocator. State tracking per whole buffer serializes all reads of the arena while slots switch between CopyDest and SRV.
4. **The planner is all-or-nothing per layer.** GpuPlacement can't express "resident non-experts + slot cache capacity".
5. **16 root constants are not enough** for top-8 offsets and weights, so pass them through an SRV. About 1152 small expert matvecs per token is not viable; use batched expert kernels.
6. **MoE gate/up scratch is sized max(FF, ExpertFF)**, which is wasted while the FFN runs on the CPU.

## Matvec tuning leads (300 vs 400 GB/s)
- **Q6_K was never measured in the spike.** Each unit does 3 load16_a2 calls plus a parity branch. Try repacking it to 4-byte alignment and measure GB/s per type.
- **Profile mode distorts the numbers.** It puts a global UAV barrier around every kernel, which stops Q/K/V and gate/up from overlapping. Use whole-submission timestamps instead.
- **Per-dispatch CPU overhead**: `Defines()` builds a dictionary, DescribeName runs OrderBy and string concatenation, and `_barriers.Any` allocates a lambda, about 500 times per token. Cache kernels in fields.
- **Compare against `DLLM_GPU_DECODE_LAYERS_PER_SUBMIT=36`.**

## Nits
- EnsureOnGpu doesn't reset `_layersSinceSubmit`.
- The TimingsCompleted subscription is never removed.
- Nothing asserts that the RoPE table's RopeDims equals HD.
- Test gaps:
  - non-accumulating GEMM;
  - cancellation with partial GPU layers;
  - multiple sessions;
  - attention at ctx >= 4096.
