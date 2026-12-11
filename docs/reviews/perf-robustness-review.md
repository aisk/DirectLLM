# Perf + robustness merge review (fable, 2026-12-09)

> **Status (2026-12-11):** bugs 1-2 fixed (bc14e96: discarded work resets the expert cache and the GPU slot map). Bug 3 (two submits per layer against 3 frames in flight) is not confirmed fixed: frames in flight became a per-adapter default and the `gpu-frames` debug key, but no measurement is recorded. Its "MoE phase 4 review status" open list was mostly closed afterwards (be05e65, e6c0321, d8eff1a); see moe-phase4-review.md.

No data race was found on normal paths: slot map, LRU, copies and moe_map follow command-stream order, async uploads only publish on commit, and dispose order and attention splitting are correct. The problems are on the rare "recorded work discarded" paths, plus one performance issue.

## Bugs
1. **GpuExpertCache.Reset doesn't clear the GPU SlotMap** (GpuMoe.cs:402-411, 501). After a non-device-removed Submit failure in AbortForward (GpuBackend.cs:281-291), the LRU is empty but the GPU map still says e→S. RunDecodeMapped trusts the GPU map (:925-931) and ignores the TryHit miss (:942). Once S is reassigned, e silently computes with another expert's weights. Fix: re-upload an all-Skip SlotMap and reset `_mapNext`.
2. **A Submit failure on the normal path doesn't trigger Reset** (GpuDevice.cs:1046-1052 abandons recorded copies itself; AbortForward then sees no pending work, GpuBackend.cs:268).
   - ResolveCache (GpuMoe.cs:1032-1036) only rolls back the current expert, so earlier uploads in the same list stay in the LRU without data.
   - Prefill then hits unlanded slots.
   - In decode the map says Skip while the LRU says cached, so the expert stays on the CPU forever (`continue` at :609).
   - Fix: GpuDevice.Abandon raises a "work discarded" event in one place.
3. **Perf: two submits per layer collide with FramesInFlight = 3** (GpuDevice.cs:33, 1076-1083; GpuMoe.cs:900). Submit("moe experts") of layer L blocks on an event waiting for the experts of L-1. That cancels out WaitSpin and the route/expert overlap. Confirm with the profile (`moe.submit-experts`). Fix: more frames in flight for MoE Cache mode (>= 6), or spin first in the allocator wait.

## Low priority
- Per-layer partitions with slots < k, all pinned: the async upload is wasted (GpuMoe.cs:614-616).
- matvec_main.hlsl:77 assumes TPR divisible by RSPLIT (only reachable via TuneHook). Add an #error.
- The attention slice Submit (GpuKernels.cs:336) bypasses `_b.Submit`, so `_layersSinceSubmit` isn't reset. Harmless.

## MoE phase 4 review status
- Fixed: Bug 1 (slots < gpuLayers), Design 4 (highest-weight miss), Dispose takes the Gate, Truncate inside the Gate.
- Partial: Bug 2 (see bugs 1-2 above), Design 1 (decode uses the device GpuTable; prefill's host Table and Extra still rely on the route wait).
- Open: Bug 3 (top-k NaN), Design 2 (resident prefill readback), 3 (planner constants), 5 (gate/up mixed types), 6 (unfair Monitor), 7 (per-layer allocations, lambdas at :858 and :952), the nit `--expert-slots 1..15`.

## Test gaps
- No tests for Reset, PendingWorkDiscarded, InvalidateSlot, TryBeginAsync, CommitUploads.
- Mapped decode is only covered indirectly.
- No multi-page cache test.
