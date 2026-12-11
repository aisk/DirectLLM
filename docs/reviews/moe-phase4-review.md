# MoE phase 4 review (fable, 2026-12-09, main 4966cfd)

> **Status (2026-12-11):** 3 of 3 bugs fixed (fewer slots than GPU layers ca2b038, cache rollback on discarded work bc14e96, non-finite router logits be05e65). Design issues: 5 of 7 done (calibrated planner d8eff1a and fitted hit rates, highest-weight miss upload, mixed gate/up types and per-layer allocations be05e65, FIFO gate e6c0321); 1 (prefill's host slot tables rely on the route wait) and 2 (resident prefill route readback) were still partial/open in perf-robustness-review.md and were not re-checked. Most test gaps are covered by d2470a7; `--expert-slots` below the minimum is now an error instead of a silent fallback.

Static review: nothing was run or reproduced on a GPU.

## Bugs
1. **Per-layer partition crashes when slots < gpuLayers** (GpuMoe.cs:248-258). A layer can get n=0 slots, but its LRU still gets 1 slot while `_slotBase` doesn't advance, so `SlotRange` (:300) goes out of range.
   - Reachable with `--expert-slots 16..47` on 30B (48 layers, planner MinSlots=16), or when free VRAM only fits 16-47 slots.
   - Fix: require slots >= gpuLayers × k for per-layer mode, otherwise fall back to ExpertMode.Cpu. Change planner MinSlots to match.
2. **The LRU isn't rolled back when an upload fails** (GpuMoe.cs:663-683). Allocate registers key→slot, then Upload throws (Wait timeout / pool / Submit; Abandon also drops recorded copies, GpuDevice.cs:961).
   - Later TryHit hits a slot holding stale or uninitialized weights, with no error.
   - `ExpertSlotLru.Invalidate` has no callers.
   - Fix: try/catch around Allocate→Upload with Invalidate; clear the whole cache when a Submit fails.
3. **GPU top-k returns duplicate ids on NaN/Inf logits** (moe_topk.hlsl:60-86). It produces k copies of expert 0 and nobody checks. The output is NaN anyway, so this is low priority; add a diagnostic.

## Verified OK
- Routing matches llama.cpp, ties go to the lowest id, and ids are range-checked.
- Pin order (all hits before any allocation).
- Cross-frame slot reuse ordering on one queue.
- Staging ring fences.
- The CPU-miss combine.
- Engine.Gate is not held across awaits and is reentrant.
- WaitSpin is bounded.
- Cache pages stay under 4 GiB.

## Design issues
1. **The slot Table and Extra buffers have no fence protection.** The CPU writes mapped memory (GpuMoe.cs:573-590, 618, 716). Safety relies on the implicit "Submit+Wait on route before each layer's writes". Any speculative/overlapped routing, or removing that wait, makes the GPU read overwritten tables. Add Epoch/LastUseFence assertions or turn them into rings.
2. **Resident prefill (n >= 8) still reads back routes per layer** (GpuMoe.cs:503).
3. **The planner cost model holds constants fitted on one machine and one model** (350/25/9 GB/s, hit rate 1-(1-f)^3) and drives Auto (Engine.cs:158).
   - No thread-count or RAM-bandwidth input.
   - The per-layer partition hit rate differs.
   - The 1 upload per layer under the CPU miss policy isn't counted.
   - Miss bytes are counted in both vramRead and ramRead (Planner.cs:401).
   - It never compares a small cache against ExpertMode.Cpu.
4. **The CPU miss policy's one upload per layer picks the lowest-id miss**, not the highest-weight one.
5. **Gate/up of different quant types throws NotSupportedException** (GpuMoe.cs:91, CpuMoe.cs:228), so per-tensor mixed-quant files can't load.
6. **Gate is an unfair Monitor**: one thread-pool thread blocks per waiting request, and Engine.Dispose doesn't take the Gate.
7. **CpuExpertCompute.Run allocates per layer per token** (ToArray ×2, startOf, closures; plus a lambda at GpuMoe.cs:612).

## Test gaps
- slots < gpuLayers.
- A multi-page cache (force a small MaxPageBytes so 2-4 pages exist).
- Invalidate, upload exceptions, cache consistency after cancellation.
- GPU top-k ties, NaN, k == nExp.
- A near-bitwise Resident vs Cache comparison (MoeBlockMatchesCpu's 3e-2 tolerance could miss a dropped low-weight expert).
- End-to-end MoE GPU coverage in the default (non-slow) test run.
- Cancellation with partial GPU layers.

## Nits
- **--expert-slots 1..15** silently falls back to CPU experts, and forcing Cache gives a misleading VRAM error.
- **Wasted work**: matvec/swiglu still dispatch for skipped pairs.
- **Session/Kv.Truncate run outside the Gate.**
