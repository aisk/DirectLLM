# RAM / SSD tiers review (fable, 2026-12-09)

> **Status (2026-12-11):** 6 of 6 bugs fixed in 4508abf (unbuffered fallback race, in-flight aborts, orphaned Loading slots, exception-safe `Transformer.Dispose`, small-file SSD measurement, reader plan bound), with per-volume SSD calibration from the notes; the test gaps are covered by d70180e. The remaining notes (no `CancelIoEx`, unasserted threading rules) and the nits were not re-checked.

Scope: commits 5603d01..f1451a7. No corruption or deadlock was found on normal paths. Lock order (reader `_queueLock` -> arena `_sync`) and dispose order are correct. The problems are on error and fallback paths.

## Bugs
1. **Race in the unbuffered fallback** (ExpertFileReader.cs:284). The exception filter is `when (Unbuffered && 87/1784)`. After lane A falls back and clears Unbuffered, lane B's IOException escapes and fails `Acquire`. It triggers on volumes that refuse unbuffered I/O. Fix: filter on the error code only, or retry once after the fallback.
2. **Acquire aborts a slot while its demand read is still in flight** (ExpertStore.cs:295-298, 322-334). If IssuePrefetch throws after Submit, the catch runs Abort(force) while a lane is still memcpying. The slot gets reused and is later overwritten. Fix: `demand?.Wait()` before Abort. Also, when Submit throws inside Prefetch (:454-456), the slot stays Loading forever and `_prefetchInFlight` never decrements.
3. **Loading slot leak** (ExpertStore.cs:301-311, HostExpertArena.cs:212-223). A prefetch fails while a waiter has the slot pinned, then the waiter's own re-read fails and only unpins. The slot is left Loading with pin=0, in neither the LRU nor the free stack, so the arena shrinks under persistent I/O errors.
4. **Transformer.Dispose isn't exception-safe** (Model/Transformer.cs:148-162). If any block, MoE or buffer Dispose throws, the ExpertStore leaks: GiBs of VirtualAlloc, 4 reader threads and a handle. RecoverCore (Engine.cs:343-350) swallows the exception and allocates a new arena. Fix: try/finally per resource.
5. **MeasureSsd on a file under 3 MiB** gives a negative offset, so `calibrate -m` fails (Calibration.cs:277). The random-read scratch destination is also assigned before the shuffle, so reads in flight can share a buffer. That's harmless but a data race.
6. **Plan loops forever when maxReadBytes < 3*4096** (ExpertFileReader.cs:44, 108, 115). The constructor only checks >= Alignment.

## Notes on specific concerns
- **Sector size is hard-coded to 4096.** That is fine for 512, 512e and 4Kn. Larger sectors rely on the 87 fallback, which is bug 1. A short read that isn't a multiple of 4096 is treated as EOF (rare).
- **No CancelIoEx.** Dispose joins in-flight reads, so a hung disk hangs Engine.Dispose and recovery.
- **Demand needing more slots than free + unpinned throws a clear error, but the condition is transient.** Advisory Loading slots and background Holds can't be evicted. Wait for prefetches and holds and retry. MinSlots = nExp + 4k is too small against MaxPrefetchInFlight 24 + 2 holds for models with small k: use max(4k, 26) on top.
- **An advisory slot is published with lastUse = 0**, so an unused L+1 prefetch can be evicted by the L+2 prefetch (performance only).
- **The calibration cache isn't keyed per volume** (one SsdVolume per adapter/driver/CPU/threads key), and CPU-only Probe uses a different key. Default random bandwidth 1.5e9 < PrefetchMinSsdBandwidth 2e9, so auto prefetch never turns on without calibration. VolumeOf ignores junctions, mount points and subst.
- **Planner**: EstimateHostHitRate(1) ≈ 0.998, so full VRAM+RAM coverage still estimates some SSD reads.
- **Threading rules** (forward thread only: Acquire/Hold/_loading/_prefetched) hold, but nothing asserts them.

## Test gaps
- Read failure paths, including a prefetch failure followed by a waiter re-read.
- The unbuffered fallback race.
- Dispose with reads in flight.
- Slot exhaustion.
- Hold vs eviction, and dispose during a background upload.
- Arena + device-loss recovery.
- A multi-threaded stress test of Publish, Pin and Unpin.
- MeasureSsd on a small file.

## Nits
- Acquire allocates a List, arrays and a ReadGroup per step, and the ManualResetEventSlim is never disposed.
- `Hold(count:false)` still counts misses (ExpertStore.cs:290).
- Lookahead indexes best = -1 when PrefetchPerLayer > nExp (:390-400).
- `_handle` and Unbuffered are read across threads without volatile.
