# Memory governor

The memory governor fits the engine's elastic memory to what the machine has free while it runs: the VRAM expert cache, the RAM expert arena and, as a last resort, the number of GPU layers. [design.md](design.md#memory-governor) lists the parts; this file gives the Windows behaviour they rest on, the policy with its numbers, and the measurements.

Measurements are from the dev machine (RX 6800 16 GB, Ryzen 7 5700X, 32 GB RAM, Windows 11), December 2026.

## Summary

Two facts about Windows shape the design:

1. **The DXGI budget is not free memory.** It is a per-process hint and does not subtract what other processes physically hold. The planner sizes against the smaller of the DXGI free budget and the adapter's physically free memory.
2. **Running out of VRAM is not an error.** Windows places or moves whole buffers into system memory, under budget and without a failure; the only symptom is speed (a browser and DWM took Qwen3-30B decode from 75 to 14 tok/s). The engine has to detect demotion itself. Near a full card a large buffer is refused while smaller ones still fit ([Where the card refuses a buffer](#where-the-card-refuses-a-buffer)), so the weights are packed in buffers of at most 64 MiB, the largest created first.

The governor runs under the engine gate at step boundaries, and from the engine's background scheduler once the engine has been idle for 3 s. About once a second it samples cheap signals; when they move, it times a GPU read of each expert-cache page and drops the 1 GiB pages found in system memory at once, since the CPU miss path is faster than a GPU reading over PCIe. It adds pages back one at a time after a quiet period, with a back-off. Cache pages have the lowest residency priority, so Windows demotes them before dense weights and KV. The RAM arena shrinks and grows the same way under RAM pressure. When buffers the cache cannot cover stay demoted, the optional reservations (DirectML attention, the prefill stream, a prefill-only cache) go first, then the engine can rebuild with fewer GPU layers at the start of the next turn ([Layer rebuild](#layer-rebuild), opt-in). The cost of a reaction is about one check interval of slow decode.

## What Windows exposes

### DXGI does not report demotion

In the first incident (Qwen3-30B-A3B decoding at 31 tok/s instead of 68-70, its expert cache in pages of 4 GiB) PDH showed 9.5 GB dedicated and 4.1 GB shared for the process, while DXGI reported 13.2 GB of local usage under a 15.6 GB budget.

- **The budget is a per-process cue.** "The size of the budget is meant as a cue to let the application know what to size itself to", and it "generally will only be imposed when the system is under memory pressure" ([Process residency budgets](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/process-residency-budgets)). A 15.6 GB budget on a 16 GB card while other processes held 2 GB shows it does not subtract their usage.
- **Local `CurrentUsage` is accounting, not placement.** 9.5 + 4.1 = 13.6 GB is the DXGI local usage plus the process's real system-memory buffers: a demoted buffer stays charged to the local group. The kernel's per-process segment-group record (Windows SDK 10.0.28000.0, `shared/d3dkmthk.h`) has `Budget`, `Requested`, `Usage` and a separate `Demoted[5]`, so demoted bytes are tracked next to usage, not removed from it.
- **Placement is physical and per allocation.** A committed buffer is placed whole; if the local segment has no room, it goes to system memory at creation. 3 x 4 GiB buffers gave 2 resident, 12 x 1 GiB all resident, hence the cache's 1 GiB pages.
- **The room a buffer needs grows with its size** ([Where the card refuses a buffer](#where-the-card-refuses-a-buffer)). Near a full card a large buffer goes to system memory while smaller ones are still placed: on the RX 6800 a 1 GiB or 512 MiB buffer was refused with 2,089 MiB free, while 256 MiB, 64 MiB and 4 MiB buffers were still placed with 1,579, 872 and 628 MiB free. Neither the DXGI budget nor the physically free figure says this: that is the "cliff at about 14.5 GiB in all" of the dense models at `hog-vram=13G`, whose weights were one 763 MiB chunk ([decisions](decisions.md#weights-in-buffers-of-64-mib-the-largest-first)).
- **The documented over-budget behaviour is not what happens.** The docs describe freezing the process or failing creation, say the kernel moves heaps to system memory "only as an extreme last resort", and that applications "should not rely on the over-budget behavior of the kernel" ([Residency](https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency)). On the RX 6800 demotion happens under budget, silently, first.

Planning against `budget - our usage` alone, with 4 GB held by others, gave about 14 GB on a card with 12 GB physically free: the cache spilled into system memory, and a load next to a leftover 7 GB process failed at KV creation.

### Signals

| Signal | What it tells | Cost | Use |
| --- | --- | --- | --- |
| `IDXGIAdapter3::QueryVideoMemoryInfo`, local | Our budget and accounted usage | µs | Budget bound of the plan; grow headroom without PDH; a probe trigger when usage crosses the budget |
| Same, non-local | Our system-memory usage as DXGI accounts it | µs | Reported only: it does not rise on demotion |
| `RegisterVideoMemoryBudgetChangeNotificationEvent` | The budget changed | Event | Forces a sample at the next step or idle tick. Demotion under an unchanged budget does not fire it |
| PDH `GPU Adapter Memory\Dedicated Usage` | Dedicated memory used by all processes | 0.4 ms per collect, on a background timer, refreshed about once a second | Physically free VRAM. Microsoft names the adapter-wide figure the accurate one ([KB 4490156](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/gpu-process-memory-counters-report-wrong-value)) |
| PDH `GPU Process Memory\Dedicated Usage`, `Shared Usage`, our process | Where our memory really is | Same | Demotion signal, about a second behind D3DKMT. Other processes' values are not read ([The numbers do not add up](#the-numbers-do-not-add-up)) |
| [`D3DKMTQueryStatistics`](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/nf-d3dkmthk-d3dkmtquerystatistics), `PROCESS_SEGMENT_GROUP` | `Budget`, `Requested`, `Usage`, `Demoted[]` by priority class | One syscall | Main demotion signal, split into high plus maximum classes (`KmtDemotedCritical`) and the rest (the cache) |
| Read probe (`ResidencyProbe`) | Whether one buffer is in VRAM | About 6 ms for 12 pages | The only per-buffer answer; picks the pages to drop |

Measured with 8 x 1 GiB buffers and a second process taking 10 GiB: one page went to system memory (13 GB/s on the probe). D3DKMT's demoted bytes rose by exactly 1.0 GiB at the next sample and PDH's shared usage of our process one second later; the DXGI budget fell to 7.4 GiB, below our usage, while DXGI non-local usage stayed at 0.0 GiB and local usage at 8.0 GiB.

**D3DKMT is "reserved for system use"**, so its layout is checked at run time. The request is a zeroed 4 KiB buffer (the struct is 0x328 bytes, the query union at 0x320), so a wrong layout cannot write past it, only give wrong numbers; at startup the local group's budget must match DXGI's, and DXGI's usage must lie between the kernel's usage and usage plus demoted bytes (DXGI keeps a demoted buffer charged to the local group, the kernel's `Usage` does not: with another program holding 4.4 GiB, kernel usage read 8942 MiB against DXGI's 9781 MiB right after a page was partly demoted), each within 64 MiB or 2% and against a DXGI sample on either side of the kernel call; demoted bytes above DXGI's usage fail it. A failed check is repeated at each sample for 30 samples (about 30 s; a buffer in transit between VRAM and system memory can fail one) before the signal is off for the model's life; the sources line says which (`D3DKMT`, `D3DKMT (layout check passed at try N)`, `no D3DKMT yet (...; checking again)`, `no D3DKMT (...; 30 tries)`), and a signal that starts late with demoted bytes asks for a probe at once. `kmt=off` turns it off by hand. On the RX 6800 the check passes and `Demoted[]` reads exactly 0 until a buffer is demoted.

**Residency APIs.**

- `MakeResident` / `Evict` manage explicit residency (evicted content may be paged out to disk); they neither report nor undo demotion, and "destruction of heaps is a more reliable technique to free up residency" ([Residency](https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency)). The engine never evicts: it shrinks by destroying buffers.
- [`EnqueueMakeResident`](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-enqueuemakeresident) with `DENY_OVERBUDGET` tests against the same budget that was wrong ([DXGI does not report demotion](#dxgi-does-not-report-demotion)). Not used.
- `ID3D12Device1::SetResidencyPriority` chooses "which heaps and resources will be preferred to stay resident when memory pressure requires that some of its resources be demoted". The one API about demotion; see [Residency priorities](#residency-priorities).
- [`SetVideoMemoryReservation`](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-setvideomemoryreservation) "won't ever give an application a higher budget" and is "not guaranteed to be available to the application when the application isn't the foreground application"; `dllm` owns no foreground window. Not used.

**Which buffers were demoted?** No API answers per buffer. `Demoted[]` by class tells whether the cache or the critical buffers lost memory. The read probe answers per page: one dispatch reads two 16 MiB windows (start and end, so a partly placed buffer shows) inside a timestamp region, three rounds in three submissions, median kept (another process's GPU work can stretch a dispatch). The windows move each round so the 128 MiB Infinity Cache cannot serve a repeat. VRAM pages read at 300-500 GB/s, a demoted page at 13 GB/s; below `min(60 GB/s, VRAM bandwidth / 4)` a page counts as demoted (PCIe 4.0 x16 reaches about 25 GB/s, PCIe 5.0 about 50).

### The numbers do not add up

Sampled on 2026-12-10 with no model running: `GPU Adapter Memory\Dedicated Usage` read 4,006 MiB for all processes together (shared 433 MiB), while `GPU Process Memory\Dedicated Usage` read dwm 2,724 MiB, zen 2,699 MiB, a `testhost` 1,782 MiB and others about 600 MiB, about 7.8 GB in sum.

The per-process sum is nearly twice the adapter total. Microsoft documents both causes: memory shared across processes is counted in each of them ([GPUs in the Task Manager](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)), and the per-process counters show leak-like growth ([KB 4490156](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/gpu-process-memory-counters-report-wrong-value)). So the engine sizes from the adapter-wide figure; "held by other processes" in its messages is that figure minus our own.

### RAM signals

- **Available physical memory** (`GlobalMemoryStatusEx` `ullAvailPhys`, free plus standby), sampled with every snapshot: the arena shrinks when it stays under the reserve.
- **Commit headroom** (`ullAvailPageFile`): a `MEM_COMMIT` fails on the commit limit, not on physical memory, so this predicts an arena commit failure. On the dev machine it was the limit, not available RAM ([Measurements](#measurements)).
- **Working set**: reported.
- **Our GPU shared usage**: demoted VRAM is system RAM. 4.1 GB of demoted cache is 4.1 GB less RAM, so dropping demoted pages relieves RAM too, and VRAM goes first in a check.
- [`CreateMemoryResourceNotification(Low)`](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-creatememoryresourcenotification) is signaled while available memory is under the system's low threshold (tens of MiB, not verified), usually later than the once-a-second sample against a 2 GiB reserve, but it catches a program that takes RAM faster than the samples. `WindowsMemoryProbe` waits on it once (the handle stays signaled while memory is low, so a repeating wait would spin), which forces a sample, reads its state with every sample (`MemorySnapshot.RamLowNotified`) and waits again once it clears. A signaled sample shrinks the arena at once, without the second low sample.

The arena is private memory: trimmed pages go to the pagefile and come back by hard fault, slower than re-reading the expert from the GGUF, so the arena gives slots back first. The mmap source is file-backed memory the OS reclaims by itself (its failure mode, thrash, is why the arena exists); the governor only reports for it. Large pages are locked and cannot be given back, so the arena does not use them.

### Where the card refuses a buffer

`dllm dev memory --step --segments` creates probe buffers one at a time (`--buffer-mib`, `--sizes-mib`; `--hold-gib` holds memory in the same process first, as `hog-vram` does), samples after each and times a read of every buffer. `--segments` adds the adapter's D3DKMT segments for all processes (`D3DKMT_QUERYSTATISTICS_SEGMENT`: commit limit, committed, resident; `SEGMENT_GROUP_USAGE`: allocated, free, modified bytes). On the RX 6800 the local segment's limit is 16,337 MiB, the card's whole 15.95 GiB; allocated + free + modified add up to it, PDH's adapter-wide usage is the segment's resident bytes, and 231-254 MiB stay "modified" (freed, never reclaimed in these runs).

A buffer that does not fit goes to system memory whole at its creation (14 GB/s on the probe, D3DKMT's demoted bytes up by its size), and buffers already placed stay where they are. What decides it is the free VRAM against the buffer's size (MiB free in the local group just before the buffer was created, 2026-12-22):

| Buffer | Last placed at | First refused at | Run |
| --- | --- | --- | --- |
| 1 GiB | 3123 | 2094, 2089 | 10 GiB held in-process first |
| 512 MiB | - | 2087 | same, after the refused 1 GiB |
| 256 MiB | 2087, 1579 | 1322 | same; alone on the card |
| 128 MiB | 1192 | 1064 | another process holding 10 GiB |
| 64 MiB | 872 | 808 | 12.75 GiB held in-process first |
| 16 MiB | 760 | not refused down to 744 | same |
| 4 MiB | 628 | not refused down to 624 | same |

So there is no single threshold of the card: the room a buffer needs grows with its size (a 1 GiB buffer needed between 2,094 and 3,123 MiB free, a 64 MiB one between 808 and 872). It is not the DXGI budget: alone on the card the process went to 15.0 GiB of usage against a 14.6 GiB budget with nothing moved, and its budget fell from 15.2 to 14.6 GiB once the card was full whoever held the memory. It is not the working set either: the probe buffers are never touched before the read, and the decision is made at creation. Under another process's pressure the budget does matter later: with a second process holding 10 GiB (at maximum priority, touched every 0.5 s), our usage under a budget that fell to 10.4 GiB and its usage over its own, Windows took 0.9 GiB from the other process 5 s after our first refused buffer, and our next buffers were placed again; the refused ones stayed in system memory.

The weight arena therefore packs the weights in buffers of at most 64 MiB, the largest created first ([decisions](decisions.md#weights-in-buffers-of-64-mib-the-largest-first)): a tensor larger than that (an output head, an embedding) gets its own buffer while the most VRAM is free, and the last buffers a load creates need the least room. The planner's margin of 816 MiB on the physically free figure is about what a 64 MiB buffer needs.

Near the limit Windows may also make room for a new buffer by demoting one already placed, from the lowest residency class ([Residency priorities](#residency-priorities)): a Qwen4-35B-A3B KV layer of 228-340 MiB regrown past 200K tokens with 1.7-1.9 GiB free was placed, and a 586 MiB expert-cache page went to system memory instead, at every growth step. The KV cache therefore grows in place, in tiled buffers whose tiles map heaps of at most 64 MiB ([decisions](decisions.md#kv-cache-in-tiled-buffers)); since then nothing measured is demoted at a creation. The expert cache's pages are created before the weights, with the most VRAM free, and every page creation measured (load, governor grow, KV loan returned) had at least 2.8 GiB free.

## Structure

- **The planner plans once.** `PlacementSolver.Solve` stays pure. Its plan is the starting layout and the upper bound: dense weights, KV, scratch and MoE tables are fixed; each elastic item shrinks to a floor and grows back to its planned size, never past it, so `--vram-limit` holds.
- **The governor adjusts within the bounds** (`MemoryGovernor`). It never moves layers; a rebuild is requested from the engine, which plans again.
- **One probe interface** (`IMemoryProbe`, `WindowsMemoryProbe`, one `MemorySnapshot`), which tests script.
- **Pure policy** (`MemoryPolicy`: `Decide`, `GrowRefusal`, `RamShrinkBytes`, `RebuildSignal`, `RebuildRefusal`) with the thresholds as named properties, tested like the solver.
- **Elastic items** (`IElasticMemory`): `GpuExpertCacheMemory` (1 GiB pages) and `ExpertArenaMemory` (slots, grown 1 GiB at a time); `ReservationMemory` makes an optional reservation (`IReservation`: `DmlAttentionReservation`, `GpuLayerStream`) an item of one unit. `IElasticMemory.Optional` marks what shrink level 3 releases whole: the reservations and a prefill-only cache.

The model is game streaming ([Memory management strategies](https://learn.microsoft.com/en-us/windows/win32/direct3d12/memory-management-strategies)): an elastic class of resources with a floor, re-evaluated against a moving budget. The expert cache is that class and a decode step its frame; the demotion check sits on top of the budget, which alone misses demotion ([DXGI does not report demotion](#dxgi-does-not-report-demotion)).

## Policy

### Initial sizing

- **Usable VRAM** (`HardwareInfo.UsableVram`) is the smallest of three bounds, and the plan names which one bound it: the budget bound, min(95% of the free DXGI budget, free budget - 512 MiB), 92% where the physically free VRAM or demoted memory cannot be read, another share with `vram-budget-share` ([decisions](decisions.md#the-budget-share-is-95)); the physical bound, adapter dedicated total - PDH adapter-wide usage - a margin of max(512 MiB, 5% of the card) (819 MiB on 16 GB) or `--vram-reserve`; and `--vram-limit`. The expert cache also leaves `ExpertReserveBytes` (768 MiB, at most 1/8 of usable) free: with less than about 1 GiB of headroom Windows demoted dense weights (`--hog 8`: attention matvecs 15x slower, 10 tok/s).
- **UMA adapters** (integrated GPUs) have no VRAM of their own: the GPU's buffers are system RAM, and the physical bound does not apply. The planner takes at most the free RAM minus a reserve (4 GiB, at most a quarter of the RAM) for the GPU and plans the host side (arena, page cache, prefix cache) with what the GPU leaves ([design.md](design.md#planner-and-calibration), "UMA"). An expert cache there is system RAM too: the governor shrinks its pages, the RAM arena and the prefix cache as on any machine.
- **Memory on its way back.** A server that was killed and started again planned while the old process still gave its memory back, and kept a small context and expert arena until the next load. `MemorySettle` samples the free RAM and VRAM before the model file is opened and again before the plan. When either grew by 512 MiB, the load waits until the RAM has been steady for 0.3 s and the VRAM for 1.2 s (Windows refreshes its counters once a second), and logs it: at most 3 s in all, or 8 s while less than two thirds of an idle PC's RAM is free (`HardwareInfo.IdleRam`; 12.8 of 32 GiB), or the context came out short, and it still grows. Otherwise the second sample is all it costs (under 2 ms, and up to 50 ms for the VRAM counters, which open in the background and take half a second the first time in a process). After a kill of a server with Qwen4-35B the free RAM stood still for 1.0 to 1.4 s and then grew by about 2.5 GiB/s for 5 s, so both samples can come too early: a load whose context came out short for want of memory (next point) watches for 1 s more and plans again when memory came back. Every such load does, also of a model the process has warned about: a server that unloads when idle and loads again is where memory is still on its way back. Not seen: memory that comes back later than that, and memory that is enough for the context but not for the page cache (Qwen4-35B restarted with 15.2 GiB free, 19 GiB four seconds later: 262144 tokens, but an expert arena with unbuffered reads until the next load). Two waits can be for nothing, on a load with a short context only: for VRAM counters that lag behind what the plan already saw, and again for the CPU plan when the GPU plan loses to it.
- **A context that little free memory made short** is a warning (`ShortContext`): the context is chosen again as if the RAM of a PC with few programs open (`HardwareInfo.IdleRam`: 60%, or all but 6 GiB where that is less) and all but 1 GiB of the VRAM were free, and the warning names what was free when that gives at least a third more. Once per process and model.
- **No more headroom than that.** The governor corrects mistakes at run time, and headroom costs speed on every run. Strata keeps 15% and ds4 8 GiB because they never adapt; llama.cpp's `--fit` keeps 1 GiB per device. The margin only covers what other programs allocate between two checks.
- **An allocation failure while building is a size hint** (`ModelBuilder.CreateGpu`). Everything built is released and the build is planned again one step smaller, cheapest loss first: one expert-cache page (all experts on the CPU below `PlacementSolver.MinSlots`, twice the experts per token), the GPU MTP draft head, DirectML attention, then an eighth of the GPU layers; up to 8 retries, keeping the first plan's context. The RAM arena commits its planned size at once (a failed commit is a `ModelOutOfMemoryException`); the governor gives back what exceeds the RAM reserve at its first checks.
- **Verify after load.** A load above 92% of the budget with 32 MiB or more of new high-priority demotion is planned once more at 92% (`ModelBuilder.CheckPlacedInVram`), the share later builds of the engine keep; one log line says so when demoted memory cannot be read then. It runs before a session has its KV cache, so it does not see KV that comes later. Every cache page is probed once after the uploads; pages Windows placed in system memory are dropped before the first token. This covers a stale or wrong free figure.

### When to check

Every check and action runs under `Engine.Gate` (`GpuDevice` is not thread-safe): at each `Session.BeginForward`, where no MoE batch is open, in `Transformer.ForwardInto` between two batches of a long prompt, and as a step of the engine's background scheduler (`EngineBackground`).

| Tier | When | Work |
| --- | --- | --- |
| Gate | Every step | A timestamp compare; returns unless 1 s passed or the budget-change flag is set |
| Sample | About once a second while forwarding | DXGI and D3DKMT (µs), PDH's last background values, RAM. Safe from any thread |
| Verify | `MemoryPolicy.Decide` against the best state since the last probe: D3DKMT demoted up 64 MiB, our PDH shared usage up 256 MiB, DXGI usage crossing the budget, or physically free VRAM under 512 MiB (at most the planner's margin). Also every 30 s | Read probe of every live page |
| Event | DXGI budget-change notification, low-memory notification, via `ThreadPool.RegisterWaitForSingleObject` | Sets the flag only |
| Idle | A background job twice a second (`EngineBackground`, priority first; it samples once per interval, at most half an interval late) once the engine has been idle for `IdleAfter` (3 s): nobody holds or waits for the gate and no foreground lease was released for that long | The scheduler takes the gate as a background lease only if nobody holds it or waits for it (`EngineGate.TryEnter`), then `Engine.OnMemoryIdle` runs `OnIdle`, which samples and acts as a step boundary would, without the 30 s periodic probe (an idle engine reads nothing a demoted page could slow). A layer rebuild its samples ask for waits for the next turn. Not while an unload saves the conversations (`Engine.SaveAtUnload`, at most about 65 s): the background work has ended by then, and the governor gives no RAM back |

The best state is kept field by field (lowest demoted and shared bytes, highest budget headroom and physical free), so a fall followed by a rise still counts as a rise. A probe that throws stops the governor for that model with one warning; generation goes on. An idle engine checks through the background scheduler: it gives way to another program and grows back after it without a request. A forward pass holds the gate, so a long single batch is not idle and its end starts the idle period, and a request that arrives during an idle check waits for it (a sample, at most a probe or a page allocation; a rebuild, which takes seconds, never runs there).

### How to shrink

Ordered by cost; a level is used only when the one above has nothing left.

| Level | Action | Frees | When | State lost |
| --- | --- | --- | --- | --- |
| 1 | Drop expert-cache pages found demoted | 1 GiB each, and as much RAM | Between any two steps | Cached copies |
| 2 | Shrink the RAM arena ([RAM arena](#ram-arena)) | Slot by slot | Between any two steps | Cached copies |
| 3 | Drop the optional items (DirectML attention, the prefill stream, a prefill-only cache) | 100s of MiB | Between any two steps, after 3 samples of the rebuild signal | Compiled DirectML shapes |
| 4 | Rebuild with fewer GPU layers ([Layer rebuild](#layer-rebuild)) | Anything | Between turns | None: state moves across |

**Level 1** (`GpuExpertCacheMemory.DropDemoted`):

- **Drop exactly the pages the probe finds in system memory, at once.** A demoted page is worse than none: its hits read over PCIe at 10-13 GB/s, while a miss runs on the CPU at about 25 GB/s (which is also why the decode miss policy is `Cpu`). Prefill misses upload into the remaining pages. No hysteresis on the way down.
- **Trust D3DKMT's zero.** When it reports exactly 0 demoted, a slow probe is noise: logged, nothing dropped.
- **Floor.** Below `PlacementSolver.MinSlots` live slots every page goes and all experts run on the CPU.
- **Critical demotion.** A rise of 64 MiB in D3DKMT's high class gets one warning: dropping pages cannot help it, level 4 can.
- KV, recurrent state and dense weights are never touched.

**Level 3** (`MemoryGovernor.ReleaseOptional`): when `MemoryPolicy.RebuildSignal` holds for `RebuildSamples` (3) samples in a row spanning at least two sample intervals (a signal can force samples close together) (at least 256 MiB of high-class buffers demoted, or at least 64 MiB of cache-class memory demoted with no page left), every live optional item is released whole: the DirectML attention reservation (`DmlAttentionReservation`: prefill attention runs on the own kernel), the prefill stream's buffers (`GpuLayerStream.Release`: CPU layers prefill on the CPU) and a prefill-only cache (Cpu expert mode). Their VRAM goes to the demoted buffers before any GPU layer does, and it works without `memory-rebuild`. Each release is a `Shrink` event; the layer rebuild monitor starts its count of samples again after one (`OptionalReleases`), so a rebuild is asked for only if the demotion outlasts it. The items come back under the rules of [How to grow back](#how-to-grow-back), after the cache's pages (a restored DirectML attention compiles its shapes again on first use); a failed restore backs off like a failed grow.

**KV growth takes pages too.** When the plan lends the cache the VRAM a growing KV cache will need (`KvMemory`, `GpuBackend.KvShareBytes`), a KV layer that cannot allocate takes pages from the high end (`MemoryGovernor.Release`) and retries; a session's first KV cache does the same on an allocation failure. When a KV cache shrinks the pages return at once (`GrowBack`), without the quiet period of [How to grow back](#how-to-grow-back): that memory was ours.

### How to grow back

`MemoryGovernor.TryGrow` adds one unit to one item per check, at most one every 3 s per item (so PDH, a second behind, sees the last page), only when:

- the item missed since its last grow (a cache that holds everything needs no page), or it still owes units a pressure shrink took (demoted pages, arena slots under RAM pressure, level 3): those held data the next request would miss, so an idle engine grows them back too. Pages lent to a KV cache are not owed: `GrowBack` returns them, and a loan clears what the item owed. Pages the check after load drops are not owed either: they are what the plan could not place (with another program holding 4.4 GiB, the tenth page of Qwen3-30B-A3B went to system memory at load and again within a second of each idle grow). The owed count never exceeds the dropped units. An idle engine without PDH's physically free figure grows owed units only on misses (DXGI headroom alone does not show that another program still holds the memory);
- the item did not shrink for the quiet period, 30 s at first;
- nothing of ours is demoted;
- physically free VRAM (else DXGI headroom) is at least the page plus 1 GiB. Shrinking reacts at zero margin, so the dead band is over 1 GiB wide;
- the item is below its planned size and, when KV shares the cache's VRAM, the page fits in that share.

The added page (the lowest dropped index) is probed at once and dropped again if Windows placed it in system memory. A cache below the minimum slots grows back to it in one step.

**Back-off.** A failed grow, or a shrink within 5 minutes of a grow, doubles the quiet period up to 16 minutes; a unit that survives 5 minutes resets it. Instant decrease and slow increase, as in congestion control, also keep two adaptive programs from chasing each other. It matters: dropping our demoted pages lets Windows move the other process's system-memory buffers into the freed VRAM, which can demote our next page (an 8 GiB hog at maximum priority cost 7 pages in four steps).

Windows also promotes a demoted buffer back by itself: when the other process exited, a demoted page read at 333 GB/s within a second and D3DKMT's demoted bytes went back to 0 (PDH lagged). The governor does not rely on it, since it drops demoted pages at once.

### Residency priorities

Every engine buffer is a committed UAV buffer, and the default algorithm ranks UAV resources `HIGH + size / 10 MB` ([Residency](https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency)). Left alone, a 1 GiB cache page ranks above the weights' buffers of at most 64 MiB, and small critical buffers (per-layer KV, scratch, the slot map) rank below cache pages.

| Class | Buffers | Priority |
| --- | --- | --- |
| Critical | Weight buffers, KV and recurrent state, scratch, slot map, MoE tables | The default `HIGH + size / 10 MB`, above every page. Values above `HIGH` are discouraged ([D3D12_RESIDENCY_PRIORITY](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_residency_priority)) |
| Elastic | Expert-cache page i | `NORMAL - i` (`GpuDevice.ElasticPriority`) |
| Test hog | `GpuDevice.HoldVideoMemory` | `MAXIMUM` |

Measured with `dllm dev memory --probe-gib 8 --elastic 4` and a second process taking 10 or 12 GiB: with default priorities Windows demoted buffer 1, counted in the high class; with buffers 4-7 at `NORMAL - i` it demoted buffer 5, counted below high, in both runs. The priority chooses the class Windows demotes from, not the order inside it (5, not 7), so the governor probes every page. The class split is what matters: `Demoted[]` tells cache loss from critical loss without a probe, and under pressure the engine gives way to other programs through the cache, which also returns RAM.

### RAM arena

- **Reserve all, commit the live range.** `HostExpertArena` reserves the address range of every slot and commits slots `[0, LiveSlots)`. Decommit covers the whole 4 KiB pages past the last live slot.
- **Shrink** when available RAM stays under the reserve (`ram-reserve`, 2 GiB) for two samples, at once when Windows signals low memory ([RAM signals](#ram-signals)), or when commit headroom falls under it, until the reserve plus 2 GiB is available (4 GiB by default, the planner's `HostReserveBytes`). Slots retire from the high end: free or ready unpinned slots go, and the walk stops at the first pinned or loading slot; the next check goes on.
- **Floor:** `ExpertStore.MinSlots` (every expert of one layer, plus room for a decode step, the prefetches in flight and the holds). Below it the arena cannot serve a prefill batch.
- **Grow** 1 GiB of slots at a time under the cache's quiet period, interval and back-off, while the arena misses, the reserve plus 4 GiB stays available after the grow, and commit headroom stays above the reserve plus 2 GiB.
- **Order:** VRAM first in the same check.

### What happens mid-request

- Levels 1 and 2 change only caches of file data, never KV, recurrent state, checkpoints or logits, so they are safe between any two steps, including two decoded tokens.
- They run where no MoE batch is open: pins are per batch, and background uploads take a slot only when they commit, so no slot is held across the boundary.
- GPU work already recorded may still read a dropped page: its release waits for the fence of the last list that used it. The page's binding points at a 256-byte placeholder; other pages keep their slot numbers. The GPU slot map marks the page's experts not cached, in stream order, before the next step.
- Per-layer cache partitions lose slots unevenly; a layer with no slot left computes on the CPU.
- A dropped page moves experts from GPU to CPU kernels. Both already mix in every decode step within parity tolerance, so runs under different pressure are not bit-identical.
- Level 3 changes kernels the way level 1 does (the own attention kernel for DirectML's, the CPU for streamed layers); a batch already recorded keeps its buffers until its fence.
- Level 4 waits for the start of a turn (`Session.Sync`), never inside a reply: a reply that started on the larger plan finishes on it. An idle engine does not rebuild (2026-12-22, [decisions](decisions.md#layer-rebuild-only-at-a-turns-start)): an idle rebuild held the gate for seconds, so a request that arrived meanwhile waited for it, and the trigger never fired under real pressure.

## Layer rebuild

For what no cache page can fix: dense weights, KV or scratch demoted, and dense models, which have no cache. Opt-in with `--debug memory-rebuild=on`.

1. **Trigger** (`LayerRebuildMonitor.OnSample` after each governor sample; `MemoryPolicy.RebuildSignal`). Fewer layers: at least 256 MiB of high-class buffers demoted, or at least 64 MiB of cache-class memory demoted with no page left, in 3 consecutive samples. More layers: the model has CPU layers, or only its head there and it could run on the GPU, nothing of ours is demoted, at least 2 GiB (and the head, when only that can move) is physically free, and 5 minutes (the quiet period: a rebuild costs a reload) passed since the last rebuild; checked at most every 30 s.
2. **Request only.** The monitor raises `Pending` (a `Warning` event for fewer layers); nothing is rebuilt inside a reply. Level 3 goes first: a release restarts the count of samples.
3. **At the next turn** (`Engine.ConsiderRebuild`, from `Session.Sync` through `Engine.EnsureReady`, under the gate before the turn's prefill) the engine samples again and plans with `ModelBuilder.PlanOn` and a `HardwareInfo` built from the sample (other processes' usage as used VRAM); for fewer layers the plan also leaves the high-class bytes D3DKMT reports demoted free, since the bounds that planned the live model are the ones that let them be demoted (a buffer Windows placed in system memory at its creation, under both the DXGI budget and the physically free figure, [Where the card refuses a buffer](#where-the-card-refuses-a-buffer)). The rebuild's VRAM cap counts an in-process `hog-vram` as the VRAM limit does.
4. **Guard** (`MemoryPolicy.RebuildRefusal`). Refused when there is no GPU plan; for fewer layers, when the plan's layers and output head take no less VRAM than the live ones (`PlacementPlan.PlacedBytes`: 9 layers may take less than 4 and the head), or it has no layer; for more, when something is demoted or a plan that leaves 2 GiB more free places no more than the live model (the dead band); in both directions, when the plan's decode estimate does not beat the speed measured over the last reply of at least 16 tokens, if that reply ended after the pressure began (or after the memory came back; `LayerRebuildMonitor.MeasuredFor`): an older speed says nothing about the model now, and the last reply before pressure that began while the engine was idle would refuse nearly every rebuild the next turn considers. A refused direction waits 30 s, doubled by each refusal in a row while its condition holds (up to 16 minutes), and its warning and refusal are logged once per reason (`RebuildRequest.Again`).
5. **Rebuild** (`Engine.RebuildLayers`): the device-loss path's `BuildModel` with VRAM capped at the planned size, on the same device. If that build fails it falls back to the previous placement (layers and output head), then the CPU. The governor's events carry over (`MemoryGovernor.Inherit`).
6. **State moves across.** `Session.SaveForRebuild` reads each layer's KV, QSA index keys, recurrent state, checkpoints and speculation slots into host arrays (`IKvLayer.Save`, one layout on CPU and GPU, the QSA index widened to fp32 on the CPU); `RestoreAfterRebuild` writes them into the rebuilt layers (`IKvLayer.Load`) with the token log, RoPE positions and draft state. The next turn reuses its whole prefix instead of re-prefilling (10-30 s for a server session after a device loss). A session that cannot get a KV cache afterwards starts over.
7. **Back-off.** Fewer layers within 5 minutes of more doubles the quiet period, up to 16 minutes; more layers that last 5 minutes reset it.
8. **Report.** One `Rebuild` event: GPU layers after it, the model's layers, the state moved and the time. The app shows it as a notice.

`LayerRebuildTests`, small models on the GPU with a scripted probe: a rebuild in place is bit-exact against the uninterrupted session on Qwen3-0.6B, Qwen3.5-0.8B (58 MiB of state moved) and a tiny Qwen4. A rebuild to half the plan's bytes (Qwen3-0.6B 28 -> 16 layers, Qwen3.5-0.8B 24 -> 15) continues as a fresh load at that plan would (Qwen3 exact; Qwen3.5 top-1 100%, mean KL 3.3e-4, as the CPU layers' kernels round differently). Scripted critical demotion gives no rebuild mid-reply, one at the next turn reusing the whole prefix, and one back up once memory returns, with replies equal to a run without pressure.

Under real pressure on the RX 6800 the trigger did not fire ([Measurements](#measurements)): Windows took cache pages first, then demoted the other process's own buffers rather than our high-class ones, as the [Residency priorities](#residency-priorities) intend. The rebuild is a fallback for drivers or workloads that behave otherwise, and for dense models.

## Measurements

`dllm run` turns of 300 tokens at temperature 0; a second process (`dllm dev hog`) holds VRAM from before turn 3 to after turn 5, then 35 s idle. Decode in tok/s per turn.

- **Without the governor** (Qwen3-30B-A3B, 8 GiB held): 4.0 GiB of the cache demoted (D3DKMT), our PDH shared usage 4.1 GiB, decode 20-23 against 66-77 idle. With the governor the same run recovered to 54 (a 5-page cache).
- **Qwen3-30B-A3B, 8 GiB held:** 34 (cold), 73 idle; 39, 32, 25 while held; 37, 40 after the release, then 60, 41, 68, 64 as the cache grew back. 6 of 12 pages dropped in one check (D3DKMT +6.0 GiB). At 30 s a page added at 3.9 GiB free let Windows move the hog's buffers in and demote our page 7 within a second (the back-off case). After the release the 7 pages came back in 24 s, one every 3 s.
- **Qwen4-35B-A3B, 8 GiB held:** 15 (cold), 36 idle; 6 of 9 pages dropped in one check; 19, 19, 23 while held; 30, 33, then 45 after the release as pages came back.
- **RAM arena** (Qwen3-30B-A3B on the GPU, `expert-arena=8G`, `ram-reserve=6G`, a second process committing 12 GiB; commit limit 39.5 GB): at load (4.1 GiB commit headroom) the arena gave back 3.9 GiB; with the hog (1.1 GiB headroom, 6.2 GiB available) another 3.7 GiB within 3 s, to its floor of 160 slots, and nothing failed. After the release it grew 1 GiB every 3 s to 3.5 GiB, where the commit-headroom dead band stopped it. Decode 44 idle, 19-38 at the floor, 36-46 after (noisy: the CPU computes the misses).
- **Real pressure with `memory-rebuild=on`** (Qwen3-30B-A3B, 280-310 s idle after the release): a 14 GiB hog at 8K context took 6 of 12 pages (all below the high class); 69 and 87 idle, 40, 32, 35 held, 50, 47, 58, 50 after, no rebuild. At 32K context (4 GiB of dense weights, KV and scratch) with the cache capped at 1000 slots and a 12 GiB hog touching its memory every 0.5 s as a game would, Windows demoted the hog's own buffers (12.3 GiB used against an 8.2 GiB budget) and none of ours; decode stayed at 26-32. With the full cache that hog pushed 8 GiB of pages into system memory and available RAM fell to 0.9 GB, so the run was stopped; Qwen3.5-35B was not run for the same reason.
- **Idle** (`dllm serve` with Qwen3-30B-A3B and no request, another program holding 4.4 GiB, so 9 of 10 pages after load; `dllm dev hog --gib 8 --seconds 60` started after 50 s idle): 4 pages dropped 3.0 s after the hog was launched, as its allocation completed; a page grown at the end of the quiet period was pushed out a second later with 2 more (the back-off case); after the hog exited, the 5 dropped pages came back while idle, one every 3-4 s from 33 s after the exit, to 9/10, and stayed. No other event in the next 3 minutes, and none with `memory-rebuild=on`.
- **A dense model at the edge** (Qwen3.5-0.8B, `hog-vram=13G`, `dllm serve -c 4096`, `memory-rebuild=on`, 2026-12-22): the load planned every layer into 1.06 GiB beside 13.9 GiB held by all processes, and 0.7 GiB of it was demoted at once: 16.6 tok/s. Planned as before, the rebuild kept every layer ("the plan for the free memory keeps 24 GPU layers"); with the demoted bytes left free it planned 17 layers at 69.9 tok/s, rebuilt in 1.7 s, and the next turns decoded 58.8 and 58.5 with nothing demoted. The demoted 0.7 GiB was the weights' single 763 MiB chunk, refused with 2.0 GiB free ([Where the card refuses a buffer](#where-the-card-refuses-a-buffer)); with the weights packed in 64 MiB buffers, the largest first, the same load places everything and decodes 292-302 tok/s with no rebuild ([decisions](decisions.md#weights-in-buffers-of-64-mib-the-largest-first)).
- **No pressure:** logits bit-identical to the builds before the governor (Qwen3-30B-A3B, Qwen4-35B-A3B) and before the layer rebuild (Qwen3-30B-A3B, Qwen3.5-35B-A3B), by `--debug trace=on --debug show-top=10` over 12 tokens. Decode medians on Qwen3-30B-A3B, 512 tokens, builds alternating: 87.6 before and 87.1 with the governor, 78.1 and 78.1 around the layer rebuild.
