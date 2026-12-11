# Adaptive memory budgets

> **Status (2026-12-11):** Phases 1-8 shipped: the memory governor (`Runtime/Memory/MemoryGovernor.cs`), expert-cache residency priorities and grow-back (`GpuExpertCache`), the elastic RAM arena (`HostExpertArena`), memory events in `/health`, and the layer rebuild (`LayerRebuildMonitor`, `Engine.RebuildLayers`). The rebuild differs from the plan: it moves each session's KV and recurrent state instead of re-prefilling, and it stays opt-in (`--debug memory-rebuild=on`). Still open (section 7): the idle timer, optional reservations, the low-memory notification and a `SetVideoMemoryReservation` trial. The rebuild trigger has not yet fired under real pressure on the RX 6800.

Written 2026-12-10 against master `61120d3`. Phases 1 to 8 are implemented (probe and reporting, planning against physically free VRAM with a load back-off, shrinking the expert cache at step boundaries, residency priorities, growing back, the elastic RAM arena, events, and an opt-in rebuild with fewer or more GPU layers); [section 7](#7-status) says where each phase took the simpler option. `docs/design.md` describes what is built, and the answers the phases gave are marked **[answered]** under [Open questions](#open-questions-and-risks).

Provenance tags used below:

- **[doc]** stated by Microsoft documentation (links in [Sources](#sources)).
- **[hdr]** read from the Windows SDK header `shared/d3dkmthk.h` (10.0.28000.0) on this machine.
- **[measured]** recorded in `docs/history.md` or in code comments from earlier measurements.
- **[sampled]** read with `Get-Counter` on the dev machine while writing this (read-only, no model run).
- **[inferred]** my reading of the above; not confirmed by a document or an experiment. Each one is listed again under [Open questions](#open-questions-and-risks).

## 1. Summary

The user's direction, "use as much as there is, and shrink when we find it's not enough", is the right mechanism and is enough for the two incidents, with two corrections to what the words mean on Windows:

1. **"As much as there is" is not the DXGI budget.** The budget is a per-process hint. It does not subtract what other processes physically hold. Plan against the smaller of the DXGI free budget and the adapter's physically free dedicated memory.
2. **"Find it's not enough" cannot wait for an error.** Nothing fails and the budget is not exceeded: Windows places or moves whole buffers into system memory and the only symptom is speed. Detection has to look for demotion itself.

The recommended mechanism is a `MemoryGovernor` that runs on the forward thread at step boundaries:

- It samples cheap signals (demoted bytes, shared usage, budget, RAM) about once a second.
- When they move, it times a small GPU read of each elastic buffer to find which ones live in system memory.
- It drops demoted 1 GiB expert-cache pages at once. Their experts fall back to the CPU miss path that decode already uses, and that path is faster than a GPU reading over PCIe.
- It adds pages back one at a time after a quiet period, with a back-off when a new page does not stay in VRAM.
- Residency priorities make Windows demote cache pages before dense weights and KV, so the damage lands where shrinking is cheap.

What the simple version misses, and what the design adds for it:

| Gap | Addition |
| --- | --- |
| No way back after a transient spike | Grow with hysteresis (section 4.4) |
| Dense weights or KV demoted instead of cache | Residency priorities (4.5); rebuild between turns as a last resort (4.3) |
| Dense models have no cache to shrink | Optional reservations, then rebuild (4.3) |
| Allocation failure at load is fatal | Back off and keep what was allocated (4.1) |
| RAM arena is one fixed commit | Reserve the range, commit on demand, decommit under pressure (4.6) |
| One slow period before the reaction | Accepted: about one check interval |

One finding changes the picture of today's incident and needs a check before any policy is tuned to it: the per-process GPU counters over-count on this machine (section 2.3).

## 2. Detection: what Windows exposes

### 2.1 Why DXGI says "under budget" while pages are demoted

Incident 1 **[measured]** (`docs/history.md:282`): PDH showed 9.5 GB dedicated and 4.1 GB shared for the process, while DXGI reported 13.2 GB of local usage under a 15.6 GB budget.

- **The budget is a per-process cue, not free memory.** "The size of the budget is meant as a cue to let the application know what to size itself to", and it "generally will only be imposed when the system is under memory pressure" **[doc: Process residency budgets]**. A 15.6 GB budget on a 16 GB card, with other processes holding 2 GB, shows it does not subtract their usage **[measured]**. The budgets of all processes can add up to more than the card **[inferred]**.
- **`CurrentUsage` of the local group is accounting, not placement.** 9.5 + 4.1 = 13.6 GB is the DXGI local usage (13.2 GB) plus our real system-memory buffers. So a demoted buffer stays charged to the local group **[inferred from the measurement]**. The kernel statistics support this: the per-process segment-group record has `Budget`, `Requested`, `Usage` and a separate `Demoted[5]` array **[hdr]**, so demoted bytes are tracked next to usage, not removed from it.
- **Placement is physical and per allocation.** A committed buffer is one allocation and is placed whole. If the local segment has no room for it, it goes to system memory at creation **[measured: 3 x 4 GiB gave 2 resident, 12 x 1 GiB all resident, `docs/history.md:282`]**.
- **The documented over-budget behaviour is different from what we see.** The docs describe freezing the process or failing creation, and say the kernel shifts heaps to system memory "only as an extreme last resort" and that applications "should not rely on the over-budget behavior of the kernel" **[doc: Residency]**. On this RX 6800 demotion happens under budget, silently, as the first resort **[measured]**.

`HardwareInfo.UsableVram` (`src/DirectLLM/Runtime/Planning/HardwareInfo.cs:62-70`) computes `budget - our usage`, then takes 92% or subtracts 512 MiB. With 4 GB held by others it plans about 14 GB on a card with 12 GB physically free. That is both incidents.

### 2.2 Signals

| Signal | What it tells | Cost | Reliability | Use |
| --- | --- | --- | --- | --- |
| `IDXGIAdapter3::QueryVideoMemoryInfo` LOCAL | Our budget and our accounted usage | microseconds | Exact for what it is, but blind to demotion and to other processes | Upper bound when sizing; overrun warning (`GpuModel.LoadWarnings`, `src/DirectLLM/Gpu/GpuModel.cs:41-52`) |
| Same, NON_LOCAL | Our system-memory usage as DXGI accounts it | microseconds | **Unknown** whether it rises on demotion; history only records the local figure | Phase 1 measures it. If it does rise, it is the cheapest demotion signal |
| `RegisterVideoMemoryBudgetChangeNotificationEvent` | The budget changed | An event handle | Fires for budget changes only **[doc]**. Demotion under an unchanged budget does not fire it **[inferred]** | Trigger for an early check, never a decision |
| PDH `GPU Adapter Memory(luid..)\Dedicated Usage` | Dedicated memory in use by all processes | A few ms per collect, refreshed about once a second | Microsoft names the adapter-wide figure as the accurate one **[doc: KB 4490156]** | Physical free VRAM for sizing and for growing |
| PDH `GPU Process Memory(pid_.._luid_..)\Dedicated Usage`, `Shared Usage` | Our process: where its memory really is | Same | Our own values matched reality in incident 1. Other processes' values over-count (2.3). Documented leak-like bug **[doc: KB 4490156]** | Demotion signal: our shared usage above our known system-memory buffers |
| `D3DKMTQueryStatistics`, type `PROCESS_SEGMENT_GROUP` | `Budget`, `Requested`, `Usage`, `Demoted[priority class]` for our process **[hdr]** | One syscall | "Reserved for system use" **[doc]**: undocumented, layout may change. Task Manager's data comes from the same kernel components **[doc: GPUs in the Task Manager]** | Best coarse signal if it works: demoted bytes, split by the priority class we assign |
| `D3DKMTQueryStatistics`, type `SEGMENT` / `SEGMENT_GROUP_USAGE` | `CommitLimit`, `BytesResident` per segment; `AllocatedBytes`, `FreeBytes` per group (WDDM 3.1) **[hdr]** | One syscall | Same caveat | Alternative source of physical free VRAM |
| GPU read probe (new) | Whether one of our buffers is in VRAM or system memory | About 0.2 ms per buffer in VRAM, 3-4 ms when demoted | Direct measurement: VRAM reads at 350 GB/s, system memory at about 9 GB/s (`CostModel`, `docs/history.md:151`) | The only per-buffer answer; decides which page to drop |
| Decode time per token | Something got slower | Free | Also moves with CPU load and prompt length | Trigger for a probe only |

Residency APIs:

- **`MakeResident` / `Evict`.** They manage explicit residency: evicted content may be paged out to disk, and `Evict` "enables page-out" **[doc]**. They do not report or undo demotion to system memory. D3D12MA's documentation makes the same distinction between automatic demotion and explicit eviction **[doc]**. The docs also say "destruction of heaps is a more reliable technique to free up residency" **[doc: Residency]**. The device comment already says the engine never evicts (`src/DirectLLM/Gpu/GpuDevice.cs:34-36`). Keep it that way: shrink by destroying buffers.
- **`EnqueueMakeResident` with `D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET`.** Returns `E_OUTOFMEMORY` when the operation "would exceed the application's current memory budget" **[doc]**. It tests against the same budget that was wrong in both incidents, so it cannot detect this problem.
- **`ID3D12Device1::SetResidencyPriority`.** Influences "which heaps and resources will be preferred to stay resident when memory pressure requires that some of its resources be demoted" **[doc: Residency]**. This is the one API that talks about demotion. See 4.5.
- **`SetVideoMemoryReservation`.** A hint for "the amount of physical memory they cannot go without". It "won't ever give an application a higher budget", and it is "not guaranteed to be available to the application when the application isn't the foreground application" **[doc]**. `dllm` never owns a foreground window, so expect little. See 4.1.

**Can we tell which heaps were demoted?** No API answers per heap. Two partial answers:

- `Demoted[]` is split by five priority classes **[hdr]**. If cache pages and critical buffers get different classes, the array says which group lost memory.
- The read probe answers per buffer. One compute dispatch sums 32 MiB of the buffer and is timed with the existing timestamp regions (`src/DirectLLM/Gpu/GpuDevice.Timing.cs:36`, `:85`). Take the fastest of three runs, because another process's GPU work can delay a dispatch. Classify against the calibrated VRAM bandwidth: below about 30 GB/s means system memory. The 35x gap leaves a wide margin.

### 2.3 Today's numbers do not add up

**[sampled]** at the time of writing, on the RX 6800:

- `GPU Adapter Memory\Dedicated Usage`: 4,006 MiB for all processes together; shared 433 MiB.
- `GPU Process Memory\Dedicated Usage`: dwm 2,724 MiB, zen 2,699 MiB, a running `testhost` 1,782 MiB, others about 600 MiB. That sums to about 7.8 GB.

The per-process sum is nearly twice the adapter total. Microsoft documents both effects: memory shared across processes is counted in each of them **[doc: GPUs in the Task Manager]**, and the per-process counters show leak-like growth **[doc: KB 4490156]**. So "zen and dwm hold 2.7 GB each" is probably an over-count, and the VRAM other processes really held may be nearer 2 GB.

Consequences:

- Size from the adapter-wide figure, never from the sum of other processes.
- Today's 13.7 and 11 tok/s are consistent with demotion but that is not shown. Phase 1 reports demoted bytes directly; run it before tuning thresholds.

### 2.4 RAM signals

| Signal | What it tells | Use |
| --- | --- | --- |
| `GlobalMemoryStatusEx` `ullAvailPhys` | Free plus standby physical memory | Already probed once (`HardwareInfo.cs:116-120`); sample it periodically |
| `GlobalMemoryStatusEx` `ullAvailPageFile` | Commit headroom | A `MEM_COMMIT` fails on the commit limit, not on physical memory. The arena commits everything at once (`src/DirectLLM/Storage/HostExpertArena.cs:70-76`), so this is the number that predicts its OOM |
| `CreateMemoryResourceNotification(Low)` | System-wide low physical memory **[doc]** | Last-ditch trigger. The default threshold is very low (tens of MiB, from memory; not verified here), so it fires too late to be the main signal |
| `GetProcessMemoryInfo` working set against touched arena bytes | The OS trimmed us | The arena is private memory: trimmed pages go to the pagefile and come back by hard fault, which is slower than re-reading the expert from the GGUF |
| `QueryWorkingSetEx` on arena pages | Exactly which slots are paged out | The RAM counterpart of the read probe; sample a few slots |
| Our GPU shared usage | Demoted VRAM is system RAM | 4.1 GB of demoted cache is 4.1 GB less RAM. The slow-test OOM may partly be our own demoted pages **[inferred]**. Fixing VRAM first also relieves RAM |

Notes:

- **mmap source.** File-backed pages are standby memory the OS reclaims without paging out. It adapts by itself; the failure mode is thrash, which is why the arena exists (`docs/history.md:211`). The governor only reports for the mmap.
- **Large pages.** `MEM_LARGE_PAGES` memory is locked and non-pageable, needs `SeLockMemoryPrivilege`, and needs contiguous physical memory. It cannot be trimmed, which is the opposite of sharing. Do not use it for the arena.

## 3. Prior art

| Project | What it does | Adaptive at run time? |
| --- | --- | --- |
| **ds4** (`C:\Users\asaka\Source\ds4`, `68112aa`) | Sizes the CUDA expert cache from `cudaMemGetInfo` free memory minus an 8 GiB reserve. Then "A budget is a hint. Back off before publishing any live slots": on allocation failure it retries at 3/4 capacity, down to the batch's unique experts (`ds4_cuda.cu:29059-29088`). The automatic SSD cache takes 80% of the recommended bytes, because higher values tripped the OOM killer on unified memory (`ds4_ssd.c:80-106`). An optional F16 cache disables itself after a failure and falls back to the native kernels (`ds4_cuda.cu:16502-16506`). `--simulate-used-memory` locks RAM to test low-memory behaviour (`ds4_ssd.c:142`). | Only at allocation. Nothing shrinks later. |
| **strata** (`C:\Users\asaka\Source\strata`) | Budget = device free x fraction (default 0.85, at most 0.95) minus a per-device workspace reserve of 256 MiB to 1.5 GiB (`src/engine/runtime_support.cpp:95-128`, `src/models/common/placement_model.cpp:27-31`). Host capacity = `MemAvailable` minus workspace and reserve (`src/engine/placement.cpp:361`, `:575-592`). | No. Plan once. |
| **llama.cpp** (local checkout `b40e0def7`) | `--fit on` adjusts unset parameters to device memory. It reads free memory per device, keeps a margin of 1024 MiB per device (`--fit-target`, `common/common.h:510`), first reduces the context, then moves layers off the device (`common/fit.cpp:460-547`). The checkout's MoE cache pins at most half of RAM and leaves 4 GiB (`src/llama-moe-cache.cpp:819-825`). | No. Fit at load. |
| **D3D12 guidance** | "Classify, budget and stream": critical, scaled, reused and streaming resources; "re-evaluate less than once per-frame" for scaled ones. "Even simple applications are strongly recommended to watch for negative budget changes and destroy unused API objects roughly once a frame" **[doc]**. | Yes: the model games follow. |
| **D3D12MA** | Query the budget instead of total capacity, stay under it, mark non-essential allocations `WITHIN_BUDGET` so they fail instead of over-allocating, and give critical pools a high residency priority to "minimize the chance that an entire large heap is demoted to system memory" **[doc]**. | Leaves the reaction to the application. |
| **Dawn** (Chromium WebGPU) | Residency manager: caps itself at 95% of the budget, keeps an LRU of heaps and evicts until under budget (reported by a web search of its source; not read in full here). | Yes, against the DXGI budget. |

Lessons:

- All three LLM engines size from **device free memory**, not from a per-process budget. DirectLLM is the exception, and that is the direct cause of over-planning.
- None of them adapts after load. Games do, by streaming: an elastic class of resources with a floor, re-evaluated every frame against a moving budget. The expert cache is DirectLLM's streaming class, and a decode step is its frame.
- ds4's "a budget is a hint, back off until allocation fits" is worth copying for both allocations that can fail (cache pages and the arena commit).
- Dawn and D3D12MA trust the DXGI budget. Incident 1 shows that is not enough on this machine. A demotion check has to sit on top.

## 4. Policy

### 4.1 Initial sizing

- **Available VRAM** = min(DXGI budget - our usage, adapter dedicated total - adapter dedicated usage of all processes). Keep today's margin on top: 92% or 512 MiB (`PlacementSolver.cs:10-11`), and the 768 MiB expert reserve (`PlacementSolver.cs:13-17`, `:287`).
- **Do not add more headroom.** The governor corrects mistakes, and extra headroom costs speed on every run. The reserve only has to cover what other programs allocate between two checks.
- **Allocation failure is a size hint.** `GpuExpertCache` disposes everything and throws when one page fails (`src/DirectLLM/Gpu/GpuExpertCache.cs:24-36`). Keep the pages that were created if they hold at least `PlacementSolver.MinSlots` (`PlacementSolver.cs:21`). The arena does the same with its commit: retry at 3/4, down to `ExpertStore.MinSlots` (`src/DirectLLM/Storage/ExpertStore.cs:216`).
- **Verify after load.** Probe every cache page and weight chunk once after `device.Flush("load")` (`src/DirectLLM/Runtime/ModelBuilder.cs:250`). Drop demoted cache pages before the first token. This covers a stale or wrong free figure.
- **Reservation.** Call `SetVideoMemoryReservation(Local, critical bytes)` for dense weights, KV and scratch, capped by `AvailableForReservation`. It is one call and it is the documented way to state a floor. Measure whether it changes anything for a windowless process before relying on it. It is not part of the mechanism.

### 4.2 When to check

All checks and actions run on the forward thread under `Engine.Gate`. `GpuDevice` is not thread-safe (`GpuDevice.cs:39`), so no governor thread ever touches the device.

| Tier | When | Work | Cost |
| --- | --- | --- | --- |
| Gate | Every `Session.BeginForward` (`src/DirectLLM/Runtime/Session.cs:198`) | Compare a timestamp; return unless a second has passed or an event flag is set | Nanoseconds |
| Sample | About once a second while forwarding, and at the start of each turn | DXGI, D3DKMT or PDH, RAM | Microseconds to a few ms |
| Verify | When a sample moves: demoted or shared bytes up, budget event, physical free near zero, decode 30% slower than this plan's best. Also every 30 s of generation | Read probe of elastic buffers first, then critical ones | About 10 ms when all is well |
| Events | Budget-change event and low-memory notification, through `ThreadPool.RegisterWaitForSingleObject` | Set a flag that forces a sample at the next boundary | None on the forward thread |
| Idle | Later phase: a timer takes the gate when it is free | Sample and shrink while no request runs, so an idle server gives memory back | - |

Per token is too often for a probe and too rare during a long prefill. A prefill is one `ForwardInto` with many chunks (`src/DirectLLM/Model/Transformer.cs:89`). A later phase adds the gate check between chunks.

### 4.3 How to shrink

Ordered by cost. Each level is tried only when the one above has nothing left.

| Level | Action | Frees | Safe when | State lost |
| --- | --- | --- | --- | --- |
| 1 | Drop expert-cache pages found demoted | 1 GiB each, and the same amount of RAM | Between any two steps | Cached copies only |
| 2 | Shrink the RAM arena | Slot by slot | Between any two steps | Cached copies only |
| 3 | Drop optional reservations: DirectML attention (`ModelBuilder.cs:197-201`), the prefill stream, prefill-only cache slots | 100s of MiB | Between turns | None; prefill gets slower |
| 4 | Rebuild with fewer GPU layers through the device-recovery path (`Engine.RecoverCore`, `src/DirectLLM/Runtime/Engine.cs:365-380`) | Anything | Between turns | Every session's KV; sessions re-prefill |

Level 1 rules:

- **Drop exactly the pages the probe finds in system memory.** A demoted page is worse than no page. Its hits are read over PCIe at about 9 GB/s, while a miss runs on the CPU at about 25 GB/s (`CostModel`). This is why the decode miss policy is already `Cpu` (`docs/history.md:149`).
- **Dropping is immediate.** There is no hysteresis on the way down.
- **Floor.** Below `PlacementSolver.MinSlots` drop every page: all experts then run on the CPU.
- **If the probe is unavailable**, drop `ceil(demoted bytes / page bytes)` pages from the highest index and sample again.

Level 4 rules:

- Only when critical buffers are demoted, the state has lasted for several checks, and the estimate for the smaller plan beats the measured speed.
- Never inside a request. Opt-in at first.
- The existing path already clears sessions and re-plans against the current budget (`Session.cs:198-207`).

### 4.4 How to grow back

Grow one page per check, and only when all of these hold:

- The cache had misses since the last check. A cache that holds everything needs no page.
- No demotion was seen for the quiet period: 30 s at first.
- Physical free VRAM is at least one page plus 1 GiB. Shrinking triggers at zero margin, so the dead band is more than 1 GiB wide.
- The live size is below the plan's maximum.

After creating the page, probe it. If it is in system memory, destroy it at once and count a failed grow.

Back-off: each failed grow, or a page dropped within 5 minutes of being added, doubles the quiet period, up to 16 minutes. A page that survives 5 minutes resets it. This is the instant-decrease, slow-increase shape of congestion control, and it also stops two adaptive programs from chasing each other.

The RAM arena grows the same way: on arena misses, with available RAM above a high-water mark (6 GiB), by committing more slots.

### 4.5 Residency priorities

Recommendation: **set ours deliberately, with cache pages lowest.**

Today every `Device` buffer is created with `AllowUnorderedAccess` (`src/DirectLLM/Gpu/GpuDevice.Resources.cs:56`). The default algorithm puts UAV resources in the high bucket and ranks them by size: `HIGH + size / 10 MB` **[doc: Residency, default priority algorithm]**. Two consequences:

- A 1 GiB cache page has the same priority as a 1 GiB weight chunk.
- Small critical buffers (per-layer KV, scratch, the slot map) rank **below** cache pages.

The planner comments record the result: dense weights were demoted with `--hog 8` and attention matvecs ran 15x slower (`PlacementSolver.cs:13-17`).

Scheme, using the existing `GpuDevice.SetResidencyPriority` (`GpuDevice.Resources.cs:132-149`), which only the hog uses today:

| Class | Buffers | Priority |
| --- | --- | --- |
| Critical | Weight arena chunks, KV and recurrent state, scratch, slot map, MoE tables | `HIGH`. Not above it: higher values are "discouraged" **[doc]** |
| Elastic | Expert-cache page i | `NORMAL - i`. Arbitrary values are allowed **[doc]** |
| Test hog | `HoldVideoMemory` | `MAXIMUM`, as today (`GpuDevice.Memory.cs:71-72`) |

Effects:

- Windows demotes the highest cache page first. The probe starts there, and the common case costs one probe.
- `Demoted[]` by priority class separates "cache lost memory" (normal) from "critical lost memory" (high), with no probe.
- We give way to other programs sooner. That is intended: they keep their memory, we shrink, and shrinking also returns the RAM.

Whether priorities order demotion on this driver, and whether they matter at creation time, is unverified. Phase 4 measures it before the scheme is trusted.

### 4.6 RAM arena

- **Reserve, then commit on demand.** Reserve address space for the planned maximum and commit only the live range. Today it is one `MEM_COMMIT | MEM_RESERVE` call (`HostExpertArena.cs:70`).
- **Shrink** when available physical memory stays under a low-water mark (2 GiB) for two checks, or commit headroom falls under 2 GiB. Retire slots from the high end, evict what they hold, and `MEM_DECOMMIT` the range. Target: restore `HostReserveBytes` (4 GiB, `PlacementSolver.cs:32`).
- **Floor**: `ExpertStore.MinSlots`. Below it the arena cannot serve a prefill batch.
- **Order**: act on VRAM first in the same check. Dropping demoted cache pages frees RAM without touching the arena.

### 4.7 What happens mid-request

- Level 1 and 2 actions change only caches of file data. KV, recurrent state, checkpoints and logits are never touched, so they are safe between any two forward steps, including between two decoded tokens.
- They run where no MoE batch is open. Pins are per batch (`ExpertSlotLru.BeginBatch`, `src/DirectLLM/Gpu/ExpertSlotLru.cs:65`), and background uploads take a slot only when they commit (`src/DirectLLM/Gpu/GpuMoeShared.cs:347-380`). So no slot is held across the boundary.
- GPU work already recorded may still read a dropped page. Buffer release is deferred to the fence of the last list that used the buffer (`GpuDevice.Resources.cs:87-92`), so this is already safe.
- The GPU slot map must say "not cached" before the next decode step reads it. `InvalidateSlot` records that copy in stream order (`GpuMoeShared.cs:334-343`).
- Level 3 and 4 wait for a turn boundary. A request that started on the larger plan finishes on it, slowly if need be.
- Output: a dropped page moves experts from GPU kernels to CPU kernels. Both paths already mix in every decode step, within parity tolerance. Runs are therefore not bit-identical under different memory pressure. That is already true today, because background uploads depend on timing.

## 5. Fit with the current code

### 5.1 Roles

- **Planner: plan once, as today.** `PlacementSolver.Solve` stays pure (`PlacementSolver.cs:327`). Its result becomes the starting layout plus bounds: the critical set is fixed, and each elastic item gets `[min, planned, max]`. For the cache, max is what the solver already computes as the page cap and the expert count (`PlacementSolver.cs:294-300`).
- **Governor: adjust within the bounds.** It never moves layers or changes modes by itself. Level 4 asks the engine for a rebuild, which runs the planner again.
- **Probe: one interface for every signal**, so tests can fake it.

### 5.2 API sketch

New namespace `DirectLLM.Runtime.Memory` (files under `src/DirectLLM/Runtime/Memory/`):

```csharp
public readonly record struct MemorySnapshot(
    ulong VramBudget, ulong VramUsage, ulong VramNonLocalUsage,   // DXGI, this process
    ulong AdapterDedicatedTotal, ulong AdapterDedicatedUsed,      // all processes; 0 = unknown
    ulong ProcessDedicated, ulong ProcessShared,                  // PDH; 0 = unknown
    ulong? DemotedElastic, ulong? DemotedCritical,                // D3DKMT by priority class; null = unknown
    ulong RamAvailable, ulong RamTotal, ulong CommitAvailable,
    bool BudgetChanged, bool LowMemory, long Timestamp);

public interface IMemoryProbe : IDisposable
{
    MemorySnapshot Sample();
}

public enum MemoryTier { Vram, Ram }

/// <summary>Something the governor may resize. Every member is called under the engine gate, between steps.</summary>
public interface IElasticMemory
{
    string Name { get; }
    MemoryTier Tier { get; }
    ulong Bytes { get; }
    ulong MinBytes { get; }
    ulong MaxBytes { get; }
    ulong StepBytes { get; }

    /// <summary>VRAM items: probes the item, releases what sits in system memory, returns the bytes released.</summary>
    ulong DropDemoted();
    ulong Shrink(ulong bytes);
    /// <summary>Returns the bytes added; 0 when the allocation failed or did not stay in VRAM.</summary>
    ulong Grow(ulong bytes);
    bool WantsMore { get; }   // misses since the last call
}

public sealed class MemoryGovernor
{
    public MemoryGovernor(IMemoryProbe probe, MemoryPolicy policy, Action<string> log);
    public void Register(IElasticMemory item);
    public void OnStepBoundary(bool turnStart);
    public MemoryStatus Status { get; }
}
```

`MemoryPolicy.Decide(snapshot, state)` is a pure function that returns an action, tested like the solver. Thresholds live in `MemoryPolicy` as named constants with their measurements, like `PlacementSolver`.

### 5.3 Classes that change

| Class | Change |
| --- | --- |
| `HardwareInfo` (`Planning/HardwareInfo.cs:62-70`, `:74-96`) | New `AdapterDedicatedUsed`; `UsableVram` takes the min described in 4.1; `Probe` fills it from `IMemoryProbe` |
| `GpuDevice.Memory.cs` (`:14-32`) | `VideoMemory()` also returns reservation fields; new `RegisterBudgetEvent`, `SetReservation`. Vortice already binds both `IDXGIAdapter3` methods, so no Vortice patch |
| New `WindowsMemoryProbe` | DXGI through the device; P/Invoke for `pdh.dll`, `gdi32!D3DKMTQueryStatistics`, `kernel32` memory calls. Self-check: the D3DKMT `Budget` and `Usage` must match DXGI's at startup, else that signal is disabled |
| New `ResidencyProbe` + `probe_read.hlsl` | `MeasureReadBandwidth(GpuBufferRange)` using the timing regions (`GpuDevice.Timing.cs`) |
| `ExpertSlotLru` (`Gpu/ExpertSlotLru.cs`) | `Retire(slot)` and `Restore(slot)`: a retired slot is never handed out by `Allocate` (`:110`). Capacity arrays are sized for the maximum |
| `GpuExpertCache` (`Gpu/GpuExpertCache.cs`) | Pages become individually droppable: `DropPage(i)`, `TryAddPage(i)`, `LivePages`. `Pages` (`:62`, `:90`) is rebuilt after each change. A dropped index binds another live page, which no slot refers to; `ExpertPages.Page` already repeats a page for unused bindings (`Gpu/GpuKernels.cs:737`). Slot numbers of the other pages do not move. Tolerates a failed page at construction (`:24-36`) |
| `GpuMoeShared` (`Gpu/GpuMoeShared.cs`) | Implements `IElasticMemory` for the cache. Drop = `InvalidateSlot` for each cached slot of the page (`:334-343`), retire the slots, dispose the buffer. For many pages at once, the existing `ResetCache` (`:190-202`) is the cheap variant. `GpuMoeBlock` needs no change: it reads `_m.Cache.Pages` on every batch (`Gpu/GpuMoeBlock.cs:305-307`) and resolves slots per batch (`:481-493`) |
| `GpuExpertCache` with per-layer partitions (`:42-54`) | A dropped page removes slots unevenly from the layers' shares. A layer with no slot left computes on the CPU, which `Allocate` returning -1 already means. Re-partitioning is a cache reset, done at a turn boundary |
| `HostExpertArena` (`Storage/HostExpertArena.cs:42-77`) | Reserve the maximum, commit the live range; `Shrink(slots)` and `Grow(slots)` under `_sync`. A pinned or loading slot in the retired range is released when its last pin goes (`Unpin`, `:282`). Slot stride rounded to 4 KiB so ranges can be decommitted |
| `ExpertStore` | Implements `IElasticMemory` for the arena; floor `MinSlots` (`Storage/ExpertStore.cs:216`) |
| `ModelBuilder.CreateGpu` (`Runtime/ModelBuilder.cs:156-300`) | Sets priorities, runs the post-load verify after `:250`, registers elastic items. A post-load hog for tests next to the existing one (`:173-176`) |
| `Engine` (`Runtime/Engine.cs`) | Owns the governor across rebuilds; `MemoryStatus` property next to `ExpertStats` (`:196-205`); level 4 calls `RecoverCore` (`:365`) |
| `Session.BeginForward` (`Runtime/Session.cs:198`) | Calls `governor.OnStepBoundary` after `EnsureReady` |
| `GpuBackend.CheckKvBudget` (`Gpu/GpuBackend.cs:458-468`) | Later: ask the governor to free cache pages for a new session's KV instead of throwing |
| `PlacementPlan` (`Planning/PlacementPlan.cs:17-29`) | `ExpertSlotsMax`, `ArenaSlotsMax`; the plan text names which bound limited the VRAM |

### 5.4 Test strategy

No test in the default run needs memory pressure or a model.

| Level | Tests |
| --- | --- |
| Pure | `MemoryPolicy.Decide` with a `FakeMemoryProbe`: shrink on demoted bytes, quiet period, back-off doubling and reset, dead band, floors. `ExpertSlotLru` retire and restore (`tests/DirectLLM.Tests/ExpertSlotLruTests.cs`). `HostExpertArena` shrink and grow with pinned and loading slots (`HostExpertArenaTests.cs`). `HardwareInfo.UsableVram` with the new bound (`PlannerTests.cs`) |
| GPU, no pressure | Extend `MultiPageCacheMatchesCpu` (`tests/DirectLLM.Tests/GpuMoeRobustnessTests.cs:196`): drop and re-add pages between steps of a generation, with a fake probe that scripts the actions. Logits must match the CPU within the existing tolerance; KV length and recurrent state unchanged |
| Engine, fake probe | `EngineOptions` takes an internal `IMemoryProbe`. A server test scripts "demoted, then quiet" and checks `/health` and that a streaming request completes across a shrink |
| Real pressure, manual and `Slow` | `--hog-after <GiB>`: take the hog after load, at `MAXIMUM` priority, so Windows must demote our buffers. It is in-process, so it tests the probe and the shrink but not other-process accounting. `dllm hog <GiB>`: a second process that holds VRAM until killed, which is the browser case. `--ram-hog <GiB>`: commit and touch RAM after load, like ds4's `--simulate-used-memory` |

Speed assertions in existing tests should skip, with the reason, when `MemoryStatus` shows a shrink during the run.

### 5.5 Telemetry

`MemoryStatus` carries the last snapshot, live, planned and maximum size per elastic item, counts of shrinks, grows and failed grows, and the last action with its reason and time.

| Where | What |
| --- | --- |
| Log, at each action | `memory: dropped expert-cache pages 11-12 (2.0 GiB in system memory; 3.1 GiB of VRAM held by other processes); cache 11/13 pages` |
| Load | `GPU: ... video memory 11.9/15.6 GiB budget, 12.1 GiB physically free` in place of the line at `ModelBuilder.cs:251-254`; a warning when the post-load verify dropped pages |
| `dllm plan` | Budget and physical free, and which one bound the plan (`src/DirectLLM.Cli/Program.cs:310`) |
| `dllm run` | One `memory:` line after the expert-cache line (`Program.cs:176-179`), only when something changed or is demoted |
| `dllm chat` `/stats` | The full status (`Program.cs:385`) |
| Server | A `memory` object in `/health` (`src/DirectLLM.Server/DirectLlmServer.cs:310-317`). There is no HTTP `/stats` endpoint today |
| `GenerationStats` | A flag when the turn ran with demoted memory or across a shrink, so a slow turn explains itself |

## 6. Phased plan

Each phase is one agent and one branch, and leaves master working. Phases 1 to 3 are the user's simple version.

| # | Branch | Scope | Outcome |
| --- | --- | --- | --- |
| 1 | `memory-probe` | `IMemoryProbe`, `WindowsMemoryProbe` (DXGI both groups, PDH adapter and process, D3DKMT segment group, RAM), `MemoryStatus`, the load log line, `/stats`, `/health`. A warning when our shared usage or demoted bytes exceed our known system-memory buffers. `dllm hog` and `--hog-after`. No behaviour change | Silent slowdowns become a visible line. Records which signals work on the RX 6800 and answers open questions 1 to 3 |
| 2 | `plan-physical-free` | `HardwareInfo.UsableVram` uses the min of budget-free and adapter-free. Cache construction keeps the pages that were created. Arena commit backs off by 3/4 | Fixes over-planning at load, which is most of both incidents |
| 3 | `cache-shrink` | `ResidencyProbe` and `probe_read.hlsl`; `ExpertSlotLru.Retire`; `GpuExpertCache.DropPage`; `MemoryGovernor` with shrink only; post-load verify; hook in `Session.BeginForward` | Pressure that arrives after load costs about one check interval, then decode returns to the speed of the smaller cache |
| 4 | `residency-priorities` | Explicit priorities; measure with `dllm hog` whether demotion follows them, at creation and later; `Demoted[]` split by class | Demotion lands on cache pages first |
| 5 | `cache-grow` | `TryAddPage`, quiet period, back-off, dead band | Memory returns after the other program closes |
| 6 | `arena-elastic` | Reserve and commit on demand, `Shrink` and `Grow`, RAM thresholds, `--ram-hog` | No OOM from the arena; RAM is given back under pressure |
| 7 | `governor-events` | Budget and low-memory events, checks between prefill chunks, idle timer, optional reservations (level 3), KV for a new session taking cache pages, `SetVideoMemoryReservation` trial | Faster reaction; an idle server yields memory |
| 8 | `replan-rebuild` | Level 4 between turns, opt-in | Dense models and critical demotion have a way out |

Order notes:

- Phase 2 is the smallest change with the largest effect, but it depends on the adapter figure from phase 1.
- Phase 3 works without phase 4: without priorities it probes every page instead of starting at the last one.
- Phases 5 and 6 are independent of each other.

## 7. Status

Where each phase landed, and where it took the simpler option the design left open.

| # | Status | What was built |
| --- | --- | --- |
| 1-3 | Done | See `docs/design.md`, "Memory governor" |
| 4 | Done | Expert-cache page i is created at `NORMAL - i` (`GpuDevice.ElasticPriority`); every other buffer keeps the default `HIGH + size / 10 MB` instead of an explicit `HIGH`, which already ranks it above every page. D3DKMT's `Demoted[]` is split into `KmtDemotedCritical` (high and maximum classes) and the rest; a rise of the critical part logs one warning. `MakeResident`/`Evict` and `SetVideoMemoryReservation` are not used (4.1, 2.2). Measurement: open question 5 |
| 5 | Done | `GpuExpertCache.AddPage`, `ExpertSlotLru.Restore`, `IElasticMemory.Grow`; quiet period 30 s, back-off to 16 min, reset after 5 min, dead band 1 GiB, a grow at most every 3 s, a probe of each new page. A grow also follows a periodic check that found nothing demoted |
| 6 | Done | `HostExpertArena` reserves every slot's range and commits the live ones; `Shrink` retires only free or ready unpinned slots from the high end (simpler than retiring pinned slots on their last unpin: the walk stops there and the next check goes on); `Grow` commits 1 GiB of slots. Thresholds from one debug key, `ram-reserve` (default 2 GiB: shrink under it, to 4 GiB available, grow above 6 GiB plus the step). `dllm dev hog --ram-gib` is the RAM hog (capped to leave 4 GiB available) |
| 7 | Done, in part | `MemoryEvent` (shrink, grow, grow failed, warning) in `MemoryStatus.Events`, `Engine.MemoryEvent` and `/health`'s `memory.events`; DXGI budget-change notifications force an early sample; the governor also runs between prefill chunks. Not built: the idle timer (an idle server keeps its memory until the next request), optional reservations (level 3), the low-memory notification (the once-a-second RAM sample already sees it, and its threshold is too low to be earlier), the `SetVideoMemoryReservation` trial |
| 8 | Done, opt-in | `memory-rebuild=on` (off by default). Trigger, request at the next turn, plan from a fresh sample, the guard against the measured speed, the way back after 5 minutes with a 2 GiB dead band, and the back-off follow the plan below. Two places took a different option: sessions keep their state instead of re-prefilling from the token log (`IKvLayer.Save`/`Load` move each layer's KV, QSA index keys, recurrent state, checkpoints and speculation slots through host arrays, so the next turn reuses its whole prefix), and the rebuild calls the device-loss path's `BuildModel` under a VRAM cap of the planned size rather than `RecoverCore` (the device stays). The trigger and refusal are pure (`MemoryPolicy.RebuildSignal`, `RebuildRefusal`) and the request logic is `LayerRebuildMonitor`; `LayerRebuildTests` covers in-place and fewer-layer rebuilds on Qwen3, Qwen3.5 and Qwen4 and the scripted pressure case |

Measurements (RX 6800 16 GB, 32 GB RAM; `dllm run` turns of 300 tokens at temperature 0, a second process `dllm dev hog` from before turn 3 to after turn 5, then 35 s idle):

- **Qwen3-30B-A3B, 8 GiB of VRAM held**: decode per turn 34 (cold), 73 idle; 39, 32, 25 while held; 37, 40 after the release, then 60, 41, 68, 64 as the cache grew back. The governor dropped 6 of 12 pages in one check (D3DKMT +6.0 GiB). At 30 s it added page 1 while the hog still held its memory (3.9 GiB physically free); Windows moved the hog's buffers in and demoted our page 7 within a second, which the governor dropped (the back-off case). After the release it grew the 7 pages back in 24 s, one every 3 s.
- **Qwen4-35B-A3B, 8 GiB of VRAM held** (run stopped after turn 8): 15 (cold), 36 idle; the governor dropped 6 of 9 pages in one check; 19, 19, 23 while held (one early grow pushed out page 7 again, as above); after the release 30, 33, then 45 as pages 4 and 5 came back.
- **RAM arena** (Qwen3-30B-A3B on the GPU, `expert-arena=8G`, `ram-reserve=6G`, a second process committing 12 GiB of RAM): on this machine commit headroom, not available RAM, was the limit (commit limit 39.5 GB). At load (4.1 GiB headroom) the arena gave back 3.9 GiB; with the hog (1.1 GiB headroom, 6.2 GiB available) another 3.7 GiB within 3 s, down to its floor of 160 slots, and nothing failed. After the release it grew 1 GiB every 3 s to 3.5 GiB, where the commit-headroom dead band stopped it. Decode 44 idle, 19-38 at the floor, 36-46 after the grow (turn-to-turn noise is high: the CPU computes the cache misses).
- **No pressure**: logits bit-identical to master (`--debug trace=on --debug show-top=10`: hidden-state checksums of every block and the top-10 logits of 12 tokens) on Qwen3-30B-A3B and Qwen4-35B-A3B. Decode tok/s on Qwen3-30B-A3B, 512 tokens, master and this build alternating, 5 rounds in a quiet period: master 87.6 / 87.9 / 87.6 / 87.7 / 83.8, this build 87.1 / 86.4 / 87.6 / 87.4 / 78.9 (medians 87.6 and 87.1, within noise). The Qwen4 A/B was too noisy to read (12-53 tok/s on both builds while another agent's tests loaded the CPU) and was not repeated.

- **Phase 8, scripted** (`LayerRebuildTests`, the small models on the GPU): a rebuild in place is bit-exact against the uninterrupted session on Qwen3-0.6B, Qwen3.5-0.8B (58 MiB of state moved) and a tiny Qwen4; a rebuild to half the plan's bytes (Qwen3-0.6B 28 -> 16 layers, Qwen3.5-0.8B 24 -> 15) continues as a fresh load at that plan (Qwen3 exact, Qwen3.5 top-1 100%, mean KL 3.3e-4: the CPU layers' kernels round differently); a probe scripting critical demotion gets no rebuild mid-reply, one at the next turn that reuses the whole cached prefix, and one back up once the memory returns, with replies equal to a run without pressure.
- **Phase 8, real pressure** (Qwen3-30B-A3B, `memory-rebuild=on`, the turns above with 280-310 s idle after the release so the 5-minute quiet period passes): the trigger never fired, because Windows never demoted a buffer of the high class. A 14 GiB hog at 8K context: the governor dropped 6 of 12 pages (D3DKMT +6.0 GiB, all below the high class); decode 69 and 87 idle, 40, 32, 35 while held, 50, 47, 58, 50 after the release as the cache grew back one page every 3 s to 12/12. At 32K context (4 GiB of dense weights, KV and scratch) with the cache capped at 1000 slots (6.8 GiB in all) and a 12 GiB hog that touches its memory every 0.5 s (`dllm dev hog` now does, as a running game would), Windows demoted the hog's own buffers (12.3 GiB used against an 8.2 GiB budget) and none of ours; decode stayed at 26-32 tok/s. With the full cache the touched hog pushed 8 GiB of pages into system memory and available RAM fell to 0.9 GB (the 16 GiB working set of the mmap on top), so the run was stopped to keep 4 GB free; Qwen3.5-35B was not run for the same reason. On this driver a second process takes the expert cache (normal class), then loses its own memory to our high-class buffers, which is the case the phase-4 priorities aimed at, so the rebuild is a fallback for drivers or workloads that behave otherwise, and for dense models.
- **Phase 8, no pressure**: logits bit-identical to master on Qwen3-30B-A3B and Qwen3.5-35B-A3B (`--debug trace=on --debug show-top=10`, 12 tokens; Qwen3.5 with `expert-slots=5000` on both, as the free VRAM moved the slot count by 8 between runs and a different miss runs on the CPU kernel). Decode on Qwen3-30B-A3B, 512 tokens, master and this build alternating in a quiet period: master 30.7 (cold) / 78.1 / 78.0 / 78.6 / 78.4, this build 77.9 / 78.3 / 78.1 / 77.7 / 78.2.

### Phase 8 plan: rebuild with fewer GPU layers (built, see the status table)

What it is for: dense weights, KV or scratch demoted (`KmtDemotedCritical` rising), which no cache page can fix, and dense models, which have no cache.

1. **Trigger** (`MemoryPolicy`, pure): `KmtDemotedCritical` at least 256 MiB in three consecutive samples, or `DemotedElastic` > 0 with no live page left. Opt-in through a debug key `memory-rebuild=on` at first.
2. **Request, not action**: the governor sets `RebuildRequested` with the reason and emits a `Warning` event. It never rebuilds inside a step: the rebuild discards every session's KV.
3. **Turn boundary**: `Engine` checks the flag where a request takes the gate and no session is mid-generation (the server's queue, the chat's next turn). It reuses the device-loss path (`Engine.RecoverCore`): dispose the model, plan again with `HardwareInfo` sampled now (the physically free bound already reflects the other process), build. Sessions see the generation change in `Session.EnsureReady` and re-prefill from their token log, as after a device loss.
4. **Way back**: the same path to a larger plan when the plan for the current free memory has more GPU layers than the live one, physically free VRAM has covered the difference plus 2 GiB for the grow quiet period (it starts at 5 minutes here, a rebuild costs a reload), and the back-off of 4.4 applies.
5. **Guard**: rebuild only when the new plan's decode estimate beats the measured speed of the last turn, so a slow but working plan is not thrown away for a reload that ends the same.
6. **Tests**: a fake probe scripting critical demotion against a small model on the GPU with `--vram-limit`, checking a rebuild with fewer layers between two turns, the second turn's output equal to a fresh load at that plan, and no rebuild mid-turn.

Why it was deferred: it needed re-prefill of live sessions to be cheap and visible (a server session loses its KV for a reload of 10-30 s); moving the state instead of re-prefilling removed that. With the priorities of phase 4 the demotion lands on the cache first, so the case is rarer than the design assumed (measured above).

## Open questions and risks

1. **Does DXGI's NON_LOCAL usage rise on demotion?** **[answered]** No. With 8 x 1 GiB buffers and a second process taking 10 GiB, one page went to system memory (13 GB/s probe); DXGI non-local usage stayed at 0.0 GiB and local usage at 8.0 GiB, while the DXGI budget fell to 7.4 GiB (below our usage). D3DKMT's demoted bytes showed the 1.0 GiB at the next sample, PDH's shared usage of our process one second later. PDH and D3DKMT are the signals; DXGI non-local is not.
2. **Does `D3DKMTQueryStatistics` work as read from the header?** **[answered]** Yes, on the RX 6800 (driver of 2026-12): the local group's budget and usage match DXGI's (the runtime check passes), and `Demoted[]` reads exactly 0 until a buffer is demoted, then the demoted bytes. The call uses a zeroed 4 KiB buffer (the struct is 0x328 bytes) and the query union at 0x320, so a different layout can only fail the check.
3. **Was today's slowdown demotion?** **[answered]** Reproduced with a second process holding 8 GiB after a 30B load: 4.0 GiB of the expert cache demoted (D3DKMT), our PDH shared usage 4.1 GiB, decode 20-23 tok/s, against 66-77 idle. With the governor the same run recovered to 54 tok/s (a 5-page cache). A leftover 7 GB process now plans 7.6 GiB (bound by the physically free VRAM) instead of failing at KV creation.
4. **Does Windows promote a demoted buffer back when VRAM frees?** **[answered]** Yes: when the other process exited, the demoted page read at 333 GB/s again within a second and D3DKMT's demoted bytes went back to 0 (PDH's shared usage lagged). Not relied on: the governor drops a demoted page at once. Also seen: dropping our demoted pages let Windows move the other process's system-memory buffers into the freed VRAM and demote our next pages, so an 8 GiB hog at maximum priority cost 7 pages in four steps.
5. **Do residency priorities order demotion on the AMD driver, across processes and at creation time?** **[answered]** In part. 8 x 1 GiB buffers, a second process taking 10 or 12 GiB: with default priorities buffer 1 was demoted (D3DKMT high class); with buffers 4-7 at `NORMAL - i` buffer 5 was demoted (below high), in both runs. The priority chooses the class Windows demotes from, not the order inside it (5, not 7), so the governor probes every page instead of the last one only.
6. **Is a committed buffer always demoted whole?** The 4 GiB page measurements say so. The probe samples two regions per buffer at first and records any disagreement.
7. **Probe noise.** Another process's GPU work can stretch a timed dispatch. The fastest of three runs and the 35x gap should absorb it; a game at full load is the case to test.
8. **PDH cost and lag.** About a second of lag, and a few ms per collect. If collection is slow on some machines, move it off the forward thread and read the last value.
9. **Per-layer cache partitions** lose slots unevenly when a page is dropped. Accepted until the next turn boundary.
10. **Reaction time.** One check interval of slow decode; since phase 7 the governor also runs between prefill chunks, and a budget-change notification makes the next step sample at once.
11. **Low-memory notification threshold.** Quoted from memory as tens of MiB; not verified.
12. **The link between demoted VRAM and the slow-test RAM OOM** is plausible but not measured.

## Sources

Microsoft:

- [Residency](https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency)
- [Memory management strategies](https://learn.microsoft.com/en-us/windows/win32/direct3d12/memory-management-strategies)
- [DXGI_QUERY_VIDEO_MEMORY_INFO](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info)
- [IDXGIAdapter3::SetVideoMemoryReservation](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-setvideomemoryreservation)
- [IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-registervideomemorybudgetchangenotificationevent)
- [D3D12_RESIDENCY_PRIORITY](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_residency_priority)
- [ID3D12Device::MakeResident](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-makeresident)
- [ID3D12Device3::EnqueueMakeResident](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-enqueuemakeresident) and [D3D12_RESIDENCY_FLAGS](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_residency_flags)
- [Process residency budgets (WDDM 2.0)](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/process-residency-budgets)
- [D3DKMTQueryStatistics](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/nf-d3dkmthk-d3dkmtquerystatistics)
- [GPU Process Memory counters report incorrect value (KB 4490156)](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/gpu-process-memory-counters-report-wrong-value)
- [GPUs in the Task Manager](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)
- [CreateMemoryResourceNotification](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-creatememoryresourcenotification)

Other:

- [D3D12 Memory Allocator: optimal resource allocation](https://gpuopen-librariesandsdks.github.io/D3D12MemoryAllocator/html/optimal_allocation.html)
- Windows SDK 10.0.28000.0, `shared/d3dkmthk.h`: `D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP_INFORMATION`, `D3DKMT_QUERYSTATISTICS_SEGMENT_INFORMATION`, `D3DKMT_QUERYSTATISTICS_MEMORY_USAGE`
- Local checkouts: ds4 `68112aa`, strata, llama.cpp `b40e0def7`
- DirectLLM: `docs/history.md:140`, `:149-151`, `:279-284`
