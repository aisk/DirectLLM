# Decisions

The main technical decisions, why they were taken, and the measurements that still justify them. Each entry says what
would change it. [`design.md`](design.md) describes how the result works; open work is in [`roadmap.md`](roadmap.md).
Entries keep the option names of their time where they quote a measurement.

**GPU and DirectML**

- [D3D12 compute with own kernels; DirectML optional](#d3d12-compute-with-own-kernels-directml-optional)
- [Decode matvec: GGUF blocks in VRAM, several rows per thread](#decode-matvec-gguf-blocks-in-vram-several-rows-per-thread)
- [Uploads and weights in system memory](#uploads-and-weights-in-system-memory)
- [Expert pages in the GPU upload heap: correct, no faster on the RX 6800](#expert-pages-in-the-gpu-upload-heap-correct-no-faster-on-the-rx-6800)
- [Copies straight from system memory: faster, not built](#copies-straight-from-system-memory-faster-not-built)
- [Submission granularity and TDR](#submission-granularity-and-tdr)
- [Timing: many iterations per timestamp region](#timing-many-iterations-per-timestamp-region)
- [DirectML for linear layers: only where the dml-gemm kernel paths time it faster](#directml-for-linear-layers-only-where-the-dml-gemm-kernel-paths-time-it-faster)
- [DirectML prefill attention: only where the attn-prefill kernel path times it faster](#directml-prefill-attention-only-where-the-attn-prefill-kernel-path-times-it-faster)
- [DirectML: version, limits and pitfalls](#directml-version-limits-and-pitfalls)
- [Matrix units: DirectML metacommands until LinAlg ships](#matrix-units-directml-metacommands-until-linalg-ships)
- [Kernel paths on the RX 6800: measured, today's choices kept](#kernel-paths-on-the-rx-6800-measured-todays-choices-kept)
- [Int8 prefill GEMM: 64-row tiles, activations rounded as llama.cpp does](#int8-prefill-gemm-64-row-tiles-activations-rounded-as-llamacpp-does)
- [Matvec shapes and wave pins as candidates for other GPUs](#matvec-shapes-and-wave-pins-as-candidates-for-other-gpus)
- [Tiled prefill attention](#tiled-prefill-attention)
- [Qwen4's sparse prefill attention stays per token](#qwen4s-sparse-prefill-attention-stays-per-token)
- [Qwen4's QSA indexer: token tiles, queries in scalar registers, a two-read selection](#qwen4s-qsa-indexer-token-tiles-queries-in-scalar-registers-a-two-read-selection)
- [Integrated GPUs: one memory pool, weights read in place](#integrated-gpus-one-memory-pool-weights-read-in-place)
- [Intel UHD Graphics 630: correct, slower than its CPU](#intel-uhd-graphics-630-correct-slower-than-its-cpu)

**Engine and hosts**

- [Load options are goals and limits](#load-options-are-goals-and-limits)
- [Context size from the decode estimate](#context-size-from-the-decode-estimate)
- [Context for code agents: `auto:N`](#context-for-code-agents-auton)
- [Agents are told less than the real context, and the number is kept](#agents-are-told-less-than-the-real-context-and-the-number-is-kept)
- [Context limits are errors, never a cut reply](#context-limits-are-errors-never-a-cut-reply)
- [Prefix cache: one live KV, parked conversations in RAM](#prefix-cache-one-live-kv-parked-conversations-in-ram)
- [Prefix cache: park at a divergence inside the previous prompt](#prefix-cache-park-at-a-divergence-inside-the-previous-prompt)
- [Prefix cache: anchors for recurrent states](#prefix-cache-anchors-for-recurrent-states)
- [Prefix cache: one eviction score, uses x seconds saved / bytes](#prefix-cache-one-eviction-score-uses-x-seconds-saved--bytes)
- [Disk prefix cache: files named by content, one folder per model](#disk-prefix-cache-files-named-by-content-one-folder-per-model)
- [Disk prefix cache: on by default, conversations included](#disk-prefix-cache-on-by-default-conversations-included)
- [KV cache as int8: an option, off by default](#kv-cache-as-int8-an-option-off-by-default)
- [Attention in the decode estimate](#attention-in-the-decode-estimate)
- [Decode attention reads each K/V row once per GQA group](#decode-attention-reads-each-kv-row-once-per-gqa-group)
- [Host copy of the experts: the mmap while it fits, else the RAM arena](#host-copy-of-the-experts-the-mmap-while-it-fits-else-the-ram-arena)
- [CPU decode is bound by DRAM bandwidth](#cpu-decode-is-bound-by-dram-bandwidth)
- [MoE prefill cache: scan-resistant LRU, uploads overlapped with the GEMMs](#moe-prefill-cache-scan-resistant-lru-uploads-overlapped-with-the-gemms)
- [Expert hit rate per family, misses clustered by layer](#expert-hit-rate-per-family-misses-clustered-by-layer)
- [Decode route sync: measured, not the bottleneck](#decode-route-sync-measured-not-the-bottleneck)
- [Decode expert misses: the uploads cost most, LRU stays](#decode-expert-misses-the-uploads-cost-most-lru-stays)
- [Decode uploads by admission, after the CPU compute](#decode-uploads-by-admission-after-the-cpu-compute)
- [Decode copies on the copy queue](#decode-copies-on-the-copy-queue)
- [Predication cannot pay for the decode route wait](#predication-cannot-pay-for-the-decode-route-wait)
- [Decode readback: no copies beats fewer copies](#decode-readback-no-copies-beats-fewer-copies)
- [KV cache grows on demand](#kv-cache-grows-on-demand)
- [A full card takes its KV at once](#a-full-card-takes-its-kv-at-once)
- [Qwen4 decode past 2K follows the expert cache](#qwen4-decode-past-2k-follows-the-expert-cache)
- [Long prefill of Qwen4](#long-prefill-of-qwen4)
- [Dropped for Qwen3.5 and Qwen4: chunked DeltaNet, tiered KV, fused prefill mixers](#dropped-for-qwen35-and-qwen4-chunked-deltanet-tiered-kv-fused-prefill-mixers)
- [A cold KV tier for Qwen4: cheap to read, not built](#a-cold-kv-tier-for-qwen4-cheap-to-read-not-built)
- [Long-context correctness checks](#long-context-correctness-checks)
- [No sparse attention for dense models; YaRN and context shift last](#no-sparse-attention-for-dense-models-yarn-and-context-shift-last)
- [Speculative decoding: auto by default, depth 1](#speculative-decoding-auto-by-default-depth-1)
- [Speculation at long context: CPU verify misses, the draft KV in the KV share, cold steps](#speculation-at-long-context-cpu-verify-misses-the-draft-kv-in-the-kv-share-cold-steps)
- [The MTP head in long prefill: all of it, in groups of 256](#the-mtp-head-in-long-prefill-all-of-it-in-groups-of-256)
- [The CPU MTP head in prefill: only the KV](#the-cpu-mtp-head-in-prefill-only-the-kv)
- [No CPU draft head beside a GPU trunk](#no-cpu-draft-head-beside-a-gpu-trunk)
- [The draft head joins the plan without it](#the-draft-head-joins-the-plan-without-it)
- [Prefill batch chosen by the planner](#prefill-batch-chosen-by-the-planner)
- [Context and prefill batch weighed on a short turn](#context-and-prefill-batch-weighed-on-a-short-turn)
- [Super-batches on by default](#super-batches-on-by-default)
- [Prefill estimate](#prefill-estimate)
- [Expert copies on a copy queue, with route-ahead](#expert-copies-on-a-copy-queue-with-route-ahead)
- [Expert GEMM tiles of mixed heights, one quantization per sub-batch](#expert-gemm-tiles-of-mixed-heights-one-quantization-per-sub-batch)
- [GPU idle time in MoE prefill: short prompts wait for uploads](#gpu-idle-time-in-moe-prefill-short-prompts-wait-for-uploads)
- [Expert uploads: one stream per layer](#expert-uploads-one-stream-per-layer)
- [Hot-expert preload after a load](#hot-expert-preload-after-a-load)
- [Frames in flight: 8](#frames-in-flight-8)
- [CPU workers bound to their cores (CPU-only models)](#cpu-workers-bound-to-their-cores-cpu-only-models)
- [CPU experts in prefill: four tokens at a time](#cpu-experts-in-prefill-four-tokens-at-a-time)
- [The app's tools: a chat bot, not an agent](#the-apps-tools-a-chat-bot-not-an-agent)
- [Prior art from strata and ds4](#prior-art-from-strata-and-ds4)
- [Hot-expert preload stays on when the model is larger than RAM](#hot-expert-preload-stays-on-when-the-model-is-larger-than-ram)
- [Layer rebuild only at a turn's start](#layer-rebuild-only-at-a-turns-start)
- [Weights in buffers of 64 MiB, the largest first](#weights-in-buffers-of-64-mib-the-largest-first)
- [Muse Glimmer 30B on a 16 GB card](#muse-glimmer-30b-on-a-16-gb-card)
- [Output head beside CPU layers: the estimates decide](#output-head-beside-cpu-layers-the-estimates-decide)
- [The budget share is 95%](#the-budget-share-is-95)
- [A load that runs out of VRAM is planned smaller](#a-load-that-runs-out-of-vram-is-planned-smaller)
- [No output head split between GPU and CPU](#no-output-head-split-between-gpu-and-cpu)
- [Attention queries stay in fp32](#attention-queries-stay-in-fp32)
- [Prefill stream: the family's own blocks, in parts of 16 MiB](#prefill-stream-the-familys-own-blocks-in-parts-of-16-mib)
- [Sliding-window KV: only the window's rows](#sliding-window-kv-only-the-windows-rows)
- [Muse Glimmer: reasoning off opens the answer](#muse-glimmer-reasoning-off-opens-the-answer)
- [Muse Glimmer: text only, no DFlash](#muse-glimmer-text-only-no-dflash)
- [Muse Glimmer in the catalog: ranked below Qwen4](#muse-glimmer-in-the-catalog-ranked-below-qwen4)
- [The library picks an adapter by index only](#the-library-picks-an-adapter-by-index-only)
- [KV cache in tiled buffers](#kv-cache-in-tiled-buffers)
- [Calibration samples start after the compiles](#calibration-samples-start-after-the-compiles)

**The desktop app**

- [Which agents get Launch](#which-agents-get-launch)
- [The agent catalog is code, not a downloaded file](#the-agent-catalog-is-code-not-a-downloaded-file)
- [Launch and Apply config, not a changed default](#launch-and-apply-config-not-a-changed-default)
- [Agents start through cmd, not wt](#agents-start-through-cmd-not-wt)
- [Agents' background requests stay on, except opencode's title](#agents-background-requests-stay-on-except-opencodes-title)
- [Network access is a switch, off by default](#network-access-is-a-switch-off-by-default)
- [The server is off until the first Start](#the-server-is-off-until-the-first-start)
- [Port 3556](#port-3556)
- [The app runs the engine in its own process](#the-app-runs-the-engine-in-its-own-process)
- [One session for the chat and the server](#one-session-for-the-chat-and-the-server)
- [The app is unpackaged in development and MSIX in the Store](#the-app-is-unpackaged-in-development-and-msix-in-the-store)
- [Tray icon: H.NotifyIcon's core package](#tray-icon-hnotifyicons-core-package)
- [Chat markdown: Markdig and our own renderer](#chat-markdown-markdig-and-our-own-renderer)
- [App data in JSON files](#app-data-in-json-files)
- [UI strings in .resw for both sides](#ui-strings-in-resw-for-both-sides)
- [The model catalog stores headers, and ships with the app](#the-model-catalog-stores-headers-and-ships-with-the-app)
- [Recommendation: 5 and 25 tok/s on the estimate times 0.8](#recommendation-5-and-25-toks-on-the-estimate-times-08)
- [Quantization: the real tag, a computed width and an explanation](#quantization-the-real-tag-a-computed-width-and-an-explanation)

# GPU and DirectML

Unless a line says otherwise, measurements in this part come from the dev machine: RX 6800 16 GB (RDNA2, 60 CU, 128 MiB Infinity Cache, about 512 GB/s, 16.2 fp32 TFLOPS), Ryzen 7 5700X, 32 GB RAM, PCIe 4.0, Windows 11, DirectML.dll 1.15.2. "Spike" means the phase 0 GPU spike (`tools/GpuSpike`, 2026-12-09; removed 2026-12-21, in the git history); "evaluation" means the DirectML evaluation of 2026-12-09 (`tools/GpuBench`). Every GPU result in both was checked against a scalar C# reference with fp64 accumulation: own kernels within 4e-6 relative, DirectML fp16 graphs about 1e-3.

## D3D12 compute with own kernels; DirectML optional
**Decision.** The engine runs its own HLSL compute shaders on one D3D12 device and uses DirectML only for operators where it measurably wins, behind the same kernel interface and with the own kernel as fallback. The design and its reasons are in [design.md](design.md#why-d3d12-compute-with-directml-optional).

**Why.** DirectML compiles per fixed shape, cannot express the K-quant block layouts, and has no fused int8 dequantization. Decode is a bandwidth-bound batch-1 matvec over a KV length that changes every token, which is the opposite of what DirectML is built for.

**Evidence** (spike, RX 6800):
- Fused-dequant matvecs reach about 490 GB/s on Q8_0 (96% of peak) and about 410 GB/s on Q4_K (80%), cold, on 12288x4096.
- At prefill size (M=512) the own Q4_K GEMM matches or beats DirectML's fp16 GEMM while reading 4-bit weights (next sections).
- A mixed command list (own GEMM, DirectML GEMM, own GEMM in one submission) works and gives bit-identical own results, so DirectML can be used per operator.
- Shader compile: 43-310 ms per kernel uncached, 0.8 ms from the disk cache (dxcompiler 1.9). Hence runtime DXC with a disk cache.

**What would change it.** A GPU whose matrix units only DirectML can reach (see [Matrix units](#matrix-units-directml-metacommands-until-linalg-ships)), measured per adapter by the rules in [What the GpuBench numbers decide](#what-the-gpubench-numbers-decide).

## Decode matvec: GGUF blocks in VRAM, several rows per thread
**Decision.** Weights stay in their GGUF block layout in VRAM (no repack, including the 34-byte Q8_0 and 210-byte Q6_K blocks). Each thread accumulates several rows so every activation load is reused; reductions go through groupshared memory, not wave intrinsics. Per-type shapes are picked by row length (`GpuKernels.MatVecShape`), not per device.

**Evidence** (spike, cold = rotating over at least 384 MiB of weight copies so the Infinity Cache cannot hold them; GB/s):

| variant | Q8_0 GGUF 12288x4096 | Q8_0 repacked | Q4_K 12288x4096 | Q4_K 151936x1024 |
|---|---|---|---|---|
| one thread per row | 327 | 33 | 241 | 189 |
| 64 threads per row, 1 row | 413 | 403 | 221 | 165 |
| 64 threads per row, 4 rows | 486 | 302 | 406 | 223 |
| 32 threads per row, 4 rows, 4 row groups | 446 | 188 | 409 | 379 |

- Rows per thread is the lever: Q4_K with one row per thread tops out at about 220 GB/s (bound by activation loads and ALU).
- `WaveActiveSum` and the groupshared tree are within noise everywhere, so the tree is used (no wave-size dependence).
- Aligned dword loads with 16-bit funnel shifts read the GGUF Q8_0 blocks as fast as a 4-byte-aligned repacked layout, and more robustly across variants.
- Short rows (Q4_K with n_in=1024: 16 units of 64 values) need fewer threads per row.
- The Infinity Cache gives 1.1-1.2 TB/s when the same weights are re-read, which is why every matvec benchmark runs cold. The launch floor is about 25-40 µs for a 4096x4096 matvec with its barrier.

Tried and rejected: the activations in groupshared memory (slower). Current matvec rates are in [design.md](design.md#performance-measured).

**What would change it.** Another GPU vendor or wave width where the RDNA2-tuned shapes underperform (measured with `GpuBench matvec`).

## Uploads and weights in system memory
**Decision.** One staging type: a custom heap buffer (write-combined, L0, UAV-capable, `GpuBufferKind.HostVisible`), filled in chunks while the GPU copies the previous chunk. A decode matvec may read host-resident weights in place; prefill GEMMs copy them into VRAM first. Streaming weights over PCIe is a capacity fallback, not a speed path.

**Evidence** (spike, RX 6800, PCIe 4.0):
- Custom heap and UPLOAD heap are equally fast: 16-17 GB/s CPU memcpy into write-combined memory, 14.2 GB/s GPU copy; done back to back, 7.4-7.6 GB/s.
- Readback: 13.9 GB/s GPU copy, 15.3 GB/s CPU.
- A Q4_K 12288x4096 matvec reading weights from the custom heap: 13.9 GB/s; copy into a VRAM window plus matvec: 13.8 GB/s. Both are the PCIe limit, about 30x slower than VRAM.
- A GEMM reading weights from system memory re-reads them per tile: 4x slower than copying first (measured in NaiveDiffusion on the same machine). `Evict`/`MakeResident` paging ran at about 1 GB/s there.

**What would change it.** A UMA device (integrated GPU), where host and device memory are the same.

**Superseded on UMA (2026-12-21).** That case is now a kernel path: on a UMA adapter the `weight-buffers` selector may put the weights in system memory the GPU reads, filled in place with no staging copy ([Integrated GPUs](#integrated-gpus-one-memory-pool-weights-read-in-place)). Discrete cards keep the staging path above.

## Expert pages in the GPU upload heap: correct, no faster on the RX 6800
**Decision (2026-12-23).** The expert cache's pages stay in the default heap, filled through staging buffers and the copy queue. Pages in a D3D12 GPU upload heap (VRAM the CPU writes directly through resizable BAR) passed every correctness check but missed the rate gate on the RX 6800. The path is worth building as a selectable candidate, with staging the default, once a report from other hardware shows a gain; the spike that decides stays in the tree (`GpuBench gpu-upload`).

**Why.** The gate was 12 GB/s of CPU writes, or 15% over today's path, with GPU reads at 97% or more of the default heap's. Reads pass. Writes stop at 11.3 GB/s against 11.0 today, and 2 threads already reach that rate, so more CPU threads do not help. What limits them is not known.

**Evidence** (RX 6800, driver 32.0.21018.14, Ryzen 7 5700X, 2026-12-23; experts of 3 MiB, 8 threads, medians of 3; two full runs with the same figures unless both are given):

| Source, pages in the page cache | GPU upload heap | staging, no GPU copy | staging + copy queue (today) |
|---|---|---|---|
| model file, pages mapped | 11.3 GB/s | 15.5 | 11.0 |
| model file, first touch | 11.0 / 10.8 | 13.9 / 13.8 | 10.7 |
| plain memory | 11.3 | 15.7 | 11.2 |

- Threads (file, pages mapped; heap / today): 1: 10.8 / 11.8, 2: 11.3 / 11.8, 4: 11.3 / 11.5, 6: 11.3 / 11.3, 12: 11.3 / 10.8, 16: 11.2 / 10.6. The copy queue alone moves 13.7 GB/s.
- The first-touch row is the cheapest kind of soft fault: the file's pages were already in the page cache and only had to be mapped. Pages from the disk were not measured.
- GPU reads: a cold Q4_K matvec 445 GB/s in both heaps, an int8 expert GEMM 140 in both (99.9-100.0%). While the CPU writes into the heap the matvecs read 419-420 GB/s; beside staging and the copy queue, 430-431.
- Correct: 3 x 192 MiB written and read back, and 1008 slot rewrites beside GPU reads of other slots of the same buffer, without a wrong word. 1, 4 and 12 GiB in pages of 64 MiB or 1 GiB all stayed in VRAM; 12 GiB is 83% of the budget at most, and where pages go beyond the budget was not tested.
- **The form to create**: heap type `GpuUpload`, `AllowUnorderedAccess`, initial state `Common`; the debug layer has nothing to say about its use. Never `GenericRead`, the state an ordinary upload heap needs: the runtime ignores it and creates the buffer in COMMON, and a transition from GenericRead then fails the submission (E_INVALIDARG).

**What would change it.** A report where the spike passes. These are expectations, not measurements:
- a CPU and card on PCIe 5.0, if CPU writes over the link scale with it;
- a machine short of RAM bandwidth: a direct write reads the expert from RAM once, while staging also writes it to RAM and has the copy engine read it back;
- a GPU whose copy queue contends with its kernels, or where `copy-queue` is off.

It needs resizable BAR and a driver that reports the heap (`dllm plan`, "GPU features"); without it the spike says so and exits with 0. Integrated GPUs have their own path ([Integrated GPUs](#integrated-gpus-one-memory-pool-weights-read-in-place)).

```
dotnet run -c Release --project tools/GpuBench -- gpu-upload --quick --debug-layer                           # which forms work; its times mean nothing
dotnet run -c Release --project tools/GpuBench -- gpu-upload --file <model.gguf> --json gpu-upload.json     # the verdict; takes up to 12 GiB of VRAM
```

`--threads N` changes the CPU threads, `--only cpu-write` runs the rate alone.

## Copies straight from system memory: faster, not built
**Decision (2026-12-23).** Expert uploads keep their staging buffers. The copy queue can read experts straight from the RAM that holds them, through a D3D12 heap opened over that memory, and does so 1.25x as fast as today's path. It is still not built: Microsoft documents existing heaps for diagnostic purposes only ([Microsoft](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_existing_heaps)), and the default plan, experts in the mapped model file, cannot use them. At most it becomes an opt-in path for the RAM-arena plan (`expert-source=arena`), which the project owner has to decide. The spike stays in the tree (`GpuBench existing-heap`).

**Why.**
- **The mapped file does not work.** Every read-only mapping or view of a file was refused (E_INVALIDARG). Only copy-on-write views open, and opening one takes its RAM: trimming the view gives none back. The whole of Qwen3-30B-A3B's file (17.3 GiB) would take that much RAM and about 12 s to open (extrapolated); Qwen4-35B-A3B's (34.7 GiB) does not fit in 32 GB.
- **An arena works**, but is pinned while its heap is open, and the memory governor gives arena slots back to Windows by decommitting them, which the documentation says is prevented under an open heap ([Microsoft](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmthk/ns-d3dkmthk-_d3dkmt_createallocationflags)). `--only free` tests that; it has not been run.

**Evidence** (RX 6800, driver 32.0.21018.14, Windows build 26320, 32 GB, 2026-12-23; experts of 3 MiB, 8 threads, 4 GiB per figure, median of 3). **One full run only**: the memory guard stopped the second during the first section, 70 MiB short of the RAM it started that step with, against a limit of 48.

| GB/s, region of 1 GiB | arena (`VirtualAlloc`) | copy-on-write view of the model |
|---|---|---|
| staging + copy queue, pages mapped (today) | 11.1 | 11.1 |
| existing heap, open | 13.9 | 13.9 |
| the same, beside a memcpy | 13.7 | 13.6 |
| copy queue alone, staging buffers nobody fills | 13.7 | 13.7 |
| open the heap and copy once | 6.7 | 5.2 |
| staging + copy queue, first touch of each page | - | 5.2 |

- RAM is taken when the heap opens, one for one (0.98-1.03 MiB per MiB of untouched memory), and `Evict` does not return it. Opening took 0.15 s per GiB of arena and 0.72 of file.
- Cold pages are slower than today: 256 MiB from the disk at 0.38 GB/s with the open, 0.54 through staging.
- Every form that opened and took a buffer gave the right bytes on both queues. Buffers need `AllowCrossAdapter` and the region an alignment of 64 KiB. The debug layer only complained about the forms that were refused.

**What would change it.** The owner accepting an API meant for diagnostics, as an opt-in; then a second full run, `--only free` and the arena's shrinking come first. Or a documented way to do the same.

```
dotnet run -c Release --project tools/GpuBench -- existing-heap --dry-run                                         # the steps and their RAM, no GPU
dotnet run -c Release --project tools/GpuBench -- existing-heap --quick --debug-layer                             # which forms work
dotnet run -c Release --project tools/GpuBench -- existing-heap --file <model.gguf> --json existing-heap.json     # the verdict
```

The run keeps 8 GiB of RAM free and exits with 2 when it stops to protect the machine.

## Submission granularity and TDR
**Decision.** Submit per layer in prefill and every few layers in decode, so each submission stays far below the Windows TDR limit (about 2 s) and the desktop stays responsive. Details in [design.md](design.md#device-and-submission).

**Evidence** (spike, RX 6800): the longest single dispatch was 5.7 ms (Q4_K GEMM, M=512, N=4096, K=12288); one Qwen3-8B layer of a 512-token prefill is about 7 GEMMs, about 30 ms; matvecs take 25-400 µs. No TDR, device removal or hang occurred in any spike run, including with the debug layer. Long attention passes are sliced by a work budget (`AttentionWorkBudget`) for the same reason.

**What would change it.** A much slower GPU (an integrated one) where a layer approaches the TDR limit: the budget and the per-layer split would have to shrink.

**Superseded (2026-12-21).** They now shrink with the calibrated rates: `SubmissionLimits` scales the attention budget below 4 TFLOP/s of GEMM, keeps a prefill layer under 250 ms and, below 300 GB/s, a decode submission under 5 ms of weight reads; the RX 6800 keeps the values above ([design.md](design.md#rates-compute-units-and-submission-limits)).

## Timing: many iterations per timestamp region
**Decision.** A GPU timestamp region is trusted only to within one dispatch. Benchmarks time many iterations per region; per-layer profiles treat region times as plus or minus one dispatch, or time several layers per region. Probes that read timestamps (`ResidencyProbe`) take the median of several rounds.

**Evidence** (spike, RX 6800, timestamp frequency 100 MHz): regions are bracketed by global UAV barriers (`GpuDevice.Time`), yet a region can come out one dispatch short: a lone 0.42 ms M=64 GEMM read as 0.006 ms, while the wall-clock slope confirmed 0.42 ms per dispatch. A one-thread "fence" dispatch before the timestamp and resolving the queries in a separate submission did not fix it. With many iterations the error is at most 1/iterations. Other GPU work on the machine can also stretch a region. Seen again on 2026-12-23 with F32 GEMMs of 0.143 ms: the stamp at the start of a command list came about one dispatch late ([measurements](#gpu-idle-time-in-moe-prefill-short-prompts-wait-for-uploads)), so the 1% in the note below holds for the matvecs the calibration times, not for every region.

**What would change it.** A driver on which a single-dispatch region reads correctly; re-check with `GpuBench` sections that time one dispatch against the wall clock.

**Superseded (2026-12-21).** The cost-model calibration now measures the error of single-dispatch regions on each adapter (`CostModel.TimestampError`, [design.md](design.md#rates-compute-units-and-submission-limits)); on the RX 6800 with today's driver they read within 1% ([Kernel paths on the RX 6800](#kernel-paths-on-the-rx-6800-measured-todays-choices-kept)), so for these the one-dispatch-short reading above is not reproduced there now. The probe and the benchmarks keep their repeated regions, and above a 20% error the read probe repeats its windows.

**Still there for other kernels (2026-12-23).** The calibration's 1% holds for the matvecs it times, not for every kernel. On the same RX 6800 a region around one 48x128 int8 expert GEMM (`gemm_q8_expert.hlsl`, 11 tiles, four blocks per stage) read 6 µs, around two 160 µs and around eight 1086 µs, each time one dispatch of about 155 µs short, and the output bits were right. The 16, 32 and 64-row tiles in the same test read correctly (194, 385 and 1536 µs for one, two and eight of the 16-row one). So `CostModel.TimestampError` cannot vouch for a kernel it does not run, and a selector that times one dispatch per region may compare a dispatch with nothing.

- `gdn-lanes` timed one 256-token dispatch per region. That region reads 6 µs with 2, 4 or 8 lanes alike, though the list holds no other dispatch; 32 dispatches read 11230 µs with 4 lanes, 351 each (366 by the wall clock). The old 18 µs was therefore the geometric mean of nothing and 8 decode dispatches. It now puts up to 32 dispatches in a region and chooses `lanes8` ([numbers](#kernel-paths-on-the-rx-6800-measured-todays-choices-kept)). So a list of one dispatch is not safe either: the F32 GEMM that read right alone is one kernel.
- `attn-tile-shape`, `attn-prefill` and the prefill part of `attn-wave` also time one attention pass per region. Their times on the RX 6800 (0.7-4.5 ms) show no short reading. `weight-buffers` times one matvec per region, the same kernel for both candidates, on integrated GPUs only.
- `gemm-*` and `dml-gemm*` have regions with one large GEMM beside small dispatches, so a missing one would weigh as much there. Their recorded times give 20 TOPS int8 and 12 TFLOP/s fp32 (`gemm-q4k`), 10 TFLOP/s and 22 TOPS (the own GEMMs of `dml-gemm` and `dml-gemm-q4`), the rates of the benchmarks, so nothing was missing on this card.
- `matvec-*` have two or three equal matvecs in a region, the cost model's matvecs and GEMMs seven matrices; their rates agree with the benchmarks too. `wave-reduction`, `expert-tiles` and `int8-gemm-tiles` repeat their kernels within a region.

## DirectML for linear layers: only where the dml-gemm kernel paths time it faster
Titled "not used" until 2026-12-21, when the `dml-gemm` and `dml-gemm-q4` kernel paths were added.

**Decision.** Every linear layer (matvec and GEMM, every supported weight type, dense and MoE) runs on the own fused-dequant kernels by default. The prefill GEMMs of F16, F32 and Q4_0 dense matrices, the formats DirectML expresses exactly from one weight copy, have a DirectML candidate (`dml-gemm`, `dml-gemm-q4`, [design.md](design.md#kernel-paths)) that a calibration chooses only at 1.3x over the own GEMM with an fp16-level error; on the RX 6800 the own GEMM stays (the evidence below). Decode, the K-quants, Q8_0, the experts and the output head have no DirectML candidate. The output projections (attn_output, ffn_down, ssm_out) take it too by default: DirectML's GEMM runs in fp16, and their inputs and outputs carry a model's largest activations (Qwen-family "massive activations" reach the thousands), so the check includes a row whose products reach 2e4, and `--debug dml-gemm-outputs=off` keeps them on the own GEMM for a model that overflows (its Q4_0 output projections then stay Q8_0).

**Why.**
- DirectML's only weight quantization is Dequantize. Zero points must be of the quantized type, so an fp16 zero point (Q4_K's `- dmin*m`) is refused (E_INVALIDARG): Q4_K, Q5_K and Q6_K cannot be expressed directly.
- int8 Dequantize is not fused: the graph writes the fp16 weights into a temporary (N x K x 2 bytes) at about 24 GB/s.
- An fp16 weight copy costs 3.6x the VRAM of Q4_K, against the engine's first goal.
- There is no gather-GEMM, so routed experts would each be a dispatch with their own binding; the own kernels run all (token, expert) pairs in one dispatch.
- The integer matmul operators (`MATRIX_MULTIPLY_INTEGER`, `QUANTIZED_LINEAR_MATRIX_MULTIPLY`, `MATRIX_MULTIPLY_INTEGER_TO_FLOAT`) take per-tensor or per-row scales and int8 activations, not GGUF's per-block scales.

**Evidence, decode** (evaluation, 2026-12-09, RX 6800, µs per call, cold, fp32 activations with the casts included):

| shape (8B) | own Q8_0 | DML int8 | own Q4_K | DML uint4 (Q4_0) | own F16 | DML F16 |
|---|---|---|---|---|---|---|
| q/o 4096x4096 | 38.2 | 712.3 | 25.4 | 29.0 | 76.2 | 70.9 |
| gate/up 12288x4096 | 109.2 | 2120.5 | 63.2 | 64.2 | 208.5 | 203.1 |
| down 4096x12288 | 110.0 | 2121.4 | 69.5 | 62.7 | 227.5 | 204.7 |

- Q8_0 through DirectML is 15-20x slower. uint4 with a zero point is fused for small M (no temporary, 250-500 GB/s) and ties own Q4_K within ±15% at the same bytes. F16 ties within ±10% (DirectML ahead on Qwen3-30B-A3B q/o, 37.5 against 52.7 µs, where the own F16 shape is weak at K=2048).
- CPU record cost of a 4096x4096 matvec: own dispatch 0.86 µs, DirectML bind + record 7.1 µs (about 1 ms per Qwen3-8B token over 252 matvecs).

**Evidence, prefill** (spike and evaluation, RX 6800):
- Spike, Q4_K weights against DirectML fp16 GEMM on the same values (ms): M=512 4096x4096 1.86 vs 1.92; M=512 12288x4096 4.54 (11.4 TFLOPS) vs 5.31 (9.7); M=64 4096x4096 0.43 vs 0.27 (DirectML's one clear win, small M and small N). `AllowHalfPrecisionComputation` changed nothing: no fp16-rate path or metacommand on this driver.
- Evaluation at M=512: the own GEMM ties or beats DirectML for every format (DirectML F16 0-50% slower, uint4 8-20% slower, int8 1.3-2.7x slower).
- At M=128 DirectML F16 was 1.7-3.3x faster wherever n_out ≤ 1536 (k/v, Qwen3-0.6B o/down, the 30B expert gate+up). That was the own GEMM under-filling 60 CUs with a fixed 64x128 tile; choosing the tile by thread-group count plus split-K (`GpuKernels.ChooseGemmTile`, `gemm_reduce.hlsl`) closed it: 8B Q4_K at M=128, k/v 0.44 → 0.13 ms (DirectML F16: 0.143), q/o 0.69 → 0.40, down 1.8 → 1.1 (`GpuBench gemmtune`, 2026-12-09).
- The int8 GEMMs on `dot4add_i8packed` (2026-12-12) reach 14-22 TOPS at M=512, further ahead of DirectML's 8-10 TFLOPS fp16 ([design.md](design.md#performance-measured)).

**What would change it.** A driver whose GEMM or "INT4 Dequantize + GEMM fusion" metacommand runs on matrix units, shown by the metacommand A/B and worth at least 1.3x on GEMM at M ≥ 256 (see the decision rules below). Q4_K could then go through an exact two-GEMM form: `y = Σ_b s_b (q_b · x_b) − Σ_b m_b (Σ x_b)`, uint4 Dequantize with block scales fused into the GEMM plus a correction GEMM of the per-block sums of X with the min matrix (1/32 of the main GEMM), from a repack of the same bits; scales rounded to fp16 (about 1e-3). Q5_K and Q6_K have no 4-bit container and stay own either way.

## DirectML prefill attention: only where the attn-prefill kernel path times it faster
**Decision.** Prefill attention is one decision of a load, the `attn-prefill` kernel path (design.md, "Kernel paths"): `own` (the tiled, grouped or per-head kernel by `PrefillAttention.OwnKernelFor`) or `dml` (DirectML MultiheadAttention1 for batches of at least 64 queries from `DmlAttentionMinKeys` keys, the own kernels below). `own` is the default, prior and safe candidate; `dml` replaces it only when the calibration times it 1.3x faster on the adapter's workload (or `kernel=attn-prefill:dml` forces it), and then the plan reserves DirectML's temporary and mask from the VRAM it leaves over (weights first, a row ladder 256 / 128 / 64, at most 2% of an expert cache's decode speed), forced or measured alike. The prefill estimate prices DirectML at the share of the own kernel it replaces, since it runs only where it was measured faster. The runtime and the planner's prefill estimate take the kernel of a batch from one rule (`PrefillAttention.KernelFor`). On the RX 6800 the own kernels win at every shape the test models have, so no load there reserves VRAM for DirectML. The mechanics (shape buckets, padded keys, binding sets, VRAM rule, failure handling) are in [design.md](design.md#directml-prefill-attention).

Before (until 2026-12-21) `dml-attention=auto` planned DirectML only for head layouts the grouped kernel did not cover, out of VRAM the plan left over (the same row ladder and tolerance), `dml-attention=on` reserved 256 rows up front like weights, and `HardwareInfo.DmlAttentionBeatsGroupedKernel`, which nothing set, was where a calibration would have turned it on; the runtime and the planner tested the shapes separately. Since the tiled kernel covers every shape the grouped one does not, that branch was unreachable with `attn-tile` on, and the planner's reasoning about "the grouped kernel" had drifted from what ran. A measured choice replaces both: on a GPU whose matrix units only DirectML's metacommands reach, the calibration finds it; elsewhere nothing is reserved. A forced `kernel=attn-prefill:dml` takes the same weights-first step rather than the old up-front reservation: a prefill speed-up should not cost layers, expert slots, context or batch, and one step is simpler to reason about (`DmlAttentionGivesWayToWeights`).

It used to be on for every model: DirectML beat the per-head split-K kernel by about 2.5x from 2K keys (Qwen3-8B prefill +11% at 2K, +43% at 4K, +68% at 8K, 2026-12-09) until the grouped kernel, which reads each K/V row once per GQA group, tied or beat it (2026-12-10).

### Against the per-head kernel
This comparison still decides the shapes the grouped kernel does not cover, which run the per-head `attn.hlsl`.

Evaluation, 2026-12-09, RX 6800, Qwen3-8B heads (32 q / 8 kv x 128), 256 query rows, ms per pass, own per-head kernel / DirectML MHA1:

| keys | 256 | 512 | 768 | 1024 | 1280 | 1792 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|
| own / DML | 0.62 / 0.98 | 1.87 / 2.73 | 3.08 / 2.31 | 4.35 / 6.62 | 5.94 / 3.66 | 8.67 / 4.99 | 10.03 / 3.74 | 20.61 / 8.08 | 42.04 / 16.74 |

- DirectML is slower below about 1.3K keys (1.5-2x below 1K, and a slow per-shape algorithm at 1024 keys) and about 2.5x faster from 2K: the per-head kernel runs at about 0.8 TFLOPS, DirectML at about 2 TFLOPS while computing the whole masked rectangle. Decode attention stays own at every length.
- Qwen3-0.6B (16/8 heads) and Qwen3-30B-A3B (32/4) scale the same way: 512 rows at 1536 keys, 10.0 / 17.0 ms own against 3.7 / 8.0 ms DirectML. On 2026-12-10 Qwen3-0.6B's per-head prefill was still 3.4x slower than DirectML at 32K.
- Parity at `-c 4096` (Qwen3-8B against llama-perplexity, 4094 positions): own 95.24% top-1, KL mean 5.32e-3; DirectML 95.24%, 5.32e-3. DirectML rounds Q to fp16 in every pass.

### Thresholds
Sweep of rows x keys (evaluation, `GpuBench dmlsweep`, 2026-12-09, RX 6800, 8B heads, ms per pass, own per-head kernel / DirectML):

| rows | 1024 | 1536 | 2048 | 3072 | 4096 | 8192 keys |
|---|---|---|---|---|---|---|
| 32 | 1.05 / 1.55 | 1.75 / 2.44 | 2.14 / 2.11 | 2.30 / 2.64 | 4.09 / 4.56 | 6.04 / 18.68 |
| 64 | 4.95 / 15.67 | 3.94 / 12.12 | 7.06 / 4.92 | 4.02 / 2.33 | 5.39 / 3.39 | 10.86 / 6.57 |
| 128 | 2.48 / 3.68 | 4.05 / 4.87 | 5.33 / 3.45 | 7.97 / 4.31 | 11.01 / 5.73 | 21.30 / 11.06 |
| 256 | 4.38 / 5.67 | 7.37 / 5.28 | 10.15 / 3.84 | 15.42 / 5.50 | 20.72 / 8.03 | 42.32 / 17.51 |

From this: no DirectML below 64 query rows; 64-row passes only from about 3K keys; the smallest key bucket is 2048 (1024-1792 keys hit slow algorithms); the default minimum is 1536 keys (`DmlAttentionMinKeys`, from about 1.3K at 256 rows and 1.5K at 128); rows are powers of two up to 256, since per row a 256-row pass is 20% faster than a 128-row pass at 8K keys. These constants are fitted to one card and one DirectML version.

### Against the grouped kernel
`dllm dev ctxbench --points 2K,8K,16K,32K`, 2026-12-10, RX 6800, warm, average prefill tok/s from 0 to the point, own grouped kernel / DirectML:

| model | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| Qwen3-8B | 687 / 667 | 496 / 494 | 359 / 350 | 228 / 221 |
| Qwen3-30B-A3B (expert slots pinned at 2800) | 348 / 336 | 369 / 333 | 305 / 252 | 216 / 165 |
| Qwen3.5-35B-A3B | 382 / 371 | 463 / 445 | 443 / 422 | 399 / 369 |
| Qwen4-35B-A3B (DirectML only on the dense window below 2051 keys) | 326 / 318 | 386 / 383 | 395 / 394 | 393 / 393 |

The reservation also costs: on Qwen3-8B 308 MiB at 8K and 1.2 GiB at 32K; 195 expert slots on Qwen3.5-35B-A3B at 32K (decode at 32K 49.6 → 47.2 tok/s), 104 on Qwen3-30B-A3B at 8K, 22 on Qwen4. The engine's Cast → MHA1 → Cast graph needs about a third of the bare operator's temporary (300 against 940 MiB at 256 x 8192, 8B heads). Long sparse prefill (Qwen4 QSA past 2050 keys) never uses DirectML: MHA1 would compute the whole masked rectangle, while the sparse kernel reads at most 2051 keys per token.

**What would change it.** A per-adapter calibration showing DirectML faster than the grouped kernel (likely only on GPUs with matrix units); a grouped kernel for groups of 2, which would remove the remaining use on the RX 6800.

**Superseded (2026-12-21).** Both happened: the tiled kernel covers groups of 2 and beats DirectML 2.4-3.5x on every shape ([Tiled prefill attention](#tiled-prefill-attention)), and the `attn-prefill` kernel path is the per-adapter calibration (the decision at the top of this entry). The figures above are from before them.

## DirectML: version, limits and pitfalls
**Decision.** The engine ships DirectML.dll 1.15.2 from the Microsoft.AI.DirectML package (the build Vortice.DirectML bundles), creates the DirectML device optionally (`DirectMLOptional`: no DirectML.dll or too low a feature level leaves the device without it), and treats DirectML as frozen.

**Facts** (checked 2026-12-10 against Microsoft's documentation):
- DirectML is in sustained engineering: "DirectML continues to be supported, but new feature development has moved to Windows ML". 1.15.x with feature level 6.4 is the end of the line; the latest release is 1.15.4, redistributable only. No FP8 type, no RotaryEmbedding, no gather-GEMM will arrive.
- On the RX 6800 (2026-12-09) `HighestFeatureLevel` is 6.4. MultiheadAttention1, Dequantize, Quantize, MeanVarianceNormalization2 and the int4 / uint4 types are feature level 6.3 (1.15.0); its notes list an "(LLM) INT4 Dequantize + GEMM fusion metacommand" and "(LLM) Multihead Attention fusion".
- Metacommands are on by default; `DML_EXECUTION_FLAG_DISABLE_META_COMMANDS` turns them off, which makes an A/B possible. `ID3D12Device5::EnumerateMetaCommands` lists a driver's metacommands.

**Pitfalls found** (evaluation 2026-12-09 on the RX 6800 unless noted):
- **Binding tables are written on the CPU.** `IDMLBindingTable.Bind*` writes descriptors immediately and the GPU reads them at execution: rebinding one table per layer before the previous layer ran silently gave wrong results (0.17% top-1 in the first prototype). Each distinct binding needs its own set; shared temporaries are rebound only after a flush.
- **Signed int4 with scale-only Dequantize fused into GEMM is wrong for M ≤ 16** (negative nibbles come out as `nib - 24`); uint4 with zero point 8 (Q4_0's encoding) is correct at every M. `GpuBench dmlint4` reproduces it.
- **Per-shape algorithms.** Time is not monotonic in the key count (1024 keys slower than 2048). Compile plus initialize costs 6-50 ms per shape in isolation, about 1 ms when recorded into the open command list (an 8K prompt's 13 shapes: 1.83 s → 150 ms).
- **Padded keys are multiplied.** A masked score becomes a finite filter value (-10000), so NaN or Inf in a padded K or V row poisons every output row; padded KV slots are zeroed first.
- **Mixed command lists.** DirectML sets its own descriptor heap (harmless: own kernels use root descriptors only) and the compute root signature and PSO must be set again afterwards (`InvalidateComputeState`). Buffers DirectML touches must be in UNORDERED_ACCESS, with a UAV barrier before consumers.
- **Buffers below 4 GiB.** One D3D12 buffer must stay below 4 GiB (`GpuDevice.CreateBuffer` refuses larger), and allocations rounded up to near 4 GiB removed the device in NaiveDiffusion (same machine).
- From NaiveDiffusion's DirectML stack (same machine, notes not re-checked after 2026-12-11), relevant if more DirectML operators are adopted: a graph input that no node reads removes the device at the first dispatch; tensors need 16-byte alignment and DirectML rounds sizes to 4 bytes (zero the padding); an fp16 GEMM with a constant weight keeps a hidden second copy unless rows % 64 == 0; AMD's fp16 MVN2 has a first-dispatch rounding quirk; a failed binding-table `Reset` is not checked unless `.CheckError()` is called; the DXGI budget shrinks under memory pressure (15.2 → 13.4 GiB measured), and demand paging in the middle of a dispatch caused TDRs, so the whole set is made resident before a submit.
- **Vortice.DirectML gaps** (2026-12-09): no managed descriptions for `MatrixMultiplyIntegerToFloat`, `Quantize`, `ActivationHardSwish`, `Resample2/3`, `Fold/Unfold`, `QuantizedLinearAveragePooling`; `BufferTensorDescription.CalculateMinimumImpliedSize` returns 0 for Int4/Uint4 (compute `ceil(n/2)` yourself). Nothing in the engine needs them.
- **Vortice.Direct3D12 wart** (spike): `SetComputeRoot32BitConstants<T>(index, ReadOnlySpan<T>, destOffset)` treats `destOffset` as bytes while the other overloads take dwords; the engine calls the pointer overload.

**What would change it.** DirectML 1.15.4 brings bug fixes only; adopting it means updating the bundled DLL and re-running the evaluation and `dmlint4`.

## Matrix units: DirectML metacommands until LinAlg ships
**Decision.** On GPUs with matrix units the own HLSL cannot use them before Shader Model 6.10; DirectML can, through driver metacommands. So DirectML stays in the engine as the bridge for compute-bound prefill operators (attention, possibly GEMM for weights it expresses exactly), chosen per adapter by measurement. Decode has no candidate on any hardware: it is bound by memory bandwidth and dispatch latency.

**Facts** (checked 2026-12-10):
- Shader Model 6.9 went retail in February 2026 (Agility SDK 1.619, DXC 1.9.2602.16) without cooperative vectors; they were folded into the D3D12 LinAlg API of Shader Model 6.10.
- D3D12 LinAlg is in preview since April 2026 (Agility SDK 1.720.1-preview, DXC 1.10.2605.2, `D3D12EnableExperimentalFeatures`, developer mode). HLSL `dx::linalg::Matrix` with `Thread` (matrix-vector), `Wave` and `ThreadGroup` scopes; component types F16, F32 and `F8_E4M3FN`. Drivers: AMD RX 9000 through a developer preview driver, NVIDIA on request, Intel planned, WARP for correctness.
- LinAlg works in compute shaders, so a GEMM can dequantize a Q4_K tile into an fp16 matrix and multiply it on the matrix unit with the 4-bit weights as the only copy. It is also the only Windows path to FP8 weights. It cannot ship while it needs a preview driver, and the RX 6800 has no matrix unit (only WARP can run it here).

### Hardware
| Hardware | Matrix unit | What the own HLSL uses | What DirectML may add | Known |
|---|---|---|---|---|
| RX 6800 (RDNA2, dev machine) | none | all of it: about 512 GB/s, 10-12 TFLOPS fp32 GEMM, 14-22 TOPS int8 GEMM | nothing for GEMM (measured, 2026-12-09; the `dml-gemm` paths 0.87x and 0.37x, 2026-12-21); MHA won by algorithm, not hardware, and the grouped kernel ties it (2026-12-10) | measured: own kernels everywhere (until 2026-12-21 DirectML attention for groups of 2, which the tiled kernel replaced) |
| RDNA3 (RX 7000), RDNA4 (RX 9000) | WMMA (fp16, bf16) | shader ALUs only | metacommands if the driver runs GEMM / MHA on WMMA | unmeasured; LinAlg preview driver exists for RX 9000 |
| NVIDIA RTX | tensor cores | shader ALUs only | GEMM metacommands are the usual route to tensor cores from D3D12 | unmeasured |
| Intel Arc (Alchemist, Battlemage), Xe iGPUs | XMX | shader ALUs only | the feature level 6.3 notes mention Intel's "GemmWave" and Arc metacommand fixes | unmeasured; integrated GPUs are UMA and bandwidth-bound |

Consequences:
- The own kernels' tuning is RDNA2-specific: GEMM tiles from the compute unit count (`AdapterDefaults`; since 2026-12-21 derived from the lane counts where no row names the adapter, 60 only when neither tells), `MatVecShape` per type. On another vendor they may be far from their best, while DirectML's operators carry each vendor's tuning. The choices that have candidates (wave reductions, int8 or fp32 GEMMs, tile shapes, DirectML GEMM and attention) are measured per adapter since then ([design.md](design.md#kernel-paths)).
- A matrix unit helps only compute-bound work: prefill GEMM and prefill attention.
- Taking GEMM through DirectML costs the weight format: fp16 is 3.6x the VRAM of Q4_K. It is acceptable only where it reads the same bits (uint4 and the two-GEMM Q4_K form) or where VRAM is spare.

### What the GpuBench numbers decide
The `GpuBench` DirectML sections (`dmlinfo`, `dmllinear`, `dmlint4`, `dmlmha`, `dmlsweep`, `dmlrecord`) and `gemmtune` measure own against DirectML per operator, shape and format on one adapter. Their numbers decide:
- **An operator class moves to DirectML on an adapter** only when it is at least 15% faster end to end (prefill tok/s on a real model, not only the microbenchmark), with unchanged llama.cpp parity. The margin pays for the dependency, the VRAM reservation and the first-use compile.
- **GEMM through DirectML** is considered only at ≥ 1.3x over the own GEMM at M ≥ 256, with a metacommand shown to be in use (the timing changes with `DISABLE_META_COMMANDS`).
- **A DirectML cell counts only with an error at the fp16 level** (2e-3 relative against an fp64 reference) or better; this caught the signed-int4 bug.
- **Weights are never duplicated in VRAM** for DirectML unless the plan has the VRAM to spare after layers, output head and expert cache (the rule DirectML attention follows).
- **Every DirectML path keeps its own kernel as fallback** (one warning, then own).
- **Attention:** `dmlsweep` gives the crossover per row count (minimum keys, or "never"). The `attn-prefill` kernel path times DirectML against the own kernels on the adapter and chooses it at 1.3x; `DmlAttentionMinKeys` (`dml-attention-min-keys`, an `AdapterDefaults` row) is the threshold inside the `dml` candidate.
- **`gemmtune`** decides the GEMM tile and split per shape, and with it whether the compute unit count in `AdapterDefaults` is right for the adapter.
- **`disk-upload`** decides, on machines with an NVMe drive, whether unbuffered reads go straight into the staging buffers (at least 1.15x the cold page cache; 1.05x the warm one to be the default there too) and whether DirectStorage is worth a dependency on top (at least 1.10x those reads, or 20% less CPU time at the same rate). First runs (RX 6800, SATA, 2026-12-24): direct reads are correct and as fast as today's reader, but save only 7-10% of its CPU time for experts; DirectStorage delivered zeros (once also bytes from elsewhere in the file) instead of whole batches of 128 MiB, without reporting an error, when `SetStagingBufferSize` was called again before each new queue (as its documentation allows) on a busy machine. `disk-upload --only repeat` beside a CPU load, wrong reads of reads done: 0 of 90 with one queue, 0 of 90 with a new queue per read and the size set once, 9 of 152 with the size set each time, whether the old queue was waited for or not. That size-once was clean by luck has a chance of about 0.4%; longer runs, and whether DirectStorage or the driver is at fault, are open. For the engine: unbuffered direct reads were always right and stay the first candidate; DirectStorage only with one staging size set once per process, not before reports from NVMe machines show a gain, and with the repeat check passing.
- **`gpu-upload`** decides whether expert pages in the GPU upload heap are worth building as a candidate ([decision](#expert-pages-in-the-gpu-upload-heap-correct-no-faster-on-the-rx-6800)), **`predication`** whether several MoE layers per submission are ([decision](#predication-cannot-pay-for-the-decode-route-wait)), **`readback`** how decode should bring a layer's routing to the CPU ([decision](#decode-readback-no-copies-beats-fewer-copies)) and **`existing-heap`** whether expert copies can skip the staging buffers ([decision](#copies-straight-from-system-memory-faster-not-built)). Each prints its verdict.

Method, as in the evaluation: weights rotated over at least 512 MiB of copies; the median of 5 timed regions of many back-to-back calls (see [Timing](#timing-many-iterations-per-timestamp-region)); own and DirectML alternated; casts included (the engine's activations are fp32); compile time, temporary bytes and CPU record cost noted.

### Reproduce
```
dotnet run -c Release --project tools/GpuBench -- matvec gemm [--m 512] [--types Q4_K,Q6_K]
dotnet run -c Release --project tools/GpuBench -- gemmtune --ms 16,64,128,512,2048 --models 8B --types Q4_K
dotnet run -c Release --project tools/GpuBench -- dmlinfo dmllinear dmlmha dmlrecord --fp16io
dotnet run -c Release --project tools/GpuBench -- dmllinear --ms 1,128,512 --models 8B --all   # also int8 + zero point, elementwise, int4
dotnet run -c Release --project tools/GpuBench -- dmlint4                                       # signed int4 bug
dotnet run -c Release --project tools/GpuBench -- dmlmha --models 8B --attn "256,0;256,1792;256,7936"
dotnet run -c Release --project tools/GpuBench -- dmlsweep --rows 64,128,256 --keys 1024,2048,4096,8192 --models 8B
dllm dev ctxbench -m <model> --points 2K,8K,16K,32K [--debug kernel=attn-prefill:dml]          # end to end
BENCH_GEMM_TILE=32,64[,splitk] dotnet run -c Release --project tools/GpuBench -- gemm --m 128    # fixed GEMM tile
```

## Kernel paths on the RX 6800: measured, today's choices kept
**Decision.** On the RX 6800 every kernel-path selector but `gdn-lanes` keeps the choice the engine made before measured selection (design.md, "Kernel paths"): wave32 reductions, int8 prefill GEMMs for every weight class, 8 DeltaNet lanes (4 until the timing was corrected, below), staged weights, the own GEMMs over DirectML. `KernelChoices.Rx6800Int8Speedup`, the planner's prefill scale when fp32 GEMMs are chosen, stays 1.6.

**Measured** (`dllm calibrate --full --reset`, 2026-12-21, driver 32.0.21018.14, DirectML 1.15.2; another process held 4.5 GiB of VRAM, 11.8 GiB free):

| Selector | Chosen | Candidates (selector workload, lower is better) |
|---|---|---|
| `wave-reduction` | wave32 | wave32 1013 µs, tree 1060 µs (0.96x), wave64 1085 µs (0.93x) |
| `gemm-q4k` | int8 | int8 4876 µs, fp32 8506 µs (int8 1.74x) |
| `gemm-q6k` | int8 | int8 5616 µs, fp32 8622 µs (1.54x) |
| `gemm-q8` | int8 | int8 4522 µs, fp32 8216 µs (1.82x) |
| `gdn-lanes` | lanes4, now lanes8 (below) | lanes8 17.8 µs (1.05x, not above the margin), lanes4 18.7 µs, lanes2 22.9 µs (0.82x): the prefill region read almost nothing |
| `weight-buffers` | staging | the only candidate on a discrete card (`direct` is gated on UMA) |
| `attn-tile-shape` | dot2 | dot2 3.03 ms, dot2-half-tq 3.08 ms (0.98x), dot2-double-tk 3.10 ms (0.98x), fp32 3.25 ms (0.93x), fp32-half-tq 3.26 ms (timed later, `calibrate --selector attn-tile-shape` on a GPU no other process used) |
| `attn-prefill` | own | own 3.0 ms, dml 4.4 ms (0.69x; timed later, when the selector was added) |
| `dml-gemm` | own | own 11.1 ms, dml 12.8 ms (0.87x), dml-nometa 12.8 ms (metacommands 1.00x; the driver offers 11, a GEMM among them) |
| `dml-gemm-q4` | own | own 5.1 ms, dml 13.6 ms (0.37x), dml-nometa 13.5 ms |

**`gdn-lanes` chooses `lanes8` since 2026-12-23.** With up to 32 dispatches per timestamp region ([why](#timing-many-iterations-per-timestamp-region)), 28 of 28 full calibrations chose it: lanes8 46 µs, lanes4 53 µs (0.88x), lanes2 78 µs (0.60x). Before, only the decode dispatches counted. Qwen3.5-9B Q4_K_M, 8 alternated runs each, median and half the range, tok/s:

| Point | lanes4 | lanes8 |
|---|---|---|
| prefill 0 → 2K | 1160.2 ± 2.8 | 1166.2 ± 2.9 (+0.5%) |
| prefill 2K → 8K | 1080.9 ± 2.9 | 1085.5 ± 2.0 (+0.4%) |
| decode at 2K | 69.1 ± 0.2 | 69.4 ± 0.6 (+0.4%) |
| decode at 8K | 67.5 ± 0.1 | 67.8 ± 0.1 (+0.4%) |

It rounds differently, and that changes the output visibly: the greedy text of Qwen3.5 and Qwen4 changes with it. On Qwen4-35B-A3B its logits are about as far from those of `lanes4` (KL mean 1.99e-2, top-1 93.94%) as `lanes4` is from llama.cpp. It is not less accurate; against llama.cpp's logits (about 3070 positions; those of the 9B from llama-perplexity on the CPU), KL mean / top-1:

| Model | lanes4 | lanes8 | lanes2 |
|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M | 1.966e-2 / 93.65% | 1.779e-2 / 94.17% | not measured |
| Qwen3.5-9B Q4_K_M | 5.29e-3 / 95.89% | 5.14e-3 / 96.18% | 5.22e-3 / 95.73% |

`lanes8` is therefore the default and the prior on every device: faster on the RX 6800 and at least as accurate on both models. Other hardware has not measured it, but nothing known speaks against it: it holds half the state registers of `lanes4` per thread, assumes nothing about waves, and the calibration still times all three. `lanes4` stays the safe candidate; it and `lanes2` stay for GPUs where groupshared traffic costs more than registers.

The cost-model calibration around it: Submit/fence round trip 57 µs (Submit call 9 µs), a dependent small kernel 3.7 µs, single-dispatch timestamp regions 1% off (under the 20% that makes the read probe repeat its windows), matvec 407 GB/s, fp32 GEMM 8.9 TFLOP/s. The whole command took 11.3 s with the shader cache warm and 17.8 s with it empty (kernel paths 6.7 s and 11.6 s; the cost model 3.7-5.5 s); a second `calibrate --full` 8.9 s (kernel paths 4.7 s). `dllm dev variants` (now `dllm dev kernels`) passed every runnable candidate on the RX 6800 and on WARP.

**Calibration time.** Three changes then cut the command's time with every choice unchanged: each selector's workload built and uploaded once and shared by its candidates; the kernels compiled on every thread, longest first, overlapping the cost model, with the cost model's own GEMM tiles first and the compile list matching what runs (attn_tile pinned to the device's wave size, the DirectML check's F32 GEMM; before, 5.5 s of kernels still compiled one by one during the stages); and the CPU work cut (random data from SplitMix64 for the cost model's weights and upload source and the check data, timing weights uploaded as an 8 MiB pattern repeated instead of a 200 MB array, the checks' fp64 GEMM references on all threads). `dllm calibrate --full --reset` then took 8.8-9.3 s with an empty shader cache (cost model 4.9-5.0 s, which waits for the overlapped compiles; kernel paths 3.3 s) and 4.4 s warm (cost model 0.9 s, kernel paths 3.0 s, the rest process start and device creation). The `attn-prefill` selector added about 0.3 s of kernel paths: alternating with a build without it, 9.2-9.7 s against 8.9-10.2 s cold and 4.6-4.9 s against 4.3-4.8 s warm. The compiles alone: the 55 kernels take 23 s on one thread of the Ryzen 7 5700X (the 128 x 128 fp32 GEMM tiles 1.5 s each), 8-10 s on 4 threads with Parallel.ForEach's default chunks, 3.3-4.7 s longest first on every thread.

End to end on Qwen4-35B-A3B decode (`bench.ps1`, 5 runs each, 256 tokens): wave64 42.2 against 42.2 tok/s for wave32 (the same greedy output), tree 41.7 against 42.3 (-1.3%). The wave size matters little because hc_pre, lora and attn_group are a small share of a decode step; the microbenchmark's order (wave32, tree, wave64) is the one that holds.

**Why 1.6 stays.** The selector times the GEMMs alone, where int8 is 1.74x faster on Q4_K; whole prefills gain less, because attention, norms and the activations' quantization do not speed up: Qwen3-8B prefills 1082 tok/s on int8 and 691 on fp32 (1.57x, design.md). The scale predicts prefill time, so it keeps the end-to-end ratio. The measured GEMM ratio is recorded per adapter (`KernelChoice.SpeedOverSafe`) for when hardware reports show how it relates to prefill elsewhere.

**Would change it.** A driver or DirectML update measures everything again; an RX 6800 result that picks another candidate there would first need an end-to-end A/B. The `bench.ps1` A/B against the engine before the selectors showed no change on Qwen3-8B (prefill 1032 / 1059 tok/s, decode 78.0 / 78.0), Qwen3-30B-A3B (304 / 307, 66.5 / 66.4) or Qwen4-35B-A3B (260 / 258, 42.1 / 42.3), with the same greedy output.

### A prompt batch against decode steps on Qwen4-35B

`lanes8` first failed two session tests that compared one position of a fresh prompt batch with a session continued after decode or verify steps (limit: KL 0.05; measured 0.057 and 0.477). There was no fault, and `lanes4` had passed by the luck of the position (2026-12-23):

- `gdn_recurrent.hlsl` gives the same bits for a batch and for its tokens in any parts, with 1, 2, 4 and 8 lanes (`RecurrentDoesNotDependOnTheBatchSplit`). Verify steps of 2 rows gave the logits of single steps bit for bit, and a session continued after a cancel or a rollback those of a session that decoded only the kept tokens.
- The gap is the int8 prefill GEMMs' quantized activations. A difference in the last bits, such as another lane count's, flips some rounding steps, and the following layers amplify them. With `gemm-*:fp32` the same positions agree to a median KL under 1e-8, prompt batch against decode as well as `lanes4` against `lanes8`.
- An out-of-place token makes a position sensitive (the cancel test appends " and" to a reply). 24 chat prompts at 4 reply lengths, prompt batch against decode, KL median / mean / share over 0.05:

| Position | lanes4 | lanes8 | lanes2 |
|---|---|---|---|
| in the reply | 1.0e-4 / 2.1e-2 / 7% | 9.7e-5 / 2.3e-2 / 8% | 1.7e-4 / 1.8e-2 / 10% |
| after an added " and" | 8.3e-2 / 0.137 / 69% | 9.1e-2 / 0.172 / 60% | 8.0e-2 / 0.140 / 72% |

The larger mean of `lanes8` after " and" came back on 48 other prompts (0.194 against 0.154; the difference is 0.040 with a standard error of 0.023; 0.035 and 0.018 on the first 24), from a few large values: the medians and the shares over 0.05 stayed about equal. Together that is about 0.037 ± 0.014, 2.6 standard errors. A larger sample therefore compared int8 prefills with fp32 ones, 100 contexts of 128 tokens, the last 64 scored. Mean KL with " and" at every 8th token: `lanes4` 6.17e-2, `lanes8` 6.07e-2 (difference -0.8 standard errors); plain text: 3.83e-2 and 3.96e-2 (+1.6). `lanes8` is not measurably less accurate there. But that sample compares int8 with fp32, not a prompt batch with decode steps, which is too slow at that size: a slightly heavier tail between those two paths with `lanes8` is not ruled out ([roadmap](roadmap.md#directml-and-other-hardware)).

The tests now compare a continued session bit for bit with a replay of the same tokens. A stale state in a single layer fails them; it moves the logits by a KL of only 5.4e-2, less than rounding can.

### Resumed prompts against fresh ones on Qwen4-35B

`SyncResumesFromACheckpoint` compared one position of a resumed prompt with a fresh one (limit: KL 0.05). It failed with 0.0531 once queries stayed in fp32 at every batch size (0.0187 before). There was no fault: that commit made resumed prompts agree better, and this position is one of the 4% above 0.05 (2026-12-30).

256 prompts (8 texts: English, Chinese and Japanese prose, C#, Python; resumed at 24, 50, 94 and 160 tokens, 5 to 80 tokens evaluated after that; half of them end in an out-of-place token), the shared test engine in batches of 64. "Before" rounded the queries of batches under 64 tokens to fp16:

| KL | Queries | Mean | Median | p95 | p99 | Over 0.05 | Top-1 |
|---|---|---|---|---|---|---|---|
| resumed against fresh | before | 1.51e-2 | 8.2e-4 | 6.8e-2 | 0.15 | 7.8% | 94.5% |
| | fp32 | 8.3e-3 | 1.9e-4 | 4.9e-2 | 0.13 | 4.3% | 97.7% |
| fresh against fp32 GEMMs | before | 4.15e-2 | 1.7e-2 | 0.16 | 0.35 | 27.3% | 92.6% |
| | fp32 | 4.68e-2 | 1.5e-2 | 0.17 | 0.52 | 23.4% | 90.6% |
| resumed against fp32 GEMMs | before | 4.43e-2 | 1.6e-2 | 0.18 | 0.40 | 29.3% | 94.5% |
| | fp32 | 4.53e-2 | 1.6e-2 | 0.20 | 0.54 | 24.6% | 89.5% |
| llama.cpp, c3072 in batches of 48 (1535 positions) | before | 2.32e-2 | 1.5e-5 | 0.13 | 0.46 | 9.3% | 96.8% |
| | fp32 | 2.28e-2 | 1.1e-5 | 0.12 | 0.40 | 9.9% | 96.9% |

- Paired, fp32 queries change the KL between resumed and fresh by -6.8e-3 (standard error 3.3e-3; smaller in 135 prompts, larger in 57), the KL from fp32 GEMMs by +5.3e-3 (4.6e-3) for fresh and +1.0e-3 (4.0e-3) for resumed prompts, and from llama.cpp by -4e-4 (2.4e-3). On the prompts without the out-of-place token top-1 against fp32 GEMMs stays at 94.5% (fresh) and goes from 94.5% to 93.8% (resumed).
- What is left between resumed and fresh is the int8 GEMMs' rounding. With `gemm-*:fp32` the two agree to a KL of 2.6e-10 (64 prompts, largest 1.8e-9), and to 1.8e-9 when each prefix is itself pieced together from earlier resumes. So every attention path there takes the query alike. With the old rounding the largest was 4.4e-4, where the fresh prompt had a full batch of 64 and the resumed one did not.
- The kernels, by reading: `gated_qk_norm_rope` writes fp32 queries for decode and every batch, and the per-head, grouped, sparse and tiled kernels and the QSA indexer read them as such (the tiled kernel's packed dot products split them into two fp16 parts, a relative error of about 1e-6). Only DirectML takes them in fp16. For Qwen4 that is a batch of 64 rows or more between its smallest key count and the end of the dense window, where the `attn-prefill` path chose DirectML.

The test therefore compares 32 prompts (`ResumedPromptsMatchFreshOnes`: 4 windows of text, 4 resume points, 5 and 12 tokens after them) and bounds their mean KL by 0.02. Resampled from 64 such prompts, 99.9% of the means of right resumes are under 1.6e-2. Those 64 prompts resumed from wrong states:

| Recurrent states at the resume point | Mean KL | 99.9% of means over | Single positions over 0.05 |
|---|---|---|---|
| right | 6.1e-3 | (99.9% under 1.6e-2) | 1.6% |
| of one token earlier | 0.19 | 4.9e-2 | 45% |
| of one token later | 8.2e-2 | 2.4e-2 | 34% |
| of one token earlier, one layer only | 5.7e-2 | 8.1e-3 | 19% |

A single position under the old limit passed more than half of the wrong states. Every run of the test repeats the second row (0.16 on its 32 prompts) and fails if it passes the limit; Qwen3.5-35B-A3B gives 8.7e-4 for right states and 8.2e-2 for old ones.

## Int8 prefill GEMM: 64-row tiles, activations rounded as llama.cpp does
**Decision (2026-12-12).** Prefill GEMMs quantize a matrix's input rows once to int8, unpack the weight blocks to int8 in groupshared memory and accumulate `dot4add_i8packed` sums per block. Tiles hold at most 64 rows, and the activations are rounded as llama.cpp rounds them for the weight's type. The fp32 kernels stay for devices below shader model 6.4 and as candidates of the kernel paths.

**Why.** Dense prefill was GEMM-bound at about 70% of the fp32 peak (Qwen3-8B at 512 tokens: 624 of 745 ms of GPU time).
- **Tiles** (`GpuBench gemm`, M = 512, 8B shapes q/o, k/v, gate/up, down, TFLOPS): Q4_K fp32 12.2 / 10.8 / 12.0 / 12.5; int8 at 128x128 17.2 / 14.2 / 18.0 / 18.0, where the 64 integer sums beside the 64 accumulators of a thread leave one group per CU; at 64x128 18.9 / 16.3 / 22.5 / 18.7. A contiguous thread-to-row mapping was slower, and so were the integer sums of half a thread's rows at a time.
- **Rounding.** One fp32 scale per 32 values for every type raised Granite 4.2 3B's mean KL against llama.cpp from 9.3e-3 (fp32 GEMMs) to 1.4e-2 and failed its greedy test. llama.cpp's own CPU path, which made the reference logits, uses Q8_0 (an fp16 scale per 32 values) or Q8_K (a scale per 256 from the signed peak) by weight type. Doing the same brought Granite to 5.8e-3 and Qwen3-8B from 3.2e-3 (fp32) to 1.8e-3.

**Evidence** (RX 6800, 486-token prompt, prefill tok/s, fp32 / int8): Qwen3-8B 691 / 1082 (+57%), Qwen3.5-9B 670 / 1022 (+53%), Granite 4.2 3B 1190 / 1738 (+46%), Llama 3.2 1B 3029 / 3968 (+31%), the 0.5-0.8B models +15 to +21%, the MoE models +10 to +12% (bound by the expert uploads). A rounding step that flips with the order of a sum moves single logits by up to 0.27, so the tests that compare re-batched evaluations at summation-order tolerances run on the fp32 GEMMs.

**What would change it.** GEMMs becoming the bound of long prompts again: dense long prompts are attention-bound, and one-batch dense prefill is at about 1000 tok/s. The kernels reach a third of the int8 peak on the RX 6800 (register pressure). Untried: double-buffered groupshared memory, a repacked layout, the activation quantization fused into the RMSNorm (2.7 ms of 745).

## Matvec shapes and wave pins as candidates for other GPUs
**Decision (2026-12-23).** The dense matvecs and the attention kernels have candidates for hardware unlike RDNA2 (`matvec-shape`, `matvec-wave`, `attn-wave`; [design.md](design.md#kernel-paths)). The defaults and priors are the choices of before on every device. A candidate is timed only on the vendors with a reason below; `kernel=` forces it wherever the device can run it.

**Not measured.** No candidate has run on the hardware it is for, and none had run on the RX 6800 or WARP when this was written: they compile (DXC), nothing more. Since then the matvec shapes were timed on one Intel GPU, which kept `rows4` until `sliced` was added for it ([UHD 630](#intel-uhd-graphics-630-correct-slower-than-its-cpu)).

**Why, per vendor.**
- *Wave sizes.* `[WaveSize(N)]` needs shader model 6.6 and wave ops; a pipeline whose size is outside the reported lane range fails to create ([spec](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_WaveSize.html)).
- *Intel, 8 and 16 lanes.* A hardware thread has 128 registers, of 256 bits on Xe-LP and Xe-HPG (sub-groups of 8, 16 or 32) and of 512 bits on Xe2 (16 or 32) ([Intel](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html)): 128 floats a lane at SIMD8, 64 at SIMD16 on the first two, 128 at SIMD16 on Xe2. A thread of the 4-row Q4_K matvec holds 112 dwords of weights and activations before anything else, so SIMD32 is not a candidate. llama.cpp's Vulkan backend asks for 16 in its matvecs on Intel.
- *Intel, 2 rows a thread* (`rows2`, `lanes16-rows2`): 24 dwords fewer, for the same reason.
- *NVIDIA.* One wave size (32), so no pins. `lanes32`: a 64-thread row group is two warps that meet at each reduction barrier. `rows2`: fewer registers a thread allow more warps in flight; llama.cpp runs K-quant matvecs with 2 rows there.
- *AMD RDNA, 32 and 64 lanes.* Wave32 is the native size. RDNA3 and 4 use their second ALU set in wave32 only for instruction pairs the compiler finds, while a wave64 fills it with its other half ([Chips and Cheese](https://chipsandcheese.com/p/microbenchmarking-amds-rdna-3-graphics-architecture/comments), a comment thread, not AMD's documentation). `DeviceCaps` cannot tell RDNA2 from RDNA3, so the RX 6800 times them too: about 11 more kernels to compile in its first calibration (the attention pin of 32 is only checked there: under wave32 reductions it is what `shared` runs).
- *No other matvec shape on AMD.* On the RX 6800 one row a thread halves the Q4_K bandwidth, and 32 threads per row tie on long Q4_K rows and lose on Q8_0 ([Decode matvec](#decode-matvec-gguf-blocks-in-vram-several-rows-per-thread)).

**Left out.** The expert matvecs keep the built-in shapes; so does the planner, whose matvec bandwidth is measured on the defaults, so a plan is the same before and after the calibration.

**Would change it.** Hardware reports: a candidate that wins nowhere is deleted, one that wins on a class becomes its prior.

## Tiled prefill attention
**Decision (2026-12-21).** Prefill attention runs `attn_tile.hlsl` by default (`attn-tile=auto`): one thread group per KV head, key chunk and tile of query tokens, so the tile's rows share every staged K/V tile. Auto takes it for a whole batch of at least 64 rows over 2048 keys where the grouped kernel covers the shape, and from 16 rows where only the per-head kernel does (Qwen3-0.6B's groups of 2); the batch's slices take 4x the grouped kernel's work budget. Its scores use packed fp16 dot products where the device has shader model 6.4 and native 16-bit ops, and its tile shape is the `attn-tile-shape` kernel path. Decode keeps the grouped and per-head kernels. The design is in [design.md](design.md#device-and-submission) ("Attention").

**Why.** Long prompts of the dense models were bound by attention: the grouped kernel reads each K/V row once per GQA group but once per token, so at 32K keys Qwen3-8B prefilled at 216 tok/s. A tile of TQ tokens divides the K/V traffic by TQ. It also covers every shape the grouped kernel does not, so DirectML attention, which Qwen3-0.6B still planned, is no longer needed on the RX 6800.

**Evidence** (RX 6800, 2026-12-21):
- GpuBench `attntile`, 512 queries at 8K / 32K keys: Qwen3-8B 6.7 / 6.8 TFLOP/s, 2.07x / 2.11x the grouped kernel; Qwen3-30B-A3B 1.43x / 1.46x; Qwen3.5-9B (head dim 256, 4 slices) 1.36x / 1.40x; Qwen3-0.6B 8.7x / 9.6x the per-head kernel (3.5x already at 16 rows and 512 keys). Below 64 rows or 2048 keys the tiled and grouped kernels are within about 10%, and at head dim 256 the grouped one is ahead, hence auto's thresholds.
- dot2 scores: about 7% at head dim 128 and 256, accuracy unchanged (relative error about 1e-6 against the per-head kernel).
- The whole batch on the tiled kernel: with the grouped kernel's work budget a 32K-key batch of Qwen3-8B ran in slices of 32 rows, under the 64 auto starts at, so it fell back to the grouped kernel; with 4x the budget it runs tiled.
- ctxbench (`--text docs`, segment prefill tok/s, attn-tile off / auto, alternated in one session on an otherwise idle GPU): Qwen3-8B 2K 970 / 1043 (+8%), 8K 584 / 821 (+41%), 32K 216 / 383 (+77%); Qwen3-30B-A3B 2K 997 / 1064 (+7%), 8K 697 / 859 (+23%), 32K 239 / 325 (+36%); decode unchanged. The gates were 2x the grouped kernel at 8K keys and +30% at 32K on Qwen3-8B.
- Against DirectML MultiheadAttention (GpuBench `dmlsweep`, 256 rows at 2K / 8K / 32K keys): Qwen3-0.6B tiled 0.83 / 2.81 / 10.3 ms against DirectML 2.16 / 8.77 / 36.6; Qwen3-8B 1.59 / 5.16 / 20.4 against 3.74 / 16.7 / 68.0: 2.4-3.5x on every shape it covers.
- The RX 6800's compiler gave wrong results for shapes past the register file (spills) and for 512-thread groups, so `AttnTileConfig` rejects shapes over an estimated 240 registers a thread or 256 threads, and the shader does the same with `#error`.

**What would change it.** A GPU whose matrix units DirectML reaches and the tiled kernel does not (the `attn-prefill` kernel path measures it per adapter); LinAlg kernels. Qwen4's QSA layers stay on the grouped kernel ([below](#qwen4s-sparse-prefill-attention-stays-per-token)).

## Qwen4's sparse prefill attention stays per token
**Decision (2026-12-22).** Past their dense window, Qwen4's QSA layers prefill with `attn_group.hlsl` `SPARSE`: one thread group per token, KV head and chunk of the token's selected cells, each selected K/V row read once for the 8 query heads of its group. The tiled kernel's `SPARSE` form (a key list per query tile, the union of its tokens' selections, and a bit mask per token) was wired to these layers, measured slower, and removed with its kernel code.

**Why.** The tiled kernel computes every row of a tile against every key of the tile's list, so it pays for the union of the tile's selections while the grouped kernel pays for each token's own. Adjacent tokens of real text share only about half their selected cells (QSA keeps 512 pools of 4 out of all the pools the token sees, scored by its own indexer queries), so the union of 2 tokens is about 1.5 selections and of 4 tokens about 2.2 (derived from the timings below and the two kernels' rates), while the tiled kernel runs only about 1.33x the grouped kernel's rate at Qwen4's shape (head dim 256, 8 heads per KV head: 5.6 against 4.2 TFLOP/s). Neither tile size wins. The tiled kernel's advantage on the dense models comes from tiles whose tokens all attend to the same keys.

**Evidence** (RX 6800, 2026-12-22; Qwen4-35B-A3B, ctxbench `--text docs --speculative off`, `profile=all`, batches of 1024):
- The wiring: a `qsa_tile_list.hlsl` pass built each tile's list from the per-token selections (one group per tile: the selected cells set in a groupshared bitmap per 32K-cell segment, a prefix sum over the words' bit counts for the list indices, each token's mask bits set with atomics), then `attn_tile.hlsl` `SPARSE` with the attn-tile-shape selector's shape (TQ 4, 16 keys per tile, 4 dim slices, dot2). It matched softmax attention over each token's cells in fp64 to 1e-6 (the sparse cases of `Qwen4GpuKernelTests.cs`), and the list pass cost 1-2% of the attention.
- `attention.sparse` (grouped) against `attention.tile-sparse` with TQ 4: 3.91 s against 6.16 s of the 64K point's 49,088-token segment (+58%), 5.16 s against 8.42 s of the 128K point's 65,472 tokens (+63%); 8.1 against 13.2 ms per batch of 1024 at 64K-128K. With `attn-tile-shape:dot2-half-tq` (TQ 2): 2.42 s against 2.72 s to 32K (+13%).
- The sparse attention's share of a profiled prefill: 8% of the 64K segment, 7.5% of the 128K one, the most a faster kernel could have bought. The indexer around it cost more at 128K (`qsa_score` 4.5 s, `qsa_select` 2.9 s).
- Unprofiled, alternated (`--points 64K,128K`, segment prefill tok/s, grouped / tiled TQ 4, two runs each): 0-64K 1317 and 1272 / 1012 and 1192, 64K-128K 988 and 1019 / 896 and 1005: level at best, never faster (decode does not run the sparse prefill path).

**What would change it.** A GPU on which the tiled kernel runs Qwen4's shape at over 1.5x the grouped kernel's rate (TQ 2 then wins); a selection rule that makes neighbouring tokens pick the same pools; a model whose sparse layers select per group of tokens (llama.cpp shares one row list per 8 tokens, the query tile of its flash-attention kernels, but each token still selects its own pools). The removed code is in the history (`TiledSparseAttention` up to 79e0726; the wiring was not committed, its design is above).

## Qwen4's QSA indexer: token tiles, queries in scalar registers, a two-read selection
**Decision (2026-12-22).** `qsa_score.hlsl` scores a tile of 4 tokens against 128 pools per thread group: each thread holds 2 pooled keys and the 4 x 2 x 4 dot products in registers, and reads the queries straight from their buffer at addresses the whole group shares, so the compiler keeps them in scalar registers. Every product-sum is a `mad()` in the old order, so every tile gives the scores of the kernel before it bit for bit. `qsa_select.hlsl` finds the same cutoff and keeps the same pools in two reads of the scores instead of six: a histogram of the top 12 bits, then the pools from the cutoff's bin up (at most 2048) listed in groupshared memory, the remaining radix passes on that list, and the kept pools written in index order from groupshared bitmaps of 32768 pools. Scores stay fp32 and the tie rule (the lowest pools) is unchanged.

**Why.** From 64K to 128K the indexer cost more than the sparse attention it feeds (`qsa_score` 4.5 s and `qsa_select` 2.9 s against 5.2 s). The score kernel loaded each pooled key once per token and read every query value from groupshared memory, an LDS read per 2-4 FMAs; tiles reuse a key over the tile's tokens, and scalar registers take the queries off the LDS. The selection read the scores four times for the radix passes and twice more for the gather, each thread walking its own run of pools, so a wave's loads touched 64 cache lines; listing the few hundred pools near the cutoff and ordering the kept ones by bitmaps leaves two reads in index order across the threads. A selection that changed (fp16 or int8 scores, llama.cpp's MMA indexer) would have needed a parity argument for every flipped near-tie; this one is exact.

**Evidence** (RX 6800, 2026-12-22; Qwen4-35B-A3B, ctxbench `--text docs --speculative off --decode 64 --points 64K,128K`):
- Kernels (1024 tokens over 25K pools, random data, ms per call): scores 8.9 before, 7.0 with the queries read directly and a token per group, 2.8 with tiles of 4 x 2 (9.4 TFLOP/s); 8 x 2 and 8 x 3 3.2, 8 x 4 3.4, 8 x 1 4.3, 4 x 4 5.2; with the queries staged in groupshared memory the best tile (8 x 4) took 5.9. Selection 4.5-7.4 before, 3.7 with the cutoff's bin listed but the per-thread runs kept, 0.55 with the bitmaps.
- Exactness: `ScoresDoNotDependOnTheTile` compares five tiles bit for bit on the GPU and WARP, and against the previous kernel they matched in every element (checked once, the old kernel compiled beside the new). With `a += q * k` instead of `mad()` the compiler fused some products and not others depending on the tile, and scores differed by up to 500 ulps after cancellation. The selection matches the CPU rule on every case of `SelectionMatchesTheCpuRule`, now also past 32768 pools and with the cutoff's bin too large for the list. On real scores (10 QSA layers, 98K-115K) the cutoff's bin and those above held 170-380 pools, so the list always applies. `dllm dev parity` at c3072 (sparse from position 2051) printed the same report before and after: top-1 96.16%, KL mean 2.378e-2, median 1.351e-5, max 2.811; `SparseAttentionTeacherForcedLogits` (batches of 64) 96.94% and 2.107e-2 both.
- Profiled (`profile=all`), the 64K-128K segment: `qsa_score` 4.53 → 1.96 s, `qsa_select` 2.87 → 0.46 s (sparse attention 5.2-5.3 s both); 0-64K: 1.35 → 0.64 s and 0.94 → 0.23 s. Decode at 128K (64 tokens): 39 → 29 ms and 69 → 32 ms.
- Unprofiled, alternated, two runs each (segment prefill tok/s, before / after): 64K-128K 1113 and 1169 / 1302 and 1380 (+17.5% on the means); 0-64K 1288 and 1243 / 1306 and 1353 (+5%); decode 33.4-34.7 / 34.2-36.2 tok/s.
- The prefill estimate prices the indexer apart (`PrefillConstants.IndexerShare` 0.4: 1.64x the sparse attention's rate in the profiled 64K-128K segment); it had counted the indexer's FLOPs at the attention's 0.25, which was 2x too fast before and 1.6x too slow now.

**What would change it.** A parity argument for scores in fp16 (dot2 at twice the fp32 rate) or int8; a GPU whose compiler does not scalarize the queries (the groupshared variant then wins back: measure both); contexts past 1M, where the cutoff's bin may outgrow the list more often (the later passes then read the scores again, still in index order).

## Integrated GPUs: one memory pool, weights read in place
**Decision (2026-12-21).** On a UMA adapter the plan keeps one pool: what the GPU takes (weights, KV, scratch, experts) comes out of the free RAM the host side plans with, the GPU's share capped at the free RAM minus a reserve (the 4 GiB an automatic arena leaves, at most a quarter of the RAM, at least 1 GiB), and the DXGI bound alone, with a note, when that leaves under 1 GiB. The cost model chooses resident, cached or CPU experts as on a discrete card, and also compares resident experts with CPU ones; the prefill stream stays off. Where the weights live is the `weight-buffers` kernel path: `direct` puts them in a CPU-visible heap in system memory, filled in place (unbuffered reads of the file when free RAM is under twice the model, else a copy from the memory map) with no staging buffer and no GPU copy. Software adapters (WARP reports UMA) are planned like discrete cards and never choose `direct` unless forced. The design is in [design.md](design.md#planner-and-calibration) ("UMA adapters") and [Kernel paths](design.md#selectors).

**Why.** An integrated GPU's "video memory" is system RAM, so planning VRAM and RAM apart counted the same bytes twice, and the staging path copied every weight from RAM to RAM twice (into the staging buffer, then into the buffer). A decode matvec may read host weights in place on a discrete card only at PCIe speed ([Uploads](#uploads-and-weights-in-system-memory)); on UMA that argument does not apply. A reserve keeps the host side and other programs alive; a fixed 4 GiB would leave an 8 GB laptop with no GPU pool, hence the quarter-of-RAM cap and the 1 GiB floor.

**Evidence.** One integrated GPU, a UHD Graphics 630 ([below](#intel-uhd-graphics-630-correct-slower-than-its-cpu)): the calibration chose `direct` there, 1.07x as fast as staging, and `DirectWeightChecks` passes. Before that report the paths had run only on WARP (UMA and cache coherent), where direct weight buffers give the logits of staged ones bit for bit, with and without unbuffered reads (`DirectWeightChecks`), and the planner's UMA rules are covered by unit tests and golden plans. A driver may place a custom heap where the GPU reads it slower, which is why `direct` is timed (a load plus 64 decode matvec passes) rather than assumed.

**What would change it.** Reports from faster integrated GPUs: the timed choice, the reserve and whether a slot cache ever pays on UMA.

## Intel UHD Graphics 630: correct, slower than its CPU
**Result (2026-12-26).** The first report from an integrated GPU. The engine computes correctly on it, and `--device auto` picks the CPU, which is faster. Three things are tuned for it: its class (Intel below shader model 6.6 is `GpuClass.Intel`, not `IntelXe`, and starts on fp32 GEMMs) and the `sliced` Q4_K matvec and `wave16` GEMM below.

**Machine.** i3-8100 (4 cores, no SMT), UHD Graphics 630 (8086:3e91), driver 31.0.101.2115 (2022), 16 + 4 GB DDR4-2400, Windows 11 build 26300. It reports shader model 6.5, lanes 16..16, 368 lanes, cache-coherent UMA. Engine d88916c4.

**Speed.** Qwen3-0.6B Q8_0, 517 prompt tokens, 96 greedy tokens, three alternating runs after a warm-up:

| | CPU | UHD 630 |
|---|---|---|
| prefill, tok/s | 118.2, 118.4, 119.0 | 85.1, 85.4, 85.5 |
| decode, tok/s | 17.4, 21.9, 21.7 | 17.5, 17.4, 17.4 |

**Calibration.** One `dllm calibrate --full` (287 s), other programs open: matvec 7.5 GB/s against the CPU's 14.0, GEMM 0.13 TFLOP/s against 0.14. The choices:

| Selector | Chosen | Against |
|---|---|---|
| `gemm-q4k`, `gemm-q6k`, `gemm-q8` | fp32 | int8 takes 1.40x, 1.53x, 1.32x the time |
| `weight-buffers` | direct | staging 1.07x |
| `attn-prefill` | dml | own 4.28x |
| `attn-tile-shape` | fp32-half-tq | fp32 1.10x, dot2 1.55x |
| `dml-gemm`, `dml-gemm-q4` | own | dml 1.87x, 1.86x |
| `matvec-shape` | rows4 (before `sliced`) | lanes16-rows2 0.97x (inside the margin), rows2 1.11x |

DirectML attention wins by far here and loses on the RX 6800; why is not known. `matvec-wave` and `attn-wave` have no candidate without shader model 6.6.

**Q4_K decode: load less at a time.** `GpuBench mvslice` (4096 x 12288, two matrices, median of 5 rounds, GB/s of weights):

| | Q4_K | Q6_K | Q8_0 |
|---|---|---|---|
| weight loads only | 16.7 | 16.8 | 16.2 |
| loads and decoding | 16.6 | 16.7 | 15.8 |
| `rows4` | 7.5 | 12.5 | 15.6 |
| sliced rows, best shape | 15.1 | 11.7 | 14.2 |
| the same on fp16 activations | 13.1 | 11.6 | 13.9 |

Neither memory nor decoding limits Q4_K: its row code does. `rows4` loads a whole unit first, about 112 dwords a lane, where a Gen9 thread has 64 at SIMD16; that it spills fits these numbers but was not observed directly. The sliced rows load 16 bytes a row, use them and go on. They are the candidate `sliced` of `matvec-shape`, for Q4_K only, because the other two types lose. One row a thread is slow where several threads share a row (4 rows reuse each activation they load), and fp16 activations are slower on Q4_K and cost accuracy (3e-4 against 1e-7).

The calibration chooses `sliced` (1.19x over the three types). Qwen3-8B Q4_K_M, 32 greedy tokens, two alternating runs: decode 1.68 and 1.79 tok/s on `rows4`, 3.01 and 3.10 on `sliced`, 3.78 and 3.74 on the CPU; the text of `rows4` and `sliced` is the same. The CPU stays ahead, so `auto` still picks it. The planner's matvec rate is measured on `rows4` and so understates this GPU on Q4_K.

**Prefill: operands in registers.** gemm.hlsl stages its tiles in groupshared memory. On this GPU the 128 x 128 tile holds 80 floats a lane where 64 fit, and the smaller tiles do 1-2 FMAs per groupshared read. `wave16` (`fp32-gemm-tiles`, gemm_wave16.hlsl) makes a group of one 16-lane wave: each lane keeps 16 weights of its own row and reads the activations of the others with `WaveReadLaneAt`. `GpuBench gemmwave`, 4096 x 4096, medians of 3 rounds, GFLOP/s, against the better of the 64 x 64 and 128 x 128 tiles:

| Rows | Q4_K | Q5_K | Q8_0 | Q6_K |
|---|---|---|---|---|
| 32 | 201 against 54 | 156 against 64 | 163 against 66 | 84 against 63 |
| 256 | 217 against 140 | 145 against 129 | 176 against 127 | 80 against 127 |

So Q6_K takes the path up to 32 rows only. 16 rows a group is best: 8 dequantize twice as often, 20 and more are slower (registers, by the same count). The first version used the tiles' dequantizer, which reads a block's header for every 8 values; Q6_K ran at 66 with it.

The calibration chooses `wave16` (1.85x). Prefill in tok/s, alternating runs with someone using the PC, so the spread is wide:

| | tiles | `wave16` | CPU |
|---|---|---|---|
| Qwen3-8B Q4_K_M, 14 tokens | 3.0, 3.1 | 7.3, 7.6 | 5.5, 8.6 |
| Qwen3-8B Q4_K_M, 177 tokens | 3.1, 3.4 | 6.9, 10.3 | 14.0, 16.0 |
| Qwen3-0.6B Q8_0, 505 tokens | 68, 74, 86 | 98, 112, 118 | 66, 93, 116 |

The CPU stays ahead on the 8B model and `auto` keeps it. Its GEMM rate in the calibration (0.14 TFLOP/s) is timed on small experts and understates its dense Q4_K prefill, so it does not tell which device prefills faster.

**Would change it.** Another GPU with 16 lanes a wave. Where a wave has a range of sizes (Arc, Xe2), `wave16` would need a `[WaveSize(16)]` pin, and those parts run int8 GEMMs by default; 32-lane GPUs would need another kernel.

**Correctness.** All GPU tests that are not `Slow` ran. No kernel or logit comparison failed; five tests failed on assumptions about dedicated video memory (since fixed or skipped on UMA). Tests that need llama.cpp's tools or models absent there were skipped. On three greedy prompts the text equalled the CPU's once and parted midway twice.

**Open: a crash.** The test process aborted twice (`ucrtbase.dll`, 0xc0000409, parameter 7) minutes into the kernel tests, in different tests, each of which passes in a process of its own; split into groups, all pass. The driver's shader compiler and running out of memory are both possible: one group of expert kernels peaked at 4.6 GB of private memory. Neither is shown.

# Engine and hosts

Unless a section says otherwise, measurements ran on the dev machine: RX 6800 16 GB, Ryzen 7 5700X, 32 GB RAM, SATA SSD (562 MB/s), Windows 11, Release build, one model loaded at a time.

## Load options are goals and limits
**Decision (2026-12-10).** A user option states a goal or a limit; the planner and the calibration choose the mechanisms. The load options are `--context`, `--device`, `--vram-limit`, `--ram-limit`, `--threads` and `--speculative` ([reference.md](reference.md#options)). Every mechanism (GPU layers, VRAM hog, expert mode and slots, miss policies, expert source and arena, DirectML attention, prefill stream and batch, submission, profiling, the governor) is a debug key in one table, set by `--debug key=value` or `DLLM_DEBUG` ([reference.md](reference.md#debug-keys)), so a feature adds a key, not a flag.

**Why.** Before, five commands each printed 13 device options in llama.cpp's spellings (`-ngl`, `-b`, `-c 4096`), twelve of which overrode a choice the planner already made, and debug tools (`--hog`, `--ram-budget`, `--show-top`) sat beside `--model`. A user could not say "use at most 6 GB of VRAM": the nearest option, `--hog`, really allocated what it withheld. Flags and environment variables were two lists that had drifted (`DLLM_DML_ATTENTION` beat the command line; everywhere else the flag won).

**Limits.**
- `--vram-limit SIZE`: the plan takes the smaller of the limit and what is free; the memory governor only shrinks below the plan, so the limit holds while running. It occupies nothing; `--debug hog-vram` stays for measurements, because only physical occupation reproduces Windows' demotion.
- `--ram-limit SIZE`: RAM the planner counts on for weights read on the host. MoE experts that do not fit under it go through a RAM arena sized from what it leaves; for the dense weights of CPU layers it is a planning input and a plan note, not a cap, because the page cache belongs to the OS.
- A limit is reproducible, a reserve ("leave X free") follows the machine; they combine as min(limit, free − reserve). Limits came first; reserves were left to the adaptive-memory work, which replaced the fixed 512 MiB with the physically free bound and a margin of max(512 MiB, 5% of the card) ([design.md](design.md#planner-and-calibration)). No option sets a reserve; `HardwareInfo.VramReserve` serves the layer rebuild.

Also decided: `--device gpu:N` replaces `--backend` and `--adapter`; the token limit is unlimited by default; calibration runs on first use of a configuration (about 3 s). `--prefer decode|prompt` and `--sessions N` on `serve` were considered and not added: auto already weighs a typical turn, and the server runs one session.

**What would change it.** A workload the planner serves badly that a goal option would fix, or memory other programs need that the physically-free margin does not cover (then `--vram-reserve` / `--ram-reserve`).

## Context size from the decode estimate
**Decision (2026-12-12, the fixed times 2027-01-02).** `--context auto`, the default, takes the largest doubling of 4096 up to the trained length, at most 131072, whose plan keeps the 4096 plan's GPU layers, head and expert mode, and with which a token takes, with the context full, at most a third longer than on the 4096 plan (75% of its speed) or 7.5 ms longer where that is more (`ContextSize.AutoFullLimit`). The rule has no family check: attention bytes per cached key and the slots the KV takes from the expert cache decide it ([design.md](design.md#planner-and-calibration)).

**Why.** The old default of 4096 was inherited and wrong both ways: on Qwen3-8B the whole 40K context fits beside the weights, on Qwen3-30B-A3B context costs expert slots. 75% bounds the slowdown at the end of a full context to a quarter, about an eighth averaged over a conversation that fills it.

**Why a fixed time beside the share.** With the share alone a full context may add a third of a token's time, so an estimate that takes a constant off every token allows less, although the context costs what it did. Taking the 21.4 us a layer that the direct decode readback saves off the estimates shortened 121 of 786 automatic contexts of the three MoE models (3 to 16 GiB in steps of 0.1, 12 and 24 GiB of RAM). A fixed time does not depend on the token's:

| Fixed time | Shortened by the readback's saving, of 786 | By 60 us a layer | Longer than by the share alone, of 528 |
|---|---|---|---|
| none | 121 | 158 | 0 |
| 5 ms | 18 | 34 | 112 |
| 7.5 ms | 0 | 4 | 194 |
| 10 ms | 0 | 0 | 236 |

(The last column counts eight models at 0 to 16 GiB in half-GiB steps.) 7.5 ms is the smallest of these that holds the readback's saving, and lengthens the fewest contexts. It is a threshold of what a reader notices, not a fit to the RX 6800: it decides under 22.5 ms a token, from 44 tok/s up, and there a full context still decodes at 33 tok/s or more by the estimate. So fast cards are relaxed most and slow plans not at all. A plan under 44 tok/s (a small card, an integrated GPU, the CPU) keeps the share and with it the weakness: an estimate that gets d faster allows d / 3 less, which matters less the longer the token takes, but is not nothing.

**What it changes** (estimates, costs of the dev machine; 672 plans of eight models at 6 to 16 GiB, `auto` and `auto:agents`): 170 plans, one of them shorter (by the reading time, below).

| Model | `auto` before, now | At (24 GiB of RAM) | Empty | At 4096 | Full |
|---|---|---|---|---|---|
| Qwen3-0.6B | 4096, 8192 | 6-16 GiB | 360, 360 | 196, 196 | 196, 135 |
| Qwen3-8B | 8192, 16384 | 7.5-16 GiB | 76, 76 | 68, 68 | 62, 52 |
| Qwen3-30B-A3B | 8192, 16384 | 7-10 GiB | 53, 53 (8 GiB) | 51, 51 | 46, 39 |
| Qwen3.5-0.8B | 32768, 131072 | 6-16 GiB | 314, 314 | 302, 302 | 239, 140 |
| Qwen3.5-9B | 32768, 65536 | 8-16 GiB | 70, 70 | 68, 68 | 59, 51 |
| Qwen3.5-35B-A3B | 65536, 131072 | 16 GiB only | 70, 70 | 69, 69 | 55, 46 |

Qwen4-35B-A3B and Muse Glimmer keep theirs, and so do Qwen3-30B-A3B and Qwen3.5-35B-A3B on the RX 6800. A longer context does not start slower by the estimate: an expert cache keeps the KV's VRAM until the context fills, and a dense plan has the room. The KV of CPU layers is charged from the first token. The exception is Qwen3-30B-A3B with 12 GiB of RAM at 11 and 11.5 GiB of VRAM, where the RAM split of KV first, which does not move the context, leaves the experts less RAM (70 to 60 and 71 to 65 tok/s empty, and 1.0 instead of 1.5 GiB for parked conversations). In 8 other plans the parked conversations get more RAM. With q8 KV 171 of 672 plans change, with KV first off 211.

The short turn that weighs the context and the batch ([below](#context-and-prefill-batch-weighed-on-a-short-turn)) has the same limit, 7.5 ms for each of its 256 decoded tokens; it was a share too. That changes no plan of the sweep.

**Measured** (2027-01-02, RX 6800, `ctxbench --speculative off --decode 128`, the two contexts of a model in turn, 2 runs each; decode tok/s, old / new context):

| Model | At 2K | At 16K (9B), 7K | At 30K | The new one near full |
|---|---|---|---|---|
| Qwen3.5-9B, 32768 / 65536 | 68.4, 69.1 / 69.0, 69.3 | 64.1, 64.1 / 64.4, 64.4 | 61.1, 61.3 / 61.3, 61.4 | 53.0, 53.1 at 62K |
| Qwen3-8B, 8192 / 16384 | 73.9, 74.5 / 74.7, 74.7 | 66.9, 67.1 / 67.2, 67.2 | | 57.4, 57.5 at 15K |
| Qwen3-30B-A3B at 8 GiB, 8192 / 16384 | 46.9, 49.2 / 50.9, 50.8 | 64.0, 61.6 / 62.7, 62.4 | | 55.3, 56.5 at 15K |

At equal fill the longer context is as fast; near its end it is 11-14% slower than the old one near its own, 2-2.5 ms a token. The first column of Qwen3-30B-A3B does not count: its shorter context always ran first and read a partly cold file.

**The reading time binds `auto`'s result as well.** `auto:agents` never went below plain `auto`, so on slow plans it took 131072 that is read in 12 minutes (Qwen4-35B-A3B at 7.5 GiB) to 5 hours (Muse Glimmer on the CPU). Past 65536 the limit of 10 minutes now holds for that too: 122880 and 65536 (and less than 131072 for Muse Glimmer on a 24 GiB card).

**Not taken.** A fixed time alone (even 10 ms takes Qwen3.5-9B on the CPU from 32768 to 4096; 52 ms, which would keep it, limits no fast plan). A speed with the context full alone (slower plans have no rule then). A share of the weights' read time (a second notion of a token's time, and a better hit rate would still move it). Adding each saving back in the rule (a patch per change of the estimate). The last context of the model (a plan that depends on history).

**Evidence** (`dllm plan`, 14.3 GiB usable, idle, 2026-12-12, by the share alone; estimates in tok/s):

| Model | Trained | Auto | Est. at 4096 / chosen empty / chosen full | Next size, full |
|---|---|---|---|---|
| Qwen3-0.6B, Llama-3.2-1B, Qwen2.5-0.5B, Granite-4.2-3B | 40K-128K | 4096 | 0.6B: 254.3 | 8192: 53-70% |
| Qwen3-8B | 40,960 | 8192 | 72.1 / 76.1 / 62.0 (86%) | 16384: 73% |
| Qwen3-30B-A3B | 40,960 | 16384 | 72.9 / 70.5 / 55.2 (76%) | 32768: 57% |
| Qwen3.5-0.8B | 262,144 | 32768 | 308.7 / 314.7 / 239.7 (78%) | 65536: 63% |
| Qwen3.5-9B | 262,144 | 32768 | 69.2 / 70.0 / 59.0 (85%) | 65536: 74% |
| Qwen3.5-35B-A3B | 262,144 | 65536 | 59.7 / 56.6 / 47.8 (80%) | 131072: 66% |
| Qwen4-35B-A3B | 1,048,576 | 131072 | 41.5 / 40.9 / 34.3 (with on-demand KV) | the ceiling |

At these contexts ctxbench decoded within 0-13% of the estimate: Qwen4-35B-A3B 36-41 tok/s from 8K to 127K, Qwen3.5-35B-A3B 51-55 tok/s to 32K and 44.9 at 63K. 131072 is the ceiling because it was the longest context the estimate had been checked against; `auto:agents` goes to 262144 ([below](#context-for-code-agents-auton)). Superseded: the 2026-12-10 rule (10% at half full, ceiling 32768).

**Evidence at 262144** (2027-01-02, RX 6800, 14.15 GiB usable, 20-23 GiB of RAM free, `ctxbench --text docs -c 262144 --decode 128 --speculative off`; decode is the median of 6 samples 160 tokens apart, one sample for Qwen4-35B-A3B at 32K; tok/s, estimates in parentheses):

| Model | Decode 32K | 64K | 128K | 192K | 250K | Prefill 0 to 250K |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 47.5 (46.0) | - | 42.0 (40.2) | - | 41.4 (35.8) | 947 (1089) |
| Qwen3.5-35B-A3B | 61.9 (54.4) | 54.6 (49.9) | 45.7 (40.7) | 34.5 (34.9) | 33.6 (30.7) | 204 (222) |

Windows demoted nothing. Both find the needle in a 262K-token prompt (`HybridMoeFindsTheNeedleAtAGivenContext`): Qwen4-35B-A3B at depths 10% and 50%, Qwen3.5-35B-A3B at 50%; 90% was not run. Qwen3.5-35B-A3B takes 21 minutes to read such a prompt cold, Qwen4-35B-A3B 4.5. The first 32K after a load prefill at 490-509 tok/s against estimates of 936-1229. Decode needs the CPU for the expert misses: beside test suites that took every core it fell to 5-28 tok/s, at 32K as at 250K. With 12.1 GiB of VRAM and 21.7 GiB of RAM free, the slots Qwen4-35B-A3B keeps at a full 256K leave more experts on the host than 75% of the free RAM, so the plan takes the RAM arena and the prefix cache turns off; at 393216 and 12.5 GiB or less no slots are left and prefill falls to about 100 tok/s on the CPU.

**What would change it.** q8 KV chosen by itself (`auto` stays on fp16 rows unless `--kv-type q8` is given), the estimate drifting from ctxbench by more than about 15%, or a decision to follow the check at 262144 with a higher ceiling for plain `auto`.

## Context for code agents: `auto:N`
**Decision (2026-12-13).** `--context auto:N` is the goal for code agents; `dllm serve`'s default is `auto:agents` (below; `auto:64K` until 2027-01-02); the app's Context setting is Automatic by default (`auto:agents` when the model loads with the server on, `auto` otherwise). It takes every cost that is paid only as the context fills up to N, takes costs paid from the first token only to reach 32K (choosing the variant with the shortest agent turn), refuses plans under 5 tok/s decode with the context full or 50 tok/s prefill of a cold 20K request (both times 0.8) and warns under 10 and 200. Plain `auto`, `run`, `chat` and the library keep the 75% rule. How it works: [design.md](design.md#context-for-code-agents).

**Why.** An agent's first request is 7K to 20K tokens; a context that cannot hold it is useless at any speed, while a slower reply is acceptable. KV grows on demand, so a short chat on an `auto:64K` load decodes as fast as on `auto`: on every model on the dev machine the goal costs nothing up front (the table below).

**Evidence.** `dllm plan` with `-c auto` and `-c auto:64K`, RX 6800 with 13.9 GiB usable, idle, 2026-12-14 (decode in tok/s, estimates; prefill and turn times from the plan's estimate of a cold 20K request and a 2K-in, 400-out turn):

| Model | `auto` | `auto:64K` | Up-front cost | Decode empty / full at `auto:64K` | Prefill est., 20K first request / turn | Fit |
|---|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 4096 | 40960 | none | 361 / 38.5 | 1300 tok/s, 16 s / 9 s | Ok |
| Qwen3.5-0.8B Q8_0 | 32768 | 65536 | none | 315 / 194 | 4700 tok/s, 4 s / 3 s | Ok |
| Qwen3-8B Q4_K_M | 8192 | 40960 | none | 76.1 / 35.7 | 370 tok/s, 53 s / 18 s | Ok |
| Qwen3.5-9B Q4_K_M | 32768 | 65536 | none | 70.0 / 51.0 | 840 tok/s, 24 s / 11 s | Ok |
| Qwen3-30B-A3B Q4_K_M | 16384 | 40960 | none (slots lent to KV) | 73.5 / 35.3 | 250 tok/s, 78 s / 22 s | Ok |
| Qwen3.5-35B-A3B Q4_K_M | 65536 | 65536 | none | 58.6 / 46.7 | 430 tok/s, 47 s / 15 s | Ok |
| Qwen4-35B-A3B Q4_K_M | 131072 | 131072 | none | 40.3 / 33.7 | 340 tok/s, 58 s / 17 s | Ok |

With `--vram-limit` (the costs stage B takes): 8G Qwen3-8B reaches 32K only with 3 layers and the head on the CPU (27.3 empty, 16.8 full, `Slow`); 6G Qwen3-8B 12 layers on the CPU (8.4 full, `Slow` at the decode warning); 6G Qwen3.5-9B 1 layer and the head (21.5 full, `Slow`); 6G Qwen3-30B-A3B stops at 32768, the largest that costs nothing up front. The prefill columns predate the refit of the estimate ([Prefill estimate](#prefill-estimate)): the MoE models' cold request is now estimated at about 700 tok/s (Qwen3-30B-A3B) to 1000-1130 (the 35B models).

**Default goal `auto:agents` (2027-01-02).** With `--kv-first on` the default aims at 262144 instead of 65536, and past 65536 takes only what is read from nothing within 10 minutes by the plan's estimate; with it off it stays `auto:64K`. `auto:N` may go to 262144 (131072 with KV first off) without the reading limit: a user who names a context has chosen its price. For an agent a longer conversation is worth more than expert slots, and both 35B hybrids were measured at 262144: Qwen4-35B-A3B decodes 41.4 tok/s at 250K and reads 250K in 4.5 minutes, Qwen3.5-35B-A3B 33.6 and 21 minutes. A lost KV cache costs that again, which is why the time is a limit.

**The trade-off: no RAM for parked conversations.** Qwen4-35B-A3B keeps 262144 as its default although that can leave no RAM for parked conversations: by the plan's estimates with 21.7 GiB of RAM free, 0 at 11 and 12.1 GiB of VRAM, where 64K and 128K leave 1.75 GiB; at 14.15 GiB it is 1.75 GiB at each of the three. A long conversation is covered by the hold in VRAM and, when that is taken, by the disk cache (T6), which takes one that a request returned to, or one that takes 30 s or more to read again. A short displaced one that cannot be held and never came back is dropped and costs under 30 s of prefill. A long one is still lost with the disk cache off or the day's write limit reached. An unload [saves it too](design-prefix-cache.md#saving-at-unload): the conversations worth it share up to 60 s, each a quarter of the prefill it saves and at least 5 s, or twice its estimate if that is longer, and the rest share 5 s; an unload ends within about 65 s. The save is announced and can be cut short, which keeps the files written so far. The plan says so on its `KV first:` line when the budget is 0. What would change it: agents that switch between many short conversations, each read again at every switch.

Plans from the solver (measured costs of the dev machine, 22 GiB of RAM free, VRAM by limit; estimates, minutes to read the full context from nothing, decode full):

| Model | KV first | 11 GiB | 12.1 GiB | 14.15 GiB |
|---|---|---|---|---|
| Qwen4-35B-A3B | on | 233472 (8.3 min, 35 tok/s) | 262144 (9.0, 34) | 262144 (5.0, 39) |
| | off | 131072 (2.5, 39) | 131072 (1.9, 40) | 131072 (1.9, 45) |
| Qwen3.5-35B-A3B | on | 176128 (9.7, 36) | 176128 (9.5, 37) | 180224 (9.9, 39) |
| | off | 65536 (1.7, 49) | 65536 (1.7, 51) | 65536 (1.6, 55) |
| Qwen3.5-9B | on | 131072 (5.6, 40) | 131072 (5.6, 40) | 184320 (9.9, 34) |
| | off | 65536 (1.9, 51) | 65536 (1.9, 51) | 65536 (1.9, 51) |
| Qwen3-8B | on and off | 40960 (1.9, 36) | 40960 (1.9, 36) | 40960 (1.9, 36) |

**Measured at the defaults** (2027-01-02, RX 6800, about 14.1 GiB usable, 24-25 GiB of RAM free, `ctxbench --text docs --decode 128` at the context `auto:agents` chose, KV first on, disk cache off; single runs, tok/s, estimates in parentheses; lowest free VRAM at the measured points, RAM and commit every 5 s):

| Model | Context | Prefill 0 to 16K, first / repeated | Decode | Lowest free VRAM / RAM / commit |
|---|---|---|---|---|
| Qwen4-35B-A3B | 262144 | 301 / 1064 (867) | 46.4 (45.8) at 32K, 52.6 (44.0) at 64K | 1.7 / 0.4 / 15.4 GiB |
| Qwen3.5-35B-A3B | 180224 | 370 / 1382 (1161) | 58.9 (54.3) at 32K, 58.9 (49.8) at 64K | 1.6 / 3.6 / 16.2 GiB |
| Qwen3.5-9B | 184320 | not split | 49.8 (59.2) at 32K, 35.8 (34.6) at 178K | 3.7 / 18.7 / 19.1 GiB |

Windows demoted nothing. The 35B models were filled to 66K only, and no conversation was parked.
- *The price on Qwen4-35B-A3B.* Against a load with a context of 66972 tokens, the repeated 16K prefill took 1064 instead of 1304 tok/s (estimates 867 and 1151) and decode at 64K 52.6 instead of 63.0, where the estimates are equal (44.0 and 44.1). The file cache may explain part of the decode gap.
- *The reading limit.* Qwen3.5-9B read 182K at 301 tok/s (312), so its full context takes about 10.2 minutes, just over the 10.
- *Free RAM* fell steadily to 0.4 GiB on Qwen4-35B-A3B while free commit stayed above 15 GiB. Mapped expert pages, which Windows can take back, would look like that; the cause was not verified.

**Limits.** With KV first the default goal's reading time is the only rule beyond those of `auto:N`. In 1296 planned cases (10 models, as trained and as if trained for 1M, 0 to 48 GB of VRAM, three cost models, 22 and 64 GB of RAM):
- dropping the reading time changes 154 contexts and dropping the full-context decode line 400, so both are needed: the first stops models that decode well but read slowly (attention over a long context), the second plans that read fast and decode slowly;
- dropping the 95% rule for a short chat changes none. The KV a context takes at the start comes out of the expert cache, and where it costs more the plan loses a layer, the head or the expert mode, which the first rule refuses. It stays as a guard against a new reservation that grows with the context.

**Two kinds of cost.** A cost paid as the context fills is worth taking, because the alternative at that length is an error, not a faster reply. A cost paid up front is a cliff: the first layer that left the GPU took the output head with it (since 2026-12-30 [the estimates place the head](#output-head-beside-cpu-layers-the-estimates-decide)), and each CPU layer reads its weights and KV at the CPU's bandwidth. Qwen3-8B Q4_K_M (`dllm plan`, 2026-12-13):

| VRAM | Context | GPU layers, head | Decode empty / half / full |
|---|---|---|---|
| 16 GB | 8192 (`auto`) | 36/36, GPU | 76.1 / 68.4 / 62.0 |
| 16 GB | 40960 | 36/36, GPU | 76.1 / 48.6 / 35.7 |
| 8G | 32768 | 33/36, CPU | 27.3 / 20.8 / 16.8 |
| 6G | 32768 | 24/36, CPU | 15.5 / 10.9 / 8.4 |

So the planner goes to N where only the first kind is due, and stops at 32K where the second is. 64K is the target because Claude Code's own first request is 20.5K tokens (Crush 17.2K, Codex 9.1K, opencode 6.8K): in 32K it keeps about 2K for the conversation, while Codex and opencode have room.

**The prefill lines apply to the cold request** (20,000 tokens from position 0), not to 2,000 tokens at half full as first designed. Agents' timeouts meet the cold request, and the attention term dominates the half-full one: it put every Qwen3-8B plan at 40K under the warning line although ctxbench prefilled its first 32K at 219-228 tok/s. Below the minimum the variants are still compared by the steady turn.

**Automatic follows the server switch** in the app. Agents everywhere would cost a chat-only user on a small card speed from the first token; opt-in everywhere would leave the option unfound.

**Considered, not taken.**
- `--min-context N` beside `--context`: two options that set the context need a precedence rule, and a floor without a target does not say where to stop. A purpose option (`--for agents`) has the same problem, and the context goal is all the purpose would change.
- Dropping the 75% rule from plain `auto` too: possible, since on-demand KV makes the empty cost zero, but the rule is right for a chat, and it would leave one mode for two needs.
- Growing the context after the load: the plan fixes layers and reservations with the full context's KV, so a larger context is a reload.
- KV of GPU layers in system memory: uploading a layer's KV for every token costs 11 ms a layer at 32K (128 MiB at 11 GB/s, Qwen3-8B).

**What would change it.** Agents that need less (a compaction that keeps their prompt small), q8 KV chosen by itself (more of the goal for free), or users on small cards finding the warn lines too eager.

## Agents are told less than the real context, and the number is kept
**Decision (2026-12-13).** An agent is told the server's context less a sixteenth (1024 to 4096 tokens), in one place for every launch, configuration and snippet (`AgentWindow`). The app has no default window: without a loaded model or a plan it hands out nothing. The context it hands out is a promise the model's next load keeps as a requirement, and an agent that holds a larger window than the model now gives is named until it is restarted ([design.md](design.md#the-agent-window)).

**Why.** Told the real context, Claude Code's own compaction request (the conversation plus an instruction) overflowed it. Told less, the compaction it starts by itself fits, and the hard `prompt is too long` error stays the backstop. The rest removes numbers that were wrong: 65536 written while the plan was not back or had failed; a number planned before free VRAM changed, so the load chose another; 65536 shown for Qwen3, which clamps to 40,960; and a launched agent that kept its old number, which travels in its process environment, with no hint.

**Why a promise binds the context and not the placement.** An agent cannot be told a new number while it runs, but fewer GPU layers only make it slower. With `auto:N` the context is mostly the target or the trained length, not a function of the VRAM free at that minute, so a promise rarely binds.

**Evidence.** What the agents do with the field (their sources, documentation and recorded requests, 2026-12-14) is in the table of [design.md](design.md#the-agent-window): Codex, Crush and opencode treat it as a total window and compact with room for the 8,192-token reply. Codex ignored the `model_max_output_tokens` the profile used to write, so it is gone. No compaction was driven live.

**What would change it.** Claude Code's compaction threshold and the size of its compaction request, both unmeasured: its `--debug-file` log names the threshold (`autocompact: tokens=… threshold … effectiveWindow=…`), so one short `claude -p --debug-file` per window size would settle it, with a model fast enough to fill a window. They size the headroom.

## Context limits are errors, never a cut reply
**Decision (user, 2026-12-13).** When something goes wrong at the context's end, the request fails; nothing is truncated silently. The server refuses a prompt that leaves less than 1024 tokens for the reply (or the request's own smaller limit; at most a quarter of the context), for every API client and not only agents. A KV cache that cannot grow fails the request with 503 `kv_cache_exhausted` instead of ending the reply as a length stop. The errors by API: [reference.md](reference.md#http-server).

**Why.** A prompt of the context less a few tokens used to be accepted and answered with those few tokens and `finish_reason: length`, which an agent cannot act on. A quarter rather than an eighth of the context caps the floor, so from 4096 tokens up, every context `auto` picks, the floor is 1024.

**A token limit beyond the room left** follows each API's own behaviour: OpenAI's chat and text completions refuse it; Anthropic accepts it, as it does for Claude 4.5 and later, and ends with `model_context_window_exceeded`; Responses accepts it and ends `incomplete`. Claude Code's binary knows both of Anthropic's forms.

**Not taken.** Truncating or summarising an over-long prompt in the server: agents manage their own context and expect the error, and a silent cut breaks their accounting and the prefix cache.

**What would change it.** A client that needs replies shorter than 1024 tokens at the context's end without setting a token limit.

## Prefix cache: one live KV, parked conversations in RAM
**Decision (2026-12-13).** One session keeps one KV cache in VRAM. The conversation a request would replace is parked in host RAM and restored when a later request continues it (`--prefix-cache`, on by default). There is no second KV slot, no side cache for small requests and no batched decoding of several conversations ([design-prefix-cache.md](design-prefix-cache.md)).

**Why.** Parking costs nothing until a second conversation appears, serves any number of them, takes no VRAM, and reuses the copy path of the layer rebuild. What was rejected:

| Option | Cost |
|---|---|
| N KV slots in VRAM, chosen by common prefix (llama.cpp's `-np`, Ollama) | A second KV at the main prefix's length plus 8 copies of the recurrent state per slot (400 MiB on Qwen3.5-9B, 500 MiB on the 35B hybrids, before one token). On Qwen4-35B-A3B it comes out of the expert cache, for every user, always; on Qwen3-8B a 17K slot is 2.4 GiB and costs GPU layers |
| A small side KV for requests that look like side requests (short, few output tokens, no tools) | 0.5 GiB on the 9B at all times, and a guess where the token log decides exactly; a chat turn or a sub-agent is not small |
| Serving side requests in a scratch region of the KV | The same VRAM; recurrent layers have one state buffer and no regions |
| Slots that decode in one batch | Batched kernels across sequences and the KV of every active one in VRAM, for one user on one GPU |

From llama.cpp's server (`--cache-ram`, read at 196ccf48f) come saving before losing, checkpoints saved with the state, and dropping entries a newer one extends.

**Evidence** ([design-prefix-cache.md](design-prefix-cache.md#measured-swaps)). Park and restore together are 0.4% to 2.3% of the prefill they replace on Qwen3.5-9B, Qwen4-35B-A3B and Qwen3-8B at 17K to 64K tokens. An agent's next request after a side request takes 0.5 to 2.2 s instead of 13 to 49 s.

**What would change it.** Several users on one server, or a card with VRAM to spare and switches that are still felt: then a VRAM tier for prefixes ([Not built](design-prefix-cache.md#not-built)), whose expected gain is the upload, 0.15 to 0.5 s per switch.

**Addendum (2027-01-02): a temporary KV beside a long conversation.** A conversation whose park would take more than 1 GiB, or more than the RAM budget, now stays in VRAM while a request that fits a quarter of the expert cache runs in a second KV ([design-prefix-cache.md](design-prefix-cache.md#held-conversations)). The table's objections were to a second KV that is always there; this one exists for one request or one sub-agent, and only where the park is large or impossible. On a hybrid model with little RAM the budget is smaller than a long conversation, which was then dropped and read again in full. Choices:

- The held conversation is a candidate only for prompts that continue it. A parked entry can serve any prefix because it is a copy; going back to the held one truncates it.
- `--prefix-cache off` and an automatic budget of 0 turn off parking, not the hold. Holding needs no RAM, and where the plan leaves none a dropped conversation costs its whole prefill (minutes at 256K). Only KV first off, or `prefix-hold=off`, ends it.
- A conversation that an entry covers is not held: only the upload would be saved, for pages of the expert cache.
- The recurrent states now count in the sessions' VRAM (`GpuBackend.KvHeldBytes`) like rows. The plan's share always contained them, but their 8 copies per layer (about 500 MiB on the 35B hybrids) were allocated outside it, so a second KV would have passed the check without any page released. A hybrid's growing KV therefore takes expert-cache pages that much earlier, as the plan assumed.

The times on real models are not measured yet.

## KV first: the hold, and RAM from the experts where it is nearly free
**Decision (2027-01-02).** `--kv-first` (on by default, recommended for agents) stands for two things: a long conversation is held in VRAM beside a short request, and an automatic prefix cache budget may take RAM from a MoE model's host experts where that is nearly free. The conversations ask for one conversation of the whole context or two of 17K tokens, whichever is larger, at most 8 GiB, and step down by 256 MiB until decode with the context half full, decode with it full, a steady agent turn and a cold 20K request each stay within 10% of the plan with the option off (`PlacementSolver.KvFirstSplit`). `off` gives the plan as it was; the context, the prefill batch and the VRAM split are the same either way.

**What it changes on this PC: little, and nothing in 8 of 36 plans.** All eight are 256K plans with a RAM expert arena, where there is no RAM for conversations with the option on or off: at 11 GiB of VRAM for both models under every RAM limit, and at 12.1 GiB for Qwen4 with no RAM limit or 21G. Even 512 MiB would slow the cold 20K request by an estimated 12% to 30%. The other 28 plans gain 0.2 to 0.6 GiB. Long conversations there rely on the hold and on the disk tier.

**Why.** Every turn pays for slower prefill, while the RAM tier helps only when conversations are swapped, and a long one also survives in VRAM or on disk. An earlier form of the rule asked for half of the shared RAM and bounded decode alone: it gave 2 to 8 GiB, and the cold prefill estimate fell by up to 71%.

**Evidence: estimates, not measurements.** `PlacementSolver` on the RX 6800's calibration, 20.8 to 21.7 GiB of RAM free, experts on a SATA SSD (557 to 559 MB/s). Off → on, one number where they are equal; RAM in GiB, speeds in tok/s, turns in seconds. Limits with the same plan share a row.

| Model, context | VRAM GiB | RAM limit | Conversations | Expert arena | Decode, half full | Decode, full | Steady turn | Cold 20K | Prefill, whole context |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4 64K | 12.1 | none, 21G | 1.46 → 1.75 | page cache | 40.3 | 40.2 | 12.6 → 12.9 | 19.3 → 20.8 | 998 → 929 |
| Qwen4 64K | 12.1 | 16G | 1.46 → 1.90 | page cache | 39.1 → 38.3 | 39.0 → 38.2 | 13.9 → 14.5 | 24.1 → 26.3 | 802 → 736 |
| Qwen4 64K | 11 | none, 21G | 1.46 → 1.75 | page cache | 37.9 | 37.8 | 13.4 → 13.7 | 20.1 → 21.7 | 957 → 888 |
| Qwen4 64K | 11 | 16G | 1.46 → 1.90 | page cache | 35.7 → 34.8 | 35.6 → 34.7 | 15.1 → 15.9 | 25.4 → 27.8 | 761 → 695 |
| Qwen4 128K | 12.1 | none, 21G | 1.46 → 1.75 | page cache | 38.8 | 36.4 | 13.2 → 13.5 | 19.5 → 21.0 | 937 → 871 |
| Qwen4 128K | 12.1 | 16G | 1.46 → 2.00 | page cache | 39.4 → 38.4 | 36.3 → 35.2 | 14.4 → 15.2 | 29.2 → 31.8 | 638 → 586 |
| Qwen4 128K | 11 | none, 21G | 1.46 → 1.75 | page cache | 38.0 | 35.8 | 14.0 → 14.3 | 25.4 → 27.0 | 734 → 692 |
| Qwen4 128K | 11 | 16G | 1.46 → 2.00 | page cache | 35.9 → 34.8 | 32.8 → 31.7 | 15.7 → 16.6 | 30.4 → 33.3 | 611 → 558 |
| Qwen4 256K | 12.1 | none, 21G | 0.00 | 17.2 | 37.9 | 31.1 | 14.6 | 34.3 | 492 |
| Qwen4 256K | 12.1 | 16G | 0.00 → 0.50 | 15.5 → 15.0 | 37.9 → 37.4 | 30.7 → 30.0 | 14.4 → 15.1 | 30.9 → 33.2 | 599 → 551 |
| Qwen4 256K | 11 | none, 21G | 0.00 | 17.2 | 36.1 | 30.0 | 17.2 | 50.3 | 329 |
| Qwen4 256K | 11 | 16G | 0.00 | 15.5 | 35.6 | 27.9 | 17.4 | 50.3 | 329 |
| Qwen3.5 64K | 12.1 | none | 1.28 → 1.56 | page cache | 50.9 | 47.0 | 12.3 → 12.5 | 21.5 → 22.6 | 561 → 544 |
| Qwen3.5 64K | 12.1 | 21G | 1.28 → 1.56 | page cache | 50.9 | 47.0 | 11.7 → 11.9 | 18.7 → 19.8 | 609 → 589 |
| Qwen3.5 64K | 12.1 | 16G | 1.28 → 1.56 | page cache | 50.9 | 47.0 | 12.4 → 12.6 | 22.1 → 23.2 | 551 → 535 |
| Qwen3.5 64K | 11 | none, 21G | 1.28 → 1.56 | page cache | 48.4 | 44.8 | 12.3 → 12.5 | 19.3 → 20.5 | 598 → 577 |
| Qwen3.5 64K | 11 | 16G | 1.28 → 1.56 | page cache | 48.4 | 44.8 | 13.0 → 13.2 | 23.1 → 24.3 | 537 → 519 |
| Qwen3.5 128K | 12.1 | none | 1.28 → 1.75 | page cache | 46.4 | 38.8 | 15.1 → 15.5 | 21.5 → 23.4 | 355 → 343 |
| Qwen3.5 128K | 12.1 | 21G | 1.28 → 1.75 | page cache | 46.4 | 38.8 | 14.6 → 15.0 | 18.7 → 20.6 | 375 → 361 |
| Qwen3.5 128K | 12.1 | 16G | 1.28 → 1.75 | page cache | 46.4 | 38.8 | 15.3 → 15.7 | 22.1 → 24.0 | 351 → 339 |
| Qwen3.5 128K | 11 | none, 21G | 1.28 → 1.50 | page cache | 44.2 | 36.9 | 15.2 → 15.3 | 19.3 → 20.3 | 370 → 363 |
| Qwen3.5 128K | 11 | 16G | 1.28 → 1.75 | page cache | 44.2 | 36.9 | 15.9 → 16.3 | 23.1 → 25.1 | 344 → 331 |
| Qwen3.5 256K | 12.1 | none | 1.28 → 1.75 | page cache | 38.7 | 27.8 | 21.1 → 21.6 | 21.5 → 23.4 | 204 → 199 |
| Qwen3.5 256K | 12.1 | 21G | 1.28 → 1.75 | page cache | 38.7 | 27.8 | 20.5 → 20.9 | 18.7 → 20.6 | 211 → 206 |
| Qwen3.5 256K | 12.1 | 16G | 1.28 → 1.75 | page cache | 38.7 | 27.3 → 26.9 | 21.3 → 21.7 | 22.2 → 24.0 | 202 → 198 |
| Qwen3.5 256K | 11 | none, 21G | 0.00 | 17.0 | 36.2 | 26.1 | 20.9 | 17.6 | 214 |
| Qwen3.5 256K | 11 | 16G | 0.00 | 15.5 | 36.2 | 25.8 | 20.9 | 17.6 | 214 |

Three things to know when reading it:
- The prefill is priced at its worst: every expert that lost its RAM is read from the SSD. If VRAM holds some of them, the loss is smaller and the rule could give more.
- Every figure counts the conversations' RAM as taken, with the option off too: beside the page cache, `dllm plan`, the app's plan dialog and `dllm recommend` used to show estimates without the 1.3 to 1.5 GiB the budget could already take (`PlacementPlan.Shown`). Choices still read the estimates without it, as before: the GPU or the CPU, the context, the batch, the agent fit, the recommended models and the layer rebuild. Beside the page cache the option therefore changes no choice. An arena is smaller from the load on, so a plan that splits it counts that in its own estimates too, and a recommendation or the agent fit may read up to 10% less; the choice between the GPU and the CPU is that of the plan without the split (`PlacementPlan.AutoUsesGpuWithoutSplit`).
- A rebuild keeps the budget of the load and sizes the arena beside it, whatever that costs, so the two never exceed the RAM they share (`PlacementSolver.KvFirstKeep`). It counts the RAM this process holds as free: the model's mapped pages, the parked conversations and the sessions' copies. Without that, 0.3 to 0.8 GiB reported free beside our own mapping would have moved the experts to an arena and evicted every conversation. In a real shortage the budget gives way, and a later rebuild restores it.

**Plan against measurement at 250K tokens** (RX 6800, the same night, a separate run; not a check of the split):

| Model | Decode, tok/s: measured (plan) | Prefill of the whole 250K: measured (plan) |
|---|---|---|
| Qwen4-35B-A3B | 41.4 (35.8) | 947 (1089) |
| Qwen3.5-35B-A3B | 33.7 (30.7) | 204 (222) |

The plan was 9% to 14% too low on decode and 9% to 15% too high on prefill. That is as large as the 10% the rule works with, so the exact budget means little.

**To check on the GPU.** The cold 20K request on a 256K Qwen4 plan with an arena, with 512 MiB less of it (`expert-arena`): the estimate says 23% to 30% longer. Close to 0 means the worst-case price is wrong and the bound can use the milder one.

**What would change it.** That run, more RAM, or experts on an NVMe SSD, where the same reads cost less.

## Held conversations without RAM: 2048 tokens, or 4096 beside an expert cache
**Decision (2027-01-02).** Without a RAM budget a replaced conversation is held in VRAM when it loses 2048 tokens or more, and 4096 or more on a model whose expert cache gives up VRAM for the temporary KV. Shorter ones are written to disk if that is worth it, or dropped and read again.

**Evidence** (`ATitleRequestWithoutARamBudget`, RX 6800: a 200-token request with a reply of 32, then the conversation's next turn of 100 tokens; seconds for both, means of 5 rounds):

| Tokens of the conversation | Qwen3.5-9B, held | dropped | Qwen4-35B-A3B, held | dropped |
|---|---|---|---|---|
| 512 | 1.3 | 1.7 | 3.8 | 2.6 |
| 1024 | 1.1 | 2.0 | 3.1 | 2.7 |
| 2048 | 1.4 | 2.7 | 3.7 | 3.0 |
| 4096 | 1.4 | 4.9 | 3.3 | 4.1 |
| 8192 | 1.1 | 8.4 | 3.2 | 6.9 |

On the 9B the hold costs 0.2 s, to allocate and release 530 MiB. On the 35B that takes about 0.5 s, and the short request itself is slower, probably because the expert cache gave up 1.0 to 1.4 GiB. The 35B's curves cross near 3000 tokens (interpolated).

**Limits of the figures.** One run per case on one PC, with other test suites on every core and the test process at high priority. At normal priority the same holds cost up to 4 s on the 9B, since the driver's allocations then wait for the CPU; in one such run dropping was faster even at 8192 tokens.

**What would change it.** A run on an idle PC, a temporary KV that stays allocated, or a GPU that prefills much faster.

## Replaced copies of parked conversations: a plain collection on an idle engine

**Decision (2027-01-02).** From 64 MiB of parked copies that left the RAM store, an engine that is idle for 0.5 s runs a blocking full collection that does not compact. The heap keeps much of the freed commit, and the next park uses it again. The aggressive collection, which returns all of it to Windows, runs only when RAM is short: before a park evicts a conversation or is refused, and before the memory governor evicts one.

**Evidence** (a program without a model on the dev machine, .NET 10 workstation GC as in the app and `dllm`; byte arrays of 10 MiB as the copies, dead ones between live ones, every page touched; 2 runs or more each):

| Live copies | Dead | Aggressive | Plain | Commit the plain one returns |
|---|---|---|---|---|
| 1 GiB | 1 GiB | 287 to 295 ms | 32 to 38 ms | 0.33 GiB |
| 2 GiB | 1 GiB | 352 to 470 ms | 8 to 93 ms | 0 to 1 GiB |
| 2 GiB | 2 GiB | 664 to 792 ms | 54 to 60 ms | 0.66 GiB |
| 4 GiB | 2 GiB | 1122 to 1189 ms | 7 to 14 ms | nearly none |
| 8 GiB | 2 GiB | 1610 to 1763 ms | 67 to 68 ms | 0.66 GiB |

The aggressive one moves the live arrays, so its pause grows with them, and every thread waits, the app's window as well. The plain one moves nothing. With a park of 1 GiB a turn and a plain collection after each, the private bytes stayed level over 8 turns, and allocating and touching the 1 GiB took 4 to 25 ms instead of 73 to 198 ms in the first turn. Not measured in a loaded engine; each collection logs its seconds.

## Prefix cache: park at a divergence inside the previous prompt
**Decision (2026-12-13).** The live conversation is parked when a request would drop 512 tokens or more of it, unless the prompt diverges only after the previous prompt (less 64 tokens), that is in the previous reply.

**Why.** Chat templates render the previous reply again without its think block, so an ordinary turn always drops the reply's tail; parking that would copy the state at every turn. A divergence inside the previous prompt is another conversation, a branch or a compaction, however much the two share. llama.cpp saves a slot when the new prompt keeps less than half of it: two agent sessions on one 17K system prompt keep more than half of each other, so each would destroy the other's tail.

**What would change it.** A chat template that rewrites earlier turns on every request: each turn would then look like another conversation and be parked.

## Prefix cache: anchors for recurrent states
**Decision (2026-12-13).** On hybrid models the prefill copies the recurrent states out at the end of the system block, at the last message before the final user turn, every 4096 tokens, and at positions where an earlier lookup found rows but no state (`--debug prefix-anchors=off` turns it off).

**Why.** A recurrent state cannot be cut, and the checkpoints a session keeps all lie at its prompt end. A second agent session on the same system prompt would read it again with every KV row at hand. A wanted position makes a divergence cost its distance to the last anchor once.

**Grid of 4096.** The expected loss without a mark is half the grid: 2.3 s on Qwen3.5-9B, about 5.5 s on the 35B hybrids. On disk the grid adds 35% to the 9B's KV bytes and 62% to the 35B's. llama.cpp's 8192 would double the loss, 2048 the bytes. All of this is computed from model shapes and prefill rates, not measured.

**Marks from tokens.** The marks are the template's end-of-turn tokens in the rendered prompt. Message text cannot contain them as tokens, so the renderer needs no second output. A raw prompt has none and gets the grid only.

**What would change it.** A model with much larger recurrent states, or RAM budgets that anchors crowd conversations out of.

## Prefix cache: one eviction score, uses x seconds saved / bytes
**Decision (2026-12-13).** The RAM and disk tiers evict by `F x saved / bytes`, the lowest first and leaves before the prefix they extend. `F` is a use count that decays with a half-life (1 hour in RAM, 7 days on disk), `saved` the seconds the tier saves against getting the object without it.

**Why.** Sizes per token differ by 6 times between models and restore costs by far more between tiers. Servers whose pages all have one size and one cost use plain LRU over leaves (vLLM, SGLang); here one LRU would trade a dense model's 2.8 GiB for a hybrid's 0.6 GiB one for one.

- The shape is GreedyDual-Size-Frequency's frequency x cost / size. Its clock advances only on evictions, so a cache of one user that is rarely full would never age.
- The decayed count is LRFU's. It takes one update per use, and works across restarts.
- Leaf first is SGLang's and vLLM's rule: a shared system prompt outlives the conversations on it.
- `saved` in seconds makes files of different models comparable under one disk budget.

**What would change it.** Hit rates from real use that a simpler order matches.

## Disk prefix cache: files named by content, one folder per model
**Decision (2026-12-13).** Prefixes are stored as immutable extents of up to 4096 tokens and separate anchor files, named by a salted 128-bit chained SHA-256 of the tokens before them, in one folder per model identity. Data files are the truth and the index a cache of them. Files are read unbuffered, not mapped.

**Why.**

- **Chained hashes** (as in vLLM, SGLang's HiCache and LMCache): a name covers a whole prefix, so any stored boundary is found without storing or comparing tokens. 64-bit FNV was enough in RAM beside the token logs, not where the hash is the only proof. The salt keeps names from being computed without the folder.
- **Blocks of 256 tokens**: a block is only a hash and checksum unit here, so 64 would also work. 256 keeps the index small and is a multiple of the largest QSA pool; it costs up to 255 tokens read again, 0.3 s on Qwen3.5-9B and 0.7 s on the 35B (computed).
- **Extents, not a file per block** (HiCache, LMCache): 20K tokens would be 80 files and 80 opens. Whole sessions, as llama.cpp's slot files, share nothing and are lost whole to one bad byte.
- **Anchors as their own files**: a recurrent state is 50 to 63 MiB whatever the prefix length, and a restore reads one.
- **Identity**: llama.cpp checks a slot file by architecture name, so a file of another quantization or fine-tune loads. Here header, sampled content, vision encoder, adapters, layout, numerics and KV format are hashed. Sampling 64 pages costs a few hundred KiB per file at each load. The context size is left out, since `--context auto` differs between runs.
- **Unbuffered**: mapped or buffered IO would displace the MoE experts' pages in the standby list.

**Evidence** ([design-prefix-cache.md](design-prefix-cache.md#measured-restarts)). A flipped byte in a conversation's last extent costs that file only: the request restored the shorter conversation's 20,442 tokens in 2.55 s instead of prefilling for 24 s.

**What would change it.** An NVMe drive on which a pipelined read shows a gain; the format allows it, since blocks are contiguous and checked one by one.

## Disk prefix cache: on by default, conversations included
**Decision (2026-12-13).** The disk tier is on, with min(16 GiB, 10% of the volume's free space) for all models together and off below 2 GiB. It writes system prompts and also conversations that were returned to, evicted from RAM or open at exit; a setting limits it to system prompts and tools. The files are not encrypted. The default folder on a hard disk leaves the tier off; a folder the user chose is used on any drive. The app and `dllm` share a cache only when pointed at the same folder.

**Why.**

- **Conversations too**: otherwise a restart reads the last conversation again. The alternative, heads only, writes less and exposes less; it is the setting.
- **Not every turn**: a write is paid before any benefit, and a live conversation's tail changes each turn. The write cap (twice the budget a day, 32 GiB at the default; configurable and kept across restarts since 2027-01-02) is under 12 TB a year, against 600 TBW for a 1 TB consumer SSD.
- **No encryption at rest**: a per-user key would cost CPU on every restore and protect only against someone who reads the files without being the user, which the profile's access control and BitLocker cover. Settings says that the files can be turned back into the prompts.
- **Hard disks**: a sequential read would still beat the prefill (4 to 20 s against 23 to 61 s for 20K tokens, computed), but a spin-up takes 5 to 10 s and fragmentation divides the rate. A chosen folder is a user's decision, and the cost model bounds each request: a restore may cost at most half the prefill it replaces, and the read stops at that deadline.
- **Separate caches by default**: a packaged app's profile folder is redirected into its own storage, and a shared default would need a place outside it.

**Evidence** ([design-prefix-cache.md](design-prefix-cache.md#measured-restarts)). Claude Code's first request after a restart, from a SATA SSD: 5.1 s instead of 23.9 s on Qwen3.5-9B, 13.0 s instead of 60.4 s on Qwen4-35B-A3B.

**What would change it.** Users who do not expect conversations on the disk (then heads only by default), or many models or dense ones for whom 16 GiB is too small.

**Two long conversations, a restart (2027-01-02).** Both come back from disk in seconds instead of more than a minute. Qwen4-35B-A3B Q4_K_M, `dllm serve` with the default context, fp16 KV and speculation, the hot-expert preload off, a disk budget and a daily write cap of 7 GiB in a folder of its own, RX 6800, 32 GB of RAM, the folder on a SATA SSD, 1ade5900. Conversations A (82K to 85K tokens) and B (61K to 63K) took turns, 400 to 800 new tokens a turn:

| | A | B |
|---|---|---|
| First token, whole prompt read: first turn; the last prompt without the disk, `--speculative off` and `decode-miss=upload` | 130 s; 91 s | 76 s; 74 s |
| First token of 4 turns in alternation | 3.0 to 8.7 s | 3.1 to 7.4 s |
| Decode in those turns | 29 to 42 tok/s | 33 to 38 tok/s |
| Saved at Ctrl+C | 2.6 GiB in 8.7 s (announced: about 6 s) | 2.0 GiB in 6.1 s (about 7 s) |
| First token after the restart | 6.1 s (2.1 GiB read in 4.6 s) | 4.7 s (1.6 GiB in 3.5 s) |

- The summary asked for at the end took 4.4 s (A) and 12.0 s (B, 727 new tokens) to its first token. Free RAM fell to 0.1 GiB and the commit headroom to 9.3 GiB, without an error.
- **The restore is exact.** One conversation of 56,834 tokens with `decode-miss=upload` and `--speculative off`: the 300 greedy tokens after a restart are those from before the exit, and those of the first read.
- **With speculation and CPU misses, the defaults, the replies before and after the restart differ** (from the 96th character of A and the 355th of B on) and stay coherent. The restart is not the reason: one server that got the same prompt (57K tokens) four times differed from its own first reply in one of three repeats with the defaults, and in all three with `--speculative off` (from the 174th character on at the earliest; af2d5d29). With `decode-miss=upload` as well, every repeat was the same (the run above). So experts computed on the CPU are enough to cause it: they round differently than on the GPU, and which ones run there depends on what the cache holds at that moment. Whether speculation alone also does it was not run.
- A conversation read again in one go also gave another reply than the restored one with both switched off. Its states were computed in other batches than those of the one built turn by turn, which is the likely reason.
- Both runs together wrote 6.7 GiB, deleted afterwards.
- **Until the exit, almost nothing of the two was on disk** (126 MiB, the 2560 tokens they share). A conversation that a request returns to is written in the background only when its copy fits the writer's queue of 1 GiB (`MaxQueuedBytes`); these took 1.8 to 2.4 GiB, the log said `the queue has no room`, and a crash would have lost them (changed since, see below). The unload also wrote 132 MiB for an older parked copy of B that the live one already continued; it skips such a copy since.

**Conversations larger than the writer's queue (2027-01-02).** That they never fit was an accident. 55b18aac gave the write of a conversation that a request returned to (T3) the queue limit of an evicted one (T4), which bounds copies that nothing else counts; before it, T3 had none. The limit is max(1 GiB, a quarter of the RAM budget), 1.45 GiB in the run above, and a larger job is refused by an empty queue too. T3's copy is still in the RAM tier, whose budget counts it, so such a write now reads the entry itself ([how](design-prefix-cache.md#a-copy-larger-than-the-queue)). For two conversations of 80K tokens on the Qwen4 35B (*derived* from the run above: 25 KB a token, 63 MiB an anchor, 600 new tokens a turn; not measured):

| | Before | After |
|---|---|---|
| First return | 0 | 2.4 GiB each, once |
| Each hour, one turn a minute in each | 0 | 2 to 3 GiB, in pieces of 18K to 24K tokens |
| Exit | 4.9 GiB | what is new since the last write |
| The most in a day | | half of the day's cap |
| A crash loses | both, whole | up to 30 s of prefill each (18K to 24K tokens), and what came since the last return |

- **The total is bounded**: the rows of each token once, the anchors on the way, and the recurrent states at the end of each piece (63 MiB, at most one for every 30 s of new prefill); and all of it by half of the day's cap. Turns that add little write nothing. Most of these bytes are the exit's, written earlier.
- A rule of 60 s instead of 30 s was considered. It would halve the number of pieces and the states at their ends, but not the rows, and a crash would lose twice as much.
- Ending the write with its entry instead of moving it to the longer copy was not taken: in the run above an entry lived 5 to 8 s after the return, and a write is due after 10 s.
- A conversation that only stays live or held is still not written before the exit ([open](roadmap.md)).

Tried once with a kill (Qwen4 35B, `--prefix-cache 4G`, `prefix-hold=off`, a request every few seconds, the server killed about 100 s after the last one). Copies were 1.3 and 1.5 GiB, over the limit of 1 GiB:

| | A, replies sent back as they were | B, replies sent back changed |
|---|---|---|
| First prompt, its first token | 39,045 tokens, 92 s | 47,959 tokens, 62 s |
| Written | 1.52 GiB from the entry (T3), in pieces of 533, 329, 557 and 139 MiB: three stopped for a longer copy or a write that a request waited for, and the next went on | 1.70 GiB, not on this path: the budget had no room for both of its copies and evicted the older one (T4), which the request waited 5.5 s for |
| On disk at the kill | 39,785 of 39,853 tokens | 47,955 of 48,848; the later turns were not worth 30 s |
| First token after the restart | 31.5 s: 2.5 s read and 0.6 s upload, the rest mostly for 448 new tokens (16 tok/s, a model just loaded) | 14.7 s: 3.1 s read and 0.5 s upload, 1,154 new tokens (111 tok/s) |

3.3 GiB in all. About 40% of it are copies of the recurrent states, 63 MiB each (*derived* from 23 KB of rows a token). The bytes of hours of turns, in the first table, stay derived.

## KV cache as int8: an option, off by default
**Decision (2026-12-13).** An int8 KV cache (int8 rows, one fp16 scale per cached position and KV head, Hadamard rotation as llama.cpp's PR #21038) was not built then. It was measured with a kernel benchmark and a simulation; neither of its two gates (speed, quality) passes for every family, and where speed passes, quality does not.

**Built as a setting (2027-01-02).** `--kv-type q8` turns it on; `f16` stays the default, since the gates below still fail. The reason is not speed: for a local agent model, the length of the conversation it can hold matters more than the last point of quality, and q8 halves what a token costs in VRAM, RAM and on disk. It is an option rather than a debug key because that trade is the user's. There is no `auto` value yet: it would mean "q8 where the family passed the gate", and none has. The format is the one measured here, one scale per head, rotated; a model whose head size is not a multiple of 64 keeps fp16 and says so. The cost the help names, another top token at fewer than 1 to about 7 of 100 positions, is the range of the runs with the built kernels (0.4% to 7.4% on three models, 256 positions a window, table below). The newer simulated runs gave 1.6-3.9%; the older ones (128 positions, another text) range from 0.8% to 7.8%, and to 10.9% on Qwen4; the Qwen3 and Qwen3.5 MoE models were measured only there, at 6.2-7.8%. The rest of this section is the record of the measurements.

**Speed** (`tools/GpuBench attnq8`, the grouped decode-attention kernel with a `KV_I8` path; f16 time over q8 time on the RX 6800, results within 2.7e-5 of f16 on the same dequantized data):

| Shape (heads, KV heads, head dim) | 1K | 4K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| Qwen3-8B (32, 8, 128), group 4 | 1.03× | 1.50× | 1.68× | 1.69× | 1.70× |
| Qwen3.5-9B (16, 4, 256), group 4 | 1.06× | 1.54× | 1.62× | 1.70× | 1.82× |
| Qwen3-30B-A3B (32, 4, 128), group 8 | 0.85× | 0.92× | 0.94× | 0.96× | 0.94× |
| Qwen3.5-35B-A3B (16, 2, 256), group 8 | 0.98× | 1.00× | 1.02× | 1.04× | 1.01× |
| Qwen4-35B-A3B sparse cells (1K-4K keys) | 0.96× | 1.03× | | | |

Group-4 shapes are bandwidth-bound and q8 reaches the gate (1.5× at 16K and more, not slower at 1K); group-8 shapes, every MoE family here, already run at about 180 M keys/s (about 2.9 TFLOP/s of score and value math) in f16 and gain nothing from fewer bytes: q8 would buy them memory (expert slots) only.

**Quality** (`dllm dev kvq`: the q8 round trip simulated in place at the KV write on the GPU, so f16 and q8 run the same kernels; 128 scored positions per window of the repository's docs, top-1 agreement and mean KL(f16 ‖ q8); a second fp16 load scores 100% and 0 on every model and window, so the numbers are q8's alone; the needle at 10%, 50% and 90% of the longest window):

| Model | Variant | 4K | 16K | 32K | Needle |
|---|---|---|---|---|---|
| Qwen3-8B | K+V rotated | 95.3%, 3.2e-3 | 99.2%, 1.5e-3 | 95.3%, 2.6e-3 | 3/3 at 32K |
| | K+V plain | 93.8%, 4.8e-3 | 95.3%, 2.3e-3 | 95.3%, 4.3e-3 | 3/3 |
| | K only, rotated | 94.5%, 3.1e-3 | 96.1%, 1.9e-3 | 96.9%, 2.8e-3 | 3/3 |
| | V only, rotated | 95.3%, 2.8e-3 | 96.9%, 1.4e-3 | 96.9%, 2.2e-3 | 3/3 |
| Qwen3.5-9B | K+V rotated | 97.7%, 6.7e-3 | 92.2%, 1.8e-3 | 95.3%, 4.6e-3 | 3/3 at 32K |
| Qwen3-30B-A3B | K+V rotated | 92.2%, 1.3e-2 | 93.8%, 6.6e-3 | | 3/3 at 16K |
| Qwen3.5-35B-A3B | K+V rotated | 93.0%, 3.9e-3 | 93.8%, 8.3e-4 | | 3/3 at 16K |
| Qwen4-35B-A3B | K+V rotated | 89.1%, 1.4e-2 | 89.8%, 1.2e-3 | | 3/3 at 16K |

On Qwen3-0.6B (64 positions) rotation lowered the KL about tenfold (2K: 4.9e-3 rotated, 5.0e-2 plain); on Qwen3-8B less than twofold. The quality gate (top-1 98-100% and mean KL 2-8e-3, this engine against llama.cpp on the parity prompts) passes on KL for the 8B, the 9B and the 35B at 16K and longer, and on top-1 nowhere: about one position in 20 picks a different top token, one in 10 on Qwen4. Errors of K alone and of V alone are each about the size of both together, so neither half can stay f16 for most of the gain. The needle is found everywhere, and the MTP acceptance was not measured.

**Why not build it anyway for the 8B and the 9B.** They are the only families where q8 is faster, and the ones whose KV the hybrids already make small (the 9B keeps 32 KiB a token): on 16 GB both reach their goal (40,960 and 65,536) with fill-time costs only, so q8 would change their plans only on cards of 8 GB and less, at the quality above.

**A scale per 32 values is no better (2027-01-02).** One fp16 scale per 32 values (8.5 bits a value, `-b32`) against one per head, both rotated, 256 scored positions per window, on the RX 6800. Flips are the positions of both windows (512) whose top token differs from fp16's; the KL is the mean of the two windows' means:

| Model | Variant | 4K | 16K | Flips | KL |
|---|---|---|---|---|---|
| Qwen3-8B | K+V, per head | 97.7%, 2.4e-3 | 98.4%, 1.4e-3 | 10 | 1.9e-3 |
| | K+V, per 32 | 95.7%, 2.2e-3 | 98.0%, 1.4e-3 | 16 | 1.8e-3 |
| | V only, per 32 | 97.7%, 2.2e-3 | 97.7%, 1.4e-3 | 12 | 1.8e-3 |
| Qwen3.5-9B | K+V, per head | 96.1%, 4.3e-3 | 97.3%, 1.1e-2 | 17 | 7.6e-3 |
| | K+V, per 32 | 95.7%, 4.1e-3 | 97.7%, 1.3e-2 | 17 | 8.7e-3 |
| Qwen4-35B-A3B | K+V, per head | 96.5%, 1.3e-2 | 98.0%, 7.9e-3 | 14 | 1.1e-2 |
| | K+V, per 32 | 96.1%, 1.3e-2 | 95.7%, 1.1e-2 | 21 | 1.2e-2 |

The rule, set before the run: per 32 wins a model with at most 0.6 times the flips and 0.6 times the KL of per head, and is taken if it wins two of the three and has more flips on none. It won none and had more flips on two, so **the format is one scale per head**. It needed at most 6, 10 and 8 flips on the three models and had 16, 17 and 21. In all it had 54 against 41, too few to call it worse. A few positions carry the 16K KL means (medians 1e-5 to 3e-4). fp16 loaded twice on Qwen4 agrees 100% at KL 0. Commands: `dllm dev kvq -m <model> --at 4K,16K --variants kv-rot,kv-rot-b32 --prefix-cache-disk off` (on the 8B also `v-rot-b32`, on Qwen4 a second run with `off`). Not run: 32K, the needle, and K alone per 32 (`k-rot-b32`). The per-head rows cannot be compared with the older table above: the test text, this repository's docs, has changed since.

**Speed on the CPU (2027-01-02).** Ryzen 7 5700X, `--device cpu`, prefix caches and speculation off; tok/s, medians of 3 runs an arm that alternate with the others, after a discarded one. "Before" is b5881033, from before the KV work of that day; "fp16" and "q8" are 4a893572:

| Model | Case | Before (fp16) | fp16 | q8 | q8 over fp16 |
|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | prefill to 1K | 200.4 | 210.3 | 293.1 | +39% |
| | decode at 1K | 34.3 | 32.1 (repeat: 35.1) | 39.7 | +24% (to the repeat: +13%) |
| | prefill to 4K | 74.5 | 73.3 | 148.3 | +102% |
| | decode at 4K | 19.9 | 19.9 | 27.3 | +38% |
| Qwen3-8B Q4_K_M | prefill of 483 tokens | 31.3 | 31.5 | 33.5 | +6% |
| | decode of 64 tokens after them | 6.31 | 6.29 | 6.36 | +1% |

- q8 was faster in every case, with ranges that do not overlap fp16's.
- fp16 is not slower than before by more than 3% in any confirmed case. The lower decode at 1K in the table was not confirmed by the repeat (6 runs an arm, reverse order, fp16 only): 35.1 tok/s before and after. q8 was not in the repeat, so its gain there is nearer 13% than 24%.
- The 8B wrote the same text with fp16 on both builds.
- Limits: two dense models, no MoE or hybrid one, and the 8B only at a short context, where the KV is a small part of what a token reads. The large gains are the 0.6B's.

**Speed on the GPU (2027-01-02).** RX 6800, 4a893572, no other lane running; medians of 3 runs that alternate with the other arm after a discarded one (Qwen3-0.6B: means of 2). `dllm dev ctxbench --text docs -c 33792 --points 2K,16K,32K --decode 64 --speculative off --prefix-cache-disk off`, tok/s, fp16 → q8:

| Model | Decode at 2K | 16K | 32K | Prefill to 2K | 2K-16K | 16K-32K |
|---|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 242 → 276 | 78.1 → 119 | 49.4 → 83.4 | 7264 → 6733 | 2526 → 2266 | 1052 → 944 |
| Qwen3.5-9B Q4_K_M | 68.4 → 67.8 | 63.9 → 66.1 | 59.9 → 63.7 | 1159 → 1158 | 978 → 971 | 704 → 696 |
| Qwen4-35B-A3B Q4_K_M | 43.3 → 43.5 | 48.5 → 47.7 | 51.1 → 52.9 | 763 → 758 | 1618 → 1608 | 1726 → 1709 |

- Decode gains with the length of the conversation, and most where attention is most of a token; the largest loss is 1.6% (the 35B at 16K, where the runs of the two overlap). The 35B's rates also move with its expert cache: its hit rate was the same at 16K and 2 points higher with q8 at 32K.
- Prefill loses 7-10% on the 0.6B, whose prefill is mostly attention, and at most 1.1% on the other two.
- The kernels, one decoded token over cold KV (`GpuBench attnq8`, rotations included; fp16 time over q8 time):

| Shape (heads, KV heads, head dim) | 1K | 8K | 32K | 64K |
|---|---|---|---|---|
| Qwen3-8B (32, 8, 128), group 4 | 0.84× | 1.40× | 1.59× | 1.60× |
| Qwen3.5-9B (16, 4, 256), group 4 | 0.84× | 1.43× | 1.64× | 1.80× |
| Qwen3-30B-A3B (32, 4, 128), group 8 | 0.72× | 0.80× | 0.84× | 0.84× |
| Qwen4-35B-A3B dense (16, 2, 256), group 8 | 0.79× | 0.96× | 1.02× | 1.05× |
| Muse Glimmer (32, 2, 128), group 16 | 0.63× | 0.71× | 0.68× | 0.67× |

- Storing a token's rows and the rotations add 7.5 us a layer at head dim 128 and 10.2 at 256 (`kvpack`). So q8 costs decode speed on Qwen3-30B-A3B and Muse Glimmer by their kernels; neither was run as a whole model. The per-head kernel (groups of 2, such as Qwen3-0.6B) takes about half the time.
- Prefill, 512 rows (`attntile`, `attntileq8`): the tiled kernel keeps 86-90% of its fp16 rate at head dim 128 and 94-98% at 256, at 8K and 32K keys. The kernels for what is not tiled, q8 rate over fp16 rate at 8K / 32K: per head 2.39 / 2.40 (Qwen3-0.6B), grouped 1.15 / 1.17 (Qwen3-8B), 1.11 / 1.12 (Qwen3.5-9B), 0.68 / 0.72 (Qwen3-30B-A3B), 0.92 / 0.93 (Qwen4-35B-A3B).
- fp16 is not slower than before the kernels learned q8: `attndecode` on the build before the change to `attn_group.hlsl` (08c5d0f8) and on this one, alternated 3 times, differs by 0.3% at most over three shapes at 1K, 8K and 32K keys.

**The plan prices q8 (2027-01-02).** Decode: the stored bytes on the CPU, and on the GPU a share of fp16's time a key from the table above (`PlacementSolver.Q8KeyCost`: 0.6 and 0.54 for groups of 4, 1.2 and 0.94 for 8 at head dim 128 and 256, 1.5 for 16, 0.5 per head), beside the four extra kernels a layer. Prefill: a rate against fp16's (`PrefillConstants.Q8AttentionRate`). Against the runs above at 32K: 80.4 tok/s estimated and 83.4 measured on the 0.6B, 63.3 and 63.7 on the 9B. Not measured and taken from the nearest kernel: Qwen4's sparse attention in batches, and the grouped kernel with groups of 16 in prefill (Muse Glimmer). fp16 plans did not change.

**What q8 saves, and where it goes.** It halves the KV rows (58 of 112 KiB a token on Qwen3-0.6B), not the fixed states of the hybrids, nor Qwen4's indexer keys: at 16K Qwen3.5-9B goes from 0.89 to 0.65 GiB and Qwen4-35B-A3B from 0.85 to 0.70, at 128K the latter from 3.38 to 2.15. At short contexts the planner spends the gain on a larger prefill batch, not on experts: Qwen4-35B-A3B at 16K takes batches of 2048 instead of 1024, whose scratch (1047 against 624 MiB) leaves 3053 expert slots against fp16's 3189. At 64K and 128K it gets more expert memory than with fp16 (9323 against 9223 MiB, and 9158 against 8993). That is the planner's usual trade, and it stays.

**The needle at 64K (2027-01-02).** Three codes at 10%, 50% and 90% of one prompt of the docs, asked for in three turns, greedy and without thinking (`LongContextTests.EachKvTypeFindsTheNeedles`, RX 6800, disk cache off). Each came back exactly:

| Model | Prompt | fp16 | q8 |
|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M | 65,041 tokens | 3/3 | 3/3 |
| Qwen3.5-9B Q4_K_M | 65,030 tokens | 3/3 | 3/3 |

With the model file in the page cache the 35B read the prompt in 45 s with either type. Two other q8 runs took 63 s (the second load in one process) and 98 s (after the 9B's runs); a cold file cache is the likely reason, not checked. The test shows that q8 keeps a fact in reach, not that it answers as well as fp16.

**Quality with the built kernels (2027-01-02).** `dllm dev kvq --at 4K,16K --variants type:q8`, 256 scored positions per window, top-1 agreement with fp16 and mean KL:

| Model | 4K | 16K |
|---|---|---|
| Qwen3-0.6B Q8_0 | 97.7%, 3.8e-3 | 99.6%, 1.3e-3 |
| Qwen3.5-9B Q4_K_M | 96.5%, 3.9e-3 | 97.3%, 3.2e-3 |
| Qwen4-35B-A3B Q4_K_M | 92.6%, 1.6e-2 | 96.1%, 1.2e-2 |

**Agent tasks (2027-01-02).** In a small sample, models do agent work with q8 no worse than with fp16, and every tool call was well-formed (JSON arguments, a known tool, its parameters with the right types). 12 tasks with automatic checks ran through `dllm serve` (RX 6800, d0d616ff, `--context 98304 --prefix-cache-disk off --hot-experts off`, reasoning off) with six file tools over a temporary folder. In eight of them 35K to 66K tokens of this repository's documents or code come before the question; the other four are short prompts that grow over many turns. A pair is one task with one seed (greedy or sampled), run under both types:

| Model | Pairs | Solved, fp16 → q8 | Malformed calls | Turns | The same calls |
|---|---|---|---|---|---|
| Qwen3.5-9B Q4_K_M | 28 | 14 → 17 | 0 of 215 → 0 of 166 | 242 → 194 | 7 pairs |
| Qwen4-35B-A3B Q4_K_M, `--speculative off` | 24 | 21 → 21 | 0 of 137 → 0 of 168 | 132 → 158 | 10 pairs |

- Only q8 solved three pairs of the 9B (two that read a table at 66K tokens, one file edit) and one of the 35B (a table to CSV); only fp16 solved one of the 35B (a search through logs, where q8 searched on until the limit of 30 turns; the 9B did so once with fp16, in a task that looks up facts). So few differences say nothing about which is better.
- Well-formed calls that failed, such as a file that does not exist: 9 with fp16 and 10 with q8 on the 9B, none on the 35B.
- The 9B fails three of the tasks with every seed and either type, so those cannot tell the types apart.
- Not run: fp16 against itself, which would show how much two runs differ anyway; thinking; other models; and, because of a time limit, 8 more pairs of the 9B's short tasks. Speed was not measured, since CPU work ran beside the 35B.

**Draft acceptance (2027-01-02).** The same with q8 as with fp16 on Qwen4-35B-A3B Q4_K_M, which passes this part of the gate (2 points). Four greedy replies of 1200 tokens, a draft at every step (`dllm run --speculative on --context 40960 --temperature 0 --reasoning-effort off`, draft head on the GPU, RX 6800, af2d5d29):

| Prompt | fp16 | q8 |
|---|---|---|
| A tutorial with code (61 tokens) | 557 of 644 (86.5%) | 565 of 635 (89.0%) |
| An essay (52 tokens) | 477 of 724 (65.9%) | 458 of 742 (61.7%) |
| Explain code (22,924 tokens) | 569 of 632 (90.0%) | 568 of 632 (89.9%) |
| Summarize a document (35,417 tokens) | 566 of 634 (89.3%) | 575 of 625 (92.0%) |
| All | 2169 of 2634 (82.3%) | 2166 of 2634 (82.2%) |

One prompt moves by up to 4 points, in both directions, since the two texts part. The chance error of the difference of the totals is about 1 point (one standard error), so a real loss of 2 points is unlikely but not excluded. Not measured for Qwen3.5-9B: the file used here has no draft head, and its agent tasks above ran without speculation too.

**Still open in the quality gate.** The top-1 agreement failed (above), and a few dozen tasks do not outweigh that, so there is no `auto` that picks q8 for a family, and `f16` stays the default.

**The simulation stays (2026-12-22).** `kv-sim` (the q8 round trip at the KV write), `dllm dev kvq` and `GpuBench attnq8` are kept while q8 KV is on the [roadmap](roadmap.md#long-context-and-sessions). Since the format is built, `kv-sim` is needed only for formats without kernels (K or V alone, a scale per 32 values); the gate runs on `type:q8`. Since 2027-01-02 `attn_group.hlsl` reads q8 rows itself: `attnq8` times the engine's kernels, rotations included, and the draft kernel the table above was measured with (`attn_group_q8.hlsl`, scales in buffers of their own, no rotation) is gone. If q8 KV is dropped, they go, and the tables above stay as its record.

**The design.** As measured, and as built except for the policy and 4 bits:
- **Format.** A K or V row is `n_kv_head × head_dim` int8 values and one fp16 scale per KV head: 8.1 bits a value at head dim 128. `score = scale_k × dot(q, k_i8)` costs one multiply per key and head, and the V scale folds into the probability, so dequantizing is almost free in the inner loop. GGML's `q8_0` blocks cost a multiply per 32 values, which is why they were not the first choice.
- **Rotation.** An orthonormal Walsh-Hadamard transform over the head dimension on Q and K, and on V before the write and once on the attention output. The scores do not change, and a rotated row has no outlier dimensions, which is what lets one scale serve a head. llama.cpp does the same for quantized types when the head dimension divides by 64: K over the largest power of two that divides the head, V over blocks of 64 (`llama-kv-cache.cpp`, d6affb538).
- **Quantize at the write, attend from the cache**, a batch's own rows included. Then the result does not depend on how the prompt was split into batches as long as the same kernel runs them (two kernels differ by about 1e-6, which now and then moves an int8 a step: synthetic Muse Glimmer, whose layers multiply any difference, 4e-3 in the logits tiled against per head, 8e-5 from fp16 rows; RX 6800, 2027-01-02), a speculative verify row sees what a plain step would, and a restored conversation resumes bit for bit.
- **One type per session**, the same for every layer and device and for the MTP head: the layer rebuild and the prefix cache move rows between CPU and GPU layers, and a conversion there would break the bit-exact resume. Saved states already carry the row format (`SnapshotIdentity.KvFormat`), so q8 states file beside the fp16 ones.
- **What stays fp16 or fp32.** Qwen4's QSA indexer keys and pooled keys (they make a discrete choice, and are 3 of the 23 KiB a token) and the DeltaNet states.
- **Kernels** (built 2027-01-02). `KFMT` / `VFMT` variants of `attn.hlsl` and `attn_group.hlsl`, dense, windowed and sparse, and of `attn_tile.hlsl`; `kv_pack.hlsl` (transform, per-head maximum, int8) after the prologue that writes K and V, and `fwht.hlsl` for the queries and the output; the same rows in the CPU attention's AVX2 loop. DirectML attention, which takes fp16 tensors, never reads them. `IModelArchitecture.DecodeAttentionBytes` and the session's bytes must take the type.
- **A tile shape that is wrong at 32 lanes** (RX 6800, 2027-01-02). `attn_tile.hlsl` over q8 K beside fp16 V, at head dim 256 with half the tokens per tile (TK 16, SK 8, DS 4): every output is wrong at 32 lanes, by 0.16 to 0.23 with fp32 scores and by about 3e-5 with dot2, the same on each run and for GQA groups of 1, 2, 4, 8 and 16. At 64 lanes the same source is right (5e-7), and so it is on WARP. The kernel has no wave intrinsics, and reading it showed no race and no address that only this variant reaches, so a driver miscompile is the likely cause; the machine code was not looked at. At that shape (group 8) the other formats are right at both sizes, and so are all 640 variants of q8 rows a load or calibration may pick (head dims 64, 128 and 256, groups of 1, 2, 4, 8 and 16, with and without a window, 32 and 64 lanes; 5.8e-7 at most) and the 320 of fp16 rows at 32 lanes. Hence two rules: rows of two codings are never tiled (no option asks for them), and a load with q8 rows runs only variants checked on its adapter and driver ([design](design.md#kernel-paths), `KvRowCheck`).
- **Quality gate**, per family, fp16 against q8 at 4K, 16K and 32K keys: top-1 and mean KL no worse than this engine against llama.cpp, the needle tests, the MTP acceptance within 2 points, and three recorded agent tasks that give valid tool calls.
- **Policy** (proposed in 2026; since 2027-01-02 it is the option `--kv-type`, see the top of this section): `auto:N` takes q8 where the family passed the gate and it avoids an up-front cost, reaches a larger context or raises the full-context estimate by 10% or more; plain `auto` stays on fp16. `dllm plan` names the type.
- **What it would buy** (derived from fp16 plans, not measured): on 8 GB, Qwen3-8B keeps all 36 layers at 40,960 (about 48 tok/s full, where fp16 at 32K has 33 layers and 16.8 tok/s); on 6 GB, Qwen3.5-9B may keep every layer at 32K. On 16 GB nothing changes place: Qwen3-8B's KV at 40,960 goes from 5760 to 2925 MiB, and the MoE models gain expert slots (Qwen3-30B-A3B 518 at 32K, Qwen3.5-35B-A3B 695 and Qwen4-35B-A3B 428 at 128K). A parked or stored conversation halves as well (Claude Code's prefix on Qwen3-8B 2.81 → 1.43 GiB).
- **4 bits**: only V (`K q8, V q4`, 38% of fp16), since a score error passes through the softmax while a V error is averaged; behind the same gate and never chosen by itself.

`dllm dev kvq` reads this repository's docs, which have changed since: compare variants within one run, not with the table.

**What would change it.** Users on 8 GB cards asking for Qwen3-8B at 32K; or a gate on agent tasks rather than top-1, which a 5% flip rate may not move.

## Attention in the decode estimate
**Decision (2026-12-10).** The decode estimate adds what a token's attention reads (`PlacementSolver.DecodeAttentionBytes`: every cached key in a full-attention layer, none in a DeltaNet layer, at most 2051 selected rows plus the pooled indexer keys in a QSA layer) at the calibrated VRAM bandwidth, or the CPU bandwidth for CPU layers. Plans are estimated half full; `dllm plan` also prints empty and full.

**Why.** Without it the estimate of Qwen3-8B was 75.0 tok/s at every context from 4K to 40K while it measured 67 → 45 tok/s from 1K to 8K, so `--context auto` could not see what context costs.

**Evidence** (RX 6800, 2026-12-10). The grouped decode kernel streams K/V at about the matvec rate: fitted against the ctxbench matrix below, Qwen3-8B reads its KV at 445 GB/s against 405 GB/s calibrated for the matvecs, so no separate coefficient is calibrated. Estimate (`dllm plan -c 32768`) against measured, tok/s:

| Model | Estimate at 0 / 16K / 32K keys | Measured at 1K / 16K / 32K |
|---|---|---|
| Qwen3-8B | 75.0 / 51.8 / 39.6 | 75.2 / 53.0 / 42.0 |
| Qwen3-30B-A3B | 56.7 / 46.3 / 39.1 | 58.6 (4K) / 58.6 / 44.4 |
| Qwen3.5-35B-A3B | 60.1 / 57.2 / 54.6 | 50.8 / 53.4 / 46.3 |
| Qwen4-35B-A3B | 42.9 / 42.6 / 42.6 | 40.2 / 47.3 / 39.5 |

The dense model is within 2-6% at every point, a little low. The MoE models scatter by the expert hit rate of the text at each point (the Qwen3.5 gap was its expert model, refitted below).

**The matrix** (`dllm dev ctxbench --text docs`: one session filled with this repository's docs, 217K tokens, prefilled to each point, 64-128 greedy tokens decoded there). Decode tok/s, before / after the grouped decode attention:

| Model | 1K | 4K | 8K | 16K | 32K | 64K |
|---|---|---|---|---|---|---|
| Qwen3-8B (36 KV layers) | 70.2 / 75.2 | 57.6 / 70.8 | 46.9 / 64.8 | 33.8 / 53.0 | 21.5 / 42.0 | - |
| Qwen3-30B-A3B (48 KV layers) | - | 46.6 / 58.6 | 39.6 / 57.0 | 29.5 / 58.6 | 18.6 / 44.4 | - |
| Qwen3.5-35B-A3B (10 KV layers) | 50.0 / 50.8 | 49.7 / 53.2 | 45.0 / 50.6 | 43.4 / 53.4 | 34.0 / 46.3 | 25.8 / 41.5 |
| Qwen4-35B-A3B (10 QSA layers) | 39.7 / 40.2 | 42.8 / 45.5 | 40.1 / 43.5 | 44.8 / 47.3 | 37.4 / 39.5 | 39.0 / 38.9 |

Average prefill from 0 to 32K after the change: Qwen3-8B 219, Qwen3-30B-A3B 224 (before 59, own kernel), Qwen3.5-35B-A3B 314, Qwen4-35B-A3B 381 tok/s. The GPU was shared at times; one 30B pair was thrown out, and its figures are two alternated pairs that agreed within 4%. The first point of a MoE model after loading reads experts from the SSD (Qwen3-30B 1K prefill 39 tok/s cold, 288 warm).

**What would change it.** A GPU whose decode attention does not stream at the matvec rate (then a coefficient per adapter), or quantized KV.

## Decode attention reads each K/V row once per GQA group
**Decision (2026-12-10).** `attn_group.hlsl` runs every attention whose shape it covers (head dim 128 or 256, 4 or 8 query heads per KV head: every test model but Qwen3-0.6B), staging each K/V row once for the whole GQA group. The per-head kernel stays only for the other shapes; there is no debug key.

**Why.** The per-head kernel read each row once per query head: at 8K Qwen3-8B read 1.15 GiB of KV per token in 8.7 ms (130 GB/s), at the card's bandwidth once the 4 repeats are counted.

**Evidence** (RX 6800, 2026-12-10). Kernel with cold KV, Qwen3-8B shape, ms per layer per token, per head / grouped: 0.040 / 0.018 at 1K, 0.248 / 0.094 at 8K, 0.942 / 0.326 at 32K; 340-410 GB/s from 16K on for all three shapes. Model decode: Qwen3-8B +95% at 32K, Qwen3-30B-A3B +139% at 32K, Qwen3.5-35B-A3B +61% at 64K (matrix above), no regression at 1K. Outputs agree with the per-head kernel to fp32 rounding (relative error under 1e-5 up to 64K keys, `KernelGpuTests.GroupedAttentionMatchesPerHead`). Its effect on DirectML prefill attention is under [DirectML prefill attention](#directml-prefill-attention-only-where-the-attn-prefill-kernel-path-times-it-faster).

**What would change it.** A model that matters with GQA groups of 2 (Qwen3-0.6B): that needs a variant of the kernel. For prefill the tiled kernel covers groups of 2 since 2026-12-21 ([Tiled prefill attention](#tiled-prefill-attention)); decode of those shapes still runs the per-head kernel.

## Host copy of the experts: the mmap while it fits, else the RAM arena
**Decision (2026-12-10).** Routed experts are read through the GGUF's mmap while they fit comfortably in free RAM, else from an explicit RAM arena filled by unbuffered reads ([design](design.md#storage-tiers)). The SSD prefetch is on only for a disk measured at 2 GB/s or more of random reads.

**Why.** The arena starts cold and reads 13 GB at 0.5 GB/s before a default run is warm, while the page cache usually holds the file. When RAM is short the mmap thrashes: a CPU expert call costs 290-370 us from either source while the pages are mapped, and 3-5x that through the mmap once something evicted them.

**Evidence** (Qwen3-30B-A3B Q4_K_M, 903-token prompt unless noted, SATA SSD at 562 MB/s, shared machine, +-15%; hog N is `hog-vram=N`):

| Setup | Prefill | Decode | SSD MiB/token |
|---|---|---|---|
| mmap, page cache warm | 209-240 | 54-61 | - |
| mmap, its pages evicted | 43-90 | 44-53 | (faults) |
| arena, cold | 23 | 20 | 3.6 |
| hog 12G, 4 GiB arena, 128-token prompt | 5.6 | 1.61 | 268 |
| hog 12G, 8 GiB arena, 128-token prompt | 5.6 | 5.05 | 65 |

With a small arena decode runs at 60-80% of what the SSD's rate allows. The prefetch loses there although 88-90% of its predictions are used, because demand reads already saturate the disk: 1.50 against 1.61 tok/s at 4 GiB, 4.76 against 5.05 at 8 GiB.

**What would change it.** A report from an NVMe drive ([roadmap](roadmap.md#performance)).

## CPU decode is bound by DRAM bandwidth
**Finding (2026-12-10).** On the Ryzen 7 5700X with two channels of DDR4-2667 (`tools/CpuBench`), streaming reads reach 35.8 GB/s with 4 threads, 34.2 with 8 and 32.6 with 16. With the pages mapped, one Qwen3-30B-A3B layer's 8 experts (22.9 MB) take 0.71 ms, against 0.65 ms at that bandwidth: the dot kernels are not the bottleneck. So the CPU work went into idle time instead (the expert warmer pulls the next layer's predicted experts into the caches while the GPU runs, +10% decode with the experts on the CPU) and not into faster one-token kernels.

**What would change it.** Faster memory or a CPU with fewer cores per channel, where the kernels could become the bound.

## MoE prefill cache: scan-resistant LRU, uploads overlapped with the GEMMs
**Decision (2026-12-12).** A prefill layer submits its GEMMs in passes while the CPU still copies the later experts ([design](design.md#moe-expert-cache)), and prefill inserts go to the LRU end after their batch.

**Evidence.** The first passes (every 16 experts) gave Qwen3-30B-A3B +24% on the bench prompt, Qwen3.5-35B-A3B +8% and Qwen4-35B-A3B +9%, bit for bit the same output. Plain LRU hits 0% on cyclic prefill sweeps, the scan-resistant one 27-75%.

**Rejected.** Frequency admission for prefill inserts, simulated on a 32K trace at 2400 slots: hit rate 0.317 against 0.363 (a static oracle 0.417). Prefill batches of 256 instead of 512: 195 against 261 tok/s.

## Expert hit rate per family, misses clustered by layer
**Decision (2026-12-11).** The VRAM expert-cache hit-rate curve is fitted per family (`IModelArchitecture.ExpertHitCurve`), and the share of MoE layers that take the CPU expert path is `1 − hit^(0.6 k)`, not `1 − hit^k`. Qwen4 adds 55 µs per n-gram row read from the mmap (not calibrated) and 75 µs per CPU-path layer. Formulas: [design.md](design.md#planner-and-calibration).

**Why.** ctxbench prints the estimate at the measured hit rate and the share of layers that ran a CPU expert, which splits an error into the curve and the rest. Both were off: the one curve fitted on Qwen3-30B-A3B put Qwen3.5-35B-A3B's default at 98% hits against 91-94% measured, and at the measured hit rate the estimate was 7.5% too slow everywhere, because a token off the cached distribution misses several experts of the same layer.

**Evidence** (slot sweeps of 900-4500 slots, 1K-8K points of the docs, warm, RX 6800, 2026-12-11). Layers on the CPU path: Qwen3.5 34% at 91% hits (independent misses would give 53%), Qwen3-30B 54% at 85% (73%), Qwen4 47% at 88% (64%). At the measured hit rate the estimate is within 1.6% (mean of 20 Qwen3-30B and Qwen3.5 points, 54-99% hits); Qwen4 went from 8-10% fast to within 5%. Mean error over the sweeps at the estimated hit rate: 6.0% for Qwen3-30B and Qwen3.5 (before 15.3%), 9.6% for Qwen4. Qwen3.5-35B-A3B's default plan went from 13-16% high to within 2% at 1K, 8K and 32K. The remaining outliers are points whose text routes off the cache (Qwen4 at 1K: 82% hits against 86-91% elsewhere), where a point of hits is 2-3% of decode.

**What would change it.** The curves come from one model per family, one text and one machine; another corpus, card or expert count needs its own sweep.

## Decode route sync: measured, not the bottleneck
**Decision (2026-12-22).** Cache-mode decode keeps reading each MoE layer's routing back and waiting for it, so the CPU can add the misses before the next layer. The spike planned before any sync-free design measured the bound with `--debug decode-bound`:
- `nosync` reads every routed expert from cache slots as if all were cached (one cache page per layer, the same reads per token, wrong output), with no readback.
- `hit` does the same but still reads the routing back and waits for it.

Removing the waits alone would gain 8-15%, at or under the +15% the plan set to go on, and the misses cost more. The item is closed. The roadmap points at the misses instead; they were taken up the same day ([Decode expert misses](#decode-expert-misses-the-uploads-cost-most-lru-stays), then [admission](#decode-uploads-by-admission-after-the-cpu-compute) and [decode copies on the copy queue](#decode-copies-on-the-copy-queue)), and the wait is the open part ([roadmap](roadmap.md#performance)).

**Why.** A sync-free design (recording layer L+1 before reading L's route and redoing it on a miss) removes only the waits: the misses must still be computed somewhere. The two keys split the step:
- From normal decode to `hit`: the misses.
- From `hit` to `nosync`: the waits.

The tail of the step times comes from the misses too. Both all-hit runs are flat (p90 within 0.2-0.6 ms of the median), while normal decode varies with the misses of the step.

**Evidence** (`dllm run`, bench chat prompt, 256 greedy tokens, `--speculative off --hot-experts off`, second of two runs per arm, steps 128-255; RX 6800, 2026-12-22; ms per step: mean, with p90 and max for the normal run):

| Model | normal (p90 / max) | `hit` | `nosync` | misses | waits | waits removed |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 10.70 (11.98 / 14.85) | 9.58 | 8.18 | 1.12 | 1.40 | +15.0% |
| Qwen3.5-35B-A3B | 13.90 (16.33 / 21.26) | 10.71 | 9.60 | 3.19 | 1.11 | +8.7% |
| Qwen4-35B-A3B | 17.77 (20.44 / 30.07) | 12.51 | 11.06 | 5.26 | 1.45 | +8.9% |

- "Waits removed" is the normal step against itself less the waits.
- Decode hits were 98.5% on Qwen3-30B-A3B and 90.8% on Qwen4 (`profile=cpu`, whose timing slows decode about 2.6 times). In its shares, CPU experts took 62-68% of the decode time and route waits 22-24%; the waits include the GPU work they wait for.
- Over all 256 steps, normal decode of Qwen4 had p99 31.5 ms and max 36.3 against p50 18.5. The cold first steps dominate that tail, and there are no spikes at a readback.

**What would change it.** A cache that holds nearly every expert, where the waits are most of what is left (Qwen3-30B-A3B is closest: 1.40 ms of waits against 1.12 of misses); a GPU fast enough that 1.1-1.5 ms per step is a larger share; a model with more MoE layers per token.

## Decode expert misses: the uploads cost most, LRU stays
**Decision (2026-12-22).** The next change to Cache-mode decode is admission of its background uploads: upload a miss only when its decayed use count beats its victim's, and otherwise compute it on the CPU and leave the cache alone. LRU eviction stays. Uploading a layer ahead, other eviction policies and skipping low-weight misses are dropped. The measurements came from routing traces (`--debug route-trace`) replayed by `dllm dev expert-sim` and from the keys `decode-uploads-stop` and `decode-bound=hit-nowait`.

**Why.** A background upload costs more decode time than the CPU miss it saves, and today every CPU-path layer starts one:
- In steady state the uploads are 58-65% of the miss cost.
- Qwen4-35B-A3B uploads 12 experts a step at 95% hits and replaces more than its 3,255 slots in 256 tokens.
- An upload pays for itself only if the expert is hit about twice before it is evicted.

Admission keeps the hits within 0.6 points and cuts the uploads by up to half (8-50%). No online eviction policy beats LRU by more than a point anywhere: ClassLRU, ds4's hotness and LRU without prefill promotion move decode hits by -2.1 to +1.0 points. Belady's bound lies 1.5-10 points above LRU, but only an oracle reaches it.

The two other hypotheses fail or matter little:
- Prefill hits do not break the decode order. Not promoting them changes decode hits after 16K by -0.1 to +0.5 points. Policies that count prompt uses beat the ones that ignore them, so a prompt's experts predict its decode.
- The route wait is mostly the readback and the split submissions, not idle GPU time. Recording ahead (D1) could gain 0.1-0.8 ms a step at most. (2026-12-23: of the two it is mostly the readback, [Predication](#predication-cannot-pay-for-the-decode-route-wait).)

**Evidence** (RX 6800, 2026-12-22; traces in `D:\traces`, not in the repository).

Fidelity. `expert-sim --uploads recorded` reproduced the engine's decisions in every layer batch of all 7 traces (6,040 to 12,672 a trace). Each trace's hits equal the engine's statistics. With uploads modeled (committed one MoE layer later, as the engine does), decode hits match the trace within 0.01 points on all 7, with 99.9-100% of the decisions the same. With uploads stopped after 128 steps, the model also matched the engine's measured hits: 98.23, 91.98 and 90.30% against 98.23, 91.98 and 90.32%.

Miss cost (bench chat prompt, 256 tokens, `--speculative off --hot-experts off`; steps 128-255 timed as decodeSeconds(256) - decodeSeconds(128), 2-3 alternating runs per arm; uploads and misses per step from the trace over the same steps). The `hit` arm is the all-hit floor. Per-miss and per-upload costs are solved from the stop arm, then from the plain arm:

| Model | plain ms | uploads stopped at 128 | `hit` | uploads / step | misses / step, plain → stopped | ms / miss | ms / upload | uploads' share of the miss cost |
|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 10.98 | 10.54 | 9.81 | 1.12 | 1.2 → 2.1 | 0.35 | 0.66 | 64% (small, noisy) |
| Qwen3.5-35B-A3B | 14.24 | 13.46 | 11.13 | 7.80 | 9.6 → 20.8 | 0.11 | 0.26 | 65% |
| Qwen4-35B-A3B | 18.75 | 16.53 | 12.95 | 12.06 | 15.6 → 22.9 | 0.16 | 0.28 | 58% |

Stopping the uploads made steps 128-255 faster on every model, even with 1.4-2.2 times the misses: by 0.44, 0.78 and 2.22 ms. Over the whole reply, every CPU-path layer starts exactly one upload (Qwen4 15.5 a step, Qwen3.5 10.2, Qwen3-30B 3.0). Speculative verify steps start 1.5 per CPU-path layer.

Route wait (`decode-bound`, whole replies of 256 steps, median of 3, ms per step):

| Model | `hit` | `hit-nowait` | `nosync` | idle wait per MoE layer | readback and submission per MoE layer |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 9.81 | 9.74 | 8.37 | 1.5 µs | 28.6 µs |
| Qwen3.5-35B-A3B | 11.13 | 10.91 | 9.78 | 5.6 µs | 28.4 µs |
| Qwen4-35B-A3B | 12.95 | 12.18 | 11.31 | 19 µs | 22 µs |

Policies (whole decode of each trace; decode hits and background uploads per step; "est." is the change of the step from lru to lru+admit at the ms per miss and per upload above):

| Trace | lru | lru-np | crf:128:0.25 | hot:32 | lru+admit | belady | est. lru+admit |
|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B bench | 98.34% / 3.0 | 98.34% | 98.01% | 98.01% | 98.34% / 3.0 | 99.82% | 0 |
| Qwen3-30B-A3B 16K | 93.39% / 11.6 | 93.30% | 93.97% | 93.92% | 93.48% / 8.0 | 98.75% | -1.6 to -2.5 ms (+7-12%) |
| Qwen3.5-35B-A3B bench | 93.74% / 10.2 | 93.74% | 92.09% | 92.09% | 93.60% / 9.3 | 98.93% | -0.17 ms (+1%) |
| Qwen3.5-35B-A3B 16K | 89.17% / 16.4 | 89.62% | 88.23% | 88.30% | 88.76% / 13.0 | 97.32% | -0.73 ms (+4%) |
| Qwen4-35B-A3B bench | 91.44% / 15.5 | 91.44% | 91.01% | 90.93% | 90.83% / 10.1 | 97.55% | -1.2 ms (+6%) |
| Qwen4-35B-A3B 16K | 84.15% / 23.7 | 84.24% | 84.68% | 85.18% | 84.01% / 11.7 | 93.98% | -3.3 ms (+13%) |
| Qwen4-35B-A3B bench, speculative auto (verify) | 88.39% / 37.2 | 88.39% | 88.72% | 88.62% | 88.29% / 19.5 | 96.07% | -4.9 ms a verify step (+13%) |

- ClassLRU across a global cache keeps the late layers' frequent experts and starves the early ones. Qwen4's layer 0 misses 26% of its experts against 5% under LRU, and the total is lower.
- ClassLRU's half-life (32-512 tokens) changes hits by 0.2 points or less. Admission with a 32-token half-life admits nearly every miss. One of 512 cuts a few more uploads than 128 and loses up to 0.7 points more.
- The warmer names about 2 uncached experts per layer. They hold 59% of Qwen4's CPU misses on the bench prompt (54% at 16K), 73% (68%) of Qwen3.5's and 89% (85%) of Qwen3-30B's. That is below the 80% that uploading a layer ahead needed, on the two models with the most misses.
- 95-99% of the decode misses weigh 0.05 or more after renormalization. Skipping misses under 0.05 would keep 0.5-3.5% of the CPU-path layers off the CPU, so option E is not worth a key.
- After 16K, Qwen3-30B-A3B runs at 93.4% hits on the slots the KV left it against 96.0% on all 4,057. Most of the long-prompt loss is slots and the prompt's experts, not order: Belady's bound itself falls from 97.6 to 94.0% on Qwen4.

**What would change it.** An upload that costs less than a CPU miss: decode copies on the copy queue (plan B3) or the memcpy after the CPU compute (B2), measured again with `decode-uploads-stop`. Both were built the same day: [Decode uploads by admission, after the CPU compute](#decode-uploads-by-admission-after-the-cpu-compute), [Decode copies on the copy queue](#decode-copies-on-the-copy-queue). A model whose CPU misses cost more than 0.3 ms each. A cache close to all experts, where every policy converges (Qwen4 at 6,500 slots: LRU 98.5%, Belady 99.5%).

## Decode uploads by admission, after the CPU compute
**Decision (2026-12-22).** A Cache-mode decode starts a background upload of a missed expert only when the expert's decayed use count exceeds the count of the LRU victim its slot would take (`decode-admit`, on; `ExpertAdmission`: half-life 128 decode tokens per layer, a prompt token at a quarter of a decode token, counts kept across evictions, a free slot admits). A refused miss stays on the CPU and the next miss by weight is tried. The upload's memcpy starts after the layer's CPU expert compute instead of before it. Eviction stays LRU. This is step 4 (B1 and B2) of the decode-miss plan, after [the measurements](#decode-expert-misses-the-uploads-cost-most-lru-stays).

**Why.** An upload costs a decode step more than the CPU miss it saves, so only experts that will be hit again are worth one. Admission cuts Qwen4-35B-A3B's background uploads by a third on the bench prompt (7.2 → 4.7 GB in 256 tokens) at 0.6 points fewer hits, and by half on the speculative verify steps (10.1 → 5.3 GB). The memcpy after the compute no longer reads the expert from DRAM beside the compute that reads it: it mostly helps the first steps of a reply, where most layers upload.

**Evidence** (RX 6800, 2026-12-22; master b71adf1 against the branch, the same build with `decode-admit=off` as "memcpy after"; bench chat prompt, 256 greedy tokens, `--speculative off --hot-experts off`; median of 8 alternating rounds on Qwen4 and of master and both on Qwen3-30B, 3 elsewhere; steps 128-255 are (decodeSeconds(256) - decodeSeconds(128)) / 128 as in the plan):

| Model | tok/s master | admission | memcpy after | both | steps 128-255 ms, master → both | decode hits, master → both |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 49.97 | 51.91 | 51.35 | 53.05 (+6.2%) | 17.62 → 16.41 (-6.9%) | 91.4 → 90.9% |
| Qwen3.5-35B-A3B | 64.53 | 65.19 | 65.30 | 66.05 (+2.4%) | 13.49 → 13.21 (-2.1%) | 93.7 → 93.6% |
| Qwen3-30B-A3B | 80.73 | 81.05 | 83.00 | 81.96 (+1.5%) | 10.70 → 10.58 (-1.1%) | 98.3 → 98.3% |

`dllm dev ctxbench --text docs --points 16K --decode 256 --speculative off`, median of 3 alternating rounds, decode tok/s (prefill unchanged):

| Model | master | admission | memcpy after | both |
|---|---|---|---|---|
| Qwen4-35B-A3B | 40.93 | 45.79 | 40.30 | 46.93 (+14.7%) |
| Qwen3.5-35B-A3B | 56.71 | 57.16 | 58.24 | 57.81 (+1.9%) |
| Qwen3-30B-A3B | 49.41 | 51.63 | 52.36 | 52.69 (+6.6%) |

Qwen4-35B-A3B with `--speculative auto` on the bench prompt: 53.3 → 60.1 tok/s (+12.8%, rounds 2-4 of 4; the first master run was 48.6).

A small cache churned most: Qwen3-30B-A3B at `hog-vram=8G` (1406 slots, about an 8 GB card) decodes 34.1 → 47.0 tok/s (+38%, 3 alternating rounds), uploading 6.0 instead of 23.5 GB in 256 tokens at 77.8 instead of 79.0% hits.

Right after a long prompt (`ctxbench --decode 64 --points 2K,8K,16K,32K,64K`, the second of 2 alternating rounds), the 64 tokens decode 1-7% faster: Qwen4-35B-A3B 38.6 / 43.5 / 43.9 / 44.7 / 41.4 → 39.2 / 44.0 / 44.7 / 45.7 / 44.1, Qwen3.5-35B-A3B 47.6 / 56.8 / 45.9 / 51.0 / 41.4 → 50.0 / 58.7 / 48.2 / 52.8 / 44.0, at the same hit rates (admission refuses little while the victims are cold).

Later sessions on the same machine, alternating master and branch: Qwen4 bench without speculation 49.3 → 52.0 (+5.4%, 4 rounds, the same with hot experts on and off) and 49.4 → 51.5 (+4.3%, 4 rounds); with speculation and hot experts on 51.4 → 55.7 (+8.4%, 4 rounds; speculative runs spread by up to 10%).

- On the Qwen3-30B-A3B bench prompt admission changes no decision (the same hits, CPU experts and uploads in every run): its victims are colder than every miss. The simulator said the same (98.34% / 3.0 uploads a step either way).
- The simulator's estimate held: Qwen4 +6% on the bench prompt and +13% at 16K predicted, +6.2% and +14.7% measured; the speculative verify +13% predicted, +12.8% measured. Qwen3.5 gained less at 16K than the 4% estimated (1.9%).
- Tuning on the 7 traces of the plan (`expert-sim --policy lru+admit:H:W`, H 32-512, W 0 / 0.25 / 1): a half-life of 32 admits nearly every miss; 64 keeps 0.1-0.4 more points of hits but cuts fewer uploads; 512 cuts 0.4-1.8 uploads a step more and loses up to 0.7 points more (Qwen4 at 16K), 256 lies between. The prompt weight moves hits by 0.1 points or less (0.5 on the speculative trace). 128 and 0.25 kept.
- Greedy output: with `decode-miss=upload` (no CPU misses, so the output cannot depend on what the cache holds) master and branch print the same 256 tokens on all three models. With CPU misses Qwen4's text diverges after 640-1200 characters at near ties, since the experts run on the CPU change and CPU misses quantize the activations (Qwen3.5 and Qwen3-30B print the same text). Prefill, and so `dllm dev parity`, does not use background uploads.
- Fidelity: fresh Qwen4 traces with admission (bench, speculative auto, ctxbench 16K) replay with `--uploads recorded` to the same decisions in every batch, and their hits equal the engine's statistics. With modeled uploads (`lru+admit`), decode hits come within 0.04 points of the traced ones (90.78 against 90.82%, 77.44 / 87.89% exactly, 83.23 against 83.22%) and the uploads within 8%; 80-100% of the batches decide the same (99.9-100% without admission: whether an upload is done by the next layer decides its victim, and the next victim decides admission).
- What the uploads cost now: with the memcpy after the compute and admission off, uploads stopped at step 128 save about what they did before (Qwen4 0.22 ms an upload, Qwen3.5 0.17 ms, solved as in the plan from 3 rounds: noisy), so the memcpy order did not make the steady-state upload cheaper. With admission Qwen4 still starts 4.5 uploads a step in steps 128-255 (Qwen3.5 6.2), about 1 ms: more than the 0.5 ms that decode copies on the copy queue (plan B3) need.
- The planner prices one background upload per CPU-path layer. With admission its decode estimate at the measured hit rate is low: Qwen4 at 16K 38.6 against 46.9 tok/s (was 38.7 against 40.9), Qwen3-30B 48.7 against 52.7, Qwen3.5 56.9 against 57.8. The hit rates moved by at most 0.6 points, so the hit curves stay; the uploads per CPU-path layer are plan step 6.

**What would change it.** A trace on which admission loses more than a point of hits. Decode copies on the copy queue ([built](#decode-copies-on-the-copy-queue)) made an upload cheaper than a CPU miss, but admitting everything did not decode faster there, and admission still pays on small caches.

## Decode copies on the copy queue
**Decision (2026-12-22).** With `copy-queue` on, a Cache-mode decode's background uploads copy on the D3D12 copy queue, detached from the decode kernels (`decode-copies=queue|inline`, queue). `GpuMoeShared.CommitUploads` still evicts and maps in stream order; `GpuDevice.QueueCopy(detached)` submits the copy list right after the next compute submission, waiting for it on the GPU, so the copy runs after every kernel that read the victim. No compute submission waits for it: the layer's next batch orders itself after the copy (`OrderAfterCopies`, `RequestCopyWait`), and so does a compute-queue write into a slot still being filled. A compute-queue write into any other slot of the page waits too (since 2026-12-24, in `GpuDevice`): D3D12 lets one queue at a time write a buffer, even in disjoint ranges, and a prompt batch below the GEMMs' 8 tokens uploads its misses on the compute queue while the last decode step's copies may still run. A staging buffer is refilled once its copy is submitted, the memcpy waiting for the copy on its worker, so uploads start at the same points as in line. Discarded work submits the open copies and waits for them before the cache resets. The planner prices the copies only in line, 0.7 uploads per CPU-path layer with admission, and no memcpy (plan steps 7 and 6).

**Why.** After admission Qwen4-35B-A3B still started 4.5 uploads a step, about 1 ms of copies in line with the decode kernels ([admission](#decode-uploads-by-admission-after-the-cpu-compute)). On the copy queue they run beside the kernels: the PCIe copy and the VRAM-bound kernels hardly contend.

**Evidence** (RX 6800, 2026-12-22, the same build with `decode-copies=inline` and `queue`; bench chat prompt, 256 greedy tokens, `--speculative off` unless noted; median of 5 alternating runs, 3 for 16K and `hog-vram`):

| Model | bench inline → queue | ctxbench 16K (`--decode 256`) inline → queue |
|---|---|---|
| Qwen4-35B-A3B | 52.9 → 57.1 (+8.0%) | 47.6 → 51.9 (+9.1%) |
| Qwen3.5-35B-A3B | 63.5 → 69.0 (+8.7%) | 52.2 → 58.3 (+11.9%) |
| Qwen3-30B-A3B | 82.5 → 85.5 (+3.7%) | 53.7 → 57.8 (+7.7%) |

Qwen4-35B-A3B with `--speculative auto`: 60.9 → 65.2 (+7.2%, 570 of 685 drafts accepted in both arms). Qwen3-30B-A3B at `hog-vram=8G`: 48.2 → 50.9 (+5.6%).

- Greedy output: the same in both arms on the bench prompt of all three models and with speculation. At `hog-vram=8G` one of four queue runs diverged at a near tie: whether a memcpy is done by the next layer decides which misses the CPU computes there, in line as well. With the commits forced to wait for every memcpy, 3 + 3 runs of Qwen3-30B at `hog-vram=8G` and 2 + 2 of Qwen4 at `hog-vram=6G` printed the same bytes and statistics in both arms. With `decode-miss=upload` master and branch print the same text on all three models.
- The first version freed a staging buffer only when its copy completed; uploads then started later than in line and the outputs differed from run to run. Freeing it once the copy is submitted, the memcpy spinning on the copy fence (`SpinUntilCopied`), fixed that.
- Fidelity: Qwen4 traces with the queue replay with `--uploads recorded` to the same decisions in every batch (bench 10320 of 10320, speculative 5760 of 5760) at the engine's hits.
- What an upload costs now (uploads stopped at step 128, `decode-uploads-stop`, admission off): Qwen4 0.03-0.06 ms (in line 0.19-0.24), Qwen3.5 0.02-0.07 (0.18). Stopping the uploads now loses decode speed, since the hits they bring outweigh them.
- Admission on the copy queue: Qwen4 bench 56.9 with against 57.3 without, 16K 52.2 against 51.6, Qwen3.5 68.6 against 69.1 (noise); Qwen3-30B at `hog-vram=8G` 51.2 against 46.5 (+10%). It stays on: it costs nothing where the cache is large and still pays where it churns.
- Planner (step 6): the old terms (one upload per CPU-path layer, its copy and its memcpy at 38.7-58.6 µs) estimated 6.3% low on average and up to 11.2% on 18 ctxbench points (1K / 4K / 16K, `--decode 256`, the second of 2 runs; the default cache, and 2000 slots, Qwen3.5 3000). Its memcpy reads what the CPU compute just cached, and Qwen4's family term (75 µs per CPU-path layer) had absorbed part of the in-line copies: without the memcpy and with 40 µs, the estimate is within 3.9% (mean 1.6%, mean bias -1.1%). The planner now keeps a small cache over the CPU experts: Qwen3-30B-A3B with 64 slots decodes 25.1 against 23.3 tok/s with `experts=cpu` (+7.7%), and at `hog-vram=12G` (194 slots, 35% hits) 28.6 against 23.1 (+24%). Golden plans: estimates rise for every Cache plan; some contexts and prefill batches move with the estimate (the 75% rule), and plans that had dropped a small cache for the CPU experts keep it.
- Speculation: the speculative/plain ratio on Qwen4 is the same in both arms (1.14 against 1.15), so `VerifyStepShare` stays.
- The performance table's rows, master 47ae5e1 against the branch (`bench.ps1 -Runs 3 -Tokens 256 -Speculative auto`): Qwen3-30B-A3B 82.5 → 85.7, at `hog-vram=8G` 48.2 → 51.2; Qwen3.5-35B-A3B 64.0 → 69.2; Qwen4-35B-A3B 61.0 → 65.7 (off: 53.1 → 57.1); prefill unchanged. At `hog-vram=12G` (a 4 GB card) the plan now keeps a 187-slot cache instead of CPU experts: decode 23.2 → 28.5, but prefill 308 → 173, since the cache plan takes batch 256 to keep the 8K context (at batch 512 the 4K context's plan prefills 293 and decodes 28.3). The bench turn is shorter (12.6 → 11.8 s), a 4K prompt's longer. The context rule and the batch choice did not weigh each other there; they now do ([Context and prefill batch weighed on a short turn](#context-and-prefill-batch-weighed-on-a-short-turn)): 4096 at batch 512.

**What would change it.** A GPU whose copy engine contends with its kernels for VRAM bandwidth (an integrated GPU: `copy-queue` is off there by default, and so is this). A trace where the copy is not done by the time the next batch reads its slot (the wait would show as GPU idle before that layer).

## Predication cannot pay for the decode route wait
**Decision (2026-12-23).** Cache-mode decode keeps two submissions per MoE layer and the wait for the routing between layers. Recording several layers in one submission, with D3D12 predication skipping the rest after a layer that misses, is not built: the spike missed its gate. The spike stays in the tree (`GpuBench predication`) so that other hardware can run it.

**Why.**
- Predication works and is documented for `Dispatch` and `CopyBufferRegion` on compute lists ([Microsoft](https://learn.microsoft.com/en-us/windows/win32/direct3d12/predication)), but it saves too little. +8% on Qwen3-30B-A3B (11.7 ms a step) needs 0.87 ms. The best case, no misses at all, saves 0.54-0.59 ms, and at the bench prompt's 94% of layers without a miss it saves 0.13-0.14 ms.
- Most of the wait is not the submission. Of the 1.50-1.56 ms between today's scheme and a chain with no readback, about 1.0 ms is GPU time of the slot map and the readback copies, which every layer needs in any scheme that keeps the routing on the CPU. The second submission and the wait add only 0.13-0.16 ms to a chain with engine-sized dispatches. This corrects the earlier reading of `decode-bound` ("mostly submission boundaries", [above](#decode-expert-misses-the-uploads-cost-most-lru-stays)), whose `hit-nowait` arm could not separate the two.
- A miss costs more than today: the CPU learns of it only when its whole group is done, so its experts no longer run beside the GPU's, and the rest of the step is recorded and submitted again.

**Evidence** (RX 6800, driver 32.0.21018.14, 2026-12-23; synthetic 48-layer chain, 100 µs of GPU work before the routing and 65 µs after it per layer, 300 µs of CPU per layer with misses; two runs, medians of 5 x 20 steps; the arms' final states checked against the CPU's). ms per step, first run / second run:

| Layers without a miss | today | predicated, 4 layers per submission | 8 per submission | best saving |
|---|---|---|---|---|
| 100% | 9.63 / 9.54 | 9.09 / 9.03 | 9.04 / 9.00 | 0.59 / 0.54 |
| 98% | 9.95 / 9.91 | 9.58 / 9.53 | 9.61 / 9.55 | 0.37 / 0.39 |
| 94% | 10.67 / 10.61 | 10.54 / 10.47 | 10.67 / 10.62 | 0.13 / 0.14 |
| 89% | 11.25 / 11.19 | 11.45 / 11.42 | 11.74 / 11.70 | -0.20 / -0.23 |
| 50% | 17.75 / 17.64 | 20.70 / 20.63 | 22.61 / 22.55 | -2.96 / -2.98 |

- With 160 and 400 µs of CPU per missing layer the saving at 94% is -0.01 and 0.02 ms. 16 and 48 layers per submission are slower than 4 wherever a layer misses.
- The chain without readback takes 8.08 / 8.03 ms at 100%. In one submission, the slot map and copies raise the step from 8.40 to 9.40 ms (8.35 to 9.32).
- A predicated copy of 4 bytes takes 2.46 µs when it runs and 0.13 when it is skipped; a small dispatch with its UAV barrier takes 0.52 µs alone, 0.66 under a predicate and 0.32 skipped. The predicate word's write, transitions and read cost 0.46 µs a layer.
- **`ExecuteIndirect` with a count buffer of zero still ran every command** on this driver (256 of 256, also under the debug layer, which said nothing), so the arm built on it computed wrong results at every miss rate but zero. Zero thread groups in the argument buffer did skip. The documentation says the count is the minimum of the buffer's value and the maximum ([Microsoft](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12graphicscommandlist-executeindirect)). Do not use a count buffer to skip work without a check on the device.
- **Polling a status word instead of the fence** gains nothing here: the word became visible about 55 µs before the fence whether 0.2 or 1 ms of work followed it, so it arrives with the end of the submission. It is not allowed either: the documentation asks for a fence before the CPU reads, and `WriteBufferImmediate`'s marker-out may land before other caches are flushed ([specification](https://microsoft.github.io/DirectX-Specs/d3d/D3D12WriteBufferImmediate.html)).
- Not simulated: memory bandwidth (the load is ALU only), the engine's own recording time, the CPU expert warmer.

**What would change it.** A device where a run of the spike saves 7.4% of its decode step at the hit rate it decodes at: one with dear submissions and cheap copies, whose cache holds nearly every expert. It would be a key beside the synchronous path. On the RX 6800 what is left is the copies, six per decode layer by default ([Decode readback](#decode-readback-no-copies-beats-fewer-copies)).

```
dotnet run -c Release --project tools/GpuBench -- predication --quick --debug-layer        # states and correctness, its times mean nothing
dotnet run -c Release --project tools/GpuBench -- predication --json predication.json      # 2-3 minutes; --engine-ms: the decode step to project on
```

It exits with 1 when a check fails, as the indirect count does on the RX 6800.

## Decode readback: no copies beats fewer copies
**Decision (2026-12-23, in the engine 2026-12-24).** In Cache-mode decode the slot map kernel writes what the CPU needs of a layer's routing into write-back system memory, with no copy (`decode-readback=direct`), where the calibration measures it faster. On the RX 6800 it does: +7.6% decode on Qwen3-30B-A3B and +6.2% on Qwen4-35B-A3B, the same text. The six copies stay the default, the prior and the fallback, because no document says how well other drivers run shader writes to such memory ([design](design.md#kernel-paths)). Fewer copies from one packed buffer are the next best and were not built. The spike stays in the tree (`GpuBench readback`).

**Why.** By default a decode layer records six copies: ids, weights, normalized input, slot table, the residual (for the expert warmer or the lookahead) and the status word. In the spike they cost 17.8-20.2 µs a layer, 0.79-0.94 ms a step; the slot map dispatch, which stays, costs 6.5-7.0 µs more. The six transitions are not the cost: one barrier call for all of them saves about 1 µs.

**Evidence** (RX 6800, driver 32.0.21018.14, 2026-12-23; synthetic decode chains through the engine's device, top-k and slot map kernels, with the sizes of Qwen3-30B-A3B (48 layers) and Qwen4-35B-A3B (40), 0 and 5-6% of the layers with misses; two runs of 20 interleaved rounds x 30 steps). µs saved per layer against the six copies, the range of the eight medians:

| Way | saved per layer | gate | needs |
|---|---|---|---|
| shader writes to write-back memory, no copy | 16.0-16.6 | 8 | the slot map kernel writes all the results |
| one copy from a packed buffer | 9.2-10.1 | 8 | the same |
| three copies | 9.5-10.3 | 4 | the ids bound as a UAV in `moe_map.hlsl` |
| four copies | 7.3-7.9 | 4 | no shader change |
| six copies, one barrier call | 1.0-1.1 | 2 | |
| shader writes to write-combined memory | -64.2 to 3.2 | 8 | |
| the same, read with streaming loads | -193.4 to -11.9 | 8 | |

- Write-back memory saves 0.78-0.79 ms a step on the Qwen3 sizes and 0.64-0.66 on Qwen4's: projected on decode steps of 11.7 and 15 ms, 7.1-7.3% and 4.5-4.6%. The engine gains more (below).
- Write-combined memory loses because the CPU reads it slowly: a hit layer's routing and residual of 32 KiB take 115 µs with plain loads, against 1.2 µs from write-back memory. This is the engine's `HostVisible` kind, so the direct path needs another buffer kind.
- Every value the CPU read was right, in 200 rounds per buffer kind and in the chains. The debug layer is silent about both custom heaps; a buffer in a READBACK heap cannot have `AllowUnorderedAccess` (E_INVALIDARG).
- The first run's Qwen3 chain without misses was noisy (p10 of one copy -6 µs); the second was not. Its medians are in the ranges above.

**In the engine** (2026-12-24, same card and driver; the bench chat prompt of 497 tokens, 256 greedy tokens, `--speculative off --hot-experts off`, `expert-slots` pinned to 3850 and 3050 (the plan gives 3876-3883 and 3077, depending on the free VRAM), the same calibrated kernels in both arms; 7 interleaved rounds after a discarded one, the order swapped every round). Median tok/s and range:

| Model | | `copies` | `direct` | medians | paired rounds: median, range |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | decode | 84.3 (82.1-84.9) | 90.8 (90.2-91.2) | +7.6% | +7.5%, +7.2 to +11.0 |
| | prefill | 302.7 (291.3-308.9) | 304.3 (278.5-310.8) | +0.5% | +0.9%, -9.8 to +6.6 |
| Qwen4-35B-A3B | decode | 56.2 (55.5-56.6) | 59.7 (58.3-60.1) | +6.2% | +6.5%, +3.7 to +7.5 |
| | prefill | 276.4 (269.5-277.3) | 274.0 (273.1-277.5) | -0.9% | -0.3%, -1.2 to +2.9 |

- That is 0.84 ms a step on Qwen3 (17.5 µs a layer) and 1.04 ms on Qwen4 (26 µs). Prefill always copies, so its differences are noise.
- The text of the 28 measured runs is the same per model, and so are 512 tokens with `decode-uploads=0`, also with `--speculative on` on Qwen4. With speculation the text depends on the number of cache slots, which follows the free VRAM (2766 to 2791 between runs): it decides which experts the CPU computes, with another rounding. So identity runs must pin `expert-slots`; without it two runs of `copies` differed too.
- The selector chose `direct` in 4 of 4 calibrations, 61-68 µs a layer of its chain against 79-91.
- The debug layer has nothing to say about either path.

**What would change it.** A device where the check or a sequence word fails (it copies by itself), or one that writes system memory slowly: there the packed copies would be the choice. The spike prints a verdict per way.

```
dotnet run -c Release --project tools/GpuBench -- readback --quick --debug-layer     # states and correctness, its times mean nothing
dotnet run -c Release --project tools/GpuBench -- readback --json readback.json      # the verdict
```

## KV cache grows on demand
**Decision (2026-12-12).** A GPU KV layer starts with 4096 positions and grows before the forward pass that needs it, in steps of 4096, one layer at a time, waiting until each layer's old buffers are gone (since 2026-12-22 in place, in tiled buffers: [KV cache in tiled buffers](#kv-cache-in-tiled-buffers); since 2026-12-31 not in a full card: [A full card takes its KV at once](#a-full-card-takes-its-kv-at-once)). The plan decides everything with the full context's KV and lends a slot cache the VRAM in between; a growing KV takes cache pages back through the memory governor and a shrinking one returns them ([design.md](design.md#planner-and-calibration)).

**Why.** With KV allocated for the whole context, Qwen4-35B-A3B's 128K context cost about 1000 expert slots from the first token, and a short chat was estimated 17% slower than at 4096 (42.1 → 35.0 tok/s).

**Evidence** (ctxbench `--speculative off`, Qwen4-35B-A3B, nothing else on the GPU, 2026-12-12):
- Short chats at 2K-3.5K: median 47.4 tok/s with `-c 4096` (3418 slots), 45.9 (an earlier run 48.0) with `-c 131072` on demand (3386 slots); preallocated 128K had decoded 36.3 at 8K with 2413 slots.
- Long: decode 40.7 / 43.8 / 37.3 / 34.1 tok/s at 8K / 32K / 64K / 127K, within 0-8% of the estimate at the measured hit rate; prefill 320-396 tok/s against 258-278 preallocated.
- 16 pages of 640 MiB prefilled 3x and decoded 15% slower than 1 GiB pages, so lending pages stay as large as possible.
- Holding every layer's old storage until the pass ended overcommitted VRAM: Windows moved buffers to system memory and decode fell to 19-31 tok/s at 32K-127K. Waiting per layer fixed it.

Reserved tiled buffers or pages bound as separate buffers were weighed; whole buffers reallocated in steps need no kernel or binding change.

**What would change it.** Growth stalls visible in decode, or a model whose KV is large against the card.

## A full card takes its KV at once
**Decision (2026-12-31).** Where no expert cache borrows the KV's VRAM and the plan leaves less than 1 GiB of the usable VRAM (`PlacementPlan.KvHeldFromStart`, `PlacementSolver.KvHoldSpareBytes`), a new session's KV cache, and its MTP layer's, take the whole planned context when the session is created (`KvCache.HoldCapacity`) and keep it when the conversation is cleared. It applies to as many sessions as the plan counts. Another session, or one whose full KV does not fit at that moment, starts at 4096 positions and grows as before, and so does every session of a plan with more to spare. The budget check of a growth (`GpuBackend.CheckKvBudget`) is as strict as it was.

**Why.** The DXGI budget falls when other programs take VRAM, and a growth past it is refused: in a full card a conversation the plan had room for ended with an error at 4096 tokens once another program took 256 MiB ([The budget share is 95%](#the-budget-share-is-95)). Growing does have a use there without an expert cache: the VRAM is free for other programs until the conversation needs it. In a full card that is a few hundred MiB which they could not keep without ending the reply. With room to spare it is gigabytes, and the risk is small: Qwen3-8B at `-c 32768` has 576 MiB of KV at the start and 4608 with the context full, with 5.4 GiB of usable VRAM left beside that.

**Evidence** (RX 6800, `ctxbench`): in a full card, the runs beside 256 and 512 MiB in the section on the budget share. With speculation on and the draft head on the GPU, only Qwen3.5-0.8B could be measured (`-c 32768`, 13.4 GiB taken at 3K tokens, 1 run each): held at `--vram-limit 1900M`, usage stayed at 1.6 GiB from the start; growing, it went from 1.2 to 1.6 GiB; decode 305-346 and 303-349 tok/s. The budget of so small a process stayed at 13 GiB, so the growing run was not refused: the pair shows what the draft head's KV reserves, not that it needs to.

**What would change it.** A growth refused in a plan with more than 1 GiB to spare.

## Qwen4 decode past 2K follows the expert cache
**Decision (2026-12-10).** Qwen4's decode at long context is a matter for the expert cache, not for attention: QSA reads at most 2051 rows per layer.

**Evidence** (ctxbench, Qwen4-35B-A3B, two warm runs, RX 6800, 2026-12-10). Decode 37-49 tok/s at every point from 1K to 64K, tracking the decode hit rate (82-92%) rather than the length: 16K at 90% hits decoded faster than 4K and 8K. Profiled, the attention-side kernels of all 10 QSA layers take 0.66 ms per token at 2K, 0.76 at 11K and 1.0 at 32K, while from 2K to 11K the CPU expert calls grew from 1005 to 1487 per 64 tokens (+0.9 ms CPU experts, +1.6 ms of GPU wait on the route per token). The earlier 52 → 40 tok/s after an 11K prompt is the same effect: the prompt's experts take the slots the short chat had.

**What would change it.** QSA kernels growing past a millisecond or two per token (`qsa_select` grows with the pooled keys, so at 1M it may).

## Long prefill of Qwen4
**Decision (2026-12-12).** The next chunk's n-gram (PLE) rows are prefetched in the background, and the MTP head's KV is reserved with the prompt instead of growing chunk by chunk.

**Why.** A profiled 127K ctxbench (281 tok/s, 470 s) spent 242 s in the expert uploads (227 s of memcpy from the page cache at about 10 GB/s, plus 95 s with the GPU waiting; handled by pipelined passes, [design.md](design.md#known-limits)), 106 s in `ple.gather` (random 4 KiB reads from the 14 GB table, which the expert uploads keep evicting from the page cache: 0.8 ms a token on the SATA SSD), and the MTP head's KV took a fourth cache page that the governor grew back and gave away again.

**Evidence** (ctxbench `--speculative off`, segment prefill tok/s, RX 6800, 2026-12-12), before / after: 8K 444-461 / 487, 32K 360 / 502, 64K 353 / 481, 127K 338 / 437; whole 127K prompt 352 / 410. `ple.gather` 106 s → 1.3 s. The 128K needle test alone: 377-408 s, inside its earlier spread (it had taken 16 minutes only in the `slow` chunk, beside tests that took RAM and memory bandwidth).

**What would change it.** An NVMe drive or RAM that holds the whole model.

## Dropped for Qwen3.5 and Qwen4: chunked DeltaNet, tiered KV, fused prefill mixers
**Decision (2026-12).** Three ideas are not on the roadmap because their ceiling is too low on the hardware we have:
- **Chunked DeltaNet prefill.** The recurrence runs token by token within a batch and takes about 4-10% of the GPU time of a Qwen3.5 prefill and 1.3% of Qwen4's wall time. Every known chunked kernel needs matrix units; only the reference exists ([model reference](model-reference.md#chunked-form)).
- **Tiered KV for Qwen4.** Moving the raw indexer keys to host RAM would free about 10% of its KV VRAM, about 115 expert slots at 128K, under 1% of decode.
- **Fused prefill mixers for Qwen4**: they are 0.5% of the prefill's wall time.

**What would change it.** A card with matrix units for the first; for the second, see the [cold K/V tier](#a-cold-kv-tier-for-qwen4-cheap-to-read-not-built), which moves the K/V rows instead of the indexer keys.

## A cold KV tier for Qwen4: cheap to read, not built
**Decision (2027-01-02).** Qwen4's K/V rows all stay in VRAM. Keeping only the recently selected pools there and the rest in RAM would work for decode, but it buys about a tenth of decode (measured at 64K, where `--vram-limit` stood in for the slots the tier frees at 256K; not run at 256K) for 4 GiB of RAM, a slower prefill and a change to the addressing of the sparse attention, the hold, the spill and q8.

**Why.** A layer selects its 512 pools from its own input, so a missing pool can only be fetched inside that layer, by the GPU itself. That turned out to be cheap: decode misses few pools, and a shader reads them from RAM at the full PCIe rate. What the freed VRAM buys is the weak side.

**Evidence** (Qwen4-35B-A3B fp16, 10 QSA layers, RX 6800, 2027-01-02; selections traced per decoded token, 192 tokens a sample; a pool is 4 tokens, 8 KiB of K/V a layer; the tier is simulated, an LRU over pools that starts with the newest ones):

| Context | Samples | Same pools as the last token | As the last 64 | A 25% tier holds | It misses per token | It frees |
|---|---|---|---|---|---|---|
| 16K-18K | 3 | 56-68% | 97-98% | 75-90% | 4.1-10.1 MiB | 0.3 GiB |
| 60K-64K | 3 | 49-60% | 92-94% | 89-95% | 2.0-4.5 MiB | 0.9 GiB |
| 128K | 1, looping reply | 54% | 94% | 96% | 1.8 MiB | 1.9 GiB |
| 250K-252K | 2 | 48-52% | 85-88% | 91-95% | 2.2-3.6 MiB | 3.7 GiB |

- At 250K an eighth of the pools holds 87-91% (3.6-5.2 MiB missed), half of them 95-97%. Another 250K sample whose reply looped lies in the same range (93% at a quarter). One reply touches 16-20% of the pools.
- Random 4 KiB blocks from a 2 GiB buffer, one dispatch per layer with a barrier between layers (`GpuBench scatter`, GPU time per layer): 25 blocks 9.3 us, 50 15.6 us, 100 28.6 us, 200 54 us, 500 147 us, so 11 to 15 GB/s, against 2.3 to 6.7 us from VRAM. Reading in place and gathering into VRAM cost the same, and so do a write-combined heap and an upload heap. One `CopyBufferRegion` per block is far slower: 318 us for 100 blocks on the compute queue, 205 us on the copy queue with a submission per layer. The 55 to 90 blocks a layer that a 25% tier misses at 250K therefore cost 0.2 to 0.3 ms per token.
- Prefill pays more: a batch of 512 tokens at 250K selects 30-35% of all pools, of which 0.9-1.2 GiB lie outside the newest quarter: 65 to 86 ms (computed at 14.2 GB/s) for a batch that takes about 540 ms, 12% to 16%. Fetching once per super-batch may cost less; that was not measured.
- What the slots buy: the same text at 64K with `--vram-limit 14G` against `10.25G` (1300 expert slots, what the tier frees at 256K): 78-82% against 61-66% hits, median 35.9 against 32.1 tok/s, +12% (10 and 5 samples of 128 tokens). The process had a working-set limit of 12 GiB, so these speeds are low and the gain is rough. Without a limit, decode at 128K and at 250K differs by 1.5% only (42.0 and 41.4, [above](#context-size-from-the-decode-estimate)), although the KV takes 2.7 GiB less at 128K.
- q8 rows free 2.5 GiB at 256K with what is already built.

**What would change it.** A card on which a long context leaves the experts few slots (`dllm plan -c 262144 --vram-limit 12.1G` with 21.7 GiB of RAM free: 2621 slots at the start, 642 with the context full, an estimated 42% hits), contexts past 256K, or a way to fetch for prefill that costs under 5%; each with about 4 GiB of RAM to spare beside the experts. The trace is the debug key `qsa-trace` (`dllm dev ctxbench --speculative off --debug qsa-trace=F`, which then samples its replies), the reads are `dotnet run -c Release --project tools/GpuBench -- scatter`.

## Long-context correctness checks
**Decision (2026-12-10).** Long context is checked by needle tests at 16K, 32K and the auto ceiling, and by DirectML's fp16 attention against the own kernel at long key counts. DirectML attention needs no key cap.

**Evidence** (RX 6800):
- `LongContextTests.Qwen3FindsTheNeedle` (slow, 2026-12-10): Qwen3-0.6B, a fact at 10%, 50% and 90% of a 16K and a 32K prompt of the docs, answers at all six (32K: 2.5 minutes with DirectML attention, 8.5 with the per-head kernel).
- `LongContextTests.Qwen4FindsTheNeedleAtTheAutoCeiling` (slow, 2026-12-12): Qwen4-35B-A3B at 131072, the fact in the middle of a 130,975-token prompt, answers (6.3-6.8 minutes alone).
- `LongContextTests.EachKvTypeFindsTheNeedles` (slow, needs `DLLM_NEEDLE_CONTEXT`, 2027-01-02): Qwen4-35B-A3B and Qwen3.5-9B at 65536, three facts in one prompt, over fp16 and q8 KV, answers at all twelve ([table](#kv-cache-as-int8-an-option-off-by-default)).
- `DmlAttentionTests.MatchesOwnKernelAtLongContext` (2026-12-10): relative error 1.0e-3 at 16K, 1.6e-3 at 32K and 2.0e-3 at 40K keys with near-flat scores (the worst case for an fp16 sum), against 3-4.5e-4 for one fp16 rounding: growing slowly, no breakdown up to Qwen3's trained length. The test allows 3e-3.

**What would change it.** A failing needle at a length auto picks, or DirectML attention past 40K keys.

## No sparse attention for dense models; YaRN and context shift last
**Decision (2026-12-10).** Long context means the hybrid families (Qwen3.5 262K and Qwen4 1M trained, a fifth of Qwen3's KV per token). Qwen3 stays at its GGUF's context: no top-k or sliding-window attention for dense models; YaRN and context shift are opt-in and last.

**Why.** Sparse attention on a model not trained for it changes the output with no reference to judge it by. YaRN would take Qwen3 to 131,072, but Qwen3-8B there needs 18.4 GiB of fp16 KV and would decode at about 6 tok/s, and static YaRN changes short-context behaviour. Context shift (re-rotating the kept K rows after dropping old turns) is the approximation llama.cpp makes; hybrid models cannot shift at all (the DeltaNet state cannot forget tokens, QSA pools are fixed groups of 4).

**What would change it.** Demand for a dense model at long context on a card with room for its KV.

## Speculative decoding: auto by default, depth 1
**Decision (2026-12-11).** `--speculative auto` is the default: the draft head loads for Qwen4 on both devices and for Qwen3.5 with an MTP layer on the GPU, and each session measures the tok/s of speculative and plain steps and keeps the faster, probing the other. One draft per step. Verify misses run on the CPU like a plain step's (uploaded until 2026-12-22, [below](#speculation-at-long-context-cpu-verify-misses-the-draft-kv-in-the-kv-share-cold-steps)). The plan gives a speculative estimate beside the plain one, which `--context auto`, the recommendation and the placement use ([design.md](design.md#speculative-decoding-mtp)).

**Why.** The break-even depends on the text's acceptance and the card: with Qwen4's costs a speculative step takes about 1.5 plain steps, so it pays above about 50% acceptance. Measuring step times catches the draft, the wider verify pass and its extra expert misses at once.

**Evidence: depth** (Qwen4-35B-A3B, greedy, 256 tokens, warm, RX 6800, before the vocabulary fallback; the machine was shared, so ratios hold within one binary; mean of 2 alternating runs, tok/s):

| Prompt (k=1 acceptance) | off | k=1 | k=2 | k=3 |
|---|---|---|---|---|
| code (92%) | 36.5 | 44.8 | 40.2 | 31.0 |
| chat (74%) | 37.7 | 46.6 | 44.8 | 34.0 |
| Chinese (50%) | 41.8 | 39.9 | 39.8 | 30.5 |

k=2 and k=3 lose to k=1 everywhere. The Chinese loss went with the vocabulary fallback (acceptance 45% → 61%).

**Evidence: auto** (Qwen4-35B-A3B, warm, 256 tokens, thinking off, greedy except the sampled row; mean of 3 alternating runs, same binary, with the vocabulary fallback; RX 6800, 2026-12-11):

| Prompt | off | on | auto | auto vs off / vs on | acceptance (auto) |
|---|---|---|---|---|---|
| code | 39.35 | 44.48 | 44.21 | +12.4% / −0.6% | 91% |
| English chat | 44.69 | 49.93 | 49.36 | +10.4% / −1.1% | 73% |
| Chinese prose | 54.54 | 60.21 | 58.73 | +7.7% / −2.5% | 59% |
| mixed | 40.59 | 45.82 | 44.88 | +10.6% / −2.1% | 83% |
| Chinese prose, sampled | 50.45 | 52.71 | 51.52 | +2.1% / −2.3% | 49% |

Qwen3.5-9B (bartowski Q4_K_M), off / on / auto: code 69.2 / 84.7 / 83.8, chat 69.2 / 75.8 / 75.5, Chinese 69.1 / 73.9 / 70.3. The dispatch-bound 0.8B gains on code (319.1 / 358.5 / 351.1) and loses up to 5% at 51% acceptance (321.0 / 298.2 / 303.9), the loaded head's upkeep. Forced to plain steps, Qwen4 with the head loaded decoded 1.5% slower than `off`. The performance table of 2026-12-12 has Qwen4-35B-A3B at 52.4 (auto) against 49.6 (off) ([design.md](design.md#performance-measured)).

**Evidence: the estimate.** A speculative step is costed as 1.5 plain steps plus the draft (the share fitted to the runs above: Qwen4 0.34-0.76, Qwen3.5-9B 0.44-0.50). Qwen4-35B-A3B at 32K: estimate 42.7 tok/s at 65% acceptance, measured auto 44.6 (code) and 44.7 (chat), 4% above. Qwen3.5-9B: estimate 64.2, measured 83.9 (code, 91%) and 72.9 (chat); its plain estimate is 10% low and that carries over (at the measured acceptance the formula gives 82.2 for code).

**What would change it.** A card where the draft or the verify costs more, so auto stays plain and the head's VRAM is lost (then load the head only on `on`); depth 2 needs acceptance near 90% and a cheaper second row.

## Speculation at long context: CPU verify misses, the draft KV in the KV share, cold steps
**Decision (2026-12-22).** Three changes, so that `--speculative auto` after a long prompt is not slower than plain decoding:
- **Verify misses run on the CPU** (`GpuMoeOptions.VerifyMissPolicy`, `--debug verify-miss`), as a plain step's do; they were uploaded.
- **The draft head's KV counts in the KV share.** The plan reserves the head's KV for the full context (`PlacementPlan.MtpKvBytes`, already part of `MtpBytes`), and `GpuBackend.KvShareBytes` now includes it. The head's KV grows inside the share with the trunk's.
- **The controller waits for a warm cache** (`SpeculationController`):
  - A reply starts with unmeasured plain steps: one, plus one per 512 prompt tokens evaluated, at most 33.
  - The session's first speculative step is not measured.
  - The gap between speculative probes doubles after each probe that leaves decoding plain, from 8 to at most 32, and resets at each reply.
  - The rows the MTP head owes after plain steps are caught up and waited for before the speculative step's clock starts.

**Why.** Qwen4-35B-A3B at 127K decoded 25.6 tok/s with auto against 31.9 with `off` (32 tokens). Traced per step, the loss had three causes:
1. **Uploaded verify misses.** After a long prompt the expert cache holds the prompt's experts, and a verify uploaded about 188 of them (565 MiB): verify steps took 60-170 ms against about 55 with CPU misses. With `on` at 127K, verify misses uploaded gave 11.0 tok/s and CPU misses gave 29.2.
2. **The head's KV taken from the cache.** The head's KV grew against the KV share, which did not count it, so the cache gave back a page the plan had not counted: 5 of 9 pages left instead of 6, about 1650 slots instead of the plan's 2004.
3. **Measuring the cold phase.** Decode's own experts come into the cache over the first 20-30 steps whatever the prompt's length (16K or 127K): a plain step falls from 30-45 ms to about 25. The warm-up measured speculation there, where a verify pays the misses for two rows, then flapped or stayed plain on numbers that did not last. Probes every 8 steps also cost where speculation keeps losing.

The first speculative step of a session pays speculation's set-up (70-100 ms against 40-50) and is not representative either. Plain steps leave MTP rows that run in one batch before the next speculative step. Their GPU work landed in the verify's time unless waited for: after 32 plain steps at 16K the next verify took 79 ms against about 40.

**Evidence: 127K** (Qwen4-35B-A3B Q4_K_M, `dllm dev ctxbench --text docs --points 127K`, RX 6800, 2026-12-22, tok/s per run):

| Decode tokens | master auto | auto | off |
|---|---|---|---|
| 32 | 17.5, 26.0 | 30.5, 30.1 | 32.2, 30.9 |
| 256 | 31.5, 30.6 | 40.2, 40.2, 39.0 | 36.8, 37.1 |

The first 32 tokens are cold plain steps, where auto differs from `off` only by the head's VRAM. With the context full, the head and its KV take 285 of the 2289 slots `off` keeps, within the planner's tolerance for the head (`MtpCacheTolerance`, then 5% of the estimate). On [the roadmap](roadmap.md#performance).

**Evidence: 16K and 64K** (the same call with `--points 16K,64K`, 64 decode tokens per point, alternating runs):

| Point | master auto | auto | off |
|---|---|---|---|
| 16K | 33.5, 36.3 | 36.1, 36.1, 35.7, 36.0 | 35.6, 35.9, 35.4, 35.5 |
| 64K | 35.3, 34.0 | 37.5, 39.0, 37.0, 39.1 | 39.7, 40.5, 39.2, 40.4 |

At 64K auto stays about 4% behind `off`:
- Over the first 32 steps, which are cold plain steps, 29.0 against 27.3 ms a token (the head's VRAM).
- After them, 23.1 against 22.4.

Over 256 tokens: 16K auto 42.7 against 41.4, 64K 42.8 against 44.3 (one run each). With the cold-step rule at one step per 4096 prompt tokens, 16K was 32.8 and 33.8 and 64K 37.7 and 38.4.

**Evidence: the bench prompt** (`bench.ps1` chat, 497 tokens, 256 greedy tokens, RX 6800):
- auto 54.3 against `off` 49.9 (+8.7%; 5 runs; master: auto 50.6).
- With `verify-miss` alone, `on` decoded 55.5 against 51.3 for uploaded verify misses (5 runs). The two arms took different paths after near ties: 79% against 70% acceptance.
- Lossless: with `decode-miss=upload` on both arms, auto and `on` give the same 256 greedy tokens as `off` (3 runs each). auto decoded 49.0 against 46.4, `on` 49.7 against 46.4.

**What would change it.** A card or a cache size where uploading a verify's misses is cheaper than computing them on the CPU (a cache that holds nearly all experts). Plain steps that stay cold much longer than 33 steps. A head that can give its VRAM back to the cache while it does not speculate.

## The MTP head in long prefill: all of it, in groups of 256
**Decision (2026-12-21).** The draft head still runs its layer over every prompt token, so its KV covers the whole conversation, as llama.cpp's MTP context does (`common_speculative_impl_draft_mtp::process` runs every prefill batch through the draft context). The GPU head runs a prompt batch's rows in groups of 256 (`GpuMtpHead.MaxRowsCap`, was 64) and writes its embedding stage without reading it back; the prefill estimate prices the layer as the QSA layer it is.

**Why.** With the GPU head loaded Qwen4-35B-A3B prefilled 16% slower than with `--speculative off` at 16K and 17% at 64K, while the layer is one of 41 and selects its keys like the trunk's QSA layers. A profile (`--debug profile=cpu`) put 1.8 s of a 16K prompt's 14.4 s in `mtp.input`: each row's embedding was dequantized into the write-combined upload stage and copied from there to the other three hc streams, and the CPU reads that memory at a few hundred MB/s. With it gone (each row dequantized into host memory and written to every stream), the next cost was the groups of 64: each group's MoE reads its routes back, so the GPU drained 16 times per 1024-token batch (`mtp.ffn` 0.8 s, `gpu.wait-route` +0.6 s). 256 rows cut that to 4. At 1024 the head's buffers (32 KiB a row each) made the batch rule halve the trunk's batch at 64K, which lost more than it won (1168 tok/s at 16K); the buffers were also cut from five device buffers a row to three (the normed features read straight from the store, the embedding normed into the features' buffer after eh_proj's first half read it; the staging buffer is host memory and no longer counted as VRAM), so 256 rows take 12 MiB more VRAM than 64 did, not 36.

**Evidence** (Qwen4-35B-A3B Q4_K_M, RX 6800, clean card, `ctxbench --text docs --decode 64 --points 16K,64K`, warm, alternating, 2 runs each; tok/s of the segment):

| | 16K prefill | 64K prefill | decode at 16K / 64K |
|---|---|---|---|
| `--speculative off` | 1342-1361 | 1363-1388 | 38.3-39.0 / 40.0-40.7 |
| `on`, before | 1139-1143 | 1149 | 41.9 / 40.6-40.8 |
| `on`, stage written only (groups of 64; one run, `profile=cpu`) | 1271 | | |
| `on`, groups of 128 | 1281-1294 | | |
| `on`, groups of 256 (shipped) | 1292-1302 | 1301-1302 | 42.1-42.5 / 40.8-40.9 |
| `on`, groups of 1024 | 1168 | 1206 | (the batch rule took 512) |

With speculation on, prefill is now 4.6% behind `off` at 16K and 5.1% at 64K (was 16% and 17%); what is left is the layer's own work (its Q4_0 experts, attention and input projections, about 0.7 s of GPU time at 16K) and the 236 expert slots its 700 MiB take (3046 against 3282). One 127K segment: `off` 1052, `on` 1023 (-2.8%), the previous build `on` 957 (decode over 32 tokens: 31.9, 25.6 and 21.0). Draft acceptance is unchanged and so is the greedy text (code prompt 125/132, explanation 112/144, both binaries, 256 tokens, `--speculative on`); decode with the draft head got faster (52.6-53.0 against 49.0-51.5 tok/s on code, 48.0 against 42.2-46.5 on the explanation), since a draft's input no longer reads the stage. `dllm dev parity` at c3072 gives the same report as before (top-1 96.16%, KL mean 2.378e-2, median 1.351e-5).

**The CPU head** (`--debug mtp-device=cpu`; where the plan has no room for the GPU one) was a different matter: 432 tok/s at 16K and 407 at 16K-64K against 1360 off, its layer running on the CPU while the GPU waited, 1.6-1.7 ms a token. It now fills only the KV of a prompt's rows: [next entry](#the-cpu-mtp-head-in-prefill-only-the-kv).

**What would change it.** A resident MoE prefill that does not read its routes back, which would make the group size free. The GPU head could also skip the attention output and the FFN of the prompt's rows (`IMtpHead.Fill`, as the CPU head does), most of its 5%.

## The CPU MTP head in prefill: only the KV
**Decision (2026-12-22).** The rows a speculator catches up (a prompt's, and plain decode steps') go through `IMtpHead.Fill`: the CPU head computes their input projection, the attention's hyper-connection mixer and the K, V and indexer key projections, and stores the KV (`IKvFillBlock.FillKv`), bit for bit what the whole layer stores; the sparse attention, the attention output and the FFN run only for the rows a draft reads. Qwen4's eh_proj sums the embedding half of a token's four streams once (`VecDotX4.DotSharedPrefix`, the same bits), and the CPU's QSA attention reads each selected K/V row once per kv head instead of once per query head (the same bits). The KV keeps covering the whole conversation.

**Why.** A row's output feeds only its FFN and a draft from that row; later rows read only its KV, so for a single-layer head the prompt's rows need nothing past their keys and values. That removes the 0.9-1.07 ms of sparse attention and the 0.37 ms of FFN a token, which was all of the cost the roadmap listed options for: a window of the MTP KV (which would change the drafts) and running the head beside the GPU's next batch (a second CPU pool and scratch, the speculator's calls waiting for it) were not needed for the gate. What is left is eh_proj (0.19 ms a token: 16 x 2048 x 2048 x 5 MACs at about 120 GMAC/s on the CPU's int8 kernels) and the KV projections with their mixer (0.08 ms).

**Evidence** (Qwen4-35B-A3B Q4_K_M, RX 6800, clean card, `ctxbench --text docs --decode 64 --points 16K,64K --debug mtp-device=cpu`, warm, alternating, segment prefill tok/s; the first run after a pause was 15-20% slower at 64K, page cache):

| | 0-16K | 16K-64K | 0-127K (one run) |
|---|---|---|---|
| `--speculative off` | 1345-1359 | 1386-1444 | 1162 |
| `on`, CPU head before | 421-432 | 407 | |
| `on`, KV only (profiled) | 909 | | |
| `on`, KV only, shared eh_proj (shipped) | 945-990 (median 971) | 1021-1032 | 874 |

A profiled 0-16K (`profile=cpu`): the head's attention core 10.2 s before the GQA change, 4.9 s after (the whole layer then still ran: 20.4 s of head work against 26 s before); with the KV-only rows `mtp.input` 4.5 s and `mtp.fill` 1.2 s; with the shared eh_proj `mtp.input` 3.1 s. The CPU head now costs 27-28% of the prefill at 16K-64K and 25% at 127K instead of 68-71%: 2.25x the speed at 16K and 2.5x at 64K. Drafts are unchanged: the same greedy text and the same acceptance from the build before and after (`run`, 256 tokens, `--speculative on --debug mtp-device=cpu,decode-miss=upload`: code prompt 125/132, explanation 118/138, a 5733-token prompt 116/140, which prefilled at 749 tok/s against 349), and that text is `--speculative off`'s. The prefill estimate prices the CPU head as its fill (`PlacementSolver.MtpFillFlops` at `CpuMtpFillShare` 0.45 of the CPU prefill rate: +1%, -2% and +12% on the three segments above).

**What would change it.** The head beside the GPU's next batch (its own CPU pool and scratch; about 0.29 ms a token to hide at 16K, 4.7 s of a 16K prompt), or a faster CPU int8 GEMM for eh_proj; a model whose MTP layer is several layers deep (the rows of a lower layer then need their output).

## No CPU draft head beside a GPU trunk
**Decision (2027-01-02).** With `--speculative auto`, a model whose layers and output head are all on the GPU has its MTP draft head there too, or none (`PlanOptions.MtpOnGpuOnly`, `PlacementPlan.NoMtp`). The head used to go to the CPU where its VRAM would cost the expert cache too much. Plans with layers on the CPU, CPU-only models, `--speculative on` and `mtp-device=cpu` keep the CPU head. Once a load or a rebuild left the head out, later rebuilds do not bring it back.

**Why.** The CPU head computes every prompt row's KV while the GPU waits, about 0.28 ms a token, whether the reply speculates or not. Since the agents' default context rose to 262144 (ac62cd3b), Qwen4-35B-A3B on a 16 GB card was in that case.

**Evidence** (Qwen4-35B-A3B Q4_K_M, RX 6800, `-c 262144 --kv-first on`, both prefix caches off, `dllm run`, 256 greedy tokens a reply, two replies at each fill; code: reprint a C# file with a rename, then the edits as JSON tool calls; prose: two essays). "GPU head" ran at `-c 81920`, where the plan places it (3131 slots at the start against 3304), so it stands for the head's cost at these fills, not in a nearly full 256K context. tok/s, one figure per run:

| | CPU head (before) | none | GPU head |
|---|---|---|---|
| Code 16K, prefill | 915, 982 | 1319, 1370 | 1282, 1275 |
| Code 16K, decode, first reply | 38.1, 44.8 | 47.5, 48.3 | 56.2, 56.8 |
| Code 16K, decode, second reply | 46.0, 52.9 | 52.8, 52.7 | 66.3, 66.5 |
| Code 64K, prefill from 17K | 1042 | 1586 | 1503 |
| Code 64K, decode, both replies | 48.3, 50.3 | 47.0, 47.3 | 59.4, 60.6 |
| Prose 16K, prefill | 1045, 1003 | 1440, 1390 | 1372, 1483 |
| Prose 16K, decode, first reply | 45.8, 52.1 | 53.3, 54.4 | 51.9, 56.8 |
| Prose 16K, decode, second reply | 47.2, 52.4 | 53.6, 55.8 | 53.2, 57.3 |

- Acceptance was 97-100% on code in every arm, and 47-62% on prose with the GPU head.
- The CPU head prefilled 27-34% slower, and `auto` hardly used it: 3-16 speculative steps in 10 of 12 replies, whatever the acceptance. Where it did speculate (70 steps) it decoded 52.9 against 52.7, and 58.3 against 50.9.
- `ctxbench --text docs`, 128 tokens, the same day: CPU head against `off` 1079 against 1556 tok/s to 16K and 1126 against 1631 from there to 64K; decode 44.7 against 49.1 at 16K, 50.5 and 42.8 against 53.5 at 64K.

**Not decided by estimated turn seconds.** That rule was considered. The speculative estimate of `auto` is the larger of the plain and the speculative speed, so it cannot show the loss measured here ([roadmap](roadmap.md#performance)).

**Saved conversations** move between engines with and without the head, in RAM and on disk: the identity does not name the head, a reader without one skips the draft rows, and one with a head drops what it lacks and runs the restored rows again without the trunk's features (only the drafts suffer).

**What would change it.** A CPU head that costs a prompt next to nothing. A lane that runs its `eh_proj` beside the GPU's next batch exists as a patch series (`artifacts/patches/mtp-lane`, on e7301eb5; its speed was never measured, its tests passed in part, and it is not in the repository). It would pay only where a CPU head stays: plans with CPU layers, and `on`.

## The draft head joins the plan without it
**Decision (2027-01-02).** With `--speculative auto`, the context and the prefill batch are those of `--speculative off`. Where that plan has its whole trunk on the GPU, the draft head is then added on the GPU (`PlacementSolver.WithDraftHead`) if

- it fits with the context full,
- it costs the expert cache at most 10% of the estimated plain decode speed with the context full (`MtpCacheTolerance`, 5% before), and
- `auto:agents` still reads a context past 64K within its 600 s.

Otherwise there is no head and the plan is exactly the one of `off`. The one exception is a longer context: the search of before, with the head in the plan and the limit of 5%, still runs, and where it reaches further its plan is taken whole.

**Why the longer context.** A long conversation is worth more to an agent than a few percent. The rules of a context measure it against the plan at 4096 tokens, which the head makes slower, so with the head in the plan they allow more: 236K against 128K on 12 GiB with 16 GiB of RAM (`agents`), 64K against 32K on 8 GiB with 16 GiB (`auto`). The price on the first: a short chat is estimated 8% slower than at 4096 tokens without a head (43.3 against 46.9 tok/s), where the rule that stops `off` allows 5%. `--speculative off` keeps its 128K there, which comes from plain `auto`, has no such rule and is estimated at 42.5. So on the same card `auto` and `off` can both run without a head and still have different contexts: `auto` also takes what the rules allow against the slower 4096-token plan that has the head. The cache the head shrinks keeps its super-batches: their 5% share (`AutoSuperBatchCacheShare`) is taken of the cache as it was without the head. `--speculative on` and trunks with CPU layers are planned as before: with the head from the start and a limit of 5% (`MtpPlannedCacheTolerance`).

**Why.** A few percent of plain speed are given up for 18-28% on repetitive text, which is what agents write ([the measurement](#no-cpu-draft-head-beside-a-gpu-trunk)). For the same reason the decode rule of `auto` for a full context (75%, or 7.5 ms a token) is not checked again with the head, which can decode up to 10% slower than it allows.

**Evidence** (Qwen4-35B-A3B Q4_K_M, RX 6800, 14.1 GiB of usable VRAM, 25.5 GiB of RAM free, `-c 262144 --kv-first on`, both prefix caches off, the batch and context the same in both arms; 2914 slots at the start with the head, 3300 without). `dllm run` as in [the measurement above](#no-cpu-draft-head-beside-a-gpu-trunk), and `ctxbench` over this repository's C# files, 256 tokens at each point. One run each, the head's first; tok/s:

| | `off` | GPU head | |
|---|---|---|---|
| Code 16K, decode, both replies | 48.5, 51.8 | 57.0, 68.1 | +17%, +31% |
| Code 64K, decode, both replies | 46.3, 55.0 | 47.2, 52.8 | +2%, -4% |
| Prose 64K, decode, both replies | 51.0, 46.2 | 51.6, 45.3 | +1%, -2% |
| `ctxbench` decode at 64K, 128K, 192K, 250K | 47.8, 44.2, 37.8, 36.9 | 51.2, 42.0, 42.3, 43.7 | +7%, -5%, +12%, +18% |
| Code, prefill to 17K | 1360 | 1265 | -7% |
| Code, prefill from 17K to 68K | 1582 | 1401 | -11% |
| Prose, prefill to 57K | 1414 | 1558 | +10% |
| `ctxbench` prefill, the four segments | 1228, 1200, 1179, 1075 | 1154, 1151, 1115, 1053 | -6%, -4%, -5%, -2% |

- The gain on code is uneven: clear at 16K and at 192K and 250K, about nothing at 64K and 128K. The replies at 64K were short (71 to 191 tokens, other texts in the two arms) and had 69-74% of their drafts accepted, against 100% at 16K.
- The code segment from 17K to 68K missed the limit set before the run (prefill at most 10% slower), so it was repeated, `off` and the head in turn, `off` first: 1426, 1593, 1592 against 1509, 1511, 1510. The pairs are -11% (the first run), +6%, -5% and -5%, on average -4%. The first repeat of `off` still ran on a cold file cache (972 to 17K, 1368-1376 later); without that pair the average is -7%. The warm repeats say 5%.
- The same repeats decoded the code reply at 16K at 57.5-57.6 against 48.4-48.8, and the one at 64K at 47.5-53.0 against 43.5-49.5, with the two warm pairs at +3% and +8%.
- A turn of 2000 new tokens and a reply of 400, from these rates: 9.7 s without and 8.5 s with the head at 16K, 10.7 and 11.3 s at 128K, 12.7 and 11.1 s at 250K.
- 255K tokens of code were read in 228 s with the head (1118 tok/s) and 218 s without (1170).
- Not measured: speculation off with the head loaded near 250K, so the cost of the plain steps alone is unknown there; other cards, which have only the estimates below.

**Plans that change** (Qwen4-35B-A3B with `--speculative auto`, estimates on synthetic cards with 1 to 24 GiB of usable VRAM and 16 or 24 GiB of RAM; context, batch, head, then tok/s of plain decoding with the context half full / prefill of a cold 20K prompt). "Before" already has no CPU head; without the head, `off` gives the same context and batch as "after":

| Usable VRAM, RAM | Context | Before (5%, head planned with the rest) | After |
|---|---|---|---|
| 7 GiB, 16 | `auto` | 32K b1024 none, 28.6 / 587 | 32K b1024 GPU, 26.3 / 498 |
| 7 GiB, 16 | `agents` | 64K b256 none, 29.2 / 232 | 64K b256 GPU, 26.4 / 205 |
| 7 GiB, 24 | `auto` | 32K b1024 none, 35.5 / 587 | 32K b1024 GPU, 33.2 / 498 |
| 7 GiB, 24 | `agents` | 64K b512 none, 35.4 / 376 | 64K b512 GPU, 33.6 / 300 |
| 8 GiB, 24 | `auto` | 64K b2048 none, 36.5 / 903 | 64K b2048 GPU, 33.5 / 800 |
| 10 GiB, 16 | `auto` and `agents` | 128K b1024 none, 33.2 / 692 | 128K b512 GPU, 30.1 / 1087 |
| 10 GiB, 24 | `auto` and `agents` | 128K b2048 none, 35.6 / 985 | 128K b512 GPU, 37.0 / 1164 |
| 12 GiB, 16 | `auto` | 128K b1024 none, 36.4 / 1307 | 128K b1024 GPU, 33.9 / 1231 |
| 12 GiB, 24 | `auto` | 128K b1024 none, 41.9 / 1396 | 128K b1024 GPU, 40.0 / 1316 |
| 14.1 GiB, 16 | `auto` | 128K b1024 none, 41.9 / 1350 | 128K b1024 GPU, 39.4 / 1275 |
| 14.1 GiB, 16 | `agents` | 256K b1024 none, 37.5 / 1344 | 256K b1024 GPU, 32.9 / 1257 |
| 14.1 GiB, 24 | `agents` | 256K b256 none, 43.4 / 1186 | 256K b1024 GPU, 39.6 / 1376 |
| 16 GiB, 16 | `auto` | 128K b512 GPU, 48.7 / 1346 | 128K b1024 GPU, 44.6 / 1339 |
| 16 GiB, 16 | `agents` | 256K b512 none, 44.2 / 1312 | 256K b512 GPU, 40.7 / 1240 |
| 16 GiB, 24 | `agents` | 256K b1024 none, 46.8 / 1526 | 256K b1024 GPU, 44.1 / 1437 |
| 20 GiB, 16 | `agents` | 256K b2048 none, 52.6 / 1680 | 256K b1024 GPU, 50.5 / 1533 |
| 20 GiB, 24 | `agents` | 256K b512 GPU, 52.3 / 1414 | 256K b1024 GPU, 50.5 / 1533 |
| 24 GiB, 16 | `agents` | 256K b1024 GPU, 56.4 / 1586 | 256K b2048 GPU, 55.1 / 1658 |
| 24 GiB, 24 | `agents` | 256K b1024 GPU, 56.4 / 1586 | 256K b2048 GPU, 55.1 / 1658 |

- Half full, plain decoding loses up to 12% (14.1 GiB with 16 GiB of RAM), since the limit is applied with the context full, and the batch of `off` can cost slots too.
- No context gets shorter.
- Trunks with CPU layers, `on`, `off` and Qwen3.5-0.8B keep their plans. The Qwen3.5-9B and 35B-A3B files here have no MTP layer.

**Rejected: a limit alone.** At 8%, with the context and the batch chosen with the head in the plan, Qwen4-35B-A3B kept the head at 262144 tokens on 14.1 GiB of VRAM by less than 0.1 point, so the free RAM of the day decided. A higher limit changed more than the head: at 9% `auto` went from 64K to 32K on 8 GiB, and at 10% a 16 GiB card with 16 GiB of RAM got a larger batch and a slower decode without getting the head.

**What would change it.** A measured loss on ordinary prose, or with the context nearly full, where the head costs the most slots.

## Prefill batch chosen by the planner
**Decision (2026-12-10, upload-bound plans 2026-12-21).** A GPU plan takes the largest of 512, 256 and 128 tokens per prefill step that keeps the 128-token plan's layers, head and expert mode and 98% of its decode estimate; the CPU keeps 256. A plan whose prefill uploads the routed experts per batch (an expert cache, or CPU experts with prefill slots) also weighs 1024, 2048 and 4096: of the batches that keep the layers, head and expert mode and 97% of the best decode estimate among them, the one with the shortest estimated turn (a 20K-token prompt from position 0 plus 256 decoded tokens).

**Why.** Dense prefill barely depends on the batch past 512. MoE prefill in Cache mode is bound by the expert uploads: each batch copies the distinct experts its tokens pick, about two thirds of a layer's experts at 512 tokens and nearly all at 4096, so a larger batch copies far fewer bytes per token. Its price is scratch VRAM taken from the expert cache, which is what the decode tolerance bounds.

**Evidence: the sweep** (`--debug prefill-batch=N`, master 937dbcf, RX 6800, 2026-12-21; **another program held 4.4 GiB of VRAM**, 11.5 GiB physically free, so slot counts are lower than on a clean card). Bench prompt: `bench.ps1 -Mode chat -Runs 3 -Tokens 256` (486 tokens, one batch from 512 up), default context. ctxbench: `--points 4K,16K --decode 64`, one run, segment prefill tok/s; slots and VRAM as ctxbench's load printed them (its context is 16.6K, so the scratch is smaller than at the default context).

| Model | Batch | Bench prefill | ctxbench 0→4K | ctxbench 4K→16K | Slots | VRAM |
|---|---|---|---|---|---|---|
| Qwen3-8B | 128 / 256 / 512 | 974 / 1021 / 1057 | 815 / 850 / 879 | 360 / 368 / 373 | - | 4.6 GiB |
| Qwen3-8B | 1024 / 2048 / 4096 | 1055 / 1055 / 1025 | 885 / 782 / 884 | 374 / 374 / 371 | - | 4.7 / 4.9 / 5.3 GiB |
| Qwen3-30B-A3B | 128 / 256 / 512 | 168 / 220 / 289 | 153 / 298 / 343 | 176 / 249 / 313 | 3070 / 3060 / 3040 | 7.7-7.8 GiB |
| Qwen3-30B-A3B | 1024 / 2048 / 4096 | 297 / 299 / 298 | 622 / 798 / 906 | 364 / 409 / 421 | 2999 / 2917 / 2756 | 7.8 / 8.7 / 8.6 GiB |
| Qwen3.5-35B-A3B | 128 / 256 / 512 | 141 / 183 / 225 | 119 / 280 / 230 | 179 / 258 / 387 | 4186 / 4167 / 4127 | 7.7 GiB |
| Qwen3.5-35B-A3B | 1024 / 2048 / 4096 | 236 / 242 / 244 | 608 / 850 / 1058 | 614 / 803 / 964 | 4046 / 3886 / 3582 | 8.5-8.6 GiB |
| Qwen4-35B-A3B | 128 / 256 / 512 | 131 / 182 / 246 | 117 / 256 / 297 | 170 / 237 / 362 | 2342 / 2323 / 2284 | 7.6 GiB |
| Qwen4-35B-A3B | 1024 / 2048 / 4096 | 217 / 252 / 248 | 546 / 802 / 927 | 638 / 887 / 1090 | 2205 / 2048 / 1746 | 8.6 / 9.4 / 9.4 GiB |

At the default contexts the scratch grows faster than at ctxbench's: `dllm plan` gives Qwen4-35B-A3B (131072) 382 MiB of scratch at 512 and 2325 MiB at 4096 (2255 → 1585 slots, decode estimate 31.6 → 27.8 tok/s), Qwen3.5-35B-A3B (65536) 225 → 1179 MiB (43.0 → 40.3), Qwen3-30B-A3B (8192) 153 → 941 MiB (55.1 → 50.4). Decode in the sweep did not follow the batch: the 64 decoded tokens at 16K moved by 30% between runs of the same batch (below).

**Evidence: the rule** (same machine and conditions; `bench.ps1`, master against the new rule, alternating; ctxbench `--points 16K --decode 128 -Runs 3`, chat `-Runs 5`). On this machine the rule chose 1024 for all three at their default contexts and at ctxbench's 16.6K (Qwen4-35B-A3B with `--speculative off` at 131072 keeps 512: its larger scratch at that context costs more than 3%). The bench prompt rows of Qwen4-35B-A3B ran at 2048, chosen by an earlier version that measured the 3% against the smallest batch's estimate, which the MTP head's placement made the lower one.

| Model | ctxbench prefill to 16K | Bench prompt prefill | Bench prompt decode |
|---|---|---|---|
| Qwen3-30B-A3B | 322 → 393 (+22%) | 297 → 297 | 52.5 → 60.6 |
| Qwen3.5-35B-A3B | 402 → 603 (+50%) | 247 → 246 | 48.2 → 47.3 (noise) |
| Qwen4-35B-A3B | 395 → 616 (+56%) | 248 → 249 | 36.7 → 36.9 |

A first version without the decode tolerance took 4096 everywhere: prefill to 16K 329 → 487 (Qwen3-30B-A3B), 399 → 990 (Qwen3.5-35B-A3B) and 388 → 1061 (Qwen4-35B-A3B), but the bench prompt's decode on Qwen3.5-35B-A3B fell 10% (46.1 → 41.5, separated ranges), more than its estimate (−6%).

At 127K (one ctxbench segment of 130,048 tokens, Qwen4-35B-A3B, `--speculative off`), 512 prefilled at 381 tok/s and a forced 2048 at 711 (1958 slots against 2249; decode 22.0 and 23.9 tok/s over 32 tokens). With the MTP head loaded (`--speculative auto`, the default) the rule takes 1024 there: 231 tok/s on master, 275 with 1024 (the head's own prefill costs about 40% at this length, on both). The 128K needle test passed at 1024 (prefill 211 tok/s on the shared card), as did the 16K and 32K needle tests and `dllm dev parity` of Qwen4-35B-A3B at 2048 and 4096 (c256: top-1 96.1%, median KL 4.3e-4; c3072: top-1 97.1% and 97.0%, median KL 1.0e-5 and 1.2e-5).

**Decode at 16K was not measurable on the shared card.** With 4.4 GiB held by another program, every load of the 35B models, master and new alike, at every batch, had one or two expert-cache pages placed in system memory; the memory governor dropped them and grew them back at times that vary from run to run, and ctxbench's decode hit rate at 16K came out at either about 74% or about 90% (Qwen3.5-35B-A3B at 1024: 35 and 38 tok/s at 74%; at 512 and 4096: 50 and 52 tok/s at 90%). The decode columns above are the bench prompt's, where the ranges were tight. The same three models beside another process holding 4.4 GiB placed no page in system memory on 2026-12-22, with the weights in 64 MiB buffers ([KV cache in tiled buffers](#kv-cache-in-tiled-buffers), evidence).

**Evidence: the 3% on a clean card (2026-12-22).** With today's defaults (super-batches, the copy queue and route-ahead), the planner's batch against forced ones (`--debug prefill-batch=N`): ctxbench `--text docs --speculative off --decode 64 --points 2K,8K,16K,32K,64K`, context 65968, a warm-up run, then the three arms alternated three times; segment prefill and decode at each point, tok/s, the range of the three runs.

| Model | Batch (slots) | 0 → 2K | 2K → 8K | 8K → 16K | 16K → 32K | 32K → 64K | Decode at 2K / 8K / 16K / 32K / 64K (median) |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 1024, the rule's (3282) | 774-780 | 1389-1395 | 1478-1481 | 1443-1445 | 1379-1381 | 38.9 / 43.7 / 40.4 / 40.8 / 38.4 |
| | 2048 (3114) | 702-713 | 1351-1354 | 1563-1569 | 1529-1534 | 1447-1454 | 38.7 / 42.0 / 38.8 / 37.3 / 37.5 |
| | 4096, batch-major (2806) | 696-714 | 1231-1233 | 1369-1373 | 1361-1364 | 1256-1293 | 37.9 / 40.7 / 38.0 / 37.4 / 37.1 |
| Qwen3.5-35B-A3B | 1024 (5857) | 801-805 | 1478-1479 | 1177-1179 | 820-821 | 509 | 50.2 / 58.2 / 52.2 / 45.8 / 44.1 |
| | 2048, the rule's (5711) | 695-768 | 1523-1526 | 1262-1264 | 863-864 | 524 | 49.1 / 56.8 / 51.7 / 45.4 / 43.9 |
| | 4096, batch-major (5411) | 762-767 | 1472-1473 | 1245-1249 | 857 | 519 | 47.2 / 54.3 / 49.6 / 43.5 / 42.8 |

The threshold stays at 3%. Qwen4-35B-A3B at 2048 prefills 5-6% faster from 8K on (3% slower below it) but decodes 4% slower on average over the five points (8.6% at 32K), where its estimate says 2.5% (38.5 against 39.5 tok/s) and the rule's reference against the best batch 3.75%: the scratch costs decode more than the estimate, as it did on the shared card (Qwen3.5-35B-A3B at 4096, estimate -7%, measured -10%), so a looser threshold would trade a few percent of long-prompt prefill for decode on every turn. Its 20K-token reference turn would be 0.4 s shorter at 2048 (0.7 s of prefill saved, 0.3 s of decode lost), and every later turn of the conversation pays the slower decode. At its default context of 131072 with the MTP head (`--speculative auto`), 2048 would also move the head to the CPU, which the rule excludes anyway. On Qwen3.5-35B-A3B the rule's 2048 is the right choice: 3-7% more prefill than 1024 past the first segment for 1-2% of decode, while 4096 loses on both. A batch-major 4096 loses to the super-batches of 2048 on both models, since its single sub-batch has no route-ahead to hide the uploads behind (the estimate now knows this, [Prefill estimate](#prefill-estimate)).

**On an 8 GB card** (`hog-vram=8G`, 2026-12-22: 6.2 GiB usable beside the desktop's 0.9 GiB). The rule takes 1024 for Qwen3-30B-A3B: 1406 expert slots against 1454 at 512 (the scratch grows from 157 to 297 MiB with the super-batch's hidden states), an estimate 0.6% lower. Measured against `prefill-batch=512` (ctxbench `--points 2K,8K --decode 64`, 3 runs alternating): prefill +3% to 2K and +8.7% to 8K (853 → 927 tok/s), decode -3.9% at 2K and -3.5% at 8K (27.2 → 26.1, 24.1 → 23.2); the bench prompt decodes 34.3 against 35.1 with master 937dbcf's 512. The 20K-token turn still favours 1024 (an 8K prompt saves 0.77 s, 256 decoded tokens cost 0.41 s), so the rule stays, and the small-card row of the [performance table](design.md#performance-measured) decodes 2-4% below a 512-token plan by this choice.

**What would change it.** A clean card (more slots, so a larger batch costs a smaller share and the rule takes larger batches), layer-major super-batches that keep the scratch at 512 (the next step for MoE prefill), or a decode measurement that shows the 3% costing more. Super-batches came the same day ([Super-batches on by default](#super-batches-on-by-default)); they run over the batch this rule chooses, which was left as it is.

## Context and prefill batch weighed on a short turn
**Decision (2026-12-22).** With `--context auto` and `prefill-batch=auto` (both defaults), each candidate context gets the batch the batch rule takes there, and a context above 4096 must also keep 75% of the speed of a short reference turn on the 4096 plan at its batch (since 2027-01-02 or add at most 7.5 ms for each token it decodes): the batch rule's turn (a cold prompt from position 0, then 256 decoded tokens) with the prompt cut to 4,095 tokens, so every candidate holds it, and the decode estimated at the turn's keys. Otherwise the next smaller doubling is tried, down to 4096 (`PlacementSolver.ChooseContextAndBatch`). The note on `dllm plan`'s `Context:` line gives both turns and what the decode rule alone would have taken.

**Why.** The context rule solves its candidates at batch 256 and looks at decode only; the batch rule then keeps the expert mode at that context. On a small card the larger KV leaves a slot cache only a small batch: Qwen3-30B-A3B at `hog-vram=12G` (a 4 GB card, 2.07 GiB usable) kept 8192 with batch 256, since at 512 its plan computes the experts on the CPU, and prefilled at 170 tok/s where 4096 at 512 prefills 290 ([Decode copies on the copy queue](#decode-copies-on-the-copy-queue)). The turn weighs the two on what a context costs a prompt that fits both; with the KV lent to the cache a short turn decodes about the same at either, so what it measures is the batch the context leaves. The share is the context rule's own: a larger context may slow a short turn by a quarter, as it may slow decode with the context full. 4096 is the documented floor of `auto`, so 8192 was no promise.

**Evidence** (RX 6800, 2026-12-22; `bench.ps1` alternating, 3 runs, medians: the chat prompt (486 tokens, 256 greedy tokens) and `ctxbench --points 3800 --decode 256`; `--speculative off`; each arm's context and batch forced to its plan's; "old" is 0237289, the plan before the CPU-expert estimate of 78489bf; turn = prompt / prefill + 256 / decode):

| Model, hog | Plan | Bench prefill / decode, turn | 3.8K prefill / decode, turn | Est. 4K turn |
|---|---|---|---|---|
| Qwen3-30B-A3B, 12G | old: 8192 / 512, CPU experts (44 prefill slots) | 307 / 23.1, 12.7 s | 342 / 22.6, 22.4 s | about 20.9 s |
| | current: 8192 / 256, cache (194 slots) | 170 / 28.4, 11.9 s | 181 / 26.6, 30.6 s | 27.6 s |
| | **new: 4096 / 512, cache (170 slots)** | 292 / 28.2, 10.7 s | 286 / 27.1, 22.7 s | 18.6 s |
| | not chosen: 4096 / 1024 (136 slots) | 280 / 27.3, 11.1 s | 443 / 26.2, 18.3 s | about 14.9 s |
| Qwen4-35B-A3B, 6G (8.3 GiB) | current: 131072 / 512, no super-batch | 256 / 43.8, 7.7 s | 370 / 45.6, 15.9 s | 17.2 s |
| | **new: 32768 / 1024, super-batches (old's plan)** | 253 / 45.0, 7.6 s | 1128 / 45.6, 9.0 s | 9.4 s |
| Qwen4-35B-A3B, 10G (4.3 GiB) | old: 32768 / 512, CPU experts | 74 / 29.0, 15.4 s | 89 / 28.9, 51.8 s | |
| | current: 16384 / 256, cache | 158 / 32.6, 10.9 s | 179 / 31.6, 29.3 s | 28.2 s |
| | **new: 8192 / 512, cache** | 243 / 31.9, 10.0 s | 269 / 31.0, 22.4 s | 20.2 s |
| Qwen3.5-0.8B, 13G (1.1 GiB) | current = old: 32768 / 256, 23 of 24 layers | 699 / 20.9, 13.0 s | 1083 / 20.6, 15.9 s | 4.1 s |
| | **new: 4096 / 128, every layer and the head** | 612 / 20.9, 13.0 s | 2067 / 16.8, 17.1 s | 1.6 s |

- Qwen3-30B-A3B at 12G: the new plan's turns are 9% (bench) and 26% (3.8K) shorter than the current one's, and its decode 21% faster than the old plan's, whose 3.8K turn is 1.3% shorter (its CPU experts prefill 342 tok/s against the cache's 286). The prefill estimate is high for these small caches (421 tok/s at 4096 / 512, measured 286; 415 for the old plan, measured 342), which is why the estimate puts the new plan ahead of the old by more than it is. Batch 1024 at 4096 would beat both by 18-20% on the 3.8K turn for 2.6-3.5% of decode, but its estimate is 3.4% under 512's and 5.6% under the best, past the batch rule's 3% ([roadmap](roadmap.md)).
- Qwen4-35B-A3B at 6G: at 131072 the scratch leaves the cache no super-batch, so a 3.8K prompt prefilled at a third of the speed; the rule goes back to the pre-78489bf plan.
- Qwen3.5-0.8B at 13G moves because the floor at batch 128 fits every layer and the head (the context rule's floor, at 256, had 23 of 24): estimated 309 against 82 tok/s. Measured, both plans decode at 17-21 tok/s, a quarter of the old estimate or less, under that hog: the plans there are not what runs, and the new one, with more of the model in VRAM, decodes 18% slower. Golden plans show the same move for Qwen3.5-9B on the 6 GiB machine (32768 / 512 with 31 of 32 layers to 4096 / 128 with all of them, estimated 69 against 25 tok/s).
- Unchanged: every model on the RX 6800 at `hog-vram=0`, 4G and 8G (Qwen3-0.6B, 8B, 30B-A3B, Qwen3.5-0.8B, 9B, 35B-A3B, Qwen4-35B-A3B), where the turns of the decode rule's contexts are within 0-16% of the floor's; at 14G every plan is CPU-only. In the golden plans, the 1 GiB and 2 GiB machines keep the context rule's choice; Qwen4-35B-A3B moves on the 6 GiB machine (65536 / 256 to 32768 / 512) and the 10 GiB one (131072 / 512, without super-batches, to 65536 / 1024).

**Follow-ups (2026-12-22, after the small-cache prefill refit, [Prefill estimate](#prefill-estimate)).**
- The batch rule's 3% decode tolerance stays. With the refit the estimate ranks Qwen3-30B-A3B's 12G batches as measured: a 4,095-token turn 23.5 s at 512 and 18.6 s at 1024 estimated; a 3.8K turn 23.6 and 18.8 s measured (`bench.ps1 -Mode ctx -Points 3800 -Decode 256`, 3 runs: prefill 274 and 430, decode 26.3 and 25.6). But the bench prompt's turn is 9% shorter at 512 (11.1 against 12.1 s: prefill 294 and 255, decode 27.2 and 25.2), and 1024's decode estimate is 4.1% under 512's: a rule that took the reference turn alone would trade every short turn and every decoded token of a conversation for the first long prompt. On the three MoE models at `hog-vram=0`, 8G, 10G and 12G (Qwen3-30B-A3B, Qwen3.5-35B-A3B, Qwen4-35B-A3B) the rule's batch is the reference turn's best or within 3% of it everywhere else.
- Qwen3.5-0.8B at 13G and Qwen3.5-9B (explained since: a large buffer is refused with more free than a small one needs, [Weights in buffers of 64 MiB, the largest first](#weights-in-buffers-of-64-mib-the-largest-first)): Windows demotes once all processes hold about 14.5 GiB of the RX 6800's 15.95, wherever the memory is held (this process's hog or another program's), while the plan is bounded by the DXGI budget it read before loading (15.20 GiB with the card idle, 14.59 once it is full) and by the physically free VRAM less 816 MiB. The 0.8B's 1.07 GiB decodes 308 tok/s at 14.54 GiB in all and 17 at 14.65; Qwen3-0.6B 275 at 14.38 and 21 at 14.68; Qwen3-8B 75 at 14.04 and 20 at 14.63. Qwen3.5-9B at `hog-vram=9000M` (5.5 GiB usable) is the golden 6 GiB machine's move on the card: 4096 / 128 with every layer and the head (estimated 69 tok/s) against the decode rule's 32768 / 512 with 31 layers (25): measured, the new plan is demoted (0.8 GiB) and slower on both turns, bench 21.2 against 12.5 s (prefill 682 and 295, decode 12.5 and 23.7), 3.8K 24.9 against 21.4 s (892 and 379; 12.4 and 22.5). A planner bound at 90.5-91.5% of the card less what all processes hold fixed those (at 90.5%: 0.8B at 13G 54 tok/s, 0.6B at 13.3G 87, 8B at 9.2G 31; at 91.5% the 9B at 9000M keeps 31 layers) but moved 23 of 44 dense plans probed (Qwen3-0.6B, 8B, Qwen3.5-0.8B, 9B at 0 to 13G), all from 8G up, among them plans that measured fine over the cliff (Qwen3.5-9B at 9.7G, 15.08 GiB in all: 22.4 tok/s, at 90.5% 15.7 with 27 layers instead of 31), so it is not in. What is in: a layer rebuild for demoted dense weights (`memory-rebuild=on`) now plans with the demoted bytes left free, and its VRAM cap counts an in-process hog ([design-memory](design-memory.md#layer-rebuild)): Qwen3.5-0.8B at 13G went 16.6 → 58.8 tok/s after one rebuild to 17 layers, Qwen3.5-9B at 9000M 12.3 → 23.5 after one to 31 layers, the old plan's speed; before, both rebuilds were refused ("the plan for the free memory keeps every layer"). `memory-rebuild` stays off by default ([roadmap](roadmap.md)).

**What would change it.** A prefill estimate that holds for small caches, so the turn would rank the old and the new plan at 12G as measured; a batch rule that takes 4096 / 1024 there; or plans that should hold a long context even at the price of the short turns (the agent's `auto:N` already does: it is not changed).

## Super-batches on by default
**Decision (2026-12-21).** `super-batch=auto` is the default: a plan with every layer on the GPU whose MoE experts go through a VRAM slot cache (or prefill-only slots) runs long prompts layer by layer over 4096 tokens in the batches the planner chooses ([design](design.md#moe-expert-cache)). The sub-batches' hidden states come out of the expert cache, and only when they take at most 5% of it; the batch rule stays as it is.

**Why.** A super-batch uploads a layer's experts about once per 4096 tokens while the scratch stays at one batch, so the prefill gains of a 4096-token batch come without its scratch. The logits are the batch-major ones bit for bit: `dllm dev parity` gave identical reports with and without super-batches on Qwen4-35B-A3B, Qwen3.5-35B-A3B and Qwen3-30B-A3B (c3072 in batches of 512 with super-batches of 4096: top-1 96.48%, 97.52% and 98.57%; c256 in batches of 64 with super-batches of 256), the 16K and 32K needle tests passed with `DLLM_DEBUG=super-batch=4096`, and the 128K needle test of Qwen4-35B-A3B passed with the defaults (batches of 2048 in super-batches of 4096, the MTP head loaded: 130,974 tokens prefilled at 289 tok/s from a cold start, against 211 at 1024 batch-major on the shared card).

**Evidence** (RX 6800, clean card; ctxbench `--text docs --speculative off --decode 64`, a warm-up run, then off and on alternated twice; the planner's batch: 1024 for Qwen4-35B-A3B at its ctxbench context of 65824, 2048 for the others at 16600):

| Model | Prefill to 16K | Prefill 16K → 64K | Decode at 16K | Decode at 64K |
|---|---|---|---|---|
| Qwen4-35B-A3B | 742 → 1147 (+55%) | 674 → 1096 (+63%) | 50.0 → 49.5 | 40.3 → 39.1 |
| Qwen3.5-35B-A3B | 1040 → 1180 (+13%) | | 56.5 → 56.2 | |
| Qwen3-30B-A3B | 596 → 623 (+5%) | | 40.2 → 40.1 | |

The CPU profile of Qwen4-35B-A3B's prefill to 16K: batch-major spends 38% resolving experts (reading the misses) and 36% in the upload memcpy (10.9 s), waiting for the GPU 22%; with super-batches the memcpy takes 3.9 s and waiting for the GPU is the largest share (46%, resolve 26%, memcpy 24%). Qwen3-30B-A3B waits for the GPU 57-60% either way: with 4068 slots for its 6144 experts and batches of 2048 its prefill is bound by the GPU, not the uploads, which is why it gains least.

Size: 8192 matched 4096 on Qwen4-35B-A3B (1148 and 1100 tok/s) and Qwen3.5-35B-A3B (1180), and gave Qwen3-30B-A3B 644 (+8%) with its decode 2% lower in both rounds; 4096 stays. A plain batch of 512 under super-batches of 4096 prefilled slower than the planner's batch (single runs: Qwen4-35B-A3B 1111 against 1180 at 1024, Qwen3.5-35B-A3B 1025 against 1177 at 2048, Qwen3-30B-A3B 568 against 622): the larger batch still runs the GEMMs and attention more efficiently, and the planner's decode tolerance already bounds what its scratch costs, so the batch rule was left alone. Taking the hidden states from the scratch reservation instead of the cache cost small cards GPU layers, the prefill-only slots of Qwen3-30B-A3B on 2 GB and half of Qwen4-35B-A3B's context on 4 GB (`GoldenPlanTests`); from the cache it costs 1-3% of the slots and about 1% of a decode estimate.

**Measurement note.** The first runs after switching models read the experts from the SSD (Qwen4-35B-A3B's 35 GB file does not fit the 32 GB of RAM, and two models evict each other's page cache): a 2K point at 60-70 tok/s marks such a run, which is why every comparison above follows a warm-up.

**What would change it.** Route-ahead (overlapping a sub-batch's resolve and uploads with the GPU's work on the next) should raise the gain on Qwen4-35B-A3B further; a decode measurement that shows the 1-3% of slots costing more than the estimate; a card where the planner already takes 4096-token batches (then super-batches add nothing and auto leaves them off).

## Prefill estimate
**Decision (2026-12-21, refit 2026-12-22, small caches 2026-12-22).** The plan's prefill estimate models what runs: the attention kernel the runtime picks for each batch (tiled, grouped, per-head, DirectML, Qwen4's sparse layers), expert uploads once per layer and upload group (a batch, or a super-batch of 4096) of the distinct experts the group touches less those the cache kept, a cache too small to keep a layer's experts between batches streaming them batch by batch, hidden behind the group's GEMMs where they run on the copy queue (more so with route-ahead), the batch the plan chose, a fixed route readback per MoE layer and batch, the MTP head's layer (attending as its kind does, on the GPU in groups of 256 rows), and an empty cache for the first request after a load. It is built from the finished plan (`PlacementSolver.PrefillOf`), its constants live in `PrefillConstants.Fitted`, and `dllm plan` prints it from position 0 at 512, 4K, 16K, 64K and the context, with the term that bounds each ([design](design.md#planner-and-calibration)).

**Why.** The earlier estimate (GEMM at twice the calibrated rate, every attention at 0.35 of it, one upload per batch) was fitted before tiled attention, super-batches and upload-bound batches: it put Qwen3.5-35B-A3B and Qwen4-35B-A3B at 300-400 tok/s where they now prefill at 1000-1150, so every cache-mode MoE plan's agent fit said `Slow`, and the batch rule weighed batches by uploads the runtime no longer makes.

**Fit** (`PrefillEstimateFitTests`: 194 segments from the measurements of the last decisions and the clean-card baseline of 2026-12-22, each estimated by planning the run's model at its context, batch, super-batch, attention mode and measured slots on a 15.2 GiB RX 6800 with the measured rates; it fails when a segment leaves its tolerance). Tolerance 15% for the clean-card runs, 25% for runs on the shared card (another program held 4.4 GiB and the memory governor moved expert pages), 20% for Qwen4-35B-A3B at 512 without super-batches, whose 2K-4K and 4K-16K segments measured faster than its 16K-64K one, and 20% for the small-cache runs (single runs under a VRAM hog). The errors below are the current constants'.

| Runs | Segments | Error |
|---|---|---|
| Today's defaults on a clean card (2026-12-22, `d22`): Qwen3-8B and Qwen3-30B-A3B 0-32K, Qwen3.5-35B-A3B and Qwen4-35B-A3B 0-64K, each at the rule's batch, and the 35B models at forced batches (Qwen3.5-35B-A3B 1024 and 4096, Qwen4-35B-A3B 2048 and 4096) | 38 | -13% to +7% (Qwen4-35B-A3B past 2K -8% to -13%) |
| Small expert caches (`h22`, `hog-vram=0` to 12G, 2026-12-22): Qwen3-30B-A3B 139-4049 slots, Qwen4-35B-A3B 121-2023, Qwen3.5-35B-A3B 592-2740, at 128-2048 with and without super-batches, 0-1K and 1K-3.8K, and single batches from position 0 | 71 | -18% to +18% (58 within 10%, RMS 7.8%) |
| Qwen3-8B, tiled and grouped attention (design.md), 0-32K | 6 | -5% to +5% |
| Qwen3-8B, master baseline 0-32K and the batch sweep 128-4096, 0-16K | 16 | -4% to +9% |
| Qwen3-30B-A3B, super-batches off / 4096 / batch 512 (clean card), 0-16K | 6 | +5% to +8% |
| Qwen3.5-35B-A3B, same | 6 | -4% to -1% |
| Qwen4-35B-A3B, super-batches off / 4096 / 8192 / batch 512 (clean card), 0-64K | 17 | -17% to +8% (-7% to +8% without the batch of 512 batch-major) |
| The three MoE models after the batch rule (shared card), 8K-64K | 7 | 0% to +12% |
| The batch sweep 128-4096 of the three MoE models (shared card), 4K-16K | 18 | -15% to +13% |
| The bench prompt at 512 (486-497 tokens, fresh process) | 4 | -1% to +22% |
| Qwen4-35B-A3B, one 127K segment at 512 / 2048, with and without the MTP head (shared card) | 4 | -2% to +19% |
| Qwen4-35B-A3B with the MTP head on the CPU, 0-16K and 16K-64K (clean card, 2026-12-21) | 2 | +1% to +13% |

The fitted values: dense GEMMs at 2.0 times the calibrated rate times rows / (rows + 7); routed experts at 3.4 times it times rows / (rows + 17), rows the picks per expert; 1 ms per MoE layer and batch for the route readback; uploads of the distinct experts a group touches less those the cache kept (below; until 2026-12-22 an even spread of 0.33 of the picks times 0.57 of the share the cache does not hold); attention shares from the kernel measurements (tiled 0.7 at head dim 64-128, 0.6 at 256; grouped 0.35, 0.49 for groups of 8; per-head 0.08; DirectML as the own kernel it replaces, measured faster where it runs; sparse 0.25); 120 FLOPs per Gated DeltaNet state float and token. The expert rate and the route readback were fitted to the clean-card runs at 512 against the planner's batches under super-batches (Qwen3.5-35B-A3B 1025 against 1178, Qwen3-30B-A3B 568 against 623, Qwen4-35B-A3B 1111 against 1146): without them the estimate gave larger batches half their measured advantage. Weak spots: Qwen3-30B-A3B at 128-256 (-11% to -15%), Qwen3.5-35B-A3B and Qwen4-35B-A3B at 512 on the shared card (+11%, +13%), Qwen4-35B-A3B at 127K with a batch of 2048 (+19%).

**The refit (2026-12-22).** Against the clean-card baseline of today's defaults the estimate was 9-19% low on Qwen3.5-35B-A3B and 19-27% low on Qwen4-35B-A3B from 2K to 64K (Qwen3-8B and Qwen3-30B-A3B within 7%): it added the expert uploads to the kernels' time, while the copy queue runs them beside the kernels and route-ahead gives the compute queue the later sub-batches' token mixers to run meanwhile ([Expert copies on a copy queue](#expert-copies-on-a-copy-queue-with-route-ahead)). A batch of 4096 with no super-batch, which has the copy queue but no route-ahead, was 8-16% low on both. The plan now records whether a load puts the uploads on the copy queue (`PlacementPlan.ExpertCopyQueue`: `copy-queue`, else `AdapterDefaults.CopyQueueFor`), and an upload group's uploads cost only what `CopyQueueOverlap` (0.22) of its GEMM time does not cover, or `RouteAheadOverlap` (0.36) in a super-batch of two or more sub-batches with route-ahead, whose first sub-batch's route readbacks are then hidden too. Priced against the GEMM time alone, not GEMM and attention: with attention in the cover, Qwen3-30B-A3B (attention-bound, the uploads already small) came out 15% fast at 2K-8K. The two shares were fitted by a coordinate search over all 124 segments (worst error over tolerance, then the RMS); the other constants did not need to move: the runs before the copy queue (`p2`, `p1`, `sweep`, `base`) are kept, estimated with neither the copy queue nor route-ahead, as they ran, and stay where they were. After the refit, today's runs are within -6% to +12% (Qwen4-35B-A3B -5% to +3% at the rule's batch, Qwen3.5-35B-A3B -6% to +3%, Qwen3-30B-A3B 0% to +12%, Qwen3-8B -5% to -2%), and the estimate orders the batches as measured (Qwen4-35B-A3B at 8K-16K: 2048 1482, 1024 1403, 4096 1354 tok/s estimated; 1567, 1479, 1371 measured). `dllm plan` on the RX 6800 now gives Qwen4-35B-A3B (131072, the head on the GPU) 16K from position 0 at 1380 tok/s where it said 1088 (1437 where it said 1132 with `--speculative off`), Qwen3.5-35B-A3B 1385 where it said 1181; the planner's batches on the machine are unchanged (1024, 2048, 2048 for Qwen3-30B-A3B). Plans: no GPU layers, head placement, expert mode, context, batch or agent fit changed on any golden machine; the MoE plans' fingerprints changed with their estimates.

**Small expert caches (2026-12-22).** On a small card the estimate was 24-59% high where the cache is small (Qwen3-30B-A3B at `hog-vram=12G`, 139-209 slots: 421 tok/s estimated at 4096 / 512, 263-286 measured; Qwen4-35B-A3B at 10G, 121 slots, +20% to +61%) and up to 3.5x under super-batches where the slots fall below the partition threshold (Qwen3-30B-A3B at 11G, 538 slots, 3.8K at 324 tok/s against 1143 estimated; at 10G and batch 2048, 725 slots, 675 against 1292). Two causes, both measured with ctxbench's new `prefillUploadedBytes`:
- Below 2 x layers x k slots (768 for Qwen3-30B-A3B, 640 for the 40-layer models) the cache is per-layer partitions (`GpuMoeShared.UsesPerLayerPartitions`): a layer's 3-4 slots cannot keep its experts from one batch to the next, so every batch uploads every distinct expert it picks, in passes of the layer's slots, and a super-batch keeps nothing either. The old model charged 0.57 of the share the cache misses and hid the copies behind the GEMMs; measured, the copies wait for the passes. The streaming model prices every batch's distinct experts less the layer's slots, a pass restart per slot-full (0.27 ms), no overlap.
- The experts a group touches: a batch of Qwen3-30B-A3B touches 60% of a layer's 128 experts at 128 tokens, 76% at 512, 83% at 1024 and 90% at 4096; Qwen4-35B-A3B 46%, 66% and 79% of 256 at 128, 512 and 1024 (uploads of single batches from position 0, at the models' mean expert sizes of 2.86 and 1.92 MB). A geometric popularity over a spread of 3000 gives both (`ExpertHitCurve.DistinctShare`); the even spread of 0.33 of the picks said 128 tokens touch 95% of Qwen3's experts. And a young cache of 500-1500 slots keeps fewer of a group's experts than its share of all experts: the kept share is 0.75 x the family's decode hit rate at that share, to the power 2.6, fitted to the warm segments' uploads and speeds (Qwen3-30B-A3B at 10G, 846 slots under super-batches: the 2.7K segment after the first 1K uploaded 13.2 GB, 4.8 MB a token, with 82% of its expert lookups hits).

The first group after a load uploads at 0.8 of the rate (`ColdUploadShare`: the memcpy maps the file's expert pages for the first time), and the copy queue's shares moved to 0.24 (batch-major) and 0.26 (route-ahead) with the larger uploads. Refit with a coordinate search over all 194 segments: the small-cache segments went from -19% to +253% (RMS 69% on Qwen3-30B-A3B, 30% on Qwen4-35B-A3B) to -18% to +18% (RMS 7.8%): Qwen3-30B-A3B at 12G from -19% to +59% to -3% to +5% (single batches from position 0 included), at 11G 324 tok/s now 315 estimated (-3%), Qwen4-35B-A3B at 10G from +20% to +61% to -12% to +9%. The price is Qwen4-35B-A3B on a full card past 2K, -8% to -13% where it was -5% to +3% (its uploads there are few and the route-ahead share fell), and the bench prompt of Qwen3.5-35B-A3B +22% (shared card, tolerance 25%). `dllm plan` on the RX 6800 at 12G now says 4K at 277 tok/s for Qwen3-30B-A3B (measured 263-286) where it said 422, Qwen4-35B-A3B at 10G 218 where it said 342 (measured 251-258).

Plans: on the RX 6800 at `hog-vram=0`, 4G, 6G, 8G, 9G, 10G, 11G and 12G, Qwen3-30B-A3B, Qwen3.5-35B-A3B and Qwen4-35B-A3B keep their context, batch, layers and slots, and no dense model moves (Qwen3-0.6B, 8B, Qwen3.5-0.8B, 9B at 0 to 13G; Qwen3.5-35B-A3B at 13G moved once in three runs, from the hog's noise). In the golden plans every MoE fingerprint and turn note changed, and three batches moved on estimated ties: Qwen4-35B-A3B on 8 GB with 8 GB of RAM 512 → 256 (both turns 32.8 s; decode bound by the SSD at 8.9 tok/s), the synthetic small MoE on 10 GB and 10 GB SATA at 16384 4096 → 2048 (13.7 s both) and the synthetic 30B MoE on 6 GB at 16384 1024 → 4096 (33.5 against 33.4 s). The synthetic 30B MoE no longer moves its context on any card size of `ContextBatchTests`' sweep: it moved at 2.75-3 GiB (8192 / 512 to 4096 / 512) on the old estimate's small-cache penalty, and 8192 keeps 75% of the reference turn now. The CPU-expert prefill is still about 2x high (Qwen3.5-35B-A3B at 12G 68 tok/s measured against 120-136, Qwen4-35B-A3B at 10G 78-84 against 167-171, part of it reading the 35 GB file from the SSD): [roadmap](roadmap.md).

**The MTP layer (2026-12-21).** It was priced over every key, densely; Qwen4's MTP layer is a QSA layer and runs the sparse kernel like the trunk's (the per-layer settings cover it at index n_layer), so it now attends as its kind does, and the GPU head's layer runs in its groups of 256 rows, each with a route readback. The CPU's QSA attention (selected keys and the indexer's scores) is priced at `CpuSparseShare` 0.07 of the CPU's prefill rate, from the CPU head's measured 0.9-1.07 ms per token at 16K-64K (dense CPU attention keeps the full rate). The dense pricing had matched the CPU head's 127K runs by accident (-15%: too many keys at too fast a rate); with the sparse keys at the full rate they came out +48% and +81%, at 0.07 -2% and +4%. Since 2026-12-22 the CPU head fills only its KV in prefill (priced by `MtpFillFlops`, [The CPU MTP head in prefill](#the-cpu-mtp-head-in-prefill-only-the-kv)), and `CpuSparseShare` is 0.14, which prices the CPU trunk's QSA layers: the kernel reads each selected row once per kv head and took 4.9 s instead of 10.2 s of the same 0-16K. Plans: the Qwen4 and Qwen3.5-0.8B MTP fingerprints changed (the estimate is in them); Qwen4-35B-A3B with `auto:64K` on a 2 GiB card now reaches 32768 at 16/40 layers (estimated prefill above the 50 tok/s floor) instead of 8192 at 20/40, and the 1 GiB plan's note says 52 tok/s instead of 41. Plans: every Qwen4 fingerprint changed (the estimate is in it); Qwen4-35B-A3B at 131072 keeps a batch of 1024 with the GPU head (estimate 840 → 982 tok/s); among the golden plans, Qwen4-35B-A3B's agent fit on 1 GB (32768 `Slow`, 3 layers → 16384 `Short`, 4 layers: prefill est. 41 tok/s) and 2 GB (32768 `Slow`, 16 layers → 8192 `Unfit`, 20 layers: 56 tok/s) moved (the shorter window leaves room for one or four more GPU layers), since their CPU layers' QSA attention now costs what the CPU's sparse kernel measured, and the 6 GB plan with the head lost 4 prefill slots to its buffers. No GPU layers, head placement or batch changed elsewhere. Today's clean-card runs without the head (1342-1388 tok/s at 16K-64K, estimate 1050-1061) say the trunk has outrun the fit by about 25% since it was made; a refit with today's defaults is in the roadmap.

**Plan changes** (`GoldenPlanTests`): every plan gains the `Prefill estimate` line, so every fingerprint changed. No GPU layers, head placement, expert mode, context or batch changed. The agent fit of every cache-mode MoE plan with all layers on the GPU (Qwen3-30B-A3B, Qwen3.5-35B-A3B, Qwen4-35B-A3B and the synthetic MoE models on 4-14 GB, including the SATA, RAM-limit and DirectML variants) went from `Slow` to `Ok`: their estimated cold 20K request is now near what ctxbench measures (about 1000-1130 tok/s for Qwen3.5-35B-A3B and Qwen4-35B-A3B on 14-16 GB, about 700 for Qwen3-30B-A3B), above the 200 tok/s warning (after the 0.8 safety factor). The prefill figures in the `Unfit` and `Short` notes moved by 2-10% for dense partial offloads (Qwen3-8B on 2 GB 248 → 256) and from 129 to 499 tok/s for the synthetic 30B MoE on 8 GB with 8 GB of RAM, now that its uploads come once per super-batch. The batch rule, which now weighs batches by this estimate, chose the same batches on every golden machine: a version without the expert rate and the route readback had moved Qwen3.5-35B-A3B on 14 GB from 2048 to 1024 and five small-card MoE plans to half their batch, against the measured advantage of the larger batch.

**What would change it.** A refit on another GPU (the attention shares, the expert rate and the two overlap shares are RX 6800 measurements; the GEMM rate follows the calibration); faster expert or mixer kernels, which shrink the GEMM time the uploads hide behind (the overlap is priced as a share of it, so the estimate follows, but the shares were fitted where the GEMMs were 85% of the wall time); a GPU without a separate copy engine, where `copy-queue=auto` still says on.

**CPU experts at their own rate (2026-12-24).** Prefill's experts on the CPU are priced at 0.80 of their calibrated rate (`CostModel.CpuExpertFlops`, `CpuExpertShare`) instead of the batched matmul's, which runs other kernels. Warm segments reach 0.803 (Qwen3-30B-A3B) and 0.80 (Qwen3.5-35B-A3B) of it: the calibration gives each expert 16 rows, a batch's rows are skewed and leave single-row remainders. On the Ryzen 7 5700X, since the four-row kernels, that is 410 GFLOP/s against the matmul's 414, so its warm estimates hardly move; a CPU whose two rates differ gets its own. The 0.80 was fitted on this one machine with two models. The rate reaches the solver, which weighs prefill in the batch, context and agent choices, so a machine whose expert and matmul rates lie far apart may get other plans than before; that is intended.

The first segment after a load was 20% and 37% over the measurement, and only it: the experts' pages are touched for the first time, 66 and 78 ps per byte read. That is a term of its own (`ColdTouchSecondsPerByte`, 52 ps per byte beside the read at the CPU's bandwidth), not a lower rate. It is an operating system and CPU cost that the calibration does not time, so other machines get the 5700X's figure, in that one segment.

| `experts=cpu`, `prefill-miss=cpu` | Segment | Measured | Estimate before | After |
|---|---|---|---|---|
| Qwen3-30B-A3B (fitted) | 0+512 | 84.6 | +20% | +1% |
| Qwen3-30B-A3B (fitted) | 576+1472 | 99.0 | 0% | 0% |
| Qwen3.5-35B-A3B (check) | 0+512 | 116.2 | +37% | +3% |
| Qwen3.5-35B-A3B (check) | 576+1472 | 156.3 | 0% | 0% |

No plan changes: five models (Qwen4-35B-A3B with and without its MTP head) at 0 to 15.2 GiB of VRAM in half-GiB steps and 12 or 24 GiB of RAM, with the automatic, the agent's and a fixed 16K context (1152 plans).

**Refit to the kernels of 2026-12-24 (in the code since 2027-01-02).** Long segments came out 11-19% low on Qwen3.5-9B, Qwen3.5-35B-A3B and Qwen4-35B-A3B. The term they share is the Gated DeltaNet recurrence: 75 FLOPs per state float instead of 120. `GemmScale` is 2.3 (was 2.0), and the first segment after a load costs 85 ms more (`ColdStartSeconds`). Attention at head dim 256 with groups of 4 (Qwen3.5-9B) has a share of its own, 0.52 instead of the 0.6 of groups of 8 (`TiledShare256Group4`). Errors of the estimate over `PrefillEstimateFitTests.Points`, rms / largest:

| Points | Before | After |
|---|---|---|
| 14 fitted | 7.1% / 16% | 5.6% / 15% |
| 14 checks of the same day, Qwen3 and Qwen3.5 | 8.9% / 19% | 5.6% / 12% |
| 3 of Qwen4-35B-A3B | +3%, +3%, -14% | 0%, +6%, -4% |
| 3 of Qwen3.5-9B of 2027-01-02, to 32K, 128K, 178K (fitted: the 0.52) | -10%, +2%, +7% | -2%, -3%, -1% |
| New checks, 2027-01-02: Qwen3.5-35B-A3B, Qwen4-35B-A3B to 16K | -13%, -15% | -6%, -9% |

The checks of 2026-12-24 are not blind: the split was changed once after their errors were seen, and the variant was chosen with them in view. The two new ones are: the constants were fixed before those runs. On Qwen3.5-9B's long prompt the other constants alone came out 3%, 8% and 11% high. Its measured time a token grows by 27.6-28.7 us per 1000 keys, the estimate's by 24.6, while both start at 0.8 ms, so its attention was priced too fast. The 0.52 rests on one run of one model; two later runs of it to 62K came out 1-5% from the estimate. It also prices groups of 1 and 2 at that head dim, which nothing measured. Two later segments each of the 35B models are left out, because their runs started with a cold file (first 16K at 301 and 370 tok/s): Qwen3.5-35B-A3B 0% and +1%, Qwen4-35B-A3B +24% and +12%. A later run of Qwen4-35B-A3B with a warm file and the draft head on the GPU (262144, one run) gives +11% to 64K, +2% to 128K, -5% to 192K and -9% to 250K, and 1% over the whole prompt: sparse attention at depth is priced somewhat too dear, the first 64K too cheap.

A kernel profile of Qwen4-35B-A3B says 20-25 FLOPs for the recurrence, but expert GEMMs about 1.75x slower than priced. The points cannot tell the two apart, so 75 stands for both. The older segments ran older kernels and are now estimated 3% high on average (rms 8.2%, largest 23%), so the tolerance of Qwen4-35B-A3B's `p2` and `h22` runs and of the dense sweep went up. Other GPUs get these constants on their own calibrated GEMM rate, except `ColdStartSeconds`, a time of the RX 6800.

**Plan changes**: 19 of 1056 (eight models at 0 to 16 GiB in half-GiB steps, 12 and 24 GiB of RAM, `auto` and `auto:agents`), all in agent plans, by the reading time of 10 minutes: 13 of the 35B models reach 4096 to 20480 tokens further, some with another batch, and the 6 of Qwen3.5-9B go from 184320 to 176128. By its measured speeds 184320 takes 10.3 minutes to read and 176128 9.6, so the longer one broke the limit. On the RX 6800 that is the only default that moves. With the 75% rule alone two plans had got a shorter context without such a reason. Outside that grid, Muse Glimmer on a 24 GiB card goes from 114688 back to 122880 through `GemmScale`; no prefill of that model was measured.

### The hit rate of a partitioned cache, measured
Per-layer partitions (under 2 x layers x k slots) have a hit curve of their own (5.7, 0.75), fitted to Qwen3-30B-A3B before admission. It is mostly too high. Decode hit rates of ctxbench (RX 6800; the first five rows older runs of 512 and 2K, the others means of 1K, 2K and 4K of the docs with 256 tokens each, or as noted):

| Model | Slots a layer | Measured | In the code | `1 - exp(-0.44 s / k)` | Family's global curve |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 3.7 | 20% | 33% | 18% | 14% |
| | 9.3 | 37%, 42% | 55% | 40% | 32% |
| | 10.7 | 38% | 59% | 45% | 36% |
| Qwen4-35B-A3B | 2.5 | 12% | 16% | 13% | 12% |
| | 2.6 | 13% | 17% | 13% | 12% |
| | 8 | 28% | 35% | 36% | 27% |
| | 14 | 40% | 48% | 54% | 39% |
| | 15.2 (`--vram-limit 6G`, 64 tokens a point) | 51% | 50% | 57% | 41% |
| Qwen3-30B-A3B | 14.2 | 51% | 67% | 54% | 45% |
| Qwen3.5-35B-A3B | 8 | 23% | 35% | 36% | 24% |
| | 14 | 34% | 48% | 54% | 35% |
| rms error, points | | | 12.2 | 8.7 | 5.2 |

**Refuted**: the curve in slots per pick, `1 - exp(-0.44 s / k)`, fitted to Qwen3-30B-A3B on 2026-12-24. It is 8 to 20 points high on the two models with flatter routing, and it hit more just under the threshold than the global cache just above it, so the planner could prefer fewer slots.

**Not taken yet: the family's curve for partitions.** It fits best and needs no constant, but it would cut contexts where it is furthest off (39 of 1056 plans change, 12 get a shorter context, among them Qwen4-35B-A3B's `auto` at 6.5 and 8 GiB, 65536 to 16384). Measured on Qwen4-35B-A3B (2027-01-02, RX 6800, `ctxbench --speculative off --decode 256`, KV first off, 24 GiB of RAM free; 8 GiB two runs, 6.5 GiB one; tok/s):

| `--vram-limit` | Context | Prefill to 3800 | Decode at 3800 | At 15K | At 63K | Turn of 3800 + 256 |
|---|---|---|---|---|---|---|
| 8G | 4096 | 1165, 1234 | 40.0, 43.0 | | | 9.3 s |
| | 16384 | 1256, 1269 | 34.2, 41.0 | 55.3, 48.4 | | 9.8 s |
| | 65536 | 1240, 1239 | 38.0, 39.2 | 55.2, 46.2 | 34.9, 35.2 | 9.7 s |
| 6.5G | 4096 | 1246 | 36.3 | | | 10.1 s |
| | 16384 | 766 | 35.5 | 46.7 | | 12.2 s |
| | 65536 | 341 | 39.4 | 53.7 | 33.8 | 17.6 s |

At 8 GiB 65536 keeps the context rule: 84% of the decode at 4096 when full, and an equal turn. The cut would be wrong.

**Known exception.** At 6.5 GiB 65536 keeps the decode rule (93%), but its short turn takes 17.6 s where the rule allows 13.5, by one run. `auto` takes it all the same, and it stays, since a long context is worth more than a fast start there. The prefill estimate is not the cause (325 tok/s against 341 measured). By a replay of the planner the 4096 plan that the rule compares with gets a batch of 512 when KV first is on, and an estimated turn of 19.6 s, so a slow long plan passes beside it; the run above had KV first off, where that plan gets a larger batch.

### The direct decode readback in the estimate
**Decision (2027-01-02).** The decode estimate was fitted to the copies. A decode layer with cached experts and CPU misses now costs less by what the calibration measured between the two candidates of `decode-readback` (`KernelChoices.ReadbackSavedSeconds`; 21.4 us a layer on the RX 6800). Every GPU gets its own figure; where a load copies, or nothing was timed, nothing is saved.

**Evidence** (RX 6800, `ctxbench --speculative off --decode 256`, slots pinned, copies and direct in turn, 4 runs each; median of the time a token):

| Model, slots | At | Direct, tok/s | Copies, tok/s | Saved a layer |
|---|---|---|---|---|
| Qwen4-35B-A3B, 3000 | 2K | 49.3-51.0 | 44.7-48.6 | 24 us |
| | 8K | 52.0-55.1 | 48.7-53.7 | 15 us |
| Qwen3.5-35B-A3B, 5000 | 2K | 48.3-68.2 | 62.1-63.6 | 3 us |
| | 8K | 64.0-74.1 | 61.6-67.7 | 27 us |

The mean, 17 us, agrees with the calibration within the spread; the slowest direct runs of Qwen3.5-35B-A3B were the first after another model's, so a partly cold file is likely. Over the 30 decode points of that day with a global cache (2000 slots up, 2K to 16K) the error of the estimate falls from 13.3 to 10.3% rms at the measured hit rates and from 18.1 to 16.1% at the estimated ones; it still is low on average. Against the runs of 2026-12-24 it was mixed: first segments after a load came out further too high, 16K closer.

**Plan changes**: 15 of 1056, mostly the prefill batch. One context gets longer and four get shorter, all of plain `auto` and none of `auto:agents`: with 12 GiB of RAM Qwen3.5-35B-A3B at 3 GiB and Qwen4-35B-A3B at 3.5 GiB (16384 to 4096, the experts now cached instead of on the CPU) and Qwen4-35B-A3B at 13 GiB (131072 to 65536), with 24 GiB of RAM Qwen4-35B-A3B at 9.5 GiB (131072 to 65536). These decode at 10 to 38 tok/s with the context full, where the 75% still decides. On a grid of 0.1 GiB (three MoE models, `auto`) 11 of 786 get a shorter one. Under the 75% rule alone it was 121, Qwen3-30B-A3B's default on 10 to 15 GiB among them; that is what [the fixed 7.5 ms](#context-size-from-the-decode-estimate) is for. The defaults on the RX 6800 stay.

Plans made without the device, such as the recommendation of the model catalogue, have no calibration of the kernel paths and do not know the saving: about 5% at 50 tok/s with 48 layers.
**Decision (2026-12-21).** `copy-queue=auto` (on for a discrete GPU, off for an integrated or software adapter, where the copy and the kernels share the memory or the engine and nothing measured shows a gain; an `AdapterDefaults` row may override) and `route-ahead=on` are the defaults: a pipelined prefill layer's expert uploads run on a D3D12 copy queue next to the compute queue, and in a super-batch a layer's first MoE block records the layer's other sub-batches' token mixers between submitting its routing readback and waiting for it ([design](design.md#moe-expert-cache)). The planner counts route-ahead's copy of the FFN input (one batch of the embedding width) with the sub-batches' hidden states when the experts go through the slot cache, one Qwen4-35B-A3B slot less on the golden machines. Pre-staging (worker threads copying layer L+1's uncached experts into staging buffers of their own while layer L runs) was built, measured and removed, and so was promoting the scan inserts a prompt's last super-batch hits again.

**Why.** With super-batches the GPU, not the CPU, bounds Qwen4-35B-A3B's prefill: a profiled prefill to 16K (`profile=all`, batches of 2048) counted 8.6 s of kernels in 13.0 s, and the expert copies (about 170 misses of 3 MiB per layer and super-batch) ran in line with them on the one queue. Route-ahead alone could only reorder work on that queue, so it measured neutral; the copy queue alone takes the copies off it but leaves the compute queue idle while the CPU resolves a layer's routing; together the compute queue has the later sub-batches' attention to run while the copies run beside it: the same profile counts 8.8 s of kernels in 10.3 s (85%), and the CPU's wait for the routing fell from 7.6 to 4.0 s. In batch-major order the copy queue gained 2% (474 against 463 tok/s at 32K) because the memcpy, not the GPU, bounded the prefill then. Both change only when work runs: `dllm dev parity` gave the same reports as batch-major without either (Qwen4-35B-A3B, Qwen3.5-35B-A3B and Qwen3-30B-A3B at c3072 in batches of 512 under super-batches of 4096, and at c256 in batches of 64 under 256; Qwen4-35B-A3B also batch-major with the copy queue), and `SuperBatchTests` compares the logits bit for bit with the copy queue in both orders and with route-ahead off.

Correction (2026-12-31): until then this did not hold for Qwen4 when a super-batch ended in a sub-batch of 1 to 4 tokens. Its mixers are the fused ones, and route-ahead records the token mixer's pending combine on its own (`hc_combine`) where the FFN mixer applies it otherwise (`hc_mixf`), whose compiler folded the combine into the mix: Qwen4-35B-A3B's logits after a prompt of 327 tokens in batches of 64 differed by up to 5.8e-5. The parity runs had no such sub-batch. `precise` in the shaders gives both the same bits.

**Evidence** (RX 6800, ctxbench `--text docs --speculative off --decode 64`, a warm-up run, then the arms alternated twice; master's defaults are the first arm):

| Model (batch) | Arm | Prefill to 16K | Prefill 16K → 64K | Decode 16K / 64K |
|---|---|---|---|---|
| Qwen4-35B-A3B (1024) | master | 1145, 1146 | 1101, 1086 | 49.1, 48.4 / 41.9, 41.5 |
| | copy queue | 1225, 1226 (+7%) | 1160, 1166 (+6%) | 48.8, 48.8 / 41.5, 41.8 |
| | copy queue + route-ahead | 1446, 1449 (+26%) | 1354, 1370 (+25%) | 48.8, 48.6 / 41.8, 41.8 |
| Qwen3.5-35B-A3B (2048) | master | 1160, 1140 | | 53.6, 52.9 |
| | copy queue | 1127, 1177 | | 32.7, 50.7 |
| | copy queue + route-ahead | 1329, 1329 (+16%) | | 49.5, 52.9 |
| Qwen3-30B-A3B (2048) | master | 622, 591 | | 29.3, 11.1 |
| | copy queue | 645, 641 | | 39.7, 38.1 |
| | copy queue + route-ahead | 656, 654 (+8%) | | 38.5, 39.0 |

The decode outliers (32.7, 29.3, 11.1) are single runs in which the memory governor moved expert pages; the decode steps take neither path. Route-ahead alone (before the copy queue): 1146, 1083 / 1114, 1097 to 16K and 1075, 1075 / 1074, 1053 to 64K.

Pre-staging missed its gate (+15% over super-batches): with 32 staging buffers it gained 1-2% (1094, 1144 / 1139, 1137 to 16K), and with 64 and 128 (192 and 384 MiB) the page cache lost the room and the runs read the SSD (one round: 948 and 669 to 16K). Promoting the inserts a prompt's last super-batch hits again, as batch-major order keeps them, lowered the decode hit rate (2K: 0.83 against 0.84; 64K: 0.77-0.79 against 0.80-0.82). The 1-3% lower decode at 64K after a super-batch prefill is the 32 slots the hidden states take (3285 against 3317) and the memory governor's page timing, which moves the 64K hit rate between 0.80 and 0.84 from run to run of one build.

**What would change it.** A GPU without a separate copy engine (the copy queue then shares the compute engine's time, as before); a machine whose RAM holds the model (pre-staging would not cost the page cache); faster kernels, which would hand the bound back to the CPU's resolve and memcpy.

## Expert GEMM tiles of mixed heights, one quantization per sub-batch
**Decision (2026-12-23).** A prefill pass cuts each expert's pairs into tiles of 64 rows and one tile of the next height that fits the rest (16, 32, 48, 64), a dispatch per height without barriers between them (`expert-tiles`, default `mixed`). The batch's input is quantized once instead of once per pass, the SwiGLU covers only the pass's pairs and writes the quantized down input itself, passes take 24 uploaded experts instead of 16, and an int8 GEMM's last tile of at most 64 columns runs as a 64-column tile. Every one of these keeps the bits.

**Why.** A 1024-token sub-batch gives an expert about 41 pairs, so one tile height per batch left many empty rows. Before, every pass quantized the whole input and ran the SwiGLU over every pair of the batch (1963 SwiGLU dispatches for 320 blocks).

**Evidence** (RX 6800; ctxbench `--text docs --speculative off --decode 64 --debug calibration=off`, one text for both builds, a warm-up run, then the builds alternated, no other build or test running; median and half the range):

| Model | Point | Runs each | Before | After | Decode before / after |
|---|---|---|---|---|---|
| Qwen4-35B-A3B | 0 → 2K, alone | 6 | 778 ± 5 | 787 ± 4 (+1.1%) | 45.5 / 45.5 |
| Qwen4-35B-A3B | 0 → 2K, before the 16K point | 5 | 723 ± 1 | 717 ± 40 (one run 640) | 45.2 / 44.5 |
| Qwen4-35B-A3B | 2K → 16K | 5 | 1481 ± 1 | 1555 ± 1 (+5.0%) | 51.7 / 51.4 |
| Qwen3.5-35B-A3B | 0 → 16K | 3 | 1267 ± 75 | 1330 ± 147 (+5.0%; one slow run in each arm) | 53.6 / 53.1 |
| Qwen3-30B-A3B | 0 → 16K | 3 | 714 ± 12 | 740 ± 12 (+3.8%) | 43.7 / 43.6 |

This misses the gate of +10% at 16K. In a profiled run (`profile=all`, one per build) the kernels of Qwen4-35B-A3B's 2K → 16K fell from 8.30 to 7.31 s (-12%): expert GEMMs 2.51 → 2.15 s, SwiGLU 0.31 → 0.04 s, quantization 0.37 → 0.12 s. The GPU now waits more for the CPU's resolve and memcpy, so less than half of that reached the wall time.

Exactness: `dllm dev parity` of 3070 positions against master's saved logits prints the same line for a second master run and for each of the three `expert-tiles` paths (KL -3.0e-7, the rounding of the saved file; top-1 100%).

**Kept, not the default on the RX 6800** (`kernel=expert-tiles:<candidate>`, or chosen by `dllm calibrate`):

| Candidate | Selector workload | Prefill to 16K, 3 runs each | Meant for |
|---|---|---|---|
| mixed | 1088 µs | 1457 ± 4 | the default |
| mixed-small | 1071 µs (inside its 1.06 margin) | 1448 ± 78 (one run 1299); later, 5 runs each: 1507 ± 1 against `mixed` 1513 ± 1 | fewer registers or less groupshared memory per core |
| uniform | 1392 µs | 1428 ± 1 | GPUs where dispatches cost more than empty rows |

The calibration flipped between `mixed` and `mixed-small` (3 of 11 runs): single passes of `mixed` take about 1087 or 1135 µs at random (each pass on its own, also inside one timestamp region; why is not known), and the median of seven passes fell on either side of the 1.05 margin. A sample now holds as many passes as fit the timing slice, about 15. In 36 calibrations with that (12 of this selector alone, 24 with `--full --reset`, the last 12 of them at the margin below) `mixed` took 1101-1119 µs and `mixed-small` 1065-1070, a ratio of 1.03-1.05, and `mixed` stayed every time. The margin of `mixed-small` is 1.06 (1.05 for `uniform`) because the workload rates it too well: whole prefills are 0.4% slower with it. Why is not known; a workload that follows the real prefill is on the [roadmap](roadmap.md#directml-and-other-hardware). The selector is timed on the GEMM path `gemm-q4k` chose: on fp32 GEMMs `mixed` is the fastest (2330 µs, `mixed-small` 2371, `uniform` 3117).

The dense int8 GEMMs have two more (`kernel=int8-gemm-tiles:<candidate>`, default and class prior `split16`). Any device with shader model 6.4 can force them. Neither has run on NVIDIA or Intel. On the RX 6800 (`GpuBench gemmtune`, 1024 rows, Q8_0):

| Candidate | Against `split16` | Meant for |
|---|---|---|
| split16-long: four blocks of K per stage where a 64x128 tile walks at least 1024 elements (the same bits) | 4096x2048 0.717 → 0.702 ms, 2048x4096 0.770 → 0.749 ms (2-3%). Without the length rule 260x8192 (parts of 416) lost 9% | GPUs where a group barrier costs more: 256 threads are 4 waves at RDNA's wave64, 8 on NVIDIA, 8-32 on Intel. Needs up to 31 KB of groupshared memory per group |
| split8: split-K up to 8 groups per compute unit instead of 16 | 260x8192 0.321 → 0.289 ms (10%), 1024x4096 0.439 → 0.421 ms (4%, 11% at 512 rows); Q4_K about equal | cores that hold fewer groups of 256 threads at once than an RDNA2 CU, and little memory bandwidth per core (half the partial sums to write and reduce) |

Prefill on the RX 6800 (tok/s, 5 runs each, alternated, median and half the range):

| Model | Point | split16 | split16-long | split8 |
|---|---|---|---|---|
| Qwen3-8B Q4_K_M | 0 → 2K | 1090 ± 2 | 1107 ± 3 (+1.5%) | 1088 ± 1 (-0.2%) |
| Qwen3-8B Q4_K_M | 2K → 8K | 828 ± 2 | 838 ± 1 (+1.2%) | 826 ± 1 (-0.2%) |
| Qwen3.5-9B Q4_K_M | 0 → 2K | 1141 ± 2 | 1160 ± 2 (+1.7%) | 1169 ± 1 (+2.5%) |
| Qwen3.5-9B Q4_K_M | 2K → 8K | 1064 ± 2 | 1081 ± 2 (+1.6%) | 1090 ± 2 (+2.5%) |
| Qwen4-35B-A3B Q4_K_M | 2K → 16K | 1513 ± 1 | 1518 ± 2 (+0.3%) | 1528 ± 6 (+1.0%) |

`split16-long` wrote the same logits file as `split16` for Qwen3.5-9B. It is faster on every model here, so it is the prior of the RX 6000 series (`AdapterDefaults`). RDNA3, RDNA4 and the integrated RDNA2 parts have no measurement and keep `split16` until their calibration picks another. No device has `split8` as its prior: it lost 0.2% on Qwen3-8B.

The selector first timed 512 rows on NVIDIA and Intel Xe only and showed 0.8% for `split16-long`: of its four shapes only 4096x4096 kept parts of 1024 elements on 60 compute units. It now times 1024 rows, a super-batch, where 4096x2048 has them too, and `split16-long` also on AMD. The margin between the two stays at 1.05 although they give the same bits. A margin of 1.015 was tried: at 1024 rows, 14 full calibrations chose each of them 7 times. The RX 6800 runs about 6% slower once it has been loaded for some 0.2 s (its clock, probably; not measured), which falls into this selector's timing, so the ratio of `split16` to `split16-long` came out at 0.97-1.01, depending on which ran first. With 4 warm-up regions and 16 repetitions in each of 7 samples it was 1.012-1.015 in 8 of 8 runs, in line with the prefill, but that takes about 0.4 s a pass. At 1.05 the prior `split16-long` stayed in 14 of 14 full calibrations (ratio 0.963-1.007). So this workload ranks `split16-long` between 0.7% faster and 3.8% slower than `split16`, while real prefill is 1.2-2.0% faster with it: the adapter row's prior and the margin hold the choice, by 1.2 points in the worst run, not the measurement. A workload that follows real prefill is on the [roadmap](roadmap.md#directml-and-other-hardware). The price: where `split16` is the prior, a gain of 1-3% needs `kernel=int8-gemm-tiles:split16-long`.

`split8` adds the fp32 parts in another order, which is not an error: its check is the fp64 product, like every candidate's. The logits move by KL 1.9e-2 against `split16` (Qwen4-35B-A3B, 3070 positions), as far as `split16` is from llama.cpp. Against llama.cpp's logits the two are equally close: KL mean 1.88e-2 for `split8` and 1.97e-2 for `split16`, median 9.06e-3 and 9.03e-3, top-1 93.52% and 93.65%. Part of its gain on Qwen4-35B-A3B may be routing: the changed logits hit the expert cache more often (0.773 against 0.770).

`prefill-pass-experts=N` sets the uploaded experts per pass: 1392 ± 2 tok/s at 8, 1459 ± 8 at 16, 1473 ± 1 at 24 (the default), 1470 ± 41 at 32. A slower PCIe link or a faster GPU may want smaller passes, a slow submission path larger ones.

The 64-column last tile took the 260x8192 projection from 0.349 to 0.321 ms (three alternations); the up projection (8192x256) already runs its best tile.

**What would change it.** The CPU side of a layer's first sub-batch getting out of the GPU's way ([roadmap](roadmap.md#performance)); a planner batch other than 1024, which changes the pairs per expert. The planner's prefill constants were not refitted: its estimate for this run (1310 tok/s) was already below the measurement.

## GPU idle time in MoE prefill: short prompts wait for uploads
**Decision (2026-12-23).** The next prefill work goes to the rate of the expert uploads, which holds back short prompts. Routing every sub-batch of a layer ahead is worth trying only for long prefills of Qwen4-35B-A3B and perhaps Qwen3.5-35B-A3B, not for Qwen3-30B-A3B. `profile=queue` ([reference](reference.md#reading-profilequeue)) stays as a debug mode for such questions.

**Why.** The profile shows how long the compute queue had nothing submitted and what it waited for. Before a `moe experts` submission that is the CPU resolving the routing and copying experts. In a prompt of one or two batches this is about half of the wall time, and the upload memcpy alone takes 73% of the chat prompt's. Past 2K the later sub-batches fill most of the gap: ending all of the idle time before `moe experts` would speed up the prefill by at most 9% on Qwen4, 6% on Qwen3.5 and 1% on Qwen3. Routing ahead would end only part of it, since the first experts still have to be uploaded. These limits cover the idle time only, not faster passes from more pairs per expert.

**Evidence** (RX 6800; ctxbench `--text docs --points 2K,16K --decode 64 --speculative off` and a chat prompt of 497 tokens, the first after a load, all with `profile=queue`; 3 runs each after a discarded warm-up, no report untrusted). Shares of the wall time; the idle columns run from the lowest lower bound to the highest upper bound of the runs:

| Model | Prefill | tok/s | Busy | Idle before `moe experts` | Nothing submitted, all labels | Waiting for the copy queue | Uploaded | Memcpy |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | chat, 497 tokens | 248-256 | 21% | 52-58% | 60-70% | 8% | 14.0 GB | 9.5-9.8 GB/s |
| Qwen4-35B-A3B | 0 → 2K | 706-709 | 39% | 39-44% | 45-53% | 7% | 17.7 GB | 9.6-9.7 GB/s |
| Qwen3.5-35B-A3B | 0 → 2K | 765-768 | 35% | 45-50% | 48-57% | 8% | 18.0 GB | 9.6-9.7 GB/s |
| Qwen3-30B-A3B | 0 → 2K | 893-900 | 42% | 38-42% | 42-49% | 8% | 15.5 GB | 10.2-10.3 GB/s |
| Qwen4-35B-A3B | 2K → 16K | 1551-1552 | 84% | 6.7-8.2% | 10-13% | 2.2% | 46.2 GB | 10.6-10.7 GB/s |
| Qwen3.5-35B-A3B | 2K → 16K | 1383-1385 | 90% | 4.4-5.3% | 6.5-7.9% | 1.4% | 30.4 GB | 10.9 GB/s |
| Qwen3-30B-A3B | 2K → 16K | 682-683 | 98% | 0.8-1.0% | 1.6-1.9% | 0.3% | 22.3 GB | 11.3 GB/s |

- The copy queue moves 14 GB/s while it runs, so the memcpy into staging is the slower half of an upload.
- The process takes 4.1 million page faults in Qwen4's prefill to 2K (3.8 million on Qwen3, 4.3 million on Qwen3.5), about one per 4 KiB uploaded, and 0.3-0.8 million from 2K to 16K, where the memcpy is also faster. That fits the first touch of the mapped file's pages; what the faults cost has not been measured.
- Cost of the mode (Qwen4-35B-A3B, 3 runs each, alternated): prefill -0.5% to 2K and -0.1% to 16K, both noise; decode 3.4% slower at 2K and 3.6% at 16K, so its decode reports describe a slightly slower decode. With the mode off the build is within noise of the one before it (-0.1% to +0.6%).
- End stamps are not early: a polled fence followed them within 0.022-0.073 ms, on the GPU and on WARP. Begin stamps are late. Lists of 2, 8 and 64 F32 GEMMs (0.143 ms each by the wall clock) read 0.154, 1.04 and 9.04 ms (medians of 8) against 0.285, 1.14 and 9.22 ms, about one dispatch short; a list of one read 0.154 ms, about right. "Busy" above is therefore slightly low. The missing time is mostly in `gpu.idle.sched`, 0.3-1.8% of these prefills; the two idle columns do not use begin stamps.

**Since then** a layer's uploads go in one stream ([below](#expert-uploads-one-stream-per-layer)): the figures above are from before it.

**What would change it.** A memcpy at 12 GB/s or more ([roadmap](roadmap.md#performance)), which shortens the wait at its source; more VRAM or RAM bandwidth, which changes how much is uploaded and how fast; another GPU, whose begin stamps have to be checked again.

## Expert uploads: one stream per layer
**Decision (2026-12-23).** A prefill layer's expert misses are copied into staging as one stream (`ExpertCopyStream`, [design](design.md)) instead of four experts at a time. `upload-threads=auto` takes every thread of the pool (at most 12) when a tenth or more of the pages are not mapped yet, and two when they are. The key stays for CPUs with other memory. Decode's background copies stay thread-pool tasks.

**Why.** The old path woke the CPU pool for every four experts and waited for its slowest worker each time, while the calling thread alone submitted copies and passes in between. A stream has no such stops. It pays where the upload memcpy holds back the prefill, which is short prompts of Qwen4-35B-A3B; Qwen3-30B-A3B gains 2%, about the noise.

**Evidence** (RX 6800, Ryzen 7 5700X with 8 pool threads; `bench.ps1`, medians with the range, 5 interleaved runs after a warm-up of each arm; 0.8 GiB of VRAM held by others; the warm-ups left the experts in the page cache, but each run is a fresh process that has not mapped them). The commit before against the stream, tok/s:

| Model | | Before | Stream | Change |
|---|---|---|---|---|
| Qwen4-35B-A3B | prefill of the bench prompt | 256.6 (252.9-256.8) | 276.8 (275.3-277.8) | +7.9% |
| Qwen4-35B-A3B | decode after it | 57.1 (57.0-57.3) | 56.8 (55.7-57.6) | -0.6% |
| Qwen4-35B-A3B | prefill 0 → 2K | 706.3 (703.4-708.3) | 756.9 (745.8-758.3) | +7.2% |
| Qwen4-35B-A3B | prefill 2K → 16K | 1575.8 (1575.5-1578.7) | 1615.1 (1614.2-1616.3) | +2.5% |
| Qwen4-35B-A3B | decode at 16K | 51.5 (50.3-52.3) | 51.7 (50.8-51.8) | +0.4% |
| Qwen3-30B-A3B | prefill of the bench prompt | 295.9 (285.7-299.6) | 303.3 (299.5-307.1) | +2.5% |
| Qwen3-30B-A3B | decode after it | 85.9 (85.4-86.4) | 85.8 (85.3-85.9) | -0.1% |
| Qwen3-30B-A3B | prefill 0 → 2K | 884.9 (881.6-885.6) | 901.3 (881.0-906.5) | +1.9% |
| Qwen3-30B-A3B | prefill 2K → 16K | 684.5 (683.8-684.7) | 685.4 (684.7-685.8) | +0.1% |
| Qwen3-30B-A3B | decode at 16K | 55.6 (55.3-55.7) | 55.8 (55.4-56.3) | +0.4% |

- A fresh process maps every page for the first time in its first prompt. Later prompts in one `dllm serve` process (hot experts, prefix cache and speculation off): Qwen4 second prompt 422 → 476 (+12.8%), third 589 → 625 (+6.1%); Qwen3 second 1123 → 1181 (+5.2%), third 1564 → 1600 (+2.3%). These ran on a build that also had the uploader threads below.
- `profile=queue` on Qwen4 (2 runs each, the same within 2%): in the 497-token prompt the GPU idles before `moe experts` for 924 ms instead of 1095-1107, in the segment to 16K for 434 instead of 761-768. The memcpy rate reads 10.1 instead of 9.5-9.6 GB/s and 11.4 instead of 10.4, although a stream's time now includes the submissions and passes made while it copies. The bytes and page faults are the same.
- **Threads** (`upload-threads`, Qwen4 and Qwen3, 5 runs each): to 2K all of 8:1, 8:2, 8:4 and 8:8 are within 1.2%. To 16K Qwen4 gives 1535 with one thread for mapped pages, 1586 with two, 1589 with four, 1578 with eight; Qwen3 683-684 with any. So the choice by mapped pages is worth 0.5% here, far less than the 7% between 2 and 8 threads in GpuBench.
- **Tried and dropped: uploader threads of their own for decode's background copies** (one per staging buffer, at the workers' priority). Decode with a small cache, where most uploads happen: Qwen3 at `hog-vram=8G` 51.5 → 51.6 tok/s, Qwen4 at 6G 44.3 → 44.9, both noise. They would matter only where the pool has a worker on every logical processor: a CPU without SMT and without E-cores (Core i5-9400F, i7-9700K, Ryzen 3 3200G), SMT switched off, or `--threads` at or above the logical count. The workers run above normal priority and spin between jobs, so a thread-pool copy may wait for a processor and hold its staging buffer (there are two), and later misses start no upload. Not measured: here 8 workers leave 8 logical processors free. The rule that would choose them is one line: threads of their own, at the workers' priority, where the pool's `Threads >= Environment.ProcessorCount`; two threads and not one, so that a decode's upload never queues behind a hot-expert preload's, which may read the SSD.
- Same output: the logits of a 3072-token prompt are equal byte for byte on both models, and greedy text with `decode-miss=upload` is the same. With CPU misses (the default) Qwen4's greedy text varies between runs of one build, before and after this change.

**What would change it.** A CPU with more memory channels or a faster link, where more threads for mapped pages may pay (sweep `upload-threads`). A report of slow decode with a small expert cache from a PC whose workers fill every logical processor: build the uploader threads again by the rule above.

## Hot-expert preload after a load
**Decision (2026-12-21).** A model whose experts go through a VRAM slot cache (Cache mode) keeps a list of the cache's experts, most recently used first (`hot-experts\<identity>.bin` under the cache folder), written at unload, before a rebuild and 5 minutes after the first forward pass since the last write. After a load the listed experts are uploaded into free slots while the engine has been idle for 0.5 s, never evicting anything a request used, as a background job beside the memory governor's idle check. On by default (`--hot-experts`, `EngineOptions.PreloadHotExperts`, the app's switch); the measurement commands leave it off. Resident experts, the prefill-only cache of `experts=cpu` and plans with the host expert arena keep no list. The design is in [design.md](design.md#moe-expert-cache) ("Hot-expert preload").

**Why.** The first turn after a load decoded at about half the warm speed (Qwen3-30B-A3B 34 against 73 tok/s, Qwen4 15 against 36) while CPU misses filled the cache, and the app loads a model on first use, so that turn is the one a user sees first. The cache's own recent experts are a better guess for the next session than a static tier from route traces (strata's, [Prior art](#prior-art-from-strata-and-ds4)), and uploading only into free slots while idle costs a request at most the wait for one preload step to leave the gate.

**Evidence.** The first turn's prefill and decode with and without the list, page cache warm and cold, are measured in design.md ("Hot-expert preload", Measured). The first turn of a new topic still decodes below a second turn: the caches hold half the experts or less, so its misses run on the CPU with the list as without it, and demoting the inserts of every prefill did not raise its hit rate.

Measured from an equally cold page cache on a model larger than the RAM, it stays on: [Hot-expert preload stays on when the model is larger than RAM](#hot-expert-preload-stays-on-when-the-model-is-larger-than-ram).

**What would change it.** A card whose cache holds most experts (the first turn would reach the warm speed), the CPU side of the misses getting cheaper (the open part, [roadmap](roadmap.md)), or a preload that delays a request measurably.

## Frames in flight: 8
**Decision (2026-12-21).** The adapter default of `gpu-frames` stays 8 command allocators in flight.

**Why.** MoE decode with the expert cache submits twice per layer (route, then experts); at 3 frames the expert submit of a layer had waited for the previous layer's experts (350 ms of allocator waits per 256 tokens on Qwen3-30B-A3B), which is why 8 became the default. Whether the count still matters was never measured.

**Evidence** (`bench.ps1 -Mode chat -Tokens 256 -Runs 5`, `gpu-frames=8` against each other count, same binary, alternating, decode tok/s; RX 6800 with 4.4 GiB held by another program, 2026-12-21):

| Model | 8 against 3 | 8 against 4 | 8 against 16 |
|---|---|---|---|
| Qwen3-30B-A3B | 66.7 / 66.8 | 66.6 / 66.8 | 66.7 / 66.6 |
| Qwen4-35B-A3B | 41.8 / 42.5 | 42.3 / 42.2 | 42.8 / 42.4 |

Every difference is within the runs' spread (at most 1.8%), prefill likewise. Today's decode does not need more than 3 frames on this card; 8 stays as a margin that costs nothing measurable.

**What would change it.** A card or driver whose submissions queue deeper, or decode with more submits per token.

## CPU workers bound to their cores (CPU-only models)
**Decision (2026-12-22).** A CPU-only model's worker pool binds worker i to the logical processors of physical core i (both SMT siblings) and, for each forward pass, the calling thread (worker 0) to core 0, when the pool has no more workers than performance cores (`CpuThreadPool`, debug key `cpu-pin`). A GPU build's pool stays with the scheduler.

**Why.** The default pool is one worker per physical core, and prefill's matmuls keep every worker busy: when Windows puts two of them on the siblings of one core, every job waits for that core. On the dev machine it did so often enough that Qwen3-30B-A3B's CPU prefill fell from 40.7 tok/s (2026-12-12) to 31.9 with the same code (master dfdd8a1, the commit of the 2026-12-12 table, measured 31.9 on 2026-12-22 with every operator of `profile=cpu` as slow as today's master): the machine's scheduling changed, not the engine. Decode, bound by memory bandwidth, did not move.

**Evidence** (Qwen3-30B-A3B Q4_K_M, `--device cpu`, 8 threads, the bench prompt, Ryzen 7 5700X, 2026-12-22). `bench.ps1 -Runs 3 -Tokens 256`, `cpu-pin=off` against on: prefill 31.9 → 41.5, decode 14.0 → 14.1. Single runs of the variants (128 tokens): each worker bound to one logical processor 36 (decode 13.2-13.6), to its whole core with the caller left to the scheduler 39-40, whole cores with the caller on core 0 42.6 (decode 14.1, the choice), every worker a pool thread and the caller only waiting 40.5-40.9 (decode 13.9-14.0); ideal processors (`SetThreadIdealProcessorEx`) changed nothing, and a process affinity of one logical processor per core prefilled 35.7 but decoded 1.7 tok/s, the other threads then sharing the workers' processors. 16 threads prefilled 14.8. Qwen3-8B (dense, 128 tokens) prefilled 25.1 unpinned and 31.8 pinned (29 on 2026-12-12), decode 6.6 and 6.5. With the GPU (`hog-vram=8G` and `12G`: the CPU computes the expert misses, or every expert, in decode) pinning prefilled 3-8% slower and decoded at the same speed, so GPU builds do not pin. The calibration's CPU prefill rate is still measured unpinned.

**What would change it.** A CPU whose scheduler already spreads the workers (pinning then neither costs nor gains), a machine busy with other work (a bound worker cannot leave a busy core; it keeps both siblings for that reason), a hybrid CPU (the P-cores are bound; untested), or a GPU build whose pinned CPU work measures faster.

## CPU experts in prefill: four tokens at a time
**Decision (2026-12-24).** A prompt batch's routed experts on the CPU (`experts=cpu` with `prefill-miss=cpu`, CPU-only models) run through the four-row dot kernels (`VecDotX4`), like the dense matmuls: `CpuMatMul.Block` takes activation rows that lie anywhere, since an expert's tokens are scattered over the batch. One-token steps keep the single-row kernels and their contiguous streams.

- **Tiles.** 16 weight rows against at most 64 tokens (128 KiB of activations) at a time: both stay in a 512 KiB L2 cache however many tokens an expert has.
- **Units of equal work.** A unit is about 8192 dot products, 16 to 256 rows, instead of 64 rows for every expert, whose length grew with the expert's tokens.
- **Remainders.** Three tokens take the four-row kernel with a repeated row (it costs about two single products); one or two take single products. So do the types without a four-row kernel (`Q2_K`, `Q3_K`, the IQ types, `Q4_1`, `Q5_1`, `MXFP4`, floats).
- **AVX-512.** The CPU kernels are AVX2 only, before and after; wider ones would go into the same two places (`VecDot`, `VecDotX4`).

**The same bits as decode.** Q4_K and Q5_K differed in the last bits between the two kernels, because the four-row ones add the mins to the main accumulator and the single-row ones had an accumulator for them. Their integer parts are equal. The single-row kernels now add them the same way, so a batch gives each token the bits of its decode step (`CpuExpertBatchMatchesDecodeSteps`), and rows can be grouped freely. The exception is an adapter on the down matrices alone, as before: decode adds its weighted terms after the sum of the experts.

**Accuracy.** Relative rounding error against the sum in double, rms over 2000 random rows (`KQuantDotRoundsLikeDouble`): Q4_K 4.3e-8 before, 3.3e-8 now; Q5_K 4.8e-8 and 3.8e-8 (one addition less). Qwen3-30B-A3B Q4_K_M, `--device cpu`, against llama.cpp over 2040 positions, with the vectorized SiLU: KL mean 1.000e-2 before and 1.017e-2 now, median 7.19e-3 and 7.17e-3, top-1 94.56% and 94.71%.

**Speed** (Ryzen 7 5700X, 8 threads, RX 6800, 2026-12-24, with the vectorized SiLU; `dev ctxbench`, medians of 3 interleaved runs, spread at most 5%; tok/s before → now, prefill of the first and of the second 1,024 tokens, decode after each):

| Model and setting | Prefill to 1K | Prefill 1K to 2K | Decode at 1K | Decode at 2K |
|---|---|---|---|---|
| Qwen3-30B-A3B, `experts=cpu`, `prefill-miss=cpu` | 48.4 → 91.8 | 51.1 → 98.6 | 22.6 → 22.5 | 23.2 → 23.2 |
| Qwen4-35B-A3B, the same | 81.0 → 135.6 | 89.1 → 159.5 | 28.5 → 28.4 | 29.2 → 29.2 |
| Qwen3-30B-A3B, `gpu-layers=0` | 37.3 → 52.0 | 26.1 → 31.3 | 12.7 → 12.7 | 10.5 → 10.8 |

`CpuBench prefill` on Qwen3-30B-A3B's experts, ms per layer: 512 tokens 153 → 72 (one thread 840 → 383), 64 tokens 20.2 → 13.5, 4 tokens 2.55 → 2.54. On the CPU alone the experts were 56% of a 1K prefill (`profile=cpu`, 14.8 s) and are 40% now (7.9 s); attention, unchanged, is most of the rest and grows with the context.

**Uploads stay the default for prefill misses.** One pair of runs each at a small `--vram-limit`, prefill tok/s to 1K and from 1K to 2K:

| Model, limit | `prefill-miss=upload` | `prefill-miss=cpu` |
|---|---|---|
| Qwen3-30B-A3B, 3G | 349, 375 | 92, 149 |
| Qwen3-30B-A3B, 6G | 540, 726 | 93, 233 |
| Qwen4-35B-A3B, 6G | 464, 513 | 142, 214 |
| Qwen4-35B-A3B, 3G (58 slots, experts read from the SSD) | 25, 51 | 27, 59 |

Only the last case leans to the CPU, by 7% and 16% in a single pair, and its decode was slower (17.0 → 15.1 and 16.3 → 15.2).

**What would change it.** An AVX-512 or AVX-VNNI kernel, whose best row count and tile may differ. For the uploads: a slower PCIe link or GPU next to a faster CPU.

## The app's tools: a chat bot, not an agent
**Decision (2026-12-12).** The desktop app is a chat bot and a demonstration of the engine, not an agent. It has three built-in tools, `get_current_time`, `calculate` (its own parser) and `fetch_url`, run without approval, at most 5 tool rounds per message, a repeated call not run again, each result cut to an eighth of the context (at most 4,096 tokens), switchable in Settings ([app.md](app.md#tools)). There is no MCP client, no file access, no code execution and no approval UI; `dllm run` and `dllm serve` run no tools. Agents and editors that want other tools connect to `dllm serve`, which passes tools through to the model.

**Why.**
- An MCP client, file tools and an interpreter make a different product: an SDK and its dependencies, per-tool approval, a file-scope check the OS does not enforce for a full-trust app, child processes in job objects, and Store review of an app that starts user-configured programs. Agents that do this already talk to OpenAI- and Anthropic-compatible servers.
- With no file access and no other way out, a fetched page cannot make the model leak private data, so read-only fetches under the network rules below need no approval.
- No web search: it needs a third-party service and a key, and would send queries to a service the project does not run.

**Model fit.** Not measured: the one real-model tool check is Qwen3.5-0.8B making one forced call and answering from the result. Outside reports (Open WebUI, Jan) say local models under about 30B often write malformed calls or fail multi-step use. Expected: the 30B-class MoE models reliable over several steps, 8-9B models good at one or two, 3-4B models fine for single calls, 1.7B and under unreliable (repeats, invented tools). Hence few rounds, repeats stopped, and a switch for tools and for the fetch alone.

**Tags in results.** Message data, tool results included, is tokenized as text: tag-shaped user-defined tokens (`<think>`, `<tool_call>`, `<tool_response>` in Qwen3, Qwen3.5, Qwen2.5 and Granite) are not matched, so a page cannot close its `<tool_response>` block or forge a call (`TagInjectionTests`). This covers the server's `tool` messages too.

**What would change it.** A decision to make the app an agent; then tools in their own library outside the engine and server, per-tool approval, MCP servers in a job object with a minimal environment, file tools inside one resolved root, and a tool benchmark per catalog model first.

### fetch_url network rules
`WebFetcher` (`src/DirectLLM.Hosting/Chat/Tools/WebFetcher.cs`):
- `http` and `https` only, GET only; no cookies, credentials, proxy or body; URLs with a user name or password are refused. User agent `DirectLLM/<version>`.
- The host is resolved once and the connection goes only to the checked addresses (a `ConnectCallback`), so DNS rebinding cannot swap them. If any resolved address is not public, the fetch is refused: loopback, RFC 1918, carrier-grade NAT, link-local (the cloud metadata address included), IPv6 unique-local, site-local and link-local, multicast, unspecified and reserved ranges; IPv4-mapped and NAT64 addresses are judged by their IPv4 address. No setting allows local addresses.
- Redirects are followed by hand, at most 5, each checked again.
- At most 2 MB read and 15 s spent. HTML is reduced to text (scripts, styles and hidden elements dropped), other text returned as it is, anything else named and not shown.

## Prior art from strata and ds4
**Decision (2026-12-11).** Adopted from strata (C++/CUDA) and ds4 (C, Metal/CUDA/ROCm):
- The planner's shape (strata): an inventory from headers, a pure solver, a printed plan (`ModelInventory`, `PlacementSolver`, `dllm plan`); `--dry-run` became a `plan` command sharing the load options, so the two cannot drift.
- Routed experts canonical in RAM or the file with a VRAM slot cache; everything else resident (both).
- Unbuffered overlapped expert reads, at least 4 in flight, adjacent extents merged, no buffered fallback (both; `ExpertFileReader`).
- An O(1) LRU (strata: scanning 5.3K entries cost 14 ms a step; `ExpertSlotLru`), hits protected before misses are evicted (ds4).
- Lookahead warming of the next layer's experts from the current activation (ds4).
- KV prefix reuse (ds4 `session_sync`, `Session.Sync`), and a job queue in front of a single session worker (ds4, `InferenceQueue`), with the OpenAI, Responses and Anthropic endpoints.

Not taken: ds4's disk KV store (the prefix cache's disk tier, 2026-12-13, is the engine's own form of it), strata's static hot-expert tier from route traces (+7% decode there; superseded on 2026-12-21 by a list of the cache's own recently used experts, preloaded after a load: [Hot-expert preload](#hot-expert-preload-after-a-load)), and their fixed reserves (strata 15% of free VRAM and 8 GiB of RAM, ds4 8 GiB), which exist because neither adapts after load.

## Hot-expert preload stays on when the model is larger than RAM
**Decision (2026-12-21).** The hot-expert preload stays on by default for every model that keeps a VRAM expert cache, including models whose file is larger than the RAM (Qwen4-35B-A3B, 34.7 GiB on 32 GB): no byte cap, no pause beyond the idle rule it has, no skip.

**Why.** A comparison of cold first requests is only fair when every trial starts from the same page cache. Reading 38.6 GB of other files through the page cache before each trial left 0.1-0.6% of the model's pages resident in every trial (a timed touch of 2,000 random pages of a mapping; no administrator right is needed, unlike RAMMap or `SetSystemFileCacheSize`). From that state the preload won every trial: Qwen4 time to first token 13.4-13.5 s against 16.5-16.7 s, Qwen3-30B-A3B 9.6 s against 19.8-22.9 s, and with a request that arrived 3 s after the load, mid-preload, 15.0 s against 16.5 s and 17.9-18.2 s against 19.9 s ([design.md](design.md#blocks-bodies-and-wrappers), "Hot-expert preload"). The numbers that had it lose (Qwen4 14.4 s on against 8.3-10.6 s off) came from back-to-back runs, where what the previous run left in the page cache decided how cold the next was. A request never runs beside the preload's reads for long: it waits for at most one step, the step's copies (one set of staging buffers and 32 experts of read-ahead) finish outside the gate, and the preload resumes only 0.5 s after the reply.

The preload's log said "paused while the engine was busy" after every load of `dllm serve`: it compared the gate's last foreground release at the first step with the one at the end, and the server creates its session right after `Engine.Load` returns, when the first step has run. `/health` takes no gate. The log now counts the time the preload waited for foreground work and names it only past twice the idle threshold.

**What would change it.** A drive or a RAM size where the preload's reads cost a request more than its hits save: a list much larger than the request's experts on a slow disk, with the request arriving during the preload; then cap the bytes or stop the preload at the first request.

## Layer rebuild only at a turn's start
**Decision (2026-12-22).** The layer rebuild (`memory-rebuild=on`, off by default) acts only at the start of a turn (`Session.Sync`, through `Engine.EnsureReady`, before the turn's prefill). The memory governor's idle check (`EngineBackground`'s memory job) still samples, drops and grows pages and releases the optional items, and its samples still raise a rebuild request, but it no longer performs one.

**Why.** An idle rebuild held the gate for seconds on the background loop and could not be cancelled: a request or `Engine.Dispose` that arrived meanwhile waited for it, the longest gate hold of any background job, and it wrote session state from the scheduler's thread. What it bought is a rebuild before the next request instead of at it, and the trigger never fired under real pressure on the RX 6800 (a second process holding 12-14 GiB took cache pages and never demoted a high-class buffer of ours; [design-memory.md](design-memory.md#layer-rebuild)). The turn-start rebuild keeps the feature where it is cheapest to reason about: under the turn's own gate lease, before its prefill, so the reply runs on the new plan from its first token. `LayerRebuildMonitor.MeasuredFor` stays: the last reply before pressure that began while the engine was idle would still refuse the rebuild the next turn considers.

**What would change it.** A driver or workload where the trigger fires and the first request after an idle spell pays a rebuild that a measured idle rebuild would have hidden; then an idle rebuild that yields to a waiting request (a cancellable build) rather than the one removed.

## Weights in buffers of 64 MiB, the largest first
**Decision (2026-12-22).** The weight arena of a GPU build packs the plan's requests into buffers of at most 64 MiB (`GpuArena.PackedChunkSize`), each sized to exactly the tensors it holds, a larger tensor in a buffer of its own, and creates all of them before any other buffer of the model, the largest first (`GpuArena.Reserve`, from `ModelBuilder.ExpectArena`). The plan counted the arena as 1 GiB chunks until 2026-12-30 and now counts these buffers ([Muse Glimmer 30B on a 16 GB card](#muse-glimmer-30b-on-a-16-gb-card)). No planner bound on what all processes hold, `memory-rebuild` stays off by default, and there is no post-load rebuild.

**Why.** The "cliff at about 14.5 GiB in all" of the dense models at `hog-vram=13G` ([Context and prefill batch weighed on a short turn](#context-and-prefill-batch-weighed-on-a-short-turn)) is not a share of the card. Windows decides at a buffer's creation whether it goes to VRAM or, whole, to system memory, and the free VRAM a buffer needs grows with its size: on the RX 6800 a 1 GiB or 512 MiB buffer was refused with 2,089 MiB free, a 256 MiB one with 1,322, a 128 MiB one with 1,064, a 64 MiB one with 808, while 16 and 4 MiB buffers were still placed with 760 and 628 MiB free ([design-memory.md](design-memory.md#where-the-card-refuses-a-buffer)). Neither the DXGI budget (the process ran 15.0 GiB against a 14.6 GiB budget alone on the card with nothing moved) nor the touched bytes (the decision is made before anything is touched) says it. The weights went up in 1 GiB chunks (one 763 MiB chunk for Qwen3.5-0.8B), the head and the last layers' chunk last, when the least was free: a whole chunk went to system memory with 1.9-2.0 GiB still physically free. A plan "fine over the cliff" (Qwen3.5-9B's 31 layers at 9.7G, 15.08 GiB in all) had no large buffer left to create once the card was that full: at 9G its 4 GiB of weights went up in four chunks with 6.3 down to about 3.3 GiB free, and nothing was demoted. A bound at 91% of the card hid the size rule behind a share and cut layers from such plans; packing small and creating large first removes the cause instead: the last buffers a load creates are the smallest, and they need about the 816 MiB the physically free bound already keeps.

**Evidence** (RX 6800, 2026-12-22, `dllm run` of the chat prompt, 128 greedy tokens, `--speculative off`, one run per cell, master bfcc876 against the branch; each arm planned itself, and the plans were the same unless noted; demoted is D3DKMT's figure after the load). Master lost a whole chunk on 15 of the 32 dense loads, and the branch on none:

| Model, hog | Plan | Master: demoted, decode | Branch: demoted, decode |
|---|---|---|---|
| Qwen3-0.6B, 13G / 13.3G | 27/28 layers | 0.4 GiB, 24.5 tok/s | 0, 108.8 / 104.6 |
| Qwen3.5-0.8B, 13G | master 23/24 at 32768, branch 24/24 + head at 4096 | 0.5 GiB, 20.9 | 0, 291.9 |
| Qwen3.5-0.8B, 13.3G | 24/24 + head | 0.7 GiB, 16.8 | 0, 302.3 |
| Qwen3-8B, 9G | 36/36 + head | 0.5 GiB, 20.0 | 0, 79.1 |
| Qwen3-8B, 10G | 33/36 | 0.6 GiB, 11.8 | 0, 25.8 |
| Qwen3-8B, 11G | 25/36 | 0.7 GiB, 8.3 | 0, 14.7 |
| Qwen3-8B, 12G | 15/36 | 0.6 GiB, 6.8 | 0, 9.7 |
| Qwen3-8B, 13G / 13.3G | 7/36 | 0.8 GiB, 5.4 | 0, 7.8 |
| Qwen3.5-9B, 10G | 28/32 | 0.5 GiB, 10.5 | 0, 17.7 |
| Qwen3.5-9B, 11G | 21/32 | 0.6 GiB, 7.4 | 0, 11.8 |
| Qwen3.5-9B, 12G | 13/32 | 0.6 GiB, 6.0 | 0, 8.6 |
| Qwen3.5-9B, 13G / 13.3G | 6/32 | 0.8 GiB, 4.9 | 0, 7.0 |

The other cells (Qwen3-0.6B and Qwen3.5-0.8B at 0 to 12G, Qwen3-8B at 0 and 8G, Qwen3.5-9B at 0 to 9G) demoted nothing on either arm and decoded within single-run noise (0.6B 298-332 tok/s, 0.8B 287-305, 8B 78-80, 9B 68-70 and 23.3-23.6 for the 31-layer plan at 9G). Qwen3-30B-A3B at 8G and 11G (1.6-2.0 GiB free after the load) demoted nothing.

- Qwen3.5-9B at `hog-vram=8960M`, the golden 6 GiB machine's 4096 / 128 plan with every layer and the head, which master demoted (0.8 GiB, bench 21.2 s against the 31-layer plan's 12.5): on the branch nothing is demoted and it beats the pre-90edc99 plan (32768 / 512, 31 layers) on both turns (`bench.ps1`, 3 runs alternating, each arm's context and batch forced): bench prefill 933 against 292 tok/s, decode 70.2 against 23.7, turn 4.2 s against 12.5; 3.8K (`-Mode ctx -Points 3800 -Decode 256`) prefill 1068 against 378, decode 68.4 against 22.5, turn 7.3 s against 21.4.
- Qwen3.5-0.8B at 13G decodes 292-302 tok/s against 17-21 before (and 58.8 after the rebuild of c3d02af): the model's speed on an empty card (305).
- No regression on an idle card (`bench.ps1`, 3 runs alternating, 256 tokens, greedy outputs identical): Qwen3-0.6B prefill 6381 → 6431, decode 295 → 293; Qwen3-8B 1128 → 1120, 78.1 → 78.1; Qwen3-30B-A3B 311 → 312, 81.4 → 85.5. Every golden plan is unchanged.

The layer rebuild had these cases to recover; with nothing demoted after the load it has none of them left, so it stays opt-in, as does a post-load rebuild: no measured load needs one.

**What would change it.** Another card whose sizes differ (`dllm dev memory --step --segments` measures them): a smaller chunk if a 64 MiB buffer needs much more than the planner's margin there. KV layers past about 32K tokens and the expert cache's 1 GiB pages are larger than 64 MiB; the KV cache now maps 64 MiB heaps as it grows, and the pages were never demoted at creation ([KV cache in tiled buffers](#kv-cache-in-tiled-buffers)).

## Muse Glimmer 30B on a 16 GB card
**Decision (2026-12-30).** Three rules came out of running `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (14.6 GiB, 52 layers of 260 MiB, a 721 MiB head) on the RX 6800:
- The plan counts the weight arena as the build creates it (`GpuArena.Committed`), not as 1 GiB chunks.
- A dense model that does not fit whole is planned with the head on either device (`HeadPlacement`). The estimates decide ([below](#output-head-beside-cpu-layers-the-estimates-decide)).
- GQA groups of 16 decode through `attn_group.hlsl` below 2048 keys and `attn_tile.hlsl` from there; from 16 rows they always run tiled, one token per tile.

**Why.** At a context of 4096 the plan had 51 layers on the GPU and the head on the CPU: 658 MiB of the 13,902 it counted for weights were chunk tails no buffer takes, and a token read the 721 MiB head from RAM where one layer is 260. Counted as built, everything needs 14,547 MiB with batches of 128 and 14,590 with 256, and 14,316 are usable: 231 MiB short, so one layer stays on the CPU. The margins did not change: 1,069 MiB are physically free after the load and nothing is demoted.

**Evidence** (`ctxbench`, `-c 4096`, 96 tokens decoded, median of 3):

| Plan | Decode at 128 / 2K / 4K keys | Prefill to 4K |
|---|---|---|
| before: 51 layers, head on the CPU (one reply after 6 tokens) | 14.3 tok/s | |
| 51 layers + head, per-head decode attention | 21.6 / - / 20.4 | 163 tok/s |
| 51 layers + head, tiled attention for every batch | 21.2 / - / 21.0 | 163 |
| 51 layers + head, the rule | 22.2 / 21.4 / 21.2 | 162 |

- *Estimates.* Decode 20.9 / 20.8 / 20.8 (6%, 3% and 2% low); with the per-head kernel's reads it said 18.9 at 4K, 7% low. Prefill 173 to 4K (7% high). The constants stay: they are fitted to every family.
- *Attention kernels* (GpuBench `attndecode` and `attntile`, one token, us per layer at 512 / 1024 / 2048 / 4096 keys): per-head 23 / 30 / 58 / 109, grouped 8 / 18 / 30 / 64, tiled 22 / 22 / 23 / 28. Attention is 0.5 ms of a 45 ms token at 128 keys and 2.2 ms of 47 at 4K. At 64 to 256 rows one token per tile beats two by 6-12%.
- *The CPU layer in prefill.* A batch of 128 spends about 410 ms in it and 380 on the 51 GPU layers. Streaming it (26 ms of upload, 7 of GPU work) would prefill at about 300 tok/s, and does ([below](#prefill-stream-the-familys-own-blocks-in-parts-of-16-mib)).
- *Head beside CPU layers on small models.* Qwen3.5-0.8B in 450 MiB: 2 layers and the head decode 66.5 / 46.9 tok/s at 512 / 2K, 11 layers without it 55.1 / 46.0. Qwen3-0.6B in 512 MiB, where both placements read about the same bytes: 53.6 / 36.3 against 51.4 / 38.4, with an estimate that promised 15% and 7%.
- *Golden plans.* The dense models gain a layer or the head where the tails had cost one, forced layer counts take the head where it fits, and the MoE caches gain a few slots.

**Parity** (llama.cpp on the CPU, `MuseGlimmerModelTests`):

| Text | Top-1 | KL mean | KL median |
|---|---|---|---|
| 2 chunks of 512, 510 positions | 98.8% | 2.9e-3 | 9.7e-5 |
| 2 chunks of 3072 (past the window), 3070 positions | 98.1% | 2.8e-3 | 1.6e-3 |
| llama.cpp against itself: fp32 KV, no flash attention, first chunk of 3072 | 98.4% | 2.8e-3 | 1.6e-3 |

The long text misses the usual median bound of 1e-3 because both sides round the activations to int8: our fp32 GEMMs are 1.3e-3 from llama.cpp and 1.3e-3 from our int8 ones, the error is the same at every depth, and llama.cpp is no closer to itself. Its bound is 2.5e-3. K and V stay below 8.6 and 40.2 after 512 tokens, far from fp16's range.

**What would change it.** 231 MiB more of usable VRAM (the whole model on the GPU).

## Output head beside CPU layers: the estimates decide
**Decision (2026-12-30).** Where a dense model does not fit whole, the head replaces GPU layers when the estimates say a short turn (512 prompt tokens, 256 generated) is faster and decode is not slower over the context: the mean of the relative speeds at 512 keys, half the context and all of it (`DecodeGain`), where 0.5% counts as a tie (`NearTie`), which the faster short turn wins. The rule that it must also read 10% less from RAM (`HeadGain`) is gone. The decode estimate of a dense CPU layer gets two costs it lacked: 2.5 CPU calls (0.2 ms, the fork and join of its matmuls) and its KV at 1.75 times its bytes (fp16 converted per token).

**Why.** The estimate priced a CPU layer as bytes over bandwidth. That is right for the head and too cheap for layers, so it promised gains for the head that were not there, and the threshold covered for that on one model. It also stopped good trades and let bad ones through.

**Evidence** (RX 6800 and Ryzen 7 5700X, `-c 4096`, no speculation, `ctxbench`, medians of 3; decode tok/s at 512 / 2K / 3900 keys, prefill tok/s to 512):

| Setup | Head on the CPU | Head on the GPU | Short turn | `HeadGain` | Now |
|---|---|---|---|---|---|
| Qwen3.5-0.8B, 480M, 12 layers or 3 | 47.0 / 45.7 / 43.9, 360 | 48.0 / 46.1 / 41.7, 243 | 6.9 or 7.4 s | GPU | CPU |
| Qwen3.5-0.8B, 520M, 14 or 4 | 50.3 / 50.3 / 47.7, 376 | 49.7 / 47.7 / 44.0, 245 | 6.5 or 7.2 s | CPU | CPU |
| Qwen3.5-0.8B, 640M, 18 or 8 | 60.3 / 60.4 / 57.9, 498 | 59.0 / 57.3 / 52.0, 302 | 5.3 or 6.0 s | CPU | CPU |
| Qwen3-0.6B, 512M, 13 or 7 | 53.0 / 42.0 / 32.1, 2239 | 55.6 / 39.7 / 28.3, 2984 | 5.1 or 4.8 s | CPU | CPU |
| Qwen3-8B, 3G, 23 or 19 | 12.8 / 12.1 / 11.0, 692 | 12.7 / 11.8 / 10.5, 673 | 20.7 or 20.9 s | CPU | CPU |

- *Muse Glimmer at 8K.* 52 layers, or 50 and the head: 17.2 / 17.3 / 16.6 / 16.8 or 18.7 / 18.8 / 17.4 / 17.8 tok/s at 128 / 1K / 4K / 8K keys, prefill to 4K 357 or 333. Both rules take the head, now that the stream prefills the CPU layers.
- *Fit.* Over these three models with 5 to 23 layers on the CPU (48 decode rates) the mean error falls from 21% to 3%. Not in the fit, all on the CPU at 2K keys, measured / before / now: Qwen3-0.6B 27.9 / 35.2 / 25.1, Qwen3.5-0.8B 31.7 / 37.0 / 30.8, Qwen3-8B 5.7 / 6.2 / 5.6, Llama 3.2-1B 16.9 / 22.2 / 20.0, Granite 4.2-3B 9.1 / 13.5 / 11.6.
- *Long contexts.* Qwen3-8B at 5G and 32K, 20 layers or 18 and the head: 11.0 / 9.3 / 5.8 or 11.9 / 9.7 / 5.6 tok/s at 512 / 4K / 16K keys, prefill to 16K 553 or 543. The old rule kept the 20 layers; the plan now takes the head. A later build, medians of 3, at 512 / 4K / 16K / 24K / 32600 keys: 11.5 / 9.2 / 5.3 / 4.2 / 3.6 or 12.4 / 9.5 / 5.3 / 4.0 / 3.3. Both estimates are 25 to 35% high from 16K on.
- *Three points, relative.* Half the context alone is a coin toss at long context: there the head gains 0 to 1% by the estimates and the ends differ. Seconds per token added at half and full let the full context decide, 3 to 4 times larger, though most chats fill little of a 32K context. The mean of the ratios gives each point one voice: measured above, +7.5%, 0 and -8.7%, a mean of -0.4%, which goes to the faster short chat. By the estimates, for Qwen3-8B on 1.5 to 8 GB, the head gains 5 to 17% at 512 keys, loses 2 to 6% when full and wins by a mean of 1 to 4% at 32K; at 16K the mean is within 0.4% of zero up to 6 GB, a tie. The margin stays small: 1% would also move Qwen3-8B at 4 GB and 4K, where 1% at 512 keys costs 3% when full and shrinks the prefill batch from 512 to 128.
- *Measured at 16K* (Qwen3-8B, medians of 3, at 512 / 8K / 16200 keys). At 4G the rule moves the plan from 22 layers to 19 and the head: decode 12.2 / 8.4 / 6.5 to 12.8 / 8.2 / 6.0 tok/s, prefill up to there 793 / 722 / 567 to 839 / 699 / 550. By the rule's own mean that is 1.9% slower, not a tie: the estimates put the full context at 7.0 against 7.3, where 6.0 against 6.5 was measured. The rule was not tuned to this case; the error is in the estimate of a CPU layer's long KV.
- *6G at 16K: the stream for long prompts.* The plan was 34 layers with the head on the CPU and no prefill stream: 27.6 / 22.1 / 19.8 tok/s, prefill 303 / 185 / 94. Two rules lost the stream. The batch rule took 512, whose scratch needs the VRAM the stream has at 128 and 256; it now keeps the stream of the 128-token plan, as it keeps the layers. And the stream was judged by a 512-token prompt only; it is now also kept when a cold 8192-token prompt prefills at least 1.5 times faster and decode loses at most 5% (`LongPromptPays`). The plan is now the same 34 layers with the stream at batch 256: by the estimates prefill 1007 / 736 / 573 against 357 / 289 / 240 (not measured yet). Where the stream would cost one of the last CPU layers, 11% of decode, the layer stays: 5.875G and 6.0625G still prefill without it. Weighing prompts of half and all of the context in every turn was tried and dropped: the stream then nearly always won, also at 4K with three sessions, for 5% of decode. `auto:N` also tries its context without the stream, which may cost the layer that keeps decode above the floor (Qwen3-0.6B at 2 GB and 32K).
- *Golden plans.* Only the head changed, to the GPU for 1 to 6 layers less: Qwen3-8B at 16K on 2, 4 and 6 GB, Qwen3-0.6B at 32K on 2 GB, Qwen3.5-0.8B at 32K on 1 GB. No context or batch changed.
- *Without calibration* a CPU call now costs 70 us instead of nothing (65 to 81 measured), so CPU layers and CPU experts are estimated 2 to 22% slower. One golden plan changes: MoE 30B at 4 GB with `decode-miss=upload` caches its experts instead of computing them on the CPU. The constant was measured on the expert path (`MeasureCpuCall`), so it belongs in every estimate that has no measurement of its own: uncalibrated MoE plans, and the fallback when a calibration fails or reads nonsense.
- *With speculation.* A draft and its check use the head too, which the choice does not count: Qwen3.5-0.8B with its MTP layer finishes the short turn 1-7% sooner with the head on the GPU at 450M to 640M (6.4 or 6.0 s, 6.1 or 5.9, 5.9 or 5.8, 5.2 or 4.9), where the plan keeps the layers.
- MoE families are unchanged: their CPU layers have constants of their own.

**What would change it.** An estimate of a speculative step for partial offloads, which would let the choice count the drafts.

## The budget share is 95%
**Decision (2026-12-31).** A plan fills up to 95% of the free DXGI budget where the physically free VRAM bounds it too and demoted memory can be read after the load, else 92% as before. A load above 92% whose weights land in system memory is planned once more at 92%, and the engine keeps that share for its later builds (layer rebuild, device loss). `dllm recommend` plans with the same share. The debug key `vram-budget-share` sets another one.

**Why.** On an idle RX 6800 the physically free bound then rules (14,736 MiB usable instead of 14,311) and Muse Glimmer Q4_K fits whole at 4K and 8K, 23% and 47% faster, and at 16K by under 42 MiB. Longer contexts keep more layers or the head on the GPU. A first round the same day kept 92%: the KV cache started at 4096 tokens, and at 95% a program that took 256 MiB before the conversation passed them lowered the budget below what the growth needed, which ended the reply with an error. Since then [a full card takes its KV at once](#a-full-card-takes-its-kv-at-once).

**Evidence** (`ctxbench`, 200 tokens per point, `--speculative off`, system otherwise idle; a second process takes VRAM in 64 MiB buffers at 3K tokens and holds it):

| Muse Glimmer Q4_K, decode tok/s | 92% | 95% |
|---|---|---|
| 4K: layers on the GPU of 52 (head on the GPU everywhere); at 3800 keys | 51; 21.2 | 52; 26.0 |
| 8K: layers; at 128 / 7800 keys, nothing taken (3 loads) | 50; 18.7 / 17.7 | 52; 27.5 / 26.1 |
| 8K, 256 MiB taken, 3400-7800 keys (3 loads) | | 25.9-26.0 |
| 8K, 512 MiB taken (1 load) | 17.7-18.0 | 25.9-26.1 |
| 8K, 768 MiB taken, 4K-5K keys (1 load) | 17.8 | 19.1, 189 MiB demoted |
| 8K, 1 GiB taken (1 load at 92%, 2 at 95%) | 17.7-18.0 | **12.0-14.1**, 429-475 MiB demoted |
| 16K, 512 MiB taken, 3400-14K keys, whole model (1 load) | | 25.7-26.0 |
| 16K, the same, 51 layers (3 loads) | | 20.1-21.2 |
| 32K, at 128 / 2K keys (2 loads) | 17.2 / 16.8 | 21.7 / 21.3 |
| 64K, at 128 / 2K keys (1 load) | 15.0 / 14.7 | 17.2 / 16.8 |

- Up to 512 MiB taken nothing was demoted at any sample, also with our usage 461 MiB over the budget. Beside 768 MiB the 95% plan had weights demoted and was still the faster one; beside 1 GiB it was the slower one, while the 92% plan had 166 MiB physically free. So the larger share starts to cost speed between 768 MiB and 1 GiB. Once the other program gave the memory back, nothing was demoted at the next point and decode was at 25.9 tok/s again after one more.
- At 16K the whole model fits by less than 42 MiB: when the desktop held 815 MiB instead of 773 the plan had 51 layers.
- The rows at 768 MiB, 32K and 64K are of commit 3c26ab91.
- Five more loads at 8K: whole each time, 27.2-27.4 tok/s, nothing demoted.
- `bench.ps1`, 3 runs alternating, 95% against 92%: Qwen3-8B decode -0.2%, prefill +0.2%; Qwen3-30B-A3B +3.9% and 0.0% (4201 expert slots instead of 4056 at 16K); Qwen4-35B-A3B -0.3% and +0.3% (3346 instead of 3202). The MoE models grew past 4096 tokens beside 512 MiB with nothing demoted (1 load each). Qwen4's greedy text differs between the shares, since other experts miss and run on the CPU; with `decode-miss=upload` it is the same.

**What would change it.** Programs that commonly take 1 GiB or more after the load, or a card where the weights are demoted with the physical margin kept.

## A load that runs out of VRAM is planned smaller
**Decision (2026-12-30).** After a load runs out of video memory, every retry must plan fewer bytes than the build that failed (`ModelBuilder.PlanBelow`); steps that do not are skipped without building. The exception is the retry of a demoted load at [the smaller budget share](#the-budget-share-is-95): when more VRAM is free by then, it may hold as much again (2026-12-31). A retry with fewer layers keeps a head that was on the CPU there. The layer rebuild compares placements by their bytes (`PlacementPlan.PlacedBytes`), not by their layer count.

**Why.** What one step gives up can make room for something else: fewer layers for the head, or for the prefill stream. Such a plan asks for as much as the one that failed. And since the head can replace layers, 4 layers with it may take more than 9 without.

## No output head split between GPU and CPU
**Decision (2026-12-31, confirmed 2027-01-02).** The output head stays on one device. A head split by rows, the GPU computing the first ones and the CPU the rest, was built behind a debug key and never run on a real model on a GPU; it is not in the engine.

**Why.** It would fill the VRAM that the layers leave over when the head, one piece of up to 800 MiB, does not fit. It was meant for Muse Glimmer Q4_K, whose head the 92% plan put on the CPU at 32K; at [95%](#the-budget-share-is-95) it is on the GPU up to 48K. On other cards and models the window is too rare to pay for a second head path, its planner part and logits whose rows are rounded by two devices.

**Evidence** (computed on 2027-01-02, nothing measured: the planner's plans, then the head's bytes that fit beside them at the CPU's rate less the GPU's and 0.15 ms for one more submission; RAM read at 31 GB/s, VRAM at 130, 300, 300 and 360 GB/s on 4, 6, 8 and 12 GB). The grid is the 26 catalog entries (7 of them MoE, which the split does not cover), the four card sizes, 300 to 1000 MiB held by the desktop in steps of 50, and contexts from 4096, doubling, to the larger of `auto`'s and `auto:agents`' choice: 5910 cells.

| At least 10% faster decode | Cells | Context | Mean gain |
|---|---|---|---|
| Qwen3.5-9B Q4_K_M, 6 GB, 450-650 MiB held | 5 of 60 | 4K, 8K | 17% |
| Qwen3-4B Q4_K_M, 8 GB | 3 of 60 | 32K | 15% |
| Qwen3-8B Q4_K_M, 8 GB | 1 of 60 | 16K | 11% |
| Qwen3-1.7B Q8_0, 6 GB | 1 of 60 | 32K | 13% |

- That is 0.2% of the grid, with 22% at most. With RAM at 60 GB/s it is 10 of 6279 cells, 9 of them Qwen3.5-9B on 6 GB. No model gets there on two card sizes.
- *The window of Qwen3.5-9B at 4K.* Its 32 layers fit without the head from 4832 to 5184 MiB of usable VRAM (`--vram-limit`). Above that the plan puts the head on the GPU and a few layers on the CPU, which is as fast.
- *Speculation* (Qwen3.5's default) changes none of these figures. A draft reads the head on the CPU again, about 27 ms on Qwen3.5-9B, so by the step model drafts lose there and `auto` decodes plainly, with the split or without.

**What would change it.** A dense model with a vocabulary of 250K rows or more whose head the plan leaves on the CPU at common VRAM sizes (6, 8, 12 or 16 GB, not in a window of 350 MiB).

## Attention queries stay in fp32
**Decision (2026-12-30).** Q is no longer rounded to fp16 for small batches, on either device and in every family. Only DirectML's attention takes it in fp16.

**Why.** The rounding was there to match llama.cpp, which stopped doing it, and it made attention depend on how a prompt is batched. Without it the F32 synthetic Muse Glimmer models agree with llama.cpp to a mean KL of 6e-7. What it changed for resumed prompts is measured [above](#resumed-prompts-against-fresh-ones-on-qwen4-35b).

## Prefill stream: the family's own blocks, in parts of 16 MiB
**Decision (2026-12-30).** `GpuLayerStream` builds the layer's GPU blocks with streamed weights instead of recording Qwen3's graph itself, so every dense family streams: Muse Glimmer (post norms, separate gate, window), Qwen2.5, Llama and Granite. A layer goes through the VRAM buffer in parts of at most 16 MiB, with the FFN cut over its hidden units.

**Why.** On a 16 GB card Muse Glimmer at a context of 4096 leaves 27 MiB beside 51 layers and the head. An FFN matrix is 71 MiB, so a buffer for whole matrices would have cost a decode layer; the parts, one layer's KV and the norms take 20 MiB there, 24 at 8K and 48 at 32K. Because the buffer is small, Qwen3-8B at a limit of 5G now streams its one CPU layer too, and in 2 GiB it keeps one GPU layer more.

**Evidence** (RX 6800, `ctxbench`, median of 3; prefill tok/s of the segment up to each point, then decode there):

| Setup | Point | Prefill before | after | Decode before | after |
|---|---|---|---|---|---|
| Muse, `-c 4096`, 51 layers + head | 128 / 1K / 3900 | 154 / 186 / 160 | 303 / 334 / 314 | 21.9 / 22.0 / 21.1 | 22.0 / 22.3 / 20.5 |
| Muse, `-c 8192`, 52 layers, then 50 + head | 128 / 1K / 4K / 8000 | 280 / 376 / 356 / 339 | 290 / 348 / 331 / 317 | 17.2 / 17.3 / 16.6 / 16.8 | 18.7 / 18.8 / 17.4 / 17.8 |
| Muse, `-c 32768`, 48 layers | 128 / 1K / 4K / 12K | 67 / 77 / 66 / 56 | 229 / 342 / 336 / 315 | 11.1 / 10.9 / 10.4 / 10.1 | 10.9 / 11.0 / 10.5 / 10.4 |
| Qwen3-8B at 3G, 23 layers (streamed before) | 128 / 1K / 3900 | 385 / 695 / 667 | 381 / 696 / 659 | 12.5 / 12.3 / 10.5 | 13.3 / 13.2 / 11.3 |
| Qwen3-8B at 5G, 35 layers + head | 128 / 1K / 3900 | 340 / 549 / 392 | 737 / 1149 / 989 | 56.4 / 57.8 / 51.2 | 57.5 / 60.1 / 53.2 |

- *Estimates.* The Muse prefill estimates are within 15% of these (1% high to 13% low past the first batch). The cost model now counts the window's KV rows and the separate gate.
- *A context of 8192.* With the CPU layers cheap in prefill, the planner takes 50 layers and the head over 52 layers there: 8% more decode for 7% less prefill.
- *Decode.* With the stream on and off in turn, 3 runs each, Muse decodes 20.8 tok/s at 3900 keys either way.
- *Parity.* The real file against llama.cpp with 51 layers and the 52nd streamed: top-1 98.8% / 98.2%, KL mean 2.9e-3 / 2.8e-3, median 9.9e-5 / 1.6e-3 on the texts of 512 and 3072, as without the stream. The synthetic models with half their layers streamed pass at batches of 7, 64 and 256, whole and with a tiled FFN (`MuseGlimmerGpuTests`), and Qwen2.5-0.5B, Llama 3.2-1B and Granite 4.2-3B with the stream on and off (`DenseFamilyGpuTests`).

**What would change it.** A card with a faster link and slower compute, where the submissions of small parts would show; then `StreamedLayer.PartBytes` should follow the VRAM left.

## Sliding-window KV: only the window's rows
**Decision (2026-12-30).** A layer with a sliding window keeps window + reserve + 1024 rows of K and V: 7168 for Muse Glimmer (window 2048, reserve 4096). The buffer is linear and its rows move to the front when it is full. The plan takes a reserve of 1024 where that puts another layer or the head on the GPU and decode is estimated at least 5% faster (`SmallReserveGain`: the mean over 512 keys, half the context and all of it). How it works: [design](design.md#muse-glimmer).

**Why.**
- *Memory.* 39 of the 52 layers read the last 2048 keys and held all of them. At 32K the KV on the GPU falls from 1536 MiB for 48 layers to 689 for all 52.
- *A linear buffer, not a ring.* A window that wraps would need a second range in every attention kernel, the DirectML graphs, the snapshots and the stream. The move is 6 MiB per layer at most, once in 1024 tokens or more, copied inside VRAM.
- *The copies are submitted at once*, before the pass, not in its command list. A pass whose work cannot be submitted discards it, and the origin would then point at rows that never moved.
- *A reserve.* A chat turn drops the previous reply's reasoning and goes back by its length. Within the reserve that costs nothing; past it the window before the new position is gone and the prompt is read again from the start (about 300 tok/s).
- *5% for the small reserve.* With 1024, a client that does not send the reasoning back pays that after every reply longer than 1024 tokens: 27 s at 8K tokens. A reply of 1500 tokens at 17 tok/s takes 88 s, and 5% saves 4 of them, so it breaks even when one turn in six goes back too far; 1% would need one in thirty. By the estimates for this model on 6 to 16 GB, the shorter reserve often buys one layer of many, 1 to 5%, which the plan now declines; the last layers, 11 to 19% each, it still takes.

**Evidence** (RX 6800, Q4_K, `ctxbench`, 64 tokens decoded, medians of 3, before / after):

| Context | Layers on the GPU | Keys | Decode tok/s | Prefill tok/s up to there |
|---|---|---|---|---|
| 4096 | 51 + head, both | 512 / 2K / 3900 | 21.7, 21.2, 21.0 / 21.6, 21.3, 21.1 | 331, 327, 319 / 329, 326, 319 |
| 8192 | 50 + head, both | 512 / 4K / 7900 | 18.4, 17.5, 17.6 / 18.4, 17.7, 17.6 | 347, 336, 325 / 346, 336, 325 |
| 32768 | 48 / 52, head on the CPU | 512 / 16K / 32600 | 10.9, 10.2, 9.9 / 17.2, 16.6, 16.4 | 339, 315, 289 / 334, 307, 282 |

- *Around a move.* At 32K the 64 tokens from 7120 keys, which include the first move, decode at 16.8 tok/s and those from 7300 at 16.7.
- *Repeated* on the final commits against the build before (medians of 3, same points): at 8K 18.3, 17.6, 17.6 / 18.6, 17.9, 17.6 tok/s, at 32K 10.9, 10.2, 9.9 / 17.0, 16.5, 16.3; prefill at 32K 340, 317, 290 / 335, 307, 282.
- *Prefill at 32K* is 1 to 3% slower: beside 52 layers there is room for batches of 128 instead of 512.
- *Same text.* With 48 layers on the GPU and 4 streamed, a chat of 6 turns up to 14K tokens and two edits give the same greedy replies, token for token, as before. The synthetic models match an untrimmed cache bit for bit, except with DirectML, which pads its keys to the cache's size (1.0e-3).
- *Parity with llama.cpp* is unchanged: 98.8% / 98.2% top-1, KL mean 2.9e-3 / 2.8e-3 on the texts of 512 and 3072.
- *Going back.* In that chat every next turn reused the whole history, and so did replacing the last question at 11.6K tokens. Editing the second question (2.7K tokens in) read the prompt again, 8.1 s, where the whole cache reused it.

**What would change it.** Clients that often go back more than 4096 tokens: a larger reserve costs 1 MiB per layer and 1024 tokens. Agents that need their system prompt on disk: the disk cache stores whole prefixes, and a prompt over 7168 tokens has dropped rows ([limits](design-prefix-cache.md#limits)).

## Muse Glimmer: reasoning off opens the answer
**Decision (2026-12-30).** With reasoning off and no tools the prompt ends in ` to=user<|message|>`, so the model writes the answer at once. With tools nothing is forced: the system turn states the lowest strength and the model may still think.

**Why.** The templates have no off, and at the lowest strength the model still thinks: "What is the capital of Australia?" takes 99 tokens at `low` and 2 at `off`.

**Evidence.** About 100 replies of the 30B Q4_K file at `off`: 35 prompts in several languages, some with more than one seed, and 7 conversations of several turns. They were direct and sensible except one, whose answer to a Japanese prompt went on with its reasoning ("Wait - need think? ..."). With tools, `off` still thinks briefly before a call.

**What would change it.** A template with an off, or a rate of leaks that users notice; the fallback is the lowest strength without the opening, at the price of a short reasoning in every reply.

## Muse Glimmer: text only, no DFlash
**Decision (2026-12-30).** The repository's mmproj and DFlash files are not used. The catalog lists neither, the file pickers leave them out, an mmproj next to the model is ignored and an explicit `--mmproj` is an error.

**Why.**
- *Images.* The engine's vision encoder is Qwen3-VL's; this model has one of its own, so images need a new encoder, preprocessing and splicing. On a 16 GB card its 1.55 GiB would also take VRAM the text model has already used up: the plan is 231 MiB short of holding the model whole.
- *DFlash.* The draft model is a second network that reads the hidden states of several target layers and drafts a block of tokens. The engine's speculation drafts with a layer inside the model's own file. Its 1.75 GiB would push more layers to the CPU here. Decode there is bound by what a token reads from RAM.

**What would change it.** Cards with 24 GB or more among the users, where both fit.

## Muse Glimmer in the catalog: ranked below Qwen4
**Decision (2026-12-30).** The catalog has the publisher's Q4_K (14.6 GiB, rank 95) and a Q8_0 (27.6 GiB, rank 94), below the Qwen4-35B-A3B files and above Qwen3.5-35B-A3B.

**Why.** It is a dense 30B: every token reads all the weights, so it is only fast where it fits in VRAM, while Qwen4-35B-A3B reads its few active experts. `dllm recommend` on the RX 6800 with 32 GB RAM estimates 25 tok/s for the Q4_K (26-27 measured at a 4K context, whole on the GPU) and 2.2 for the Q8_0, against 45 for Qwen4-35B-A3B Q4_K_M, which it picks.

**Evidence.** Plans for 19 combinations of VRAM and RAM never pick Muse Glimmer. The Q4_K's estimates: 1.6 tok/s on the CPU, 3.2 on an 8 GB card, 5.8 on 12 GB, 22-23 from 16 GB; the first two are below the 5 tok/s floor (`RecommenderTests`). For agents it is slow or unfit: `--context auto:64K` on the RX 6800 gives 32K at about 21 tok/s, with one layer on the CPU.

**What would change it.** Measured quality against Qwen4, or a faster plan at long context.

## The library picks an adapter by index only
**Decision (2026-12-22).** `EngineOptions.AdapterIndex` stays the library's only adapter choice: an index in DXGI's high-performance order, null for the first hardware adapter. It may name WARP, as documented on the property (1a4c041); the library neither lists adapters nor offers a WARP option. The CLI's `--device warp` and `gpu:N` find the index.

**Why.** WARP runs every kernel on the CPU and is a device for correctness checks, not for an application; a public adapter listing or WARP switch would be API to keep for no user of the library today, and an explicit index already reaches WARP for those who need it.

**What would change it.** A library user that has to choose among several GPUs by name, or to run on WARP without the CLI's lookup; then a public adapter listing in `PublicAPI.Unshipped.txt`.

## KV cache in tiled buffers
**Decision (2026-12-22).** Where the device has tiled resources of tier 2 or more and VRAM of its own (`GpuDevice.TiledBuffers`), a GPU KV layer's K and V, and a Qwen4 QSA layer's indexer keys and pools, are reserved resources of the full capacity whose tiles are mapped to heaps of at most 64 MiB as the context grows (`GpuDevice.CreateTiledBuffer`, `MapTiles`); a growth maps the new tiles in place, with no copy and no second buffer, and a shrink releases the heaps past the rows kept. Elsewhere (UMA adapters, WARP) a resize still makes new buffers and copies the rows. The expert cache keeps its pages of up to 1 GiB, and the plan, the KV accounting (`TakeKv`, exact row bytes) and the step sizes do not change.

**Why.** Measured where large buffers are created late on the RX 6800 (`hog-vram` sweeps, another process holding 4.4 GiB, a dense model filling the card at 128K, the KV cache lending and returning expert-cache pages, the MTP head), only one case moved memory to system memory: a KV layer of 200-340 MiB, regrown past about 200K tokens with 1.7-1.9 GiB free. Windows placed the new KV buffer and demoted a whole 586 MiB expert-cache page to make room for it (the lowest residency class, as 4.5 of [design-memory](design-memory.md#residency-priorities) intends), which the governor then dropped, at every growth step. The committed resize also held the old and the new storage of a layer at once. With 64 MiB heaps and no copy nothing is demoted and no page is lost. Expert-cache pages, scratch and the MTP head's experts were never demoted at creation: they are created first, or with at least 2.8 GiB free.

**Evidence** (RX 6800, `dllm dev ctxbench` over docs/, `--speculative off`, prefix cache off, decode 64 tokens; master abfa851 against the branch; demoted is D3DKMT's figure, logged at each buffer's creation in a measurement build):
- Qwen4-35B-A3B at `-c 393216`, nothing else on the card: master demoted a 586 MiB cache page at the KV growths to 233K, 307K and 348K tokens (`dropped expert cache pages 1`); decode at 200K 20.5 tok/s and at 300K 18.6, with 53% and 21% expert hits. The branch demoted nothing: 35.7 and 29.7 tok/s, 63% and 42% hits; prefill 604 / 559 against 626 / 559.
- No regression on an idle card: Qwen4-35B-A3B at `-c 73728`, 2 runs alternating: 16K prefill 1093-1349 against 1379-1390, decode 43.5-44.5 against 45.0-46.8; 64K prefill 1464-1489 against 1488-1489, decode 45.0-45.3 against 48.6-49.8. `dllm run`, 256 tokens, 3 runs alternating: Qwen3-8B decode 78.7-80.2 against 80.0; Qwen3-30B-A3B 81.8-83.0 against 82.1-82.5. Greedy outputs identical on Qwen3-0.6B, Qwen3.5-0.8B, Qwen3-8B, Qwen3.5-9B and Qwen4-35B-A3B over a 6.9K-token prompt (past the first growth).
- No demotion before or after in the rest of the sweep: Qwen3-30B-A3B at `hog-vram=4G` to 13G (the last cache page created with 2.9-3.2 GiB free); Qwen3-30B-A3B, Qwen3.5-35B-A3B and Qwen4-35B-A3B beside another process holding 4.4 GiB; Qwen3.5-9B at `hog-vram=4900M` and `-c 131072` to 126K (the plan's 9.66 of 9.68 GiB: the last 256 MiB KV buffer was placed with 954 MiB free); `dllm serve` with Qwen4-35B-A3B after a 122K-token request, the three lent pages grown back with 4.8, 3.8 and 2.8 GiB free; the MTP head's 432 MiB expert buffer created with 3.2-3.6 GiB free at `hog-vram=0` to 3G (from 4G the plan has no GPU MTP head).

**What would change it.** A demotion measured in an expert-cache page at its creation or regrowth: pages backed by 64 MiB heaps the same way (the kernels bind 16 pages as root descriptors, so a page stays one resource), with a probe that reads every heap. A driver where tiled buffers read slower: `TiledBuffers` off there.

## Calibration samples start after the compiles
**Decision (2026-12-24).** `AdaptiveTiming.SecondsPerPass` starts its 50 ms slice after the warm-up pass, and discards passes until the device has worked for 20 ms (`SettleSeconds`, measured seconds, at most a slice of wall clock) before the first sample. Work on the CPU alone does not settle, nor does `SecondsPerRep`, whose sizing repetition already follows the compiles. The cost model's schema went up, and the version of the timed loops (`AdaptiveTiming.Version`) entered the selectors' stamps: every machine measures again. The kernel store's schema stays, since a file of another schema is dropped with its blacklist, and a candidate that lost the device would run again. The calibration budget counts about 30 ms per settled loop.

**Why.** The slice started before the warm-up pass, the one that compiles the pipelines of every unit but the first. With an empty shader cache the compiles used it up, and the loop stopped at its minimum of 3 samples, taken right after the GPU had idled. The low matvec rate changes plans: under 300 GB/s decode submits fewer layers at a time, and Qwen3-30B-A3B on 12-15.2 GiB takes an 8K context instead of 16K. That the first passes read low because the GPU clocks down is inferred from the numbers, not measured.

**Evidence** (RX 6800, `dllm calibrate --full`, 5 cold runs with a new profile each and 5 warm ones, before at 00cb6c76; medians, ranges in brackets):

| | Before, cold | Before, warm | After, cold | After, warm |
|---|---|---|---|---|
| Matvec, GB/s | 310 (252-401) | 407 (406-408) | 403 (402-407) | 406 (405-406) |
| Dependent small kernel, us | 3.7 (3.6-4.3) | 3.7 | 4.2 (3.8-4.3) | 3.7 |
| Whole command, s | 28.8 (28.7-31.0) | 6.3 (6.3-6.4) | 30.3 (30.2-31.8) | 8.0 (8.0-8.1) |

GEMM (8.9 TFLOP/s), copy (14.13 GB/s) and every selector's choice are the same in all 20 runs. The small kernel's time, from `SecondsPerRep`, still reads up to 0.6 us high in a cold run, as it did before.

**Settling only where a compile can precede the samples.** The first version settled `SecondsPerRep` too. Its extra load moved `split16-long` of `int8-gemm-tiles` from 3180-3300 to about 3345 us in warm runs (the RX 6800 slows once loaded for some 0.2 s), across the 1.05 margin: 2 of 13 calibrations chose `split16`, which prefills 1-2% slower. Without it 13 of 13 keep `split16-long`.

**The selectors.** Those with several units (`wave-reduction`, `weight-buffers`, `attn-wave`'s decode, the int8 and DirectML GEMM classes) had the same flaw; those with one unit started the slice after their compile, but sampled at once. The planar decode check of the DirectML GEMM classes had a loop of its own, the fastest of 3 from the first run, and now uses the shared one.

**A remeasure of every selector** takes one load with the shaders cached (13 s of a `dllm run`, the cost model included), two with an empty shader cache (31 and 7 s: the compiles use up the first load's budget and seven selectors wait).

**What would change it.** A device whose cold rates still differ from its warm ones: the shader compiles of `KernelCalibration.PrecompileAsync` overlap the GPU measurements, and could start after them.

# The desktop app

## Which agents get Launch
**Decision (2026-12).** Claude Code, Codex, opencode, Crush, Grok Build and DeepSeek Harness get a one-click Launch and are the release's test matrix. Claude Code for VS Code, Zed, Kilo Code, Continue, Cline and GitHub Copilot Chat get Apply config or a snippet ([design-app.md](design-app.md#agent-catalog)). Qwen Code and Aider were dropped from the catalog. An agent that cannot use this server is not listed at all.

**Why.** Each launch recipe is a promise that has to be tried again at every release, because agent tools change monthly. The first four were installed on the dev machine and could be run. A card that says only "not supported" helps nobody.

**What would change it.** An agent of the second group that takes its endpoint per process and that users ask for.

## The agent catalog is code, not a downloaded file
**Decision (2026-12).** `AgentCatalog` is a list of records in the app; adding an agent takes an app update.

**Why.** A remote list that says which programs to start and which files to write would be a way to run code on every user's PC.

**What would change it.** Nothing foreseen; agent changes that come faster than Store updates would first be answered by snippets.

## Launch and Apply config, not a changed default
**Decision (2026-12).** Launch gives the endpoint to one process and writes no file the user owns. Apply config writes one entry named `directllm`, after a preview and a backup, and never sets the agent's default model. The app may not write the `env` block of Claude Code's global `settings.json`: that is a snippet only ([design-app.md](design-app.md#apply-config)).

**Why.**
- The user's agent setup must survive DirectLLM, including its uninstall. An entry nobody selects is inert when the server is gone; a changed default is a broken agent.
- The global `env` block sends every Claude Code session on the PC, the VS Code extension included, to the local model until it is reverted.
- Files are edited as text, with only the entry's bytes spliced in, because re-serialising a JSONC file loses the user's comments and formatting. Files that cannot be edited reversibly (a YAML list, an undocumented schema) get a snippet.

**Exception.** The Codex desktop app has no way to be told a model other than the default, so Connect sets it, line by line, and Restore gives the user's own back ([design-app.md](design-app.md#desktop-apps)). It is a separate button and never part of Launch: changing the default as a side effect would switch every other use of the agent without saying so.

**What would change it.** A way to select a provider per run in the desktop apps (then the exception goes); for Claude Code's block, users asking for it, behind a stronger warning.

## Agents start through cmd, not wt
**Decision (2026-12).** Launch runs `cmd.exe /d /k <command>` with the variables in that process's environment.

**Why.** A `wt` invocation hands the tab to the running Windows Terminal process, whose environment the tab then inherits instead of ours. A console child of a window app opens in the user's default terminal anyway, `cmd` runs npm's `.cmd` shims, and `/k` keeps a start-up error readable. The variables, the key among them, are on no command line and in no script file.

**What would change it.** A `wt` option that passes an environment to one tab. In the packaged app the process needs `CreateProcess` with the desktop-app breakaway policy instead, which is not built.

## Agents' background requests stay on, except opencode's title
**Decision (2026-12-14).** The Claude Code launch no longer sets `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` and `CLAUDE_CODE_DISABLE_TERMINAL_TITLE`: the prefix cache restores the main conversation after a background request ([design-prefix-cache.md](design-prefix-cache.md)). The opencode launch keeps `"agent": {"title": {"disable": true}}`. A missing `thinking` on `/v1/messages` means off, as on Anthropic's API.

**Evidence before the prefix cache** (`tools/agent-probe.ps1`, Qwen3.5-9B Q4_K_M, 64K context, prefill about 900 tok/s, decode about 60 tok/s, task "create hello.txt containing hi"):

| Agent | Result | Requests besides the conversation |
|---|---|---|
| Claude Code 2.1.346 (`claude -p`) | 2 requests, about 27 s, nearly all the first prefill (20.5K tokens at about 850 tok/s); 20.5K of 20.6K tokens cached on the second | none in `-p` mode |
| Codex 0.174 (`codex exec`, `-c` overrides) | 2 requests, 13 s | none |
| opencode 2.4.3 (`opencode run --standalone`) | 2 main requests, 10 s with the title off, 98 s with it | one title request: 476 tokens, `reasoning_effort: "low"`, no `max_tokens`; 4,052 to 5,673 tokens of thinking, 64 to 294 s, the first main request waiting behind it |
| Crush 0.105 (`crush run`) | 4 requests, 42 s, half of it a second prefill | a title request (`max_tokens` 40, 175 tokens) twice per new session; the second evicted the 17K-token prefix, 20 s instead of under 1 s |

For opencode a small-model entry with `options.reasoningEffort: "off"` did not help (it still sent `low`). Crush has no switch for its title, and used the large model for it even with `models.small` set.

**Evidence with the prefix cache** (2026-12-14, Claude Code 2.1.346 interactive and opencode 2.4.3 against `dllm serve --context auto:64K`, two turns each, Qwen3.5-0.8B on the CPU because the GPU was busy, so the request log counts and not the times; CPU prefill made Claude Code cancel its first 20K-token request at 300 s and retry in both setups):

- *Claude Code, background requests off*: the auto-mode classifier (7.4K tokens, `max_tokens` 2112, no `thinking` field) still runs after a Bash call; neither variable stops it. The conversation came back: `restored 23053 of 23053 tokens from RAM`.
- *Claude Code, background requests on*: also a title request (about 790 tokens, no tools, `max_tokens` 8192, no `thinking` field) before the first main request and after each user turn. While a missing `thinking` meant the server's default, the title took 7,452 tokens of thinking and 281 s and the classifier timed out at 60 s. With it off: 2 tokens in 4.0 s (0.2 s when repeated), and the next main request `restored 25531 of 26289 tokens from RAM`. The other 760 tokens are Claude Code's own change: it drops the previous turn's thinking from the history.
- *opencode, title on*: 5,265 tokens of thinking, 189 s, the first main request waiting behind it. It comes first, so nothing is evicted and the prefix cache cannot help. Turning its thinking off through an agent `options` entry was not tried.

**What would change it.** opencode giving its title request an output limit or a reasoning effort; a second session that runs side requests in parallel.

## Network access is a switch, off by default
**Decision (2026-12).** The app's server binds 127.0.0.1. A switch on the Server page binds `::` (IPv4 and IPv6) and then requires an API key, generated if there is none ([design-app.md](design-app.md#network-binding-and-the-api-key)). There is no TLS and there are no per-client limits. `dllm serve --host ::` does the same with a warning instead of a required key.

**Why.** Loopback-only, the first plan, shut out agents in WSL 2 (without mirrored networking) and on another PC. Listening on the network brings a firewall prompt and lets anyone on it use the GPU, so it is the user's explicit choice, and a key is the least it needs.

**What would change it.** Use over untrusted networks, which would need TLS.

## The server is off until the first Start
**Decision (2026-12).** A fresh install does not listen. The first click on Start or Launch turns the server on, and the choice is remembered across restarts and sign-ins.

**Why.** Opening a port is something the user should have asked for, and an app opened to look around should not do it.

**What would change it.** Users who install the app, start an agent by hand and find nothing listening.

## Port 3556
**Decision (2026-12).** The app and `dllm serve` listen on 3556 by default; the app offers **Try another port** when it is taken.

**Why.** 8080, the first default, is also llama.cpp's server and many dev tools'. Applied agent configurations record the port, so a clash costs more than a restart.

**What would change it.** A common tool that takes 3556.

## The app runs the engine in its own process
**Decision (2026-12).** Engine, server and window are one process.

| | In-process (chosen) | Server as a child process, GUI over HTTP |
|---|---|---|
| Crash isolation | An engine crash (a driver access violation, an OOM) takes the window with it | The window survives and can restart the child |
| GPU device loss | The engine rebuilds the device; the failed turn shows its error | Same recovery in the child |
| Memory | One process | A second .NET runtime |
| Status and events | Direct: memory status, queue, load progress, plan | Extra HTTP endpoints for plan, load progress, calibration and governor events |
| Model switch | A method call | Restart the child, or a load endpoint |
| Packaging | One exe | Single-project MSIX packs one executable, so a separate packaging project |

**Why.** It wins on everything but crash isolation, which saving conversations after every message and the crash logs soften.

**What would change it.** Frequent hard crashes in the field. `IEngineHost` is the seam where an out-of-process host can go without touching the view models.

## One session for the chat and the server
**Decision (2026-12).** Chat turns and HTTP requests share one session and one first-in, first-out queue; there is no second loaded model and no second KV cache.

**Why.** A second session costs a second KV cache in VRAM for every user, including those who never use the server. What sharing cost was a re-read of the prompt when two clients alternate, and the prefix cache removed that ([design-prefix-cache.md](design-prefix-cache.md)).

**What would change it.** Agents that need parallel requests, such as sub-agents.

## The app is unpackaged in development and MSIX in the Store
**Decision (2026-12).** One project builds both: `WindowsPackageType=None` by default, `MSIX` for the release.

**Why.**
- *Not unpackaged only*: the Store's MSIX path gives free signing, hosting and updates. An EXE or MSI submission means hosting, signing with a paid certificate and updating it ourselves.
- *Not packaged only*: a packaged debug run registers a package on every launch and needs Developer Mode, while the engine tests and `dllm` are unpackaged anyway.
- *Component packages of the Windows App SDK, not the metapackage*: the metapackage pulls `Microsoft.WindowsAppSDK.ML` and `.AI`, whose own `DirectML.dll` (18.7 MB) would land where the engine's goes. With the components, the output's `DirectML.dll` is the one the engine is tested with.

**What would change it.** Distribution outside the Store; a metapackage without its own DirectML.

## Tray icon: H.NotifyIcon's core package
**Decision (2026-12).** H.NotifyIcon (core, MIT) with the native popup menu.

**Why.** `H.NotifyIcon.WinUI` depends on the Windows App SDK 1.6 metapackage, which brings back the second `DirectML.dll`. Win32 interop (`Shell_NotifyIconW`, a hidden message window, DPI, theme and Explorer-restart handling) would be about 250 lines of our own. The price is a flat menu: the native popup mode does not clearly support submenus.

**What would change it.** A need the library does not cover; `Platform.TrayIcon` is the one class to replace.

## Chat markdown: Markdig and our own renderer
**Decision (2026-12).** Markdig parses, App.Core turns the result into plain block records, and a small WinUI view renders them.

| | Labs `MarkdownTextBlock` | WebView2 | Markdig + our renderer (chosen) |
|---|---|---|---|
| Maturity | Prerelease only (0.1.251217, 2025-12), experimental, built against Windows App SDK 1.6 | Stable | Markdig is stable; the renderer is ours |
| Streaming | Setting `Text` re-parses and rebuilds the whole message | Good with incremental DOM updates | Only the last block is rebuilt |
| Cost | A prerelease dependency on an SDK line it was not built for | A browser process tree (100+ MB), the WebView2 runtime, HTML sanitizing, focus and theme bridging | A few hundred lines and their tests |

**Why.** Answers stream, so per-block updates matter most, and a second process tree does not fit an app whose point is to leave memory for the model.

**What would change it.** A stable control that updates incrementally, or a need for math and syntax highlighting.

## App data in JSON files
**Decision (2026-12).** Settings, conversations and the agent manifest are JSON files, written whole through a temporary file and a rename. No SQLite.

**Why.** A few hundred small documents need no queries; JSON adds no native library, and a user can read or back up the files.

**What would change it.** Conversation search, or thousands of conversations.

## UI strings in .resw for both sides
**Decision (2026-12).** XAML and view models read the same `Resources.resw` files; App.Core embeds the English one as its fallback.

**Why.** One key namespace, and one test checks every language. A `.resx` per assembly would have split the strings across two formats and two lookups.

**What would change it.** A second UI that cannot read `.resw`.

## The model catalog stores headers, and ships with the app
**Decision (2026-12).** Each catalog entry carries the file's reduced GGUF header, not a serialized `ModelInventory`. The catalog is embedded; only a local override file replaces it.

**Why.**
- An inventory's manifest holds per-layer kernel and arena records, which would freeze the planner logic of the build that wrote the catalog. With the header each build derives the inventory with its own code (`CatalogHeaderPlansLikeTheFile` checks that the plans equal the real file's), at 10-30 KB a file.
- A remote refresh needs a place to host it and a line in the privacy statement.

**What would change it.** Models that should reach users between app updates.

## Recommendation: 5 and 25 tok/s on the estimate times 0.8
**Decision (2026-12-10).** *Most capable* is the highest-ranked catalog model at 5 tok/s or more, *Best experience* the highest at 25 or more without disk reads, both counted on the planner's decode estimate times 0.8. Rank is set by hand ([design-app.md](design-app.md#recommendation)).

**Why.** The solver supplies speed; quality it cannot know. The factor covers hardware unlike the machines the estimate was fitted on. When it was chosen, the estimate had no attention term and read 40.9 tok/s for Qwen4-35B-A3B Q4_K_M where about 50 was measured (RX 6800, Ryzen 7 5700X, 32 GB RAM, 2026-12-10); with the attention term and the context half full it was within 5% for that model there a day later. The thresholds themselves are starting points, not measured preferences.

**What would change it.** Measured speeds from other machines, or users who disagree with a pick.

## Quantization: the real tag, a computed width and an explanation
**Decision (2026-12-28).** The app shows a quantization as its tag with the file's average bits per weight, and explains it in a card behind an info button. Models are listed once, with their quantizations as variants ([design-app.md](design-app.md#quantization)).

**Why.** The app's users are technical but need not know quantization formats. The tag is what they meet on Hugging Face and in other tools, so it stays the primary text. What a tag means for a file is computed from its tensor table, because publishers mix types differently under the same tag: ggml-org's Q8_0 of Qwen4-35B-A3B averages 7.1 bits, with 37% of the weights in IQ4_NL.

**Rejected.**
- *Tier names ("standard", "high precision").* They do not say how far apart two files are, and hide the name users can look up.
- *The bit width alone ("4-bit").* Q4_0, Q4_K_M, IQ4_XS and MXFP4 are different methods, and none of the files is 4 bits throughout.
- *Quality figures (perplexity, KL divergence, "98% of the original").* They depend on the model, the mix and the text, and we have measured none for these files.
- *Speed labels ("fast", "slow").* The estimate in tok/s is already there.

**What would change it.** Quality measured by us, per file.
