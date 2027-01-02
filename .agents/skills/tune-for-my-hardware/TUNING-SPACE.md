# The tuning space

A tuning PR is **config-level**: it changes which value a piece of hardware gets, never how the engine computes. The test for every line of the diff: could it be written as a row in a table keyed by hardware?

## Search table

`dllm dev keys` prints every debug key with its values and default; docs/reference.md (Debug keys) explains them. These are the ones whose best value depends on hardware. Skip a row whose condition this machine or model does not meet. bench.ps1 runs every arm with `--speculative off` (PROTOCOL.md), so the rows above the speculation ones compare the trunk alone.

| Key | Try | Shows in | Applies when |
|---|---|---|---|
| `gpu-compute-units` | the adapter's real count (CUs, SMs, Xe cores) if `AdapterDefaults.Rows` lacks it; then half and double | chat prefill, ctx | any GPU; an adapter without a row takes the count its lane counts give (the load log's `GPU:` line says "from the lane counts"), else 60, the RX 6800's |
| `gpu-layers-per-submit` | 1, 2, 8, 16 | chat decode | all layers or most on the GPU |
| `gpu-frame-spin-us` | 0, 100, 2000 | chat decode | any GPU; laptops and iGPUs share cores with the driver |
| `prefill-batch` | 128, 256, 512 (MoE with an expert cache: 1024, 2048, 4096) | chat prefill, ctx | any GPU; the plan picks from these already, so a win means its choice was wrong here |
| `kernel=attn-prefill:<candidate>` | dml, own | ctx | a GPU with DirectML feature level 6.3: the candidate the calibration did not choose (`dllm calibrate --selector attn-prefill` prints both times; `dllm plan` prints a DirectML attention line or the reason it is off); a GPU with matrix units is where DirectML can win |
| `dml-attention-min-keys` | 1024, 2048, 4096 | ctx | `attn-prefill` on `dml` (chosen or forced); the 1536 default was fitted on an RX 6800 |
| `kernel=matvec-shape:<candidate>` | rows2, lanes32, lanes16-rows2, sliced (Q4_K only) | chat decode | dense model on the GPU. The calibration times rows2 and lanes32 on NVIDIA, rows2, lanes16-rows2 and sliced on Intel; on AMD and others only this key reaches them, worth a try on RDNA3/4 |
| `kernel=matvec-wave:<candidate>`, `kernel=attn-wave:<candidate>` | wave8, wave16, wave32, wave64: the ones in the lane range `dllm plan` prints | chat decode (matvec-wave), ctx and chat decode (attn-wave) | a GPU with a lane range (Intel, AMD RDNA) and shader model 6.6; NVIDIA has one wave size |
| `attn-tile` | off | ctx | any GPU: `auto` runs long prefill batches on the tiled kernel |
| `super-batch` | off, 2048, 8192 | chat prefill, ctx | a MoE model with a VRAM expert cache and every layer on the GPU (`auto` is 4096 there, else off) |
| `kernel` | `-BDebug kernel=<selector>:<candidate>` for each candidate the calibration did not choose and did not reject (`calibrate.json` and `dllm plan` show which; `dllm dev keys` lists the selectors; a pattern such as `gemm-*:fp32` forces every selector it matches, here the three int8 GEMM classes at once). PROTOCOL.md, "Kernel paths" | chat prefill, ctx, chat decode | any GPU; the calibration already timed these on its own workload, so a win here means its workload misses something on this machine |
| `prefill-pass-experts` | 8, 16, 32, 48 (default 24) | chat prefill, ctx | same as `copy-queue`; smaller for a slow PCIe link or RAM, larger where submissions are slow |
| `kernel=fp32-gemm-tiles:wave16` | wave16 | chat prefill, ctx | a GPU that runs exactly 16 lanes a wave (Intel before Xe) with fp32 GEMMs; nothing else can run it, and the calibration times it there |
| `kernel=int8-gemm-tiles:<candidate>` | split16-long, split8 | chat prefill, ctx | a GPU with shader model 6.4 whose GEMMs run int8. The calibration times both on NVIDIA and Intel Xe and split16-long on AMD; elsewhere only this key reaches them |
| `copy-queue` | the value auto did not take: `off` on a discrete GPU, `on` on an integrated one | chat prefill, ctx | a MoE model whose prefill uploads experts (a VRAM expert cache); the RX 6800 measured `on` faster (docs/decisions.md, "Expert copies on a copy queue, with route-ahead") |
| `decode-miss` | upload | chat decode | MoE model with a VRAM expert cache; fast PCIe and a slow CPU favour upload |
| `prefill-miss` | cpu | chat prefill | same |
| `expert-lru` | layer, global | chat decode | same |
| `decode-copies` | inline | chat decode, ctx decode | same, with `copy-queue` on: a copy engine that contends with the kernels for VRAM bandwidth favours inline; the RX 6800 measured `queue` 4-12% faster (docs/decisions.md, "Decode copies on the copy queue") |
| `decode-readback` | the path the calibration did not choose: `direct` or `copies` | chat decode, ctx decode | same, with `decode-miss` on `cpu`; matters most with many MoE layers and fast steps. The load prints a line when `direct` runs, or why it cannot |
| `decode-admit` | off, 64, 512 | chat decode, ctx decode | same; uploads cheaper or dearer against a CPU miss than on the RX 6800 move the best half-life. Screen the values offline first (Tools below) |
| `decode-uploads` | 0, 2 | chat decode | same |
| `verify-miss` | upload | chat decode, both arms `--speculative auto` | a MoE model with an MTP layer whose plan keeps a VRAM expert cache |
| `prefill-stream` | on, off | chat prefill | partial offload (some layers on the CPU) |
| `ssd-prefetch` | on, off | chat decode | experts read from the SSD (the plan shows a RAM arena) |
| `cpu-warm` | off | chat decode | CPU layers or CPU expert misses |
| `cpu-pin` | off | chat | `--device cpu` (only CPU-only models pin); a CPU whose scheduler already spreads the workers, or a machine busy with other work, may not gain from the pinning |
| `--threads` (an argument: `-BArgs "-t N"`) | the logical core count; on hybrid CPUs also P-cores plus E-cores (the default is the P-cores) | chat | CPU layers or CPU expert misses |
| `--speculative on`, `--speculative-depth 2`, `spec-probe` | arm A `-AArgs "--speculative auto"`; arm B `-BArgs "--speculative on"`, then `-BArgs "--speculative on --speculative-depth 2"`, then `-BArgs "--speculative auto" -BDebug spec-probe=0` | chat decode | a model with an MTP layer (`dllm plan` prints an `MTP draft head` line). Auto speculates already for Qwen4 on both devices and for Qwen3.5 on the GPU, but only while it measures faster; these test whether more speculation wins here |
| `mtp-device` | `-BDebug mtp-device=cpu`, both arms with `--speculative auto` in `-AArgs` and `-BArgs` | chat decode | the plan puts the MTP draft head on the GPU |

Diagnostic keys are outside the search: `hog-vram`, `expert-arena`, `expert-slots`, `trace`, `show-top`, `profile`, `kmt`, `memory-governor`, `memory-rebuild`, `ram-reserve`, `prefill-stream-min-tokens`, `calibration`, `calibration-budget`, `kv-sim`, `route-ahead`, `decode-bound` (wrong output by design), `decode-uploads-stop`, `route-trace`, `qsa-trace`, `dml-gemm-outputs` (a correctness switch), and the prefix-cache keys (`prefix-cache`, `prefix-anchors`, `prefix-hold`, `prefix-disk`, `prefix-disk-write`). `gpu-attention-budget` is outside it too: its auto value follows the calibrated GEMM rate. `gpu-frames` is outside it too: 3 to 16 frames decode at the same speed on the RX 6800 (docs/decisions.md, "Frames in flight"). `gpu-layers`, `experts`, `expert-source` and `--context` are the planner's decisions: try them only to test the planner (below), never as a default.

**Order and budget.** One key at a time against the default, cheapest metric first (chat, `-Runs 3`). Confirm each `faster` at 5 runs. Then run the confirmed winners together as one arm B: keys interact, and only the combination that is itself `faster` moves on. Budget: about 20 comparisons per model; stop earlier when the remaining rows do not apply.

**GPU microbenchmarks** (no model file needed, except by `gpu-upload` and `existing-heap`; `disk-upload` takes one for its sizes) explain a result and are wanted in every report from a GPU other than the RX 6800:

```
dotnet run -c Release --project tools/GpuBench -- matvec gemm
dotnet run -c Release --project tools/GpuBench -- dmlinfo dmlsweep --rows 64,128,256 --keys 1024,2048,4096,8192 --models 8B
dotnet run -c Release --project tools/GpuBench -- dmllinear --ms 1,128,512 --models 8B
dotnet run -c Release --project tools/GpuBench -- attntile --models 8B
dotnet run -c Release --project tools/GpuBench -- gpu-upload --file <a MoE model.gguf> --json .tune/gpu-upload.json
dotnet run -c Release --project tools/GpuBench -- predication --json .tune/predication.json
dotnet run -c Release --project tools/GpuBench -- readback --json .tune/readback.json
dotnet run -c Release --project tools/GpuBench -- existing-heap --file <a MoE model.gguf> --json .tune/existing-heap.json
dotnet run -c Release --project tools/GpuBench -- disk-upload --file <a MoE model.gguf> --json .tune/disk-upload.json
```

The last five are spikes for paths outside the engine's defaults. Each prints its verdict; one that passes its gate is a finding for the report, not a key to set:

- `gpu-upload`: expert pages the CPU writes straight into VRAM (discrete cards with resizable BAR). Takes up to 12 GiB of VRAM. No gain on the RX 6800.
- `predication`: several MoE layers per submission. No gain on the RX 6800, where it also exits with 1 because its indirect count fails a check.
- `readback`: fewer copies, or none, to bring a decode layer's routing to the CPU. Gains on the RX 6800.
- `existing-heap`: expert copies straight from system memory. Keeps 8 GiB of RAM free, and exits with 2 when it stops to protect the machine. Faster on the RX 6800, not built.
- `disk-upload`: from the disk to VRAM without the page cache, by unbuffered reads into the staging buffers and by DirectStorage. Wanted most from machines whose models are on an NVMe drive. It writes one scratch file of 2 GiB beside the model (`--scratch <folder>` for another place, only on the drive letter of an internal disk; repeat it to test several volumes), keeps 20 GiB free and deletes the file at the end; after a crash, `--clean` or the next run deletes it. The model is only read. `--dry-run` shows the plan. Direct reads are correct and as fast as today's reader on the SATA disks of the RX 6800 machine. DirectStorage sometimes delivered zeros there on a busy machine when its staging size was set again; the tool now sets it once, and any wrong bytes from it are a finding: keep the lines printed under the mismatch.

Save the output verbatim to `.tune/gpubench.txt`. A section that fails (out of memory, unsupported operator) is data too: keep its error line. The "What the GpuBench numbers decide" section of `docs/decisions.md` says what these numbers decide.

**Tools that explain a result** (each goes in the report's Notes, none replaces a rig number):

- **Routing traces.** One chat run with `--debug route-trace=.tune/<model>.rtr` records what the expert cache did; `dllm dev expert-sim --trace .tune/<model>.rtr --policy lru,lru+admit:64,lru+admit:128,lru+admit:512 --window 128-255` replays it on the CPU, so `decode-admit` values are screened without the GPU and only the best goes to the rig. `--uploads recorded` must reproduce the engine's decisions before a modeled result counts. Traces of the contributor's own prompts stay on their machine; the report carries the table only.
- **Buffer placement.** `dllm dev memory --hold-gib <VRAM in GiB less 5> --probe-gib 4 --buffer-mib 64 --step --segments`, then with `--buffer-mib 1024`, creates the probe buffers one at a time on a nearly full card and shows how much free VRAM Windows needs before it places a buffer of each size on this card and driver (the first buffer that goes to system memory; the RX 6800 refused 1 GiB with 2,089 MiB free and 64 MiB with 808; docs/design-memory.md, "Where the card refuses a buffer"). The engine creates its weights in buffers of at most 64 MiB and grows the KV cache in 64 MiB tiles for this reason, so a card that needs much more room for 64 MiB is a finding.
- **The decode bound.** `-BDebug decode-bound=hit` and `nosync` time Cache-mode decode as if every expert were cached, with and without the routing readback (the output is wrong): the gaps to the normal arm are what the misses and the waits cost here. A diagnostic arm, never a winner.

## From a winning key to a default

The hardware-dependent defaults a tuning PR can change live in one table, `AdapterDefaults.Rows` in `src/DirectLLM/Gpu/AdapterDefaults.cs`. A row names a hardware class (`Match`) and sets optional values for the keys it has columns for: `ComputeUnits` (`gpu-compute-units`), `FrameSpinMicroseconds` (`gpu-frame-spin-us`), `LayersPerSubmit` (`gpu-layers-per-submit`), `DmlAttentionMinKeys` (`dml-attention-min-keys`), `CopyQueue` (`copy-queue`; unset: on for a discrete GPU, off for an integrated or software one) and `Kernels` (kernel-path choices by selector id, as `kernel=` names them). Each key is resolved on its own from the most specific row that sets it, else from `AdapterDefaults.Fallback` (the RX 6800's values); a debug key given by the user still wins.

Kernel paths are measured on each machine as well, and a measured choice wins over the row (PROTOCOL.md, "Kernel paths"): a row's `Kernels` only decides until a machine of the class has measured that selector, which the first load does within its budget and `dllm calibrate --full` does at once; it is also the prior that the other candidates must then beat by the margin. So a `Kernels` entry starts from `calibrate.json`, not from a forced arm: when this machine's calibration chose a candidate other than the prior (`dllm plan` says `measured, <ratio>x over <prior>`), confirm it in the rig with arm A `-ADebug kernel=<selector>:<prior>` against arm B without keys (the measured choice); a `faster` verdict makes it a winner whose entry gives other owners of the class that choice from their first load. A `kernel=` arm B that beats the measured choice is a finding about the selector's workload, report-only: a row changes what a calibrated machine runs only at its next calibration, as the prior.

A confirmed winner becomes one of three things:

1. **A data row.** Add the class's row under "Tuned values" (or set the value on the row this class already has), for example `new("RX 7900 XT") { LayersPerSubmit = 8 },`, `new("Arc B580") { CopyQueue = false },` or `new("RTX 4070") { Kernels = new Dictionary<string, string> { ["attn-prefill"] = "dml" } },`, and one `InlineData` line for the class in `tests/DirectLLM.Tests/AdapterDefaultsTests.cs`: to `ClassesGetTheirRows` with every value it now gets, to `ClassesGetTheirCopyQueue` for `CopyQueue`, to `ClassesGetTheirKernels` per `Kernels` entry. An adapter missing from the compute-unit rows gets its `Cu("...", n)` row with the count from the vendor's public specification and an `InlineData` line in `ComputeUnitsComeFromTheAdapterName`. Compute units are specifications: when a count other than the real one measures faster, keep the real one and report the finding. Nothing else changes: the debug key table in docs/reference.md already says `auto` comes from this table.
2. **A finding about a key without a column** (`decode-miss`, `decode-copies`, `decode-admit`, `decode-uploads`, `verify-miss`, `prefill-miss`, `expert-lru`, `prefill-stream`, `ssd-prefetch`, `cpu-warm`, `cpu-pin`, threads, speculation, `spec-probe`, `mtp-device`). A new column is a code change, so it is report-only: name the key, the value and the numbers, and the maintainers decide whether the table grows.
3. **A finding about the planner.** Forcing `gpu-layers`, `experts`, `expert-source`, `prefill-batch` or `--context` beats auto, or the plan's estimated decode speed is more than 20% from the measured one. The planner chose from a calibrated cost model, so the error is in the model or the calibration, which is not config. Report-only: give the plan, the estimate, the measured numbers and the key that won.

## Hardware class: who gets the new value

The value applies to the narrowest class the evidence covers:

| Evidence | `Match` of the row |
|---|---|
| one device measured (the usual case) | the model in the adapter name, matched as a whole word with the longest match winning (`"RX 7900 XT"` is not `"RX 7900 XTX"`), or `"pci:vvvv:dddd"` from `GpuDevice.AdapterId` (`collect-env.ps1` prints it) when names are ambiguous (laptop variants) |
| two or more devices of one generation, here or in `docs/hardware/` | one row per model, same values |
| vendor-wide (`"pci:vvvv"`) | only with reports from three different devices of the vendor, one of them low-end; all integrated GPUs have no row form: report it |

Every other adapter, the unknown-adapter fallback included, must get exactly the value it gets on upstream `master`. `TheRx6800AndUnknownAdaptersKeepTodaysValues` proves it for the RX 6800 and unknown adapters and must pass unchanged; the new `InlineData` line proves the new class.

CPU-side keys (`cpu-warm`, `cpu-pin`, threads) have no adapter to key on: a win there is a finding for the report, with the CPU model, core layout and memory speed.

## Allowlist

A tuning PR may touch only:

- `src/DirectLLM/Gpu/AdapterDefaults.cs`: rows of `Rows`, nothing else (not `Fallback`, not the matching);
- `tests/DirectLLM.Tests/AdapterDefaultsTests.cs`: new `InlineData` lines;
- `docs/hardware/<slug>.md`.

At most 20 changed lines outside `docs/hardware/`: a row and its test line are two or three lines per class, so more than that is more than one class or more than tuning. A change that needs more, or any other file, is a design question: send the report and describe the idea in its Notes.

## Denylist

These make a PR something other than tuning; the maintainers will ask for a report instead:

- shaders (`*.hlsl`), CPU kernels, block and attention code, new kernels or new code paths: algorithm and architecture belong to the project's own roadmap;
- a constant every adapter reads (`CostModel` defaults, `AdapterDefaults.Fallback`, `PlacementSolver` reserves and tolerances, `DmlAttention` thresholds), and `CostCalibration.cs`: a global value needs evidence from more than one machine;
- anything keyed on a model, a file name or a quant type: the class is hardware, never the model;
- an existing test expectation or a parity bound (`ParityBounds`), a skipped or deleted test;
- a diagnostic key as a default; build files, the catalog, `README*.md`, the Vortice packages (`packages\`);
- a change whose greedy output differs from the baseline without a passing llama.cpp parity test for the family.
