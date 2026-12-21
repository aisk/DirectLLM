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
| `attn-tile` | off | ctx | any GPU: `auto` runs long prefill batches on the tiled kernel |
| `super-batch` | off, 2048, 8192 | chat prefill, ctx | a MoE model with a VRAM expert cache and every layer on the GPU (`auto` is 4096 there, else off) |
| `kernel` | `-BDebug kernel=<selector>:<candidate>` for each candidate the calibration did not choose (`dllm calibrate` prints the table; `dllm dev keys` lists the selectors; a pattern such as `gemm-*:fp32` forces every selector it matches, here the three int8 GEMM classes at once) | chat prefill, ctx, chat decode | any GPU; the calibration already timed these on its own workload, so a win here means its workload misses something on this machine |
| `decode-miss` | upload | chat decode | MoE model with a VRAM expert cache; fast PCIe and a slow CPU favour upload |
| `prefill-miss` | cpu | chat prefill | same |
| `expert-lru` | layer, global | chat decode | same |
| `prefill-stream` | on, off | chat prefill | partial offload (some layers on the CPU) |
| `ssd-prefetch` | on, off | chat decode | experts read from the SSD (the plan shows a RAM arena) |
| `cpu-warm` | off | chat decode | CPU layers or CPU expert misses |
| `--threads` (an argument: `-BArgs "-t N"`) | the logical core count; on hybrid CPUs also P-cores plus E-cores (the default is the P-cores) | chat | CPU layers or CPU expert misses |
| `--speculative on`, `--speculative-depth 2`, `spec-probe` | arm A `-AArgs "--speculative auto"`; arm B `-BArgs "--speculative on"`, then `-BArgs "--speculative on --speculative-depth 2"`, then `-BArgs "--speculative auto" -BDebug spec-probe=0` | chat decode | a model with an MTP layer (`dllm plan` prints an `MTP draft head` line). Auto speculates already for Qwen4 on both devices and for Qwen3.5 on the GPU, but only while it measures faster; these test whether more speculation wins here |
| `mtp-device` | `-BDebug mtp-device=cpu`, both arms with `--speculative auto` in `-AArgs` and `-BArgs` | chat decode | the plan puts the MTP draft head on the GPU |

Diagnostic keys are outside the search: `hog-vram`, `expert-arena`, `expert-slots`, `trace`, `show-top`, `profile`, `kmt`, `memory-governor`, `memory-rebuild`, `ram-reserve`, `prefill-stream-min-tokens`, `calibration`, `calibration-budget`. `gpu-frames` is outside it too: 3 to 16 frames decode at the same speed on the RX 6800 (docs/decisions.md, "Frames in flight"). `gpu-layers`, `experts`, `expert-source` and `--context` are the planner's decisions: try them only to test the planner (below), never as a default.

**Order and budget.** One key at a time against the default, cheapest metric first (chat, `-Runs 3`). Confirm each `faster` at 5 runs. Then run the confirmed winners together as one arm B: keys interact, and only the combination that is itself `faster` moves on. Budget: about 20 comparisons per model; stop earlier when the remaining rows do not apply.

**GPU microbenchmarks** (no model file needed) explain a result and are wanted in every report from a GPU other than the RX 6800:

```
dotnet run -c Release --project tools/GpuBench -- matvec gemm
dotnet run -c Release --project tools/GpuBench -- dmlinfo dmlsweep --rows 64,128,256 --keys 1024,2048,4096,8192 --models 8B
dotnet run -c Release --project tools/GpuBench -- dmllinear --ms 1,128,512 --models 8B
```

Save the output verbatim to `.tune/gpubench.txt`. A section that fails (out of memory, unsupported operator) is data too: keep its error line. The "What the GpuBench numbers decide" section of `docs/decisions.md` says what these numbers decide.

## From a winning key to a default

The hardware-dependent defaults a tuning PR can change live in one table, `AdapterDefaults.Rows` in `src/DirectLLM/Gpu/AdapterDefaults.cs`. A row names a hardware class (`Match`) and sets optional values for the keys it has columns for: `ComputeUnits` (`gpu-compute-units`), `FrameSpinMicroseconds` (`gpu-frame-spin-us`), `LayersPerSubmit` (`gpu-layers-per-submit`), `DmlAttentionMinKeys` (`dml-attention-min-keys`) and `Kernels` (kernel-path choices by selector id, as `kernel=` names them). Each key is resolved on its own from the most specific row that sets it, else from `AdapterDefaults.Fallback` (the RX 6800's values); a debug key given by the user still wins. Kernel paths are measured on each machine as well: the calibration keeps its choices per adapter and driver in `gpu-<hash>.json` in the calibration folder, and a load takes the measured choice, then the row's `Kernels`, then the hardware class's prior; a row's `Kernels` therefore matters until the machine has measured that selector. A confirmed winner becomes one of three things:

1. **A data row.** Add the class's row under "Tuned values" (or set the value on the row this class already has), for example `new("RX 7900 XT") { LayersPerSubmit = 8 },`, and one `InlineData` line for the class to `ClassesGetTheirRows` in `tests/DirectLLM.Tests/AdapterDefaultsTests.cs` with every value it now gets. An adapter missing from the compute-unit rows gets its `Cu("...", n)` row with the count from the vendor's public specification and an `InlineData` line in `ComputeUnitsComeFromTheAdapterName`. Compute units are specifications: when a count other than the real one measures faster, keep the real one and report the finding. Nothing else changes: the debug key table in docs/reference.md already says `auto` comes from this table.
2. **A finding about a key without a column** (`decode-miss`, `prefill-miss`, `expert-lru`, `prefill-stream`, `ssd-prefetch`, `cpu-warm`, threads, speculation, `spec-probe`, `mtp-device`). A new column is a code change, so it is report-only: name the key, the value and the numbers, and the maintainers decide whether the table grows.
3. **A finding about the planner.** Forcing `gpu-layers`, `experts`, `expert-source`, `prefill-batch` or `--context` beats auto, or the plan's estimated decode speed is more than 20% from the measured one. The planner chose from a calibrated cost model, so the error is in the model or the calibration, which is not config. Report-only: give the plan, the estimate, the measured numbers and the key that won.

## Hardware class: who gets the new value

The value applies to the narrowest class the evidence covers:

| Evidence | `Match` of the row |
|---|---|
| one device measured (the usual case) | the model in the adapter name, matched as a whole word with the longest match winning (`"RX 7900 XT"` is not `"RX 7900 XTX"`), or `"pci:vvvv:dddd"` from `GpuDevice.AdapterId` (`collect-env.ps1` prints it) when names are ambiguous (laptop variants) |
| two or more devices of one generation, here or in `docs/hardware/` | one row per model, same values |
| vendor-wide (`"pci:vvvv"`) | only with reports from three different devices of the vendor, one of them low-end; all integrated GPUs have no row form: report it |

Every other adapter, the unknown-adapter fallback included, must get exactly the value it gets on upstream `master`. `TheRx6800AndUnknownAdaptersKeepTodaysValues` proves it for the RX 6800 and unknown adapters and must pass unchanged; the new `InlineData` line proves the new class.

CPU-side keys (`cpu-warm`, threads) have no adapter to key on: a win there is a finding for the report, with the CPU model, core layout and memory speed.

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
