# The tuning space

A tuning PR is **config-level**: it changes which value a piece of hardware gets, never how the engine computes. The test for every line of the diff: could it be written as a row in a table keyed by hardware?

## Search table

`dllm dev keys` prints every debug key with its values and default; docs/reference.md (Debug keys) explains them. These are the ones whose best value depends on hardware. Skip a row whose condition this machine or model does not meet.

| Key | Try | Shows in | Applies when |
|---|---|---|---|
| `gpu-compute-units` | the adapter's real count (CUs, SMs, Xe cores) if `GpuKernels.s_computeUnits` lacks it; then half and double | chat prefill, ctx | any GPU; iGPUs and unknown adapters get 60, the RX 6800's |
| `gpu-layers-per-submit` | 1, 2, 8, 16 | chat decode | all layers or most on the GPU |
| `gpu-frame-spin-us` | 0, 100, 2000 | chat decode | any GPU; laptops and iGPUs share cores with the driver |
| `gpu-frames` | 4, 16 | chat decode | any GPU |
| `prefill-batch` | 128, 256, 512 | chat prefill, ctx | any GPU; the plan picks from these already, so a win means its choice was wrong here |
| `dml-attention` | off, on | ctx | a GPU with DirectML feature level 6.3 (`dllm plan` prints a DirectML attention line or the reason it is off); `auto` skips it where the own grouped kernel runs, so `on` is the test that matters on a GPU with matrix units |
| `dml-attention-min-keys` | 1024, 2048, 4096 | ctx | `dml-attention=on`, or a head layout the grouped kernel does not cover; the 1536 default was fitted on an RX 6800 |
| `decode-miss` | upload | chat decode | MoE model with a VRAM expert cache; fast PCIe and a slow CPU favour upload |
| `prefill-miss` | cpu | chat prefill | same |
| `expert-lru` | layer, global | chat decode | same |
| `prefill-stream` | on, off | chat prefill | partial offload (some layers on the CPU) |
| `ssd-prefetch` | on, off | chat decode | experts read from the SSD (the plan shows a RAM arena) |
| `cpu-warm` | off | chat decode | CPU layers or CPU expert misses |
| `--threads` (an argument: `-BArgs "-t N"`) | the logical core count; on hybrid CPUs also P-cores plus E-cores (the default is the P-cores) | chat | CPU layers or CPU expert misses |
| `--speculative on`, `--speculative-depth 2` (`-BArgs`) | on | chat decode | Qwen4 on the GPU (auto leaves it off there) |
| `mtp-device` | cpu | chat decode | Qwen4 with speculation on |

Diagnostic keys are outside the search: `hog-vram`, `expert-arena`, `expert-slots`, `expert-io`, `trace`, `show-top`, `profile`, `kmt`, `memory-governor`, `hc-fused`, `verify-miss`, `prefill-stream-min-tokens`. `gpu-layers`, `experts`, `expert-source` and `--context` are the planner's decisions: try them only to test the planner (below), never as a default.

**Order and budget.** One key at a time against the default, cheapest metric first (chat, `-Runs 3`). Confirm each `faster` at 5 runs. Then run the confirmed winners together as one arm B: keys interact, and only the combination that is itself `faster` moves on. Budget: about 20 comparisons per model; stop earlier when the remaining rows do not apply.

**GPU microbenchmarks** (no model file needed) explain a result and are wanted in every report from a GPU other than the RX 6800:

```
dotnet run -c Release --project tools/GpuBench -- matvec gemm
dotnet run -c Release --project tools/GpuBench -- dmlinfo dmlsweep --rows 64,128,256 --keys 1024,2048,4096,8192 --models 8B
dotnet run -c Release --project tools/GpuBench -- dmllinear --ms 1,128,512 --models 8B
```

Save the output verbatim to `.claude/tune/gpubench.txt`. A section that fails (out of memory, unsupported operator) is data too: keep its error line. `docs/research/dml-opportunities.md` section 4 says what these numbers decide.

## From a winning key to a default

A confirmed winner becomes one of three things:

1. **A table row.** The adapter is missing from `s_computeUnits` in `src/DirectLLM/Gpu/GpuKernels.cs`: add its row with the count from the vendor's public specification, and an `InlineData` line to `ComputeUnitsComeFromTheAdapterName` in `tests/DirectLLM.Cli.Tests/AutoCalibrationTests.cs`. The table holds specifications: when a count other than the real one measures faster, keep the real one in the table and report the finding.
2. **A per-adapter default for one debug key.** Follow the pattern compute units already use: the `TuningOptions` property becomes nullable (null = auto), a small static lookup keyed by hardware class returns the value, its fallback is today's constant, and the place that reads the option takes `option ?? Lookup(adapter)` (`ModelBuilder.cs` does this for `GpuComputeUnits`). The `DebugKeys` entry gains `auto` as its default; regenerate the table in docs/reference.md with `dllm dev keys --markdown`. A debug key given by the user still wins.
3. **A finding about the planner.** Forcing `gpu-layers`, `experts`, `expert-source`, `prefill-batch` or `--context` beats auto, or the plan's estimated decode speed is more than 20% from the measured one. The planner chose from a calibrated cost model, so the error is in the model or the calibration, which is not config. Report-only: give the plan, the estimate, the measured numbers and the key that won.

## Hardware class: who gets the new value

The value applies to the narrowest class the evidence covers:

| Evidence | Key the row by |
|---|---|
| one device measured (the usual case) | the model in the adapter name, matched as `ComputeUnitsOf` does (`"RX 7900 XT"`), or `vendor:device` from `GpuDevice.AdapterId` when names are ambiguous (laptop variants) |
| two or more devices of one generation, here or in `docs/hardware/` | the list of those models |
| vendor-wide or all integrated GPUs (`GpuDevice.IsUma`) | only with reports from three different devices of the class, one of them low-end |

Every other adapter, the unknown-adapter fallback included, must get exactly the value it gets on upstream `master`. Prove it in the same test: one `InlineData` for the new class, one for `"AMD Radeon RX 6800"` and one for an unknown name, the last two with today's value.

CPU-side keys (`cpu-warm`, threads) have no adapter to key on: a win there is a finding for the report, with the CPU model, core layout and memory speed.

## Allowlist

A tuning PR may touch only:

- `src/DirectLLM/Gpu/GpuKernels.cs`: rows of `s_computeUnits`;
- `src/DirectLLM/Runtime/TuningOptions.cs`, `DebugKeys.cs`, `ModelBuilder.cs`, and the file that owns the constant (`Gpu/GpuDeviceOptions.cs`, `Gpu/Dml/DmlAttention.cs`, `Runtime/Planning/PlacementSolver.cs`): only the lines pattern 2 needs for one key, plus its lookup table;
- `tests/`: new cases for the new rows;
- `docs/reference.md`: the regenerated debug key table;
- `docs/hardware/<slug>.md`.

At most 60 changed lines outside `docs/hardware/`. A change that needs more is a design question: send the report and describe the idea in its Notes.

## Denylist

These make a PR something other than tuning; the maintainers will ask for a report instead:

- shaders (`*.hlsl`), CPU kernels, block and attention code, new kernels or new code paths: algorithm and architecture belong to the project's own roadmap;
- a constant every adapter reads (`CostModel` defaults, `DefaultComputeUnits`, `PlacementSolver` reserves and tolerances, `DmlAttention` thresholds as global values), and `Calibration.cs`: a global value needs evidence from more than one machine;
- anything keyed on a model, a file name or a quant type: the class is hardware, never the model;
- an existing test expectation or a parity bound (`ParityBounds`), a skipped or deleted test;
- a diagnostic key as a default; build files, the catalog, `README*.md`, the Vortice checkout;
- a change whose greedy output differs from the baseline without a passing llama.cpp parity test for the family.
