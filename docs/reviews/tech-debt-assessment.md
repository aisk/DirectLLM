# Tech-debt assessment (fable, 2026-12-09, master c0abef5)

> **Status (2026-12-11):** all 7 refactorings (P1-P7) done in the refactor round (a15d968, 2728fc6, bccae94, 3793d75, 56d3728, 62939bc, fec6474, 3b85ab7, b9297ba), checked by refactor-review.md. Two were later superseded: `PlacementOptions` became `TuningOptions` (9fed4e0) and `EnvKnobs` became the `DebugKeys` table (22f5a58). Follow-ups: tech-debt-assessment-2.md and [tech-debt-assessment-3.md](tech-debt-assessment-3.md), the current one.

Biggest files (lines):

| File | Lines |
|---|---|
| Gpu/GpuDevice.cs | 1752 |
| Gpu/GpuMoe.cs | 1469 |
| Runtime/Planner.cs | 839 |
| Server/DirectLlmServer.cs | 681 |
| tests/ServerTests.cs | 666 |
| Runtime/Calibration.cs | 663 |
| Storage/ExpertStore.cs | 618 |
| Gpu/GpuKernels.cs | 577 |
| Cli/Program.cs | 501 |
| Cpu/VecDot.cs | 501 |

Namespace cycles: Gpu <-> Runtime (PlacementSolver/GpuModel), Model -> Runtime (KvCache), Cpu <-> Storage. docs/design.md has become a phase log.

## Prioritized refactorings
- **P1. Option plumbing** (most expensive).
  - Duplicated across EngineOptions (17 fields copied field by field), GpuModel.Options (15) + PlanOptions (9), GpuMoeOptions, and the CLI `plan` command, which redoes device/hog/probe/solve itself. Engine.CpuExpertStore builds a third PlanOptions.
  - Change: extract a `PlacementOptions` record (GpuLayers, ExpertMode, Slots, MissPolicy, ExpertSource, RamBudget, Prefetch, Sessions). EngineOptions embeds it and GpuModel/PlanOptions reuse it. Add one `Engine.Plan(path, options)` used by both the CLI and real loading.
  - Verify: planner tests; `dllm plan` output for 0.6B/8B/30B must be identical before and after.
- **P2. Split GpuDevice.cs into partial files by responsibility**:
  - lifecycle / loss
  - resources and barriers
  - dispatch and kernel cache
  - submit / frames / fences
  - transfers
  - timing
  - video memory / hog

  Move bodies only. DML pieces (descriptor heap, RecordDml, ExecuteDmlIsolated) are isolated (see decision below). gemm_q4_k.hlsl is used only by GpuSpike. Verify: GpuKernelTests, RobustnessTests, GpuBench numbers.
- **P3. Split GpuMoe.cs one type per file** (Options, ExpertSlotLayout, ExpertUploader, GpuExpertCache, GpuMoeShared, GpuMoeBlock).
  - RunReadBack (:1001) and RunDecodeMapped (:1128) repeat the same prelude (readback offsets, copies, CopyStatus, submit-route, profiler). Extract `RecordRouteReadback` plus an offset layout struct to replace the magic offsets.
  - Submit/fence order must not change. Verify: MoE test suites, 30B slow parity, 30B decode tok/s and ExpertStats before and after.
- **P4. Centralize env knobs** in `Runtime/EnvKnobs.cs` (parsed once, documented table):
  - DLLM_PROFILE, DLLM_PROFILE_GPU, DLLM_GPU_DECODE_LAYERS_PER_SUBMIT, DLLM_GPU_FRAMES, DLLM_GPU_FRAME_SPIN_US, DLLM_EXPERT_PER_LAYER, DLLM_EXPERT_IO, DLLM_TRACE, DLLM_API_KEY.
  - Turn GpuKernels.TuneHook into an instance property (MatVecShapeOverride). Leave the other test statics, with comments.
- **P5. Move model assembly out of Gpu**: GpuModel.Create builds the mixed CPU+GPU+MoE+Store model, so it becomes Runtime/ModelBuilder.cs (merged with CpuModel). Move KvCache to Model/. Split the Planner types into Runtime/Planning/*.cs. Pure moves.
- **P6. Tests**:
  - Duplicated helpers: RandomHidden ×4, the HardwareInfo factory ×2, inline DLLM_SLOW_TESTS ×5, DLLM_NO_GPU ×2 with different logic, and ModelsDir redefined in Server.Tests.
  - `TestModels.LlamaBin` hard-codes a personal path.
  - MoeFixTests is a grab-bag file.
  - Change: a TestSupport folder, `[Trait("Category", "Gpu|Slow|Model")]`, regroup tests by topic. Verify: test count and skip count unchanged.
- **P7. Rewrite docs/design.md** as the current architecture (layers, storage tiers, kernel table, options/env table, known limits). Move the phase logs and measurements to docs/history.md and sync README.

## Work packages (disjoint ownership)
- **A, GPU**: Gpu/** except GpuModel.cs, plus tools/** and DirectLLM.csproj. Covers P2, P3, and P4 inside Gpu.
- **B, runtime and entry points**: Runtime/**, Gpu/GpuModel.cs, Model/**, Storage/ExpertStore.cs (option defaults only), Cpu/CpuProfiler.cs, Cli/**, Server/**. Covers P1, P5, and the EnvKnobs class itself.
- **C, tests and docs**: tests/**, docs/**, README.md. Covers P6 and P7, and merges last.
- **Seam rules**: B lands the EnvKnobs and PlacementOptions signatures first; A references them. Neither changes the internal hooks tests use (DecodeLayersPerSubmit, HardwareCalibration.Directory, SimulateDeviceLoss, FailGpuBuildForTest).

## Verification gate per package
- Release build with no new warnings.
- Test pass and skip counts unchanged.
- DLLM_SLOW_TESTS=1 parity for 8B and 30B.
- `dllm plan` output diff empty.
- tok/s within noise of a master baseline.

## Not worth doing now
- CPU per-type kernels: hand-tuned AVX2; making them generic would hurt.
- HLSL include structure: already layered.
- KernelKey(A..E) on the hot path: revisit during performance work.
- Planner and storage logic: just fitted to measurements; split files only.
- Server: guarded by tests.
- Test-only statics.
- tools/GpuSpike internals.

## Decision (main agent)
DirectML stays in the library: the user prefers DirectML and may want it for prefill later. Isolate it instead of deleting it:
- Move GpuDevice's DML parts into a `GpuDevice.Dml.cs` partial and keep DmlGemm under Gpu/Dml/.
- Keep it disabled by default.
- Move gemm_q4_k.hlsl's spike-only use to tools/GpuSpike if possible.
