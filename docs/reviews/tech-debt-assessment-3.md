# Tech-debt assessment 3 (fable, 2026-12-11, master ff435c6)

> **Status (2026-12-11):** waves 0, 1 and 2 are done except R4 and R5, which wait on the user (U5, U2/U3). Of the 53 items (H1-H9, E1-E14, T1-T12, D1-D9, R1-R9), 35 are done, 4 partial and 14 open.
> - Done: the wave 0-2 items not listed below, R1 (BSD-3-Clause, d7202d7), and D4 and D7 (Status blocks on the research and review docs, the `docs/README.md` index, an as-built `gui-design.md` and the app user guide `docs/app.md`). T6 landed without a generated tiny mmproj.
> - Partial: R4 (9bb1044 restores Vortice from a local feed packed from upstream 0d16289, so no sibling checkout is needed; pinning to an upstream NuGet release waits on U5). R5 (the About section with version, license and notices shipped in ad271c8; Store identity, privacy-policy URL and the content-report address wait on U2/U3, and the app has no Report content action yet). H6 (the engine half came with E6's typed errors, c33e419; the server still names `dllm serve --image-urls`, `--image-files` and `--mmproj` in `ImageInput.cs` and `OpenAiRequest.cs`). E10 (step 1, the consistency test, b3e0acc; the `QuantType` table waits for the next batch of types).
> - Open: wave 3 (H7-H9, E11-E14, T10, T12, D5, D6, D8, D9) and R9 (an investigation, in no wave).

Scope: what accumulated since assessment 2 (`97b560c..HEAD`: 120 commits, 422 files, +56K/-6.6K lines in `src`, `tests` and `tools`), and what a v0.1 and a Microsoft Store submission still need.

Method: read-only. Nothing was built or run, so the warning count and test times are not measured here. Four parallel reads (hosts, engine, tests, docs) plus my own pass over the build, packaging and release files. I re-opened the code behind the top items; line numbers in `design.md`, `gui-design.md` and the research docs come from the docs read and were not all re-checked one by one. Claims marked *(inferred)* were not confirmed by running anything.

Priorities: P0 = wrong or misleading today, fix now. P1 = before the next feature round (new model families) or before v0.1. P2 = soon. P3 = opportunistic. Effort: S = under a day, M = one branch of a few days, L = more.

## Summary

The engine core held up well under the feature burst. The architecture seam, the body/wrapper split, the token log, `CheckpointRing`, the governor behind `IElasticMemory`, the `DebugKeys` table and GPU resource lifetime are all in good shape and should be left alone.

The debt moved to four places:

| Area | State | Biggest item |
|---|---|---|
| Hosts (Server, Hosting, CLI, App) | Three separate chat-turn pipelines and two load-on-demand state machines; `Hosting` depends on `Server` | H1, H2 |
| Engine edges | 8 family reads outside the architectures; chat-template dispatch spread over four projects; `Solve` is 336 lines; a model swap is not atomic | E1-E4 |
| Tests | Up to three 35B models mapped at once; network tests run by default; no CI; 36% of tests skip silently on a fresh clone | T1, T2, T5, T6 |
| Release | No license, no notices, no version, no privacy page, build depends on a sibling checkout | R1-R5 |

Docs: `reference.md` is accurate. The README's "Status and limits" is wrong in all three languages, and the contributor skill tells people the opposite of the current speculation default.

## Top 10

1. **R1** Choose a license (user decision; blocks R2, the Store and outside contributions).
2. **T1** Put the two CPU 35B parity tests in the `gpu` collection (the likely cause of the 25 GB peak).
3. **D1** Fix the README status section and code sample in three languages.
4. **D2** Fix the contributor skill: speculation default, baseline protocol, a test filter that matches nothing.
5. **H1 + H2** Invert `Hosting`/`Server` and give Server, CLI and App one chat-turn pipeline.
6. **E1 + E2** Move the last family reads and the chat-template dispatch behind the architecture, before DeepSeek.
7. **E3** Split `PlacementSolver.Solve` into steps (carried over from assessment 2, now larger).
8. **E4** Make the model swap of rebuild and device-loss recovery atomic.
9. **T5 + T6** Model-free server protocol tests and generated tiny MoE models, so a fresh clone and CI cover more.
10. **R3 + R4 + R7** One version number, a pinned Vortice, and a minimal CI.

## Status of assessment 2

Checked in code, not from commit messages.

| Item | Status | Note |
|---|---|---|
| A1-A6, D1-D4, R1-R3, R5, O2, O3, C1, C3, C4 | Done | `IModelArchitecture`, `GpuBody`, `WeightManifest`, `GpuScratch`, `RouterInput`, `IHiddenSink`, `CheckpointRing`, token log in `KvCache`, `DebugKeys.All` |
| A7 | Partial | The architecture picks `ChatTemplateKind` and sampling; there is no `IChatTemplate`, the enum is switched on in four projects (E2) |
| O4 | Partial | No family ladder, but `ModelBuilder.CreateGpuOnce` is 211 lines (E8) |
| C2 | Partial | `HardwareCalibration.Directory` and `CpuProfiler.Enabled` are still process statics |
| C5 | Partial | `ModelArchitectures.Resolve` re-run at `Engine.cs:210`, `ModelInventory.cs:189`, `ModelBuilder.cs:208` |
| S1 | Partial | 8 unreferenced members remain (E13) |
| O1 | Open, worse | `Solve` 304 → 336 lines (E3) |
| S0 | Open | No `TreatWarningsAsErrors`, analyzers or `.editorconfig` (R8) |
| S3 | Open, larger | About 298 public top-level types (E11) |
| D5, D6, R4, O6 | Open | Low value; see E14 |
| T1-T7 | Mostly done | Left: tiny qwen3moe/qwen35moe models (T6), `Buffer<T>` x4, five fixture shapes, 9 raw parity triples (T12) |

## Biggest files

Source files over 650 lines, with a verdict. Test files are in section 4.

| File | Lines | Longest method | Verdict |
|---|---|---|---|
| `src/DirectLLM/Runtime/Planning/PlacementSolver.cs` | 943 | `Solve` 336 | Split into steps (E3) |
| `src/DirectLLM.Server/OpenAiRequest.cs` | 879 | `BuildChat` 82 | Split: neutral model, chat builder, JSON helpers, OpenAI parser (with H2) |
| `src/DirectLLM/Storage/ExpertStore.cs` | 836 | `Acquire` 97 | One type per file only (E14) |
| `src/DirectLLM/Runtime/Session.cs` | 829 | `Generate` 217 | Extract speculation and reply tracking (E7) |
| `src/DirectLLM/Gpu/GpuKernels.cs` | 824 | none over 60 | Pure moves into partials (E14) |
| `src/DirectLLM/Runtime/ModelBuilder.cs` | 815 | `CreateGpuOnce` 211 | Split options/plan partials and the build into steps (E8) |
| `src/DirectLLM.Server/DirectLlmServer.cs` | 814 | `Serve` 121 | Move health/models/tokenize endpoints out; `Serve` can stay |
| `src/DirectLLM/Runtime/Calibration.cs` | 811 | `MeasureUpload` 82 | Store vs bench, drops the static directory (E14) |
| `src/DirectLLM/Tokenizer/ChatTemplate.cs` | 802 | `RenderQwen3` 107 | One class per template (E2) |
| `src/DirectLLM/Gpu/GpuMoeBody.cs` | 788 | `RunReadBack` 122 | Extract the copied miss tail (E14) |
| `src/DirectLLM/Storage/ExpertFileReader.cs` | 737 | not reviewed | Leave |
| `src/DirectLLM/Gguf/GgufFile.cs` | 725 | `ParseCore` 132 | Extract the header parser (E14) |
| `src/DirectLLM/Cpu/VecDot.LowBit.cs`, `VecDot.cs` | 725, 705 | kernels | Leave: tuned kernels |
| `src/DirectLLM.Server/ResponsesApi.cs` | 688 | `Input` 105 | Three classes → three files; `Input` per item |
| `src/DirectLLM/Runtime/Engine.cs` | 656 | `RebuildLayers` 65 | `Engine.Memory.cs` partial with E4 |

Host files between 450 and 650 lines: `EnvCommand.cs` 636 (dev-only, cohesive: leave), `ChatViewModel.cs` 598 (three view models, `AnswerAsync` 120: split with H2), `EngineHost.cs` 596 and `RunCommand.cs` 596 (shrink with H2/H3), `LandingViewModel.cs` 573 (five classes: one per file), `ToolCallParser.cs` 475 and `Downloader.cs` 472 (leave).

## 1. Structure: hosts

Dependency graph today: `Models → DirectLLM`; `Server → DirectLLM` (+ ASP.NET Core); `Hosting → DirectLLM, Server, Models`; `Cli → all four`; `App.Core → Hosting`; `App → App.Core, DirectLLM`. No production `InternalsVisibleTo`, no WinUI types in `App.Core`, and no reference between `Server` and `Cli`: those are clean.

**H1. `Server` is the base of the host stack. P1, M.**
- Where: `src/DirectLLM.Hosting/DirectLLM.Hosting.csproj` references `Server` for `InferenceQueue`, `IEngineSource`, `LoadedModel`, `ModelUnavailableException` (`src/DirectLLM.Server/EngineSource.cs`, `InferenceQueue.cs`); `HostedServer` (an ASP.NET `WebApplication`) lives in `Hosting/HostedServer.cs:22`.
- Why: the app's view-model assembly carries ASP.NET Core transitively, and the shared chat pipeline (H2) has no home below `Server`.
- Change: move the queue, the engine source types and the exception into `Hosting`; `Server → Hosting`; move `HostedServer` into `Server`, keep `IServerControl` in `Hosting`. Check whether `App → DirectLLM` is still needed (no engine namespace is used in `src/DirectLLM.App`; it may only carry native assets).
- Risk: low, mechanical. Namespaces change in tests.

**H2. Three chat-turn pipelines. P1, L.**
- Where:
  - Server: `ChatInput` (`OpenAiRequest.cs:44`) → `BuildChat` (`:146`) → `GenerationRunner.RunAsync` (`GenerationRunner.cs:167`) + `OutputFilter`. All three APIs lower to `ChatInput` (`ResponsesApi.cs:174`, `MessagesApi.cs:47`), which is good.
  - CLI: `Session.BuildChatPrompt` + `Session.Generate` + its own `ReplyParser` (`RunCommand.cs:138-164,409-411`).
  - App: `EngineHost.ChatAsync` → `Session.ChatAsync` (`EngineHost.cs:492-545`).
- Why: they already disagree. Effort mapping exists twice (`OpenAiRequest.cs:190` vs `Session.cs:802`). Think splitting is text-level in one and `TokenPiece.IsReasoning` in another. Reasoning in history is dropped by the App (`ChatViewModel.cs:569`), kept by the CLI (`ReplyParser.cs:63`) and optional in the server. The App neither parses nor renders tool calls. Stop strings, grammar and sampling overrides exist only in the server (`ChatTurnRequest.Sampling` is set only by tests). Tool calls in the GUI and CLI would be a third rewrite.
- Change: a `ChatTurn` request and a `ChatRunner` in `Hosting`, built from `ChatInput` (without the JSON parameter names), `Knobs`, `GenerationRunner`, `OutputFilter`, `ThinkParser`, `ToolCallParser`, `StopStringFilter`. The server's three parsers, the CLI's `ReplyParser` and `EngineHost.ChatAsync` call it. Split `OpenAiRequest.cs` on the way.
- Risk: medium. `StreamFilterTests`, `ToolCallParserTests` and `ReplyParserTests` are the net; do T5 first. Needs H1 and E2.

**H3. Two load-on-demand state machines, three ownership rules. P1, M.**
- Where: `LazyEngineSource` (`EngineSource.cs:97-225`) and `EngineHost.GetAsync`/`Load` (`EngineHost.cs:329-487`). `LoadedEngineSource` disposes only the session (`:91`); the other two dispose model and engine (`:218-219`, `EngineHost.cs:317-321`). The "Loaded ..." line exists three times (`CommandSupport.cs:51-62`, `LoadSummary.Lines`, `Engine.DeviceSummary`), and `dllm serve` does not use `LoadSummary`.
- Change: `serve --load-on-demand` uses `EngineHost`; delete `LazyEngineSource`; `LoadedModel` gets an explicit `ownsEngine`.
- Risk: medium (shutdown and retry paths; `LazyLoadingServerTests`, `EngineHostTests`).

**H4. Option mapping is written twice and the App's is a subset. P2, S-M.**
- Where: `CliOptions.ToEngineOptions` (`CliOptions.cs:194-206`) vs `AppSettings.EngineOptionsFor` (`src/DirectLLM.App.Core/Storage/SettingsStore.cs:71-100`: no device, threads, speculation or debug keys, and a parse failure falls back silently). `SettingsViewModel.SaveAsync`/`TrySize` (`:157-237`) re-implement `CliOptions.cs:103-119`. `HostedServer.StartAsync` (`:54-57`) passes fewer server options than `ServeCommand.cs:72-76`.
- Change: `LoadSettings` in `Hosting` (string fields, `Validate()`, `ToEngineOptions()`), used by both.
- Risk: low.

**H5. One resolver, but four ideas of where models live. P2, S-M.**
- Where: `-m` always uses `new ModelLibrary()` (`CliOptions.cs:21`), so `dllm pull --dir X` followed by `dllm run -m id` does not find the model (`ModelCommands.cs:12,55`). The App uses `settings.ModelsFolder` + `ModelFolders` (`AppServices.cs:60-64`); `recommend` uses `--dir`, `--models-dir` and `DLLM_MODEL_PATH`; `dev env` uses `--model-dir`. `ModelService.MmprojRequest` (`:175-192`) is a reduced copy of the `LocalModels` matching.
- Change: `ModelLocations` in `Models` (root + extra folders from flag, environment and an optional shared config), used by `ModelResolver`, `pull`, `recommend` and the App; one flag name.
- Risk: low. Shares `CliOptions.cs` with H4: one branch.

**H6. CLI flag names inside engine and server messages. P2, S-M (with E6).**
- Where: engine `GpuModel.cs:35`, `Engine.Vision.cs:158,180`, `HardwareInfo.cs:156`, `PlacementSolver.cs:128`, `ExpertStore.cs:205`, `HostExpertArena.cs:86`; server `ImageInput.cs:70,108`, `OpenAiRequest.cs:398` say "dllm serve --...", but the GUI hosts the same server. "No vision encoder" has four wordings (`EngineHost.cs:549-559`, `OpenAiRequest.cs:398`, `RunCommand.cs:96,523`, `Engine.Vision.cs:180`).
- Change: typed engine exceptions with a code (E6); each host words its own advice.

**H7. The CLI prints stack traces for expected failures. P2, S.**
- Where: `run` and `serve` have no catch around load and generate; `ContextOverflowException` is caught only in the interactive `Reply` (`RunCommand.cs:417`), not in `OneShot`. *(Inferred: these reach System.CommandLine's default handler.)* The server maps errors in one place (`DirectLlmServer.cs:235-255`).
- Change: `CommandSupport.Run(Func<int>)` maps known exceptions to `error: ...` and an exit code.

**H8. Small copies. P3, S each.**
- Byte formatting x7 (`PlanSummary.cs:75`, `LoadSummary.cs:61`, `ModelService.cs:155`, `ModelCommands.cs:203`, `StatusViewModel.cs:15,124`, `EnvCommand.cs:64`, `Downloader.cs:461`); two divide by 2^30 and print "GB". One `Format`.
- Statistics line x4 (`CommandSupport.cs:85`, `ChatRenderer.WriteStats`, `ChatViewModel.cs:584`, the server log).
- Hugging Face client built at 4 sites with the token fallback done by callers: `HuggingFaceClient.FromEnvironment`.
- `Knobs`/`ApplyKnobs` (`OpenAiRequest.cs:480-549`) redo `SamplingOverrides.Apply` (`Sampler.cs:67-77`).
- `Tools()`/`Choice()` parsing x3 (`OpenAiRequest.cs:240-310`, `ResponsesApi.cs:337-393`, `MessagesApi.cs:193-249`).

**H9. Dead host code. P3, S.** `AppPaths.CatalogOverride` and `CalibrationDir` (`AppPaths.cs:14-15`) are unreferenced, and `ModelService.cs:124` uses the static `Catalog.OverridePath`, so `--data-dir` does not isolate the catalog. `HuggingFaceClient.ResolveCommitAsync` (`:96`) has no caller. Sync-over-async at `ImageInput.cs:74` and `EngineSource.cs:209`.

In good shape, leave: the server's `ChatInput → BuildChat → ReplyWriter` structure and its single `ApiException` mapping; `PlanSummary`/`LoadSummary` shared by CLI and App; `ModelResolver`, `Downloader`, `Recommender`; `ImageData.Decode/Load`; the `App.Core` seams and fakes; cancellation in all three hosts; `SettingsStore` with DPAPI; the `DirectLlmServer` casing (renaming is public API churn).

## 2. Engine seams

**E1. Eight family reads outside the architectures. P1, M.**
- Where: `PlacementSolver.cs:390` (`DmlKeyCapacity`), `PlacementSolver.CostModel.cs:62,71` (`DecodeAttentionBytes`), `ModelInventory.cs:255` (`PleRowsPerToken`), `GpuBackend.cs:291` (QSA compress ratio in M-RoPE), `GpuBackend.cs:353-363` (`HcPendingCombine`, `Config.Qwen4!.HcCount` in the generic backend; `GpuMtpHead.cs:212,304` and `GpuOutputHead.cs:149` must remember to flush), `CpuMtpHead.cs:63`, `GpuMtpHead.cs:75,164` (head norm chosen by `Qwen4 is not null`).
- Why: `IsQwen4`/`IsHybrid` have no users left, so the seam works, but these sites read `c.Qwen4`/`c.Linear` directly. Each new family would add a branch at each.
- Change: `LayerManifest` supplies `DecodeAttentionBytes(keys, onGpu)` and `DmlKeyCapacity`; the architecture supplies the MTP head norm; `PendingCombine` becomes a generic "deferred operation before the residual is read" hook on the backend. Delete `IsQwen4`/`IsHybrid` (`ModelConfig.cs:56,61`).
- Risk: low. Gate: `dllm plan` output unchanged on every model.

**E2. Chat-template dispatch is an enum compared in four projects. P1, M.**
- Where: engine `ChatTemplate.cs:150,185,273`, `ReasoningEffort.cs:48`; CLI `ReplyParser.cs:47`, `RunCommand.cs:560`; server `OpenAiRequest.cs:199,202,316,324`; the `<think>` literal at `Session.cs:561`, `GenerationRunner.cs:192`, `ThinkParser.cs:19`.
- Change: `IChatTemplate { RenderSegments; GenerationPrompt; SupportsImages; ToolCallSyntax; ThinkTags; SupportsReasoningEffort }` returned by the architecture, one class per file; the enum stays as a display name.
- Risk: medium (template text is checked against the jinja references in `tests/DirectLLM.Tests/Data/templates`).
- With E1 and E2 done, a new family still needs: registration, a pre-tokenizer (`BpeTokenizer.cs:102-103,128,148` accepts only `gpt2` and a string whitelist), kernels (`GpuKernels.Build → BuildQwen35 → BuildQwen4`), sampling presets (`Sampler.cs:34-49`) and a hit curve. Without them the estimate is about 20 sites in 6 projects.

**E3. `PlacementSolver.Solve` is one 336-line method. P1, M.**
- Where: `PlacementSolver.cs:607`. It gained MTP, vision, DML and stream reservations since assessment 2; only helpers were extracted.
- Change: steps over a mutable `PlanDraft` (`FitLayers`, `ChooseExpertMode`, `ReserveStream`, `ReserveDml`, `PlanMtp`, `PlanVision`, `BuildPlan`).
- Risk: medium. Gate: `dllm plan` byte-identical on every model and limit combination in `PlannerTests`. Same file as E1: one branch, E3 first.

**E4. A model swap is not atomic. P1, S.**
- Where: `Engine.RebuildLayers` (`Engine.cs:490-535`) and `RecoverCore` (`:590-609`) dispose `Model`, then call `BuildModel(..., fallbackToCpu: true)`. If that throws as well, `Model` stays the disposed object and the engine has no state that says so *(the order is verified; the failure was not reproduced)*. Both methods also repeat the dispose, build, `WatchMemory`, `Backend`, `BuildGpuVision` sequence.
- Change: one `SwapModel(build)` in an `Engine.Memory.cs` partial; on failure mark the engine faulted and throw a named exception at the next use.
- Risk: low.

**E5. Loading cannot be cancelled. P2, M.**
- Where: `Engine.Load` (`Engine.cs:203`) is synchronous, uploads included; also `RebuildLayers`, `HardwareCalibration.Measure` (`Calibration.cs:189`) and the vision encoders (`CpuVisionEncoder.cs:35`, `GpuVisionEncoder.cs:278`). `BuildModel` already excludes `OperationCanceledException` from its fallback filter (`Engine.cs:279`).
- Why: the App cannot stop a 20 GB load once it started.
- Change: `Engine.Load(path, options, ct)`, checked in the layer loop and at upload waits.

**E6. No engine exception types for "unsupported model". P2, S-M.**
- Where: about 390 throws of BCL types, 6 custom types. "Unsupported" is the filter `NotSupportedException or InvalidDataException or KeyNotFoundException`, written three times (`IModelArchitecture.cs:146,164`, `ModelBuilder.cs:778`). `Transformer.cs:242` throws a bare `InvalidOperationException("Context overflow")` although `ContextOverflowException` exists.
- Change: `UnsupportedModelException : NotSupportedException` thrown by the manifest checks; a typed vision exception with a `NeedsMmproj` code (H6); `Transformer` throws `ContextOverflowException`.

**E7. `Session.Generate` does five jobs. P2, M.**
- Where: `Session.cs:548-764` (217 lines): think-tag state, grammar, stop strings, speculation scheduling and timing, statistics. `SpeculativeStep`, `CatchUpDrafts`, `PauseSpeculation`, `EndSpeculation` (`:439-546`) are in `Session` too.
- Change: `SpeculativeDecoder` (step, adaptive, catch-up, end) and `ReplyTracker` (think, stop, constraint); `Session` keeps KV, gate and rebuild.
- Risk: medium (sampling order and statistics; the bit-exact rollback tests in `SessionTests` are the gate).
- The layering below is sound: `MtpSpeculator` uses only `KvCache`'s surface, `SpeculationController` has named constants, and `CpuMtpHead`/`GpuMtpHead` duplication is within the "device kernels stay separate" rule.

**E8. `ModelBuilder.CreateGpuOnce` is 211 lines. P2, M.** `ModelBuilder.cs:376`. Split the file into `ModelBuilder.Options.cs` and `.Plan.cs`, and the build into steps (plan, MoE state, layers, wait for uploads, owned list). Same files as E5/E6: one branch.

**E9. Vision brought a third thread pool. P2, S.** `Engine.Vision.cs` creates `_visionPool ??= new CpuThreadPool(Threads)`, and `Parallel.For` is used at `GpuVisionEncoder.cs:295`, `ImagePreprocessor.cs:227,255`, `VisionModel.cs:188`. This is assessment 2's D3 again. Use `CpuBackend.Pool`. Also give `Session.Sync` an explicit `Prompt` overload instead of `(tokens as Prompt)?.Media` (`Session.cs:265`).

**E10. Quant-type dispatch: parallel lists, not switch soup. P2 S (test), P3 M (table).**
- Where: 18 dispatch sites in 7 files: `Gguf/GgmlType.cs:43,57`; `Quant/Dequant.cs:9,19`; `Cpu/VecDot.cs:17,27,55`; `Cpu/VecDotX4.cs:14,21`; `Quant/ActivationQuant.cs:17`; `Gpu/GpuKernels.cs:114,120,157,203,615`; `Gpu/GpuBlocks.cs:19,60,146`. In HLSL, `WTYPE` is tested 46 times in 5 files. Planner, storage and vision go through predicates.
- Cost of one new type today: about 11 C# edits in 6 files, one `mv_<type>.hlsl`, the type lists in 4 HLSL files, and the golden generator. A missed site throws or falls back to the CPU; it does not compute wrong values.
- Change, step 1: a consistency test over every `GgmlType` (`HasDirect == Dequant.IsSupported`; `SupportsMatMul(StoredType(t))` and `SupportsExperts` imply `IsSupported`; the HLSL guard lists match `IsLowBit`). Step 2, with the next batch of types: one `QuantType` table (block, bytes, activation form, stored form, GPU matvec/GEMM/expert support) for predicates and kernel selection. Keep the `switch` in `VecDot.Dot`: the hot loop must not call through a table.

**E11. The public surface is the whole engine. P2, M. Needs a decision (U6).**
- About 298 public top-level types against about 17 internal; no rule, no baseline; the tools have no `InternalsVisibleTo`.
- Change: `Cpu/`, `Gpu/`, `Storage/` and block-level `Model/` become internal; tools get `InternalsVisibleTo`; turn on a public-API baseline. Touches most files, so it runs alone and last.

**E12. Debug keys to retire. P3, S.**
- Of 33 keys, these look decided *(inferred from defaults and docs, not from the measurements)*: `hc-fused` (default on; `GpuBackend.FuseHyperConnections` duplicates it), `expert-io=buffered`, `draft-vocab-fallback`, `expert-lru`, `verify-miss` (fold into `decode-miss`), `prefill-stream-min-tokens`, `dml-attention-min-keys`.
- Keep: safety switches (`kmt`, `memory-governor`, `cpu-warm`), simulation (`hog-vram`, `expert-arena`, `ram-reserve`), adapter tuning (`gpu-frames`, `gpu-frame-spin-us`, `gpu-layers-per-submit`, `gpu-compute-units`).
- `memory-rebuild` is a feature flag that is off by default and never fired in a real run (`design.md:314`): write down what would make it default or remove it (U7).
- `profile`, `trace` and `show-top` are CLI diagnostics inside `TuningOptions` (`:122-128`). Test-only switches without a key (`CpuTuning.GroupedDecode/FusedDecode/ExpertDecodePath`, `GpuKernels.GroupedAttention`, `MatVecShapeOverride`, `GemmTileOverride`) are public mutable properties: collect them in an internal `KernelSwitches`. `CpuTuning.FusedDecode` has no reference in tests.
- `DebugKeys.cs:84-86` repeats thresholds that live in `MemoryPolicy.cs:96,133,137`; interpolate them from the default policy.

**E13. Dead code. P3, S.** Unreferenced: `CpuOps.RmsNormRows` (`CpuOps.cs:51`), `ExpertSlotLru.KeyOf` (`:127`), `GpuDevice.Transition` (`GpuDevice.Resources.cs:264`), `GpuDevice.Native`/`CommandList` (`GpuDevice.cs:57,61`), `MoePlan.PairExpert` (`Moe.cs:104`), `ModelInventory.ActiveBytes` (`:264`), `ExpertStore.IsAcquired` (`:776`). `Cpu/DeltaNetReference.cs` is used only by tests; `Gpu/Dml/DmlGemm.cs` and `DmlLinear.cs` only by `tools/GpuBench` and `tools/GpuSpike`: move them there. Not dead: `DmlAttention` (the fallback for head layouts the grouped kernel does not cover), all 76 shaders, `attn.hlsl`, the unfused `hc_*` kernels, both MoE paths, the unstacked projections.

**E14. Pure moves. P3, S each.** `GpuKernels` into `.MatMul.cs`, `.Attention.cs`, `.Moe.cs` (`AttnGroup` is built in `BuildQwen4` at `GpuKernels.Qwen4.cs:36` but used by the generic `Attention` at `GpuKernels.cs:579`); `GgufHeader.cs` out of `GgufFile.cs`; `CalibrationStore`/`CalibrationBench`; `ExpertStore.cs` one type per file; the copied miss tail in `GpuMoeBody.cs:429-446` and `:536-552`.

In good shape, leave: `IModelArchitecture`, manifest and scratch; body/wrapper; `KvCache` and `CheckpointRing`; `MtpSpeculator`/`SpeculationController`; `MemoryGovernor` (it knows only `IElasticMemory`, runs on the forward thread under the gate, and every threshold is a named `MemoryPolicy` property with a fake clock); the vision/trunk boundary (`Prompt` + `PromptMedia`, `KvCache.MediaKey`); resource lifetime (no finalizers, idempotent `GpuBuffer.Dispose` with fence-deferred release, ordered `Transformer.Dispose`); no environment reads in the engine.

## 3. Consistency

| Topic | State | Item |
|---|---|---|
| Options and debug keys | Clear: `EngineOptions` (goals), `TuningOptions` (mechanisms), `DebugKeys.All` (33 keys, kebab-case, one table); `DLLM_DEBUG` read only in `CliOptions.cs:187` | E12 for the leftovers |
| Naming | Options for libraries, Settings for persisted state: consistent | none |
| Errors | Server: one mapping. Engine: BCL types. CLI: uncaught. App: `ex.Message` | E6, H6, H7 |
| Cancellation | Tokens reach prefill, decode, MTP and expert reads; not load, rebuild, calibration or vision | E5 |
| Logging | `Action<string>` everywhere; levels are string prefixes (`"warning: "`, `"memory: "`); only the governor has typed events. The engine defaults to `Console.Error` (`Engine.cs:206`, `GpuDevice.cs:134`), which a WinExe drops | R6 |
| Process statics | `HardwareCalibration.Directory`, `CpuProfiler.Enabled`, `VecDot.UseAvx2` (allowed) | E14, T8 |
| Disposal | Sound. Two minor points *(inferred)*: `GpuBackend._mropeOld` (`:259,282`) is freed only with the backend; a session collected without `Dispose` keeps its VRAM until the model goes | none |

## 4. Tests

692 test methods: `DirectLLM.Tests` 464, Server 99, App 76, CLI 53. Traits: `Model` 80, `Gpu` 33, `Slow` 22, `Network` 1.

**T1. Two CPU 35B loads run outside the `gpu` collection. P0, S.**
- Where: `ParityTests` (`tests/DirectLLM.Tests/ParityTests.cs:10-11`, test at `:107`) and `Qwen4ModelTests` (`Qwen4Tests.cs:85-86`, test at `:276`) have no `[Collection]`, and there is no `xunit.runner.json`. They run in parallel with each other and with whichever 35B fixture the `gpu` collection holds: up to three 35B models mapped at once, plus a `llama-perplexity` child on first use.
- Change: move both tests into a `[Collection("gpu")]` class. Expected to remove most of the 25 GB peak *(not measured)*.

**T2. Network tests run by default and race an environment flip. P0, S.**
- Where: `HubNetworkTests.cs:8-28` are plain `[Fact]`s; the "pure unit" filter in `docs/reference.md:40` does not exclude `Network`. `DownloaderTests.cs:434-443` sets `HF_ENDPOINT` process-wide in a parallel class.
- Change: gate on `DLLM_NETWORK_TESTS=1`; pass the endpoint as an argument; add `Category!=Network` to the documented filters.

**T3. Trait slips. P1, S.** `MemoryGovernorGpuTests.cs:58,160` load the 18 GB 30B model without `Slow` (and `:56-57` carry `Model` twice). `GrammarTests.cs:188-197` runs a GPU engine outside the `gpu` collection. `ServerTests.cs:33`, `LazyLoadingServerTests.cs:135` and `EngineHostTests.cs:146` load with `ComputeDevice.Auto` while the other test hosts use the GPU. No `Model` trait on `LoadProgressTests.cs:29`, `ContextSizeTests.cs:139`. Add a `Huge` trait for 30B/35B so `Slow` alone (8B/9B, long context) fits in 16 GB.

**T4. The slow suite's four chunks exist only as an agent's memory. P1, S.** No script, no doc; the chunks are class-name prefix filters that do not follow collections. Add `tools/run-slow-tests.ps1` (trait filters, one process per chunk, waits for the test host to exit) and document it.

**T5. Server protocol tests need a model and still poll the clock. P1, M.**
- Where: 53 of 99 server tests skip without Qwen3-0.6B. `ServerTests.cs:660-684,695-713` need a 1500-token generation to still be running while the test queues two more requests; `:295-304,641-645` poll 10 s deadlines with `Task.Delay`; `StreamFilterTests.cs:278,299-303` wait 5 s.
- Change: a fake `IEngineSource`/engine that blocks on a gate and emits scripted tokens. Protocol, queue and shutdown tests become model-free and event-driven; a few end-to-end tests keep the real model.
- Why now: it is the safety net for H2 and H3 and most of what CI can run.

**T6. Storage and MoE tests use the 30B file; quant-mix and mmproj models have no generator. P1, M.**
- Where: 11 model tests in `StorageTests.cs:311-1041`, `GpuMoeTests.cs:30,92`, `GpuMoeRobustnessTests.cs:39,199,239`. The 11 quant-mix files and the MXFP4 model are not built by `tools/gen-test-models.ps1` and not in `TestModels.Generated`, so they skip silently elsewhere; vision tests need mmproj files nobody can generate.
- Change: generate tiny `qwen3moe` and `qwen35moe` models (open since assessment 2), add the quant mixes and a tiny mmproj to the script, and move the tests to them.

**T7. About 17 loads of 30B/35B per slow run. P2, M.** Four session fixtures (`SessionTests.cs:676-694`), `GpuParityTests` (35B twice, `ParityTests.cs:187-190`), `GpuMoeParityTests` (30B three times, `GpuMoeTests.cs:206-208`), Qwen4-35B three times, and every `ParityTests.Run` call builds an engine (`:71`). A keyed "one big engine alive" collection fixture shared per (model, device) saves about 6 loads. Risk: parity uses context 256 with batch = context and the session tests context 1024 with batch 64, so bounds need re-measuring.

**T8. Plans that follow the live machine. P2, S.** `LayerRebuildTests.cs:70-81,100-107`, the fixtures at `Qwen4GpuTests.cs:12-14`, `RuntimeTests.cs:451,486-487` and `PrefillStreamTests.cs:58` load outside `FixedVram` and then assert layer counts. Every `Engine.Load` reads the user's real calibration folder *(inferred)*: point `HardwareCalibration.Directory` at an empty temp folder per assembly. `CliParseTests.cs:160-170` and `AutoCalibrationTests.cs:13-15` flip `DLLM_DEBUG` and the calibration directory with no non-parallel collection in that assembly. Bandwidth thresholds at `MemoryGovernorGpuTests.cs:24-25` and `CalibrationTests.cs:50`. Low: wall limits in `StorageTests.cs:478,566,571,615,618,919`, an unbounded poll at `EngineHostTests.cs:115-118`, fixed-name caches in `%TEMP%` whose key omits the llama.cpp version (`ParityTests.cs:28-31`, `VisionTests.cs:97-101`).

**T9. A fresh clone reports success with 36% of the tests skipped. P1, S.** `DLLM_REQUIRE_TEST_MODELS` covers only the five generated Qwen4 files (`TestSupport/TestModels.cs:86`); four fixtures bypass `Require` with `File.Exists`. Add tiers (`DLLM_REQUIRE=generated|small|all`) and one summary test that lists what is missing.

**T10. Coverage gaps. P2, S-M each.**

| Behaviour | Covered | Missing |
|---|---|---|
| MTP speculation | Bit-exact rollback at depths 1-3 on three models, controller unit test, kernels, plan | The `auto` default per device, vocabulary fallback, non-greedy sampling, speculation across a layer rebuild; adaptive mode only with a forced probe interval |
| Grouped attention | Synthetic kernel test | End to end past 256 keys only in slow 8B+ parity (0.6B takes `attn.hlsl`) |
| Layer rebuild | Bit-exact on small models; synthetic signal tests | Rebuild during generation, with more than one session |
| CLI | Parsing, TUI pieces | No command is executed: `pull`, `recommend`, `plan`, `serve`, `run` |
| Hosting | 5 tests, in `App.Tests` | Switching models while busy; real port handling |
| App UI | View models on fakes (75) | One smoke launch; no tray, single-instance or packaged test |
| Tool calls | Parser and server on Qwen3 and tiny Qwen4 | Qwen3.5 server round trip |
| Docs tables | none | A test that diffs `dllm dev keys --markdown` against `reference.md` |
| Quant types, planner, governor policy, grammar, models library, split GGUF, DML policy | Good | none worth an item |

**T11. Large logits arrays. P2, S.** `LogitsParity.Compare` holds context x vocabulary per chunk (`src/DirectLLM/Runtime/LogitsParity.cs:146`): 3 GB at `Qwen4Tests.cs:216` and `Qwen4GpuTests.cs:104`. `PrefillStreamTests.cs:99-105` keeps about 1.6 GB in a non-slow test. Evaluate in sub-chunks; use `PairedEval`.

**T12. Structure and helpers. P3, S.** One 17K-line project is fine; when CI arrives split by tier (a unit project of about 273 methods, a model/GPU project), not by size. Split `StorageTests.cs` (1187: arena, reader, store on 30B, GPU) and `RuntimeTests.cs` (688) by subject; leave `MemoryGovernorTests`, `PlannerTests`, `SessionTests`, `Qwen4GpuKernelTests`. Remaining copies: `Buffer<T>` x4, `MaxAbs` x2, five engine-or-skip fixture shapes, 9 raw parity triples, `TokenizerMatchesLlamaTokenize` x3.

In good shape: `WorkerThreads` and `FixedVram`; the synthetic planner and governor suites; per-type quant coverage against ggml goldens; `PairedEval`; the offline models-library tests on `FakeHub`; the session base class per model and device; no fixed ports, no culture or order dependence, and the App tests never touch the real data folder.

## 5. Docs

**D1. README "Status and limits" and the code sample are wrong in all three languages. P0, S.**

| Where (`README.md`, same lines in `README.zh-CN.md`, `README.ja.md`) | Says | Code |
|---|---|---|
| `:120` | GPU kernels for Q4_0, Q4_1, Q5_0, Q5_1 are missing | `Gpu/Shaders/mv_q4_0.hlsl` etc. exist; real gaps are IQ1_S, IQ1_M, TQ*, NVFP4 |
| `:121` | Qwen4's MTP head is not used yet | On by default for Qwen4 and for Qwen3.5 on the GPU (`QwenArchitecture.cs:169,222`) |
| `:100` | `new EngineOptions { ContextSize = 4096 }` | The property is `Context` (`Engine.cs:33`): the sample does not compile |
| `:12` | The vision encoder runs on the CPU | GPU first (`Vision/GpuVisionEncoder.cs`) |
| `:119` | One session at a time per engine | Several sessions, one forward pass at a time |
| `:5,15,86` | OpenAI-compatible server | Also `/v1/responses` and Anthropic `/v1/messages`, tools, structured output |
| `:23` | Residency priorities "could" be used | Shipped |
| nowhere | | The desktop app, the TUI and the memory governor are not mentioned |

Translation drift otherwise: `README.zh-CN.md:32` and `README.ja.md:32` lack the qualifier "for the head layouts the own grouped attention kernel does not cover". `README.md:65` says 37 GB and `reference.md:74` 34.7 GB for the same file (decimal vs binary units).

**D2. The contributor skill misleads outside contributors. P0-P1, S + M.**
- `.claude/skills/tune-for-my-hardware/TUNING-SPACE.md:25` says `auto` leaves speculation off for Qwen4 on the GPU; it is on.
- `PROTOCOL.md` and `scripts/bench.ps1:182` do not mention speculation, so the baseline decode speed now depends on the acceptance rate. Add a `--speculative off` arm or state that the baseline includes it.
- `SKILL.md:88` filters `FullyQualifiedName~Qwen35GpuTests`, which matches no test (the classes are `Qwen35GpuModelTests`, `Qwen35GpuKernelTests`).
- `TUNING-SPACE.md:28` lacks `memory-rebuild`, `ram-reserve`, `spec-probe`, `draft-vocab-fallback`.
- `docs/hardware/`, where the skill and `AdapterDefaults.cs:57,76` send reports, does not exist.

**D3. Stale and contradictory statements in `design.md`. P1, S.**
- `:145` "the planned `--vram-limit` ... No CLI option sets them yet": it exists (`CliOptions.cs:55`); `--vram-reserve` does not.
- `:613` "Next: A GUI"; `:608,612` list split-K and more GPU quant types as next.
- `:120` `--expert-source` is a debug key now; `:514` omits `DLLM_MODEL_PATH`; `:502` omits `dev ctxbench` and `dev env`.
- Internal contradictions: `:188` "t0..t5" vs `:286` "t0..t15"; `:397` "x 7" vs `:355,359` "x 8" checkpoint and speculation buffers.
- Thread default: `reference.md:143` and `CliOptions.cs:29` say physical cores; hybrid CPUs use P-cores only (`CpuThreadPool.cs:67-69`).
- Stale strings in code: `PlacementSolver.cs:563` (error text lists five GPU types), `WeightManifest.cs:36`, `ServeCommand.cs:7,32`, `SettingsView.xaml:131`, `HostedServer.cs:19` ("OpenAI-compatible"), `AppArguments.cs:3`.

**D4. Index and status headers. P2, M.** `docs/README.md` lists none of `adaptive-memory`, `dml-opportunities`, `gui-design`, `long-context`, `next-models`, `vision`, and names 7 of 15 reviews. Research docs still present shipped work as plans: `qwen4-llamacpp.md:338-341,392-395` (fused mixers, grouped sparse attention, warmer, MTP, tools), `long-context.md:11,37,100` (`--ctx N`, default 4096), `next-models.md:15,163,185-212` (low-bit quants as the first prerequisite), `qwen35.md:62,110`, `qwen4-ds4.md:17,48`, `dml-opportunities.md:85-86,150`, `qwen4-models.md:191,259-274` (split files), `reviews/dml-evaluation.md:251,287`. Add a Status block at the top of each instead of rewriting them. `tech-debt-assessment-2.md` gets a pointer to this file.

**D5. `design.md` gaps. P2, M.** The module map (`:32-84`) lacks `DirectLLM.Hosting`, `DirectLLM.App`, `App.Core`, two test projects, `tools/AppShot`, `Runtime/Constraints` and about 45 files. The kernel table omits `gated_qk_norm_rope`, `gdn_prep`, `sigmoid_gate`, `mv_wtype`, and has no rows for `gdn_*`, `vit_*`, `attn_mask`, `matvec_cols`. No section on Hosting or the App architecture, none on how `--context auto` and the prefill batch are chosen (`PlacementSolver.cs:284-333`). The memory governor sits under "GPU" but also manages RAM. `reference.md:400-419` lacks `Vision`, `Runtime/Architectures|Constraints|Memory`, `tools/CpuBench`, and two test projects.

**D6. Performance numbers disagree inside `design.md`. P2, M, needs the GPU.** Qwen4 decode is 46.5, 50.9, 45.2 and 44-59 in different places (`:463-467,564-566`); Qwen3-8B prefill 520, 600, 687; Qwen4 expert slots 3490, 3250, 3172. The README's "about 46" probably predates MTP by default *(inferred)*. Make the Performance table the one source, re-measure once, and move measurement logs (`:164-167,215,441-472`) to `history.md`.

**D7. `gui-design.md` is a proposal plus a phase log, not an as-built document. P2, M-L.** `:1024` lists Markdown, settings, tray, MSIX and load progress as still to do although the same table marks them done; `:983,990,991` call the catalog browser, Add from Hugging Face and notifications deferred. Built differently from the text: tray library and states, conversation file format, no `state.json`, effort control in the input row, four settings groups. Designed, not built and not marked deferred: Report content, About with licenses and privacy link, download confirmation, delete for downloaded models, the AVX2 check at start. There is no user guide for the app beyond `reference.md:318-385`.

**D8. No "adding an architecture" or "adding a quant type" page. P2, M, after E1/E2/E10.** The material is in `design.md:135-139,265-269`.

**D9. `history.md` stops before vision, the governor, the catalog, the three APIs, grammar, the app and the new quant types. P3, M.**

## 6. Release readiness (v0.1, Microsoft Store)

What exists: an MSIX manifest (`src/DirectLLM.App/Package.appxmanifest`: `runFullTrust`, startup task off by default, version 0.1.0.0, placeholder publisher `CN=DirectLLM Development`), `tools/pack-msix.ps1` (unsigned, test-signed or registered builds), a self-contained app with the Windows App SDK app-local, DPAPI for the Hugging Face token, `app.log`, a UI-thread `UnhandledException` handler, a shader cache under `%LOCALAPPDATA%\DirectLLM\shaders`.

**R1. No license. P0 for any release. Decision U1.**
The repository has no `LICENSE`, and no document names one. Without it nobody may legally use, redistribute or contribute, yet the README invites pull requests through the skill.

| Option | Effect on the code | Bundled binaries and the Store |
|---|---|---|
| MIT | Simplest; same as Vortice and llama.cpp, whose tables are embedded | No conflict with shipping `DirectML.dll`, `dxil.dll` and the Windows App SDK next to it. Store: fine |
| Apache-2.0 | As MIT plus an explicit patent grant and the `NOTICE` convention | Same as MIT |
| MPL-2.0 | File-level copyleft: changes to our files stay open, larger works may be closed | Compatible with shipping proprietary DLLs alongside. Store: fine |
| GPL-3.0 / AGPL-3.0 | Strong copyleft | The package ships Microsoft-licensed binaries (`DirectML.dll`, `dxil.dll`, Windows App SDK runtime) that cannot be offered under the GPL; the usual redistributable terms also forbid putting them under a license that demands source. As sole copyright holder you could add a linking exception, but every outside contribution must then grant it too. Store distribution of GPL apps is disputed. Not recommended |
| Source-available or proprietary (all rights reserved, BSL, ...) | Keeps commercial control | Store: fine. Outside contributions need a contributor agreement; the "contribute performance data" flow becomes awkward |

Recommendation: MIT or Apache-2.0. Read the actual license files of the DirectML and DXC redistributables before deciding; this table is from their usual terms, not a legal review.

**R2. No third-party notices. P1, M (after R1).**
Shipped in the app folder today (from `src/DirectLLM.App/bin/Release/.../win-x64`):

| Component | Version seen | License | Note |
|---|---|---|---|
| `DirectML.dll` | 1.15.2 (from the Vortice checkout's `runtimes/win-x64/native`) | Microsoft redistributable terms | Binary only; ship its license and notice files. Used only for the prefill-attention fallback, so not bundling it is an option (U4) |
| `dxcompiler.dll`, `dxil.dll` | via `Vortice.Dxc.Native` 1.0.5 | DXC: LLVM/NCSA-style; `dxil.dll`: Microsoft terms | Needed because shaders compile at run time; see R9 |
| Vortice.* , SharpGen.Runtime | upstream `main` at `0d16289` | MIT | Built from source, see R4 |
| Windows App SDK components | 2.7.2 | Microsoft license | Self-contained |
| Markdig | 1.6.0 | BSD-2-Clause | |
| H.NotifyIcon | 2.4.1 | MIT | |
| CommunityToolkit.Mvvm | 8.4.2 | MIT | |
| System.CommandLine, System.Numerics.Tensors | 3.0.0, 9.0.0 | MIT | Tensors is the 9.0 package on net10.0 |
| .NET runtime, ASP.NET Core | 10 | MIT | Self-contained in the MSIX |

Embedded data and ported logic also need attribution: the IQ codebooks (`src/DirectLLM/Quant/IqTables.cs`, `Gpu/Shaders/iq_tables.hlsl`, generated from ggml-common.h by `tools/gen_iq_tables.py`) and the Unicode tables (`Tokenizer/UnicodeFlags.Data.cs`, from llama.cpp's `unicode-data.cpp`) are llama.cpp's (MIT) and carry no copyright notice. Check the same for code written "like" llama.cpp, mtmd, ds4 and Pillow (`Quant/Dequant.cs`, `Vision/ImagePreprocessor.cs`, `Tokenizer/Qwen2PreTokenizer.cs`): a reimplementation needs no notice, a port does.
- Change: `THIRD-PARTY-NOTICES.md` at the root, copied into the MSIX and the CLI output, shown from an About page (R5); headers on the generated tables.

**R3. No version number. P1, S.**
- Where: no `Version` in `Directory.Build.props` or any project; only the manifest says 0.1.0.0. `HuggingFaceClient.Version` (`HuggingFaceClient.cs:66-68`) therefore reads the SDK default 1.0.0, and `Catalog.NewerThanApp` (`Catalog.cs:207-209`) compares `minAppVersion` against it, so a catalog entry meant for a later 0.x build would not be hidden.
- Change: `Version`, `Authors`, `RepositoryUrl` in `Directory.Build.props`; `pack-msix.ps1` writes the manifest version from it (the Store wants the fourth part 0); `dllm --version` and the user agent follow; tag `v0.1.0`; start `CHANGELOG.md`.

**R4. The build is not reproducible from a clone. P1, S-M. Decision U5.**
- Where: `Directory.Build.props:9-11` and `src/DirectLLM/DirectLLM.csproj:8-11` reference a sibling `Vortice.Windows` checkout. On this machine it is `main`, level with `upstream/main` at `0d16289`, an unreleased commit that contains the DirectML operator additions. `DirectML.dll` comes out of that checkout too. `README.md:73` links upstream without a commit.
- Change: pin it. Options: a git submodule at a fixed commit; a documented commit plus a check in the props file; or NuGet packages once upstream releases the needed operators. Also dedupe `<Nullable>`/`<TargetFramework>` repeated in 9 project files.

**R5. Store submission prerequisites. P1, M. Decisions U2, U3.**
`gui-design.md:892-913` already maps the Store policies; the implementation has not caught up.
- A hosted privacy policy (policy 10.5.1 as quoted there). The app's outbound traffic is the Hugging Face downloads; there is no telemetry. Today there is one sentence at `SettingsView.xaml:179` and placeholder URLs.
- Generative-AI disclosure and a way to report content (policy 11.16 as quoted there): the "Report content" menu is designed (`gui-design.md:125`) and not built.
- An About section: version, licenses, privacy link, report address (`gui-design.md:220`), not built.
- Publisher identity and package name from Partner Center replace the placeholder in the manifest; the Store signs the package, so no certificate is needed for that channel.
- `runFullTrust` is a restricted capability and needs a justification in the submission.
- The manifest has no notification activation entry, so "clicking a notification opens the window" (`reference.md:334`) may not hold for the packaged app *(inferred, test it)*.
- Outside the Store, a sideloaded MSIX needs a trusted code-signing certificate; the test certificate needs an administrator step per machine. Decide the second channel (U3): signed MSIX, a zip of the unpackaged build, or winget. The CLI has no distribution story at all (a zip or a `dotnet tool`).

**R6. Crash reporting and logging. P1, M.**
- `app.log` is appended without a size limit (`App.xaml.cs:39-53`).
- Only the XAML `UnhandledException` is handled (`:18`), and it marks the exception handled and carries on. No `AppDomain.UnhandledException`, no `TaskScheduler.UnobservedTaskException`.
- About 12 fire-and-forget calls whose exceptions nobody sees (`App.xaml.cs:97,98,129,132,199,204`, `MainWindow.xaml.cs:58,96`, `LandingViewModel.cs:545`, `CatalogBrowserViewModel.cs:224`, `AddModelViewModel.cs:62`, `SettingsViewModel.cs:143`).
- The engine's default log is `Console.Error`, lost in a WinExe; `EngineHost.PlanAsync` passes `Log = null` (`EngineHost.cs:490`) *(inferred: falls back to the console)*.
- Change: a rolling log (size cap, previous file kept); the two missing handlers; a `Forget(log)` extension; the engine logs `EngineEvent(Level, Source, Message)` with the string overload kept; an "Open log folder" action in Settings. No telemetry: say so in the privacy page.

**R7. No CI. P1, S-M.** No `.github`, pipeline or runsettings. A minimal job on a Windows runner: check out both repositories (R4), `dotnet build -c Release`, then `dotnet test --filter "Category!=Gpu&Category!=Model&Category!=Slow&Category!=Network"` with `DLLM_NO_GPU=1`. That runs about 446 of 692 tests today (64%); T5, T6 and T9 raise it.

**R8. Warnings are a habit, not a gate. P1, S.** Add `TreatWarningsAsErrors` and `AnalysisLevel` to `Directory.Build.props` and an `.editorconfig`. The current warning count was not measured for this review; if it is not zero, fix it in the same branch before other waves start.

**R9. Shaders compile on the user's machine. P3, M.** `dxcompiler.dll` and `dxil.dll` ship so that 76 shaders can compile on first use. Precompiling at build time would remove both DLLs, their notices and the first-run delay; variants chosen per adapter may make this impractical. Investigate, do not commit to it.

## Not worth doing

- Unifying CPU and GPU kernels, or the CPU and GPU MTP heads and vision encoders: separate by design.
- Renaming `DirectLlmServer`, or changing the Options/Settings naming.
- Splitting `EnvCommand.cs`, `Downloader.cs`, `ToolCallParser.cs`, `MemoryGovernorTests.cs`, `PlannerTests.cs`, `SessionTests.cs`.
- Rewriting the research docs: a Status block is enough.
- A logging framework (`ILogger`) in the engine: one typed event callback is enough.
- The single quant table before the next batch of types arrives.

## Waves

Each item is one branch for one agent, rebased onto master and fast-forwarded. Items in the same wave own disjoint files. Gates are in the items above.

**Wave 0: fixes that mislead today (parallel, all S)**

| # | Items | Owns |
|---|---|---|
| 0.1 | T1, T2, T3, T4, T9 | `tests/**` (traits, collections, `TestSupport`), `tools/run-slow-tests.ps1`, the testing section of `docs/reference.md` |
| 0.2 | D1, D2, D3 (docs part) | `README*.md`, `.claude/skills/**`, `docs/design.md` |
| 0.3 | R3, R8, R4 (after U5) | `Directory.Build.props`, `*.csproj`, `.editorconfig`, `tools/pack-msix.ps1`, `HuggingFaceClient.cs` version. Land first if the build has warnings |
| 0.4 | E4, E9 | `Runtime/Engine.cs`, new `Engine.Memory.cs`, `Engine.Vision.cs`, `Vision/*` |

**Wave 1: seams (parallel)**

| # | Items | Owns |
|---|---|---|
| 1.1 | H1 | `src/DirectLLM.Hosting/**`, `src/DirectLLM.Server/EngineSource.cs`, `InferenceQueue.cs`, project references |
| 1.2 | E3, then E1 | `Runtime/Planning/**`, `Gpu/GpuBackend.cs`, `GpuMtpHead.cs`, `Cpu/CpuMtpHead.cs`, `WeightManifest.cs`, architecture classes (manifest side) |
| 1.3 | E2 | `Tokenizer/ChatTemplate*.cs`, `ReasoningEffort.cs`, architecture classes (template side), the enum sites in `OpenAiRequest.cs`, `ReplyParser.cs`, `RunCommand.cs` |
| 1.4 | T5 | `tests/DirectLLM.Server.Tests/**` (rebases over 1.1: usings only) |
| 1.5 | T6, E10 step 1 | `tools/gen-test-models.ps1`, `tests/DirectLLM.Tests/Data/*.py`, `StorageTests.cs`, `GpuMoe*Tests.cs`, a new quant consistency test |
| 1.6 | R6 | `src/DirectLLM.App/App.xaml.cs`, `MainWindow.xaml.cs`, the fire-and-forget sites in `App.Core`, the engine log type |
| 1.7 | R2, R5 (after U1-U3) | `LICENSE`, `THIRD-PARTY-NOTICES.md`, `Package.appxmanifest`, About and Report content in `App`/`App.Core` settings views |
| 1.8 | R7 | `.github/workflows` (after 0.1 and 0.3) |

1.2 and 1.3 both edit the architecture classes, in different members; if that proves too close, run 1.3 after 1.2.

**Wave 2: consolidation (parallel, after wave 1)**

| # | Items | Owns |
|---|---|---|
| 2.1 | H2, then H3 | `src/DirectLLM.Server/**`, `Hosting` chat and load code, `Cli/Chat/**`, `RunCommand.cs`, `ChatViewModel.cs` |
| 2.2 | H4, H5 | `CliOptions.cs`, `ModelCommands.cs`, `src/DirectLLM.Models/**`, `SettingsStore.cs`, `SettingsViewModel.cs`, `AppServices.cs`, `ModelService.cs` |
| 2.3 | E8, E5, E6 (+ the engine half of H6) | `ModelBuilder*.cs`, `Engine.cs` load path, `Transformer.cs`, `IModelArchitecture.cs`, new exception types |
| 2.4 | E7 | `Runtime/Session.cs`, new `SpeculativeDecoder.cs`, `ReplyTracker.cs` |
| 2.5 | T7, T8, T11 | Test fixtures, `LogitsParity.cs`, `PrefillStreamTests.cs`, `LayerRebuildTests.cs` |
| 2.6 | D4, D7 | `docs/README.md`, `docs/research/**`, `docs/reviews/**` headers, an app user guide |

2.3 and 2.4 both follow 0.4 in `Engine.cs`/`Session.cs` and do not overlap each other.

**Wave 3: cleanup (after wave 2)**

| # | Items | Owns |
|---|---|---|
| 3.1 | H7, H8, H9 | CLI commands, `Format`, small host copies |
| 3.2 | E12, E13, E14 | `DebugKeys.cs`, `TuningOptions.cs`, dead members, pure file moves, `tools/GpuBench` |
| 3.3 | T10, T12 | New tests, test file splits |
| 3.4 | D5, D8, D9, then D6 when the GPU is free | `docs/design.md`, `docs/reference.md` layout, `docs/history.md` |
| 3.5 | E11 (after U6), alone and last | Visibility across `src/DirectLLM`, tools `InternalsVisibleTo`, API baseline |

New model families (DeepSeek) can start after wave 1; Qwen4 feature work on tool calls in the GUI and CLI should wait for 2.1.

## Decisions for the user

| # | Decision | Blocks |
|---|---|---|
| U1 | The license: MIT or Apache-2.0 (recommended), MPL-2.0, GPL/AGPL, or source-available | R1, R2, any release, outside contributions |
| U2 | Store identity: publisher name and account, package name, privacy-policy URL, content-report address | R5 |
| U3 | Distribution besides the Store: signed MSIX (buy a certificate or use a signing service), unpackaged zip, winget; and how the CLI ships | R5 |
| U4 | Keep bundling `DirectML.dll` for the prefill-attention fallback, or drop it from the package | R2 |
| U5 | How to pin Vortice: submodule, documented commit, or wait for an upstream NuGet release | R4, R7 |
| U6 | Is the engine a public library for v0.1 (NuGet, stable API) or internal to the CLI and app? | E11 |
| U7 | `memory-rebuild`: what evidence makes it default, or remove it | E12 |
| U8 | v0.1 scope: are app tool calls, an app user guide and a re-measured performance table required, or 0.2? | ordering of 2.1, 2.6, 3.4 |
