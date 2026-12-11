# Tech-debt assessment 2 (fable, 2026-12-10, master f1f556f)

> **Status (2026-12-11):** of 43 items (A1-A7, D1-D6, R1-R6, O1-O6, C1-C5, T1-T7, X1-X2, S0-S3), 29 are done, 5 partial, 7 open and 2 accepted as they are. [tech-debt-assessment-3.md](tech-debt-assessment-3.md) has a "Status of assessment 2" table and supersedes this file.
> - Done since that table: A7 (`IChatTemplate`, 04d113b), O1 (`Solve` split into steps, c51fffe), O4 (`ModelBuilder` partials and GPU build steps, 46c79d8), S0 (warnings as errors and `.editorconfig`, fa6ec65). R6 is superseded: QSA scratch is declared per token in the scratch pool.
> - Partial: C2 (`HardwareCalibration.Directory` and `CpuProfiler.Enabled` are still process statics), C5 (`ModelArchitectures.Resolve` still runs twice in `Engine.cs` and in `ModelInventory.cs`), S1 (assessment 3, E13), T6 (raw parity triples) and T7 (`Buffer<T>` x4), both assessment 3, T12.
> - Open: S3 (assessment 3, E11), D5, D6, R4, O6 (E14), X1 (D5), X2 (D8). Accepted: O5 (leave unless touched) and S2 (the hooks stay internal).

Scope: what accumulated since the refactor round (`d563493..HEAD`, 36 commits), mostly Qwen3.5 and the two Qwen4 commits (`2a8d078`, `2b9b15e`: +7.0K lines). Read-only: nothing was built or run for this review, so behaviour claims come from reading the code. The first assessment's items (option plumbing, GpuDevice/GpuMoe splits, EnvKnobs, ModelBuilder, TestSupport, design.md rewrite) are done and are not repeated.

Priorities: P1 = before more features, P2 = soon, P3 = opportunistic. Sizes: S = under a day, M = one branch of a few days, L = more.

## Summary

The engine core (device, kernels, planner solver, storage, session) held up. The debt is in how the three model families are told apart: there is no architecture seam, so Qwen3.5 and Qwen4 were added as `IsHybrid` / `IsQwen4` branches and `bool qwen4` constructor flags in 20 files, and Qwen4's blocks were built by copying the Qwen3.5 ones. Each of the next steps lands on that:

| Next step | Blocked or made expensive by |
|---|---|
| Fused HC mixers | A2 (bodies know about the mixer through `_qwen4` and named scratch buffers), A5 (planner dispatch counts), T3 (no per-kernel tests) |
| Faster sparse attention | D1 (gated attention copied into QSA on both devices), T3, T2 (2.5 GB logits arrays in the only tests that cover it) |
| Expert warmer for Qwen4 | A4 (warmer hard-wires norm + router) |
| MTP speculative decoding | R1 (no cheap rollback), R2 (token ids live in three places), A3 (blocks cannot be built for `blk.{n_layer}`), A6 (trunk hidden state not reachable) |
| More architectures | A1 (every new one adds a branch at 60 sites) |

## 1. Architecture dispatch

**A1. No per-architecture seam: 60 branch sites in 20 files. P1, L.**
- Where: `Model/ModelConfig.cs:38-49,93-94`; `Runtime/ModelBuilder.cs:241-282,309,372-375,386-391,415-442`; `Runtime/Planning/ModelInventory.cs:66-68,135-149,151-155,175-177`; `Gpu/GpuModel.cs:19,58-75,76`; `Gpu/GpuBackend.cs:143-165,191-208`; `Gpu/GpuMoeBlock.cs:58-60,92,99,121`; `Gpu/GpuQwen35Moe.cs:37,52,77,85`; `Gpu/GpuQwen35Blocks.cs:320,378,428,455-456`; `Gpu/GpuMoeShared.cs:39`; `Cpu/CpuMoe.cs:508`; `Cpu/Qwen35Moe.cs:30`; `Cpu/Qwen35Blocks.cs:158-168`; `Tokenizer/ChatTemplate.cs:52-57,66-83,112-124`; `Tokenizer/BpeTokenizer.cs:102-103`; `DirectLLM.Server/OpenAiRequest.cs:68,97`.
- Problem: the family is derived from nullable sub-configs (`Linear is not null` = hybrid, `Qwen4 is not null` = Qwen4) and re-tested everywhere. `ModelBuilder.CreateGpu` (181 lines) has a Qwen4 `continue` branch, a `(IsHybrid, onGpu)` switch, a `(IsMoe, onGpu) when HasSharedExpert` switch and a `(IsQwen4, HeadOnGpu)` switch; `CreateCpu` repeats the ladder and forks to `CreateQwen4Cpu`. `ModelInventory.FromGguf` repeats it a third time for bytes, `GpuModel.CheckLayerTypes` a fourth time for tensor names.
- The copies already disagree. `CreateQwen4Cpu` (`ModelBuilder.cs:415`) never calls `createStore`, while `PlanCpu` plans a host arena for any MoE model: `--backend cpu --ram-budget` on Qwen4 prints an arena plan and then reads the mmap (the GPU path at `:245` does pass the store). `ModelInventory.HeadGpuSupported` (`:193`) checks only `output.weight`, not Qwen4's `output_hc_*` that `GpuModel.CheckSupported:19-26` rejects later.
- Fix: an architecture description, resolved once from `general.architecture`, that owns every family decision. Shape:

```csharp
// Runtime/Architectures/IModelArchitecture.cs; one class per family: Qwen3, Qwen35, Qwen4
interface IModelArchitecture
{
    IReadOnlyList<string> GgufNames { get; }                   // "qwen35", "qwen35moe"
    LayerSpec Describe(GgufFile f, ModelConfig c, int layer);   // weight manifest + session state + dispatch counts (A5)
    HeadSpec DescribeHead(GgufFile f, ModelConfig c);
    IAttentionBlock CreateAttention(BuildContext b, int layer, bool onGpu);
    IBlockExecutor CreateFfn(BuildContext b, int layer, bool onGpu);   // b: file, cpu, gpu?, moe?, store?
    IEmbedding CreateEmbedding(BuildContext b);
    IOutputHead CreateHead(BuildContext b, bool onGpu);
    ScratchSpec GpuScratch(ModelConfig c, int maxBatch, int context);  // replaces GpuBackend's per-family buffers (O2)
    ChatTemplateKind ChatTemplate { get; }  SamplingOptions DefaultSampling(bool thinking);
    bool SupportsPrefillStream { get; }     IRouterInput? CreateRouterInput(BuildContext b);  // A4
}
record WeightSpec(string Tensor, WeightForm Form, int Cols, int Rows);  // Form: Raw | F32Vector | WidenedF32
record LayerSpec(WeightSpec[] Attention, WeightSpec[] Ffn, ulong SessionBytes, int DecodeDispatches, ...);
```
  `ModelBuilder` then has one loop for CPU and GPU; `ModelInventory`, `GpuModel.CheckSupported` and the uploads all read the same `WeightSpec` list (A3).
- Do it in two steps so tests stay green: first the factory half (block/head/embedding creation, chat template, capabilities), which is a pure move; then the manifest half (A3).

**A2. Qwen4 reuses Qwen3.5 bodies through mode flags, differently per device. P1, M.**
- Where: GPU `bool qwen4` / `_qwen4` in `GpuDeltaNetBlock` (`GpuQwen35Blocks.cs:320,428,455-456`), `GpuMoeBlock` (`:58-60,121`), `GpuSharedExpertBlock` (`GpuQwen35Moe.cs:37,77,85-91`). CPU instead has separate `Forward(x, n, y)` entry points (`Cpu/Qwen4Blocks.cs:235,286,290`).
- Problem: on the GPU the contract is implicit: "the mixer left the input in `GpuBackend.Norm`, write `GpuBackend.Y`, do not touch `Hidden`", and `Run(hidden, ctx)` silently does something else when `_qwen4`. `GpuSharedExpertBlock.Run` also relies on `Gate` surviving `_moe.Run` and on `_moe.Run` overwriting `Norm` (`GpuQwen35Moe.cs:92`), and for qwen35moe both blocks upload and apply the same FFN norm (`GpuQwen35Moe.cs:40`, `GpuMoeBlock.cs:62`). A fused mixer (up + mix, MoE combine + HC combine) has to change these implicit buffers in five classes.
- Fix: split each GPU block into a body and a wrapper. Body: `void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBufferRange output, bool accumulate)`. Wrappers: `PreNormResidual(norm, body)` for Qwen3/3.5 and `HyperConnection(mixer, body)` for Qwen4. The `_qwen4` fields, `_output` selection and the duplicate norm go away; fused mixers become a second `HyperConnection` implementation.

**A3. Each GPU block states its weights four times. P1 (with A1), M.**
- Where: constructor uploads, `ArenaRequests`, `WeightBytes`, `MatrixNames` in `GpuQwen4Blocks.cs:29-84,128-144,315-329,504-511`, `GpuQwen35Blocks.cs:18-40,374-393,497`, `GpuQwen35Moe.cs:49-68`, `GpuMoeBlock.cs:88-101`, `GpuBlocks.cs:274-296`; consumers `ModelInventory.cs:135-177`, `GpuModel.cs:54-96`.
- Problem: the four must agree in order and size ("Upload order as GpuQwen4Blocks.AttentionArenaRequests", `GpuQwen4Blocks.cs:643`); a mismatch only shows as the load warning in `GpuModel.LoadWarnings`. Block constructors also hard-code `$"blk.{layer}."` and index `Linear.RecurrentLayers[layer]` / `Qwen4.CompressRatios[layer]`, which are sized to the trunk, so the MTP block (`blk.{n_layer}`, `nextn.*`) cannot be built from them.
- Fix: one `WeightSpec[]` per block (A1). Upload = iterate it; planner bytes = sum it; support check = test each entry. Blocks take a tensor prefix and a layer-kind value instead of deriving both from the layer index.

**A4. The expert warmer is tied to "FFN norm + router". P2, S-M.**
- Where: `Cpu/ExpertWarmer.cs:30-65`; `Gpu/GpuMoeShared.cs:37-43` (`!c.IsQwen4`).
- Problem: it loads `FfnNormName` per layer and sizes its buffers to `n_embd`; Qwen4's router input is a mixer over `hc x n_embd`. The review of Qwen3.5 already found one break here (hard-coded norm name).
- Fix: `IRouterInput { int Width; void Compute(float* residual, float* x); }` supplied by the architecture: RMSNorm for Qwen3/3.5, a (possibly cheaper, e.g. stream-mean) `CpuHcMixer` for Qwen4. The warmer keeps only predict + prefetch.

**A5. The planner's cost model counts Qwen3 kernels for every family. P2, S.**
- Where: `Runtime/Planning/PlacementSolver.CostModel.cs:15` (`AttentionKernels = 8, DenseFfnKernels = 5, ...`), used at `:146-180`.
- Problem: a Qwen4 layer adds two mixers of 6 dispatches and two combines; DeltaNet layers have their own count. The decode estimate drives `Auto` (GPU vs CPU for MoE), the DirectML 2% rule and the stream trade-off. Qwen3.5-35B is already estimated at 71 tok/s against 31-46 measured (design.md performance table), and a fused mixer would not move the estimate at all.
- Fix: `LayerSpec.DecodeDispatches` from the architecture (A1); the solver sums it.

**A6. `Transformer` is a closed embedding → layers → head pipeline. P2 (before MTP), S.**
- Where: `Model/Transformer.cs:8,77-143`.
- Problem: the MTP block's input is `eh_proj · [enorm(e); hnorm(h)_s]` with `h` the trunk's final residual (research/qwen4-llamacpp.md §1.8); `_hidden` is private and only logits leave. `ModelConfig.cs:70-71` drops the `nextn` layers and keeps no trace of them.
- Fix: keep `NextnLayers` in `ModelConfig`; let `ForwardInto` hand the final hidden rows to an optional `IHiddenSink` (device-agnostic through `HiddenState`), which the draft head implements. No behaviour change without a sink.

**A7. Chat template, tokenizer and sampling defaults dispatch on strings and an enum in parallel. P3, S.**
- Where: `ChatTemplate.cs:52-57` (arch string), `:66-83,112-124` (`kind` ifs in `Render`, `RenderTurn`, `Preamble`, `GenerationPrompt`); `BpeTokenizer.cs:102-103`; `OpenAiRequest.cs:68-91,97`; `CliOptions.cs:25,112-114`; `Sampler.cs:30-34`.
- Problem: `Qwen3Thinking` / `Qwen3NoThinking` are the defaults for every family; `reasoning_effort` exists in the server but the CLI has no flag (and `--no-think` is described as Qwen3's).
- Fix: `IChatTemplate` with three implementations chosen by the architecture; `DefaultSampling` on the architecture; `--reasoning-effort` in `CliOptions`.

## 2. CPU/GPU and Qwen3.5/Qwen4 duplication

**D1. Gated attention exists four times. P1 (before sparse-attention work), M.**
- Where: `Cpu/Qwen35Blocks.cs:20-135` (`CpuGatedAttnBlock`) vs `Cpu/Qwen4Qsa.cs:64-206` (`CpuQsaAttention`): the constructor checks, the `[q | gate]` split + QK norm + RoPE loop (`Qwen35Blocks.cs:86-110` = `Qwen4Qsa.cs:155-178`) and the gate multiply are copied. GPU: `GpuQwen35Blocks.cs:468-537` (`GpuGatedAttnBlock`) vs `GpuQwen4Blocks.cs:259-398` (`GpuQsaAttention`).
- Fix: one gated-attention body per device (A2's body interface) with an optional key selector: `null` = dense, QSA = indexer. Qwen3.5 wraps it with the pre-norm, Qwen4 with the mixer.

**D2. Output heads are copied. P2, S.**
- Where: `GpuBlocks.cs:246-364` (`GpuOutputHead`) vs `GpuQwen4Blocks.cs:748-827` (`GpuQwen4Head`): the row-run loop, readback, stride handling, and `MaxRowsPerPass = 32` (`GpuBlocks.cs:248`, `GpuQwen4Blocks.cs:750`, and as a literal in `ModelInventory.cs:115,202`). CPU: `CpuOutputHead` vs `CpuQwen4Head` (`Cpu/Qwen4Blocks.cs:346-401`).
- Fix: one head per device taking a "normalize rows" delegate (RMSNorm or head mixer); one `HeadRowsPerPass` constant.

**D3. PLE host code is duplicated and uses different thread pools. P2, S.**
- Where: `Cpu/Qwen4Ple.cs:37-63,147-176` vs `Gpu/GpuQwen4Blocks.cs:423-450,536-591`: table validation, scale lookup, previous-token decoding, the gather loop. The GPU copy uses `Parallel.For` (`:580`) and allocates `int[n * heads]` per call (`:544`); the CPU copy uses the engine pool.
- Fix: `PleTable` (validate, hash, gather into a destination pointer) shared by both; gather on `CpuBackend.Pool`.

**D4. Shared constants are reached across devices through statics. P2, S.**
- Where: `GpuQwen4Blocks.cs:357` reads `CpuQsaAttention.ForceDense` and `CpuQsaAttention.SparseFrom` (`Cpu/Qwen4Qsa.cs:62,106`); `GpuBackend.cs:96` reads `CpuAttention.RoundQueryToF16`; `n < 64` for Q rounding is a literal at `GpuBlocks.cs:167`, `GpuQwen35Blocks.cs:526`, `GpuQwen4Blocks.cs:364`, `Qwen4Qsa.cs:263`.
- Fix: `Qwen4Config.SparseFrom` (the documented "2050/2051" is this derived value, not a literal); `AttentionNumerics.RoundQueryBelow = 64` in `Model/`; `ForceDense` becomes an instance option (see T4).

**D5. HC mixer math is stated per device with no shared reference. P2, S (part of T3).**
- Where: `Cpu/Qwen4Blocks.cs:78-167` (scalar `MathF.Exp` loops), `GpuQwen4Blocks.cs:148-195` + `hc_lo/hc_mix/hc_combine.hlsl`. Merged vs split `down_inject` handling is repeated in both constructors and in `GpuHcMixer.ArenaRequests`.
- Not worth unifying (the first assessment's rule: device kernels stay separate), but a fused GPU mixer needs the CPU mixer callable as a reference from a model-free test. Today `CpuHcMixer` is `internal` and needs a `GgufFile`.

**D6. `GpuMoeBlock.RunReadBack` / `RunDecodeMapped` still share a copied miss tail. P3, S.**
- Where: `GpuMoeBlock.cs:262-374` and `:380-475` (the "CPU computes misses into Extra" part, `:362-363` = `:467-468`). Carried over from refactor-review.md; unchanged.

## 3. Recurrent state and checkpoints

**R1. Decode steps cannot be rolled back cheaply. P1 for MTP, M.**
- Where: `Cpu/DeltaNetState.cs:64-139`, `Gpu/GpuQwen35Blocks.cs:187-270`, `Model/Blocks.cs:97-104` (`Checkpoint => !Decode`), `Runtime/Session.cs:74-82` (`RecurrentCheckpointTail`).
- Problem: recurrent layers snapshot only after prompt batches; the 4 slots are an LRU of prompt positions. Rejecting drafted tokens means `KvCache.Truncate` to the last prompt checkpoint and re-running every generated token since. llama.cpp has `rs_replay` for exactly this.
- Fix: a speculation slot separate from the 4 prompt checkpoints: `IKvLayer.Mark()` / `Rollback()` (default no-op for KV layers), driven by `KvCache`. GPU cost is one buffer copy per recurrent layer and draft round; the plan counts state x 6 instead of x 5.

**R2. Token ids are kept in three places with three lifetimes. P1, M.**
- Where: `Session._tokens` (`Session.cs:61`); CPU PLE stores the last `ngram - 1` ids as ints punned into the float tail of `DeltaNetStateLayer.Extra` (`Qwen4Ple.cs:88,145`); GPU PLE stores them in `GpuDeltaNetStateLayer.Host` with a clone per checkpoint (`GpuQwen35Blocks.cs:68,217,255`), written at record time (`GpuQwen4Blocks.cs:600-605`) before the GPU work runs.
- Problem: three copies restored by three mechanisms (session truncate, CPU checkpoint memcpy, GPU `Host` clone + `OnWorkDiscarded`). The CPU `StateFloats` includes the ids (`Qwen4Ple.cs:88`), the GPU one does not (`GpuQwen4Blocks.cs:521`), and `GpuQwen4Blocks.PleStateFloats` (`:61`) is a third formula. A speculative path adds a fourth lifetime.
- Fix: `KvCache` owns the token log (`int[capacity]`, truncated with `Length`); `BlockContext` exposes `History` (the ids before `Pos0`). PLE reads its predecessors from it and keeps only the conv history as state. `Host`, the punned ints and the per-checkpoint clones disappear; `Session._tokens` becomes a view.

**R3. Checkpoint bookkeeping is written twice. P2, S.**
- Where: `DeltaNetState.cs:74-150` and `GpuQwen35Blocks.cs:198-286`: `Checkpoint`, `RestorableLength`, `Truncate`, `Clear` are the same list logic with a different copy primitive. The CPU allocates snapshots lazily (`Bytes` grows), the GPU up front.
- Fix: `CheckpointRing<TBuffer>` in `Model/` (positions, replace-same, evict-oldest, restorable length); the two layers supply copy and zero. R1's speculation slot goes into it once.

**R4. "Extra state" is an untyped tail of the DeltaNet layer. P2, S.**
- Where: `DeltaNetStateLayer(capacity, config, extraFloats)` (`DeltaNetState.cs:40`), `GpuDeltaNetStateLayer(..., extraFloats, hostInts)` (`GpuQwen35Blocks.cs:99`); callers cast `ctx.Kv[Layer]` (`Cpu/Qwen4Blocks.cs:221`, `GpuQwen4Blocks.cs:678`).
- Problem: PLE state exists only because the PLE layer happens to be recurrent (enforced at `Qwen4Blocks.cs:201`, `GpuQwen4Blocks.cs:639`). After R2 only the conv history is left.
- Fix: name it (`RecurrentStateLayout { Conv, Delta, Aux }`) or give PLE its own `IKvLayer` composed into the layer's entry; decide after R2.

**R5. Disposal is asymmetric in the Qwen4 attention blocks. P3, S.**
- Where: `Cpu/Qwen4Blocks.cs:244` disposes `_deltaNet` only; `GpuQwen4Blocks.cs:700` disposes `_ple` only, not `_deltaNet` (`GpuDeltaNetBlock.Dispose` exists at `GpuQwen35Blocks.cs:459`).
- No leak found today (weights live in the arena), but the next buffer added to `GpuDeltaNetBlock` leaks. Dispose every owned part.

**R6. QSA scratch is sized by the largest session and grows at session creation. P3, S.**
- Where: `GpuBackend.cs:233-251` (`EnsureQsaScratch`), called from `GpuQsaAttention.CreateKvLayer` (`GpuQwen4Blocks.cs:331-340`); planned by `QsaScratchBytes` (`GpuBackend.cs:220-230`).
- Stale pooled keys after a truncation are documented and rebuilt, on both devices. No test truncates past the sparse threshold (T5).

## 4. Oversized files and long methods

Largest source files (lines): `ExpertStore.cs` 839, `GpuQwen4Blocks.cs` 827, `Calibration.cs` 811, `GpuKernels.cs` 741 (+ partials 289/167/121), `GpuMoeBlock.cs` 706, `DirectLlmServer.cs` 681, `ExpertFileReader.cs` 676, `VecDot.cs` 669, `PlacementSolver.cs` 631 (+213), `DmlAttention.cs` 613, `CpuMoe.cs` 601, `GpuLayerStream.cs` 585, `GpuQwen35Blocks.cs` 537, `GpuBackend.cs` 536, `ModelBuilder.cs` 482, `Session.cs` 445. `Transformer.cs` (194), `ChatTemplate.cs` (305) and `Session.cs` are not a problem.

**O1. `PlacementSolver.Solve` is one 304-line method. P2, M.** `PlacementSolver.cs:327-630`. Expert mode, slot count, stream reservation, DML reservation and notes are interleaved through locals. Split into steps over a mutable `PlanDraft` (`FitLayers`, `ChooseExpertMode`, `ReserveStream`, `ReserveDml`, `BuildPlan`); `dllm plan` output must stay byte-identical. Not urgent for Qwen4 (the solver itself is family-neutral, which is good), but each new reservation (speculation slots, MTP block weights and KV) lands here.

**O2. `GpuBackend` is a bag of per-family scratch buffers with a hand-mirrored size formula. P1 (with A1), M.** `GpuBackend.cs:45-88` (24 public buffers: 9 common, 5 hybrid, 5 HC, 5 QSA), allocated in `:127-170`, and summed again by hand in `ScratchBytes` (`:186-210`). Blocks borrow each other's buffers by name (`GpuQsaAttention` uses the hybrid `Qkvz` at `GpuQwen4Blocks.cs:358`; `GpuPle` uses `HcXn`, `HcGate`, `Y` at `:593-596`). Fix: a `ScratchPool` built from the architecture's `ScratchSpec` (name, floats per token); `ScratchBytes` is the sum of the same list, so plan and allocation cannot diverge.

**O3. `GpuQwen4Blocks.cs` holds eight types. P2, S.** Split one type per file (`GpuHcMixer`, `GpuQsaKvLayer`, `GpuQsaAttention`, `GpuPle`, `GpuQwen4AttnBlock`, `GpuQwen4FfnBlock`, `GpuQwen4Head`), same for `GpuQwen35Blocks.cs` (state layer, DeltaNet, gated attention) and `Cpu/Qwen4Blocks.cs`. Pure moves; do it before A2/D1 so their diffs are readable.

**O4. `ModelBuilder.CreateGpu` (181 lines, `:156-336`) and three CPU builders. P1, covered by A1.**

**O5. Long numeric methods. P3.** `CpuDeltaNetBlock.Forward` 123 (`Qwen35Blocks.cs:232`), `CpuPle.Apply` 122 (`Qwen4Ple.cs:131`), `RunSparse` 113 (`Qwen4Qsa.cs:254`), `GpuMoeBlock.RunReadBack` 113. Leave unless touched; `RunSparse` will be rewritten by the sparse-attention work.

**O6. `ExpertStore.cs` 839 and `Calibration.cs` 811. P3.** Unchanged since the last round; no upcoming work touches them.

## 5. Config and options

**C1. Forwarding properties are duplicated on `EngineOptions` and `PlanOptions`. P3, S.** `Runtime/Engine.cs:70-128` (14 properties) and `Runtime/Planning/PlanOptions.cs:40-75` (10). Every new placement option is added in three records plus `CliOptions`. Keep `Placement` as the only path in new code; mark the forwarders obsolete or generate them.

**C2. Behaviour switches are process-wide mutable statics. P2, S-M.** `CpuAttention.RoundQueryToF16` (`:44`), `CpuAttention.GroupedDecode` (`:96`), `CpuMatMul.FusedDecode` (`:126`), `CpuMoe.UseDecodePath` (`:22`), `CpuBackend.IdlePrefetch` (`:43`), `CpuQsaAttention.ForceDense` (`Qwen4Qsa.cs:62`), `VecDot.UseAvx2` (`:14`), `GpuBackend.DecodeLayersPerSubmit` (`:91`), `HardwareCalibration.Directory` (`Calibration.cs:29`). Two engines in one process share them, and tests flip them while other test classes run (T4). Fix: a `CpuTuning` / `GpuTuning` record on the backend instance, defaulted from `EnvKnobs`; statics that only gate ISA (`UseAvx2`) can stay.

**C3. Magic numbers that the next steps will touch. P2, S.**

| Value | Where | Note |
|---|---|---|
| QSA dense limit "2050/2051" | derived: `Qwen4Qsa.cs:106`; literal only in docs and test comments | move to `Qwen4Config.SparseFrom` (D4) |
| Q rounding `n < 64` | 4 sites (D4) | one constant |
| Submit per layer at `nTokens >= 16` | `GpuBackend.cs:387`; EnvKnobs text `:13,39` | name it; MTP draft batches of 2-8 tokens fall under it |
| Head rows per pass 32 | `GpuBlocks.cs:248`, `GpuQwen4Blocks.cs:750`, `ModelInventory.cs:115,202` | one constant (D2) |
| `AttentionSlots = max(65536, batch x heads)` | `GpuBackend.cs:139,190` | computed twice |
| Checkpoints 4, checkpoint tail 4 | `DeltaNetState.cs:18`, `Session.cs:147` | fine; R1 adds the speculation slot |
| Expert page 1 GiB, 16 pages | `GpuMoeOptions.cs:63`, `expert_pages.hlsl` | fine, documented |
| `GemmMinTokens = 8`, `ScanMinTokens = 32` | `GpuMoeOptions.cs:46,50` | decide which path a draft batch takes before MTP |
| Kernel counts per layer | `PlacementSolver.CostModel.cs:15` | A5 |
| GPU shape limits (indexer dim 32-512 pow2, heads <= 8, PLE history <= 64) | `GpuQwen4Blocks.cs:305-306,494-495` and again in `GpuKernels.Qwen4.cs:82-85` | state once next to the kernel |

**C4. The env-knob table exists three times. P3, S.** XML summary (`EnvKnobs.cs:11-27`), `EnvKnobs.All` (`:35-54`), `docs/reference.md`. Generate the doc table from `All` (a test that diffs them is enough) and drop the XML copy.

**C5. `ModelConfig.FromGguf` is re-parsed per consumer. P3, S.** `Engine.cs:226`, `ModelInventory.cs:123`, `ModelBuilder.cs:128`, `Engine.Plan`. Harmless now; with A1 pass the resolved `(config, architecture)` pair down instead.

## 6. Tests

Sizes: `StorageTests.cs` 1100, `ServerTests.cs` 713, `PlannerTests.cs` 703, `QuantTests.cs` 689, `Qwen35Tests.cs` 664, `RuntimeTests.cs` 560. No test was run for this review.

**T1. The Qwen4 fast tests depend on models that are not in the repo. P1, S.** `TestSupport/TestModels.cs:33-49`: `tiny-qwen4-moe-x64.gguf`, `tiny-qwen4-wide*.gguf` (31-476 MB) come from `Data/gen_qwen4_tiny.py` and `gen_qwen4_wide.py` (need numpy and llama.cpp's gguf-py with qwen4exp; no requirements file, only header comments). When missing, every Qwen4 test skips: a fresh clone has zero Qwen4 coverage and reports success. The parity reference cache key (`ParityTests.cs:33`) has no model fingerprint, so a regenerated model reuses stale references. Fix: one `tools/gen-test-models.ps1` + a docs section; add size + mtime to the cache key; a non-skipping test that fails when `DLLM_REQUIRE_TEST_MODELS=1` and a model is absent. The two scripts share the KV copy, the no-PLE filter and the write sequence (`gen_qwen4_tiny.py:20-46`, `gen_qwen4_wide.py:133-178`): extract once. There is no tiny qwen35/qwen35moe model (qwen35moe is only testable with the 22 GB 35B): add `gen_qwen35_tiny.py` (M).

**T2. Heavy tests are not marked Slow. P1, S-M.** `Qwen4Tests.cs:216-254` and `Qwen4GpuTests.cs:101-120,160-174` call `EvalAll` on 2560 tokens twice: two `[2560 x vocab]` float arrays (about 2.5 GB each at the tiny models' 248K vocabulary), plus slices, plus `MaxDiff` recomputed in assert messages. Tests that load 30B/35B without `Slow`: `StorageTests.cs:1061`, `GpuMoeTests.cs:30,92`, `GpuMoeRobustnessTests.cs:39` (8 tests), 11 in `StorageTests`. Fix: compare streaming (keep the last N rows), mark `Slow`, and make these the tests the sparse-attention work runs on demand.

**T3. Qwen4 kernels have no unit tests. P1 (before fused mixers / sparse attention), M-L.** Only `QsaSelect` is pinned (`Qwen4GpuKernelTests.cs:94,117`); the class comment (`:6-9`) says HcLo/HcMix/HcCombine, QsaStore/Pool/Query/Score, SparseAttention, PleGate and PleConv are covered end to end only, i.e. by the unshipped models of T1. Qwen3.5 has the pattern to copy (`Qwen35GpuKernelTests.cs`, `DeltaNetKernelTests` in `Qwen35Tests.cs:12`): random inputs against a double-precision reference. Needs D5 (a mixer reference callable without a GGUF).

**T4. Process statics flipped under parallel test classes. P1, S.** `Qwen4Tests.cs:242` sets `CpuQsaAttention.ForceDense` while `Qwen4GpuTests` (another collection) reads it at `GpuQwen4Blocks.cs:357`; same pattern at `CpuDecodeTests.cs:115`, `MoeRoutingTests.cs:245`, `CalibrationTests.cs:17`. Flaky by construction. Fix with C2, or put the affected classes in one collection now.

**T5. Rewind and cancel coverage stops at Qwen3.5. P2, M.** `Qwen35SessionTests` (`Qwen35Tests.cs:477-650`: cancel in prefill, cancel in decode, single-token chunks, exact reuse) is an abstract base run on both backends; Qwen4 has only `SyncResumesFromACheckpoint` at 300 tokens asserting `reused` in a range (`Qwen4Tests.cs:258`, `Qwen4GpuTests.cs:178`). Missing: truncate across the sparse threshold (stale pools), decode steps in the sparse range, PLE history after rewind, device loss, expert cache / warmer on the wide model. Fix: make the base class model-parametric and run it for Qwen4. This is the safety net for R1-R3.

**T6. Parity scaffolding. P2, S.** `ParityTests.Run` (`ParityTests.cs:55`) is shared, but the Top1/MedianKl/MeanKl assertion triple is repeated 15 times with per-site thresholds (`ParityTests.cs:79-189`, `Qwen35Tests.cs:466`, `GpuMoeTests.cs:214`, `Qwen4Tests.cs:197-301`, `Qwen4GpuTests.cs:141-280`): a `ParityBounds` table (model x backend). CPU-vs-GPU comparison is written three ways (`Qwen4GpuTests.cs:46-68`, `PrefillStreamTests.cs:68-81`, `MaxDiff` in three files) and duplicates `LogitsParity.cs:76`: add `LogitsParity.Compare(a, b, vocab)`.

**T7. Helper copies since the last round. P3, S.** `MaxDiff` x3, `MaxAbs` x2, GPU kernel `Buffer<T>` x4 (`GpuKernelTests.cs:14`, `Qwen35GpuKernelTests.cs:15`, `Qwen4GpuKernelTests.cs:14`, `GpuDeviceTests.cs:17`), lazy "engine or skip" fixtures x5, the `TokenizerMatchesLlamaTokenize` loop x3, `Qwen4Tests` / `Qwen4GpuTests` duplicating `LongCorpus` and three tests. Category slips: `Qwen4Tests.cs:277-289` creates a GPU device outside the `gpu` collection; `ServerTests.cs:576-597` (device loss) has no `Gpu` trait.

## 7. Docs vs code

**X1. design.md module map and kernel table lag the code. P2, S.**
- Module map (`design.md:34-62`): no `Cpu/DeltaNet*.cs`, `Cpu/Qwen35*.cs`, `Cpu/Qwen4*.cs`, `Gpu/GpuQwen35*.cs`, `Gpu/GpuQwen4Blocks.cs`, `GpuKernels.Qwen35/Qwen4.cs`, `Model/Qwen35Config.cs`, `Model/Qwen4Config.cs`, `GpuMoeOptions`; they appear only in the family sections further down.
- Kernel table (`design.md:172-191`): missing `gdn_conv`, `gdn_prep`, `gdn_recurrent`, `gdn_norm_gate`, `gated_qk_norm_rope`, `shexp_scale`, `sigmoid_gate`; the matvec row lists F32/F16/Q8_0/Q4_K/Q6_K although `matvec_q5_k.hlsl` / `mv_q5_k.hlsl` exist.
- Stale statements: "Hidden state. It is fp32 `[n_tokens x n_embd]`" (`:76`; it is `HiddenWidth`, and `HiddenState.NEmbd` now means width: `Blocks.cs:40`, used as such at `Cpu/Qwen4Blocks.cs:369`); "ChatTemplate renders ChatML" with Qwen3 presets only (`:234-235`); test model list (`:314`) omits Qwen3.5-9B/35B, Qwen4-35B and the tiny Qwen4 models; the test layers (`:327-333`) omit `Qwen35*Tests`, `Qwen4*Tests`, `CpuDecodeTests`, `LongContextTests`; the server endpoint line (`:291`) omits `reasoning_effort`; `:230` lists sessions among the options the CLI reads, but `PlacementOptions.Sessions` and `DmlAttentionMinKeys` have no flag.
- Stale XML docs: `Engine.cs:159` ("Qwen3 or Qwen3.5"), `ChatTemplate.cs:42` ("as Qwen3 and Qwen3.5 render it"), `Transformer.cs:3-5` ("hidden state between blocks is fp32 host memory"), `Blocks.cs:17,21` (`[n_tokens x n_embd]`), `KvCache.cs:56` ("Qwen3.5's Gated DeltaNet" only), and "Qwen3 MoE" summaries on code all families share (`CpuMoe.cs:479`, `GpuMoeBlock.cs:8`, `Model/Moe.cs:5`).
- `docs/reference.md`: defaults all match `CliOptions.cs`. Undocumented: `--show-top` (`Program.cs:112`), `--n-predict`, the `-s` alias; `tools/CpuBench` is missing from the layout (`:159-160`); `DLLM_LLAMA_BIN`'s default text differs from `EnvKnobs.cs:53`. `reference.md:77` says the Qwen3 sampling presets apply to every family "for now" (A7). The 17 env knobs match in all three copies (C4); only `tools/GpuBench` reads undocumented `BENCH_*` variables directly (`Program.cs:14,69,76,98,522`).

**X2. design.md's "Known limits" is the only place the next steps are written down. P3, S.** After A1 add a short "Adding an architecture" section (the interface, the manifest, the tests a family must bring); it replaces three family-specific prose sections as the entry point.

## 8. Dead code, test hooks, API surface

**S1. Test- and bench-only code ships in the library. P3, S.** `Cpu/DeltaNetReference.cs` (152 lines) is referenced only by `Qwen35Tests.cs` and `Qwen35GpuKernelTests.cs`; `Gpu/Dml/DmlGemm.cs` (198) and `DmlLinear.cs` (222) only by `tools/GpuBench` and `tools/GpuSpike` (documented as bench-only). Move the reference to the test project (it becomes the home of T3's references); leave the DML pair, or move it to `tools/` when DML is next touched. All 49 shaders are referenced. Public members with no reference anywhere: `CpuOps.RmsNormRows` (`CpuOps.cs:35`), `ExpertSlotLru.KeyOf` (`:83`), `GpuDevice.Transition` (`GpuDevice.Resources.cs:257`), `GpuDevice.Native` / `CommandList` (`GpuDevice.cs:56,60`), `MoePlan.PairExpert` (`Moe.cs:104`), `ModelInventory.HeadGpuBytes` / `ActiveBytes` (`:200,212`; the former is the third copy of the head-rows formula), `ExpertStore.IsAcquired` (`:779`), `BpeTokenizer.TokenText` / `TypeOf` (`:200,202`), `GgufFile.TensorSpan` / `Has` / `GetInt64` (`:253,264,274`). Delete them, or keep the ones meant as API once S3 decides what the API is.

**S0. No TODO/FIXME/HACK, no `#pragma warning disable`, no `NoWarn`, no `SuppressMessage` anywhere. P3, S.** The gap is the other way: `Directory.Build.props:5-6` sets `Nullable` and `AllowUnsafeBlocks` only; there is no `TreatWarningsAsErrors`, analysis level or `.editorconfig`, and `<Nullable>` is repeated in 7 project files. "0 warnings" is a review habit, not a gate. Add `TreatWarningsAsErrors` in the props file.

**S2. Test hooks in production paths. P3.** `ModelBuilder.FailStreamForTest` (`:339`, AsyncLocal), `Engine.FailGpuBuildForTest` (`Engine.cs:379`), `Engine.SimulateDeviceLoss` (`:385`), `GpuDevice.SimulateDeviceLoss` (`GpuDevice.cs:276`), and `Transformer.Trace` used by tests as a cancel/inject hook (`Qwen35Tests.cs:559,596`, `RuntimeTests.cs:470`, `PrefillStreamTests.cs:168`). Acceptable; keep them `internal`. The statics of C2 are the ones to remove.

**S3. The public surface is the whole engine. P2, M (after A1/A2).** 175 public top-level types against 4 internal (Cpu 35/2, Gpu 51/0, Gpu/Dml 7/0, Model 24/0, Storage 10/0, Runtime 24/1, Planning 7/0, Gguf 6, Quant 3, Tokenizer 8/1). The CLI and server reference 43 of them; 34 are referenced by nothing outside the library, tests and tools included (e.g. `CpuQwen4AttnBlock`, `GpuHcMixer`, `GpuPle`, `GpuQsaAttention`, `GpuDeltaNetBlock`, `ExpertWarmer`, `Transformer`'s seam interfaces). Every block, kernel wrapper, backend and state layer is `public` (`GpuHcMixer`, `GpuQsaAttention`, `GpuPle`, `GpuDeltaNetStateLayer`, `CpuQsaAttention`, `CpuPle`, `GpuBackend` with 24 public buffers, `GpuKernels`), while `CpuHcMixer` is `internal`: there is no rule. Each refactor above changes public signatures. The CLI and server need `Engine`, `EngineOptions`, `PlacementOptions`, `Session`, sampling and chat types, `PlanReport`, the tokenizer, `LogitsParity`, `EnvKnobs`. Fix: make `Cpu/`, `Gpu/`, `Storage/` and block-level `Model/` types `internal` (the two test projects have `InternalsVisibleTo`, `DirectLLM.csproj:19-20`; the three tools do not and need it first). The CLI also reaches into internals that need a facade: `CpuProfiler` (`Program.cs:166-188`), `CpuThreadPool.DefaultThreads` and `new GpuDevice` for calibrate (`:281,340-346`), then turn on a public-API baseline file. Do this after the seams move, not before.

## Not worth doing now

- Unifying CPU and GPU kernels or the HLSL root-constant conventions: separate by design, and tuned.
- `PlacementSolver` rules, hit-rate curves, storage tiers: family-neutral and fitted to measurements; only split `Solve` (O1).
- `Session`, `Transformer`, `ChatTemplate` sizes: fine.
- `GpuKernels` partial layout per family: works; only the shape-limit duplication (C3).
- CPU mixer / PLE speed (scalar `exp`): performance work, not debt.

## Recommended plan

Each item is one branch for one agent, tests green at the end. "Files" is what it owns; items in the same wave touch disjoint files and can run in parallel.

**Wave 0: safety net (parallel)**
1. **Test models and gating** (T1, T2, T4-collection, T7 category slips). Files: `tests/**/TestSupport`, `tests/**/Data`, `tools/gen-test-models.ps1`, `Qwen4Tests.cs`, `Qwen4GpuTests.cs`, docs testing section. S-M.
2. **Qwen4 kernel unit tests** (T3) with double references for HC, QSA and PLE kernels. Files: `Qwen4GpuKernelTests.cs`, new reference file in tests. Needs nothing from src except `InternalsVisibleTo`. M.
3. **One type per file** (O3): split `GpuQwen4Blocks.cs`, `GpuQwen35Blocks.cs`, `Cpu/Qwen4Blocks.cs`. Pure moves. Files: those three (no overlap with 1-2). S.

**Wave 1: the architecture seam (serial; all touch `ModelBuilder`/blocks)**
4. **Architecture factory** (A1 step 1, O4, A7 template/sampling selection, the Qwen4 CPU arena divergence). Files: new `Runtime/Architectures/*`, `ModelBuilder.cs`, `ModelConfig.cs`, `Engine.cs`, `ChatTemplate.cs`. Gate: `dllm plan` diff empty on 0.6B/8B/30B/35B/Qwen4; parity tests. M.
5. **Body/wrapper split on the GPU** (A2, D1 GPU half, D2 GPU half). Files: `Gpu/Gpu*Block*.cs`, `GpuQwen35Moe.cs`. Gate: Qwen3.5/Qwen4 GPU tests, wave-0 kernel tests, tok/s within noise. M.
6. **Weight manifest and scratch pool** (A3, O2, A5, C3 constants). Files: `ModelInventory.cs`, `GpuModel.cs`, `GpuBackend.cs`, block constructors, `PlacementSolver.CostModel.cs`. Gate: arena reserved == planned on every model; plan diff limited to estimated tok/s of hybrid/Qwen4. M-L.

**Wave 2: state (parallel with each other after 4; 7 and 8 touch different files than 9)**
7. **Token log in `KvCache`** (R2, R4, D3). Files: `Model/KvCache.cs`, `Blocks.cs`, `Session.cs`, `Qwen4Ple.cs`, `GpuPle`, both state layers' `Extra`/`Host`. Gate: T5 rewind tests on Qwen4, both devices. M.
8. **`CheckpointRing` + speculation slot** (R3, R1, R5). Files: `DeltaNetState.cs`, `GpuDeltaNetStateLayer`, `IKvLayer`, planner state multiplier. Run after 7 (same state-layer files). M.
9. **CPU gated-attention body and shared numerics constants** (D1 CPU half, D2 CPU half, D4, C2). Files: `Cpu/Qwen35Blocks.cs`, `Cpu/Qwen4Qsa.cs`, `CpuAttention.cs`, `CpuBackend.cs`. Parallel with 7-8. M.
10. **Session test base for Qwen4** (T5, T6). Files: `Qwen35Tests.cs`, Qwen4 test files, `LogitsParity.cs`. Parallel with 9; should land before 7-8 merge. M.

**Wave 3: enablers (parallel)**
11. **Router-input seam for the warmer** (A4). Files: `ExpertWarmer.cs`, `GpuMoeShared.cs`, architecture classes. S-M. Then the Qwen4 warmer is feature work.
12. **`Transformer` hidden sink + `NextnLayers` in config** (A6). Files: `Transformer.cs`, `ModelConfig.cs`. S. With 8 this is everything MTP needs from the core.
13. **Docs** (X1, X2, C4). Files: `docs/design.md`, `docs/reference.md`, XML comments. S. Last, after 4-6.

**Opportunistic:** O1 (`Solve` steps), S3 (internal surface, after wave 1), C1, C5, D6, S1.

Order rationale: wave 0 makes the Qwen4 paths testable without 37 GB models; items 4-6 remove the branch sites that every later change would otherwise edit; 7-8 are the MTP prerequisites; fused mixers and faster sparse attention can start after item 5 (they only need the body/wrapper split and the kernel tests).
