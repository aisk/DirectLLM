# Agent-grade context

A design, built except the quantized KV cache: phase 1 (honest injection, section 5.5), phase 2 (the goal, 3.7) and phase 3 (the app, 7.6); phase 0 measured the KV cache (4.9) and [decisions.md](decisions.md#kv-cache-as-int8-measured-not-built-yet) records why phase 4 is not built; 8.1 has the numbers as built. Task 0.3 is half done (5.6): the field semantics of Codex, Crush and opencode are settled; where Claude Code compacts is not measured yet. `--context auto` picks the context that keeps decode fast. A code agent needs the opposite trade: its first request is 7K to 20K tokens, and a context too small for the work is useless at any speed, while a slower reply is acceptable. This note adds a context goal for agents (`--context auto:64K`), says what the planner gives up to reach it and where it stops, adds a quantized KV cache as the cheapest lever, and makes what an agent is told equal to what the server accepts. Section 10 is the task list; section 11 lists what the user has to decide.

Numbers marked *plan* are `dllm plan` output of master e7a4fc4 on the development machine (RX 6800 16 GB, 13.6-13.9 GiB usable that day, 32 GB RAM, 2026-12-13); `--vram-limit` stands in for smaller cards. Numbers marked *derived* are computed from those and are hypotheses until measured.

## 1. The problem

What agents send (first request, Qwen3.5 tokenizer, [design-app.md](design-app.md#12-what-agents-need-from-the-server)): Claude Code 20.5K tokens, Crush 17.2K, Codex 9.1K, opencode 6.8K. What `--context auto` gives on a 16 GB card: Qwen3-0.6B, Llama-3.2-1B and Granite-4.2-3B 4096, Qwen3-8B 8192, Qwen3-30B-A3B 16384, Qwen3.5-9B 32768. Four of the six cannot hold Claude Code's own prompt.

The rule ([decisions.md](decisions.md#context-size-from-the-decode-estimate)) refuses a context whose *full* decode estimate is under 75% of the 4096 plan's. That protects the last tokens of a long conversation from being slow by forbidding the long conversation. For Qwen3-8B the whole trained context fits beside the weights (*plan*):

| Qwen3-8B Q4_K_M, 16 GB | Layers | KV full | Decode empty / half / full |
|---|---|---|---|
| `auto` (8192) | 36/36 | 1152 MiB | 76.1 / 68.4 / 62.0 |
| `-c 32K` | 36/36 | 4608 MiB | 76.1 / 52.4 / 39.9 |
| `-c 40960` (trained) | 36/36 | 5760 MiB | 76.1 / 48.6 / 35.7 |

The empty estimate is the same in all three rows: KV grows on demand, so a short chat costs nothing extra. The app papers over the gap with a warning below 32K and a **Use 64K** button; the engine has no way to say "for agents".

### 1.1 Found while reading the code

| | Where | What happens |
|---|---|---|
| F1 | `AgentsViewModel.Endpoint`: `_dashboard.Context ?? AgentCatalog.SuggestedContext` | The dashboard plans an unloaded model asynchronously (`PlanContextAsync`). Until that returns, or when it fails, Launch and Apply write 65536 whatever the model will load with |
| F2 | `ServerDashboardViewModel.Refresh` | The plan of an unloaded model is taken once per model path. `auto` depends on the VRAM free at that moment; the load plans again and can choose another rung. The agent keeps the first number |
| F3 | `UseLargerContextAsync`: `Context = AgentCatalog.SuggestedContext` | After **Use 64K** the page shows 65536 until the re-plan or load corrects it. Qwen3 clamps to its trained 40,960, so a Launch in between tells the agent 65536 for a 40,960 server |
| F4 | Launch | The context travels in the launched process's environment. The card's "out of date" covers applied configuration files only; an agent launched before a reload keeps the old number with no hint |
| F5 | `ChatTurnBuilder.ApplyKnobs` (fixed by task 1.3, 5.5) | A prompt of up to context - 1 tokens is accepted and the reply is cut to what is left. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is the whole context, so nothing is reserved for the reply or for Claude Code's compaction request, which is the conversation plus an instruction (phase 0, S4: "the compaction itself then overflowed") |

## 2. Two kinds of cost

A larger context costs in two ways, and the rule should treat them differently.

- **Paid as it fills.** Decode attention reads every cached key, and on MoE models the growing KV takes expert-cache pages back. A short conversation pays nothing. The alternative at the same length is not a faster reply but an error.
- **Paid up front.** When the full context's KV does not fit beside the plan, the solver gives up something for every token from the first: the output head, GPU layers, the expert mode, DirectML attention's reservation. These are cliffs, not slopes (*plan*, Qwen3-8B):

| `--vram-limit` | Context | Layers, head | Decode empty / half / full |
|---|---|---|---|
| 8G | `auto` (8192) | 36/36, GPU | 76.1 / 68.4 / 62.0 |
| 8G | 32K | 33/36, CPU | 27.3 / 20.8 / 16.8 |
| 6G | `auto` (8192) | 36/36, GPU | 76.1 / 68.4 / 62.0 |
| 6G | 32K | 24/36, CPU | 15.5 / 10.9 / 8.4 |

The first lost layer takes the head with it (the head runs on the GPU only when every layer does): 0.48 GiB read at the CPU's 34 GB/s is 14 ms a token. Each CPU layer then reads its weights and its KV at that bandwidth, and prefills at about 1 ms per prompt token unless the prefill stream covers it (Qwen3 dense only).

So the goal for agents takes every fill-time cost up to the target without asking, and takes up-front costs only to reach a minimum, cheapest first, down to a speed below which it stops.

## 3. The goal: `--context auto:N`

### 3.1 Spelling and defaults

`--context` gains one form: `auto:N` ("auto, aiming at N tokens"), e.g. `auto:64K`. `ContextSize.AutoTarget(int)`; `auto`, `max` and `N` keep their meaning. It is a goal in the sense of [decisions.md](decisions.md#load-options-are-goals-and-limits): the user names what is needed, the planner picks the mechanisms, and every mechanism below stays a debug key. A separate `--min-context` was weighed and dropped: two options that both set the context need a precedence rule, and a floor without a target cannot say where to stop.

- Target T = N. Minimum M = min(N, 32768) (`ContextSize.AgentMinimum`, today's `AgentCatalog.WarnContext`). Ceiling C = min(trained length, `AutoCeiling`).
- `dllm serve`: default `auto:64K`. Its clients are agents and editors; where reaching the goal costs nothing up front (every model on the development machine, section 8) a chat client loses nothing.
- `dllm run`, `chat`, the library's `EngineOptions`: default `auto`, unchanged.
- The app: section 7.1.

### 3.2 The rule

Let S be the context plain `auto` picks, and `floor` the plan at 4096 (as in `ChooseContext` today).

**Stage A, fill-time costs only.** Take the largest candidate (the doublings of 4096 and C) not above min(T, C) whose plan:
- keeps the floor plan's GPU layers, head placement, expert mode and DirectML attention decision;
- keeps 95% of the floor plan's *empty* decode estimate (`AgentEmptyShare`; catches scratch and reservations that grow with the context);
- decodes at `AgentDecodeWarn` (10 tok/s) or more with the context full;
- fits the CPU layers' KV in `HostKvFraction` of the free RAM (as today).

The 75% rule is not applied. The result is max(S, that candidate): where `auto` already goes past the target (Qwen4-35B-A3B at 131072) it stays.

**Stage B, up-front costs, only if stage A ends below M.** At exactly M the planner solves the variants of section 3.3 and takes the one with the shortest agent turn (section 3.4) that passes the refuse thresholds (section 3.5). It does not go past M: every further token would be bought with speed from the first token.

Both stages are tried with each KV type section 4.7 allows for the family (f16, then q8), so q8 can lift stage A to a rung f16 reaches only in stage B.

**Otherwise** the context is the largest candidate below M that some variant holds above the refuse thresholds, never below S, and the plan says the minimum was missed (section 3.6).

An explicit `-c N` stays a requirement: it is solved as today and never refused, only annotated with the same warnings.

### 3.3 The levers, cheapest first

Stage B evaluates rather than follows a fixed order: `Solve` already places layers, head, expert slots and the stream for a given context, so the planner only enumerates what `Solve` does not choose (KV type, draft head, DirectML attention: at most 8 solves at one context) and compares turn times. The order below is the expected cost; it breaks ties and is the order the plan note explains itself in.

| | Lever | Kind | Cost |
|---|---|---|---|
| 1 | KV cache as q8 (section 4) | none expected | Halves KV bytes; quality gate per family |
| 2 | Decode share at a full context | fill-time | Stage A: 8B 76 → 36 tok/s at 40,960 full |
| 3 | Expert-cache slots | fill-time, smooth | Hit curve: Qwen3-30B-A3B at 32K full 3114 slots, 95% hits, 40.4 tok/s (16K: 3641, 97%, 53.7) |
| 4 | DirectML attention's reservation | up front, prefill only | Only shapes the grouped kernel does not cover: Granite-4.2-3B at 64K reserves 2.8 GiB |
| 5 | MTP draft head | up front | Qwen4-35B-A3B: 813 MiB, about 270 slots, against 6% from speculation (36.0 → 38.3 est.) |
| 6 | Prefix-cache RAM | none on speed | Gives RAM to CPU layers' KV; costs re-prefills of parked conversations |
| 7 | Output head on the CPU | up front, cliff | 14 ms a token on the 8B |
| 8 | GPU layers to the CPU | up front, cliff | Per layer and token: weights and KV at CPU bandwidth; prefill about 1 ms per prompt token unstreamed |
| 9 | Expert mode cache → CPU experts | up front, cliff | 30B on about 4 GB: 23 tok/s measured |

Not levers: KV of a GPU layer in host RAM (an upload of the layer's KV per token: 128 MiB at 11 GB/s is 11 ms per layer at 32K), sparse attention or context shift on dense models ([decisions.md](decisions.md#no-sparse-attention-for-dense-models-yarn-and-context-shift-last)), and a context above the trained length.

### 3.4 The agent turn estimate

Decode speed alone hides the worst case: 20K tokens at 50 tok/s prefill is seven minutes before the first token. The plan gains a prefill estimate and a turn time built on it.

- **`PlacementPlan.EstimatedPrefillTokensPerSecond(tokens, position)`.** `PlacementSolver.PrefillSeconds` over the whole plan instead of the stream decision's 512 tokens: GPU layers at the calibrated GEMM rate, the attention term per cached key (`StreamCostModel.AttentionFlopsPerKey`), CPU layers streamed or not as the stream model decides, and for MoE layers a per-family upload term fitted to ctxbench's prefill segments (not modelled today). Target: within 25% of ctxbench from 8K to 64K. Until the MoE term is fitted, the prefill thresholds apply to plans with CPU layers, where the model exists and where the problem is.
- **Reference turns** (`AgentTurn`, constants): *cold* is 20,000 prompt tokens from position 0 (Claude Code's first request); *steady* is 2,000 new prompt tokens (a tool result) and 400 decoded tokens with the context half full.
- Stage B minimizes the steady turn. The cold turn is reported beside it and counted once per session; the prefix cache's disk tier ([design-prefix-cache-tiers.md](design-prefix-cache-tiers.md)) removes it for later sessions.

### 3.5 Speed minimums

| | Warn (plan note, app line) | Refuse (`auto:N` does not take the plan) |
|---|---|---|
| Decode, context full | under 10 tok/s (`AgentDecodeWarn`) | under 5 tok/s (`Recommender.FloorTokensPerSecond`) |
| Prefill, 2,000 tokens at half full | under 200 tok/s: a cold 20K start over 100 s | under 50 tok/s: a cold start near 7 minutes, in the range of agents' request timeouts |

Both columns use the planner's estimates discounted as the recommendation discounts them. The numbers are proposals (section 11); they are constants of `ContextSize`, not options.

### 3.6 When the minimum cannot be met

The plan carries an `AgentFit`:

| Fit | Meaning | What the user sees |
|---|---|---|
| `Ok` | Context ≥ M with fill-time costs only, no warning | Nothing |
| `Slow` | Context ≥ M, but stage B took an up-front cost or a warning of 3.5 applies | "32K for agents costs speed here: 20.8 tok/s instead of 68 (3 layers and the output head on the CPU)" |
| `Short` | Below M, 16K or more | "This model gives agents 16K on this PC. Codex and opencode fit; Claude Code's own prompt is 20.5K" |
| `Unfit` | Below 16K | "This model cannot serve code agents on this PC" |

`Slow`, `Short` and `Unfit` come with suggestions from the recommender (section 7.5): models whose agent plan is `Ok` here, hybrid and MoE families first, because their KV per token is a fifth of a dense model's. A family trained below the target is capped by C and says so: Qwen3 gives 40,960 at most, so on any card Qwen3.5-9B is the better agent model than Qwen3-8B.

### 3.7 As built (phase 2)

- **Spelling.** `ContextSize.AutoTarget(n)` (n ≥ 4096), parsed from `auto:64K`, `auto:65536`, any case; printed `auto:64K` (`auto:50000` when not a multiple of 1024). `IsAuto` is true for both auto forms, `Target` is the aim. The constants of 3.1-3.5 are on `ContextSize` (`AgentTarget`, `AgentMinimum`, `AgentShortFloor`, `AgentEmptyShare`, `AgentDecodeWarn`/`Refuse`, `AgentPrefillWarn`/`Refuse`, `AgentSafetyFactor`). `ModelBuilder.Options.AutoTarget` carries the goal; `PlanGpu` and `PlanCpu` call `PlacementSolver.ChooseAgentContext` instead of `ChooseContext`.
- **`ChooseAgentContext`** (`PlacementSolver.Agent.cs`) runs plain `ChooseContext` first, then stage A over the doublings of 4096 below the aim min(T, C) and the aim itself, with the conditions of 3.2 (same layers, head, expert mode, DirectML attention, CPU-layer KV in its RAM share, empty decode ≥ 95%, counted full decode ≥ 10 tok/s). It returns `auto`'s choice when that is at least stage A's and at least M, stage A's when that reaches M, else stage B at exactly M over the variants as given, without the MTP head, without DirectML attention, and without both (no KV variant until phase 4), taking the shortest steady turn among those above the refuse lines; else the largest doubling below M that a variant holds above them, never below `auto`. The fit: `Ok`, `Slow` (a warning or a stage B variant; the note names the cost: `32768 for agents, paid up front (8192 would cost GPU layers (30/36, head on CPU))`), `Short`, `Unfit` (below 16384).
- **Deviation: the prefill lines apply to the cold request,** 20,000 tokens (at most the context) from position 0, not to 2,000 tokens at half full. Agents' timeouts meet the cold request, and the steady 2,000 tokens at half of a 40K context is dominated by the attention term, which put every Qwen3-8B plan at 40K under the warn line although ctxbench prefills its first 32K at 219-228 tok/s on average. Stage B still minimises the steady turn.
- **Prefill estimate** (`PlacementSolver.Prefill.cs`, `PlacementPlan.EstimatedPrefillTokensPerSecond(tokens, position)`): per batch of the plan's prefill batch, each GPU layer's matrix weights (`ModelInventory.LayerParams`, counted from the GGUF) at 2 FLOP per weight and token at twice the calibrated GEMM rate (`PrefillGemmScale`: the calibration times one Q4_K matmul of 256 tokens, the model's batches run about twice as fast; fitted to the first 8K of Qwen3-8B and Qwen3.5-9B in ctxbench), attention over the cached keys at 0.35 of the calibrated rate (`PrefillAttentionShare`, about 3.1 TFLOP/s on the RX 6800, fitted to how Qwen3-8B's segment rates fall from 8K to 32K), for MoE layers on the GPU the experts a batch touches (E(1 - (1 - k/E)^n)) that the expert cache does not hold, uploaded at the measured upload rate, or the experts on the CPU at the CPU rates; CPU layers streamed by the stream model's cost, or their bytes at CPU bandwidth plus their FLOPs at the CPU prefill rate. `ColdTurnSeconds` and `SteadyTurnSeconds` are built on it (`AgentTurn`). Section 8.1 compares it with ctxbench.
- **The build is the plan.** `Options.WithPlan` replaces `WithContext` after planning (CreateGpu, its back-off, the CPU fallback): it keeps the context, the agent target, fit and note, and turns the MTP head and DirectML attention off when stage B gave them up, so the load builds the variant that was chosen and `Engine.Placement` reports the fit.
- **Printing.** `PlanSummary.Plan(path, options)` plans and, for plain `auto` under M, also the agent goal, for the hint line; `PlanSummary` has `Goal`, `Window`, `AgentFit`, `AgentNote`, the decode speeds, `ColdPrefillTokensPerSecond`, the turn times, `AgentWarnings`, `AgentAlternative` and `AgentLines`, which `dllm plan` (and the app's plan text) puts after the context line. `dllm serve`'s `--context` defaults to `auto:64K` (`CliOptions.ServeCtx`); `run`, `chat` and the library stay on `auto`.
- **Recommender.** Each catalog entry is planned a second time with `auto:64K` (`Estimate.AgentPlan`, `AgentFit`, `AgentText`); **Best for agents** is the highest-ranked eligible entry whose fit is `Ok`, else `Slow`, installed preferred on a tie as for the other picks. Not done: the browse dialog's Agents column, and the tool-template filter (every catalog entry's template takes tools).
- **Tests.** `AgentContextTests` (parse and print; stage A takes the trained length on 24 GB; never less than `auto` on a grid; stage A pays nothing up front on a grid; stage B at exactly 32K with the shortest turn; the refuse lines on 3 GB; the minimum is the target when smaller; the prefill estimate falls with position and CPU layers). The golden plans gained an `agent:` line per machine (context, fit, MTP, the plan's headline and note); every other line changed only in its hash, because the plan gained public properties (`AgentTarget`, `AgentFit`, `AgentNote`, `EstimatedColdPrefillTokensPerSecond`, `EstimatedSteadyPrefillTokensPerSecond`, `ColdTurnSeconds`, `SteadyTurnSeconds`, `AgentSpeedWarnings`, `BelowAgentFloors`).

## 4. Quantized KV cache

### 4.1 llama.cpp (d6affb538, 2026-12-13)

- `--cache-type-k` and `--cache-type-v`, default `f16`; allowed `f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` (`common/arg.cpp`). A quantized V needs flash attention; the type's block size must divide the head dimension (`llama-context.cpp`).
- **Rotation** (#21038, 2026-04; FWHT op #22631): with a quantized type and a head dimension divisible by 64, Q and K are multiplied by an orthonormal Walsh-Hadamard matrix before K is stored, V likewise and the attention output rotated back. Scores are unchanged (H is orthonormal), and a rotated row has no outlier dimensions, which is what makes 4-bit types usable. K uses the largest power-of-two block dividing the head, V blocks of 64 (`llama-kv-cache.cpp`). `LLAMA_ATTN_ROT_DISABLE` turns it off.
- `f8_e4m3` uses per-layer scales and is refused for qwen4exp among others; lightning-indexer keys are always rotated; a K and V of different types are refused for the DeepSeek families.
- Backends treat it as a memory option: the OpenVINO notes say decode and prefill are slower than `f16` because attended rows are converted each step, "use it when the KV cache does not fit otherwise"; CUDA has a sparse flash-attention decode for q8_0 (#33682); the tensor-split multi-GPU mode does not support it.
- The tree holds no quality table for cache types. What is quoted for it (q8_0 indistinguishable, q4_0 visibly worse before rotation) is from PR threads and was not re-checked; section 4.7 gates on our own measurement.

### 4.2 Format: int8 rows, one scale per head

Not GGML's `q8_0` blocks (32 values and an fp16 scale): the kernel wants the dequantization to cost nothing.

- A K or V row of a layer is `n_kv_head × head_dim` int8 values and one fp16 scale per KV head: 8.1 bits a value at head dim 128, against 16.
- **K.** `score = scale_k × dot(q, k_i8)`: one multiply per key and head after the dot.
- **V.** `out = Σ (p_j × scale_j) × v_i8`: the scale folds into the probability.
- **Rotation**, as llama.cpp: a fixed FWHT over the head dimension on Q and K before the write, on V before the write and once on the attention output. It is what lets one scale per head replace per-block scales. Qwen3, Qwen3.5 and Qwen4 normalize K (QK-norm), so their K is bounded already; V and the families without QK-norm (Llama, Granite) need it. Whether K needs it on the Qwen families is a measurement of phase 0.
- **Quantize at the write, attend from the cache.** A batch writes its quantized rows, then attends to the cache, its own rows included, as the kernels do today. The result does not depend on how a prompt was split into batches, a speculative verify row sees what a plain step would, and a restored conversation resumes bit for bit on the same device.
- The type is per session, the same for every layer on either device: the memory governor's rebuild and the prefix cache move rows between CPU and GPU layers (`KvLayerState` is device-independent), and a conversion there would break bit-exact resumption.

### 4.3 Kernels

- `attn_group.hlsl` gets a `KV_I8` variant: a dword holds four values instead of two, so a tile of 32 keys stages half the bytes; the per-key scale rides in the 16 bytes of row padding. Dense and `SPARSE` (QSA) share it. Shapes the grouped kernel does not cover (Qwen3-0.6B's GQA group of 2) keep f16: those models have little KV.
- The write kernels (`qk_norm_rope`, `gated_qk_norm_rope`, the V store) gain the FWHT, the per-head max and the int8 pack.
- `CpuKvLayer` and the CPU attention: int8 rows converted in the AVX2 loop; same format.
- DirectML attention takes fp16 tensors: with a q8 cache it is not used (the shapes it serves keep f16 anyway, above).
- The prefill stream's K/V readback and `KvCache.Reserve` are unchanged apart from the row size.
- **Speed hypothesis H1.** The grouped decode kernel is bandwidth-bound from 16K keys (340-410 GB/s, [decisions.md](decisions.md#decode-attention-reads-each-kv-row-once-per-gqa-group)), so half the bytes should be near half the attention time, unlike llama.cpp's convert-then-attend. `IModelArchitecture.DecodeAttentionBytes` takes the row size from the KV type and the estimate follows. H1 is the first thing to measure (GpuBench, before any engine work): go if q8 reads 1.5 times the keys per second of f16 at 16K and more and is not slower at 1K.

### 4.4 What stays fp16

- **QSA indexer keys and pooled keys** (Qwen4): they pick the top 512 pools, a discrete choice, and are 3 of the 23 KiB a token. The selected K/V rows are quantized like any other.
- **DeltaNet states**: fp32, fixed size, not KV.
- **MTP draft head's KV**: quantized with the session (one type per session). Drafts are verified, so its error can only lower the acceptance rate; phase 0 measures that.

### 4.5 Prefix cache and snapshots

- `KvLayerState` gains the row format; a snapshot stores rows as they are, so a parked or stored conversation halves too: Claude Code's 20.5K prefix on Qwen3-8B is 2.81 GiB in f16 ([design-prefix-cache-tiers.md](design-prefix-cache-tiers.md#1-what-it-adds-in-numbers)), 1.43 GiB in q8, and a parked 40K conversation (5.6 GiB, over today's 2.8-3.8 GiB budget) fits.
- The KV type joins `SnapshotIdentity` as its own field, not as a bump of `CurrentLayout`: an f16 and a q8 session of one model then use different folders and never read each other's rows. **Request to the tiers branch:** add the field now with the value `f16`, so q8 needs no format-version change and empties no folder.
- Requirement R4 of the tiers note (drop the context size from the identity) matters here: without it, moving a model from `auto` to `auto:64K` orphans every stored prefix once.

### 4.6 Cost and benefit per family

KV per token and what q8 frees (*derived* from the plan lines; scales included):

| Model | KV / token f16 | At | KV f16 → q8 | What the saving buys |
|---|---|---|---|---|
| Qwen3-8B (36 layers) | 144 KiB | 40,960 | 5760 → 2925 MiB | On 16 GB nothing to place; decode full 35.7 → about 48 if H1 holds. On 8 GB: the whole 40,960 with all 36 layers (7691 MiB), about 48 tok/s full, where f16 at 32K leaves 33/36 and the head on the CPU at 16.8 |
| Qwen3-30B-A3B (48 layers) | 96 KiB | 32K | 3072 → 1560 MiB | 518 expert slots: the 16K plan's cache and attention bytes at 32K, about 53.7 full instead of 40.4 |
| Qwen3.5-9B (8 attention layers) | 32 KiB + 0.4 GiB of states | 128K | 4498 → 2480 MiB | 128K full about 51 instead of 40.2. On 6 GB: 32K may keep every layer on the GPU (6127 of about 6132 MiB in this estimate), where f16 loses a layer and the head |
| Qwen3.5-35B-A3B (10) | 20 KiB | 128K | 3062 → 1800 MiB | 695 slots: 128K full about 47.8 instead of 38.4 |
| Qwen4-35B-A3B (10 QSA) | 23 KiB, 20 of it K/V | 128K | 3465 → 2205 MiB | 428 slots (1992 → 2420 at full); attention reads at most 2051 rows either way: about 37 full instead of 34.1 |
| Qwen3-0.6B, Llama-3.2-1B, Granite-4.2-3B | 64-112 KiB | | f16 kept | Per-head kernel shapes; no variant in the first version |

The pattern: dense models gain decode speed at length and, on small cards, stay off the cliff of section 2; MoE models gain expert slots; nothing gains at a short context. A context costs half, which is what [decisions.md](decisions.md#context-size-from-the-decode-estimate) names as the change that would move plain `auto` (Qwen3-8B: 16K instead of 8K at the 75% rule).

### 4.7 Quality gate, and whether it is automatic

- **Gate, per family, before the family's `IModelArchitecture.QuantizedKv` returns true.** f16 against q8 on the parity corpus at 4K, 16K and 32K keys: top-1 agreement and mean KL no worse than the existing noise floor against llama.cpp (98-100%, 2-8e-3, [design.md](design.md#performance-measured)); the long-context needle tests pass; MTP acceptance within 2 points; three recorded agent tasks (`AgentCompatTests` fixtures) produce valid tool calls.
- **Policy** (`--debug kv-type=auto|f16|q8`, default `auto`; no public option, it is a mechanism). In `auto:N`: q8 when the family passed the gate and q8 either avoids an up-front cost, reaches a larger rung, or raises the full-context estimate by 10% or more at the chosen context; f16 otherwise, so a plan that does not need it stays bit-identical to today. In plain `auto`: f16 until the user decides otherwise (section 11).
- `dllm plan` and the load line name the type whenever it is not f16.

### 4.8 q4

Not in the first version. A score error passes through the softmax, a V error is averaged by the attention weights, so if anything goes to 4 bits it is V (`K q8, V q4`: 6.1 bits a value, 38% of f16), behind the same gate, opt-in through the debug key, never chosen by `auto`. Its use case is Qwen3 dense on 8 GB and less; the hybrid families do not need it.

### 4.9 Measured (phase 0)

- **Tools.** `tools/GpuBench attnq8` runs the grouped decode-attention kernel with a `KV_I8` path (int8 rows, one fp16 scale per position and KV head, dequantized in the inner loop) beside the f16 kernel on the same keys; results agree within 2.7e-5. `--debug kv-sim=kv|k|v[-rot]` (`GpuKernels.KvSimulation`, `kv_quant_sim.hlsl`) rounds each K/V row written to the cache through int8 and back, with the Hadamard rotation or without, so a f16 model runs q8's numbers in its own kernels; `dllm dev kvq` loads the model once per variant, scores 128 positions at each window against the first load (top-1 agreement, mean, median and maximum KL) and looks for a needle at 10%, 50% and 90% of the longest window. A second f16 load (`--variants off`) scores 100% and 0 on every model and window: the engine is deterministic, so every difference below is q8's.
- **Speed (H1).** The group-4 shapes are bandwidth-bound and pass the gate: Qwen3-8B 1.03× at 1K, 1.50× at 4K, 1.68× at 16K, 1.70× at 64K; Qwen3.5-9B 1.06×, 1.62× at 16K, 1.82× at 64K. The group-8 shapes are compute-bound and gain nothing: Qwen3-30B-A3B 0.85× at 1K and 0.94-0.96× at 16K-64K, Qwen3.5-35B-A3B 0.98-1.04×, Qwen4's sparse cells 0.96-1.03×. H1 holds for the dense family only; for the MoE families q8 would be memory (expert slots), not speed.
- **Quality.** Rotated K+V, 4K / 16K / 32K: Qwen3-8B 95.3% / 99.2% / 95.3% top-1, mean KL 3.2e-3 / 1.5e-3 / 2.6e-3; Qwen3.5-9B 97.7% / 92.2% / 95.3%, 6.7e-3 / 1.8e-3 / 4.6e-3; at 4K / 16K Qwen3-30B-A3B 92.2% / 93.8%, 1.3e-2 / 6.6e-3; Qwen3.5-35B-A3B 93.0% / 93.8%, 3.9e-3 / 8.3e-4; Qwen4-35B-A3B 89.1% / 89.8%, 1.4e-2 / 1.2e-3. Without the rotation Qwen3-8B's KL is 1.5× higher, Qwen3-0.6B's ten times; K alone and V alone each cost about as much as both. Every needle was found. MTP acceptance was not measured.
- **Result.** The gate of 4.7 fails on top-1 for every family (one position in 10 to 20 picks another token) and passes on KL only for some windows; speed passes only where the hybrids already keep the KV small. Phase 4 is not built ([decisions.md](decisions.md#kv-cache-as-int8-measured-not-built-yet)); the tools stay for the next attempt, which starts with a finer scale.

## 5. Honest injection

**Invariant.** For every agent and every context: the prompt size the agent believes it may send, plus the output it believes it may ask for, is accepted by the server and gets that output. A test enumerates it (section 9).

### 5.1 One window, computed once

`AgentWindow` (Hosting, so `dllm serve` prints the same numbers the app writes):

| Field | Value | 65536 | 40960 | 32768 |
|---|---|---|---|---|
| `Context` | the server's context | 65536 | 40960 | 32768 |
| `Headroom` | context / 16, between 1024 and 4096 | 4096 | 2560 | 2048 |
| `Advertised` | Context - Headroom: the window an agent is told | 61440 | 38400 | 30720 |
| `Output` | min(8192, Context / 4) (as today) | 8192 | 8192 | 8192 |
| `Input` | Advertised - Output | 53248 | 30208 | 22528 |

- Each `AgentDefinition` says what its field means: a total window (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`, Codex `model_context_window`, Crush `context_window`, Continue `contextLength`, Grok) gets `Advertised`; an input limit (the `maxInputTokens` entry, opencode's `limit.context` if phase 0 shows it subtracts `limit.output` itself) gets `Input` or `Advertised` accordingly. Phase 0 checks each against the agent's behaviour, not its documentation.
- **Headroom is for the agent's own extra requests.** Claude Code compacts on its own threshold below the window it was told, and its compaction request is the conversation plus an instruction and a summary to write; told the real context, that request overflows (F5). Told `Advertised`, the compaction it starts on its own fits, and the hard `prompt is too long` error stays the backstop. Phase 0 measures where Claude Code compacts for a given `CLAUDE_CODE_MAX_CONTEXT_TOKENS` and sizes the headroom from it.
- **Working room** is shown per agent: `Input` minus the agent's measured first request (`AgentDefinition.BasePromptTokens`: 20.5K, 17.2K, 9.1K, 6.8K). At 32768 Claude Code has 2K of room: the minimum M is a floor for Codex and opencode, and the reason the target is 64K.

### 5.2 The server reserves output

- A prompt is refused with `context_length_exceeded` when it leaves fewer than `OutputFloor` tokens: min(the request's token limit, 1024, context / 4) (built with a quarter, not an eighth: from 4096 up, every context `auto` picks, it is the user's min(limit, 1024)). The message's maximum is context - `OutputFloor`, so `prompt is too long: N tokens > M maximum` states the real bound. Today the same request returns a reply of a few tokens with `finish_reason: length`, which an agent cannot act on.
- `Headroom ≥ OutputFloor` at every context, so nothing an agent sends within `Advertised` meets this error.
- `/health` gains `context`: `size`, `advertised`, `output`, `kv` (`f16`/`q8`), `goal` (`auto`, `auto:65536`, …) and `planned: true` while the model is not loaded. `/v1/models` already has `n_ctx` and `n_ctx_train`.
- `dllm serve` logs at start: `Context 65536 (auto:64K); agents: window 61440, output 8192`.

### 5.3 A model that is not loaded: plan, then promise

- No fallback constant (F1, F3). Launch, Apply config and Copy snippet await a fresh plan of the model in use with the current settings; without a plan they are disabled with the reason. `AgentEndpoint.Context` loses its default.
- **Promise.** Handing a context to an agent records `(model, load settings, context)` in the host. The next load of that model asks the planner for that context as a requirement, so a change in free VRAM between Launch and load changes the placement, not the number (F2). If that load fails the refuse thresholds or runs out of memory, the model loads by its goal and the promise is marked broken.
- With `auto:N` the context is the target or the trained length on most plans, not a function of the VRAM free that minute, so promises rarely bind.
- A promise ends when the model in use or its load settings change.

### 5.4 Stale agents

- Applied configuration: the manifest already records the context it was written for; it now records the `AgentWindow`, and **Update** appears when any field differs.
- Launched agents (F4): the app keeps the launches of this run (agent, time, window told, process). When the server's window becomes smaller than one a live launched agent was told, the Agents strip says so: "Claude Code (started 14:02) was told 61440 tokens; the model now has 30720. Restart it." A larger window needs no message.
- A broken promise shows the same line for every agent that received it.

### 5.5 As built (phase 1)

- **`AgentWindow`** is in `Hosting` (`AgentWindow.For(context)`), with the fields of 5.1. Below a 4096 context the headroom is at most a quarter of it, so a tiny explicit context still leaves a window; from 4096 up it is the table's. `AgentEndpoint` holds a required `Window` and no context of its own; `AgentCatalog.OutputLimitFor` is gone.
- **Field kinds** are decided in each recipe of `AgentCatalog`, not by a property of `AgentDefinition`: every total-window field gets `Advertised` (Claude Code, Codex launch and profile, opencode and Kilo Code `limit.context`, Crush, Grok, Zed `max_tokens`, Continue, Cline), GitHub Copilot's `maxInputTokens` gets `Input`. opencode stays on `Advertised`: it does not subtract `limit.output`, and its compaction buffer leaves room for it (5.6). `BasePromptTokens` and the working-room line wait for phase 3.2. `AgentWindowTests` enumerates every supported agent × 4096 to 131072 × with and without a key: no output names the whole context, each names `Advertised` (or `Input`), and each field gets the number it means.
- **No fallback (F1).** `AgentsViewModel.Endpoint` is null until the window is known. Launch, Apply config, Update, Snippet and Details call `ServerDashboardViewModel.ContextForAgentsAsync`: the loaded model's context, else a fresh `PlanAsync` of the model in use with the current settings; while a plan runs they wait. With no model in use, or a plan that fails, they are off and the card says why ("Choose a model first…", "The context of X is not known: planning it failed (…)"). The card's state (out of date, has a launch) is computed with the window the applied configuration recorded, which is never written anywhere. The dashboard plans an unloaded model again whenever the model, its load settings or the promise change, not once per path.
- **Promise (F2)** lives in the app, not in `EngineHost`: `ShellViewModel` wraps `IEngineHost.OptionsFor`, and while a `ContextPromise` (model, a fingerprint of the load settings without sampling, context) holds, a goal context (`auto`, `max`) is replaced by the promised token count, for loads and plans alike. Every hand-over (Launch, Apply, Update, Snippet; not Details) records it, the loaded case included, so an idle unload and a later load keep the number. It ends when the model or the load settings change. A load that fails while it holds (a transition to `Failed`) marks it broken: the dashboard plans again by the goal, and the next load goes by it; there is no automatic retry. `dllm serve` tells agents nothing and has no promise. The model card says `ctx 32768 promised to agents (window 30720)`.
- **Use 64K (F3)** no longer sets the dashboard's context to 65536: it takes the reload's context, or the plan the dialog showed (Qwen3: 40960).
- **Stale agents (F4).** `AgentsViewModel` records this run's launches (`AgentLaunch`: agent, time, window told). The process is not tracked (the terminal launcher returns none), so a line stays until the agent is launched again or the user clicks **Dismiss**. When the current window's `Advertised` is below one told, the page shows "Claude Code (started 14:02) was told a window of 61440 tokens; the model now gives agents 30720. Restart it.", the card's status adds "restart needed", and the tray menu has a disabled line per agent ("Claude Code needs a restart: the context is smaller"). A broken promise reaches the same line through the re-plan. The applied-configuration manifest records `window` and `output` beside `context`; Update appears as before, when the entry the current window would write differs.
- **Pages.** The Agents strip reads `window 38400 of 40960 · output 8192`, or "planning the context…"; the model card `ctx 40960 (agents: 38400)` loaded and `ctx 8192 planned (agents: 7168)` unloaded.
- **Task 1.3 (decision 5: yes; "when something goes wrong it must show an error, not silently truncate").**
  - `ChatTurnBuilder.OutputFloor(maxTokens, context)` = min(the request's limit, `MaxOutputFloor` 1024, context / 4). `ApplyKnobs` refuses a prompt that leaves less (`ChatTurnException` with `PromptTokens`, `ContextSize`, `OutputTokens` and `MaxPromptTokens` = context - floor), worded `This model's maximum context length is C tokens. However, the prompt has N tokens and at least F must be left for the reply, so the prompt may have at most M tokens.`; the Anthropic error is `prompt is too long: N tokens > M maximum` with that M. The size check before tokenizing reports the same maximum.
  - A token limit beyond the room left, the floor fitting, follows each API's documented behaviour (`GenerationKnobs.RefuseOutputBeyondContext`): OpenAI chat and text completions refuse it (400 `context_length_exceeded`, OpenAI's own `However, you requested T tokens (N in the messages, K in the completion)`); Anthropic accepts it, as it does for Claude 4.5 and later (platform.claude.com, "Context window overflow behavior"), and a reply that reaches the window's end stops with `model_context_window_exceeded`; Responses accepts it (its `truncation` is about the input, which is never truncated here) and the reply ends `incomplete` (`max_output_tokens`, the only reason the API has). Claude Code knows both Anthropic forms: its binary holds `model_context_window_exceeded` and the older `input length and \`max_tokens\` exceed context limit: (\d+) \+ (\d+) > (\d+)` retry.
  - A length stop at the room the prompt left is `ChatReply.ContextFull` (`GenerationRequest.LimitedByContext`): the standard length signal on the APIs, `finish length (the context is full: C tokens)` in the server's log, `RequestRecord.ContextFull` for the app's request log, a notice under the app's answer ("The reply stopped: the context is full (N tokens)…") and a line in `dllm run` and the chat.
  - A KV cache that cannot grow before the context's end is an error, not a length stop: `Session.GenerateAsync` rethrows the growth's `ContextOverflowException` with where the reply stopped (`The reply stopped after K tokens, with the conversation at L of C tokens: ...`), and the server maps any `ContextOverflowException` from a request it checked to 503 `kv_cache_exhausted` (an error event after the partial output in a stream; Anthropic's type `overloaded_error`). The prefill's growth failure, a 400 `context_length_exceeded` before, is the same 503. A Responses stream that fails before its request could be read now ends with `error` and `response.failed` too.
  - `/health.context`: `size`, `advertised`, `headroom`, `output`, `input`, `output_floor`, `kv`, `goal`, `planned` (`IEngineSource.Context`; `EngineHost` keeps the last plan's or load's context for the model in use and goal). `dllm serve` prints `Context 40960 (auto); agents: window 38400, output 8192` after the load, or, with `--load-on-demand`, plans in the background and prints `Context 40960 (planned, auto); ...`.
  - Not done: the per-agent invariant test against `OutputFloor` (section 9) is covered by `Headroom ≥ OutputFloor` at every context (`ContextLimitTests`) rather than enumerated per agent; `kv` is always `f16` until phase 4.

### 5.6 Task 0.3: what each agent's field means (2026-12-14)

From the agents' sources and documentation at the versions installed here, and their recorded requests; no compaction was driven live (the GPU was busy, and Qwen3.5-0.8B on the CPU prefills Claude Code's 20K-token prompt in about 5 minutes).

| Agent | Field | Meaning | Compacts | Our value |
|---|---|---|---|---|
| Codex 0.174 | `model_context_window` | Total window (capped at the fallback model's 272,000) | At 9/10 of it (`ModelInfo.auto_compact_token_limit`, unless `model_auto_compact_token_limit` is lower); a turn is stopped at 95% (`effective_context_window_percent`) | `Advertised`: right. Codex sends no `max_output_tokens` and has no output-limit key: the profile's `model_max_output_tokens` was ignored and is removed |
| Crush 0.105 | `context_window` | Total window; `default_max_tokens` is sent as `max_tokens` unchanged | When prompt + completion tokens of the last step leave 20% of the window or less (above 200K: 20,000 tokens); `context_window: 0` turns it off | `Advertised`: right (12,288 of 61,440 left, more than the 8,192 output) |
| opencode 2.4.3 | `limit.context`, `limit.input` | The compaction window is `limit.input` capped at `limit.context`, or whichever is set: `limit.context` alone is a total window, and `limit.output` is not subtracted | When the window minus `compaction.buffer` is reached (default 15% of the window, at least 16K); a background summary starts earlier and is swapped in at the threshold | `Advertised`: right; no `limit.input` needed (about 45K of 61,440 leaves room for the 8,192 output) |
| Claude Code 2.1.346 | `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | Total window for a model it does not know | Not measured. Its `--debug-file` log names the threshold (`autocompact: tokens=… threshold … effectiveWindow=…`); one short `claude -p --debug-file` per window would settle it | `Advertised`, unchanged |

Nothing in `AgentWindow` or `AgentCatalog` changes except the Codex profile's ignored key. Left of 0.3: Claude Code's threshold, and the compaction request's size (both need a model fast enough to fill a window).

## 6. What the planner prints

`dllm plan -m Qwen3-8B-Q4_K_M.gguf --context auto:64K --vram-limit 8G` (as proposed; section 8.1 has the built output, without q8):

```
Context: 40960 tokens per session (auto:64K: the model's trained length), KV q8, 293 MiB in VRAM at the start, 2925 MiB full
  For agents: window 38400, output 8192; decode 76 tok/s empty, 48 full; prefill est. 410 tok/s: a 20K first request about 49 s, a turn (2K in, 400 out) about 12 s
  Gave up: nothing up front (KV as q8 keeps 36/36 layers; fp16 reaches 32768 with 33/36 and the head on the CPU: 16.8 tok/s full)
```

and where the minimum is missed:

```
Context: 16384 tokens per session (auto:64K: 32768 for agents is not reachable at a usable speed: best 24/36 layers, est. 8.4 tok/s full, prefill 180 tok/s)
  For agents: short. Codex and opencode fit; Claude Code's own prompt is 20.5K. Models that give agents 64K here: Qwen3.5-9B Q4_K_M (est. 51 tok/s full)
```

`PlanSummary` carries these as fields (`AgentFit`, `AgentWindow`, the turn estimates, the levers taken), so the app's dialog and `dllm plan` cannot drift. With plain `auto`, `dllm plan` adds one line when the context is under 32768: `For agents: --context auto:64K would give 40960 tokens (est. 48.6 tok/s half full)`.

## 7. The app

### 7.1 Settings

The Model section's Context field becomes one choice:

| Choice | `load.context` | |
|---|---|---|
| **Automatic** (default) | unset | `auto:64K` when the model loads with the server on, `auto` otherwise |
| For code agents (long context, may be slower) | `auto:64K` | |
| For chat (fastest) | `auto` | |
| Maximum | `max` | |
| Custom | N | |

- Automatic uses the server switch as its sign that agents are in use: a chat-only user on a small card never pays an up-front cost for a context they do not need, and a server user gets a usable context without knowing the option exists.
- An existing explicit `auto` stays "For chat".
- The engine and the Chat page share one load. Where the agent goal cost something up front, the plan dialog and the model card say what ("68 → 21 tok/s for short chats") with **Optimize for chat** beside it.

### 7.2 Server page, model card

- Loaded: `GPU 36/36 layers · ctx 40960 (agents: 38400) · KV q8`.
- Unloaded: `Loads on the first request · planned ctx 40960`, or `promised to agents` once a promise exists.
- The line under the card replaces "Use 64K": it appears for `Slow`, `Short` and `Unfit` with the sentence of 3.6 and at most two fixes: **Reload for agents** (loaded with `auto` and the server on), **Models for agents…** (the recommender's list, 7.5). `AgentCatalog.SuggestedContext` and `UseLargerContextAsync` go.

### 7.3 Agents page

- Strip: `Server running · Qwen3.5-9B · window 61440 of 65536 · output 8192 · tools: yes`, and the stale lines of 5.4.
- Each card: the agent's working room (`about 33K tokens of conversation after its own 20.5K prompt`), a warning when the window is below the agent's own minimum, and "config out of date · **Update**" as today.
- Launch on an unloaded model shows the plan's one-line summary before it starts (window, speed, cold start) the first time for that model.

### 7.4 Plan dialog

The `For agents:` lines of section 6, and for `Slow` the comparison with the chat plan.

### 7.5 Recommender

`Estimate` gains the agent plan (`auto:64K`): context, `AgentFit`, full-context decode, the cold and steady turn times. A third pick, **Best for agents**, shown on the Agents page, in **Models for agents…** and beside a `Slow`/`Short`/`Unfit` line:

1. Only models whose template takes tools.
2. By fit: `Ok` at the target (64K), then `Ok` at the minimum (a family trained below 64K, or a card that holds 32K only), then `Slow`. `Short` and `Unfit` are never picked.
3. Within a class by catalog rank (capability), then by steady turn time.

So a model with 64K at 40 tok/s ranks above a model with 16K at 80, and above a more capable model that reaches 32K only by moving layers to the CPU. The existing picks and their thresholds do not change; the browse dialog gains an "Agents" column (`64K`, `32K slow`, `no`).

### 7.6 As built (phase 3)

- **Settings.** Context is a choice (`SettingsViewModel.ContextModes`): Automatic (stored as no value), For code agents (`auto:64K`), For chat (`auto`), Maximum (`max`), Custom (a text box for any `--context` value; typing in it selects Custom). `ShellViewModel.ServerOn` (set by `ServerViewModel` to the server's switch) and `AutomaticForAgents` resolve Automatic in `OptionsFor`, for loads and plans; the dashboard's plan key includes it, so starting or stopping the server plans the unloaded model again.
- **Model card.** `LoadSummary` and `PlanSummary` carry the fit and the full-context decode; the dashboard's `Fit` and `ContextWarning` give the line of 7.2 for `Slow`, `Short` and `Unfit`, and for a chat goal under 32K the earlier warning. **Reload for agents** (only for a chat goal under 32K) replaces **Use 64K**: with Automatic and the server on it changes nothing in the settings, otherwise it sets For code agents; then the plan dialog and the reload as before. **Models for agents…** opens the Models page.
- **Agents page.** `AgentDefinition.BasePromptTokens` (Claude Code and its VS Code extension 20,500, Crush 17,200, Codex 9,100, opencode 6,800, from the recorded fixtures); each such card's notes start with the room (`AgentCardViewModel.RoomText`: the window's `Input` less the agent's own prompt) or the warning that the window is smaller. The strip already showed the window and output (phase 1). The Agents strip's buttons are the same two.
- **Plan dialog.** A For agents row (`PlanViewModel.Agents`): window and output; for an agent goal the full-context decode and the cold start, what was paid and the warnings (the planner's English, as its notes are); for plain `auto` under 32K what For code agents would give.
- **Strings** in en-US, zh-Hans, zh-Hant and ja (Chinese keeps "Agent"). **Not done:** the one-line plan summary before the first Launch on an unloaded model, the comparison with the chat plan for `Slow` in the dialog, and **Optimize for chat**.

## 8. Numbers for this machine

`auto:64K` as designed, *plan* for f16 (each row is `dllm plan -c` at that context) and *derived* for q8. 13.6-13.9 GiB usable.

| Model | Trained | `auto` today | `auto:64K` | Up-front cost | Decode empty / half / full, f16 | Full with q8 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 40,960 | 4096 | 40960 | DML attention 0.7 GiB at 32K | at 32K: 361 / 83 / 46.9 | f16 kept |
| Llama-3.2-1B Q8_0 | 131,072 | 4096 | 65536 | DML attention 2.3 GiB | 252 / 68.6 / 39.7 | f16 kept |
| Granite-4.2-3B Q4_K_M | 131,072 | 4096 | 65536 | DML attention 2.8 GiB | 144 / 24.9 / 13.7 | f16 kept |
| Qwen3-8B Q4_K_M | 40,960 | 8192 | 40960 | none | 76.1 / 48.6 / 35.7 | about 48 |
| Qwen3-30B-A3B Q4_K_M | 40,960 | 16384 | 40960 | none (slots lent: 4036 → 2844) | 73.8 / 49.6 / 35.4 | about 50 |
| Qwen3.5-9B Q4_K_M | 262,144 | 32768 | 65536 | none | 70.0 / 59.0 / 51.0 | about 59 |
| Qwen3.5-35B-A3B Q4_K_M | 262,144 | 65536 | 65536 | none | 56.6 / - / 47.8 | about 52 |
| Qwen4-35B-A3B Q4_K_M | 1,048,576 | 131072 | 131072 (S) | none | 40.5 / 36.0 / 33.8 | about 37 |

- On 16 GB stage B never runs: every model reaches its target or its trained length with fill-time costs only, and a short chat decodes as fast as today. The whole change here is that the 75% rule no longer applies to the server.
- Granite-4.2-3B at 64K full is 13.7 tok/s, above the warning line but close; its per-head kernel is the reason, not the policy.
- Beyond the target (*plan*, f16): Qwen3.5-9B at 128K is 70.0 / 51.0 / 40.2 with 4.5 GiB of KV; Qwen3.5-35B-A3B at 128K 58.7 / 46.2 / 38.4 with 4352 of 5720 slots left. `auto:128K` is available to who wants it.
- Cold first request of 20.5K tokens (measured rates of the tiers note): Qwen3.5-9B 23 s, Qwen3-8B 49 s, Qwen4-35B-A3B 50-61 s; Qwen3-30B-A3B about 90 s and Qwen3.5-35B-A3B about 65 s at their ctxbench averages (224 and 314 tok/s). All above the prefill warning line.

Smaller cards (*plan* with `--vram-limit`, f16; q8 *derived*):

| Card | Model | `auto` | Agent minimum or target, f16 | With q8 |
|---|---|---|---|---|
| 8G | Qwen3-8B | 8192, 68.4 | 32K: 33/36, head on CPU, 20.8 half / 16.8 full (`Slow`) | 40960: 36/36, about 59 / 48 (`Ok`) |
| 8G | Qwen3.5-9B | 32768, 64.0 | 64K: 32/32, 59.0 / 51.0 (`Ok`) | same placement |
| 8G | Qwen3-30B-A3B | 8192, 20.0 | 32K: 1172 slots full, 65% hits, 12.1 / 9.1 (`Slow`) | 32K: about 1690 slots full, near the 16K plan's 13.7 |
| 8G | Qwen4-35B-A3B | 65536, 7.9 | 64K: 888 slots full, 9.8 / 9.8 (`Slow`) | about 1100 slots full |
| 6G | Qwen3-8B | 8192, 68.4 | 32K: 24/36 with the stream, 10.9 / 8.4 (`Slow`) | 32K: about 31/36, head on CPU, about 20 (`Slow`) |
| 6G | Qwen3.5-9B | 16384, 66.9 | 32K: 31/32, head on CPU (`Slow`); 64K: 29/32, 18.5 / 16.6 | 32K: 32/32 if 6127 MiB fits, about 64 (`Ok`) |

The 8 GB and 6 GB rows are where the design earns its complexity: f16 reaches the minimum only over the cliff, q8 stays on the GPU, and the recommender's answer for an 8 GB card and agents is Qwen3.5-9B, not Qwen3-8B.

### 8.1 As built

`dllm plan -c auto` and `-c auto:64K` of the agent-context branch, 13.9 GiB usable, 2026-12-14 (decode estimates in tok/s; prefill the estimate of a cold 20K request, the turn 2K in and 400 out):

| Model | `auto` | `auto:64K` | Up-front cost | Decode empty / full | Prefill est., 20K first request / turn | Fit |
|---|---|---|---|---|---|---|
| Qwen3-0.6B Q8_0 | 4096 | 40960 | none | 361 / 38.5 | 1300 tok/s, 16 s / 9 s | `Ok` |
| Qwen3.5-0.8B Q8_0 | 32768 | 65536 | none | 315 / 194 | 4700 tok/s, 4 s / 3 s | `Ok` |
| Qwen3-8B Q4_K_M | 8192 | 40960 | none | 76.1 / 35.7 | 370 tok/s, 53 s / 18 s | `Ok` |
| Qwen3.5-9B Q4_K_M | 32768 | 65536 | none | 70.0 / 51.0 | 840 tok/s, 24 s / 11 s | `Ok` |
| Qwen3-30B-A3B Q4_K_M | 16384 | 40960 | none (slots lent to the KV) | 73.5 / 35.3 | 250 tok/s, 78 s / 22 s | `Ok` |
| Qwen3.5-35B-A3B Q4_K_M | 65536 | 65536 | none | 58.6 / 46.7 | 430 tok/s, 47 s / 15 s | `Ok` |
| Qwen4-35B-A3B Q4_K_M | 131072 | 131072 | none | 40.3 / 33.7 | 340 tok/s, 58 s / 17 s | `Ok` |

As designed, stage B never runs on 16 GB. With `--vram-limit`: 8G Qwen3-8B 32768 with 3 layers and the head on the CPU (27.3 empty, 16.8 full, `Slow`, and the cold request at 165 tok/s under the warn line); 8G Qwen3-30B-A3B 40960 (20 full, `Slow`: the cold request at 203 tok/s, under the warn line with the 0.8 safety factor); 8G Qwen3.5-9B 65536 `Ok`; 6G Qwen3-8B 12 layers on the CPU (8.4 full, `Slow`); 6G Qwen3.5-9B 1 layer and the head (21.5 full, `Slow`); 6G Qwen3-30B-A3B stops at 32768, the largest that costs nothing up front. Without q8 the 8 GB rows of section 8 stay on the f16 side. `dllm recommend` names Qwen4-35B-A3B Q4_K_M as best for agents on this machine.

**Prefill against ctxbench (task 0.4)** (`dllm dev ctxbench --text docs -c auto:64K`, prefix cache off, measured / estimated tok/s per segment; the first segment starts on a freshly loaded model):

| Model | 0-8K | 8K-16K | 16K-32K | 32K-64K | 20K from 0, measured / est. |
|---|---|---|---|---|---|
| Qwen3-8B | 648 / 644 | 324 / 322 | 182 / 184 | | 58 s / 53 s |
| Qwen3.5-9B | 1053 / 1055 | 820 / 774 | 608 / 553 | 244 / 352 | 24 s / 24 s |
| Qwen3-30B-A3B | 170 / 414 | 278 / 223 | 181 / 132 | | 98 s / 78 s |
| Qwen3.5-35B-A3B | 160 / 502 | 468 / 412 | 399 / 326 | 302 / 229 | 78 s / 47 s |
| Qwen4-35B-A3B | 151 / 352 | 408 / 349 | 413 / 349 | 414 / 350 | 83 s / 58 s |

- Dense and hybrid models are within 10% from 0 to 32K after the GEMM fit (`PrefillGemmScale`; before it the estimate was 34-45% low at 8K); Qwen3.5-9B's 32K-64K segment ran at 244, 31% under the estimate and under the trend of its first three segments.
- MoE models after their first segment are within 12-27%, the estimate low. Their **first 8K on a fresh load runs at a third of the estimate** (151-170 tok/s), so the cold first request takes 25-65% longer than the plan says: that segment fills the expert cache, and in these runs another process held 1.5-1.7 GiB of VRAM, so the memory governor dropped one to three cache pages after the load. Not fitted: a cold-cache term needs runs on an idle card first. The 0.4 check (25% from 8K to 64K) passes for the dense models and for warm MoE segments, not for a MoE model's first request.
- Decode in the same runs was 10-25% under the estimate on every model (Qwen3-8B 46.2 at 8K against 62.0), more than the 0-13% of earlier ctxbench runs; the VRAM held by the other process is the likely cause, and the estimate was left as it is.

**q8 (task 0.1, 0.2)**: section 4.9. Phase 4 is not built.

## 9. Tests

- **Planner** (unit, synthetic `HardwareInfo` and inventories, no GPU):
  - `auto:N` equals `auto` wherever `auto` already reaches N; never returns less than `auto`.
  - Stage A takes no up-front cost: for every test model and VRAM size in a grid, layers, head and expert mode equal the floor plan's.
  - Stage B fires only below M, stops at M, and its choice has the minimum turn time among the variants (checked against brute force).
  - The refuse thresholds: a hardware where 32K means 4 tok/s yields `Short` with the note; an explicit `-c 32K` on the same hardware loads and warns.
  - `ContextSize.Parse` round-trips `auto:64K`; `auto:2K` is rejected (below `AutoFloor`).
  - The plan text of section 6 as golden files for the 8 GB cases.
- **Prefill estimate**: against ctxbench's prefill segments at 8K, 32K and 64K for the four big models, within 25% (slow test, GPU).
- **KV q8**:
  - Kernel: `attn_group` `KV_I8` against the f16 kernel on random and on recorded K/V, dense and sparse, error bounded by the quantization step; CPU and GPU agree.
  - Batch-split independence: a prompt in one batch, in batches of 128 and token by token gives the same cache bytes.
  - Snapshot: park and restore in q8 resumes bit for bit; an f16 snapshot is not offered to a q8 session (identity); a rebuild that moves layers between devices keeps the rows.
  - Quality gate of 4.7 per family (slow), its results recorded in decisions.md.
  - Speed: ctxbench f16 against q8 at 1K, 16K, 32K, alternating, three runs.
- **Honest injection**:
  - The invariant of section 5 enumerated: every agent of the catalog × contexts 8192 to 131072 × with and without a key: what the launch plan and the patch claim against `AgentWindow` and the server's `OutputFloor`.
  - `AgentsViewModel` with a fake host: Launch before the plan returns waits for it; a failed plan disables Launch (F1); a promise makes the next load ask for that context (F2); a load that breaks it raises the stale line; a shrink after Launch raises it for the launched agent (F4).
  - Server: a prompt of context - 10 tokens gets `context_length_exceeded` with the stated maximum on all three APIs; `/health.context`.
  - `AgentCompatTests`: a recorded Claude Code session replayed against a 32K server compacts before the hard error (after phase 0 records one).
- **App** (view-model): the Automatic choice resolves by the server switch; the card line and its fixes per `AgentFit`; the recommender's agent pick over a fake plan table (64K at 40 tok/s beats 16K at 80; `Slow` loses to `Ok`).

## 10. Tasks

Each phase is one or more commits that leave master working. Phase 0 writes no product code.

| | Task | Where | Check |
|---|---|---|---|
| **0** | **Measure** | | |
| 0.1 | q8 grouped attention kernel in GpuBench: keys/s and GB/s against f16 at 1K-64K, dense and sparse (H1) | `tools/GpuBench`, a copy of `attn_group.hlsl` | Go: ≥ 1.5× at 16K+, not slower at 1K |
| 0.2 | Quality probe: f16 against simulated q8 (quantize-dequantize at the write, CPU backend), with and without rotation, K only, V only, both; top-1, KL, needle, MTP acceptance | `dllm dev`, parity corpus | The table of 4.7 per family |
| 0.3 | Agents: where Claude Code compacts for a given window; what each agent's context field means; the compaction request's size | `tools/agent-probe.ps1`, new fixtures | Headroom and the per-agent field table of 5.1. Fields settled (5.6); Claude Code's threshold and the compaction size not measured |
| 0.4 | Prefill of the plan against ctxbench: fit the MoE term | `PlacementSolver` (estimate only), ctxbench | Within 25% at 8K-64K |
| **1** | **Honest injection** (independent of the rest; fixes F1-F5) | | |
| 1.1 | `AgentWindow`; `AgentEndpoint` built from it, no default context; per-agent field kind and `BasePromptTokens` | `Hosting`, `App.Core/Agents` | The invariant test; golden launch tables updated. Built, without `BasePromptTokens` (5.5) |
| 1.2 | Launch, Apply, Snippet await a plan; remove the 65536 fallback and the optimistic assignment in `UseLargerContextAsync` | `AgentsViewModel`, `ServerDashboardViewModel` | View-model tests F1, F3. Built |
| 1.3 | Server `OutputFloor`, the error's maximum, `/health.context`, the `serve` start line | `Hosting/Chat/ChatTurnBuilder`, `Server` | Server tests on the three APIs. Built (5.5) |
| 1.4 | Promise in `EngineHost`; broken-promise and launched-agent stale lines; manifest records the window | `Hosting/EngineHost`, `AgentsViewModel` | View-model tests F2, F4. Built, the promise in the app's `ShellViewModel` (5.5) |
| **2** | **The goal** | | |
| 2.1 | `ContextSize.AutoTarget`, parse and print; `LoadSettings` | `Runtime/ContextSize.cs`, `Hosting/LoadSettings.cs` | Parse tests |
| 2.2 | `EstimatedPrefillTokensPerSecond`, `AgentTurn` on `PlacementPlan` | `Planning/PlacementSolver*.cs` | 0.4's check as a slow test |
| 2.3 | `ChooseContext`: stage A, stage B over the non-KV variants, the fallback, `AgentFit`, the notes | `PlacementSolver.ChooseContext` | Planner tests of section 9 |
| 2.4 | `PlanSummary` fields, `dllm plan` text, `serve` default `auto:64K`, reference.md | `Hosting/PlanSummary.cs`, `Cli` | Golden plan texts |
| **3** | **App** | | |
| 3.1 | Settings choice and the Automatic rule | `App.Core` settings, Settings page | View-model test |
| 3.2 | Model card line and fixes; Agents strip and cards; plan dialog lines; localized strings (en, zh-Hans, zh-Hant, ja) | `ServerDashboardViewModel`, `AgentsViewModel`, views | View-model tests, screenshots |
| 3.3 | Recommender: agent plan per entry, **Best for agents**, the browse column | `Models/Recommender.cs` | Recommender tests |
| **4** | **KV q8** (only if 0.1 and 0.2 say go) | | |
| 4.1 | Row format and `KvLayerState` tag; `CpuKvLayer` and CPU attention | `Cpu/CpuAttention.cs`, `Model/Blocks.cs` | CPU parity, batch-split test |
| 4.2 | GPU: write kernels with FWHT and pack, `attn_group` `KV_I8` dense and sparse, `GpuKvLayer`/`GpuQsaKvLayer` sizes, growth | `Gpu/Shaders`, `Gpu/GpuBlocks.cs`, `GpuQsaKvLayer.cs` | Kernel tests, CPU = GPU |
| 4.3 | MTP head's KV; prefix cache park/restore; `SnapshotIdentity` field (coordinate with the tiers branch) | `Gpu/GpuMtpHead.cs`, `Runtime/PrefixCache` | Snapshot tests |
| 4.4 | Planner: session bytes and `DecodeAttentionBytes` by type; `kv-type` debug key; the KV variant in stage B and the 10% rule; plan text | `Planning`, `DebugKeys` | Planner tests; ctxbench A/B |
| 4.5 | Per-family gate results; `QuantizedKv` on for the families that pass; decisions.md | `Model` architectures, docs | 4.7's gate |
| **5** | **Later, each on evidence** | | |
| 5.1 | `K q8, V q4` behind the debug key | | Gate of 4.7 |
| 5.2 | A q8 variant of the per-head kernel (0.6B, Llama, Granite) | | Demand |
| 5.3 | Plain `auto` with q8 (contexts double under the 75% rule) | | User decision 3 |

Phases 1 and 2 are independent; 3 needs 2; 4 needs 2.3 for its planner part. Phase 1 is the smallest and fixes wrong numbers that ship today, so it goes first.

## 11. Decisions that need the user

1. **Defaults.** `dllm serve` defaults to `auto:64K`; the app's Automatic means `auto:64K` when the server is on at load and `auto` otherwise. The alternative is agents everywhere (simpler, but a chat-only user on a small card can lose speed up front) or opt-in everywhere (nobody finds it).
2. **Target 64K, minimum 32K, and the speed lines** (warn under 10 tok/s decode full or 200 tok/s prefill; refuse under 5 and 50). They decide when the planner crosses the cliff of section 2 and when it gives up.
3. **q8 automatic for agents** once a family passes its gate, f16 for plain `auto`. Automatic means outputs differ from today's on plans that need it; opt-in means the 8 GB case stays at 17-21 tok/s unless the user knows a debug key. And separately: whether plain `auto` should later use q8 too.
4. **Agents are told less than the real context** (`Advertised` = context minus a sixteenth) so their own compaction fits. The alternative is the real number and the hard error as the only trigger.
5. **The server refuses a prompt that leaves under 1024 tokens of output** instead of answering with a cut reply. A behaviour change for every API client, not only agents. *Decided 2026-12-13: yes, and no silent truncation anywhere (5.5).*
6. **A promise pins the context at load** even when free VRAM dropped since the agent was told: placement gives way, the number does not.
7. **The spelling** `auto:N`, against `--min-context N` or a purpose option (`--for agents`).

## 12. Considered and not proposed

- **A purpose option** (`--for agents|chat`). The only thing the purpose changes is the context goal; a second option that sets the context needs precedence rules against `--context`.
- **Raising plain `auto`** by dropping the 75% rule for everyone. It is the decision of 2026-12-12 and right for a chat that never fills the context only because on-demand KV made the empty cost zero; it is left alone here and would be a one-line change if the user wants one mode.
- **Growing the context after load.** The plan decides layers and reservations with the full context's KV; a later, larger context is a reload, and a reload drops what the agent was told.
- **Server-side truncation or summarising** of an over-long prompt. Agents manage their own context and expect the error; silent truncation breaks their accounting and the prefix cache.
- **KV of GPU layers in host RAM**, sparse attention or YaRN on dense models: section 3.3.
- **GGML `q8_0` blocks for KV.** Per-block scales cost a multiply per 32 values in the inner loop; one scale per head with rotation costs one per key.
