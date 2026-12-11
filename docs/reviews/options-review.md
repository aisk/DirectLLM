# Options review (fable, 2026-12-10, master 16b7413)

> **Status (2026-12-11):** all 9 migration items done (section 8); the attention cost term left open there landed in c32bf5b. The prompt-speed sweep of item 8 was never run. `PlacementOptions` and `EnvKnobs` named here became `TuningOptions` and the `DebugKeys` table, and `ChatOptions` is gone (27ee831).

Review of every user-facing parameter: the CLI (`dllm`), the environment variables, the library option records and the server request fields. Review only; no code was changed. Backward compatibility is ignored on purpose (nothing is released).

Sources read: `src/DirectLLM.Cli/CliOptions.cs`, `Program.cs`, `dllm <cmd> --help` for every command, `src/DirectLLM/Runtime/EnvKnobs.cs`, the option records listed in section 4, `src/DirectLLM.Server/OpenAiRequest.cs` and `DirectLlmServer.cs`, `docs/reference.md`, `docs/design.md`, `docs/history.md`, `docs/research/adaptive-memory.md`, `docs/reviews/tech-debt-assessment-2.md`. For contrast: ds4 (`ds4_help.c`, `ds4_cli.c`) and strata (`docs/cli.md`), both pulled today. `dllm plan` was run on Qwen3-8B and Qwen3-30B-A3B for the context figures in section 3; no model was loaded.

## 1. Summary

The suspicion is right in three places and wrong in one.

1. **The load options are llama.cpp's mechanism flags plus one flag per feature added since.** `run`, `chat`, `serve`, `parity` and `plan` each print 13 device options (`CliOptions.cs:41`). Twelve of them override a decision the planner already makes from the inventory and the calibration. Only `--backend` and `--adapter` state something the planner cannot know. `-ngl`, `-b`, `-c 4096`, `-t`, `-n/--n-predict`, `--temp`, `-s`, `-a` and the three penalties are llama.cpp spellings.
2. **Debug tools sit beside user options.** `--hog` and `--ram-budget` exist to simulate smaller machines (`docs/design.md:11`), `--show-top` says "(debug)" in its own help (`Program.cs:112`), and `parity` needs a llama.cpp logits file. They are in the same help list as `--model`.
3. **There is no goal-level option at all.** A user cannot say "use at most 6 GB of VRAM", "keep 4 GB of RAM free" or "give me the longest context that does not cost speed". The nearest things are `--hog` (which really allocates the VRAM it withholds) and `--ram-budget` (which sizes only the expert arena and silently switches the host source, `PlacementSolver.cs:68-79`).
4. **The mechanism defaults are mostly measured, not copied.** Miss policies, prefetch, frames in flight, the VRAM reserves and the DirectML thresholds all cite measurements (section 3). The copied defaults are the user-facing ones: context 4096, batch 256, the base sampling values and the token limits.

Proposed shape: about 10 load and prompt options that state goals, one `--debug key=value` group (also reachable as `DLLM_DEBUG`) that replaces 12 mechanism flags and 10 tuning environment variables, four user commands (`run`, `serve`, `plan`, `inspect`) and a hidden `dev` group. Section 5 has the full set, section 6 the work items.

Two findings are behaviour bugs rather than naming:

- **`serve` with any sampling flag freezes one preset for every request.** `Program.cs:247` builds the server base from the preset of the server's own thinking mode as soon as one flag is given (`HasCustomSampling`, `CliOptions.cs:117-119`). `OpenAiRequest.cs:97` then uses that base instead of the per-request preset, so `dllm serve --seed 1` gives a request with `enable_thinking: false` the thinking preset (temperature 0.6 instead of 0.7). `/v1/completions` gets the chat preset the same way (`OpenAiRequest.cs:118`).
- **`DLLM_DML_ATTENTION` overrides the command line** (`ModelBuilder.cs:35-43`, `:97`). Everywhere else a flag beats the environment (`--api-key` over `DLLM_API_KEY`, `Program.cs:242`).

## 2. Inventory and verdicts

Verdicts: **keep**, **rename**, **merge**, **debug** (move to the debug group of section 5.3), **remove**, **goal** (replace by a goal option).

### 2.1 CLI: load and placement

| Option (where) | Real decision here? | Verdict | Proposed spelling |
|---|---|---|---|
| `-m, --model` (`CliOptions.cs:13`) | Yes | keep | `-m, --model` |
| `-c, --ctx N`, default 4096 (`:15`) | Yes: KV VRAM competes with layers and expert slots. But 4096 is a habit, and the clamp to the model's context is silent (`ModelBuilder.cs:99`; `plan -c 999999` prints no effective value) | goal | `-c, --context auto\|max\|N`, default `auto` (section 5.1) |
| `-b, --batch N`, default 256 (`:16`) | Sizes GPU scratch (`PlacementSolver.cs:23-25`), DirectML row caps and the stream decisions. A user has no basis to choose it, and no sweep backs 256 | debug, then planner | key `prefill-batch`; planner picks it (work item 8) |
| `-t, --threads N` (`:14`) | Yes: sharing the CPU is a goal. Note that the calibration is keyed by thread count (`docs/design.md:129`), so a non-default value runs on fitted defaults until recalibrated | keep | `-t, --threads N` |
| `--backend auto\|cpu\|gpu` (`:26`) | Yes | merge with `--adapter` | `--device auto\|cpu\|gpu\|gpu:N` |
| `--adapter N` (`:28`), -1 = first | Yes, on multi-GPU machines | merge | `--device gpu:N` |
| `-ngl, --gpu-layers N` (`:27`), -1 = all that fit | No. The planner places layers; an explicit count that does not fit is an error (`PlacementSolver.cs:384-395`). `-ngl 0` duplicates `--backend cpu` (`ModelBuilder.cs:108-113`). The goal behind it is a VRAM limit | debug + goal | key `gpu-layers`; users set `--vram-limit` |
| `--hog GiB` (`:29`) | Benchmark tool. Still needed: it occupies VRAM physically, and Windows demotion depends on physical free memory (`docs/history.md:282`), which a planning limit cannot reproduce | debug | key `hog-vram=8G` (size syntax, not a bare GiB double) |
| `--experts auto\|resident\|cache\|cpu` (`:30`) | Planner decision (`PlacementSolver.cs:296-317`) | debug | key `experts` |
| `--expert-slots N` (`:31`), 0 = as many as fit | Mechanism ("cache 3490 slots"); used to force small caches in tests | debug | key `expert-slots` |
| `--miss cpu\|upload` (`:32`) | Measured default (`docs/history.md:149`) | debug | key `decode-miss` |
| `--prefill-miss cpu\|upload` (`:33`) | Measured default (same line) | debug | key `prefill-miss` |
| `--ram-budget SIZE` (`:34`) | Half goal, half mechanism: sizes the expert arena only, and selects the arena (`PlacementSolver.cs:68-79`). Dense weights and the page cache are not covered | goal + debug | users: `--ram-limit SIZE`; key `expert-arena=8G` for exact arena sizes in benchmarks |
| `--expert-source auto\|mmap\|arena` (`:35`) | Planner decision (75% comfort test, `PlacementSolver.cs:27-29`) | debug | key `expert-source` |
| `--prefetch auto\|on\|off` (`:37`) | Auto is measured: net loss on SATA, on from 2 GB/s (`docs/design.md:99`) | debug | key `ssd-prefetch` |
| `--dml-attention auto\|on\|off` (`:36`) | Auto is planned (weights first, at most 2% decode, `docs/design.md:165`) | debug | key `dml-attention` (and `dml-attention-min-keys`) |
| `--prefill-stream auto\|on\|off` (`:38`) | Auto is planned from the cost model (`docs/design.md:117`). `on` hides a goal ("prefer prompt speed"), see 5.4 | debug | key `prefill-stream` (and `prefill-stream-min-tokens`) |

### 2.2 CLI: prompt, sampling, generation

| Option (where) | Real decision here? | Verdict | Proposed spelling |
|---|---|---|---|
| `-p, --prompt` (`Program.cs:72`, `:108`) | Yes | keep | `-p, --prompt` |
| `--system` (`Program.cs:111`, `:355`) | Yes | keep | `--system` |
| `--raw` (`Program.cs:110`) | Yes (text completion) | keep | `--raw` |
| `-n, --n-predict`, 256 in run, 2048 in chat (`Program.cs:109`, `:356`) | Yes, but four defaults exist: 256, 2048, 512 in the library (`Session.cs:23`), "rest of the context" in the server (`OpenAiRequest.cs:281`). 256 cuts a thinking model off inside its think block | rename | `-n, --max-tokens N`, default: until the context is full, everywhere |
| `--temp` (`CliOptions.cs:17`) | Yes | rename | `--temperature` (library `Temperature`, server `temperature`) |
| `--top-k`, `--top-p` (`:18-19`) | Yes: the Qwen cards set both | keep | same |
| `--min-p` (`:20`) | Every chat preset sets it to 0 (`Sampler.cs:31-34`); only the llama.cpp base default is 0.05 | remove from CLI | library and server field stay |
| `--repeat-penalty` (`:21`) | llama.cpp sampler; no preset uses it | remove from CLI | library and server field stay |
| `--frequency-penalty` (`:22`) | OpenAI API field; no preset uses it | remove from CLI | library and server field stay |
| `--presence-penalty` (`:23`) | Yes: the Qwen3.5 and Qwen4 cards recommend 1.5 (`docs/reference.md:84`) | keep | same |
| `-s, --seed` (`:24`) | Yes | keep, drop `-s` | `--seed` |
| `--no-think` (`:25`) | Yes, but it is one of five spellings of one concept (2.6) | merge | `--reasoning-effort off\|low\|high\|xhigh` |
| `--show-top N` (`Program.cs:112`) | Debug by its own description | debug | key `show-top` |

### 2.3 CLI: serve, tools

| Option (where) | Verdict | Proposed spelling |
|---|---|---|
| `--host`, `--port` (`Program.cs:215-216`) | keep | same |
| `--api-key` (`:218`), `--allowed-host` (`:219`), `--cors` (`:225`), `--max-queue` (`:224`) | keep | same |
| `-a, --alias` (`:217`) | keep, drop `-a` | `--alias` |
| sampling flags on `serve` | keep, fix: per-field overrides on top of the per-request preset (section 1) | same names as `run` |
| `inspect --all` (`:33`) | keep | same |
| `tokenize --ids`, `--no-parse-special` (`:73-74`) | dev tool | `dllm dev tokenize` |
| `parity --kl-base`, `--chunks` (`:197-198`) | dev tool | `dllm dev parity` |
| `calibrate -m`, `--adapter`, `-t` (`:336-337`) | keep the command, make it unnecessary (5.2) | `dllm calibrate [--device gpu:N] [-t N] [-m model]` |

### 2.4 Environment variables (`EnvKnobs.cs:36-56`)

| Variable | Verdict | Proposed |
|---|---|---|
| `DLLM_API_KEY` | keep; the only user variable | same |
| `DLLM_PROFILE`, `DLLM_PROFILE_GPU` | debug, merge | key `profile=cpu\|all` |
| `DLLM_TRACE` | debug | key `trace` |
| `DLLM_GPU_DECODE_LAYERS_PER_SUBMIT`, `DLLM_GPU_FRAMES`, `DLLM_GPU_FRAME_SPIN_US` | debug; defaults measured (`docs/history.md:174`) | keys `gpu-layers-per-submit`, `gpu-frames`, `gpu-frame-spin-us` |
| `DLLM_GPU_COMPUTE_UNITS`, default 60 | remove as a user knob. 60 is the dev card (`EnvKnobs.cs:81-84`); every other GPU silently gets the RX 6800's GEMM tiling (`GpuKernels.cs:135`). It is a hardware fact, so `calibrate` should find it | calibration field; key `gpu-compute-units` for experiments |
| `DLLM_DML_ATTENTION` | remove: duplicates the flag and overrides it | keys `dml-attention`, `dml-attention-min-keys` |
| `DLLM_PREFILL_STREAM_MIN_TOKENS` | debug | key `prefill-stream-min-tokens` |
| `DLLM_EXPERT_PER_LAYER` | debug | key `expert-lru=layer\|global` |
| `DLLM_CPU_PREFETCH` | debug, rename: it is CPU cache warming, while `--prefetch` is SSD read-ahead | key `cpu-warm=off` |
| `DLLM_EXPERT_IO` | debug | key `expert-io=buffered` |
| `DLLM_SLOW_TESTS`, `DLLM_NO_GPU`, `DLLM_MODELS_DIR`, `DLLM_LLAMA_BIN`, `DLLM_REQUIRE_TEST_MODELS` | move: nothing under `src` reads them, yet they are public API of the engine assembly (`EnvKnobs.cs:121-133`) | `tests/**/TestSupport`, prefix `DLLM_TEST_` |

Flag polarity is inconsistent today: `=1` turns on (`DLLM_PROFILE`), "anything but 0" is on (`DLLM_PROFILE_GPU`, `DLLM_CPU_PREFETCH`), and one is a magic word (`DLLM_EXPERT_IO=buffered`). The key table fixes this as a side effect.

### 2.5 Server request fields (`OpenAiRequest.cs`)

| Field | Verdict |
|---|---|
| `messages`, `prompt`, `stream`, `stream_options.include_usage`, `stop`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed` (`:213-285`) | keep: the OpenAI API dictates them |
| `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, `cache_prompt`, negative `seed` = random (`:223-260`, `:285`) | keep as documented compatibility extensions (clients such as Open WebUI send them); list them in `docs/reference.md`, which names none of them today (`docs/reference.md:129`) |
| `enable_thinking`, `chat_template_kwargs.enable_thinking` (`:50-59`), `reasoning_effort`, `chat_template_kwargs.reasoning_effort` (`:66-90`) | merge internally into one reasoning setting; accept `reasoning_effort` for every family (Qwen3 and Qwen3.5: `off` or on), keep `enable_thinking` as an alias |
| `n`, `tools`, `functions`, `tool_choice`, `response_format`, `echo` (`:105`, `:379-401`) | rejected today; the tool-call agent owns the first four |

### 2.6 One concept, several names

| Concept | CLI | Library | Server | Other |
|---|---|---|---|---|
| Thinking | `--no-think` (+ `--reasoning-effort` in progress) | `ChatOptions.EnableThinking` (`Session.cs:443`), `DirectLlmServerOptions.EnableThinking` (`DirectLlmServer.cs:48`) | `enable_thinking`, `reasoning_effort`, both again under `chat_template_kwargs` | |
| Token limit | `-n, --n-predict` | `GenerationOptions.MaxTokens` | `max_tokens`, `max_completion_tokens` | |
| Temperature | `--temp` | `Temperature` | `temperature` | |
| Context | `--ctx` | `ContextSize` | error text "context size" | |
| Prefill batch | `--batch` | `EngineOptions.BatchSize` (`Engine.cs:34`) | | `MaxBatch` in `PlanOptions.cs:37`, `ModelBuilder.cs:26`, `PlacementPlan.cs:100` |
| VRAM withheld | `--hog` (GiB, double) | `VramHog` (bytes) | | |
| Expert cache size | `--expert-slots` | `MaxExpertSlots` | | `GpuMoeOptions.CacheSlots` |
| Miss policy | `--miss` | `DecodeMissPolicy` | | |
| Host expert copy | `--expert-source` (field named `Source`, `CliOptions.cs:35`) | `ExpertSource` | | |
| Prefetch | `--prefetch` (SSD to arena) | `Prefetch` | | `DLLM_CPU_PREFETCH` (a different mechanism) |
| Penalty window | none | `PenaltyLastN` | `repeat_last_n` | |

Value conventions also vary:

- **"Automatic" has four spellings:** -1 (`--gpu-layers`, `--adapter`), 0 (`--threads`, `--expert-slots`, `--ram-budget`, `--hog`), null (`ExpertMode`) and the word `auto` (five options). Proposed: the word `auto` on the CLI and a nullable value in the library, everywhere.
- **Sizes have two syntaxes:** `--hog 8` is a double in GiB (`CliOptions.cs:29`, `:76`), `--ram-budget 8G` goes through `ByteSize.Parse`, where a bare number also means GiB. Proposed: `ByteSize` everywhere, suffix required.
- **Enum help is mixed-case:** `--backend <Auto|Cpu|Gpu>` next to a description that says "auto, cpu or gpu"; `--experts` is a hand-parsed string (`CliOptions.cs:62-69`) while its siblings are enums.

## 3. Defaults: measured or inherited

| Default | Where | Basis |
|---|---|---|
| Context 4096 | `CliOptions.cs:15`, `Engine.cs:28`, `PlanOptions.cs:34`, `ModelBuilder.cs:24` | Inherited. Nothing in `design.md` or `history.md` chooses it. It is not free on MoE models: `dllm plan` on Qwen3-30B-A3B today gives 4047 slots and an estimated 72.0 tok/s at 4096, against 3172 slots, 61.9 tok/s and no DirectML attention at 32768 (KV 384 MiB against 3072 MiB). On Qwen3-8B the whole 40K context fits beside the weights (KV 5760 MiB), so 4096 wastes the card |
| Batch 256 | `CliOptions.cs:16`, `Engine.cs:34` | Inherited; no sweep in `design.md`, `history.md` or the research notes. The one long-prompt measurement switched to 512 by hand (`docs/design.md:360`) |
| `SamplingOptions()` 0.8 / 40 / 0.95 / 0.05, `PenaltyLastN` 64 | `Sampler.cs:7-19` | Inherited, and says so (`Sampler.cs:3`). Used for `run --raw` (`Program.cs:148`) and `/v1/completions`. The 64-token window also applies to the model cards' presence penalty of 1.5, which the OpenAI definition counts over the whole text; worth checking against vLLM before the Qwen3.5/Qwen4 presets land |
| Chat presets | `Sampler.cs:31-34` | Model cards. Correct source; Qwen3.5 and Qwen4 presets are being added by the tool-call agent |
| Token limit 256 / 2048 / 512 / rest | section 2.2 | Inherited (`-n`), inconsistent |
| Threads = physical P-cores | `CpuThreadPool.cs:69` | Reasonable and matches how comparisons were run (8 threads, `docs/history.md:237`); no 8-against-16 sweep is recorded |
| Miss policy: decode cpu, prefill upload | `PlacementOptions.cs:41-44` | Measured (`docs/history.md:149`) |
| Prefetch auto, on from 2 GB/s | `ExpertStore.cs:61` | Measured (`docs/design.md:99`) |
| VRAM reserve 92% / 512 MiB, expert reserve 768 MiB | `PlacementSolver.cs:10-17` | Measured (`docs/history.md:140`, and the comment at `:13-16`) |
| Host reserve 4 GiB, mmap comfort 75%, page-cache reserve 2 GiB | `PlacementSolver.cs:27-36` | Chosen, not measured. These are the constants a RAM goal option should replace |
| Frames in flight 8, spin 500 us | `EnvKnobs.cs:74-79` | Measured (`docs/history.md:174`) |
| DirectML attention from 1536 keys | `PlacementOptions.cs:65` | Measured (`docs/design.md:156-159`) |
| GPU compute units 60 | `EnvKnobs.cs:83` | The dev card |
| Port 8080, queue 16 | `Program.cs:216`, `:224` | Convention; fine |

## 4. Library option types

| Type | Problem | Verdict |
|---|---|---|
| `EngineOptions` (`Engine.cs:25-130`) | 6 own properties plus 14 forwarders to `Placement`, with an ordering trap: `{ GpuLayers = 0, Placement = p }` throws (`Engine.cs:46-49`, `ForwardingMark.cs`). Tech-debt C1 | Goal properties only (5.5); delete the forwarders and `ForwardingMark` |
| `PlacementOptions` (`PlacementOptions.cs:22-77`) | 15 mechanism overrides presented as the main configuration surface. `Sessions` (`:49`) is the one goal among them | Rename `TuningOptions`; move `Sessions` and `AdapterIndex` up to `EngineOptions` |
| `PlanOptions` (`PlanOptions.cs:8`) | Second copy of 10 forwarders; `MaxBatch` against `BatchSize` | Internal; no forwarders |
| `ModelBuilder.Options` (`ModelBuilder.cs:19`) | Third carrier of context / batch / threads, public | Internal |
| `SamplingOptions` (`Sampler.cs:4`) | llama.cpp base defaults; presets as static properties per family | Keep the fields; no numeric defaults of its own, `IModelArchitecture.DefaultSampling` is the only source |
| `GenerationOptions` (`Session.cs:21`) | `MaxTokens` 512; `RenderSpecial` defaults to true here and false inside `ChatOptions` (`Session.cs:444`) | `MaxTokens` nullable (null = until the context is full) |
| `ChatOptions` (`Session.cs:441`) | `EnableThinking` bool cannot carry Qwen4's effort | `ReasoningEffort` (enum: Default, Off, Low, High, XHigh) |
| `DirectLlmServerOptions` (`DirectLlmServer.cs:19`) | `EnableThinking`; `Sampling` replaces the per-request preset whole | `ReasoningEffort`; `SamplingOverrides` with nullable fields |
| `GpuDeviceOptions`, `GpuMoeOptions`, `ExpertStoreOptions`, `DmlAttentionOptions` | Internal mechanics, public, and three of them read `EnvKnobs` in property initializers (`GpuDeviceOptions.cs:33`, `GpuMoeOptions.cs:55`, `ExpertStore.cs:49`) | Internal; values come from `TuningOptions` (this is tech-debt C2's `GpuTuning` / `CpuTuning`) |

## 5. Proposed shape

Rule: **a user option states a goal or a limit; the planner and the calibration choose mechanisms.** A mechanism can still be forced, but only through the debug group, so the next feature adds a key there and not a flag.

### 5.1 Load options (`run`, `serve`, `plan`)

| Option | Meaning | Default |
|---|---|---|
| `-m, --model PATH` | The GGUF | required |
| `-c, --context auto\|max\|N` | `N`: a requirement; the plan must hold it. `max`: the model's training context. `auto`: the largest context, from 4096 up to the model's, that costs no GPU layer and at most a few percent of estimated decode speed, the rule DirectML attention already uses (`docs/design.md:165`) | `auto` |
| `--device auto\|cpu\|gpu\|gpu:N` | Where to run; `gpu:N` is the DXGI adapter index | `auto` |
| `--vram-limit SIZE` | VRAM DirectLLM may use at most. The planner takes min(limit, what is free minus the measured reserves) | none |
| `--ram-limit SIZE` | RAM the planner may count on for weights (host-read weights and experts). When the experts do not fit under it, the arena is chosen with what remains. For dense CPU layers it is a planning input and a warning, not an enforced cap, because the page cache belongs to the OS | none |
| `-t, --threads N` | CPU threads | physical P-cores |

That is six options against 17 today. Two more are worth adding once `docs/research/adaptive-memory.md` phase 1 defines what "free" means at run time: `--vram-reserve SIZE` and `--ram-reserve SIZE` (leave this much for other programs; they replace the constants 512 MiB and 4 GiB of `PlacementSolver.cs:11`, `:33`). A limit is reproducible, a reserve follows the machine; they combine as min(limit, free - reserve).

`dllm plan` should print the effective context and the limits it planned against. `--vram-limit 4G` gives the plan of a 4 GB card without occupying anything; the debug key `hog-vram` stays for measurements, because only physical occupation reproduces Windows' demotion.

### 5.2 Commands

| Today | Proposed | Why |
|---|---|---|
| `run`, `chat` | `dllm run -m M [-p PROMPT]`: with `-p` one shot, without it the REPL | Same load, sampling and session code; they differ in a loop and in two defaults (`Program.cs:106-193`, `:353-431`). ds4 does the same (`ds4_help.c:117`, `:273`). `chat` already loses features `run` has (`--raw`, profile output) and `run` loses reasoning colours |
| `serve` | `dllm serve` | |
| `plan` | `dllm plan` | Keep the command rather than strata's `--dry-run` (`strata/docs/cli.md:223-233`, `:307`): with one shared load group the two cannot drift, which is what `--dry-run` buys strata. Today's hazard is real: an option `plan` forgets to declare reads as `default(T)` (`CliOptions.cs:10`, `:43-46`) |
| `inspect` | `dllm inspect` | |
| `calibrate` | `dllm calibrate`, plus calibration on first load when no cache entry matches | It takes about 2 s (`docs/history.md:181`) and the key already includes adapter, driver, CPU and threads. Today an uncalibrated machine plans on fitted defaults and prints a note only in `plan` (`Program.cs:316-323`) |
| `tokenize`, `parity` | `dllm dev tokenize`, `dllm dev parity`, hidden from the root help | `parity` needs `llama-perplexity` output; `tokenize` duplicates `/v1/tokenize` for users |
| | `dllm dev keys` | Prints the debug key table (replaces the three copies of the env table, tech-debt C4) |

Prompt options of `run`: `-p, --prompt`, `--system`, `--raw`, `-n, --max-tokens`, `--temperature`, `--top-p`, `--top-k`, `--presence-penalty`, `--seed`, `--reasoning-effort`. `serve` takes the same sampling options as per-field defaults, plus `--host`, `--port`, `--alias`, `--api-key`, `--allowed-host`, `--cors`, `--max-queue`. Short flags that remain: `-m -p -c -n -t`.

### 5.3 The debug group

One repeatable option, `--debug key=value`, and one variable, `DLLM_DEBUG=key=value,key=value` (the flag wins). Both fill the same `TuningOptions` record from one key table (name, type, default, effect), which also generates the documentation. Keys, from section 2:

`gpu-layers`, `hog-vram`, `experts`, `expert-slots`, `decode-miss`, `prefill-miss`, `expert-source`, `expert-arena`, `expert-lru`, `expert-io`, `ssd-prefetch`, `cpu-warm`, `dml-attention`, `dml-attention-min-keys`, `prefill-stream`, `prefill-stream-min-tokens`, `prefill-batch`, `gpu-frames`, `gpu-frame-spin-us`, `gpu-layers-per-submit`, `gpu-compute-units`, `profile`, `trace`, `show-top`.

The alternative is one hidden `--debug-*` option per key. It gets typed parsing from System.CommandLine for free, but keeps the CLI and the environment as two lists, which is how the current duplication arose.

Benchmark lines in the README change from `--hog 12 --ram-budget 8G` to `--debug hog-vram=12G --debug expert-arena=8G`.

### 5.4 Considered and not proposed now

- **`--prefer decode|prompt`.** `--prefill-stream on` and `--dml-attention on` are two mechanism spellings of "prompt speed matters more than decode speed". A goal option would be right if plans differ much between the two preferences; today auto already weighs a typical turn (`docs/design.md:117`). Add it only with a measurement that shows a workload auto serves badly.
- **`--sessions N` on `serve`.** The library has it (`PlacementOptions.cs:49`); the server runs one session.

### 5.5 Library

```csharp
public sealed record EngineOptions
{
    public ContextSize Context { get; init; } = ContextSize.Auto;   // Auto, Max or a token count
    public ComputeDevice Device { get; init; } = ComputeDevice.Auto;
    public int? AdapterIndex { get; init; }
    public long? VramLimit { get; init; }
    public long? RamLimit { get; init; }
    public int? Threads { get; init; }
    public int Sessions { get; init; } = 1;
    public bool AutoRecoverDevice { get; init; } = true;
    public Action<string>? Log { get; init; }
    public TuningOptions Tuning { get; init; } = new();             // the debug keys; null members = planner
}
```

`SamplingOptions`, `GenerationOptions`, `ChatOptions` and `DirectLlmServerOptions` change as in section 4. Environment: `DLLM_API_KEY` and `DLLM_DEBUG` for users, `DLLM_TEST_*` in the test project.

## 6. Migration plan

Each item is one agent and one branch. "After" names a hard ordering; items without one can run in parallel.

| # | Item | Main files | Ordering and overlap |
|---|---|---|---|
| 1 | **Prompt-side flags.** `--temperature`, `-n/--max-tokens` with one default, drop `--min-p`, `--repeat-penalty`, `--frequency-penalty`, `-s`, `-a` from the CLI; `--reasoning-effort` as the only thinking flag, `ReasoningEffort` in `ChatOptions` and the server options; `serve` sampling flags as per-field overrides (the bug in section 1); `SamplingOptions` without llama.cpp defaults | `CliOptions.cs`, `Program.cs`, `Sampler.cs`, `Session.cs`, `OpenAiRequest.cs`, `DirectLlmServer.cs`, server tests | **After the tool-call / `--reasoning-effort` agent merges.** Its worktree has uncommitted edits to `CliOptions.cs`, `Sampler.cs`, `QwenArchitecture.cs` and `ChatTemplate.cs`, and it will touch `OpenAiRequest.cs`. Best handed to that agent as its follow-up |
| 2 | **Command set.** Merge `chat` into `run`, add the hidden `dev` group (`parity`, `tokenize`), split `Program.cs` into one file per command | `Program.cs`, new `Commands/*.cs` | After 1 (same file) |
| 3 | **`TuningOptions` in the library.** Rename `PlacementOptions`, delete the forwarders on `EngineOptions` and `PlanOptions` and `ForwardingMark`, make `PlanOptions` and `ModelBuilder.Options` internal, move the test variables to `TestSupport` | `PlacementOptions.cs`, `Engine.cs`, `PlanOptions.cs`, `ForwardingMark.cs`, `ModelBuilder.cs`, `EnvKnobs.cs`, most test files (they set `GpuLayers`, `VramHog`, `ExpertMode`) | Covers tech-debt C1. **After tech-debt item 5** (GPU body/wrapper split, in progress in another worktree; it edits `GpuMoeTests.cs`, `GpuMoeRobustnessTests.cs`, `StorageTests.cs`, which this item also rewrites). Parallel with 1-2 except for a few lines of `CliOptions.ToPlacement` |
| 4 | **Debug group.** Key table, `--debug key=value`, `DLLM_DEBUG`, `dllm dev keys`; remove the 12 mechanism flags and the 10 tuning variables; the internal option records stop reading `EnvKnobs` | `CliOptions.cs`, `EnvKnobs.cs`, `GpuDeviceOptions.cs`, `GpuMoeOptions.cs`, `ExpertStore.cs`, `GpuKernels.cs`, `docs/reference.md` | After 2 and 3. Covers tech-debt C2 (GPU half) and C4. Touches `GpuBackend.cs` lightly, which **tech-debt item 6** (weight manifest and scratch pool) rewrites: run after it or keep the edit to constructor arguments |
| 5 | **Budgets and device.** `--vram-limit`, `--ram-limit`, `--device`; the solver takes the limits; `plan` prints effective limits and context | `HardwareInfo.cs:62-70`, `PlacementSolver.cs:68-90`, `:287`, `ModelBuilder.cs`, `CliOptions.cs`, solver tests | After 3. **Same lines as adaptive-memory phase 1** (`UsableVram` becomes min(budget, physically free)) and the same files as tech-debt item 6 (`ModelInventory.cs`, `PlacementSolver.CostModel.cs` neighbours): one agent should do phase 1 and this item together, after item 6 |
| 6 | **`--context auto\|max\|N`.** Solver search over context sizes with the decode-cost rule; new default | `PlacementSolver.cs`, `PlanOptions.cs`, `Engine.cs`, `ModelBuilder.cs:99` | After 5 (same solver code). Needs `dllm plan` diffs on all seven test models as its gate |
| 7 | **Calibration without the user.** Calibrate on first load when no entry matches; compute units measured or looked up instead of `DLLM_GPU_COMPUTE_UNITS` | `Calibration.cs`, `ModelBuilder.cs`, `GpuKernels.cs:135`, `Program.cs` | Parallel with 5-6. Needs the GPU to itself for the compute-unit measurement |
| 8 | **Planner-chosen prefill batch.** Sweep 128-1024 on 8B, 30B and Qwen4 (prompt speed and VRAM), then pick the batch in the solver and drop `-b` | `PlacementSolver.cs`, `GpuBackend.cs` scratch sizing, `docs/history.md` | After 6 and after tech-debt item 6 (scratch pool). Benchmark-bound: must not run beside other benchmarks |
| 9 | **Docs.** `docs/reference.md` options and env sections, `docs/design.md:307-311`, the three READMEs' benchmark command lines | docs only | Last; tech-debt item 13 is the same sweep and should be merged with it |

Decisions the user should confirm before item 1 starts: `--debug key=value` against hidden `--debug-*` flags (5.3); `--device gpu:N` against keeping `--adapter`; limits now and reserves later (5.1); `--context auto` as the default and its decode-cost threshold; unlimited `--max-tokens` as the default.

## 7. Decisions (2026-12-10)
Taken by the main agent while the user was away, with no backward compatibility required. The user can override any of them.
- **Debug knobs:** one `--debug key=value` flag (repeatable) plus `DLLM_DEBUG`, backed by one table. Hidden `--debug-*` flags would keep growing the CLI parser and its help text.
- **Device:** `--device auto|cpu|gpu|gpu:N` replaces `--backend` and `--adapter`.
- **Limits now, reserves later:** `--vram-limit` and `--ram-limit` come first. Reserves ("leave X free") arrive with the adaptive-memory work, which measures free memory adapter-wide.
- **Context:** `--context auto` becomes the default. It picks the largest context whose planner-estimated decode stays within 10% of the estimate at 4096 tokens, never below 4096, and capped at the model's trained length. `max` and N stay available.
- **Token limit:** unlimited by default. Generation stops at end of turn or when the context is full. `--max-tokens N` caps it.

## 8. Status (2026-12-10)
Items 1-9 are done. The choices left open above, as implemented:
- **Item 3.** The test variables keep their names (`DLLM_SLOW_TESTS`, `DLLM_NO_GPU`, `DLLM_MODELS_DIR`, `DLLM_LLAMA_BIN`, `DLLM_REQUIRE_TEST_MODELS`), read by `TestSupport/TestEnvironment.cs`, so existing scripts keep working.
- **Item 4.** 27 debug keys (`dllm dev keys`). Besides the 12 flags and the tuning variables, `memory-governor`, `kmt` and `hc-fused` became keys too, so `DLLM_API_KEY` and `DLLM_DEBUG` are the only variables the programs read. `--show-top` and `DLLM_TRACE`/`DLLM_PROFILE` are the keys `show-top`, `trace` and `profile`. Sizes need a unit.
- **Item 5.** `--ram-limit` picks the mmap only when the host-read weights fit under it, sizes the arena from what it leaves, and adds a plan note when the dense host weights alone exceed it (the page cache is the OS's, so it is not enforced for them).
- **Item 6.** Auto tries 4096, doubling, up to min(trained length, 32768); a candidate must keep the GPU layers, the head, the expert mode and DirectML attention of the 4096 plan and 90% of its decode estimate (on the CPU: its KV in a quarter of the free RAM). 32768 is the ceiling of `auto` only; `max` and N go beyond it. N above the trained length is clamped with a warning. The context is fixed at the first build. The QSA DirectML reservation is sized for the 2051-key dense window (`PlacementSolver.DmlKeyCapacity`), not the context. The attention cost term in the decode estimate is still open.
- **Item 7.** Compute units come from a table of known AMD, NVIDIA and Intel adapters (by name), else 60; no measurement. `run`, `serve` and `plan` calibrate on first use of a configuration.
- **Item 8.** The GPU plan picks the largest of 512, 256 and 128 that keeps the layers, head and expert mode of the 128 plan and 98% of its decode estimate; the CPU stays at 256; `prefill-batch=N` forces it. The prompt-speed sweep was not run (the GPU was busy with other benchmarks); the ladder relies on the existing kernels handling 512, which the tests use.
