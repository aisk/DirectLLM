# Roadmap and open questions

What is not built yet, what is undecided, and what was never checked. An item says what is left, why it matters and
the gate it has to pass; the measurements behind it are in [`decisions.md`](decisions.md). When an item is done or
dropped, remove it here and record the result there. Within a section, items are ordered by expected value. Known
limits of what exists are in [`design.md`](design.md#known-limits).

## Decisions to make

| # | Question | Blocks |
|---|---|---|
| U2 | Store content-report address | The **Report content** action ([Release](#release)) |
| U3 | Distribution besides the Store and NuGet: a signed MSIX (certificate or signing service), a zip of the unpackaged build, or winget | Releases outside the Store |
| U4 | Keep bundling `DirectML.dll` for DirectML prefill attention and the DirectML GEMM candidates (`dml-gemm`, `dml-gemm-q4`), or drop it from the package | The package contents and notices |

## Release

- **Microsoft Store follow-ups**: a **Report content** action in the app (waits for U2); a `.msixupload` with symbols, which the dotnet CLI build does not produce.
- **Notification activation in the packaged app**: the manifest has no notification activation entry. Check that clicking a notification opens the window when the app runs from the MSIX.
- **Precompiled shaders**: compiling at build time would remove `dxcompiler.dll`, `dxil.dll` and the first-run delay. Variants chosen per adapter may make it impractical; investigate before committing to it.

## Performance

- **Route a whole layer ahead in long MoE prefills**: the GPU idles before `moe experts` for 7-8% of a Qwen4-35B-A3B prefill from 2K to 16K ([decisions](decisions.md#gpu-idle-time-in-moe-prefill-short-prompts-wait-for-uploads)). Routing every sub-batch of a layer first would show the CPU all its experts at once and give the passes more pairs per expert; it needs a routing readback, a tile table and an input copy per sub-batch. Gate: ctxbench 16K +5%, KL < 1e-6 on `dllm dev parity --save`.
- **Expert upload rate**: short MoE prompts wait for it (the GPU idles for 53% of a 497-token Qwen4 prompt, [decisions](decisions.md#expert-uploads-one-stream-per-layer)). Left: the page faults of a first prompt (about one per 4 KiB), for example by mapping the expert pages after a load or keeping them in the working set. Gate: bench prefill +5%, output bit-exact. Copying straight from the experts' RAM is faster but rests on a diagnostics API ([decisions](decisions.md#copies-straight-from-system-memory-faster-not-built)): at most an opt-in, if the project owner wants it.
- **CPU experts in one-batch MoE prefills**: about a third of the experts a 512-token batch uploads (Qwen4-35B-A3B) serve 4 tokens or fewer; the CPU could compute those from RAM in parallel, at the price of CPU numerics in prefill and of memory bandwidth the memcpy needs. After the upload rate item, which goes for the same time without either cost.
- **Leftovers of the decode route wait**: order the hot-expert list by the admission's decayed counts (and save them with it); re-measure the speculation table and the cold-step rule with today's cheaper misses and readback; test `decode-readback=direct` on NVIDIA, Intel and integrated GPUs ([decisions](decisions.md#decode-readback-no-copies-beats-fewer-copies)).
- **Long sparse prefill of Qwen4**: sparse attention is the largest QSA cost past 64K (5.3 s of 64K to 128K, against 2.5 s for the indexer). Left to try: scores in fp16 (dot2), if a parity argument holds; grouping tokens did not pay ([decisions](decisions.md#qwen4s-sparse-prefill-attention-stays-per-token)).
- **Qwen4-35B-A3B between a 6 GiB and a 3 GiB limit** falls from 464 to 25 tok/s of prefill to 1K, Qwen3-30B-A3B only from 540 to 349 ([decisions](decisions.md#cpu-experts-in-prefill-four-tokens-at-a-time)). Separate the two suspects: 58 slots for 40 layers, and experts read from the SSD.
- **`experts=cpu` in a GPU build**: the experts of a 1K prefill took 10.8 s against 7.9 s in the CPU-only build (Qwen3-30B-A3B). Suspected: only a CPU-only model's pool binds its workers to cores (`cpu-pin`). Compare a GPU build with its pool bound.
- **The MTP head in long prefill**: the GPU head still runs its whole layer (`Fill`) where the KV would do, most of its 5%. The CPU head costs 25-34%, and stays only beside CPU layers and with `on` ([decisions](decisions.md#no-cpu-draft-head-beside-a-gpu-trunk)).
- **The speculative estimate is too kind to the CPU head**: `auto` counts as the larger of plain and speculative decoding, where the CPU head measured below plain. To repair, before any plan is chosen by estimated speculative speed: `CpuDraftSeconds` and `VerifyStepShare` for the CPU head, and a fixed cost per decoded token while it is loaded.
- **The MTP head's VRAM at long context**: in the first 32 tokens after a 64K-127K prompt, `--speculative auto` decodes 4-7% behind `off`, because the head and its KV hold expert slots ([decisions](decisions.md#speculation-at-long-context-cpu-verify-misses-the-draft-kv-in-the-kv-share-cold-steps)). Lend the head's KV pages to the cache until speculation runs, or drop its resident experts there.
- **First turn after a hot-expert preload**: a new topic decodes at about 0.85 of the warm speed on Qwen3-30B-A3B, against a target of 0.9 ([decisions](decisions.md#hot-expert-preload-after-a-load)). What is left is the CPU side of the misses.
- **The 128K needle test** prefilled at 335-356 tok/s where one 127K `ctxbench` call reached 411 (Qwen4-35B-A3B, before super-batches). Compare the two with `profile=cpu`: the test goes through the chat template, `Session.Sync` and the prefix cache's anchors.
- **Expert-cache pages near a full card**: the last buffers of up to 1 GiB that Windows could place in system memory. Every creation measured had 2.8 GiB or more free; the sizes on another card are unknown (`dllm dev memory --step --segments`).
- **NVMe drives** (the dev machine has a SATA SSD): the gain of the SSD prefetch, and of reads past the page cache, unbuffered or through DirectStorage. `GpuBench disk-upload` compares the latter with today's paths; set DirectStorage's staging size once per process (setting it again gave wrong data). Build it when reports show a gain.
- **Prefill stream for hybrid models** (deferred): the CPU layers of a Qwen3.5 or Qwen4 partial offload prefill on the CPU. It would help only Qwen3.5-9B on cards of 6 GB or less.

## Long context and sessions

- **q8 KV as more than an option** (`--kv-type q8`, off by default): it halves the KV rows, and on an RX 6800 decode at 32K is 4% to 69% faster on the three models measured, but it picks another top token than fp16 more often than the gate allows ([decisions](decisions.md#kv-cache-as-int8-an-option-off-by-default)). Left: the quality of the built kernels on Qwen3-8B, Qwen3-30B-A3B, Qwen3.5-35B-A3B and Muse Glimmer (measured on Qwen3-0.6B, Qwen3.5-9B and Qwen4-35B-A3B only, at 4K and 16K); the rest of the quality gate (32K; draft acceptance of the MTP head on families other than Qwen4, where q8 and fp16 gave the same), then an `auto` that takes q8 where a family passes. Agent tasks went as well with q8 as with fp16 on Qwen3.5-9B and Qwen4-35B-A3B, with well-formed tool calls, in a small sample; missing there are fp16 against itself, thinking and the other models. The simulation (`kv-sim`) has no part in that, since `dllm dev kvq --variants type:q8` measures the real rows; it stays only to weigh formats without kernels (K or V alone, a scale per 32 values). `GpuBench attnq8` stays: it times the real kernels, and the planner's prices come from it.
- **q8 KV where it is slow or not measured**: by the kernels alone, decode attention with q8 takes 1.2 to 1.4 times as long as with fp16 on Qwen3-30B-A3B and 1.4 to 1.6 times on Muse Glimmer; neither was run as a whole model. MoE and hybrid models were not measured on the CPU. Rows of two codings (q8 K beside fp16 V or the reverse) are never tiled, because one tile shape is wrong at 32 lanes on the RX 6800, probably a driver miscompile; no option asks for them today, but a 4-bit V would need it. Gate for a faster kernel: `GpuBench attnq8` not slower than fp16 from 8K keys on, for groups of 8 and 16 at head dim 128.
- **YaRN** for Qwen3 beyond 32K and **context shift** (K re-rotation) for the server's `length` case, both opt-in, with parity against llama.cpp ([decisions](decisions.md#no-sparse-attention-for-dense-models-yarn-and-context-shift-last)). Context shift cannot apply to Qwen3.5 or Qwen4.
- **The prefix cache** ([`design-prefix-cache.md`](design-prefix-cache.md#not-built)): faster disk restores (a pipelined read and upload, prefetch for queued requests, an idle preload) need an NVMe drive to show anything (1.35 s of SATA read against 0.14 s of upload here). RAM entries by blocks and prefixes in spare VRAM wait for swaps that are felt; a long conversation already stays in VRAM beside a short request ([held conversations](design-prefix-cache.md#held-conversations)), so the VRAM tier is left for three or more that take turns. Loose ends in the code: compacting the index at close drops the use statistics that other processes journalled since the load (an eviction merges them); `PrefixEntry.OnDisk` is never set, so a parked conversation that is also on disk does not leave RAM sooner (anchors do); the sightings behind the "seen twice" trigger are stored but no rule reads them; the 30-day limit covers only the loaded model's files, and only when a write makes room.
- **Long conversations saved and restored, end to end**: two of 85K and 63K tokens on Qwen4-35B-A3B came back after a restart in 6.1 and 4.7 s ([measured](decisions.md#disk-prefix-cache-on-by-default-conversations-included)). Left:
  - One of 100K tokens or more and a second one, within the announced time. The rules for 200K tokens (about 10 s on a SATA SSD) are derived, and the 85K one took 8.7 s where about 6 s were announced. Such a run writes several GiB, so it does not belong in the daily tests.
  - A conversation whose copy is over 1 GiB (from about 29K tokens there) never fits the writer's queue, so it reaches the disk only when it loses its place in RAM or at a clean exit: a crash loses it. Writing it on an idle engine, straight from the cache as T6 does, would close that.
  - The unload writes a parked copy that the live conversation already continues (132 MiB in that run).
- **KV first with a smaller expert arena** was only planned, never run on a GPU. Measure a cold 20K request on a 256K Qwen4-35B-A3B plan with an arena, with and without 512 MiB less of it (`expert-arena`): the estimate says 23% to 30% longer. Close to 0 means the worst-case price is wrong and conversations can get more RAM ([decisions](decisions.md#kv-first-the-hold-and-ram-from-the-experts-where-it-is-nearly-free)).
- **Long system prompts of Muse Glimmer on disk**: the disk cache stores whole prefixes, so a prompt over 7168 tokens (4096 where the plan shrank the reserve), whose sliding layers have dropped rows, is read again after a restart ([limits](design-prefix-cache.md#limits)). It would take a snapshot of the window's rows, as the anchors of recurrent states.
- **Qwen4 past 128K**: `auto:agents`, the default of `dllm serve`, now goes to 262144 ([decisions](decisions.md#context-for-code-agents-auton)). Left to check is its price at shorter lengths, from single runs against a 66972-token context: a 16K prefill at 1064 instead of 1304 tok/s and decode at 64K at 52.6 instead of 63.0, where the estimates are equal. Repeat them alternated with a warm file cache. Also open: the needle at 90% of a 250K prompt (10% and 50% pass), and the reading time (4.5 minutes for 250K here, 21 on Qwen3.5-35B-A3B), which a lost KV cache costs again. Plain `auto` still stops at 131072, although the estimate has since been checked at 250K (decode 14% too low, prefill 15% too high): decide whether to raise it. 1M tokens needs about 24 GiB of KV, and a profile of `qsa_select` and pool scoring first.
- **A cold KV tier in RAM for Qwen4**: measured and not built for a 16 GB card. Decode reuses its selected pools enough (a quarter of them holds 91-95% of the selections at 250K) and a shader reads the rest from RAM in 0.2 to 0.3 ms per token, but the 1300 expert slots it frees at 256K bought about 12% of decode (a rough figure, measured at 64K under a working-set limit), and prefill would pay an estimated 12% to 16% ([decisions](decisions.md#a-cold-kv-tier-for-qwen4-cheap-to-read-not-built)). Worth another look for cards of 12 GB or less at 128K and more: measure there first what the slots buy, beside q8 KV, and what one fetch per super-batch costs in prefill.
- **Where Claude Code compacts** for a given window, and the size of its compaction request, are not measured; they size the headroom agents are given ([decisions](decisions.md#agents-are-told-less-than-the-real-context-and-the-number-is-kept)).

## Memory

Design: [`design-memory.md`](design-memory.md).

- **The layer rebuild and shrink level 3** have not fired under real pressure: both need Windows to demote high-class buffers after the load, and it demoted cache pages or the other program's buffers instead. The rebuild stays off by default until a case or another driver needs it ([decisions](decisions.md#layer-rebuild-only-at-a-turns-start)).
- **Locking the RAM arena in memory** is not tried; it needs a pressure case that has hurt since the governor landed.
- **Not checked**: whether Windows always demotes a committed buffer whole, probe noise under a game at full GPU load, and whether demoted VRAM explains the RAM out-of-memory failures seen in the slow tests.

## Models

- **Next families**, ranked by use among the ones that change Qwen3's blocks least (2026-12-11): Ministral 3 / Mistral Small 3.2 (`mistral3`: YaRN, Llama 4 attention temperature scaling, the Tekken pre-tokenizer), then Phi-4-mini (`phi3`: fused QKV and gate/up, LongRoPE), then SmolLM3 and OLMo 2. Gemma 4 and gpt-oss are larger changes, though the sliding window, post norms and the logit cap exist since Muse Glimmer. DeepSeek is not planned. How: [`adding-an-architecture.md`](adding-an-architecture.md).
- **Images**: video input (and the audio placeholders of the Qwen4 template); windowed attention or tiling for images beyond `MaxTokens` (2116 tokens); a tiny Qwen4 mmproj for tests.
- **Speculation in the head's placement**: a partial offload that speculates (Qwen3.5-0.8B on cards under 1 GiB) would finish a short turn 1-7% sooner with the output head on the GPU; the choice counts plain decoding only ([decisions](decisions.md#output-head-beside-cpu-layers-the-estimates-decide)).
- **Muse Glimmer** ([design](design.md#muse-glimmer)), in order of value: images, a new encoder; the DFlash draft model ([decisions](decisions.md#muse-glimmer-text-only-no-dflash)). Not run: the Q8_0 file, and Muse Glimmer 1.0 with real weights.
- **MoE files of Qwen2.5, Llama 3 and Granite**: only their dense blocks exist.
- **Dense Qwen4** (`qwen4`, no PLE, SwiGLU FFN): no checkpoint is released; llama.cpp already has the `n_expert == 0` branch.
- **Not verified**: ggml-org's separate Qwen4 MTP file; the older split tensor layout of `qwen4exp` (`hc_*_down` + `hc_*_inject`, `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`); Qwen4 token ids against its tiktoken reference encoder in edge cases.
- **Quant types without kernels**: IQ1_S, IQ1_M, TQ1_0, TQ2_0, NVFP4, and FP8 tensors with `.scale` companions.

## DirectML and other hardware

The engine is tuned on one RDNA2 card, which has no matrix unit, so outside reports come first (the tuning skill collects them). Evidence: [`decisions.md`](decisions.md#matrix-units-directml-metacommands-until-linalg-ships).

- **Kernel paths selected by measurement** ([`design.md`](design.md#kernel-paths)), for GPUs the engine is not tuned on:
  - **Reports** (`dllm calibrate --full --json`, `dllm dev kernels`) turned into class priors and `AdapterDefaults` rows. Wanted most: integrated RDNA and Xe, RDNA3/4, NVIDIA RTX, Intel Arc. A candidate that loses on the RX 6800 stays while a selector, a debug key or an adapter row can reach it and hardware it could help has not reported; it is deleted only when reports from every class it could help show that it wins on none, with the removal recorded in [`decisions.md`](decisions.md).
  - **From the UHD Graphics 630 report** ([decisions](decisions.md#intel-uhd-graphics-630-correct-slower-than-its-cpu)): the abort in long kernel test runs, repeated with a newer Intel driver and with the memory watched; why DirectML attention beats the own kernels 4.3x there; a layer rebuild under RAM pressure on UMA, which no test covers (`LayerRebuildTests` scripts dedicated memory and skips there).
  - **`matvec-shape`, `matvec-wave` and `attn-wave`** timed on the hardware they were written for (NVIDIA, Intel, RDNA3/4), and the RX 6800's timings of the last two recorded ([decisions](decisions.md#matvec-shapes-and-wave-pins-as-candidates-for-other-gpus)). Then the same for the other families: wave sizes of the GEMM, expert and DeltaNet kernels, expert matvec shapes, GEMM profiles, the attention kernels' keys per tile, an occupancy limiter and the decode chunk target from the compute units.
  - **The submission knobs** (`gpu-layers-per-submit`, `gpu-frame-spin-us`, the logits' spin) from a synthetic decode chain instead of the RX 6800's values.
  - **The GPU upload heap** on discrete cards with resizable BAR, as a selectable path with staging the default. It is no faster on the RX 6800 ([decisions](decisions.md#expert-pages-in-the-gpu-upload-heap-correct-no-faster-on-the-rx-6800)); build it when a report of `GpuBench gpu-upload` passes its gate.
  - **Workloads that follow real prefill** for `expert-tiles` (passes of 24 experts, SwiGLU, quantization, uploads beside them) and `int8-gemm-tiles`, until they order the RX 6800's candidates as whole prefills do; `mixed-small` then goes back to the 1.05 margin ([decisions](decisions.md#expert-gemm-tiles-of-mixed-heights-one-quantization-per-sub-batch)).
  - **`split8` of `int8-gemm-tiles`** timed on AMD too (+2.5% prefill on Qwen3.5-9B, -0.2% on Qwen3-8B; its accuracy on Qwen4-35B-A3B is no worse than the default's). Check a second model's accuracy, and that the workload does not choose it where prefill loses.
  - **`lanes8` of `gdn-lanes` between a prompt batch and decode steps**: its KL had a slightly heavier tail than `lanes4`'s on 72 prompts ([decisions](decisions.md#a-prompt-batch-against-decode-steps-on-qwen4-35b)). Repeat it on several hundred independent prompts; weigh a confirmed difference against the 0.4-0.5% of speed.
- **DirectML on a GPU with matrix units** (RDNA3/4, RTX, Arc): whether `dllm calibrate --selector attn-prefill` chooses DirectML attention anywhere, and `dml-gemm` / `dml-gemm-q4` DirectML's GEMMs. The RX 6800 times them at 0.69x, 0.87x and 0.37x.
- **The `14G-dml-wins` golden plans**: DirectML attention's reservation comes out of the VRAM the plan leaves over, after the context and batch rules, which do not protect it. On a GPU where `attn-prefill` chooses `dml`, check whether a plan near those rules' thresholds flips its context or batch.
- **An exact Q4_K graph** in `DmlLinear` from two GEMMs, as a benchmark first; then, if it wins on a matrix-unit card, a third DirectML GEMM path (the formula is in [decisions](decisions.md#directml-for-linear-layers-only-where-the-dml-gemm-kernel-paths-time-it-faster)).
- **`GpuBench dmlreport`**: real-model shapes for Qwen3, Qwen3.5 and Qwen4, accuracy columns, a report per adapter and driver; the small operators (MVN2, Swish, `TOP_K1`, depthwise convolution) once per vendor.
- **DirectML 1.15.4**: update the bundled DLL and re-run the evaluation.
- **LinAlg (Shader Model 6.10)**: when it nears retail, a WARP prototype of the Q4_K GEMM, then a run on a card with matrix units; FP8 weights.
- **Timestamp regions** of a single dispatch on other drivers: the calibration measures them (`CostModel.TimestampError`), and no GPU but the RX 6800 has reported one.

## App

Design: [`design-app.md`](design-app.md). Store items are under [Release](#release).

- **Agents, not run yet**: Grok, DeepSeek Harness and the persistent configurations of opencode 2, Crush, Kilo Code and Grok against the server; launching an agent from the packaged app.
- **Desktop apps of the agents**: importing the file into Claude Desktop, and whether it takes an `http://127.0.0.1` address; the detection of Claude Desktop's package on a PC that has it; a warning for a Codex `profile` in the user's file, which may override the default that Connect writes.
- **Context for agents** ([design](design.md#agent-context-in-the-app)): a plan summary before the first Launch of an unloaded model; an Agents column in the model browser and **Best for agents**, which only `dllm recommend` shows. `PlanSummary.AgentModels` (other models for a plan that does not suit agents) is printed but never filled: fill it or remove it.
- **Tools**: measure tool-call reliability per catalog model and decide whether small models get tools off by default; grammar-constrained tool arguments (a forced call forces only its opening); the prompt cost of the tool definitions per family.
- **Failures at start**: an AVX2/FMA check at launch with a message (today the load fails with the CPU reason); a guard after a crash during a load, so the same model does not load silently next time.
- **Models page**: a download confirmation with size, folder and free space; deleting downloaded models; Show plan and Open folder on library rows; listing paused downloads after a restart; the measured speed (stored as `measuredSpeed`) and the estimated prompt speed on the cards; a one-time notice for models that are not from the catalog.
- **Disk class of the download volume** (always Unknown, so the HDD rule never fires) and an SSD measurement after the first download.
- **Notifications**: toasts for governor events, device loss and a port in use; the download percentage in the tray tooltip.
- **To decide**: whether Quit and the tray's Stop ask while requests run, as the Server page's Stop does; whether the app logs requests to `app.log`; an in-app notice that answers are AI-generated (Store policy 11.16; only the listing says so).
- **The smoke run** builds only the Server page, not every page.
- **Unused code**: no agent sets `LaunchNeedsConfig` or `LaunchWarning` in `AgentDefinition`.
- **A remote catalog refresh** (needs a hosting URL and a line in the privacy statement).
- **Updates for an always-running tray app** (`StoreContext` check, "Restart to update"), only if late updates prove a problem.
- **Open questions**: Hugging Face rate limits for anonymous downloads; whether the recommendation thresholds (5 and 25 tok/s, the 0.8 factor) are right.

## Engine and measurements

- **Expert hit curves** are fitted to one model per family, on one text and one machine ([decisions](decisions.md#expert-hit-rate-per-family-misses-clustered-by-layer)): refit on a second text from routing traces without the GPU (`--debug route-trace`, then `dllm dev expert-sim --slots N,N`), and on a second card and model when one reports.
- **Cold kernel timings**: `AdaptiveTiming.SecondsPerRep` does not settle the device before its samples, on purpose ([decisions](decisions.md#calibration-samples-start-after-the-compiles)), so a small kernel reads up to 0.6 us high in a cold run. No test compares a cold with a warm reading.
- **The long-prompt table** in [design.md](design.md#performance-measured) was measured before decode copies moved to the copy queue: re-measure its decode columns.
- **Fast-chunk timing** of `TiledAttentionTests`, `KernelSelectorParityTests`, `DmlGemmGpuTests` and `SuperBatchGpuTests`: whether they belong in the fast GPU chunk (needs the GPU).
- **`CpuProfiler.Enabled`** is still a process-wide static.
- **Never re-checked** after the reviews of 2026-12-09: `dllm parity --batch 1` on the CPU decode path; GPU thread safety, which is documented but not asserted (the engine gate covers the public API).
