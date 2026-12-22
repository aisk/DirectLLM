# Roadmap and open questions

What is not built yet, what is undecided, and what was never checked. Each item names where the related design is;
when an item is done, remove it here and describe the result in that document. Known limits of what exists are in
[`design.md`](design.md#known-limits).

## Decisions to make

| # | Question | Blocks |
|---|---|---|
| U2 | Store content-report address (the identity is assigned and the privacy policy is a text in Partner Center) | The Store submission ([Release](#release)) |
| U3 | Distribution besides the Store: a signed MSIX (certificate or signing service), a zip of the unpackaged build, or winget; and how the CLI ships (zip or `dotnet tool`) | The same |
| U4 | Keep bundling `DirectML.dll` for DirectML prefill attention and the DirectML GEMM candidates (`dml-gemm`, `dml-gemm-q4`), or drop it from the package | The package contents and notices |

## Release

- **Microsoft Store submission** ([`design-app.md`](design-app.md#8-microsoft-store)): Partner Center reserved the name (Store ID 9NBG99WDNF59) and its identity is in the manifest; the privacy policy is a text in the submission's Properties (the app's only outbound traffic is Hugging Face downloads and the opt-in web fetch tool; no telemetry) and the generative-AI disclosure is ticked there. The listings (en-US, zh-Hans, zh-Hant, ja), the IARC rating (3+) and the certification notes (which explain `runFullTrust`) are filled in; `tools\pack-msix.ps1 -Store` builds the upload. Left: a WACK run; a **Report content** action in the app (left out of the first submission); a `.msixupload` with symbols, which the dotnet CLI build does not produce.
- **Notification activation in the packaged app**: the manifest has no notification activation entry, so check that clicking a notification opens the window when the app runs from the MSIX.
- **Precompiled shaders**: the app ships `dxcompiler.dll` and `dxil.dll` so that the shaders compile on first use. Compiling them at build time would remove both DLLs and the first-run delay; variants chosen per adapter may make it impractical. Investigate before committing to it.

## Engine

- **`CpuProfiler.Enabled`** is still a process-wide static.
- **Expert hit curves** are fitted to one model per family, on one text and one machine: refit on a second text, card and model ([`decisions.md`](decisions.md#expert-hit-rate-per-family-misses-clustered-by-layer)).

## Performance

- **Prefill attention**: run `dllm calibrate --selector attn-prefill` on a GPU with matrix units (RDNA3/4, RTX, Arc) to see whether DirectML attention beats the tiled kernel anywhere.
- **Long sparse prefill of Qwen4**: the sparse attention is now the largest QSA cost: from 64K to 128K, 5.3 s of `attn_group.hlsl` `SPARSE` against `qsa_score` 2.0 s and `qsa_select` 0.5 s (profiled; the indexer was 7.4 s before [token tiles and the two-read selection](decisions.md#qwen4s-qsa-indexer-token-tiles-queries-in-scalar-registers-a-two-read-selection)). Adjacent tokens share only about half their selections, so grouping tokens for a shared key list did not pay ([decisions](decisions.md#qwen4s-sparse-prefill-attention-stays-per-token)); left: scores in fp16 (dot2) if a parity argument holds, and fusing the prefill mixers.
- **MoE prefill under super-batches** ([decisions](decisions.md#expert-copies-on-a-copy-queue-with-route-ahead)): the kernels are 85% of a profiled Qwen4-35B-A3B prefill now, so the GPU work is next: the expert GEMM tiles at the pairs per expert a 4096-token super-batch gives (`GpuKernels.ExpertGemmTile`, `GpuBench gemmtune` on the expert shapes), the tiles and splits of the hyper-connection projections (8192 → 260, 256 → 8192), and one activation quantization per sub-batch and input instead of one per pass. The CPU's resolve and memcpy (40% of the CPU's time) run behind them.
- **Expert upload rate**: the upload memcpy runs at 9-11 GB/s in the engine against 12.7-15.7 GB/s outside it, and is still most of a one-batch MoE prompt. Profile `ExpertUploader.Upload` (more experts per parallel copy, workers pulling pieces across batches, the mapped expert pages kept in the working set).
- **MoE prefill of short prompts in Cache mode**: about a third of the experts a 512-token batch uploads (Qwen4-35B-A3B) serve 4 tokens or fewer; the CPU could compute those from RAM in parallel, at the price of CPU numerics in prefill and of memory bandwidth the memcpy needs. A super-batch leaves almost no such experts, so this is for one-batch prompts only.
- **The MTP head on the CPU in long prefill**: it now fills only the KV of the prompt's rows, 72-75% of the speed without speculation at 16K-127K (Qwen4-35B-A3B, was 30%; [decisions](decisions.md#the-cpu-mtp-head-in-prefill-only-the-kv)). The rest (0.29 ms a token, mostly eh_proj) could run beside the GPU's next batch on its own CPU pool. The GPU head could skip the same work (`Fill` runs its whole layer), most of its 5%.
- **The MTP head's VRAM at long context**: over the first 32 tokens after a 64K-127K prompt, `--speculative auto` decodes 4-7% behind `off` (Qwen4-35B-A3B, RX 6800): those are cold plain steps, and the head with its KV holds VRAM the expert cache would use (285 of 2289 slots with the context full; [decisions](decisions.md#speculation-at-long-context-cpu-verify-misses-the-draft-kv-in-the-kv-share-cold-steps)). Lend the head's KV pages to the cache until speculation runs, or drop its resident experts there.
- **Prefill GEMM**: the int8 kernels reach a third of the int8 peak on the RX 6800 (register pressure caps the 128x128 tile at one group per CU). Left to try: double-buffered LDS, a repacked layout, the activation quantization fused into the RMSNorm.
- **Chunked DeltaNet prefill** for Qwen3.5 and Qwen4: the recurrence runs token by token within a batch (about 10% of prefill GPU time on Qwen3.5-0.8B; RX 6800). Only the reference exists ([`model-reference.md`](model-reference.md#chunked-form)).
- **Prefill stream for hybrid models**: the CPU layers of a Qwen3.5 or Qwen4 partial offload prefill on the CPU (the stream took Qwen3-8B at `hog-vram=12G` from 51 to 411 tok/s).
- **Decode expert misses**: admission of the background uploads, their memcpy after the CPU compute and their copies on the copy queue are built (Qwen4-35B-A3B decodes about 15% faster than before them on the bench prompt and 25% at 16K, the gains of the two steps compounded; [admission](decisions.md#decode-uploads-by-admission-after-the-cpu-compute), [copy queue](decisions.md#decode-copies-on-the-copy-queue)), and the planner prices them as they run (within 3.9% at the measured hit rate). An upload now costs 0.03-0.06 ms against a CPU miss's 0.11-0.16 ms. Next: the route wait (D). LRU eviction stays: no traced policy beat it by more than a point ([decisions](decisions.md#decode-expert-misses-the-uploads-cost-most-lru-stays)).
- **VRAM residency at the edge of the card**: Windows demotes once all processes hold about 14.5 GiB of the RX 6800's 15.95 (91%), past both the DXGI budget the plan reads before loading and the physically free bound; dense plans that fill the bound decode at a quarter of their estimate (Qwen3.5-0.8B at `hog-vram=13G` 17 tok/s, Qwen3.5-9B at 9000M 12.5 where the 31-layer plan does 23.7; [decisions](decisions.md#context-and-prefill-batch-weighed-on-a-short-turn)). A bound at 91% of the card fixed those and cut layers from plans that ran fine over it (KV and scratch a short prompt does not touch); find what Windows counts (touched bytes, priorities, the budget it lowers under pressure), check another card, then bound the plan by it. Meanwhile the layer rebuild plans with the demoted bytes left free and recovers both cases in one rebuild: measure turning `memory-rebuild` on by default.
- **CPU-expert prefill estimate**: about 2x high (Qwen3.5-35B-A3B at `hog-vram=12G` 68 tok/s measured against 120-136; Qwen4-35B-A3B at 10G, 1024, 78-84 against 167-171, partly its 35 GB file read from the SSD), which ranks CPU experts too well against a small cache. The small-cache refit left Qwen4-35B-A3B on a full card 8-13% low past 2K ([decisions](decisions.md#prefill-estimate)).
- **The 128K needle test** prefilled at 335-356 tok/s while one 127K `ctxbench` call prefilled 411 (Qwen4-35B-A3B, RX 6800, before super-batches): compare the two with `profile=cpu` (the test goes through the chat template, `Session.Sync` and the prefix cache's anchors) and find out why.
- **Planner headroom beside another program's VRAM**: with 4.4 GiB held by another program on the RX 6800, every load of the 35B MoE models had one or two expert-cache pages placed in system memory, which the memory governor then dropped and grew back ([decisions](decisions.md#prefill-batch-chosen-by-the-planner)): the physically-free bound and its margin did not keep the plan inside what Windows left resident.
- **Cold calibration**: a first `dllm calibrate` with an empty shader cache sometimes stores a low VRAM matvec bandwidth, which then drives every plan on the machine; the shader compiles overlap the cost model's GPU-timed measurements there, the first thing to rule out.
- **Prefetch on a fast NVMe SSD** is unmeasured.
- **Hot-expert preload**: the first turn's decode of a new topic misses the 0.9 x warm target on Qwen3-30B-A3B (44 against 52 tok/s, about 0.85; Qwen4 about 0.9; design.md, "Hot-expert preload"): the cache holds half the experts or less, so its misses run on the CPU with the list as without it. What is left is the CPU side of the misses.

## Long context and sessions

- **q8 KV** (`--kv-type f16|q8`, one scale per token and KV head, own kernels only): halves KV VRAM and decode attention bytes. Gate: KL against fp16 KV and the needle tests; measured on 2026-12-13, no speed gain on the MoE families and the top-1 gate failed everywhere ([decisions](decisions.md#kv-cache-as-int8-measured-not-built-yet)). Next, before any kernel: `dllm dev kvq` with a scale per 32 values and V rotated over 64; the simulation (`kv-sim`, `dllm dev kvq`, `GpuBench attnq8`) stays while this item does ([decisions](decisions.md#kv-cache-as-int8-measured-not-built-yet)).
- **Qwen4 tiered KV**: the raw indexer keys to host RAM first (10% of its KV VRAM), a cold K/V tier only if consecutive tokens reuse their selected pools.
- **The disk prefix cache** ([`design-prefix-cache-tiers.md`](design-prefix-cache-tiers.md), phases A to C built): phase D (a pipelined read and upload, prefetch for queued requests, an idle preload, RAM entries by blocks) and phase E (the VRAM tier), each behind its measurement gate.
- **YaRN** for Qwen3 beyond 32K and **context shift** (K re-rotation) for the server's `length` case, both opt-in, with parity against llama.cpp.
- **Qwen4 at 1M tokens**: profile `qsa_select` and pool scoring (64 MiB of pooled keys per layer) before claiming the context.

## Memory

Design: [`design-memory.md`](design-memory.md).

- **The layer rebuild** (opt-in, at a turn's start only: [decisions](decisions.md#layer-rebuild-only-at-a-turns-start)) never fired under real pressure on the RX 6800: a second process holding 12-14 GiB took cache pages and never demoted a high-class buffer. It needs a case where Windows demotes high-class buffers, a dense model under pressure, or another driver.
- **Shrink level 3** has not fired under real pressure (it needs the same high-class demotion as the layer rebuild; its release and restore are checked on the GPU by `PrefillStreamTests`). With another program holding 4.4 GiB, D3DKMT's layout check failed at load (kernel usage 8942 MiB against DXGI 9781 MiB, short by about the page Windows had just demoted); the check now allows DXGI's usage up to the kernel's usage plus demoted bytes and is repeated for 30 samples. With `dllm dev hog --gib 4` or `--gib 8` running, `dllm serve` of Qwen3-30B-A3B now prints `D3DKMT` in the `memory: governor on (...)` line; the load placed no page in system memory in those runs (the planner's physical bound), so the demoted case itself is covered by unit tests on the recorded numbers only.
- **Not tried**: `SetVideoMemoryReservation` for a process with no window, locking the RAM arena in memory.
- **Not checked**: whether Windows always demotes a committed buffer whole, probe noise under a game at full GPU load, and whether demoted VRAM explains the RAM out-of-memory failures seen in the slow tests.

## Models

- **Next families**, ranked by use among the ones that change Qwen3's blocks least (2026-12-11): Ministral 3 / Mistral Small 3.2 (`mistral3`: YaRN, Llama 4 attention temperature scaling, the Tekken pre-tokenizer), then Phi-4-mini (`phi3`: fused QKV and gate/up, LongRoPE), then SmolLM3 and OLMo 2. Gemma 4 and gpt-oss (sliding window, sinks, soft-capping) are larger changes. DeepSeek is not planned. How: [`adding-an-architecture.md`](adding-an-architecture.md).
- **MoE files of Qwen2.5, Llama 3 and Granite**: only their dense blocks exist.
- **Dense Qwen4** (`qwen4`, no PLE, SwiGLU FFN): no checkpoint is released; llama.cpp already has the `n_expert == 0` branch.
- **Not verified**: ggml-org's separate Qwen4 MTP file; the older split tensor layout of `qwen4exp` (`hc_*_down` + `hc_*_inject`, `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`); Qwen4 token ids against its tiktoken reference encoder in edge cases.
- **Quant types without kernels**: IQ1_S, IQ1_M, TQ1_0, TQ2_0, NVFP4, and FP8 tensors with `.scale` companions.
- **Images**: video input (and the audio placeholders of the Qwen4 template); windowed attention or tiling for images beyond `MaxTokens` (2116 tokens); a tiny Qwen4 mmproj for tests.

## DirectML and other hardware

Decisions and evidence: [`decisions.md`](decisions.md#matrix-units-directml-metacommands-until-linalg-ships). The engine is tuned on one RDNA2 card, which has no matrix unit.

- **Kernel paths selected by measurement** (design.md, "Kernel paths"), for GPUs the engine is not tuned on. Built: the wave reduction, int8 GEMMs per class, weight buffers, DeltaNet lanes, tile shapes, prefill attention and the DirectML GEMMs. Next:
  - a report from a real integrated GPU (the UMA plan and `weight-buffers=direct` have only run on WARP);
  - hardware reports (the tuning skill collects `dllm calibrate --full --json` and `dllm dev kernels` in each) turned into class priors and `AdapterDefaults` rows, and candidates that never win anywhere deleted;
  - the submission knobs (`gpu-layers-per-submit`, `gpu-frame-spin-us`, the logits' spin) from a synthetic decode chain instead of the RX 6800's values;
  - the GPU upload heap on discrete cards with resizable BAR (the RX 6800 has it) for expert cache pages and the prefill stream: the CPU writes VRAM directly instead of a staging copy, measurable here;
  - wave size per kernel family (`[WaveSize]` variants of the matvec, GEMM, attention, expert and DeltaNet kernels), matvec shapes and GEMM profiles as candidates; the attention kernels' keys per tile, an occupancy limiter and the decode chunk target from the compute units.
- **The `14G-dml-wins` golden plans**: DirectML attention's reservation comes out of the VRAM the plan leaves over, after the context and batch rules, which do not protect it. On a GPU where `attn-prefill` chooses `dml`, check whether a plan near those rules' thresholds flips its context or batch; the golden machine that assumes it picks the same context and batch as `14G` today.
- **DirectML prefill GEMM as kernel paths** (`dml-gemm`, `dml-gemm-q4`; the RX 6800 keeps `own`, DirectML 0.87x and 0.37x): reports from RDNA3/RDNA4, NVIDIA RTX and Intel Arc.
- **`GpuBench dmlreport`**: real-model shapes for Qwen3, Qwen3.5 and Qwen4, accuracy columns, a report per adapter and driver; the small operators (MVN2, Swish, `TOP_K1`, depthwise convolution) once per vendor.
- **An exact Q4_K graph** in `DmlLinear` from two GEMMs, as a benchmark first; then, if it wins on a matrix-unit card, a third DirectML GEMM path (the formula is in [decisions](decisions.md#directml-for-linear-layers-only-where-the-dml-gemm-kernel-paths-time-it-faster)).
- **DirectML 1.15.4**: update the bundled DLL and re-run the evaluation.
- **LinAlg (Shader Model 6.10)**: when it nears retail, a WARP prototype of the Q4_K GEMM, then a run on a card with matrix units; FP8 weights.
- **`gdn-lanes`** sits at the margin on the RX 6800: timed alone (`dllm calibrate --selector gdn-lanes`) lanes8 wins (17 against 19 µs), in a full run lanes4 stays.
- **Timestamp regions** of a single dispatch on other drivers: the calibration measures them (`CostModel.TimestampError`; 1% off on the RX 6800, [decisions.md](decisions.md#kernel-paths-on-the-rx-6800-measured-todays-choices-kept)); no other GPU has reported one.

## App

Design: [`design-app.md`](design-app.md). Store items are under [Release](#release).

- **The server-centred window and the agent integration**: the Server page (live status, request log, Network access) and the Agents page (detection, Launch, Snippet, Apply config and Revert) are built ([`design-app.md`](design-app.md#15-as-built)). Left: running Grok and the persistent configurations (opencode 2, Crush, Kilo Code, Grok) against the server; the packaged app's breakaway launch (task 6.2).
- An AVX2/FMA check at launch with a message (today the load fails with the CPU reason).
- A download confirmation with size, folder and free space; deleting downloaded models; Show plan and Open folder on library rows; listing paused downloads after a restart.
- A one-time notice for models that are not from the catalog.
- The measured speed beside the estimate (stored as `measuredSpeed`, not shown); prompt speed on the cards once the planner estimates it.
- Disk-class detection for the download volume (always Unknown, so the HDD rule never fires) and an SSD measurement after the first download.
- Toasts for governor events, device loss and a port in use; the download percentage in the tray tooltip.
- A guard after a crash during a load, so the same model does not load silently next time.
- A remote catalog refresh (needs a hosting URL and a line in the privacy statement).
- Updates for an always-running tray app (`StoreContext` check, "Restart to update"), only if late updates prove a problem.
- Tools: measure tool-call reliability per catalog model and decide whether small models get tools off by default; grammar-constrained tool arguments (a forced call forces only its opening); the prompt cost of the tool definitions per family.
- Open questions: whether Store reviewers accept the app's content-policy position (a runtime with general models and a report path); whether `D3DKMTQueryStatistics` passes certification; Hugging Face rate limits for anonymous downloads; whether the recommendation thresholds (5 and 25 tok/s, the 0.8 factor) are right; whether the server needs an option to load the model when it starts.

## Never re-checked

Findings of the 2026-12-09 reviews that were not checked again after their fixes:

- `dllm parity --batch 1` on the CPU decode path.
- GPU thread safety is documented, not asserted (the engine gate covers the public API).
- The low-severity items of the storage-tier, server and DirectML-attention reviews (nits on error paths and logging).
