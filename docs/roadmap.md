# Roadmap and open questions

What is not built yet, what is undecided, and what was never checked. Each item names why it is open and where the
related design or measurement is; when an item is done, remove it here and describe the result in that document.
Within a section, items are ordered by expected value. Known limits of what exists are in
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

## Performance

- **MoE prefill under super-batches**: the kernel work ([decisions](decisions.md#expert-gemm-tiles-of-mixed-heights-one-quantization-per-sub-batch)) gave +5% at 16K on Qwen4-35B-A3B. From 2K to 16K the GPU now idles before `moe experts` for 6.7-8.2% of the time on Qwen4, 4.4-5.3% on Qwen3.5 and 0.8-1.0% on Qwen3-30B-A3B ([decisions](decisions.md#gpu-idle-time-in-moe-prefill-short-prompts-wait-for-uploads)). Untried, for long prefills of Qwen4 and perhaps Qwen3.5: route every sub-batch of a layer ahead, so the CPU sees the layer's experts at once and the passes have more pairs per expert. It needs a routing readback, a tile table and an input copy per sub-batch. Gate: ctxbench 16K +5% over today, KL < 1e-6 on `dllm dev parity --save`.
- **Leftovers of the decode route wait**: the hot-expert list ordered by the admission's decayed counts (and the counts saved with it), and the speculation table and the cold-step rule re-measured with today's cheaper misses and readback. What is left of the wait itself is one submission and one fence per Cache-mode MoE layer: the copies are gone where the calibration chooses `decode-readback=direct`, as on the RX 6800 ([decisions](decisions.md#decode-readback-no-copies-beats-fewer-copies)), and predication cannot remove it ([decisions](decisions.md#predication-cannot-pay-for-the-decode-route-wait)). Untested: `direct` on NVIDIA, Intel and integrated GPUs.
- **Long sparse prefill of Qwen4**: the sparse attention is now the largest QSA cost: from 64K to 128K, 5.3 s of `attn_group.hlsl` `SPARSE` against `qsa_score` 2.0 s and `qsa_select` 0.5 s (profiled; the indexer was 7.4 s before [token tiles and the two-read selection](decisions.md#qwen4s-qsa-indexer-token-tiles-queries-in-scalar-registers-a-two-read-selection)). Adjacent tokens share only about half their selections, so grouping tokens for a shared key list did not pay ([decisions](decisions.md#qwen4s-sparse-prefill-attention-stays-per-token)); left: scores in fp16 (dot2) if a parity argument holds. Fusing the prefill mixers was judged not worth it (0.5% of prefill wall time).
- **Expert upload rate**: short MoE prompts wait for it: the GPU idles before `moe experts` for 52-58% of a 497-token Qwen4 prompt and 38-50% of a 2K prefill ([decisions](decisions.md#gpu-idle-time-in-moe-prefill-short-prompts-wait-for-uploads)). One upload stream per layer gave Qwen4 +8% on that prompt, +7% to 2K and +2.5% to 16K, and Qwen3-30B-A3B about 2% on short prompts ([decisions](decisions.md#expert-uploads-one-stream-per-layer)); the GPU still idles for 53% of the prompt. The memcpy now runs at 10.1 GB/s in a first prompt and 11.4 past 2K, against about 14 GB/s on the copy queue. Left: the page faults of a first prompt (about one per 4 KiB), for example by mapping the expert pages after a load or keeping them in the working set. Gate: bench prefill +5%, output bit-exact. Copying straight from the experts' RAM through an existing heap reaches 13.9 GB/s against 11.1, but only from a RAM arena and through an API documented for diagnostics: not built, at most an opt-in for `expert-source=arena` if the project owner wants it ([decisions](decisions.md#copies-straight-from-system-memory-faster-not-built)).
- **CPU-expert prefill estimate**: about 2x high (Qwen3.5-35B-A3B at `hog-vram=12G` 68 tok/s measured against 120-136; Qwen4-35B-A3B at 10G, 1024, 78-84 against 167-171, partly its 35 GB file read from the SSD), which ranks CPU experts too well against a small cache. The small-cache refit left Qwen4-35B-A3B on a full card 8-13% low past 2K ([decisions](decisions.md#prefill-estimate)).
- **The MTP head on the CPU in long prefill**: it fills only the KV of the prompt's rows, 72-75% of the speed without speculation at 16K-127K (Qwen4-35B-A3B; [decisions](decisions.md#the-cpu-mtp-head-in-prefill-only-the-kv)). The rest (0.29 ms a token, mostly eh_proj) could run beside the GPU's next batch on its own CPU pool. The GPU head could skip the same work (`Fill` runs its whole layer), most of its 5%.
- **The MTP head's VRAM at long context**: over the first 32 tokens after a 64K-127K prompt, `--speculative auto` decodes 4-7% behind `off` (Qwen4-35B-A3B): those are cold plain steps, and the head with its KV holds VRAM the expert cache would use (285 of 2289 slots with the context full; [decisions](decisions.md#speculation-at-long-context-cpu-verify-misses-the-draft-kv-in-the-kv-share-cold-steps)). Lend the head's KV pages to the cache until speculation runs, or drop its resident experts there.
- **Hot-expert preload, first turn**: the first turn's decode of a new topic misses the 0.9 x warm target on Qwen3-30B-A3B (44 against 52 tok/s, about 0.85; Qwen4 about 0.9; [decisions](decisions.md#hot-expert-preload-after-a-load)): the cache holds half the experts or less, so its misses run on the CPU with the list as without it. What is left is the CPU side of the misses.
- **MoE prefill of short prompts in Cache mode**: about a third of the experts a 512-token batch uploads (Qwen4-35B-A3B) serve 4 tokens or fewer; the CPU could compute those from RAM in parallel, at the price of CPU numerics in prefill and of memory bandwidth the memcpy needs. A super-batch leaves almost no such experts, so this is for one-batch prompts only, and the upload rate item above goes after the same time without either cost: after it.
- **The 128K needle test** prefilled at 335-356 tok/s while one 127K `ctxbench` call prefilled 411 (Qwen4-35B-A3B, before super-batches): compare the two with `profile=cpu` (the test goes through the chat template, `Session.Sync` and the prefix cache's anchors) and find out why.
- **Cold calibration**: timed loops now sample after the compiles and 20 ms of work ([decisions](decisions.md#calibration-samples-start-after-the-compiles)). Left: confirm on the GPU that calibrations with an empty shader cache store the warm matvec rate (405-408 GB/s on the RX 6800); if not, the overlapping shader compiles are next, by starting them after the matvec.
- **Large buffers created late, near a full card**: the weights are packed in buffers of at most 64 MiB, the largest first ([decisions](decisions.md#weights-in-buffers-of-64-mib-the-largest-first)), and the KV cache grows in place in tiled buffers of 64 MiB heaps ([decisions](decisions.md#kv-cache-in-tiled-buffers)); nothing else measured on the RX 6800 is demoted at its creation, and the expert-cache pages placed in system memory beside another program's 4.4 GiB on 2026-12-21 ([decisions](decisions.md#prefill-batch-chosen-by-the-planner)) did not recur in the same setup on 2026-12-22. Left: the expert cache's pages of up to 1 GiB (created first; each page creation measured had 2.8 GiB or more free), and the sizes on another card (`dllm dev memory --step --segments`).
- **Prefill GEMM** (deferred): the int8 kernels reach a third of the int8 peak on the RX 6800 (register pressure caps the 128x128 tile at one group per CU). Left to try: double-buffered LDS, a repacked layout, the activation quantization fused into the RMSNorm. One-batch dense prefill is already about 1000 tok/s and dense long prompts are attention-bound, so look again only if GEMM is the bound at 32K.
- **Prefill stream for hybrid models** (deferred): the CPU layers of a Qwen3.5 or Qwen4 partial offload prefill on the CPU (the stream took Qwen3-8B at `hog-vram=12G` from 51 to 411 tok/s). It helps only Qwen3.5-9B on cards of 6 GB or less; the 35B hybrids are MoE, where prefill-only slots play its part.
- **Chunked DeltaNet prefill** for Qwen3.5 and Qwen4 (dropped on this hardware): the recurrence runs token by token within a batch (about 4-10% of the GPU time of Qwen3.5 prefill, 1.3% of Qwen4's wall time). Every known chunked kernel needs matrix units; only the reference exists ([`model-reference.md`](model-reference.md#chunked-form)).
- **Prefetch on a fast NVMe SSD** is unmeasured (the dev machine has a SATA SSD).

## Long context and sessions

- **q8 KV** (`--kv-type f16|q8`, one scale per token and KV head, own kernels only): halves KV VRAM and decode attention bytes. Measured on 2026-12-13, no speed gain on the MoE families and the top-1 gate failed everywhere ([decisions](decisions.md#kv-cache-as-int8-measured-not-built-yet)). Next, before any kernel: `dllm dev kvq` with a scale per 32 values and V rotated over 64; build kernels only if that reaches 98% top-1 and Qwen3-8B past 32K matters. The simulation (`kv-sim`, `dllm dev kvq`, `GpuBench attnq8`) stays while this item does.
- **YaRN** for Qwen3 beyond 32K and **context shift** (K re-rotation) for the server's `length` case, both opt-in, with parity against llama.cpp ([decisions](decisions.md#no-sparse-attention-for-dense-models-yarn-and-context-shift-last)). Context shift cannot apply to Qwen3.5 or Qwen4.
- **The disk prefix cache** ([`design-prefix-cache-tiers.md`](design-prefix-cache-tiers.md), phases A to C built): phase D (a pipelined read and upload, prefetch for queued requests, an idle preload, RAM entries by blocks) and phase E (the VRAM tier), each behind its measurement gate. Deferred: a restore here is 1.35 s of SATA read against 0.14 s of upload, so phase D needs an NVMe drive to show anything.
- **Qwen4 past 128K**: `--context auto` stops at 131072, the longest context the decode estimate was checked against; an explicit context runs further (384K: 35.7 tok/s at 200K and 29.7 at 300K, [decisions](decisions.md#kv-cache-in-tiled-buffers)). Before raising the ceiling: the estimate checked there, `qsa_select` and pool scoring profiled (64 MiB of pooled keys per layer). 1M tokens needs about 24 GiB of KV, more than the dev card.
- **Qwen4 tiered KV** (dropped for now): the raw indexer keys to host RAM would free about 10% of its KV VRAM, about 115 expert slots at 128K, under 1% of decode; a cold K/V tier only if consecutive tokens reuse their selected pools.

## Memory

Design: [`design-memory.md`](design-memory.md).

- **The layer rebuild** (opt-in, at a turn's start only: [decisions](decisions.md#layer-rebuild-only-at-a-turns-start)) fired only for dense weights demoted at load (Qwen3.5-0.8B at `hog-vram=13G`: 16.6 → 58.8 tok/s), a case the 64 MiB weight buffers removed ([decisions](decisions.md#weights-in-buffers-of-64-mib-the-largest-first)); a second process holding 12-14 GiB took cache pages and never demoted a high-class buffer. It stays off by default until a case where Windows demotes high-class buffers after the load, or another driver, needs it.
- **Shrink level 3** has not fired under real pressure (it needs the same high-class demotion as the layer rebuild; its release and restore are checked on the GPU by `PrefillStreamTests`; [design-memory.md](design-memory.md#43-how-to-shrink)). With `dllm dev hog --gib 4` or `--gib 8` running, `dllm serve` of Qwen3-30B-A3B prints `D3DKMT` in the `memory: governor on (...)` line and places no page in system memory, so the demoted case itself is covered by unit tests on the recorded numbers only.
- **Not tried**: `SetVideoMemoryReservation` for a process with no window, locking the RAM arena in memory. Deferred: each needs a pressure case that has hurt since the governor landed.
- **Not checked**: whether Windows always demotes a committed buffer whole, probe noise under a game at full GPU load, and whether demoted VRAM explains the RAM out-of-memory failures seen in the slow tests.

## Models

- **Next families**, ranked by use among the ones that change Qwen3's blocks least (2026-12-11): Ministral 3 / Mistral Small 3.2 (`mistral3`: YaRN, Llama 4 attention temperature scaling, the Tekken pre-tokenizer), then Phi-4-mini (`phi3`: fused QKV and gate/up, LongRoPE), then SmolLM3 and OLMo 2. Gemma 4 and gpt-oss (sliding window, sinks, soft-capping) are larger changes. DeepSeek is not planned. How: [`adding-an-architecture.md`](adding-an-architecture.md).
- **Images**: video input (and the audio placeholders of the Qwen4 template); windowed attention or tiling for images beyond `MaxTokens` (2116 tokens); a tiny Qwen4 mmproj for tests.
- **MoE files of Qwen2.5, Llama 3 and Granite**: only their dense blocks exist.
- **Dense Qwen4** (`qwen4`, no PLE, SwiGLU FFN): no checkpoint is released; llama.cpp already has the `n_expert == 0` branch.
- **Not verified**: ggml-org's separate Qwen4 MTP file; the older split tensor layout of `qwen4exp` (`hc_*_down` + `hc_*_inject`, `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`); Qwen4 token ids against its tiktoken reference encoder in edge cases.
- **Quant types without kernels**: IQ1_S, IQ1_M, TQ1_0, TQ2_0, NVFP4, and FP8 tensors with `.scale` companions.

## DirectML and other hardware

Decisions and evidence: [`decisions.md`](decisions.md#matrix-units-directml-metacommands-until-linalg-ships). The engine is tuned on one RDNA2 card, which has no matrix unit, so outside reports come first.

- **Kernel paths selected by measurement** (design.md, "Kernel paths"), for GPUs the engine is not tuned on. Built: the wave reduction, dense matvec shapes and wave sizes, attention wave sizes, int8 GEMMs per class, weight buffers, DeltaNet lanes, tile shapes, prefill attention and the DirectML GEMMs. Next:
  - a report from a real integrated GPU (the UMA plan and `weight-buffers=direct` have only run on WARP; [decisions](decisions.md#integrated-gpus-one-memory-pool-weights-read-in-place));
  - hardware reports (the tuning skill collects `dllm calibrate --full --json` and `dllm dev kernels` in each) turned into class priors and `AdapterDefaults` rows. A candidate that loses on the RX 6800 stays while a selector, a debug key or an adapter row can reach it and hardware it could help has not reported; it is deleted only when reports from every class it could help show that it wins on none, with the removal recorded in [`decisions.md`](decisions.md);
  - the submission knobs (`gpu-layers-per-submit`, `gpu-frame-spin-us`, the logits' spin) from a synthetic decode chain instead of the RX 6800's values;
  - the GPU upload heap on discrete cards with resizable BAR for expert cache pages and the prefill stream, as a selectable path with staging the default: correct on the RX 6800 but no faster there (11.3 GB/s against 11.0, [decisions](decisions.md#expert-pages-in-the-gpu-upload-heap-correct-no-faster-on-the-rx-6800)), so build it when a report of `GpuBench gpu-upload` from other hardware passes its gate;
  - `matvec-shape`, `matvec-wave` and `attn-wave` timed on real hardware: they were written for NVIDIA, Intel and RDNA3/4 without any such device, and the RX 6800's timings of `matvec-wave` and `attn-wave` are still to record in [decisions](decisions.md#matvec-shapes-and-wave-pins-as-candidates-for-other-gpus);
  - the same for the other families: wave sizes of the GEMM, expert and DeltaNet kernels, expert matvec shapes, GEMM profiles; the attention kernels' keys per tile, an occupancy limiter and the decode chunk target from the compute units.
  - an `expert-tiles` workload that follows a real prefill layer (passes of 24 experts, SwiGLU, quantization, uploads beside them) until it orders `mixed` and `mixed-small` as whole prefills do on the RX 6800; then `mixed-small` goes back to the 1.05 margin ([decisions](decisions.md#expert-gemm-tiles-of-mixed-heights-one-quantization-per-sub-batch)).
  - the same for `int8-gemm-tiles`: its workload rates `split16-long` between 0.7% faster and 3.8% slower than `split16` on the RX 6800, where real prefill is 1.2-2.0% faster, so only the prior and the 1.05 margin hold it (by 1.2 points in the worst run). The card slows by about 6% after some 0.2 s of load; a warm-up and 16 repetitions a sample gave a steady 1.012-1.015 for about 0.4 s a pass ([decisions](decisions.md#expert-gemm-tiles-of-mixed-heights-one-quantization-per-sub-batch)).
  - `split8` of `int8-gemm-tiles` timed on AMD too (+2.5% prefill on Qwen3.5-9B, -0.2% on Qwen3-8B on the RX 6800). That it changes the logits is no argument against it; its accuracy against the reference must be no worse than the default's. On Qwen4-35B-A3B it has KL mean 1.88e-2 and top-1 93.52% against 1.97e-2 and 93.65% for `split16`; check a second model, and that the workload does not choose it where prefill loses.
  - `lanes8` of `gdn-lanes` between a prompt batch and decode steps: on Qwen4-35B-A3B the KL after an out-of-place token had a slightly heavier tail than with `lanes4` (mean +0.037 ± 0.014 over 72 prompts; medians equal). Repeat it on several hundred independent prompts; a confirmed difference is weighed against the 0.4-0.5% of speed ([measured](decisions.md#a-prompt-batch-against-decode-steps-on-qwen4-35b)).
- **Prefill attention** on a GPU with matrix units (RDNA3/4, RTX, Arc): `dllm calibrate --selector attn-prefill` shows whether DirectML attention beats the tiled kernel anywhere (the RX 6800 times it at 0.69x, [decisions](decisions.md#directml-prefill-attention-only-where-the-attn-prefill-kernel-path-times-it-faster)).
- **DirectML prefill GEMM as kernel paths** (`dml-gemm`, `dml-gemm-q4`; the RX 6800 keeps `own`, DirectML 0.87x and 0.37x): reports from RDNA3/RDNA4, NVIDIA RTX and Intel Arc.
- **The `14G-dml-wins` golden plans**: DirectML attention's reservation comes out of the VRAM the plan leaves over, after the context and batch rules, which do not protect it. On a GPU where `attn-prefill` chooses `dml`, check whether a plan near those rules' thresholds flips its context or batch; the golden machine that assumes it picks the same context and batch as `14G` today.
- **An exact Q4_K graph** in `DmlLinear` from two GEMMs, as a benchmark first; then, if it wins on a matrix-unit card, a third DirectML GEMM path (the formula is in [decisions](decisions.md#directml-for-linear-layers-only-where-the-dml-gemm-kernel-paths-time-it-faster)).
- **`GpuBench dmlreport`**: real-model shapes for Qwen3, Qwen3.5 and Qwen4, accuracy columns, a report per adapter and driver; the small operators (MVN2, Swish, `TOP_K1`, depthwise convolution) once per vendor.
- **DirectML 1.15.4**: update the bundled DLL and re-run the evaluation.
- **LinAlg (Shader Model 6.10)**: when it nears retail, a WARP prototype of the Q4_K GEMM, then a run on a card with matrix units; FP8 weights.
- **Timestamp regions** of a single dispatch on other drivers: the calibration measures them (`CostModel.TimestampError`; 1% off on the RX 6800 for the matvecs it times, [decisions.md](decisions.md#kernel-paths-on-the-rx-6800-measured-todays-choices-kept)); no other GPU has reported one.

## App

Design: [`design-app.md`](design-app.md). Store items are under [Release](#release).

- **The server-centred window and the agent integration**: the Server page (live status, request log, Network access) and the Agents page (detection, Launch, Snippet, Apply config and Revert) are built ([`design-app.md`](design-app.md#15-as-built)). Left: running Grok and the persistent configurations (opencode 2, Crush, Kilo Code, Grok) against the server; the packaged app's breakaway launch (task 6.2).
- Tools: measure tool-call reliability per catalog model and decide whether small models get tools off by default; grammar-constrained tool arguments (a forced call forces only its opening); the prompt cost of the tool definitions per family.
- An AVX2/FMA check at launch with a message (today the load fails with the CPU reason).
- A guard after a crash during a load, so the same model does not load silently next time.
- A download confirmation with size, folder and free space; deleting downloaded models; Show plan and Open folder on library rows; listing paused downloads after a restart.
- The measured speed beside the estimate (stored as `measuredSpeed`, not shown); prompt speed on the cards once the planner estimates it.
- Disk-class detection for the download volume (always Unknown, so the HDD rule never fires) and an SSD measurement after the first download.
- Toasts for governor events, device loss and a port in use; the download percentage in the tray tooltip.
- A one-time notice for models that are not from the catalog.
- A remote catalog refresh (needs a hosting URL and a line in the privacy statement).
- Updates for an always-running tray app (`StoreContext` check, "Restart to update"), only if late updates prove a problem.
- Open questions: whether Store reviewers accept the app's content-policy position (a runtime with general models and a report path); whether `D3DKMTQueryStatistics` passes certification; Hugging Face rate limits for anonymous downloads; whether the recommendation thresholds (5 and 25 tok/s, the 0.8 factor) are right; whether the server needs an option to load the model when it starts.

## Engine and measurements

- **Expert hit curves** are fitted to one model per family, on one text and one machine ([decisions](decisions.md#expert-hit-rate-per-family-misses-clustered-by-layer)): refit on a second text from routing traces without the GPU (`--debug route-trace`, then `dllm dev expert-sim --slots N,N`), and on a second card and model when one reports.
- **The long-prompt table** in [design.md](design.md#performance-measured) was measured before decode copies moved to the copy queue (which decode 8-12% faster at 16K, [decisions](decisions.md#decode-copies-on-the-copy-queue)): re-measure its decode columns.
- **Fast-chunk timing** of `TiledAttentionTests`, `KernelSelectorParityTests`, `DmlGemmGpuTests` and `SuperBatchGpuTests`: whether they belong in the fast GPU chunk (needs the GPU).
- **`CpuProfiler.Enabled`** is still a process-wide static.

## Never re-checked

Findings of the 2026-12-09 reviews that were not checked again after their fixes:

- `dllm parity --batch 1` on the CPU decode path.
- GPU thread safety is documented, not asserted (the engine gate covers the public API).
- The low-severity items of the storage-tier, server and DirectML-attention reviews (nits on error paths and logging).
