# Roadmap and open questions

What is not built yet, what is undecided, and what was never checked. Each item names where the related design is;
when an item is done, remove it here and describe the result in that document. Known limits of what exists are in
[`design.md`](design.md#known-limits).

## Decisions to make

| # | Question | Blocks |
|---|---|---|
| U2 | Store content-report address (the identity is assigned and the privacy policy is a text in Partner Center) | The Store submission ([Release](#release)) |
| U3 | Distribution besides the Store: a signed MSIX (certificate or signing service), a zip of the unpackaged build, or winget; and how the CLI ships (zip or `dotnet tool`) | The same |
| U4 | Keep bundling `DirectML.dll` for the prefill-attention fallback, or drop it from the package | The package contents and notices |
| U7 | `memory-rebuild`: what evidence makes it the default, or whether to remove it | [Memory](#memory) |

## Release

- **Microsoft Store submission** ([`design-app.md`](design-app.md#8-microsoft-store)): Partner Center reserved the name (Store ID 9NBG99WDNF59) and its identity is in the manifest; the privacy policy is a text in the submission's Properties (the app's only outbound traffic is Hugging Face downloads and the opt-in web fetch tool; no telemetry) and the generative-AI disclosure is ticked there. The listings (en-US, zh-Hans, zh-Hant, ja), the IARC rating (3+) and the certification notes (which explain `runFullTrust`) are filled in; `tools\pack-msix.ps1 -Store` builds the upload. Left: a WACK run; a **Report content** action in the app (left out of the first submission); a `.msixupload` with symbols, which the dotnet CLI build does not produce.
- **Notification activation in the packaged app**: the manifest has no notification activation entry, so check that clicking a notification opens the window when the app runs from the MSIX.
- **Precompiled shaders**: the app ships `dxcompiler.dll` and `dxil.dll` so that the shaders compile on first use. Compiling them at build time would remove both DLLs and the first-run delay; variants chosen per adapter may make it impractical. Investigate before committing to it.

## Engine

- **`CpuProfiler.Enabled`** is still a process-wide static.
- **Expert hit curves** are fitted to one model per family, on one text and one machine: refit on a second text, card and model ([`decisions.md`](decisions.md#expert-hit-rate-per-family-misses-clustered-by-layer)).

## Performance

- **Prefill attention**: the tiled kernel (`attn_tile.hlsl`) is the default (`attn-tile=auto`), with dot2 scores and the `attn-tile-shape` selector; Qwen3-0.6B no longer plans DirectML attention. Next: wire `TiledSparseAttention` to Qwen4's QSA path, and time the tiled kernel against DirectML attention on GPUs where DirectML beats the grouped kernel (`DmlAttentionBeatsGroupedKernel`; auto now gives way to the tiled kernel there too).
- **Long sparse prefill of Qwen4**: share the selection across the tokens of a batch whose selections overlap (strata groups them); fuse the prefill mixers.
- **Super-batches** ([design](design.md#moe-expert-cache), `super-batch` debug key, auto by default since the device gates passed: [decisions](decisions.md#super-batches-on-by-default)): left: route-ahead (record the next sub-batch's attention and routing before resolving this one's experts, so the CPU's resolve and uploads overlap the GPU; the profile of Qwen4-35B-A3B at 16K still shows 26% resolve and 24% upload memcpy against 46% waiting for the GPU) and pre-staging the next layer's misses.
- **MoE prefill in Cache mode**: the uploads overlap the GEMMs, so the expert memcpy is what is left. About a third of the experts a 512-token batch uploads (Qwen4-35B-A3B) serve 4 tokens or fewer; the CPU could compute those from RAM in parallel, at the price of CPU numerics in prefill. A copy queue for the uploads gained 2% at 32K and is not used.
- **Prefill GEMM**: the int8 kernels reach a third of the int8 peak on the RX 6800 (register pressure caps the 128x128 tile at one group per CU). Left to try: double-buffered LDS, a repacked layout, the activation quantization fused into the RMSNorm.
- **Chunked DeltaNet prefill** for Qwen3.5 and Qwen4: the recurrence runs token by token within a batch (about 10% of prefill GPU time on Qwen3.5-0.8B; RX 6800). Only the reference exists ([`model-reference.md`](model-reference.md#chunked-form)).
- **Prefill stream for hybrid models**: the CPU layers of a Qwen3.5 or Qwen4 partial offload prefill on the CPU (the stream took Qwen3-8B at `hog-vram=12G` from 51 to 411 tok/s).
- **Route readback**: one sync per Cache-mode MoE layer, and resident prefill reads the ids back to build per-expert token lists.
- **The 128K needle test** prefills at 335-356 tok/s while one 127K `ctxbench` call prefills 411 (Qwen4-35B-A3B, RX 6800): find out why.
- **Prefetch on a fast NVMe SSD** is unmeasured.
- **Hot-expert preload** (`--hot-experts`, on by default): measured (design.md, "Hot-expert preload"). The time to the first token is shorter on both models (Qwen3-30B-A3B 0.6 s against 1.2 s with a warm page cache, 8.4 s against 14.3 s cold) and the first decode is as fast or faster (cold: 29 against 14 tok/s). The gate's decode target, 0.9 x warm, is missed on Qwen3-30B-A3B (44 against 52 tok/s for a new topic, about 0.85; Qwen4 31 against 34, about 0.9): the cache holds half the experts or less, so a new topic's decode misses about as often with the list as without it (89% against 88% hits; 92% in the second turn). Demoting short prefills' inserts did not change that; what is left is the CPU side of the misses.

## Long context and sessions

- **q8 KV** (`--kv-type f16|q8`, one scale per token and KV head, own kernels only): halves KV VRAM and decode attention bytes. Gate: KL against fp16 KV and the needle tests.
- **Qwen4 tiered KV**: the raw indexer keys to host RAM first (10% of its KV VRAM), a cold K/V tier only if consecutive tokens reuse their selected pools.
- **The prefix cache** (S6 of the app design): parking the conversations a request would evict in host RAM and restoring them on a match. Built ([`design-prefix-cache.md`](design-prefix-cache.md), section 14); the agents' background requests are no longer turned off at launch.
- **The disk prefix cache**: phases A to C of [`design-prefix-cache-tiers.md`](design-prefix-cache-tiers.md) are built (anchors, checksummed extents per model identity, the cost model, conversations on disk, the app's settings). Left: phase D (a pipelined read and upload, prefetch for queued requests, an idle preload, RAM entries by blocks) and phase E (the VRAM tier), each behind its measurement gate.
- **YaRN** for Qwen3 beyond 32K and **context shift** (K re-rotation) for the server's `length` case, both opt-in, with parity against llama.cpp.
- **Qwen4 at 1M tokens**: profile `qsa_select` and pool scoring (64 MiB of pooled keys per layer) before claiming the context.

## Memory

Design: [`design-memory.md`](design-memory.md).

- **The layer rebuild** (U7) never fired under real pressure on the RX 6800: a second process holding 12-14 GiB took cache pages and never demoted a high-class buffer. It needs a case where Windows demotes high-class buffers, a dense model under pressure, or another driver.
- **Shrink level 3** has not fired under real pressure (it needs the same high-class demotion as the layer rebuild; its release and restore are checked on the GPU by `PrefillStreamTests`). With another program holding 4.4 GiB, D3DKMT's layout check failed at load (kernel usage 8942 MiB against DXGI 9781 MiB, short by about the page Windows had just demoted); the check now allows DXGI's usage up to the kernel's usage plus demoted bytes and is repeated for 30 samples. With `dllm dev hog --gib 4` or `--gib 8` running, `dllm serve` of Qwen3-30B-A3B now prints `D3DKMT` in the `memory: governor on (...)` line; the load placed no page in system memory in those runs (the planner's physical bound), so the demoted case itself is covered by unit tests on the recorded numbers only. Idle unload in the app is not built.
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

- **Kernel paths selected by measurement**, for GPUs the engine is not tuned on. Done: device capabilities (`DeviceCaps`), wave-safe reductions, the WARP test lane, adaptive calibration loops that store slow rates as measured, engine and DirectML versions in the calibration key; the selector mechanism (design.md, "Kernel paths": candidates per decision, known-answer checks against the CPU, stages with a time budget, a per-adapter cache with source stamps and a crash guard, `kernel=` and `calibration=` keys, `dllm calibrate --full`, `dllm dev variants`, parallel shader compiles), with the wave reduction as its first selector; int8 or fp32 prefill GEMMs per weight class (`gemm-q4k`, `gemm-q6k`, `gemm-q8`) with the planner's GEMM rate following the chosen path, the DeltaNet lanes (`gdn-lanes`), compute units from the lane counts for adapters the table does not name, work budgets from the calibrated rates (attention budget, a 250 ms layer cap on the prefill batch, 5 ms decode submissions), a check of single-dispatch timestamp regions, UMA planning (one RAM pool for the GPU and the host, the stream off) and direct weight buffers on UMA adapters (`weight-buffers`: system memory the GPU reads, filled in place from the memory map or, with RAM tight, unbuffered file reads, chosen by a timed load and decode matvec). Measured on the RX 6800 (decisions.md, "Kernel paths on the RX 6800"): every selector keeps its prior, the parity theory passes on the GPU and on WARP, the direct weight buffers give the staged path's logits bit for bit on WARP, decode and prefill are unchanged. Next: a report from a real integrated GPU; then DirectML attention (after the tiled prefill attention kernel), the submission knobs from a synthetic decode chain, wave size per kernel family, matvec shapes and GEMM profiles as candidates; the GPU upload heap on discrete cards (a third `weight-buffers` candidate for expert cache pages and the prefill stream, measurable on the RX 6800).
- **DirectML prefill GEMM as kernel paths**: done in code (`dml-gemm` for F16 / F32 matrices, `dml-gemm-q4` for Q4_0 stored planar, each with a metacommands-off candidate as the A/B, the A/B in `dllm calibrate` and `dllm dev env`). Measured on the RX 6800: forced `kernel=dml-gemm:dml` and `kernel=dml-gemm-q4:dml` pass the parity bounds on F16 and Q4_0 Qwen3-0.6B (top-1 99.2% and 98.0%, mean KL 1.6e-5 and 2.6e-3), and `dllm calibrate --full` keeps `own` (DirectML 0.87x and 0.37x). Next: reports from RDNA3/RDNA4, NVIDIA RTX and Intel Arc.
- **`GpuBench dmlreport`**: real-model shapes for Qwen3, Qwen3.5 and Qwen4, accuracy columns, a report per adapter and driver; the small operators (MVN2, Swish, `TOP_K1`, depthwise convolution) once per vendor.
- **An exact Q4_K graph** in `DmlLinear` from two GEMMs (benchmark only).
- **DirectML 1.15.4**: update the bundled DLL and re-run the evaluation.
- **A per-adapter choice of DirectML attention** from a calibration pass, cached per adapter, driver and DirectML version, shown by `dllm plan`.
- **LinAlg (Shader Model 6.10)**: when it nears retail, a WARP prototype of the Q4_K GEMM, then a run on a card with matrix units; FP8 weights.
- **Calibration time**: done. `dllm calibrate --full --reset` 17.8 -> 8.8-9.3 s with an empty shader cache, `--full` 8.9 -> 4.4 s warm on the RX 6800, choices unchanged (design.md, "Kernel paths"). What is left warm is mostly GPU timing and DirectML graph compiles (the DirectML selectors 1.1 s). `gdn-lanes` sits at the margin: timed alone (`--selector gdn-lanes`) lanes8 wins (17 against 19 µs, also before these changes), in a full run lanes4 stays.
- **Timestamp regions** of a single dispatch on other drivers: the calibration now measures them (`CostModel.TimestampError`); the RX 6800's own value is still to be read from a `dllm calibrate` run.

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
