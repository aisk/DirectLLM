# Documentation

## Using DirectLLM

| File | What it is |
|---|---|
| [`app.md`](app.md) | The desktop app's user guide: first run and the recommendations, getting models, model folders, chatting, conversations, settings, the server and tray, logs, troubleshooting |
| [`reference.md`](reference.md) | Build, tests, CLI commands and options, environment variables, HTTP server, the desktop app's files and arguments, MSIX packaging, library API, source layout |

## How it works

| File | What it is |
|---|---|
| [`design.md`](design.md) | The current architecture: goals, module map, block seam, storage tiers, planner, GPU kernels, MoE cache, runtime, hosting and the chat pipeline, server, CLI, testing, the current performance numbers, known limits |
| [`history.md`](history.md) | The project log: the original v1 design, review decisions, and the notes and measurements of each phase |
| [`spike-results.md`](spike-results.md) | Phase 0 GPU spike on the RX 6800: matvec variants, uploads, own GEMM vs DirectML, TDR and timing |
| [`spike-raw-rx6800.md`](spike-raw-rx6800.md) | Raw output of the spike run |

## Extending DirectLLM

| File | What it is |
|---|---|
| [`adding-an-architecture.md`](adding-an-architecture.md) | Adding a model family: the `IModelArchitecture` members, config, blocks, manifest, tokenizer, chat template, sampling, tests and catalog |
| [`adding-a-quant-type.md`](adding-a-quant-type.md) | Adding a GGML quant type: where support is decided, the CPU dequantization and dot, the GPU matvec, GEMM and expert kernels, golden data and parity |

## Research

Each research note starts with a Status block: what shipped, what changed from the note's plan, what is still open. The bodies are kept as written.

| File | What it is |
|---|---|
| [`research/gui-design.md`](research/gui-design.md) | The desktop app as built: decisions and their reasons, how the build differs from the proposal, what is not built (Store identity, privacy URL, report address), a short history and screenshots |
| [`research/adaptive-memory.md`](research/adaptive-memory.md) | Adaptive memory budgets: the memory governor, residency priorities, the elastic expert cache and RAM arena, rebuilding with fewer GPU layers |
| [`research/long-context.md`](research/long-context.md) | Long context: `--context auto`, KV and attention costs, the long-context plan |
| [`research/tool-use.md`](research/tool-use.md) | Tool use in the app and CLI chat: a proposal, declined (the app stays a chat bot; agents connect to `dllm serve`), kept for its model-fit and security notes |
| [`research/vision.md`](research/vision.md) | Image input: mmproj files, preprocessing, the CPU and GPU vision encoders |
| [`research/next-models.md`](research/next-models.md) | Next model families and quant types, ranked by structural change; the dense families Qwen2.5, Llama 3 and Granite |
| [`research/dml-opportunities.md`](research/dml-opportunities.md) | Where DirectML could still beat the own kernels: re-evaluation and plan |
| [`research/llama-cpp-reference.md`](research/llama-cpp-reference.md) | llama.cpp reference notes: GGUF, quant formats, Qwen3, tokenizer, sampling |
| [`research/qwen35.md`](research/qwen35.md) | Qwen3.5: architecture, Gated DeltaNet math and chunked form, what llama.cpp does, DirectLLM's recurrent state / rewind design, the GPU plan |
| [`research/qwen4-models.md`](research/qwen4-models.md) | Qwen4: release status, models, GGUF sources and sizes, template changes |
| [`research/qwen4-llamacpp.md`](research/qwen4-llamacpp.md) | Qwen4 in llama.cpp: hyper-connections, QSA, n-gram embedding, GGUF keys and tensors, the answers from the real 35B file, GPU plan |
| [`research/qwen4-ds4.md`](research/qwen4-ds4.md) | Qwen4 in ds4 cross-checked against llama.cpp, and the GPU kernel mapping |
| [`research/naivediffusion-dml.md`](research/naivediffusion-dml.md) | How NaiveDiffusion uses D3D12 and DirectML |
| [`research/strata-ds4.md`](research/strata-ds4.md) | Notes on strata and ds4 (placement planner, session sync, expert lookahead) |

## Reviews

Each review starts with a Status line counting the items that are done.

| File | What it is |
|---|---|
| [`reviews/tech-debt-assessment-3.md`](reviews/tech-debt-assessment-3.md) | The current tech-debt assessment (2026-12-11): hosts, engine seams, tests, docs, release readiness, the waves and the decisions for the user |
| [`reviews/tech-debt-assessment-2.md`](reviews/tech-debt-assessment-2.md) | Tech-debt assessment 2 (2026-12-10) |
| [`reviews/tech-debt-assessment.md`](reviews/tech-debt-assessment.md) | Tech-debt assessment 1 (2026-12-09) |
| [`reviews/options-review.md`](reviews/options-review.md) | Every user-facing option: CLI, environment variables, library records, server fields |
| [`reviews/dml-evaluation.md`](reviews/dml-evaluation.md) | DirectML against the own kernels, per operation and weight format |
| [`reviews/cpu-path-review.md`](reviews/cpu-path-review.md) | CPU path: sampler, tokenizer, thread pool, GGUF validation |
| [`reviews/gpu-foundation-review.md`](reviews/gpu-foundation-review.md) | GPU foundation from the phase 0 spike |
| [`reviews/gpu-phase2-review.md`](reviews/gpu-phase2-review.md) | GPU phase 2: TDR, VRAM planning, error paths |
| [`reviews/storage-tiers-review.md`](reviews/storage-tiers-review.md) | RAM and SSD tiers |
| [`reviews/moe-phase4-review.md`](reviews/moe-phase4-review.md) | MoE phase 4 |
| [`reviews/perf-robustness-review.md`](reviews/perf-robustness-review.md) | Performance and robustness merge |
| [`reviews/perf-round-review.md`](reviews/perf-round-review.md) | DML attention and GEMM tiling / split-K |
| [`reviews/low-vram-review.md`](reviews/low-vram-review.md) | Prefill streaming and prefill-only expert slots on small cards |
| [`reviews/qwen35-cpu-decode-review.md`](reviews/qwen35-cpu-decode-review.md) | Qwen3.5 (CPU and GPU phase 2) and the CPU decode pass |
| [`reviews/refactor-review.md`](reviews/refactor-review.md) | The refactor round |
| [`reviews/server-review.md`](reviews/server-review.md) | The HTTP server |
