# Documentation

```
README.md                    what DirectLLM is, what it supports, how fast it is, how to start (also zh-CN, ja)
docs/
  app.md                     the desktop app's user guide
  reference.md               build, tests, CLI commands and options, debug keys, environment, HTTP server, library
  design.md                  the engine's architecture and the reasons for it
  design-app.md              the desktop app's architecture
  design-memory.md           the memory governor: what Windows reports and how the engine adapts
  design-prefix-cache.md     the prefix cache: parking conversations in host RAM instead of re-reading them
  design-prefix-cache-tiers.md  its disk tier (built; the VRAM tier is not): long prompts kept across restarts, one eviction policy
  design-agent-context.md    a context goal for code agents (built but the quantized KV): auto:64K, what agents are told
  model-reference.md         GGUF and the supported model families as checked against llama.cpp
  adding-an-architecture.md  how to add a model family
  adding-a-quant-type.md     how to add a GGML quant type
  decisions.md               the main decisions and the measurements behind them
  roadmap.md                 what is not built yet, open decisions, unchecked items
  history.md                 the project log, phase by phase
  images/                    screenshots used by the README and app.md
```

## Using DirectLLM

| File | What it is |
|---|---|
| [`app.md`](app.md) | The desktop app: first run and the recommendations, getting models, model folders, chatting, tools, conversations, settings, the server and tray, logs, troubleshooting |
| [`reference.md`](reference.md) | Build and tests, CLI commands and options, debug keys, environment variables, the HTTP server, the desktop app's files and arguments, MSIX packaging, the library API, the source layout |

## How it works

| File | What it is |
|---|---|
| [`design.md`](design.md) | The engine: goals, module map, block seam, storage tiers, planner, GPU kernels, MoE expert cache, runtime, model families, image input, LoRA, speculative decoding, chat pipeline, server, CLI, testing, measured performance, known limits |
| [`design-app.md`](design-app.md) | The desktop app: decisions and their reasons, main window, landing screen and recommendations, catalog and downloads, tray mode, packaging, hosting, persistence, Microsoft Store requirements |
| [`design-memory.md`](design-memory.md) | Adaptive memory: why the DXGI budget is not enough on Windows, the signals, the read probe, how the expert cache and the RAM arena shrink and grow back, residency priorities, the layer rebuild |
| [`design-prefix-cache.md`](design-prefix-cache.md) | The prefix cache, as designed and built (section 14): why one KV prefix is not enough for agents, what llama.cpp does, parked prefixes in host RAM, the park and restore rule, recurrent-state checkpoints, the memory plan, tests and the task list |
| [`design-prefix-cache-tiers.md`](design-prefix-cache-tiers.md) | The prefix cache's tiers, the disk tier built (section 18; the VRAM tier and RAM entries kept by blocks are not): a disk tier that keeps long agent prompts across restarts, block-chained prefixes and recurrent-state anchors, one score for VRAM, RAM and disk, the file layout and validity key, the restore cost model, privacy, tests and the task list |
| [`design-agent-context.md`](design-agent-context.md) | Agent-grade context, built except the quantized KV cache: why `--context auto` is too small for code agents, the `auto:N` goal and what the planner gives up to reach it, speed minimums on decode and prefill, a quantized (q8) KV cache, telling agents exactly the window the server accepts, the app's and the recommender's part, numbers for 16, 8 and 6 GB, tests and the task list |
| [`model-reference.md`](model-reference.md) | GGUF format and block layouts, tokenizer and sampling defaults, Qwen3, Qwen3.5 (Gated DeltaNet), Qwen4 (hyper-connections, QSA, n-gram embedding, MTP), the Qwen3-VL vision encoder |

## Extending DirectLLM

| File | What it is |
|---|---|
| [`adding-an-architecture.md`](adding-an-architecture.md) | Adding a model family: the `IModelArchitecture` members, config, blocks, manifest, tokenizer, chat template, sampling, tests and catalog |
| [`adding-a-quant-type.md`](adding-a-quant-type.md) | Adding a GGML quant type: where support is decided, the CPU dequantization and dot, the GPU matvec, GEMM and expert kernels, golden data and parity |
| [`../.agents/skills/tune-for-my-hardware`](../.agents/skills/tune-for-my-hardware/SKILL.md) | Tuning the per-adapter defaults on your hardware and contributing the measurements |

## Why it is this way

| File | What it is |
|---|---|
| [`decisions.md`](decisions.md) | The main decisions with the measurements that still justify them: D3D12 with own kernels and DirectML only where it wins, long context, speculation, the option set, the app's tools, prior art |
| [`roadmap.md`](roadmap.md) | Open decisions, release work, planned engine and model work, items never checked |
| [`history.md`](history.md) | The project log: the original v1 design, the review decisions, the notes and measurements of each phase, the features that followed |
