# Documentation

| File | What it is |
|---|---|
| [`reference.md`](reference.md) | How to use it: build, tests, CLI commands and options, environment variables, HTTP server, library API, source layout |
| [`design.md`](design.md) | The current architecture: goals, module map, block seam, storage tiers, planner, GPU kernels, MoE cache, runtime, server, CLI, testing, the current performance numbers, known limits |
| [`history.md`](history.md) | The project log: the original v1 design, review decisions, and the notes and measurements of each phase |
| [`spike-results.md`](spike-results.md) | Phase 0 GPU spike on the RX 6800: matvec variants, uploads, own GEMM vs DirectML, TDR and timing |
| [`spike-raw-rx6800.md`](spike-raw-rx6800.md) | Raw output of the spike run |
| [`research/llama-cpp-reference.md`](research/llama-cpp-reference.md) | llama.cpp reference notes: GGUF, quant formats, Qwen3, tokenizer, sampling |
| [`research/qwen35.md`](research/qwen35.md) | Qwen3.5 (issue #1): architecture, Gated DeltaNet math and chunked form, what llama.cpp does, DirectLLM's recurrent state / rewind design, the GPU plan |
| [`research/qwen4-models.md`](research/qwen4-models.md) | Qwen4: release status, models, GGUF sources and sizes, template changes |
| [`research/qwen4-llamacpp.md`](research/qwen4-llamacpp.md) | Qwen4 in llama.cpp: hyper-connections, QSA, n-gram embedding, GGUF keys and tensors, the answers from the real 35B file, GPU plan |
| [`research/qwen4-ds4.md`](research/qwen4-ds4.md) | Qwen4 in ds4 cross-checked against llama.cpp, and the GPU kernel mapping |
| [`research/naivediffusion-dml.md`](research/naivediffusion-dml.md) | How NaiveDiffusion uses D3D12 and DirectML |
| [`research/strata-ds4.md`](research/strata-ds4.md) | Notes on strata and ds4 (placement planner, session sync, expert lookahead) |
| [`reviews/`](reviews) | Review notes per phase (CPU path, GPU foundation, GPU phase 2, MoE phase 4, perf/robustness, server, storage tiers) and the tech-debt assessment |
