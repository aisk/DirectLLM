# Review: Qwen3.5 (CPU + GPU phase 2) and the CPU decode pass (fable, 2026-12-09, ce86336..6e0704b)

> **Status (2026-12-11):** all 8 findings and the planner finding fixed (48de8eb, e5085b3; see the Status line at the end); NFC is documented, not applied.

Verdict: one blocking regression from the interaction of the two merges (fixed in 🐛 commit after 6e0704b); otherwise no correctness errors in the recurrent state semantics, numerics or races.

Blocking
1. ExpertWarmer hard-coded `ffn_norm.weight`; qwen35moe uses `post_attention_norm.weight` (ModelConfig.FfnNormName). Whenever the warmer was built (experts on CPU, or cache mode with the default --miss cpu, no store) GPU init failed and the engine fell back to the CPU (~2 tok/s). Fixed. Gap: no fast test builds GpuMoeShared + warmer for qwen35moe.

Medium
2. Cancelling during decode drops the whole generated reply's recurrent state: cancellation is checked per layer, decode steps (n=1) take no checkpoint, so Truncate rolls back to the prompt checkpoint and the next turn recomputes all generated tokens (correct but slow). No decode-cancel test.

Low
3. GPU restore copies recorded by Truncate can be lost with discarded work (AbortForward submit failing with a non-device-loss exception -> DiscardPendingWork); no WorkDiscarded handler resets the recurrent state. Unlikely.
4. Checkpoint holes: rest.Length == 5 or (rest-4) % MaxBatch == 1 makes the |P|-4 batch a single token -> no checkpoint -> next turn rewinds further (perf only).
5. The warmer also runs in prefill (cache path ignores n): useless router matmul, inflated Warmed stats.
6. Qwen35 scores buffer sized Threads*Capacity; a head_dim-128 hybrid model would overrun in RunDecodeGrouped (uses ScratchPerWorker).
7. Template/tokenizer edges: non-first system and tool roles render instead of throwing; reasoning_content + content containing </think> differs from jinja; GGUF says normalizer.nfc but neither we nor llama.cpp apply NFC.
8. Checkpoint VRAM not in CheckKvBudget (lazily allocated) -> oversubscription past planned sessions.

Confirmed fine: delta rule numerics (L2 eps/d, softplus threshold 20, exp(g), key-head mapping, conv history across batches incl. n < kernel-1, lane reduction), shared expert gate, Truncate convergence loop, multi-session/device-loss state, think token matching, idle prefetch safety, single parallel region decode ordering, Q8_K vectorization.

Also found after the fix (main agent): `dllm plan` for Qwen3.5-35B-A3B picks "experts on CPU" with 0 MiB VRAM expert cache although ~11.7 GiB VRAM is free (Qwen3-30B uses a VRAM cache), and a cold arena makes the first tokens SSD-bound (~2 tok/s).

Status: items 1-8 and the planner finding are fixed (see `history.md`, "Qwen3.5 review fixes"); NFC is documented, not applied (as in llama.cpp).
