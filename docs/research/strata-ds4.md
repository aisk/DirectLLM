# strata / ds4 notes

> **Status (2026-12-11):** Reference notes; still accurate. DirectLLM adopted most of the takeaways: the inventory, solver and plan (`ModelInventory`, `PlacementSolver`, `dllm plan`); unbuffered overlapped expert reads (`ExpertFileReader`); the O(1) LRU (`ExpertSlotLru`); lookahead warming; a single-worker queue (`InferenceQueue`); and the OpenAI, Responses and Anthropic endpoints. ds4's disk KV store is not built (long-context.md LC-4.2).

Repos: `C:\Users\asaka\Source\strata` (C++20/CUDA, Linux), `C:\Users\asaka\Source\ds4` (C, Metal/CUDA/ROCm).

## strata
- Layers: platform / device / kernels / engine / models / app, layering lint. Model registry, executor interface: initialize, generate_chat_stream.
- Cost model: tau = max_r(W_r/B_r) + serial. Every placement item has `decode_read_bytes`; plan reports device / H2D / storage bytes per token.
- Planner (`include/strata/engine/placement.hpp`, `src/engine/placement.cpp`): inventory from headers (hardware independent) -> pure solver -> plan cache keyed by checkpoint identity + hw + flags.
  Items: device_bytes, host_bytes, decode_read_bytes, preferred_tier, deepest_tier (dense capped at Host), spillable, device_cache_only.
  Order: VRAM budget = free x 0.85 (max 0.95) - workspace; non-spillable resident first; leftover VRAM = expert cache; spillable to VRAM, then RAM (minus 8 GiB reserve), then storage. Dense on storage => fail "I/O dependent". `--dry-run` prints the plan without reading weights.
- O(1) intrusive LRU (scanning 5.3k entries cost 14 ms/step). Static hot-expert tier from route traces (+7% decode). Advisory prefetch can't evict demand entries.
- SSD: O_DIRECT 512-aligned, no fallback to buffered (avoids double copy in page cache); bounce buffer -> packed host arena slots; reserve/publish split; merge adjacent modules; queue depth by N threads doing pread (saturates at depth 4).
- CPU/GPU split for DSv4 decode: routed experts computed on CPU from RAM (DRAM 76 GB/s vs PCIe 6.9 GB/s), attention/shared/router on GPU. Prefill runs experts on GPU. CPU path needs >= ~4 experts per barrier to pay off; hot-spin worker pool.
- CPU kernels: AVX2/FMA, table nibble decode, weights re-tiled offline (rows by 32), multi-row variants.
- Prefill: layer-major pages so weight reads amortize.
- Server: /v1/health, /v1/models, /v1/chat/completions, /v1/completions, /v1/tokenize; SSE + [DONE], reasoning_content, usage.

## ds4
- One engine file + backends + cli/server. Narrow API: engine_open, session_sync(full prompt tokens) reuses KV prefix, session_eval one step. "CLI/server should not know tensor internals".
- Weights: whole GGUF mmapped; CUDA host-registers mmap for zero-copy. Layer pack per-GPU budgets; entries that don't fit spill to CPU (with everything after).
- SSD streaming: non-routed resident; routed experts through VRAM slot cache (LRU clock, protect all hits before evicting misses). Prefill misses sorted by offset and merged; decode keeps router order. 4 pinned staging buffers, O_DIRECT w/ fallback, 64 MB chunks; background prefetch thread next layer, 2-slot ring. Budget is a target: back off by 3/4 until allocation fits.
- Tricks: issue miss reads as soon as route known, compute shared expert meanwhile; lookahead next layer's router on current activation (only when disk reads > 64-128 MB/token); offline hotlists preload cache.
- KV: prefix reuse; disk KV store keyed by SHA of prompt prefix.
- Server: thread per connection -> job queue -> single session worker; prefill yields to decoders every 128 tokens. Endpoints incl. /v1/messages (Anthropic) and /v1/responses.
- CPU path is NEON reference only; activations quantized to Q8_K for int dot products.

## Takeaways for DirectLLM
1. Strata-shaped planner: inventory -> pure solver -> plan; --dry-run.
2. Resident set: embeddings, head, norms, routers, attention, KV. Routed experts: RAM/file canonical + VRAM slot cache.
3. Windows SSD path: FILE_FLAG_NO_BUFFERING + overlapped I/O, >= 4 in flight, merge extents.
4. O(1) LRU, protect hits, advisory prefetch.
5. Overlap reads with compute.
6. CPU compute only where enough work per barrier; AVX2/FMA via System.Runtime.Intrinsics.
7. KV prefix reuse.
8. Server: single inference worker + job queue; OpenAI endpoints + SSE.
