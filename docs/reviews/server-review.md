# HTTP server review (fable, 2026-12-09)

> **Status (2026-12-11):** 8 of 8 bugs fixed in ac696b0, with tests for the listed gaps. Design points done since: typed context-overflow errors (384e408), chat templates rendered in segments so user text cannot inject control tokens, `response_format` through structured output (22db572), device-loss recovery (4f41e49). The remaining design points and nits were not re-checked one by one. Chat turns now run through Hosting's `ChatRunner` (227c0cb), so the line numbers here are stale.

Scope: src/DirectLLM.Server/**, the `serve` command, tests/DirectLLM.Server.Tests.

## Bugs
1. **API key bypass.** `/tokenize` and `/detokenize` aliases (DirectLlmServer.cs:94,96) are not covered by the `/v1` auth check (:121). Fix: authenticate every path except /health, or drop the aliases.
2. **A literal `<think>` in content flips the rest into reasoning** (ThinkParser.cs:40-49). Fix: recognize only one leading think block (llama.cpp behaviour), or use the token-level TokenPiece.IsReasoning, which GenerationRunner.cs:39 currently drops.
3. **StartInReasoning is triggered by user text** (OpenAiRequest.cs:63-64 runs LastIndexOf("<think>") over the whole prompt). Fix: only look at the generation-prompt suffix. With the current template it should always be false.
4. **Stop strings apply to the raw stream, including reasoning and tags** (GenerationRunner.cs:41: the stop filter runs before the think filter). With `stop:["\n"]` and thinking on, generation stops at once with empty content. Fix: apply stop strings to content only, after reasoning ends.
5. **Requests cancelled while queued keep their slot until the worker reaches them** (InferenceQueue.cs:53-59). Fix: `ct.Register(() => Done.TrySetCanceled())` and admission by our own counter; /health `queued` must be accurate.
6. **Shutdown doesn't cancel running or queued generation** (DirectLlmServer.cs:114,421-424). Fix: a server-level CTS linked into each job; cancel it on Stop/Dispose.
7. **Oversized body gives 500 instead of 413** (ReadBody :159-170 only catches JsonException). Fix: pass BadHttpRequestException.StatusCode through.
8. **Parsing and tokenization run before the queue admission check** (:248-251 vs :261). Fix: do cheap checks first (queue full, characters > ctx x bound) and lower MaxRequestBodySize.

## Design / API
- **CSRF and DNS rebinding.** Require Content-Type application/json, which forces a CORS preflight. Validate Host against an allow-list when bound to loopback. Warn when bound to a non-loopback address without an API key.
- **`seed: -1`** must mean random (llama.cpp convention).
- **Unsupported fields are silently ignored.** `response_format` other than text, `logprobs`, `logit_bias` and non-empty `tool_choice` should return 400.
- **No bytes are sent while a request waits in the queue.** Send SSE headers right after enqueueing, then `: keep-alive` comments periodically.
- **A second write fails inside the stream error path** (:283). Wrap it in try/catch.
- **Error detection matches on the message text** (`e.Message.Contains("exceeds the context size")`, :276). Use a typed exception. An ApiException after the stream has started must become an SSE error event.
- **Special tokens in user content are parsed** (`parseSpecial: true`, so `<|im_end|>` can inject roles). llama.cpp does the same. Consider parseSpecial=false for message contents while still rendering the template's own tokens.
- **Device-removed recovery** is not implemented (it depends on the GPU phase).

## Nits
- **MaxQueue=0 still admits 1 request**, and the error message is wrong.
- **IPv6 addresses** in the startup log need brackets (:106).
- **`/tokenize` with_pieces** returns U+FFFD for partial UTF-8. Return bytes the way llama.cpp does.
- **The BpeTokenizer._cache is unbounded** (BpeTokenizer.cs:255). This belongs with the CPU-path fixes.
- **ThinkParser holds trailing whitespace forever** and calls ToString on every push (O(n^2)).
- **`repeat_last_n` can't be set** from a request.

## Test gaps
None of these are covered:
- slot release after a request is cancelled while queued
- stop strings interacting with think blocks
- a literal `<think>` in content
- auth on the alias paths
- an oversized body
- an error event in the middle of a stream
- jobs still running at shutdown
