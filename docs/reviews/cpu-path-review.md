# CPU path review (fable, 2026-12-09)

> **Status (2026-12-11):** all 12 bugs fixed (sampler 23f5094, BPE priority-queue merge and tokenizer metadata 843ae19, GGUF validation 15c9537, llama.cpp Unicode tables 7431349, thread pool 3837101, AVX2/FMA check 22b81f8; later the engine gate, stop strings in `ReplyTracker`, chat templates rendered in segments and the token log in `KvCache`). Two of the three test gaps are closed (Q5_K known values 0dd9e1a, AVX2 dots for Q4_0-Q5_K 07e43cd); the `--batch 1` decode parity run was not re-checked. The "API shape" notes were input to the GPU phases and are superseded by them; of the mutable statics, `CpuProfiler.Enabled` remains (tech-debt assessment 2, C2).

Scope: commits ef51dcd..5c33400. No kernel-level bug was found that miscomputes Qwen3. The problems are in the sampler, tokenizer, thread-pool concurrency and GGUF validation.

## Bugs
1. **PenaltyLastN = -1 crashes** (measured). Sampler.cs:58-62 computes keep = int.MaxValue, and `+1024` overflows.
2. **BPE merging is superlinear** (measured; BpeTokenizer.cs:234-252: full rescan plus RemoveAt per merge).
   - 8000 × 'a' takes 28 s, and 20000 × 'a' takes over 13 min.
   - Long CJK runs are one `\p{L}+` word, so this is a DoS through HTTP.
   - Fix: priority-queue merge like llama.cpp, plus a bounded `_cache` (254-257).
3. **The single-session constraint is not enforced.** Two concurrent GenerateAsync calls clobber CpuThreadPool `_job`/`_pending` (spinning forever), and NativeBuffer.EnsureCapacity frees buffers that are still in use (native use-after-free). Fix: an engine-level gate, and make per-forward state explicit.
4. **CpuThreadPool hangs.**
   - Dispose during Run makes the caller spin forever (190-193).
   - After 64 spins it is a pure busy-wait (77-88), which collapses when oversubscribed.
   - DefaultThreads = ProcessorCount/2 is wrong on P/E-core CPUs.
5. **Stop strings have no holdback in Session** (Session.cs:206-221), and ToString runs on every token, which is O(n^2). The server has its own filter.
6. **GGUF bounds check can overflow** (GgufFile.cs:199): use `size > FileLength - abs`.
   - The `(int)count` (323) and `(int)len` (414) casts truncate.
   - A string array allocates `new string[n]` before reading.
   - Errors throw Overflow/FormatException instead of InvalidDataException.
7. **Cancellation desyncs KV and the token list.** Forward advances kv.Length per chunk, but Session adds the tokens only on success. Sync repairs it, but direct Eval/EvalAll writes to the wrong positions. Completed chunks are also lost.
8. **Unicode categories differ from llama.cpp** (measured). .NET 10 classifies 4302 code points as Letter and 80 as Number that are UNDEFINED in llama's unicode-data.cpp. Embed llama's table.
9. **Output head Rows > VocabSize always throws** ("Logits buffer too small"; CpuBlocks.cs:495, Transformer.cs:64-65).
10. **No fast failure without AVX2/FMA.** VecDot.F32, CpuAttention, Fp16.Load8 and HSum have no scalar fallback. Check in Engine.Load.
11. **token_type is read only as int[]**, so any other type silently degrades every token to Normal. pre="default" silently uses the qwen2 rules.
12. **Chat template injection.** Rendering with parseSpecial over user content turns `<|im_end|>` in the text into a control token. llama.cpp behaves the same; tokenizing in segments is better for HTTP.

## Verified OK
- Quant layouts for every type, AVX2 scale unpacking, no over-reads.
- Tails, odd thread counts, the Session.Sync LCP.
- Sampler order and semantics.
- UTF-8 holdback in the detokenizer, the EOG set.

## Test gaps
- **Decode path (n=1) for Q4_K/Q6_K and MoE has no end-to-end parity.** Add a `--batch 1` parity run.
- **The Q5_K dequant has no known-value test.**
- **Q4_0/Q4_1/Q5_0/Q5_1/Q5_K have only scalar dot products.**

## API shape issues for later phases
- **GPU:** IBlockExecutor.Run(HiddenState) is host-only, and Transformer.Forward calls block by block. It needs device-resident hidden state with dirty flags, or segmentation by device.
- **KV:** IKvLayer has no Truncate/Clear/Copy, and KvCache.Length is publicly writable.
- **Reentrancy:** `_hidden`, Scratch, `_act` and the RoPE tables are per-model singletons. Introduce a per-forward context.
- **MoE:** CpuMoeBlock mixes routing, weight fetch and compute. Split it into route → (expert, tokens) plan → weight provider.
- **Per-token allocations:**
  - `new float[vocab]` on every forward (LOH).
  - MoE allocates arrays, Lists and closures per layer.
  - The sampler full-sorts 150k items when top-k is off.
  - A Dictionary per sample.
- **Mutable statics:** VecDot.UseAvx2, CpuAttention.RoundQueryToF16, CpuProfiler.
- **Lifetime:** WeightRef holds raw pointers, so a Session used after Engine dispose is an access violation.
- **Errors:** context overflow and an empty prompt throw generic exceptions. Use typed exceptions.
