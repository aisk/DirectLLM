# Perf round review (fable, 2026-12-09, 955e3fe..5ae3aca: DML attention + GEMM tile/split-K)

> **Status (2026-12-11):** the 4 numbered findings are fixed (2a97d5a: shapes pinned per batch, padded KV slots zeroed, the reservation allocated at build, DmlAttentionTests for the gaps). Of the 5 low items, the split-K clamp (2a97d5a) and the hard-coded compute units (adapter table, d95f97a, 6bb8c8a) are done; the others were not re-checked. DML prefill attention is now only a fallback for head layouts the own grouped kernel does not cover (4d97ed6).

Verdict: keep default-on; no wrong results on normal paths; split-K sharing the attention Partials buffer is safe (adjacent dispatches in one command list, automatic barriers, split falls back to 1 when scratch is short).

High
1. Shape-cache eviction can evict shapes prepared for the current batch (LastUse only refreshed in Record; new shapes LastUse=0) -> KeyNotFoundException -> DML attention disabled for the rest of the run. Reproduced with MaxShapes=2; at the default 48 reachable with ctx >= 16K in long sessions. Results stay correct (own kernel), prefill silently slows.

Medium
2. Masked padding keys [end, bucket) are not "no contribution" when stale KV rows hold NaN/Inf (whole pass NaN) or huge finite values (reproduced). Reachable after a failed forward leaves garbage and the session rewinds.
3. DML temporary is allocated lazily on the first long batch, outside session budget checks (CheckKvBudget sees only actual allocations).
4. Test gaps: shape eviction, binding-set exhaustion flush, temporary growth, multiple sessions, keys > 8K, stale KV. 0.6B parity top-1 gate relaxed 0.98 -> 0.97 (split-K changes summation order; 2 near-tie flips of 254).

Low
- Binding sets (2 x layers x sessions) tight for keys > 8K with -b 2048 -> repeated full-queue flushes (perf only).
- ChooseGemmTile caps splits by nIn/256 but the kernel throws for > 64 (unreachable on Qwen3 shapes).
- ComputeUnits hard-coded 60.
- "Deterministic" means run-to-run for one shape; results vary with batch size, scratch size, CU count; DML path keeps Q and scores in fp16.
- The catch around the DML path is too broad (non-DML exceptions and OOM become "DML failed").

Confirmed fine: descriptor/frames-in-flight lifetime, deferred release of evicted operators, mask and bucket edges (2048, 8192/8193, 16385, capacity clamp), device-loss rebuild, planner steps 256 -> 128 -> 64 rows -> off without evicting layers. 8B ~10K tokens -c 16384: DML on/off and -b 256/2048 agree (top-4 logits within ~0.1, same greedy output); prefill -b 512: 454 tok/s (256 rows) vs 208 own.

Follow-up: all items handed to a fix branch.
