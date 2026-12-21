# Prefix cache: design

One session holds one KV cache, so any request that is not the main conversation (an agent's title request, a chat-page turn beside an agent, a sub-agent) replaces the main conversation's prefix, and the next main request reads its whole prompt again. This is gap S6 of [design-app.md](design-app.md#12-what-agents-need-from-the-server). This note designs the fix: **one live KV cache in VRAM, and the prefixes it would otherwise lose parked in host RAM and restored on a match.** Phases 1 to 3 of section 13 are built; section 14 lists where the build departs from the design and what is left.

Numbers marked *derived* are computed from the model shapes in [model-reference.md](model-reference.md), not measured. Measured numbers are from the dev machine (RX 6800 16 GB, Ryzen 7 5700X, 32 GB RAM).

## 1. The problem, in numbers

From phase 0 (Qwen3.5-9B Q4_K_M, 64K context, prefill about 900 tok/s, decode about 60 tok/s):

| Case | What happens today | Cost |
|---|---|---|
| Crush, new session | Two title requests (175 tokens, `max_tokens` 40) queue behind the first main request and replace its 17.2K-token prefix | 20 s of a 42 s task, once per session |
| A chat-page turn while an agent works | The chat replaces the agent's prefix, then the agent replaces the chat's | 20.5K tokens (24 s) for Claude Code's next request, more as its conversation grows; the chat's own history again after that |
| Claude Code interactive (terminal title, prompt suggestions, away summary) | Turned off by the launch variables because each call would cost a full re-prefill | A feature removed to hide the cost |
| Switching conversations on the Chat page | The other conversation is read again | Its length at 900 tok/s |
| A sub-agent with its own system prompt | Main and sub-agent replace each other at every hand-over | A full prompt each way |
| opencode's title request | Runs before the first main request and evicts nothing; it thinks for 64 to 294 s and the main request waits in the queue | Not a cache problem, not addressed here (section 10) |

On the MoE models the same prompts cost more: Qwen4-35B-A3B prefills long prompts at 335 to 411 tok/s, so a 17K-token prefix is about 45 s.

## 2. What the engine already has

- **`Session.Sync`** (`Runtime/Session.cs`) compares the new prompt with the cache's token log (and the media keys of image slots), truncates to the common prefix and evaluates the rest. This is the only place a prefix is matched.
- **Recurrent layers** (Gated DeltaNet in Qwen3.5 and Qwen4; the PLE conv history lives in the same state) cannot drop tokens. `KvCache.Truncate` settles on the longest length every layer can restore: 0, the live position, or one of up to 4 checkpoints per layer (`CheckpointRing`, taken after every prompt batch; `Sync` runs the last 4 prompt tokens as their own batch so a checkpoint sits just before the generation prompt).
- **A whole session already moves to host memory and back.** `KvCache.Save` and `Restore` (`KvCacheState`, `KvLayerState`) copy the token log, M-RoPE positions, media keys, every layer's K/V rows, QSA indexer keys, recurrent state and checkpoints in one layout that both devices read; `Session.SaveForRebuild` and `RestoreAfterRebuild` add the MTP draft head's cache. The layer rebuild uses it, and `LayerRebuildTests` show it bit-exact in place on Qwen3-0.6B, Qwen3.5-0.8B and a tiny Qwen4.
- **KV grows on demand** and borrows VRAM from the expert cache (`KvCache.Reserve`, `IKvReclaim`); a truncation to under half shrinks it and returns the pages.
- **`EngineOptions.Sessions`** makes the planner reserve KV for more than one session.
- **One FIFO queue** (`InferenceQueue`) and one session per loaded model (`LoadedModel.Session`), shared by the server and the app's chat.

So the missing parts are a store for parked states, a rule for when to park and restore, and their accounting. The copy itself exists.

## 3. Prior art

**llama.cpp server** (read at 196ccf48f, `tools/server/server-slot-sched.cpp`, `server-context.cpp`):

- **Slots.** `-np` defaults to auto, which is 4 slots over a unified KV pool: every slot may use the whole context and the pool's cells are shared.
- **Slot choice.** Among idle slots, the one whose cached tokens share the longest prefix with the prompt, if that prefix is more than `--slot-prompt-similarity` (0.10) of the prompt; else an empty slot, else the least recently used.
- **Host-memory prompt cache** (`--cache-ram`, default 8192 MiB). A slot's state (the sequence state of the model and the draft model, its tokens and its context checkpoints) is saved before it is lost: when the new prompt keeps less than half of the slot's tokens, when the slot was taken by LRU, or when the cache holds a better match. With `--cache-idle-slots` (default on) every idle slot is saved and cleared after each task starts, so an idle conversation lives in RAM, not in the KV. A lookup skips entries of which less than a quarter would be kept; an entry wins when it beats the slot's content on both kept share and prompt share. Restoring moves the entry out of the cache. Entries that are a prefix of a newer one are removed; eviction is by save order.
- **Context checkpoints** (`--ctx-checkpoints` 32 per slot, at least 8192 tokens apart) are the only way back for recurrent state: at user-message starts and 4 and 4 + n_ubatch tokens before the prompt end. They travel with the cache entries.
- **No rule for small requests.** A short prompt that shares nothing takes another slot; one that shares more than 10% of itself takes the big slot, after its state is saved.
- **Disk** save and restore of a slot is manual (`POST /slots/{id}?action=save`).

**Ollama** (runner `cache.go`, v0.12.0): the slot with the longest common prefix, or with `OLLAMA_MULTIUSER_CACHE` the least recently used one with the best prefix copied into it. No host-memory cache. With one slot a side request evicts the main prefix. **LM Studio** documents 4 concurrent predictions over llama.cpp's unified KV and nothing about eviction.

What carries over: match by longest common prefix, save before losing, checkpoints saved with the state, remove superseded entries. What does not: slots that decode in one batch (section 9), and llama.cpp's "kept less than half" rule, which loses a long conversation's tail to a second conversation with the same system prompt (section 6 replaces it).

## 4. Options

Sizes per cached token, *derived* (fp16 K and V of the full-attention layers; DeltaNet layers hold a state that does not grow):

| Model | KV per token | Recurrent state, one copy | A 17.2K-token prefix |
|---|---|---|---|
| Qwen3-8B (36 attention layers, KV dim 1024) | 144 KiB | none | 2.4 GiB |
| Qwen3.5-9B (8 of 32 layers attention, KV dim 1024) | 32 KiB, 36 with the MTP layer | 24 layers x about 2.1 MiB = 50 MiB | 0.54 GiB of KV + 50 MiB per state copy |
| Qwen3.5-35B-A3B, Qwen4-35B-A3B (10 of 40, KV dim 512) | 20 KiB, 22 with the MTP layer; Qwen4 about 10% more for the indexer keys | 30 x about 2.1 MiB = 63 MiB | 0.34 to 0.41 GiB + 63 MiB per state copy |

The roadmap's measured "32K snapshot of a hybrid 35B model is 700-800 MiB" agrees with the last row.

| | Option | VRAM | RAM | Switch cost | Verdict |
|---|---|---|---|---|---|
| a | N KV slots in VRAM, slot chosen by common prefix (`Sessions = N`) | A second KV at the main prefix's length, plus the recurrent state x 8 per slot (400 MiB on the 9B, 500 MiB on the 35B hybrids, before one token). On Qwen4-35B-A3B every MiB comes out of the expert cache, for every user, always. On Qwen3-8B a second 17K slot is 2.4 GiB, which costs GPU layers | none | none | Rejected as the default. Fastest switch, but it pays in decode speed whether or not a second conversation ever comes |
| b | One live KV; parked prefixes in host RAM, restored on a match | none (the live KV is the one already planned) | The parked bytes, bounded by a budget | One readback and one upload of the state, well under a second for the hybrids (section 8) | **Chosen** |
| c | A small "side" KV for requests that look like side requests (short prompt, small `max_tokens`, no tools, another system prompt) | At least 4096 positions plus the recurrent state x 8: 0.5 GiB on the 9B | none | none for the side request | Rejected. The heuristic guesses what (b) decides exactly from the tokens, a chat-page turn or a sub-agent is not small, and the VRAM is taken from the expert cache at all times |
| d | Routing only: serve short no-tool requests in a scratch KV region | The scratch region is option c's VRAM | none | none | Rejected: the same as c; a KV "region" also does not exist for recurrent layers, whose state is one buffer |
| e | b, later with a VRAM tier (a second slot when the plan has VRAM nobody uses) and a disk tier | as a, opt-in | as b | none for the hot pair | The store's interface allows it; build only if section 8's measurements say the swap is felt |

(b) costs nothing until a second conversation appears, serves any number of conversations, and reuses a copy path that is already tested. Its price is the swap time and host RAM.

## 5. Design

### 5.1 Terms

- **Live**: the session's KV cache in VRAM (and on the CPU for CPU layers), as today.
- **Parked entry**: a session state in host memory, immutable, with its token log.
- **Keep length** of a prompt against a state: the common prefix of the prompt and the state's tokens (token ids and media keys, as `Sync` compares today), at most the prompt length minus one, then settled to a position every layer can restore. For a KV-only model that is the common prefix. For a hybrid model it is the newest position at or below it that the state holds for every recurrent layer: the live position or a checkpoint.

### 5.2 Data structures (`src/DirectLLM/Runtime/PrefixCache/`)

```csharp
/// A session's state in host memory: today's Session.RebuildState, made public to the engine.
internal sealed class SessionSnapshot : IDisposable
{
    public KvCacheState Main { get; }          // token log, M-RoPE, media keys, per-layer state
    public KvCacheState? Draft { get; }        // the MTP draft head's cache
    public int Length => Main.Length;
    public long Bytes { get; }
    public int[] RestorePoints { get; }        // ascending; KV-only models: empty (any position)
    public int PromptLength { get; }           // the prompt of the request that last ran on it
}

internal sealed class PrefixEntry
{
    public long Id;
    public SessionSnapshot Snapshot;
    public long LastUsed;                      // a counter, not a clock: tests stay deterministic
    public int Restores;
}

internal sealed class PrefixStore : IDisposable   // one per Engine; not thread-safe, used under Engine.Gate
{
    public long BudgetBytes { get; set; }
    public long Bytes { get; }
    public IReadOnlyList<PrefixEntry> Entries { get; }
    public PrefixEntry Add(SessionSnapshot s, out IReadOnlyList<PrefixEntry> evicted);
    public void Remove(PrefixEntry e);
    public long ShrinkTo(long bytes, PrefixEntry? keep);   // the governor's entry point
}

internal static class PrefixCachePolicy             // pure, tested like MemoryPolicy
{
    public static PrefixDecision Decide(in LiveView live, IReadOnlyList<EntryView> entries, int promptLength,
        bool cachePrompt, PrefixCacheOptions o);
}

internal readonly record struct PrefixDecision(bool ParkLive, long RestoreEntryId /* 0: none */, string Reason);
```

- `LiveView` and `EntryView` carry only numbers: length, keep length, last prompt length, bytes, whether an entry covers the live state. `Session` computes them; the policy never sees tokens or buffers.
- The store belongs to the `Engine` and dies with it, so an entry is only ever restored into the model, LoRA set and context it was saved from. LoRA adapters are fixed at load (`EngineOptions.Adapters`), so no adapter key is needed; if adapters become switchable per request, the adapter set joins the entry and the match.
- Entries are compared by walking the token logs: at most 16 entries of at most 131K ints, microseconds with a vectorized compare. No hash is needed in RAM; the disk tier (section 13, phase 5) would name files by a hash of the token log.
- Phase 2 stores `KvCacheState` as it is (managed arrays). Phase 4 moves the rows to native memory in fixed segments so that freeing an entry returns the memory at once and entries can share segments (5.6).

### 5.3 Where it runs

In `Session.Sync`, under the gate, after `BeginForward` and before the truncation. Every caller of a session (the server's three APIs, the app's chat, `dllm run`) gets it without a change, and the swap happens on the forward thread, where the device may be used.

```
Sync(prompt):
  BeginForward(turnStart)
  views   = keep lengths of the prompt against live and against each entry
  d       = PrefixCachePolicy.Decide(views, ...)
  if d.ParkLive:        snapshot = Park()      // readback; live keeps its contents
                        store.Add(snapshot)    // removes superseded entries, evicts over budget
  if d.RestoreEntryId:  Resume(entry)          // upload; entry stays in the store
  lcp = common prefix against live (as today); Truncate(lcp); Eval(rest)
```

- `Session.Park()` is `SaveForRebuild` without releasing the cache: `Truncate(Length)` to settle the recurrent layers, `_spec.CatchUpPending()`, flush, `KvCache.Save` for the main and draft caches.
- `Session.Resume(entry)` is the restore half of `RestoreAfterRebuild` into the existing cache: flush, `KvCache.Restore` (it reserves the positions first, taking expert-cache pages if the plan lent them), the draft cache, `_spec.Truncate`.
- A failed restore (no VRAM for the growth, a host allocation failure) clears the live cache and prefills the whole prompt; the entry stays. A failed park (host out of memory) parks nothing, logs it and halves the budget. Device loss during either takes the existing device-loss path.
- A swap is not cancellable; it is short and leaves a consistent state.

### 5.4 The decision

With `keepLive` and `keepE` the keep lengths, `E*` the entry with the largest `keepE`:

1. **Restore** `E*` when `keepE* >= keepLive + MinRestoreGain` (512 tokens: what an upload has to beat).
2. **Park the live state** before it is replaced or truncated, when all of these hold:
   - it loses at least `MinParkTokens` (512): its whole length when an entry is restored over it, else `live.Length - keepLive`;
   - the loss is not a continuation. A request continues the live conversation when `keepLive >= live.PromptLength - ContinuationSlack` (64): the prompt diverges only after the previous prompt, in the reply, which chat templates re-render (without the think block). That tail is thrown away on every ordinary turn and is never parked;
   - no entry already covers it (an entry whose tokens start with the whole live log);
   - its bytes fit the budget on their own.
3. Otherwise proceed on the live state as today.
4. `cache_prompt: false` reuses nothing (no restore, `keepLive = 0`), but rule 2 still protects the state it replaces.

Why "diverges inside the previous prompt" and not llama.cpp's "keeps less than half": two conversations that share a 17K system prompt (two agent sessions) keep more than half of each other, and the half rule lets each destroy the other's tail. A divergence inside the previous prompt always means another conversation, a branch or a compaction, whatever the shared share.

Worked cases (9B, Crush): main request 1 leaves 17.2K + reply live. The title request shares only the template's first tokens: rule 2 parks the main state, the title runs on a cleared cache. Main request 2: the parked entry keeps 17.2K against a live keep of a few tokens, so rule 1 restores it; the live title state (215 tokens) is under `MinParkTokens` and is dropped. The second title request and any later one repeat this at the cost of two copies.

### 5.5 Recurrent layers and checkpoints

A DeltaNet state is not a prefix that can be cut: it is the state after exactly N tokens. A parked entry therefore holds, per recurrent layer, the live state and the ring's checkpoints (positions and state copies), as `KvLayerState` already does, and it can resume at exactly those positions. Consequences:

- **The keep length is settled to a restore point**, for entries as for the live state, so the policy compares what will really be reused. `KvCache` gets a query for the settled length (the loop inside `Truncate`), and the snapshot lists its restore points.
- **The checkpoints that matter are the ones `Sync` already makes**: the end of the prompt and 4 tokens before it. The next request of a parked conversation shares the prefix up to about there, restores that checkpoint and evaluates the reply and the new turn, exactly as it would on the live state.
- **Cost**: up to 5 state copies per entry (live + 4), 250 MiB on the 9B and 315 MiB on the 35B hybrids, against 540 and 340 MiB of KV at 17K tokens. Phase 4 may keep only the live state and the two newest checkpoints if the budget proves tight; older ones are only reached by edits far back.
- **Speculation slots** are not saved: a request ends speculation before the next one starts (`SpeculativeDecoder.End`), so they are empty at a swap. `Park` asserts it.
- A restore replaces every recurrent state and its ring; nothing of the previous live state can be reused for these layers (5.6 only shares KV rows).

### 5.6 Cheaper swaps (phase 4)

The live state remembers what it shares with the store: `(entry, n)`, meaning rows `[0, n)` of every KV layer equal that entry's. It is set by a restore and a park, lowered by a truncation, cleared by `Clear` and device loss.

- **Delta park.** When the live state extends an entry (the main conversation after each side request), only rows `[n, Length)` are read back; the new entry shares the old segments and supersedes it. Recurrent state is always copied whole.
- **Partial restore.** When the entry to restore shares its first `n` rows with the live state (two conversations on one system prompt), only the rows from `n` are uploaded.
- **Covered eviction.** An entry the live state fully contains can be recreated from VRAM, so it is the first to go under pressure.

### 5.7 The growable KV cache

A swap to a short request would shrink the KV storage (`ShrinkToFit`), return the pages to the expert cache, and the restore a moment later would take them back: a page given and taken loses its cached experts both times. So a truncation or clear that follows a park does not shrink: the allocation stays at the parked length while that entry is among the two most recently used and less than `StorageHoldRequests` (8) requests old. After that the usual shrink applies, and a restore grows the cache through `Reserve` like a long prompt does.

A restore into a cache whose growth fails (`ContextOverflowException` from `Reserve`) is a failed restore (5.3).

### 5.8 Eviction

- **Budget**: `BudgetBytes`, and at most `MaxEntries` (16).
- **On add**: remove entries the new one supersedes (their tokens are a prefix of its tokens and they hold no restore point the new one lacks; for KV-only models, any prefix). Then, while over budget: entries covered by the live state first, then least recently used. The entry just added is never evicted by its own add; a state larger than the whole budget is not parked.
- **Under RAM pressure** (`MemoryGovernor`, 6.2): least recently used first, keeping the newest entry until the expert arena has reached its floor.
- **On device loss and layer rebuild** entries stay valid: the layout is device-independent. After a device loss the live cache is empty and the next request restores from the store if it matches, which also removes most of the 10 to 30 s re-prefill a server session pays today after a loss.
- **On model unload** the store is disposed with the engine.

## 6. Memory plan

### 6.1 Planner

- **VRAM: no change.** One session, one KV, as planned today. `--context auto` and the KV share lent by the expert cache are untouched, so Qwen4-35B-A3B on a 16 GB card keeps every expert slot it has now.
- **RAM**: a new load option `--prefix-cache auto|off|SIZE` (`EngineOptions.PrefixCacheBytes`; the app's setting beside the context). `auto` is a quarter of the RAM that is free after the plan's host items (CPU-layer weights and KV, the expert arena, the vision encoder) and `HostReserveBytes`, at most 8 GiB (llama.cpp's default), and 0 when that leaves less than 512 MiB. `PlacementPlan.PrefixCacheBytes` carries it and `dllm plan` prints "prefix cache: up to 4.0 GiB of RAM (about 5 conversations of 17K tokens)", from the model's bytes per token.
- The budget is a ceiling, not a reservation: memory is committed when a state is parked.
- On the dev machine, *derived*: Qwen3.5-9B (5 GB of weights in VRAM) gets the 8 GiB cap's worth of entries, about 9 at 17K; Qwen4-35B-A3B, whose expert arena and page cache take most of the 32 GB, gets 1 to 2 GiB, 2 to 3 entries; Qwen3-8B fits 3 entries of 17K in 8 GiB.

### 6.2 Governor

The store is an elastic item (`IElasticMemory`, `PrefixStoreMemory`) with floor 0. It only shrinks; it grows by parking. Order when available RAM or commit headroom stays under the reserve: the store's entries except the newest, then the arena (as today), then the newest entry. A parked prefix costs one prefill to lose; an arena slot costs decode speed for the rest of the session. The governor samples only while a forward pass runs, which is when parking happens, so no new timer is needed. Parked bytes are private committed memory and count against the commit limit, which was the binding limit on the dev machine ([design-memory.md](design-memory.md#6-measurements)); `Add` checks commit headroom against the reserve before allocating.

## 7. Interactions

- **MTP draft head.** Its KV (one layer) is parked and restored with the main cache, after `CatchUpPending`, as in the layer rebuild. Without it the draft head would run on rows it never computed and acceptance would fall. The feature rows of the last few tokens are not kept (as in the rebuild); they are re-evaluated with the truncated tail anyway.
- **Speculation** never spans a swap (5.5).
- **LoRA**: one adapter set per engine, so every entry matches (5.2).
- **Images**: media keys are part of the token comparison and of the saved state, so an entry with an image matches only the same image.
- **Layer rebuild** (`memory-rebuild=on`): entries are untouched; the live state moves as today. An entry saved on a GPU layer and restored into a CPU layer continues like any state moved by a rebuild (not bit-exact, within the rebuild's tolerance).
- **CPU-only models and CPU layers**: `Save` and `Load` are memory copies; the same policy applies, with the copy at RAM bandwidth.
- **The Responses store** (`previous_response_id`) renders whole conversations; it benefits like any prompt.
- **`/clear` and `Session.Clear`** clear the live state and park nothing (the user asked to forget). Entries stay; the CLI's `/clear` also drops entries the cleared conversation covered.

## 8. Expected win

Transfer rates on the dev machine: PCIe upload 14.2 GB/s, about 9 GB/s with the staging copy (measured, [design.md](design.md)). The estimates below took 3 to 9 GB/s both ways; phase 1 measured them.

### 8.1 Phase 1: measured

`dllm dev prefix-swap -m MODEL --tokens 17K,64K`: prefill N random text tokens, park the session (`Session.Park`: settle the recurrent layers, catch up the draft head, flush, `KvCache.Save` of the main and draft caches), clear it, restore it (`Session.Resume`), best of 3; then the prefill of the same prompt from an empty cache, and the logits of the prompt's last token again from the restored state. Every layer on the GPU (RX 6800, PCIe 4.0 x16), the default plan:

| Model | Tokens | State | Park | Restore | Prefill it replaces | (Park + restore) / prefill | Logits after restore |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B Q4_K_M | 17,408 | 795 MiB | 0.17 s (5.0 GB/s) | 0.18 s (4.7 GB/s) | 19.0 s | 0.018 | bit-exact |
| Qwen3.5-9B Q4_K_M | 65,536 | 2,300 MiB | 0.37 s (6.4 GB/s) | 0.34 s (7.0 GB/s) | 177 s | 0.004 | bit-exact |
| Qwen4-35B-A3B Q4_K_M | 17,408 | 748 MiB | 0.14 s (5.5 GB/s) | 0.14 s (5.7 GB/s) | 21.5 s | 0.013 | bit-exact |
| Qwen4-35B-A3B Q4_K_M | 65,536 | 1,944 MiB | 0.34 s (6.0 GB/s) | 0.34 s (6.0 GB/s) | 86.8 s | 0.008 | bit-exact |
| Qwen3-8B Q4_K_M | 17,408 | 2,448 MiB | 0.40 s (6.5 GB/s) | 0.55 s (4.7 GB/s) | 41.6 s | 0.023 | max diff 0.09 |
| Qwen3-8B Q4_K_M | 40,960 (its trained length) | 5,760 MiB | 0.93 s (6.5 GB/s) | 1.00 s (6.1 GB/s) | 210 s | 0.009 | max diff 0.11 |

- **Go.** Park + restore is 0.4% to 2.3% of the prefill it replaces on all three models, far under the tenth phase 1 asked for, so phase 2 builds on the existing copy path and phase 4's native segments and partial copies stay optional.
- Readback runs at 5 to 6.5 GB/s and upload at 4.7 to 7 GB/s: both are synchronous 32 MiB staging chunks (`GpuDevice.Readback` and `Upload` wait for each), so the copy and the host memcpy do not overlap. Double-buffered readback would roughly halve the park; at these ratios it is not needed.
- The state sizes match section 4's derived ones (9B: 544 MiB of KV + 24 layers x 5 state copies at 2.1 MiB = 796 MiB).
- The recurrent models restore bit for bit: re-evaluating the prompt's last token resumes at the checkpoint 4 tokens before the end and runs the same batch the prefill ran. Qwen3-8B (KV only) re-evaluates the last token alone where the prefill ran it inside a batch, so its logits differ at the batch's rounding; the round-trip tests (section 12) compare equal batches and are bit-exact on it too.
- The prefill rates are of random tokens at the stated length (attention over the whole prefix), lower than section 1's figures for real prompts; the ratio is what matters.
- Qwen4-35B-A3B at 64K: the clear before each restore returned the KV's VRAM to the expert cache (2 pages) and the restore took it back, the page churn section 5.7 is about.

### 8.2 Estimated

| Case | State | Park + restore, *derived* | Today | After |
|---|---|---|---|---|
| Crush session on the 9B (17.2K) | 0.54 GiB KV + 0.25 GiB state | 0.2 to 0.6 s (measured: 0.35 s) | 42 s, 20 s of it the re-prefill | about 22 to 23 s |
| Chat turn beside Claude Code on the 9B (20.5K, then 60K) | 0.9 GiB, then 2.1 GiB | 0.2 to 0.7 s, then 0.5 to 1.4 s | 24 s, then 70 s, on the agent's next request | under 1.5 s |
| The same on Qwen4-35B-A3B (17K at about 380 tok/s) | 0.7 GiB | 0.2 to 0.5 s (measured: 0.28 s) | about 45 s | under 1 s |
| Qwen3-8B, 17K | 2.4 GiB | 0.5 to 1.6 s (measured: 0.94 s) | about 16 to 25 s | under 2 s |
| A request that continues the live conversation | none | 0 | unchanged | unchanged: one comparison per entry |

With delta parks (5.6) the repeated side request of a long session costs the restore only.

## 9. Concurrency

Out of scope. The server keeps one FIFO queue and one forward pass at a time; a parked conversation is not running, it is waiting to be cheap. Slots that decode together (llama.cpp's continuous batching) need batched kernels across sequences and KV for every active sequence in VRAM, which is option (a)'s cost plus a larger engine change, for one user on one GPU. Queue order is also unchanged: two conversations that alternate swap at each turn, which 5.6 makes cheap; reordering the queue to group requests by prefix is not planned.

## 10. Not solved here

- **opencode's unbounded thinking on its title request**: a queue and reasoning-budget matter. The launch configuration turns the title off.
- **A cold start**: the first request of a session still prefills everything in RAM alone. The disk tier of [design-prefix-cache-tiers.md](design-prefix-cache-tiers.md) (built) keeps long prefixes across restarts: Claude Code's first request on Qwen3.5-9B after a restart takes 5 s instead of 24 s on a SATA SSD.
- **Edits far back in a hybrid model's conversation** still fall back to the nearest checkpoint, as on the live state.

## 11. Observability

- **`GenerationStats`**: `PrefixSource` (`None`, `Live`, `Restored`), `RestoredTokens` and `RestoredBytes`, `ParkedTokens` and `ParkedBytes`, `EvictedEntries` and `EvictedTokens`, `SwapSeconds` (kept out of `PrefillSeconds`, so the prefill rate stays a rate). `ReusedTokens` keeps its meaning: tokens not evaluated, whichever source they came from.
- **Engine log**, one line per event:
  - `prefix cache: parked 17460 tokens (812 MiB, 0.14 s); 2 entries, 1.1 of 4.0 GiB`
  - `prefix cache: restored 17204 of 17460 tokens from RAM (812 MiB, 0.09 s)`
  - `prefix cache: evicted 1 entry (9120 tokens, 310 MiB): over budget` (or `: RAM pressure`, `: superseded`)
  - `prefix cache: not parked (2.4 GiB is over the 2.0 GiB budget)`
- **Request log** (`RequestRecord.Stats` already carries the statistics): the cached column reads "17.2K reused", "17.2K restored from RAM" or "0 (evicted)" when the request lost a prefix it would have matched, which the store knows because it keeps the token count and a short hash of the first 256 tokens of evicted entries for a while. The copied log gets a `prefix` column.
- **API**: `usage.prompt_tokens_details.cached_tokens` and Anthropic's `cache_read_input_tokens` report `ReusedTokens` as today. The memory JSON (`MemoryReading`) gains `prefix_cache: { entries, bytes, budget }`, and the Server page's memory card shows it.
- **`dllm plan`** prints the budget (6.1).

## 12. Tests

All deterministic: they assert token counts and sources, never times.

- **Policy** (`PrefixCachePolicyTests`, no model): continuation, divergence inside the prompt, two conversations on one long system prompt, a side request under `MinParkTokens`, restore gain at the threshold, `cache_prompt: false`, a covered live state, an entry larger than the budget.
- **Store** (`PrefixStoreTests`, synthetic snapshots): superseding, budget and entry-count eviction order, covered-first, `ShrinkTo` keeping the newest, a failed allocation halving the budget.
- **Round trip** (added to the abstract `SessionTests`, so it runs per model and device: Qwen3-0.6B, Qwen3.5-0.8B, the tiny Qwen4, with and without the MTP head): conversation A, a different prompt B, then A's next turn. The logits and the generated tokens equal an uninterrupted A bit for bit on the same placement, `ReusedTokens` equals the uninterrupted run's, and the request is marked `Restored`. Variants: a restore to a checkpoint below the entry's length on the recurrent models; an image in A; three conversations in rotation under a budget that holds two.
- **Growth** (`KvGrowthTests`, `StepForTest`): a swap does not resize while the hold lasts and does afterwards; a restore that cannot grow falls back to a full prefill.
- **Device loss and rebuild** (`DeviceLossTests`, `LayerRebuildTests`): entries survive both; after a loss the next matching request restores.
- **Governor** (`MemoryGovernorRamTests`, scripted probe): RAM pressure evicts entries before arena slots and keeps the newest.
- **Agent fixtures** (`PrefixCacheAgentTests` in the server tests, a real session on `TinyModel.Qwen3LongContext` instead of the scripted generator, with `Reply` forced through a grammar or a fixed sampler seed): replay `crush-0.105.0-tool-result.json`, then `crush-0.105.0-title.json` twice, then the tool-result request again; and `claude-code-2.1.346-first-turn.json`, `opencode-2.4.3-title.json`, `claude-code-2.1.346-tool-result.json`. Assert through the request observer that the last request of each sequence is `Restored` with `ReusedTokens` within the continuation slack of the first prompt, that the title request parked the main state, and that with `--prefix-cache off` the same sequence reuses almost nothing (the regression this note exists for).
- **Manual, on the real model**: `tools/agent-probe.ps1` for Crush on Qwen3.5-9B, expecting about 22 s instead of 42 s; a chat-page turn during a Claude Code session.

## 13. Tasks

Each phase lands on its own, with its tests and its lines in [reference.md](reference.md) and [design.md](design.md).

**Phase 1: measure.** No behaviour change.
1. `dllm dev prefix-swap -m MODEL --tokens N`: prefill N tokens, time `SaveForRebuild`-style save and restore, print bytes, seconds and GB/s each way. Run on Qwen3.5-9B, Qwen4-35B-A3B and Qwen3-8B at 17K and 64K; record the table in section 8.
2. Go on if park + restore is under a tenth of the re-prefill it replaces on all three. Otherwise do phase 4's native segments and partial copies before phase 2.

**Phase 2: engine.**
1. `SessionSnapshot` from `Session.RebuildState`; `Session.Park` and `Session.Resume`; the rebuild path uses them.
2. `KvCache.SettledLength(int)` (the query form of `Truncate`'s loop) and restore points in the snapshot; a shared prefix comparison for the live log and a snapshot's log, media keys included.
3. `PrefixStore`, `PrefixCachePolicy`, `PrefixCacheOptions` (the four thresholds as named properties), the last prompt length on the session.
4. The decision in `Session.Sync`; `GenerationStats` fields; the log lines.
5. `EngineOptions.PrefixCacheBytes`, `--prefix-cache`, the planner's `auto` and `dllm plan`'s line; the debug key `prefix-cache=off`.
6. Policy, store, round-trip, growth, device-loss and rebuild tests.

**Phase 3: server and app.**
1. The agent-fixture tests; `MemoryReading` and the memory JSON.
2. The request log's column and the Server page's memory card; the app's setting.
3. Remove the Chat page's "makes its next request slower" line and the "accepted" note on conversation switching in [design-app.md](design-app.md) once the manual check confirms the numbers; mark S6 fixed there and in the roadmap. Done (branch `agent-background`).

**Phase 4: cheaper and safer.**
1. Native segmented storage for parked rows; delta park, partial restore, covered eviction (5.6).
2. The storage hold (5.7), measured on Qwen4-35B-A3B: decode hit rate before and after a swap.
3. `PrefixStoreMemory` in the governor (6.2).
4. Trim the checkpoints per entry if budgets prove tight (5.5).

**Phase 5: optional, each needs its own evidence.**
1. A disk tier for evicted entries and for restarts (the roadmap's disk prefix cache: files named by the token log's hash, a space budget).
2. A VRAM tier: a second KV slot when the plan leaves VRAM unused (dense models that fit with room to spare).
3. Restoring the main conversation while the queue is idle after a side request.

## 14. As built

Phases 1 to 3 landed as designed, with these differences.

- **Superseding** (5.8). An older entry is dropped when its token log is a prefix of the newer one's and the newer one can resume at least where the older one's next request would: `newer.SettledLength(older.Length) >= min(older.Length, older.PromptLength) - ContinuationSlack`. For KV-only models that is any prefix; for hybrid models it is the case where the newer entry still holds a checkpoint near the end of the older prompt. "Holds no restore point the new one lacks" was stricter than needed and dropped nothing in practice.
- **The continuation test** (5.4) compares the raw common prefix of the prompt and the live log, not the settled keep length: on a hybrid model the settled length falls back to a checkpoint 4 tokens before the end, which would make every continuation look like a divergence.
- **Storage** is managed arrays (`GC.AllocateUninitializedArray` for the readbacks), as phase 2 planned. Evictions under pressure run an aggressive full collection so that the large object heap returns the memory at once.
- **The RAM check before a park** (6.2, `Session.MakeRoom`): commit headroom and available RAM must both stay above `CommitReserve` (4 GiB) after the park, else older entries go first and, failing that, nothing is parked. Our own mapped model pages count as available: on Qwen4-35B-A3B the experts read through the mmap fill the RAM (Windows reports 0.3 to 0.8 GiB available with 19 GiB of the file in our working set), and those clean pages are what the OS takes first. Commit headroom is never relaxed. The working set's shared part comes from `PROCESS_MEMORY_COUNTERS_EX2.PrivateWorkingSetSize`.
- **The planner's `auto`** (6.1) counts the mmap's page cache as a host item, and where that leaves less it budgets two conversations of 17K tokens (`PrefixCachePageCacheEntries`) beside the page cache: a parked conversation saves a prefill of 30 s or more, the page cache it displaces costs a few SSD reads of cold experts. On the dev machine: Qwen3.5-9B and Qwen3-8B 4.6 GiB (about 5 and 4 conversations), Qwen4-35B-A3B 1.5 GiB, Qwen3.5-35B-A3B 1.3 GiB, Qwen3-30B-A3B 3.0 GiB (2 conversations each).
- **The governor** (6.2) calls a `HostCache` hook instead of an `IElasticMemory` item: under RAM pressure it releases parked entries except the newest, then the RAM arena, then the newest. Like the park check, the hook treats our mapped pages as available, so the permanent "low RAM" of an mmap model does not empty the store.
- **`cache_prompt: false`** no longer clears the session in `ChatRunner`; it is passed down as `GenerationOptions.CachePrompt`, so the state it replaces is parked (rule 4).
- **Logs** use the source `prefix-cache:` (the engine's event parser now takes hyphenated sources). The request log shows `17.9K restored from RAM` and `evicted from RAM`; `/health` has `prefix_cache`; the Server page's memory line shows the store; the app's Settings has "Conversation cache" (`auto`, `off`, a size).
- **Not built**: the storage hold (5.7; on Qwen4-35B-A3B a 64K clear and restore gives two expert-cache pages back and takes them again), phase 4 (native segments, delta parks, partial restores, `PrefixStoreMemory`), the CLI's `/clear` dropping covered entries, and the image and growth-fallback round-trip tests of section 12. Phase 5 is out of scope.

### 14.1 End to end

`dllm serve` on the RX 6800, 64K context, the recorded agent requests (`max_tokens` 32, greedy), each sequence on a fresh server, wall time per request:

| Model | Sequence | Request | Prompt | Cached | `--prefix-cache off` | `auto` |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | Crush | main request | 12,874 | 0 | 13.7 s | 13.7 s |
| | | title request | 175 | 0 | 0.7 s | 0.9 s (main state parked: 654 MiB, 0.21 s) |
| | | main request again | 12,874 | 12,870 | 13.5 s | **0.53 s** (restored, 0.11 s) |
| | Claude Code + chat | Claude Code turn 1 | 20,446 | 0 | 23.9 s | 23.9 s |
| | | chat turn | 116 | 0 | 0.5 s | 0.8 s (Claude Code parked: 891 MiB, 0.33 s) |
| | | Claude Code turn 2 | 20,554 | 20,446 | 24.0 s | **0.93 s** (restored, 0.15 s) |
| Qwen4-35B-A3B | Crush | main request | 12,771 | 0 | 34.7 s | 37.9 s |
| | | title request | 187 | 0 | 1.6 s | 5.2 s (main state parked: 633 MiB, 1.84 s) |
| | | main request again | 12,771 | 12,767 | 32.2 s | **1.07 s** (restored, 0.19 s) |
| | Claude Code + chat | Claude Code turn 1 | 20,348 | 0 | 49.9 s | 53.8 s |
| | | chat turn | 128 | 0 | 1.6 s | 2.3 s (Claude Code parked: 821 MiB, 0.52 s) |
| | | Claude Code turn 2 | 20,450 | 20,348 | 48.8 s | **2.17 s** (restored, 0.15 s) |

- The agent's next request after a side request or a chat turn drops from the full prefill (13 to 49 s) to 0.5 to 2.2 s, on both models. The prompts are the recorded fixtures (12.9K and 20.4K tokens), not phase 0's 17.2K.
- The side request pays the park: 0.2 to 0.5 s, except the first park on Qwen4-35B-A3B (1.84 s, with the title 3.6 s slower than without): with the RAM full of the mmap's experts the first 633 MiB of fresh pages cost page faults and evicted expert pages the title then read again. The 1.5 GiB budget held both conversations (1.4 GiB).
- `--prefix-cache off` stands for master (the same build without the cache, no separate master run); the 35B run before the mapped-page fix (`auto` refusing every park for lack of available RAM) gave the same times as `off`.
- The Claude Code launch's background-traffic variables and the Chat page's "slows the agent" line are removed, after Claude Code and opencode were run through their own clients against the prefix cache ([design-app.md](design-app.md#12-what-agents-need-from-the-server), S6). opencode's title stays off: it costs thinking, not an eviction.

### 14.2 Towards the disk tier

The store is shaped for a disk tier behind it (keys, format, eviction inputs), without one:

- **Prefix-granular keys.** Every snapshot carries `Blocks` (`PrefixBlocks`): a chained FNV-1a hash of tokens [0, p) and their media keys at every 256 tokens, at each restore point, the prompt end and the length, each marked restorable or not. Two logs share a block exactly when they share that prefix, so "abc" stays addressable inside "abcde" (`PrefixBlocks.LongestShared`), and on a hybrid model only the checkpoint blocks are resumable. The RAM tier still matches by comparing token logs, which it holds anyway.
- **Self-describing entries.** The store stamps each snapshot with a `SnapshotIdentity`: a hash of the GGUF headers (every metadata value and every tensor's name, type, shape and offset), the dominant quant types, the LoRA set (file names, sizes, scales), the context, the RoPE metadata and the layout version (`SnapshotIdentity.CurrentLayout`), with one `Key` over them. `KvCacheState` is already device-independent (token log, M-RoPE positions, media keys, per-layer rows, recurrent states and checkpoints), so the per-entry file is `Identity + KvCacheState (main and draft) + Blocks`; the serializer is not written.
- **Eviction inputs.** `PrefixEntry` keeps `Restores` (hits), `LastUsedTime` (parked or last restored) and the snapshot's `Bytes`, beside the RAM tier's `LastUsed` counter. The RAM tier keeps its LRU order (with superseding and covered-first) as designed; a weighted score is the disk tier's.
- **What a block split would add.** An entry is still one snapshot per conversation in RAM. Storing per-block segments (the KV rows of [p_i, p_(i+1)) plus the recurrent state at p_(i+1) when restorable) is phase 4's segmented storage (5.6) and would let a longer entry's eviction keep its shorter prefix in RAM too.
