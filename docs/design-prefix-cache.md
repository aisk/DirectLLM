# Prefix cache

A session holds one KV cache, so a request with another prompt (an agent's title request, a chat turn beside an agent, a sub-agent) replaces the conversation in it, and the next request of that conversation would read its whole prompt again. The prefix cache prevents this in two tiers. The **RAM tier** copies the conversation a request would replace to host memory and copies it back when a later request continues it. The **disk tier** keeps long prefixes (an agent's system prompt and tools, conversations that were returned to) across restarts, and takes a conversation that neither VRAM nor RAM can keep. Each tier has its own setting and works without the other. On hybrid models, **anchors** (copies of the recurrent states at chosen positions) let another conversation on the same prefix resume in the middle of it.

The code is `src/DirectLLM/Runtime/PrefixCache/`, `Session.PrefixCache.cs` and `Session.PrefixDisk.cs`. The options are in [reference.md](reference.md), the app's settings in [app.md](app.md). The choices behind the design are in [decisions.md](decisions.md#prefix-cache-one-live-kv-parked-conversations-in-ram). Measurements are from the dev machine (RX 6800 16 GB, Ryzen 7 5700X, 32 GB RAM); numbers marked *derived* are computed from model shapes and measured rates.

## What a lost prefix costs

Prefill for real prompts runs at about 900 tok/s on Qwen3.5-9B Q4_K_M and 335 to 411 tok/s on Qwen4-35B-A3B. First prompts of agents, in tokens of the Qwen3.5 tokenizer: Claude Code 20.5K, Crush 17.2K, Codex 9.1K, opencode 6.8K. Without the prefix cache, on the 9B:

| Case | Cost |
|---|---|
| Crush's two title requests (175 tokens) after its first main request | 20 s of a 42 s task, once per session |
| A chat turn beside an agent | 20.5K tokens (24 s) for Claude Code's next request, more as its conversation grows |
| Switching conversations on the Chat page | The other conversation's length at 900 tok/s |
| A sub-agent with its own system prompt | A full prompt at every hand-over |
| The first request after a load | The agent's whole first prompt |

## Terms

- **Live state**: the session's KV cache (`KvCache`) in VRAM, and on the CPU for CPU layers.
- **Parked entry** (`PrefixEntry`): a session state in host memory, immutable, with its token log.
- **Recurrent state**: what a Gated DeltaNet layer (Qwen3.5, Qwen4; the PLE convolution history is in the same buffer) or another recurrent layer holds. It is the state after exactly N tokens and cannot be cut. A model with such layers is called hybrid here, one without them KV-only.
- **Restore point**: a position a state can resume at. For a KV-only model any position, but with sliding-window layers only those the rows kept still cover ([limits](#limits)); for a hybrid model the live position, the up to 4 checkpoints per layer (`CheckpointRing`, taken after prompt batches, the newest 4 tokens before the prompt end) and the anchors.
- **Keep length** of a prompt against a state: their common prefix (token ids and the media keys of image slots), at most the prompt length minus one, settled down to a restore point.

## Size of a state

Rows are fp16 K and V; hybrid models add recurrent states that do not grow with the length (*derived*):

| Model | KV per token | Recurrent state, one copy | A 17.2K-token prefix |
|---|---|---|---|
| Qwen3-8B (36 attention layers, KV dim 1024) | 144 KiB | none | 2.4 GiB |
| Qwen3.5-9B (8 of 32 layers attention, KV dim 1024) | 32 KiB, 36 with the MTP layer | 24 layers x about 2.1 MiB = 50 MiB | 0.54 GiB of KV + 50 MiB per state copy |
| Qwen3.5-35B-A3B, Qwen4-35B-A3B (10 of 40, KV dim 512) | 20 KiB, 22 with the MTP layer; Qwen4 about 10% more for the indexer keys | 30 x about 2.1 MiB = 63 MiB | 0.34 to 0.41 GiB + 63 MiB per state copy |

A parked entry of a hybrid model holds up to 5 state copies (live and 4 checkpoints): 250 MiB on the 9B, 315 MiB on the 35B models.

## Parked conversations

- **Snapshot** (`SessionSnapshot`): the main and MTP draft caches' `KvCacheState` (token log, M-RoPE positions, media keys, per layer the K/V rows, QSA indexer keys, recurrent state and checkpoints), the prompt length of the request that last ran on it, its anchors, and per layer the row layout. The layout is the same on every device, so a snapshot can be restored into GPU layers, CPU layers or a mix; the layer rebuild uses the same type. Storage is managed arrays, readable from the disk writer's thread while the store evicts the entry.
- **Store** (`PrefixStore`): one per engine, used under `Engine.Gate`. It holds the entries (at most `MaxEntries` = 16) and the anchors under one byte budget. It outlives device loss and layer rebuilds, and goes with the engine. LoRA adapters are fixed at load, so every entry fits the engine it was parked in.
- **Park** (`Session.Park`): settle the recurrent layers on a length they all hold, run the draft head's pending rows, flush, read everything back. The live state is unchanged.
- **Resume** (`Session.Resume`): flush, reserve the positions (the KV cache grows as for a long prompt, taking pages back from the expert cache), upload. The entry stays in the store.
- **Failures**: a park that runs out of host memory parks nothing and halves the budget; a restore that fails (no VRAM for the growth) leaves an empty live cache, the whole prompt is prefilled and the entry stays. Device loss takes the usual recovery path, and the next matching request restores from the store.

`Session.Sync` asks for a decision after `BeginForward` and before it truncates the live cache, so every caller of a session (the server's APIs, the app's chat, `dllm run`) gets it, on the thread that may use the device. A swap is not cancellable.

## The park and restore rule

`PrefixCachePolicy.Decide` is a pure function over lengths and bytes; `PrefixCacheOptions` has the thresholds. With `keepLive` the live state's keep length and `best` the largest keep length among the parked entries and the disk's candidate:

1. **Restore** `best` when `best >= keepLive + MinRestoreGain` (512 tokens).
2. **Park the live state** first when all of these hold:
   - it loses at least `MinParkTokens` (512): its whole length when something is restored over it, else its length minus `keepLive`;
   - the prompt does not continue it. It continues it when the raw common prefix reaches `live.PromptLength - ContinuationSlack` (64): the prompt then diverges only in the previous reply, which chat templates render again (without the think block), so every ordinary turn drops that tail. The raw prefix is compared, not the settled one, which on a hybrid model falls back to a checkpoint and would make each continuation look like a divergence;
   - no entry already covers it (its tokens start with the live log and it can resume where the live conversation continues);
   - its bytes fit the budget on their own, and there is room in RAM ([Host memory](#host-memory)).
3. Otherwise go on with the live state.

`cache_prompt: false` restores nothing and keeps nothing of the live state, but the state it replaces is still parked.

Example (9B, Crush): the main request leaves 17.2K tokens and a reply. The title request shares only the template's first tokens, so the main state is parked and the title runs on an empty cache. The next main request keeps 17.2K tokens of the entry against a few of the live state: the entry is restored, and the title's 215 tokens are dropped as too short to park.

**Superseding.** Adding an entry drops each older one whose token log is a prefix of the new one's, if the new one can resume where the older conversation continues: `newer.SettledLength(older.Length) >= min(older.Length, older.PromptLength) - ContinuationSlack`. For a KV-only model that is any prefix; a hybrid entry must still hold a restore point near the end of the older prompt.

## Held conversations

With KV first (`EngineOptions.KvFirst`, on by default; the debug key `prefix-hold=off` turns only this off), a large conversation is not copied at all when a short request replaces it. It stays in VRAM, untouched, and the request runs in a **temporary KV** beside it (`Session.Held.cs`). `Session.Displace` tries the steps in order and logs one line with every step's reason when none works: hold, park in RAM, [write to disk](#a-conversation-that-only-the-disk-can-keep), drop.

- **Without RAM.** The hold depends on KV first, not on the RAM budget. With no RAM for parked conversations (`auto` finds under 512 MiB to spare, as with a long context whose experts fill the RAM, or `--prefix-cache off`) a replaced conversation that loses 2048 tokens or more (`NoRamHoldMinTokens`), or 4096 where an expert cache gives up VRAM for the temporary KV (`NoRamHoldMinTokensBesideExperts`; [measured](decisions.md#held-conversations-without-ram-2048-tokens-or-4096-beside-an-expert-cache)), is a candidate, since the alternative is reading it again. `off` turns off parking only: it is a statement about RAM, and a hold copies nothing. The store then holds no entries, and anchors only for the disk tier. To keep nothing at all, turn KV first and the disk tier off as well.
- **When.** The rule above would park the live state or finds it over the budget; its park would take more than `min(budget, HoldMinBytes)` (1 GiB: below that a park takes a fraction of a second); nothing is held yet; and the temporary KV fits the room. A state that an entry already covers is not held. Neither is one of which the request would reuse so much that reading it again in the temporary KV takes longer than the park and the restore or, when it cannot be parked, than reading the lost rest again.
- **Size.** The prompt (or the entry it is restored from), plus the reply limit, at most 4096 tokens of it, in steps of 4096 positions, plus 8 copies of every recurrent state. In VRAM it may take a quarter of the expert cache and a quarter of what is free beyond the growth the plan keeps for the conversation. For CPU layers the commit of a second KV must fit above the RAM reserve.
- **Memory.** The expert-cache pages are released before the temporary KV is allocated, all of it at once, and they go back when it ends. When the attempt fails nothing has changed and the next step runs. When the conversation in the temporary KV outgrows it, in a reply or with its next prompt, it stays and the held one **gives way** (`Session.GiveWay`): it goes through the same steps as any displaced conversation (`KeepOrDrop`: park in RAM, else write to disk, else drop with the reasons logged), so a hold never fails a request.
- **Return.** A temporary state under `MinParkTokens` (a title) is dropped at the end of its request, also a cancelled or failed one. A longer one (a sub-agent's) stays for its next turns, until a prompt continues the held conversation: that is a candidate of the rule above, tried before the entries, but only for prompts that continue it, since going back for a mere common prefix would cut it. The temporary state is then parked by the usual rule.
- **Limit.** A held conversation that nobody returned to for 30 minutes (`HoldLimit`) goes through the same steps and frees its VRAM when the engine is idle, never before a request, which would wait for another conversation's write (the memory governor's idle check; a request that arrives meanwhile ends the write before its next block, the file at hand is given up, and the next check goes on from the files written). When neither RAM nor disk takes it, it stays held, and the next try is 30 minutes later; on a hybrid model it loses its last reply only if the write failed after the last rows.
- **Draft head.** The trunk features the draft head has not read yet are in a store of the model, so the held side takes a copy of its rows along.
- **Seen.** `GenerationStats`, the request log and `/health` (`held_tokens`, `held_bytes`) give the held tokens and bytes, also without a RAM budget. The `dev` measurement commands run with `prefix-hold=off`.
- **Ends.** A layer rebuild, an unload and `Clear` end the hold first; device loss drops both states. A layer rebuild that another session's turn would start waits while a reply runs beside a held conversation, and is considered again at the next turn.

## Host memory

**Budget** (`--prefix-cache`, `PlacementSolver.PrefixCacheAuto`). `auto` is a quarter of the RAM left after the plan's host items (weights the CPU reads, CPU layers' KV, the expert arena, the vision encoder, LoRA pairs), the page cache of experts read through the mmap, and `HostReserveBytes` (4 GiB); at most 8 GiB, and off below 512 MiB. Where the mmap's page cache leaves less, the budget is two conversations of 17K tokens instead (at least 512 MiB, at most a quarter of the RAM left before that page cache): a parked conversation saves a prefill of tens of seconds, the page cache it displaces costs a few SSD reads. The budget is a ceiling, not a reservation. On the dev machine: Qwen3.5-9B and Qwen3-8B 4.6 GiB (about 5 and 4 conversations), Qwen4-35B-A3B 1.5 GiB, Qwen3.5-35B-A3B 1.3 GiB, Qwen3-30B-A3B 3.0 GiB (2 conversations each). The plan's VRAM does not change. These are the figures with `--kv-first off`, and for dense models.

**KV first** (`--kv-first`, on by default; `PlacementSolver.KvFirstSplit`). On a MoE model with experts in host memory, an `auto` budget may take RAM from them. The conversations ask for one conversation of the whole context or two of 17K tokens, whichever is larger, at most 8 GiB. The budget then steps down by 256 MiB until each of these stays within 10% of the plan with the option off: decode with the context half full, decode with it full, the seconds of a steady agent turn and the seconds of a cold 20K request ([design.md](design.md), "Agent turns, speed lines and fit"). When no budget above the one with the option off does, that one stays. Where that is 0, nothing is parked in RAM: a long conversation is [held in VRAM](#held-conversations) beside a short request, or [written to disk](#a-conversation-that-only-the-disk-can-keep) when it came back before or takes 30 s to read. An arena is built smaller, never below its minimum; a rebuild keeps the store's budget of the load and sizes the arena beside it (`KvFirstKeep`), counting the RAM this process holds as free (`SystemMemory.Info.AvailableForRebuild`), and the budget gives way only to the arena's minimum, until a rebuild finds the RAM again; the mmap's page cache gives way only as conversations are parked. The estimates shown count the store as full, with the option on or off (`PlacementPlan.Shown`); beside the mmap, choices read them without the budget, which is only a ceiling, and the prefill estimate is the worst case: every expert that lost its RAM is read from the SSD. A given `--prefix-cache` size or `expert-arena` turns the split off. `dllm plan` prints what the RAM went to, or what stopped it, on its `KV first:` line. Figures: [decisions.md](decisions.md#kv-first-the-hold-and-ram-from-the-experts-where-it-is-nearly-free).

**Check before a park** (`PrefixStore.MakeRoom`). Commit headroom and available RAM must both stay above `CommitReserve` (4 GiB) after the park; otherwise the memory of entries that already left is released first (next paragraph), then entries are evicted, and if that does not help nothing is parked. Our own mapped model pages count as available RAM (the shared part of the working set, from `PROCESS_MEMORY_COUNTERS_EX2.PrivateWorkingSetSize`): on Qwen4-35B-A3B Windows reports 0.3 to 0.8 GiB available with 19 GiB of the file in our working set, and those clean pages are what it takes back first. Commit headroom is never relaxed.

**Entries that left.** A park copies the state into new arrays, and the older copy it supersedes has no owner from then on, but its memory is free only after a full collection: about 1 GiB a turn with two conversations of 30K tokens. The store counts these bytes (`PrefixStore.DeadBytes`).

- **Idle.** From 64 MiB on, an engine that is idle for 0.5 s between turns runs a plain collection (`Engine.CollectDeadWhenIdle`): tens of milliseconds, and the heap keeps much of the memory for the next park ([measured](decisions.md#replaced-copies-of-parked-conversations-a-plain-collection-on-an-idle-engine)). It cannot be ended, so it does not start while a request waits, and one that arrives during it waits for its end. The idle writes and the disk queue go first, for at most 10 tries of 0.5 s: what the queue holds cannot be freed, and it stays counted.
- **RAM is short.** `MakeRoom`, and the governor before it evicts a conversation, return the memory to Windows with an aggressive collection, only if there are 64 MiB to return, or what the park lacks: not what the disk queue holds, and not again at every check while RAM stays short. It moves the live copies, about 0.2 s per GiB of them, while the request waits.
- **Log.** Every park logs the bytes allocated, the collections and the pause during it.

**Governor** ([design-memory.md](design-memory.md)). Under RAM pressure `MemoryGovernor.HostCache` releases parked entries except the newest, then slots of the RAM expert arena, then the newest entry: a parked prefix costs one prefill to lose, an arena slot costs decode speed for the rest of the session. The hook applies the same reading of available RAM, so the permanently low figure of an mmap model does not empty the store. Evictions under pressure run an aggressive full collection so that the large object heap returns the memory at once.

A reply does not wait for the disk (`Engine.EvictForRam`). An entry worth writing goes to the writer, and its memory is freed once it is written; the governor counts it as on its way and takes nothing more for it. It is dropped, with a log line, when the queue has no room, or when RAM is critically short: under half of the governor's reserve, physical or commit, or Windows signals low memory. Then the queued jobs are dropped too. Only on an idle engine between turns does the governor write what the queue has no room for itself, for at most 5 s together (`WaitedWriteSeconds`); a request that arrives ends the write before its next block, and what is not written by then is lost.

## Chains and blocks

Every tier names a prefix by a chained hash (`PrefixChain`). The hash at position `p` covers the token ids and media keys at `[0, p)`:

```
h(0) = H(salt)
h(p) = H(h(b), tokens [b, p), their media keys)     b = the largest multiple of 256 below p
H    = SHA-256 truncated to 128 bits; ids as little-endian int32, a media key after a -1 marker
```

Two logs have the same hash at `p` exactly when they share that prefix. A **block** is `BlockTokens` = 256 positions; a prompt is hashed at its block boundaries (80 hashes for 20K tokens, under a millisecond). The salt is the cache folder's, or random per process without a disk tier. The RAM tier matches entries by comparing token logs, which it holds anyway, and uses hashes for anchors, wanted positions and evicted conversations (the last 16 by their first block, to report that a request lost a prefix; the last 64, dropped ones included, by the point where they resume, to tell that they came back). The disk stores no tokens and matches by hash alone.

K and V rows, indexer keys and the draft layer's rows at position `i` depend only on tokens `[0, i]`, so a shorter prefix of stored rows is a truncation. 256 is a multiple of the largest QSA pool size, so pooled indexer keys also cut at a block boundary. A match on disk costs up to 255 tokens read again.

## Anchors

A conversation's checkpoints all lie near its prompt end, so without anchors a second Claude Code session in another folder, which shares the first 20K tokens and diverges at the environment block, would keep nothing on a hybrid model although every KV row is there. An **anchor** (`PrefixAnchor`) is a host copy of every recurrent layer's state at one position, named by the chain hash there: 50 MiB on the 9B, 63 MiB on the 35B models. The prefix `[0, p)` is restorable when the rows before `p` and an anchor at `p` are at hand; the rows may be live, parked or on disk.

**Where they are taken.** The prefill ends a batch at each position, flushes and reads the states back. The positions lie on block boundaries at or above `MinPosition` (1024):

1. **Marks**: the end of the first turn (the system block, which holds the tool definitions) and of the last message before the final user turn. They are the end-of-turn tokens of the chat template in the rendered prompt (`TemplateMarks`), which message text cannot contain as a token. A raw completion prompt has none.
2. **Grid**: every `GridTokens` = 4096. It bounds the loss when a divergence falls between marks. The expected loss is half of it: 2.3 s on the 9B, about 5.5 s on the 35B (*derived*).
3. **Wanted**: when a prompt's rows reach at least 512 tokens past the point where the states can resume, that boundary is remembered (the last 64), and the prefill that follows takes an anchor there. A divergence costs the distance to the previous anchor once.

**Use.** A truncation of the live state resumes at an anchor when it is above the position the layers settle on themselves; a parked entry carries the anchors of its prefix. A capture is one readback of 50 to 63 MiB (10 to 13 ms at 5 GB/s, *derived*). The live conversation holds at most `MaxSessionAnchors` = 8, dropping grid anchors before wanted ones before marks, the most crowded first. Anchors count against the RAM budget and are dropped when no entry, live conversation or disk file holds their rows. With a disk tier they may take 256 MiB (`DiskAnchorBytes`, four on the 35B models) where the budget is smaller or 0, since a hybrid conversation without one cannot be restored from disk; the live conversation then holds as many as fit.

## Eviction score

Both tiers evict the lowest score first (`PrefixScore`):

```
score   = F x saved / bytes
F       = the use count, each use decayed by 2^-(age / H);  on a use: F <- 1 + F x 2^-((now - last) / H)
saved   = seconds to get the object without the tier - seconds to serve it from the tier
H       = 1 hour in RAM, 7 days on disk
```

- **Leaf first**: an object that another remaining one extends does not leave before it, so a shared head outlives its tails. Ties go to the older last use.
- **RAM**: `saved` is an entry's prefill minus its upload; an entry the live state covers saves nothing and goes first. An anchor saves the prefill of at most one grid step. Uses are the park, each restore, and each request that reuses the live state an entry covers. The entry just added and the one about to be restored are pinned.
- **Disk**: an extent saves its tokens' prefill, an anchor the prefill from the previous anchor written with it, both at the writer's prefill rate, stored in the file's index record. The figure is in seconds, so files of different models compare. A use is a restore that read the file.
- On the 9B, KV rows in RAM save 32 s per GiB and a grid anchor 93 s per GiB (*derived*). A dense model's rows score about half a hybrid model's and leave first when two models share the disk budget.

**Rates** (`PrefixRates`): the prefill rate is a moving average (0.7 old, 0.3 new) of this model's prefills of 1024 tokens or more, 500 tok/s before the first one (100 on the CPU); the upload rate is a constant 5 GB/s; the disk's rate is measured ([Cache folder and drive](#cache-folder-and-drive)), with 5 ms of latency per file and 1 GB/s assumed while unknown.

## Disk files

```
<cache folder>/                      default: %LOCALAPPDATA%\DirectLLM\prefix-cache
  cache.json                         format version, salt (16 random bytes), creation time
  gc.lock                            held while evicting, compacting or clearing
  write-rate.txt                     the rate of this folder's own writes, in bytes per second
  <identity key>/                    32 hex digits
    identity.json                    the identity's fields in clear, with the model file's name
    index.bin                        the last compacted index
    journal-<process>-<random>.log   one per writing process
    kv/<2 hex>/<chain hash>.kvx      extents, named by the chain hash at their end
    an/<2 hex>/<chain hash>.anc      anchors, named by the chain hash at their position
```

A `cache.json` of another format version (`DiskFormat.Version`, 1) empties the folder.

An **extent** holds consecutive blocks of one chain: at most 16 (4096 tokens) and at most 256 MiB. A full extent is 144 MiB on the 9B and 102 MiB on the 35B; Qwen3-8B fits 7 blocks (252 MiB). The last block of a conversation's tail may hold fewer than 256 tokens and is zero-padded. All numbers are little-endian, every part is padded to 4 KiB, and checksums are XXH3-64:

```
header:
  magic "DLPX", format version, header bytes, identity key
  first position, block tokens, block count, tokens in the last block, bytes per padded block
  chain hash before the first block (the parent)
  flags: has media, has draft rows; draft rows, layer count, draft layer count
  layer table, then the draft layers' table: kind, K row bytes, V row bytes, indexer row elements, pool ratio, state floats
  per block: chain hash at its end, checksum of its payload
  checksum of the header
blocks:
  per layer with rows: K rows, V rows; QSA: raw indexer keys, pooled keys
  the MTP draft layer's K and V rows, when the draft cache covered the prefix
```

A block's bytes are contiguous, so a prefix of an extent is one sequential read, and a bad block invalidates only what follows it. A reader that expects other row shapes rejects the file by its layer table; a model loaded without its MTP head reads the trunk rows and skips the rest.

An **anchor file** is a header (magic `DLPA`, version, identity, position, chain hash, per recurrent layer its index and float count, checksums of the states and of the header) and the fp32 states in layer order.

Token ids, M-RoPE positions and media keys are not stored: a restore takes them from the request's prompt, which is the same there by the chain hash.

## Index and journals

- **The files are the truth**; the index (`DiskIndex`) caches their headers and holds the use statistics: per file its hashes, positions, size, `saved`, `F`, last use, hits and creation time, plus the sightings of divergence points (at most 4096).
- Each process appends to its own journal: `add`, `remove`, `use` and `seen` records, each with a length and a checksum. Records hold absolute values, so applying one twice changes nothing; a torn last record ends the journal.
- **Compaction** (under `gc.lock`, when it is free) writes `index.bin` through a temporary file and a rename, then deletes the journals; a live process holds its journal open without delete sharing, so that one stays. At open it follows the merge of every journal. At close, and when this process's journal passes 1 MiB, it writes this process's own index: files that another process added meanwhile are found again by the next reconciliation, without their statistics.
- **Reconciliation** at open: a file the index lacks has its header read and is added with one use, dated when the file was written but at most a day ago; a record without a file is dropped; a file with an invalid header is deleted. A missing or corrupt index is rebuilt this way and loses only the statistics.
- The index loads on a background task after the model. A request that comes earlier sees an empty disk tier and does not wait.

## Crash safety

- A file is written to `<name>.<process>-<random>.tmp`, flushed (`FlushFileBuffers`), renamed to its name, then journalled. If the name exists, the temporary file is deleted: same name, same content.
- Files are immutable once named, so a crash leaves a temporary file or a whole file. Temporary files older than a minute that nobody holds open are deleted at the next open.
- A reader checks each header (magic, version, checksum, lengths, identity, name, layouts) and each block's checksum. A file that fails is deleted and leaves the index, and the restorable prefix gets shorter; the request goes on.
- A conversation that grows is written as new extents after the whole blocks already on disk. Its partial last block is written again, and on a hybrid model an anchor at its new end.

## Model identity

A state is valid only for the weights and numerics that produced it. The folder name (`SnapshotIdentity.Key`) hashes:

| Field | Source |
|---|---|
| Model header | The file length, every metadata value (array metadata by element type) and every tensor's name, type, shape and offset; the RoPE keys and tensor types also on their own |
| Model content | Per shard, SHA-256 over the length and 64 pages of 4 KiB spread evenly over the tensor data (`ContentFingerprint`), so a fine-tune with the same layout differs; computed at each load |
| Vision encoder | The same fingerprint of the mmproj file, or none |
| Adapters | Each adapter's fingerprint and scale, in order |
| Layout version, numerics epoch | `CurrentLayout` (row formats); `CurrentNumerics`, raised when an engine change makes old states wrong, not merely rounded differently |
| KV format | `f16` or `q8h` (`--kv-type`): the states of each file beside the other's instead of emptying the folder |

Not in the key: the context size (a prefix of `p` tokens fits any context of at least `p`, and `--context auto` varies between runs), the chat template and reasoning effort (they change the tokens), sampling, and placement, batch size, DirectML and the GPU model, which change rounding only: such a restore continues like a state moved by a layer rebuild, bit-exact on the same placement and within its tolerance on another.

## Write triggers

| Trigger | What is written | When |
|---|---|---|
| T1 stable head | The prompt up to its first end of turn (system prompt and tools), snapped down to a block boundary, with its anchors | After the reply of the request that prefilled it |
| T2 seen twice | The prefix where the prompt left another conversation (live or parked) inside that one's prompt | As T1 |
| T3 returned to | A parked conversation the first time a request returns to it; after that only when what is not on disk yet takes 30 s or more to read again (`SpillUnprovenSeconds`). Not a restore of a prefix that another conversation shares | 10 s after the restore (`ReturnWriteDelaySeconds`), if the queue has room; [a copy larger than the queue](#a-copy-larger-than-the-queue) without it |
| T4 evicted | An entry that the RAM budget, a rebuild that leaves less RAM, or RAM pressure evicts (not one superseded), by the rule of T6: it came back before or takes 30 s to read | By the writer, at once. When the queue would hold more than 1 GiB (`MaxQueuedBytes`; 256 MiB without a RAM budget) or, if that is more, a quarter of the RAM budget, and when a park or a rebuild needs the RAM: before the eviction, [the request waits](#a-conversation-that-only-the-disk-can-keep) as in T6. For the memory governor see [Host memory](#host-memory) |
| T5 unload | The conversations of the open sessions, the parked ones and those queued for the writer, the most valuable first | At a graceful unload or exit: [the unload waits](#saving-at-unload) |
| T6 replaced | A conversation that a request replaces, or a held one that gives way, when neither VRAM nor the RAM budget keeps it, and it came back before or takes 30 s to read | Before it is replaced: [the request waits](#a-conversation-that-only-the-disk-can-keep) |

The scope setting limits the disk to T1 and T2 ("System prompts and tools only"); the default is all six. `--debug prefix-disk-write=T1+T3` picks triggers. A raw prompt has no end of turn and so no stable head. On a hybrid model T1 and T2 need a live anchor exactly at the end of the prefix. T3 to T6 write up to the restore point 4 tokens before the end of the last prompt, where the next turn diverges, with the states there as a tail anchor.

T3 is there for what a crash would lose; a conversation in RAM is written anyway when it is evicted or at the unload. So two conversations that alternate in RAM cost one write each, not their new blocks and a tail anchor of 50 to 63 MiB at every switch. A conversation's older tail anchors stay until the age limit or the budget takes them: the index does not tell them from anchors that other prompts resume at.

Every write must also pass:

- the prefix has at least `MinDiskTokens` = 2048 tokens;
- prefilling it takes at least `MinDiskGainSeconds` = 2 longer than reading it back;
- the day's write cap ([Daily write cap](#daily-write-cap)); past it only stable heads are written;
- the budget and the free-space floor, after eviction ([Disk budget](#disk-budget)).

The quarter-of-the-prefill check of T6 is not among them for what the writer does in the background, T4 included: nobody waits there, and the rule of what comes back, the gain and the day's cap bound the writes.

An ordinary turn of the conversation that stays live is never written, nor the state of a request with `cache_prompt: false`.

#### A copy larger than the queue

The limit of T4's queue, max(1 GiB, a quarter of the RAM budget), bounds the copies that left the RAM tier. T3's copy is still in it, so a conversation over the limit (from about 32K tokens on the Qwen4 35B) is written from the entry itself: the job counts nothing in the queue and RAM holds no second copy (`Session.WriteFromEntry`).

- **When.** When reading again what is not on disk takes 30 s (`SpillUnprovenSeconds`), the first time too. The rows of a token are written once, and each piece ends with a copy of the recurrent states. These writes stay under half of the day's cap (`LargeReturnCapShare`).
- **A longer copy replaces the entry.** The write moves on to it and keeps its time, whatever is left to write: the 30 s were asked at the return, and a piece that was begun is finished with the states at its end. Two conversations that take turns replace their copies every 5 to 8 s, before the 10 s are over, so a write that ended with its entry would never start. One under way ends after its file; the next goes on from the files there.
- **The reply comes back changed**, or without its reasoning, as many agents send it. The longer copy then does not replace the entry ([superseding](#the-park-and-restore-rule) asks for all of its tokens), so RAM holds both until the budget evicts one. The entry keeps its write, which covers the conversation up to the end of its last prompt. A return to the longer copy writes only the rows after that and one more copy of the states (63 MiB on the Qwen4 35B), and only when they are 30 s of prefill; until then a crash loses them. The changed reply itself is read again in any case.
- **The entry is evicted.** The write ends after its file, and T4 decides about the rest.
- **RAM is critically short.** The write ends before its next block, the file at hand is given up, and it does not come back. Until the writer lets go, the bytes count as on their way.
- **An unload** ends these writes first and writes the entries itself.

What a crash still loses: of such a conversation up to 30 s of prefill and what came since the last return, or all of it before the first return; and all of one that only stayed live or held.

**The writer** is one background thread per engine with a queue of immutable sources: a parked snapshot, or the host copy that T1 and T2 read back under the gate after the reply, so the time to the first token does not change. The host copies waiting for it take at most 1 GiB, or the RAM budget if that is more, and 256 MiB without one; a larger T1, T2 or T5 prefix is written straight from the cache as T6 is. For T1 and T2 that waits until the engine has been idle for 0.5 s (`Session.WriteWhenIdle`), so the request ends first; a conversation held aside meanwhile is written from its own cache; a request that arrives ends the write before its next block, the file at hand is given up, and the next idle moment goes on from the files written, or the unload. The thread cuts rows per block out of the per-layer arrays without a second copy of the state, writes unbuffered in Windows' background mode (low IO and memory priority), and skips what the index already has. Buffered writes would fill the standby list, which on the MoE models holds the mapped experts.

What that writes, on the 9B: the first Claude Code session 819 MiB once; a later session with the same system prompt nothing; a chat turn nothing; a conversation returned to, its new blocks and a tail anchor of 50 MiB.

### A conversation that only the disk can keep

At a 256K context the experts and the KV leave no RAM to park in, and the conversation to keep is several GiB. T6 writes it from the live cache, without a host copy of the whole (`Session.SpillLive`, `DiskPrefixStore.WriteNow`), on the thread of the request that replaces it:

- **What.** The prefix up to the restore point; the rest is the reply, which the next prompt renders again. On a hybrid model the states at that point are the tail anchor. They come last, since the cache has to be cut to the point for them: a write that is refused, or stops before, leaves the reply. Only blocks the folder does not hold are written, with the partial last block and the tail anchor, so a conversation that comes back and is replaced again costs its new tokens.
- **Host memory.** One extent's rows at a time (at most 256 MiB), in a buffer that is used again; the shorter last extent takes its own, so at most two, and one copy of the states.
- **Which.** One that came back: it was held, parked or on disk before, and a request then returned to it. Going on turn after turn while it stays live does not count, since a sub-agent's tool loop does that too. Any other only when reading it again takes 30 s or more (`SpillUnprovenSeconds`) and the day's writes stay under half of the cap with it (`SpillUnprovenCapShare`), so that the ones that come back find room. Without this rule fifty sub-agents of 7K to 20K tokens would write 10 to 25 GiB a day (*derived*). An entry evicted from RAM (T4) follows the same rule (`Session.NotWorthWriting`), so a small RAM budget loses no conversation that none would have written. The store remembers the last 64 conversations that were evicted or dropped, also without a RAM budget, by the hash where their next turn resumes: one that is read again from there came back too. Not one whose prefill was cancelled: what there is of it may be a system prompt that every sub-agent shares.
- **Restorable.** Nothing is written that the rule of [Restore from disk](#restore-from-disk) would refuse for a request that finds nothing in the cache, at the measured read rate. A background write logs this and a gain that is too small once per conversation, for an evicted one each time, since it is lost.
- **Cost.** Nothing is written when the new bytes at the folder's rate would take more than a quarter of the prefill they save (`SpillCostShare`). The [folder's write rate](#cache-folder-and-drive) is that of its own past writes.
- **One wait per request.** The conversation replaced and what a park, a rebuild or a full queue evicts for the same request share the cost check and the deadline (`DiskWaits`): together their writes may take a quarter of the prefills they save and one deadline. What is not written by then is dropped with its log line.
- **Deadline.** Twice that estimate or a quarter of the prefill saved (`SpillCostShare`), whichever is longer, at least 1 s and at most 60 s (`SpillSeconds`), checked before every block. A drive slower than estimated may use the whole share: on a hybrid model a write cut short keeps only the part up to its last anchor. The file at hand is then given up. The writer thread makes way after the file it is at and finishes its job later.
- **Order.** Extents ascend, and an anchor is written as soon as the rows before it are there, so a write that stops leaves a prefix that can be restored.
- **Cancellation.** When the client leaves, the write ends before its next block, the file at hand is given up, and the conversation is still live (or held). Of the parked ones only the one being evicted is lost.
- **Refused** by the cap, the room, the cost, the deadline or an IO error, or for a conversation with a `cache_prompt: false` prompt or dropped window rows: the conversation is dropped as before, and its log line gives the reason.

A restore needs no more host memory than the write did: it goes from the files into the live cache an extent at a time ([Read](#restore-from-disk)).

### Saving at unload

An exit, a model switch and a reload with other settings write the conversations before the engine goes (`Engine.SaveAtUnload`), one after the other on the unloading thread, straight from the live and held caches and the parked entries:

- **Order.** First those T6 would write (a request returned to them, or reading them again takes 30 s), the longest first, then the long system prompts that no idle moment came for (T1, T2), then the other conversations.
- **Once.** A parked copy that a live or held conversation continues is skipped when that one was saved whole, as far as the copy goes. Otherwise it is written. What the skip gives up is the copy's own last anchor and partial extent: a branch exactly at its end reads up to 256 tokens again on a model with attention only, and up to one step of the anchor grid (4096 tokens) on a hybrid one.
- **Time.** Each of the first kind gets a quarter of the prefill it saves, at least 5 s, or twice its estimate if that is longer. The system prompts and the others get 5 s together (`WaitedWriteSeconds`), and all of them 60 s (`UnloadTotalSeconds`). What else is queued for the writer, shorter system prompts mostly, then gets 5 s. The time is checked before every block, so an unload ends within about 65 s. 200K tokens of a 35B hybrid take about 10 s on a SATA SSD (*derived*).
- **No useless writes.** On a hybrid model rows without an anchor after them cannot be restored. When the estimate says that the anchor at the end comes too late, the write goes up to the last earlier anchor that still saves 30 s of prefill, or does not start.
- **What the user sees.** One line before each write ("saving a conversation of 200000 tokens to disk, about 10 s"): in the console, in the app's log, and in the app's model status during a model switch. One warning for each conversation that is not kept whole, with the reason and the tokens that the next load can restore. Conversations that are not worth a file by the rules above get a plain log line.
- **Alone.** The engine's background work (the idle memory check, the idle writes, the preload) ends before the first write: it could evict a parked copy or end a hold between two of them.
- **Cut short.** A second Ctrl+C in `dllm serve`, Quit again from the app's tray menu, or starting the app again while it quits (the new one waits for the old one to end, then starts). The file at hand is given up; whole files stay. When the console window closes or Windows shuts down, which leave about 5 s, `dllm serve` cuts it after 3 s. The app saves nothing when Windows ends the session.

## Disk budget

`--prefix-cache-disk auto` is min(16 GiB, 10% of the volume's free space when the cache is opened), off below 2 GiB. It covers the whole folder, all models together: 16 GiB holds about 16 agent prefixes of 20K tokens with their anchors on the hybrid models, 5 on Qwen3-8B. Before each write (`DiskPrefixStore.MakeRoom`, under `gc.lock`):

- files of the loaded model unused for `MaxAgeDays` = 30 go;
- then the lowest scores over every model's files go, until the folder fits the budget and the volume keeps max(8 GiB, 5% of its size) free. The parent of an extent or anchor is the extent that holds the block before it;
- files used in the last hour (`ProtectRecentMinutes` = 60: written, or read by a restore, by any process on the folder: their journals tell), in any model's folder, the files they extend, and what the write itself extends stay. When the rest cannot free the bytes, nothing is written and nothing is evicted for the write, and the log says why. Two conversations that do not both fit and alternate within the hour so write the first one once and the second never, instead of each other's files at every turn;
- when the lock is held elsewhere and there is no room, nothing is written.

## Daily write cap

The cap spares the SSD. `--prefix-cache-disk-writes SIZE` sets it, in bytes a UTC day; `auto` is twice the budget. Stable heads pass it: they are small beside conversations and written once per prompt. The debug key `prefix-disk-cap=SIZE`, for tests and development, wins over the option and holds for stable heads too.

The count is a 32-byte record (version, day, bytes, checksum) in `writes.bin` in the cache folder (`DiskWriteLedger`), so it survives a restart, and every process on the folder adds to the one count. Each compares it with its own cap. A write reserves the bytes of its new blocks before the first one and corrects the count afterwards to what went to the drive, files given up half-way included; the record is updated under an exclusive open and flushed. A process that dies in between leaves the count too high. Clearing the cache does not reset it. The scratch file of a read-speed measurement (256 MiB) counts as well, and the automatic measurement is left out when the cap has no room for it. Indexes, journals and the record itself (a few KiB a write) and the 64 MiB probe of a drive that does not say whether it is a hard disk are not counted; the probe is written once per volume. A writer that read the clock just before midnight (UTC) counts on the new day.

A count that is not known never lifts the cap, and never fails a request; the write is left out at worst:

| `writes.bin` | Effect |
|---|---|
| Missing | Counted again from the files the folder holds that were created that day, with a warning when there are any. Files evicted since are not seen |
| Damaged, or of another version | The day counts as full for every process until the next UTC day, with a warning |
| Held by another program, or not writable | After 250 ms the capped write is refused, with one warning. Stable heads are written, and their bytes are added once the file can be updated (at the latest tried at close) |
| Dated after today (the clock was set back) | The count stays and becomes today's |

## Restore from disk

**Plan** (`DiskPrefixStore.Plan`). From the prompt's chain hashes: the extents that match from position 0, and the positions they make restorable. For a KV-only model that is every matched block end and tail end, for a hybrid model every anchor on those extents. A missing or evicted extent ends the chain there, so `abcde` without its tail still restores `abc`.

**Cost model** (`DiskRestorePolicy`), with `keep` the most that the live state or a parked entry keeps:

```
cost(p)    = bytes to read for p / min(disk rate, upload rate) + files x latency
prefill(p) = (p - keep) / prefill rate
gain(p)    = prefill(p) - cost(p)
candidates: p >= keep + 512, gain(p) >= 1 s, cost(p) <= 0.5 x prefill(p);  the largest gain wins
```

The restore reads the prefix from position 0, whatever the live state holds of it. The rule of [The park and restore rule](#the-park-and-restore-rule) then applies, and the live state is parked first when it is worth it.

**Read.** The anchor first, then the extents in chain order, one block at a time, unbuffered and not memory-mapped (a cold read of most of a GiB should leave nothing in the standby list). Each extent's checked rows go into the live cache (`KvCache.LoadRows`) before the next extent is read, so a restore takes a fixed window of RAM whatever the length of the conversation: the rows of two extents (at most 256 MiB each, in arrays that are used again) and two copies of the recurrent states (`DiskFormat.WindowBytes`). A spill takes no more, and both are refused when the PC does not have that much available, so nothing is written that could not come back. Before the first read the files' presence, lengths and headers are checked (`DiskPrefixStore.Expected`); when what is left promises no more than the live state keeps, the live state stays. It is overwritten when the first extent was checked, so a bad block or a slow disk after that may leave less than it had. A cancel, or a failure of the cache itself, leaves an empty cache. The anchor joins the store's anchors. A sliding-window layer whose storage is too short for the rows keeps the newest of an extent; when it would need rows of the extent before as well, the prompt is read again. Where the draft layer's rows are missing, the draft head runs them on zero features, which affects acceptance only.

**Deadline.** The read stops after half the prefill estimate (`RestoreCostShare`), checked after each block. A KV-only model keeps the blocks that arrived. A hybrid model falls back to the highest anchor whose rows arrived, on disk or in RAM, or restores nothing; a bad file shortens a restore in the same way. Only the time of the reads counts. After a bad file, which costs no such wait, the fallback may also read the missing rows from another branch of the tree, such as a shorter conversation's own tail. A slow disk therefore costs a request at most about half its prefill, and each read of more than 64 MiB updates the rate (0.7 old, 0.3 new) for the next plan.

Sizes for Claude Code's 20.5K-token prefix (*derived*):

| | Qwen3.5-9B | Qwen4-35B-A3B | Qwen3-8B |
|---|---|---|---|
| Read for a restore (KV and one anchor) | 770 MiB | 573 MiB | 2.81 GiB |
| On disk with its anchors | 1.0 GiB | 0.9 GiB | 2.81 GiB |
| Prefill it replaces | 23 s | 50 to 61 s | 49 s |
| Read at 3 GB/s (PCIe 3 NVMe) | 0.27 s | 0.20 s | 1.0 s |
| Read at 0.5 GB/s (SATA SSD) | 1.6 s | 1.2 s | 6.0 s |
| Read at 0.15 GB/s (hard disk, sequential) | 5.4 s | 4.0 s | 20 s |
| Read rate at which the read equals the prefill | 35 MB/s | 10 MB/s | 62 MB/s |

## Cache folder and drive

- **Folder**: `%LOCALAPPDATA%\DirectLLM\prefix-cache`, or `--prefix-cache-dir`, `EngineOptions.PrefixCacheDirectory`, the app's setting. The library has no default: without a directory the disk tier is off. A packaged app's profile folder is redirected into its own storage, so the app and `dllm` share a cache only when both are pointed at the same folder. Changing the folder starts an empty one; the old files stay until cleared.
- **Hard disks**: the default folder on a hard disk leaves the tier off, with a log line that names `--prefix-cache-dir`; a folder the user chose is used on any drive, behind the cost model. `VolumeProbe` asks Windows for the device's seek penalty (`StorageDeviceSeekPenaltyProperty`). USB bridges often do not answer; then it reads 32 random 4 KiB pages unbuffered from a file of 256 MiB or more found near the folder, else from a 64 MiB file it writes and deletes, and calls a median over 2 ms a hard disk. The answer is kept per volume in the calibration folder.
- **Removable and network volumes**: off for the default folder; accepted with a warning when chosen, since renames and sharing are weaker there.
- **Read rate**: the volume's calibration when cached; else measured in the background the first time a plan needs it, on the folder's largest extent of 64 MiB or more, or on a 256 MiB scratch file. `dllm cache bench` and Measure in Settings run it again.
- **Write rate**: of the folder's own writes that a request or an unload waited for, each of 16 MiB or more, the reading back from VRAM included: a moving average (0.7 old, 0.3 new) kept in `write-rate.txt` in the cache folder (`DiskPrefixStore.WriteBytesPerSecond`). Background writes do not count, since Windows slows them down. Before the first one a write is estimated at the read rate, and at 0.2 GB/s when that is unknown too, and never at less than half of that: a refused write measures nothing, so a few slow samples could refuse every later one. Of a write that stops only the whole files count. Rates are kept within 20 MB/s and 10 GB/s, and a damaged file counts as none. A spill on a SATA SSD that reads 547 MB/s ran at 337 MB/s. Whether a restore pays is always decided by the read rate.

## Several processes

The app and `dllm`, or two servers, may share a folder:

- Data files are immutable and named by content, so two writers of the same extent produce the same file and the loser of the rename deletes its temporary one.
- Readers open with read and delete sharing: a file evicted during a read stays readable, one evicted before it is opened is a miss.
- Evicting, compacting and clearing need `gc.lock`, a file opened without sharing; evicting and compacting are skipped when it is held. The holder counts the folder's bytes from the directory, so the budget holds whoever wrote.
- A process sees another's additions at its next open. Until then it misses hits; it never gets a wrong one.

## Privacy

- **The files can be turned back into the prompts.** They hold no text or token ids, and the hashes are salted, but the first attention layer's K and V rows are a function of each token and its position, so someone with the files and the model can recover the tokens. Treat the folder like the app's conversation files.
- The files are not encrypted. The default folder is protected by the user profile's access control; Settings says when the chosen folder is outside the profile.
- `--prefix-cache-disk off` (or the app's switch) reads and writes nothing; existing files stay until cleared. "System prompts and tools only" keeps conversations off the disk, and `cache_prompt: false` keeps a request's state off it.
- **Clear** in Settings or `dllm cache clear [-m MODEL]` deletes the files under `gc.lock`; with a model, its identity without adapters and vision encoder. An engine that is running on the folder sees misses from then on.

## Interactions

- **MTP draft head**: its KV is parked, restored and stored with the main cache. The trunk features of the last tokens are not kept, as in a layer rebuild.
- **Speculation** never spans a swap: a generation ends it before the next request starts.
- **Images**: media keys are part of every comparison and hash, so a prefix with an image matches only the same image.
- **Layer rebuild**: entries stay valid; the live state moves as it does without the prefix cache.
- **CPU layers**: the same policy; the copies run at RAM bandwidth.
- **Clearing a session** (`Session.Clear`, `/clear` in `dllm run`) empties the live state and parks nothing. Parked entries and disk files stay.
- **The Responses API's `previous_response_id`** renders whole conversations, which match like any prompt.
- **Queueing**: one FIFO queue and one forward pass at a time. Two conversations that alternate swap at every turn.

## Statistics and logs

- `GenerationStats.HeldTokens` is the length of the conversation held in VRAM while the request ran in a temporary KV.
- `GenerationStats.PrefixSource` is `None`, `Live`, `Restored` (from RAM) or `Disk`. `ReusedTokens` counts the tokens not evaluated, whatever the source, and is what the APIs report as cached. `SwapSeconds` (with the disk read) is not part of `PrefillSeconds`, so the prefill rate stays a rate.
- The engine log has a `prefix-cache:` line per event, the request log says where cached tokens came from, and `/health` has `prefix_cache` with the RAM and disk figures ([reference.md](reference.md)). `dllm plan` prints both budgets and the folder; `dllm cache stat|clear|bench` work on the folder.
- Debug keys: `prefix-cache`, `prefix-anchors`, `prefix-hold`, `prefix-disk`, `prefix-disk-write`, `prefix-disk-cap`.

## Tests

The tests assert token counts, sources, files and bits, never times; clocks and rates are injected. The policy, store, chain, score, file formats, index, eviction, cost model and fault cases (truncated files, flipped bytes, a missing middle extent, torn journals, corrupt indexes, a missing, damaged or held write count, foreign identities, a passed deadline, two store instances on one folder) run without a model. The tests that write to disk use tiny models, one with KV rows only and hybrid ones, under caps of a few MiB; the same restore on real models writes tens of MB each and runs only with `DLLM_DISK_WRITE_TESTS=1` (category `DiskWrite`). On real models, a conversation parked and restored, resumed at an anchor or restored from disk by a new engine gives the logits and tokens of an uninterrupted one bit for bit on the same placement. `PrefixCacheAgentTests` replays recorded agent requests through the server.

## Measured swaps

`dllm dev prefix-swap -m MODEL --tokens 17K,64K`: prefill N random text tokens, park, clear, restore (best of 3), against the prefill of the same prompt from an empty cache. Every layer on the RX 6800 (PCIe 4.0 x16), the default plan (2026-12-13):

| Model | Tokens | State | Park | Restore | Prefill it replaces | (Park + restore) / prefill | Logits after restore |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B Q4_K_M | 17,408 | 795 MiB | 0.17 s (5.0 GB/s) | 0.18 s (4.7 GB/s) | 19.0 s | 0.018 | bit-exact |
| Qwen3.5-9B Q4_K_M | 65,536 | 2,300 MiB | 0.37 s (6.4 GB/s) | 0.34 s (7.0 GB/s) | 177 s | 0.004 | bit-exact |
| Qwen4-35B-A3B Q4_K_M | 17,408 | 748 MiB | 0.14 s (5.5 GB/s) | 0.14 s (5.7 GB/s) | 21.5 s | 0.013 | bit-exact |
| Qwen4-35B-A3B Q4_K_M | 65,536 | 1,944 MiB | 0.34 s (6.0 GB/s) | 0.34 s (6.0 GB/s) | 86.8 s | 0.008 | bit-exact |
| Qwen3-8B Q4_K_M | 17,408 | 2,448 MiB | 0.40 s (6.5 GB/s) | 0.55 s (4.7 GB/s) | 41.6 s | 0.023 | max diff 0.09 |
| Qwen3-8B Q4_K_M | 40,960 (its trained length) | 5,760 MiB | 0.93 s (6.5 GB/s) | 1.00 s (6.1 GB/s) | 210 s | 0.009 | max diff 0.11 |

- Readback and upload go through synchronous 32 MiB staging chunks, so the PCIe copy and the host memcpy do not overlap. Double buffering would roughly halve a park.
- The hybrid models re-evaluate the last token from the checkpoint 4 tokens before the end, in the batch the prefill ran. Qwen3-8B re-evaluates it alone, so its logits differ by the batch's rounding.
- At 64K on Qwen4-35B-A3B the clear before each restore gave two pages of VRAM back to the expert cache and the restore took them again.

## Measured agent requests

`dllm serve`, 64K context, recorded agent requests (`max_tokens` 32, greedy), each sequence on a fresh server, wall time per request (2026-12-13):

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

The side request pays the park. The first park on Qwen4-35B-A3B took 1.84 s: with the RAM full of the mmap's experts, 633 MiB of fresh pages cost page faults and evicted expert pages the title then read again. The 1.5 GiB budget held both conversations (1.4 GiB).

## Measured restarts

`dllm serve` with the folder on a SATA SSD, Claude Code 2.1.346's first turn (20,446 tokens), at most 2 output tokens, the server restarted between two replays (2026-12-13):

| | First request, cold | After a restart, disk off | After a restart, disk on |
|---|---|---|---|
| Qwen3.5-9B Q4_K_M, 64K context | 24.0 s | 23.9 s | 5.1 s: 18,176 tokens restored (618 MiB read in 1.35 s at 0.5 GB/s, 0.14 s upload), 2,270 prefilled |
| Qwen4-35B-A3B Q4_K_M, 64K context | 49 to 89 s | 60.4 s | 13.0 s: 16,384 tokens restored (470 MiB read in 1.03 s, 0.12 s upload), 3,964 prefilled |

- The 9B wrote its stable head (18,176 tokens, 819 MiB in 10 files with 5 anchors) in 3 to 6 s after the first request, and at Ctrl+C the live conversation (180 MiB more in 3 files, 1.4 s). Qwen4's first end of turn comes earlier in the same prompt (16,384 tokens, 659 MiB in 8 files). The 35B's times vary with what the page cache holds of its experts; a run under memory pressure took 344 s cold and 30 s restored.
- A replay that starts with the first turn again resumes at the stable head, since the conversation written at unload ends past that prompt; one that continues the conversation resumes at its end.
- **A damaged tail** (9B): with a byte flipped in the longer conversation's own extent, its request evicted that file (`invalid (block 0 checksum)`), restored 20,442 tokens through the shorter conversation's tail and anchor (748 MiB, 1.63 s) and prefilled 112: 2.55 s instead of 24 s.

Drives of the dev machine: two SATA SSDs read 547 and 552 MB/s (`dllm cache bench`: sequential, unbuffered, 256 MiB). A 2.5" USB hard disk, whose bridge reports nothing, was recognized by the latency probe.

## Limits

- A layer rebuild counts the mapped pages of the model file as RAM it can have (`AvailableForRebuild`). When a second process maps the same file, they stay in RAM for it, so the rebuild counts shared pages it cannot get back.
- An edit far back in a hybrid conversation resumes at the nearest anchor or checkpoint below it.
- A parked entry that is also on disk scores in RAM as if it were not, so RAM does not drop it sooner. Only anchors restored from disk count as held there.
- The sightings that T2 records are kept in the index and not read by any rule: one divergence of 2048 tokens or more is enough to write.
- A request that shares a parked prompt counts as a return to it when the last message there is shorter than `ContinuationSlack` (64 tokens). Sub-agents with very short tasks can therefore write such an entry; the write is small, and the daily cap holds.
- A long system prompt that waits for an idle moment (T1, T2) is lost when its conversation is replaced before one comes and is not kept itself, as with the scope "System prompts and tools only". The next request that reads it again queues it again.
- The prefill rate (`PrefixRates`) is measured by the clock: with two sessions of one engine in use at once, the wait for the other one counts, and prompts look slower to read than they are. The app and the server run one request at a time.
- Files of a model that is no longer loaded leave by score when the budget is needed, not by age.
- opencode's title request thinks for 64 to 294 s before the first main request. That is a queueing cost, not an eviction; the launch configuration turns the title off.

- A model with sliding-window layers (Muse Glimmer) holds only the last positions of those layers: a conversation resumes up to 4096 tokens back (1024 where the plan shrank the reserve), and from the start of the prompt beyond that. The disk stores prefixes only, so it takes such a conversation only while it is short enough that no row was dropped (7168 or 4096 tokens): a longer system prompt is not kept across restarts.

## Not built

| Idea | Expected gain | Gate |
|---|---|---|
| **Pipelined disk read**: several reads in flight, uploading checked blocks while the next ones are read | The total close to the slower of disk and upload. On a SATA SSD at most the upload (0.14 s of 1.5 s) | A measurement on an NVMe drive |
| **Anchors on the way**: while a long hybrid conversation is written, more anchors than the one at its end | A write that is cut short still leaves most of it restorable | Unloads that are cut short in practice |
| **Prefetch**: read a queued prompt's extents (at most 512 MiB) while another request runs | The read time of that request (1 to 1.6 s on SATA) | As the pipelined read |
| **Idle preload**: after a load, read the best-scoring head whose restore takes over 0.5 s into RAM | The first request restores at upload speed | As the pipelined read |
| **RAM entries by blocks**: native segments shared between entries, parking only new rows (delta parks), uploading only rows the live state lacks | A repeated side request costs the restore only; a longer entry's eviction keeps its shorter prefix; blocks on a fast disk need no RAM copy | Swaps that are felt, or RAM budgets that prove tight. Swaps are at most 2.3% of the prefill |
| **Reused park arrays**: a park writes into the arrays of the entry it supersedes | Nothing to collect, and no second copy for a moment. The heap already uses the memory of collected copies again | Parks that are still slow. The arrays have exactly the entry's length, so a longer one needs spare room in them wherever they are read, and a count of who (the disk queue, a restore) still reads them |
| **Fewer checkpoints per entry**: only the live state and the two newest | 100 MiB per entry on the 9B, 126 MiB on the 35B models | RAM budgets that prove tight |
| **Storage hold**: keep the KV allocation for up to 8 requests after a park instead of shrinking it | No expert pages given back and taken again around a side request | A lower decode hit rate after a swap on Qwen4-35B-A3B |
| **Standing temporary KV**: keep the temporary KV of a [hold](#held-conversations) allocated between short requests | Most of the 0.2 s (Qwen3.5-9B) to 0.5 s (Qwen4-35B-A3B) that making and releasing it costs, and up to 4 s on a PC whose CPU is busy; it keeps 530 to 606 MiB of VRAM | Titles that are felt beside a held conversation |
| **Shadow rows**: count the rows above the live length that a short request left in place, and upload only the overwritten ones | Tens of MiB uploaded instead of 0.8 GiB; needs the storage hold and no other memory | A swap that is felt in a Crush session or a chat beside an agent |
| **VRAM slabs**: KV blocks and anchors in VRAM the plan leaves unused (at most 2 GiB, none on a model short of VRAM), the first thing the governor drops | The upload: 0.15 to 0.2 s per switch on the hybrids, 0.5 s on Qwen3-8B at 17K | A rotation of three conversations that is still felt with shadow rows |
