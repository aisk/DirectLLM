# Prefix cache tiers: VRAM, RAM and disk

An addendum to [design-prefix-cache.md](design-prefix-cache.md). That note parks the conversation a request would replace in host RAM and restores it on a match. It does nothing for a cold start: the first request after a model load reads its whole prompt, and for an agent that is a system prompt of 7K to 20K tokens every time. This note adds a **disk tier** that keeps long prefixes across restarts, an optional **VRAM tier** for prefixes that several conversations share, and one policy that places every cached piece in the tier where it earns the most. Phases A to C of section 16 are built (anchors, the disk tier, conversations on disk, the app's settings); section 18 lists where the build departs from the text and what it measured. Phases D and E (a pipelined read, prefetch, the VRAM tier) are not built.

Numbers marked *derived* are computed from model shapes and the rates measured in [design-prefix-cache.md](design-prefix-cache.md) section 8.1; the disk rates of the table are typical figures. Section 1.1 has what the dev machine measured.

## 1. What it adds, in numbers

The first request of an agent session, measured in [design-app.md](design-app.md#12-what-agents-need-from-the-server) (Qwen3.5 tokenizer): Claude Code 20.5K tokens, Crush 17.2K, Codex 9.1K, opencode 6.8K. Prefill is about 900 tok/s on Qwen3.5-9B and 335 to 411 tok/s on Qwen4-35B-A3B for real prompts.

Claude Code's 20.5K-token prefix (80 blocks of 256 tokens), *derived*:

| | Qwen3.5-9B | Qwen4-35B-A3B | Qwen3-8B |
|---|---|---|---|
| KV per token (with the MTP layer and indexer keys) | 36 KiB | about 25.5 KiB | 144 KiB |
| KV of the prefix | 720 MiB | 510 MiB | 2.81 GiB |
| One recurrent state (an anchor, section 4.3) | 50 MiB | 63 MiB | none |
| Read for a restore (KV + one anchor) | 770 MiB | 573 MiB | 2.81 GiB |
| On disk with its anchors (6) | 1.0 GiB | 0.9 GiB | 2.81 GiB |
| **Prefill it replaces** | **23 s** | **50 to 61 s** | **49 s** |
| Read at 5 GB/s (PCIe 4 NVMe) | 0.16 s | 0.12 s | 0.6 s |
| Read at 3 GB/s (PCIe 3 NVMe) | 0.27 s | 0.20 s | 1.0 s |
| Read at 0.5 GB/s (SATA SSD) | 1.6 s | 1.2 s | 6.0 s |
| Read at 0.15 GB/s (hard disk, sequential) | 5.4 s | 4.0 s | 20 s |
| Upload to VRAM at about 5 GB/s (measured rate) | 0.16 s | 0.12 s | 0.6 s |
| Read rate at which disk equals prefill | 33 MB/s | 10 MB/s | 62 MB/s |

- On an NVMe drive a cold agent session starts in under half a second instead of 23 to 60 s. A SATA SSD still wins by 15 to 40 times.
- A hard disk wins on paper, but only for an unfragmented sequential read of a spinning disk; a spin-up costs 5 to 10 s and fragmentation divides the rate. The tier is off on a hard disk unless the user chose the folder (section 9.1), and section 8 decides per request from measured rates, so a slow disk cannot make a request slower than a prefill by more than a bounded amount.
- The break-even row shows why the decision is safe to automate: every model is two orders of magnitude away from it on an SSD.

### 1.1 Measured (as built)

The dev machine: Ryzen, 32 GB, RX 6800; C: a LITEON S920 SATA SSD, D: a SATA SSD, E: a Hitachi HTS542516K9SA00 2.5" hard disk on USB.

| | C: (SATA SSD) | D: (SATA SSD) | E: (USB hard disk) |
|---|---|---|---|
| `dllm cache bench`, sequential unbuffered read of 256 MiB | 547 MB/s | 552 MB/s | not run (no cache files written to E:) |
| Detected as | SSD (no seek penalty) | SSD (no seek penalty) | hard disk (Windows reports nothing through the USB bridge; the latency probe of 9.1 does) |
| `auto` budget (10% of free space, at most 16 GiB) | 3.2 GiB | 5.9 GiB | 5.3 GiB, but off when it is the default folder's drive |
| 20K-token prompt of Qwen3.5-9B: estimated restore / prefill | 1.4 s / 23 s | 1.4 s / 23 s | |

End to end with `dllm serve` on D:, Claude Code 2.1.346's first turn (20446 tokens) and its tool-result turn, max 2 output tokens, the server restarted between two replays:

| | First request, cold | First request after a restart, disk off | First request after a restart, disk on |
|---|---|---|---|
| Qwen3.5-9B Q4_K_M, 64K context | 24.0 s | 23.9 s | 5.1 s: 18176 tokens restored (618 MiB read in 1.35 s at 0.5 GB/s, 0.14 s upload), 2270 prefilled |
| Qwen4-35B-A3B Q4_K_M, 64K context | 49 to 89 s | 60.4 s | 13.0 s: 16384 tokens restored (470 MiB read in 1.03 s, 0.12 s upload), 3964 prefilled |

The 9B writes the stable head (18176 tokens, the prompt up to its first end of turn snapped to 256: 819 MiB in 10 files with its 5 anchors) in 3 to 6 s on the background thread after the first request, and at a graceful stop (Ctrl+C) the live conversation (20550 tokens: 180 MiB more in 3 files, 1.4 s). Qwen4-35B-A3B's first end of turn comes earlier in the same prompt, so its stable head is 16384 tokens (659 MiB in 8 files). The 35B's times vary with what of its experts the page cache holds (a later run under memory pressure took 344 s cold and 30 s restored). A replay after a restart that starts with the first turn again resumes at the stable head, since the conversation written at unload ends past that prompt; one that continues the conversation resumes at its end.

The abc/abcde case on the 9B, end to end: the first turn (abc, 20446 tokens), a side request, the first turn again (so trigger T3 writes abc's tail: 20442 tokens, 122 MiB in 2 files), the tool-result turn (abcde, 20554 tokens), a side request and abcde again (T3 writes abcde's tail: 116 MiB in 3 files). After a restart with one byte of abcde's own extent flipped, the abcde request evicts that file (`invalid (block 0 checksum)`), restores 20442 tokens through abc's tail and anchor (748 MiB, 1.63 s read) and prefills 112: 2.55 s instead of 24 s. Before the fix found by this run, the fallback considered only anchors below the rows already read and resumed at the stable head (5.8 s).

## 2. Prior art

**llama.cpp** (read at d6affb538):

- **`--slot-save-path` and `POST /slots/{id}?action=save|restore`** (`tools/server/server-context.cpp`): manual. One file per save, `llama_state_seq_save_file`: the slot's whole sequence state plus its token list; context checkpoints are written beside it. The file is checked by magic, version (`LLAMA_STATE_SEQ_VERSION` 4) and the architecture name only (`llama-context.cpp`), so a file from another quantization or fine-tune of the same architecture loads. No index, no budget, no eviction, no prefix granularity: a restore replaces the slot.
- **`--prompt-cache FILE`** (`tools/completion`): one session file for one prompt. On start the stored tokens are compared with the new prompt and the session is cut to the common prefix (`n_match`); `--prompt-cache-all` also saves the generation, `--prompt-cache-ro` never writes. One file, one prefix.
- **`--cache-ram`** (8192 MiB, `server-slot-sched.cpp`): whole slot states in host memory, evicted in save order (`states.pop_front()`), neither by use nor by size. Covered in [design-prefix-cache.md](design-prefix-cache.md) section 3.
- **Context checkpoints**: `--ctx-checkpoints` 32 per slot, `--checkpoint-min-step` 8192 tokens apart; the only way back for recurrent state.

**vLLM automatic prefix caching** (`docs/design/prefix_caching.md`, `vllm/v1/core/kv_cache_utils.py`, `block_pool.py`):

- KV lives in fixed blocks (64 tokens on main, 16 in older releases). A block's key is `hash((parent_block_hash, block_token_ids, extra_keys))`, so equal keys mean equal whole prefixes. Extra keys carry the LoRA, multimodal item identifiers and an optional per-tenant `cache_salt`. The default hash is SHA-256. Only full blocks are cached.
- Eviction is LRU over blocks whose reference count is 0. A request's blocks are freed in reverse order, so the tail of a prefix is evicted before its head: "the last block of a request must hash more tokens and is less likely to be reused".

**SGLang** (arXiv 2312.07104; `python/sglang/srt/mem_cache`):

- **RadixAttention**: the KV cache is a radix tree over token sequences; eviction takes "the least recently used leaf first", and a node with a reference count above 0 is not evictable. An ancestor is therefore never evicted before its descendants.
- **HiCache** (v0.5.9, `hicache_design.md`): three tiers, GPU, host memory and storage. Storage pages are keyed by SHA-256 over the previous page's hash and the page's token ids, one file per page. Write policies: `write_through` (back up on first hit), `write_through_selective` (on the second hit), `write_back` (only on eviction); a load-back threshold decides when a storage hit is worth promoting.
- Its eviction policies are plain priority functions over leaves (`lru`, `lfu`, `slru`, ...); none weighs size or recompute cost, because every page has the same size and cost on a server GPU.

**LMCache** (v0.3.9; arXiv 2510.09665): chunks of 256 tokens keyed by `hash((prefix_hash, chunk_tokens, extra))`; a key also names the model and the format. Backends are host memory, local disk (one file per chunk, written by a small asynchronous pool, optional `O_DIRECT`) and remote stores. Eviction is LRU by default (LFU, FIFO, MRU available). The paper reports 1.9 to 8.1 times lower time to first token.

**Eviction policies that weigh more than recency.**

- **GreedyDual-Size** (Cao and Irani, USITS 1997): `H(p) = L + cost(p) / size(p)`; `L` is raised to the `H` of each evicted object, which ages everything else without touching it.
- **GDSF** (Cherkasova, HPL-98-69R1): `Pr(f) = Clock + Fr(f) x Cost(f) / Size(f)`, the frequency counted from 1 at each admission. Squid ships it as `heap GDSF`. Its known weakness is that `Clock` only advances on evictions, so a cache that is rarely full never ages, and an object that was popular once keeps a high frequency.
- **LRFU** (Lee et al., IEEE ToC 2001): each reference contributes `F(x) = (1/2)^(lambda x)` of its age `x`; the sum (the CRF) is updated in O(1) per hit, `C <- 1 + F(delta) x C`. `lambda` moves it between LFU and LRU.
- **TinyLFU and W-TinyLFU** (Einziger et al., ACM ToS 2017): an admission filter. A candidate replaces a victim only if a small frequency sketch says it was seen more often; the sketch is halved periodically, and a doorkeeper keeps one-hit wonders out of the counters.
- **ARC** (Megiddo and Modha, FAST 2003): two resident lists and two ghost lists of evicted keys; a hit in a ghost list moves the balance between recency and frequency.

**What carries over.**

- Parent-chained block hashes (vLLM, HiCache, LMCache): a key names a whole prefix, so any stored boundary is found without comparing tokens.
- Leaf-first eviction (SGLang, vLLM): a shared head outlives its tails.
- GDSF's `frequency x cost / size`: here sizes differ by 6 times between models and costs by 100 times between tiers, which the server caches above never face.
- LRFU's decayed count instead of GDSF's eviction clock: a disk cache of one user is rarely full and must still age, across restarts.
- TinyLFU's idea that admission is a separate decision from eviction: a disk write is paid for before any benefit, so one-off prefixes should never reach the disk.
- HiCache's write policies as a named choice.
- A validity key stronger than llama.cpp's architecture name.

**What does not carry over.**

- One file per block (HiCache, LMCache): a 20K prefix would be 80 files read with 80 opens; section 6 groups blocks in extents.
- Storing whole sessions (llama.cpp): no sharing, no partial validity.
- Uniform pages: a recurrent state is 50 to 63 MiB whatever the prefix length, so it needs its own object kind (section 4.3).

## 3. The three tiers

| Tier | Holds | Budget | Serves a restore at | Lost when |
|---|---|---|---|---|
| Live | The session's KV cache, as today | The plan's KV | 0 (rows in place) | Overwritten or truncated |
| VRAM | Rows of the live cache that are still valid after a truncation (shadow rows, section 10.1); optionally copies of hot blocks and anchors in spare VRAM (slabs, 10.2) | Slabs: VRAM the plan leaves unused, 0 on a model that is short of VRAM | GPU copy, tens of GB/s (to measure) | The governor needs VRAM, or the model unloads |
| RAM | Parked conversations ([design-prefix-cache.md](design-prefix-cache.md)); anchors captured during a prefill (4.3) | `--prefix-cache`, as built | PCIe upload, 4.7 to 7 GB/s (measured) | RAM pressure, budget, model unload |
| Disk | Extents of KV blocks and anchor files (section 6) | `--prefix-cache-disk`, section 5.5 | Disk read then upload: the slower of the two rates | Budget, age, Clear, invalid files |

Rules that hold across tiers:

- **One name space.** Every tier names what it holds by the same chained block hashes (section 4.1), so a request's lookup yields, per block, the cheapest tier that has it.
- **The VRAM tier is inclusive.** Everything in a slab also exists in RAM or on disk, so dropping a slab is a buffer release with nothing to save. This is what lets it shrink first under pressure.
- **RAM and disk are not inclusive.** A block may be in either or both. A block that is on a fast disk is cheap to lose from RAM, and the score says so (5.2).
- **Nothing is ever required.** A missing, evicted or invalid piece shortens the restorable prefix; the rest of the prompt is prefilled as today.

## 4. Prefix granularity

### 4.1 Chains and blocks

- A **block** is `BlockTokens` = 256 consecutive positions of one token log, starting at a multiple of 256.
- The **chain hash** at position `p` names the tokens and media keys at `[0, p)`: `h(0) = H(salt)`, `h(p) = H(h(p - 256), tokens[p-256..p), media keys of those positions)`. Two logs have the same chain hash at `p` exactly when they share that prefix. `PrefixBlocks` on the `prefix-cache` branch already computes this shape.
- On disk the chain hash is 128 bits: SHA-256 truncated, over little-endian token ids and 64-bit media keys. The salt is 16 random bytes made once per cache folder, so hashes cannot be computed in advance of seeing the folder. SHA-256 is in the base library; hashing a 20K-token prompt is under a millisecond.
- A **lookup** hashes the prompt at every block boundary (80 hashes for 20K tokens) and takes the deepest boundary for which a tier holds the block and every block before it. No stored tokens are compared, and none are stored (section 12).

Block size. A match is found at block granularity, so up to 255 tokens before a divergence are evaluated again: 0.3 s on the 9B, 0.7 s on the 35B. vLLM uses 16 or 64 because a block is its allocation unit; LMCache uses 256. Here a block is only a hash and a checksum unit (the files are extents, section 6), so 64 would also work; 256 keeps the index small, is a multiple of the largest QSA pool size (4, so pooled indexer keys cut cleanly at a boundary), and matches what the RAM tier already uses.

### 4.2 Attention layers: any block boundary

K and V rows, QSA indexer keys and the MTP draft layer's rows at position `i` depend only on tokens `[0, i]`. A shorter prefix is therefore a truncation: to restore `[0, p)` read blocks `0 .. p/256 - 1` of any chain that passes through `h(p)` and nothing else. For a KV-only model (Qwen3, Qwen3-VL, Llama) every stored block boundary is a restore point.

### 4.3 Recurrent layers: anchors

A Gated DeltaNet state (Qwen3.5, Qwen4; the PLE conv history is in the same buffer; Granite's recurrent layers behave the same way) is the state after exactly `p` tokens. It cannot be cut, only saved when the forward pass stands at `p`. Today a session holds it at the live position and at 4 checkpoints, all within the last prompt batches. That is enough to continue the same conversation and not enough for anything else: a second Claude Code session in another folder shares the first 20K tokens and diverges at the environment block, where no checkpoint exists, so a hybrid model would settle at 0 and read everything again even with every KV row at hand.

An **anchor** is a host copy of every recurrent layer's state at one position: 50 MiB on the 9B, 63 MiB on the 35B hybrids, named by the chain hash there. A hybrid model's prefix `[0, p)` is restorable when the KV blocks before `p` and an anchor at `p` are available. Anchors sit on block boundaries.

Where anchors are taken. The prefill is split so that a batch ends at each chosen position (as `Sync` already does 4 tokens before the prompt end); the recurrent layers checkpoint there, and the session reads the states back. Positions, snapped down to a block boundary:

1. **Template marks**: the end of the system block (which in these templates includes the tool definitions) and the end of the last message before the final user turn. They come from the chat template's rendering (section 15, R6); a raw completion prompt has none.
2. **A grid**: every `AnchorGridTokens` = 4096. It bounds the loss when a divergence falls between marks, as it does when an agent changes one line in the middle of its system prompt.
3. **Wanted positions**: when a lookup finds KV for `[0, q)` but no anchor at or near `q`, the store remembers `h(q)` as wanted. The prefill that follows passes through `q` and takes an anchor there. So a divergence costs the distance to the previous anchor once, and nothing the next time.
4. **The prompt end**, 4 tokens before it and the live position, as today; these stay in the ring and are written with a parked conversation.

Costs.

- **Capture**: a readback of 50 to 63 MiB at about 5 GB/s is 10 to 13 ms plus a flush. Six anchors in a 20.5K-token prefill add under 0.1 s to 23 s.
- **Storage**: with the grid alone an anchor per 4096 tokens adds 35% to the 9B's KV bytes and 62% to the 35B's. On disk that is the price of prefix granularity for hybrid models; a restore reads only the one anchor it resumes at.
- **RAM**: captured anchors are host memory until written or dropped, and count against the RAM budget. A session keeps at most `MaxSessionAnchors` = 8, dropping grid anchors before marks and wanted ones.
- **Expected loss** without a wanted anchor: half the grid, 2048 tokens, 2.3 s on the 9B and about 5.5 s on the 35B. llama.cpp's 8192-token spacing would double that; a 2048 grid would double the bytes.

Anchors are separate objects with their own score (5.2). An anchor nobody resumes at is evicted alone and its neighbours simply become further apart. A KV block that no anchor at or after it can reach is useless on a hybrid model and is deleted with the last such anchor.

Anchors also fix a gap of the RAM tier and of the live cache: with an anchor at the system block's end in RAM, a new conversation on the same system prompt resumes there after a 10 ms upload instead of settling at 0. That needs `KvCache` to accept a recurrent state at a position (section 15, R7) and is worth building before the disk tier (section 16, phase A).

### 4.4 The tree

The store is a radix tree over chains. A node is an extent (a run of consecutive blocks of one chain) or an anchor; an extent's parent is the extent that holds the block before its first one. Two conversations that share a system prompt share the head's extents and branch below it. The tree is kept as a map from chain hash to node, with a child count per node; it is the index of section 6.3, built the same way for RAM entries once they are stored by blocks.

`abc` and `abcde`: the tail `de` is its own extents and anchors. If they are evicted, corrupt or deleted, the lookup stops at `c` and restores `abc`.

## 5. One policy for all tiers

### 5.1 What is scored

An object is an extent's worth of KV blocks or one anchor, in one tier. The same piece in two tiers has two scores.

### 5.2 The score

```
score(o, t, now) = F(o, t, now) x saved(o, t) / bytes(o, t)

F(o, t, now)  = sum over uses u of o:  2 ^ -((now - time(u)) / H_t)
saved(o, t)   = seconds to get o without tier t  -  seconds to serve o from tier t
bytes(o, t)   = the bytes o occupies in tier t
```

Evict the lowest score first. This is GDSF's `frequency x cost / size` with LRFU's exponentially decayed count in place of GDSF's eviction clock.

- **Frequency and time** are one number. `F` is updated in O(1): on a use, `F <- 1 + F x 2^-((now - last) / H_t)`, `last <- now`. Between uses the order of two objects does not change, so each tier keeps a heap on the static key `log2(F x saved / bytes) + last / H_t`, which is GDSF's "clock plus value" with a wall clock.
- **Half-lives** `H_t`: 5 minutes in VRAM, 1 hour in RAM, 7 days on disk. A tier that is cheap to refill forgets fast. An object carries one `(F, last)` pair per tier, and a use updates all of them.
- **A use** of a block is any request that reuses it from any tier, the live cache included. A use of a tail block is a use of every block before it, so `F` never rises from head to tail of a chain: a system prompt shared by ten conversations has at least the count of all ten together.
- **An anchor's use** is a restore that resumes at it.
- **`saved`** is where recompute cost, the model's prefill speed and each tier's restore cost enter:

| Object in tier | Without it | With it | `saved / bytes` on the 9B, *derived* |
|---|---|---|---|
| KV in RAM, not on disk | prefill: `tokens / prefill rate` | upload | 32 s per GiB |
| KV in RAM, also on a 3 GB/s disk | disk read and upload | upload | 0.36 s per GiB |
| KV on disk | prefill | disk read and upload | 31 s per GiB on NVMe, 30 on a SATA SSD, 0 or less on a disk slower than section 1's break-even |
| KV in a VRAM slab | upload from RAM | GPU copy | about 0.2 s per GiB |
| Anchor at `p`, any tier | prefill from the previous anchor that remains on the chain | as its tier | grid anchor: 4096 tokens over 50 MiB, 93 s per GiB |

  Consequences, none of them special-cased: RAM under pressure drops what the disk also has, 90 times sooner than what exists nowhere else. The VRAM tier's score is so low that it only ever uses memory nobody else wants. A dense model (144 KiB per token) scores about half as much per byte as a hybrid one and yields first when two models share a disk budget. An object on a disk too slow to beat prefill has no positive score and is not written.

- **Rates** are measured: the prefill rate is a moving average of this model's prefills of 1024 tokens or more (the plan's estimate before the first one); upload and readback rates come from the swaps; the disk rate from section 9.2 and from each restore's own timing.

### 5.3 Structure: heads outlive tails

- **Leaf first.** Within a tier only a node without children in that tier may be evicted. With the monotone `F` above this is also what the score would choose; the rule makes it exact when sizes differ (a partial last extent).
- **Reachability.** Evicting a hybrid chain's last anchor evicts the KV blocks after the previous anchor with it; they are added to the anchor's bytes when it is scored.
- **Pins.** The pieces a restore in progress reads, and the newest RAM entry, are not evictable (the latter as built).

### 5.4 Admission, promotion, demotion

| Move | When |
|---|---|
| Live to RAM (park) | The rules of [design-prefix-cache.md](design-prefix-cache.md) section 5.4, unchanged. Once RAM entries are stored by blocks, blocks that a disk at 1 GB/s or more already holds are not copied again |
| Into RAM (anchors) | Captured during a prefill (4.3) |
| RAM to disk | Section 7: write-behind for prefixes that passed admission |
| Disk to live | A request's restore plan (section 8). The data goes to VRAM through a staging buffer and does not enter the RAM tier |
| Disk to RAM (preload) | After a model load, when idle: the best-scoring head whose disk restore would take over 0.5 s (SATA and hard disks), so the first request restores at upload speed |
| RAM to VRAM slab | A block was restored by upload `SlabPromoteUses` = 2 times within the VRAM half-life and the slab budget has room or lower scores to evict |
| VRAM to nothing | Governor pressure, KV growth, budget, score. Free (inclusive tier) |
| RAM to nothing | Budget and RAM pressure by score; what is on disk goes first by construction |
| Disk to nothing | Budget by score; `MaxAgeDays` = 30 without a use; free space on the volume under the floor; invalid files; Clear |

Disk admission is section 7.1. Its doorkeeper is a table of chain hashes at anchor positions with a decayed count, a few KiB in the index: it remembers prefixes that were seen and not stored, so the second sighting can admit them (TinyLFU's role, ARC's ghost lists).

### 5.5 Budgets

| Tier | Option | `auto` |
|---|---|---|
| VRAM slabs | `--prefix-cache-vram auto\|off\|SIZE` | Section 10.2: what the plan leaves unused beyond 1 GiB, at most 2 GiB; 0 when any layer or any expert is not in VRAM |
| RAM | `--prefix-cache auto\|off\|SIZE` | As built |
| Disk | `--prefix-cache-disk auto\|off\|SIZE` | min(16 GiB, 10% of the volume's free space when the cache is opened), off when that is under 2 GiB; off on a hard disk unless the folder was chosen explicitly |

- The disk budget is one figure for the whole cache folder, across models: scores are comparable because `saved` is in seconds.
- **Free-space floor**: whatever the budget, the cache shrinks when the volume has less than max(8 GiB, 5%) free, checked before each write.
- **Write cap**: `MaxWriteBytesPerDay`, `auto` = twice the budget (32 GiB a day at the default, under 12 TB a year against the 600 TBW a 1 TB consumer SSD is rated for). When reached, only stable heads are written until the next day.
- 16 GiB holds about 16 agent prefixes of 20K tokens with their anchors on the hybrid models, or 5 on Qwen3-8B.

## 6. Disk layout

### 6.1 Folders

```
<cache folder>/                      default: %LOCALAPPDATA%\DirectLLM\prefix-cache
  cache.json                         format version, salt, creation time
  gc.lock                            held while evicting or compacting
  <identity key>/                    32 hex digits (section 6.5)
    identity.json                    the identity's fields in clear: model file name, quantization, adapters
    index.bin                        the last compacted index
    journal-<process>-<random>.log   one per writing process
    kv/<2 hex>/<chain hash>.kvx      extents, named by the chain hash at their end
    an/<2 hex>/<chain hash>.anc      anchors, named by the chain hash at their position
```

### 6.2 Extents and anchors

An **extent** holds consecutive blocks of one chain: up to 4096 tokens (16 blocks), at most 256 MiB, whole blocks only. On the 9B a full extent is 144 MiB, on the 35B 102 MiB; Qwen3-8B fits 7 blocks (252 MiB).

```
header, padded to 4 KiB:
  magic "DLPX", format version, identity key
  first position, block tokens, block count, bytes per block
  chain hash before the first block (the parent)
  layer table: per attention layer its index, kind, K row bytes, V row bytes, indexer row bytes, pooled row bytes;
               the MTP draft layer's row bytes or none
  flags: has media positions
  per block: chain hash at its end, XXH3-64 of its payload
  XXH3-64 of the header
blocks, each padded to 4 KiB:
  per attention layer in table order: K rows, V rows [256 x row bytes, fp16];
      QSA: raw indexer keys [256 x dim], pooled keys [256 / ratio x dim]
  the MTP draft layer's K and V rows
```

- **Self-describing**: the layer table says what each block contains, so a reader that expects other shapes rejects the file instead of misreading it, and a model loaded without its MTP head reads the trunk rows and skips the rest.
- **Block-major**: a block's bytes are contiguous, so a prefix of an extent is one sequential read of its first blocks, and a bad block invalidates only what follows it.
- **Fixed block size** within a file: block `i` is at `4096 + i x padded block bytes`.
- Token ids, M-RoPE positions and media keys are not stored. The request's prompt supplies them (section 8.3).
- An **anchor** file is a header (magic `DLPA`, identity, position, chain hash, per recurrent layer its index and float count), the fp32 states in layer order, and a checksum of both.
- XXH3 comes from `System.IO.Hashing`; it checks a block faster than any disk delivers it.

### 6.3 Index and journal

- **The files are the truth; the index is a cache of their headers plus the use statistics.** `index.bin` lists every extent and anchor (hashes, positions, sizes, `F` and `last` per tier, hit count, creation time) and the doorkeeper table. A 16 GiB cache has a few hundred nodes; the index is tens of KiB.
- Each process appends to its own journal: `add`, `remove`, `use` records, each with a checksum. A torn last record is ignored.
- **Compaction** (under `gc.lock`, at open, at close and when the journals exceed 1 MiB) merges `index.bin` and every journal into a new `index.bin` written through a temporary file and a rename, then deletes the journals it read.
- **Reconciliation** at open: list the two folders; a file the index lacks gets its header read and is added with `F` = 1; an index entry without a file is dropped. A missing or corrupt index is rebuilt this way, losing only the statistics.

### 6.4 Writes and crash safety

- An extent or anchor is written to `<name>.tmp` with unbuffered sequential writes, flushed (`FlushFileBuffers`), renamed to its name, then journalled. If the name already exists the temporary file is deleted: same name, same content.
- Files are immutable once named. Nothing is ever appended to or rewritten in place, so a crash leaves either a `.tmp` (deleted at the next open) or a whole file.
- A reader trusts nothing it has not checked: header checksum and identity at open, each block's checksum after its read, lengths against the header. A failure deletes the file, journals the removal and shortens the restorable prefix; the request continues.
- A conversation that grows is written as new extents after the old ones. KV blocks are written at most once per chain; the only repeated bytes are a conversation's tail anchor (50 to 63 MiB per write of that conversation), which replaces the previous tail anchor if that one was never resumed at.

### 6.5 Validity

A state is only valid for the weights and numerics that produced it. The identity key (the folder name) is a hash of:

| Field | Source | Why |
|---|---|---|
| Model header | The GGUF's metadata and every tensor's name, type, shape and offset, with the file length (`SnapshotIdentity` on the branch) | Architecture, tokenizer, quantization, RoPE and context parameters as the file states them |
| Model content | SHA-256 from the catalog when the file was downloaded through it; else SHA-256 of 64 pages of 4 KiB sampled across the tensor data at offsets derived from the file length | A fine-tune requantized with the same layout has the same header. The sample is cached per path, size and modification time, which only decide whether to sample again |
| Vision encoder | The same two for the mmproj file, or none | Image embeddings enter the KV; a media key names the image, not the encoder |
| Adapters | Per adapter its content fingerprint and scale, in order | A LoRA changes every row |
| Layout version | `SnapshotIdentity.CurrentLayout` | The row formats |
| Numerics epoch | A constant raised when an engine change makes old states wrong, not merely rounded differently | Kernel fixes |

Not in the key:

- **The context size.** A prefix of `p` tokens fits any context of at least `p`, and `--context auto` settles on different sizes from run to run. The branch's `SnapshotIdentity` includes it and must drop it for the disk (R4).
- **The chat template and the reasoning effort.** They change the tokens, so the chain differs and nothing matches.
- **Placement, batch size, DirectML attention, the adapter (GPU) model.** They change rounding only. A state from disk continues like a state moved by a layer rebuild: within its tolerance, bit-exact on the same placement.
- **Sampling.** It does not touch the prompt's state.

Invalidation is by construction: a different identity is a different folder that is never opened. Folders of models that are no longer used are aged out by the score and `MaxAgeDays`. A different format version in `cache.json` empties the folder.

## 7. What is written, and when

### 7.1 Admission

A prefix `[0, p)` is written when all of these hold:

- `p >= MinDiskTokens` = 2048;
- the write would pay: `prefill time(p) - disk restore time(p) >= MinDiskGainSeconds` = 2, from the measured rates (so nothing is written to a disk slower than the break-even);
- the day's write cap and the free-space floor allow it;
- and one of the triggers below.

| Trigger | What | When it runs |
|---|---|---|
| T1 Stable head | The prefix up to the system block's end (template mark), its grid anchors and the anchor at its end | After the first request that prefilled it finishes generating, before the gate is released: a readback of the head (0.16 s for 20K on the 9B), then the write in the background |
| T2 Seen twice | A prefix whose chain hash at an anchor position the doorkeeper has counted twice (two requests that arrived there from different conversations) | As T1. Covers prefixes without template marks and shared parts longer than the system block |
| T3 Returned to | A parked RAM entry that was restored at least once | `ParkWriteDelaySeconds` = 10 after the park, in the background; only blocks and anchors not already on disk |
| T4 Evicted | A RAM entry evicted by the budget with a score above the disk's lowest | Handed to the writer, which holds its memory until written; at most `WriteQueueBytes` = a quarter of the RAM budget, beyond that the entry is dropped. Evictions under RAM pressure never wait and write nothing |
| T5 Unload | The live conversation and unwritten RAM entries, best score first | At a graceful unload or exit, for at most `UnloadWriteSeconds` = 5 at the measured write rate |

T1 and T2 are HiCache's `write_through_selective`, T4 its `write_back`. T3 to T5 write conversations, not only shared heads; the setting of section 13 can restrict the disk to T1 and T2.

Never written: an ordinary turn of the live conversation (it stays live, and its tail changes every turn), prefixes under 2048 tokens, anything when the tier is off.

### 7.2 The writer

- One background thread per engine with a queue of immutable sources: a parked snapshot, or the host copy a T1 readback made. It slices rows per block out of the per-layer arrays, so no second copy of the state exists.
- It writes with unbuffered IO at low IO priority, so it neither fills the standby list (which on Qwen4-35B-A3B holds the model's mapped experts) nor competes with expert reads.
- It skips every extent and anchor the index already has, which makes T1 on a second agent session a no-op.
- The readback for T1 and T2 is the only work the disk tier adds on the forward thread. It runs after generation, so time to first token is unchanged, and it is skipped when a request is waiting in the queue and retried after the next request of that conversation.

### 7.3 Write amplification

| Case | Bytes written | Notes |
|---|---|---|
| First Claude Code session on the 9B | 1.0 GiB once | T1; 0.3 to 1 s of background write on NVMe |
| Each later session with the same system prompt | 0 | Already there |
| A session in another folder (diverges at the environment block) | The blocks after the divergence and one anchor, under 100 MiB | After the second sighting, a wanted anchor at the divergence |
| A chat turn | 0 | Not a trigger |
| A conversation parked and returned to, per park | New blocks since the last write plus a tail anchor: 50 to 63 MiB on hybrids | T3, at most once per park |
| Exit | Up to 5 s of writes | T5 |

## 8. Restore

### 8.1 The plan

In `Session.Sync`, where the RAM tier decides today. For the prompt's chain the store lists the restorable positions `p` and, for each, where every block and the anchor would come from: in place (live rows, shadow rows), a slab, RAM, disk. Then:

```
cost(p)   = sum over pieces not in place: bytes / rate(source) + latency(source)
gain(p)   = (p - keepLive) / prefill rate - cost(p)
choose the p with the largest gain
restore from RAM or VRAM when gain(p) >= MinRestoreGain (512 tokens' worth, as built)
restore from disk when also  gain(p) >= MinDiskRestoreSeconds = 1  and  cost(p) <= DiskCostShare = 0.5 x the prefill it replaces
```

- The disk's rate is the slower of its measured read rate and the upload rate; its latency is the measured time to the first byte (a few ms on an SSD, more on a hard disk, seconds after a spin-down, which the next measurement then reflects).
- A shorter `p` can win: when the tail of a chain is only on a slow disk and the head is in RAM, the plan takes the head and prefills the tail.
- The park decision for the live state is unchanged, and runs first.

### 8.2 A slow disk cannot make it worse

- **Before**: the two thresholds above. With a hard disk at a true 150 MB/s the 9B's 20K restore costs 5.4 s against 23 s and passes; at 40 MB/s (fragmented) it costs 20 s and is refused.
- **During**: the reader has a deadline of `DiskCostShare` times the prefill estimate, measured from its start. When it passes, the read stops; what arrived whole (KV-only: every complete block; hybrid: up to the last anchor read, which is why anchors are read first) is restored and the rest is prefilled.
- **After**: each restore updates the volume's rate and latency (a moving average). A read error or a checksum failure halves the rate estimate for that volume for the session.
- Worst case: a request waits 0.5 times its prefill and then prefills, once; the next plan refuses.

### 8.3 Reading

- **Unbuffered, overlapped, sequential**: `FILE_FLAG_NO_BUFFERING` with 8 MiB requests, 4 in flight, into sector-aligned native buffers. `Storage.ExpertFileReader` already does this for experts and `Calibration.MeasureSsd` measures with it. In .NET the flag is `(FileOptions)0x20000000` with `File.OpenHandle` and `RandomAccess.Read`.
- **Not memory-mapped**: a mapped read faults in small clusters, lands in the standby list and competes with the model's own mapping; a cold 0.8 GiB read should leave no trace in RAM. Only `index.bin` is read whole.
- **Pipeline**: a reader thread reads extents in chain order and checks each block; the forward thread uploads each checked block's rows to its layers' buffers (one upload per layer and K/V of 0.3 to 9 MiB, through the device's existing 32 MiB staging chunks). Disk and PCIe overlap, so the total is close to the slower of the two.
- **Phase 1 is simpler**: read everything, assemble a `SessionSnapshot` for `[0, p)` (K and V arrays per layer from the blocks, the recurrent layers' state from the anchor, no checkpoints), and call `Session.Resume`. It costs one extra host copy and no overlap; the estimate of section 1 adds read and upload. The pipeline is phase D.
- **Token log and positions**: the restored cache's token log, M-RoPE positions and media keys for `[0, p)` are staged from the prompt, which is identical there by the chain hash.
- **Prefetch**: the server hashes a prompt when it is queued. If another request is running, the reader starts on the queued prompt's extents at once, into staging buffers bounded by `PrefetchBytes` (512 MiB), so the restore finds them in memory. A prefetch whose request is cancelled is dropped.

### 8.4 Failure

Any failure (a missing file, a checksum, an identity or shape mismatch, an allocation, the deadline) yields a shorter restore or none, a log line and a prefill of the rest. A restore never leaves the live cache half written: rows are uploaded beyond the current keep length and the length is raised only after the anchor is in.

## 9. Where the cache lives

### 9.1 Folder

- **Default**: `%LOCALAPPDATA%\DirectLLM\prefix-cache`: per user, not roaming, covered by the profile's access control. A packaged app's redirection gives the app its own folder, so the app and the CLI share a cache only when the folder is set explicitly in both.
- **Choosing it**: `--prefix-cache-dir PATH` on `run` and `serve`, `DirectLlmServerOptions` and `EngineOptions.PrefixCacheDirectory` for the library and server, the environment variable `DIRECTLLM_PREFIX_CACHE_DIR`, and a folder picker in the app's Settings. A user with a fast second drive puts it there.
- **Hard disks**: `IOCTL_STORAGE_QUERY_PROPERTY` with `StorageDeviceSeekPenaltyProperty` (`dllm env` already queries it) says whether the volume's device incurs a seek penalty. Many USB bridges do not answer; then a probe reads 32 random 4 KiB pages, unbuffered, of a file of 256 MiB or more already near the folder (else of a 64 MiB file it writes, flushes and deletes) and calls a median over 2 ms a hard disk (the dev machine's USB hard disk: hard disk; its SSDs answer in a tenth of that). When the default folder is on such a device, `auto` leaves the disk tier off and says so once: `prefix-cache: the disk cache is off: C:\... is on a hard disk; choose a folder on an SSD with --prefix-cache-dir`. A folder the user set is used whatever the device; section 8 guards each request.
- **Network and removable volumes**: accepted only when set explicitly, with a warning; rename and sharing semantics are weaker there.
- Moving the folder is the user's copy. As built the app's picker changes the folder only: the new one starts empty and the old one's files stay where they were (Clear deletes them).

### 9.2 Measured speed

- `Calibration.MeasureSsd` on the largest extent in the folder, or on a 256 MiB scratch file when the cache is empty: sequential rate, cached per volume as today. It runs once when the folder is first used or changed, in the background, and again from Settings on request.
- Settings shows it: `Read speed: 3.1 GB/s (NVMe)`, or `142 MB/s: hard disk. Restoring a 20K-token prompt takes about 5 s here; an SSD is recommended`, with the estimate computed for the loaded model.
- `dllm cache bench` prints the same and the break-even rate of the model given.

## 10. The VRAM tier

The RAM tier's swap is already short: 0.18 s to restore 17K tokens on the 9B, 0.55 s on Qwen3-8B. What a VRAM tier can remove is that upload, per switch. It must never cost decode speed, so it comes in two parts: one that uses no memory, and one that uses only memory nobody else wants.

### 10.1 Shadow rows: free

A truncation does not erase rows; it lowers the length. After a title request of 215 tokens replaces a 17K conversation, rows `[215, 17K)` of every attention layer still hold the conversation's K and V, as long as the storage was not shrunk ([design-prefix-cache.md](design-prefix-cache.md) section 5.7 holds it for 8 requests).

- The session remembers `Shadow = (chain hash list, from, to)`: the rows above the live length that still belong to a known chain. It is set by a truncation or a restore over a state, narrowed as new rows overwrite it, cleared by a shrink, `Clear` and device loss.
- The restore plan counts shadow rows as in place. Restoring the main conversation after the title request then uploads rows `[0, 215)` and, on a hybrid model, the recurrent states: tens of MiB instead of 0.8 GiB.
- It generalizes the `(entry, n)` sharing of section 5.6 there from a common head to any row range, and costs one comparison of hashes.
- Recurrent states gain nothing here; they are replaced whole. The ring's checkpoints stay valid for the conversation they belong to and are matched by chain hash in the same way.

### 10.2 Slabs: only in spare VRAM

A slab is a GPU buffer of 64 MiB holding KV blocks (rows of all attention layers, block-major as on disk) or anchors, filled by a GPU copy from the live cache at a park and read by a GPU copy at a restore.

- **What goes in**: by the score. In practice the shared head of conversations that alternate, and its end anchor: three agent sessions in rotation on one system prompt, or a chat beside an agent on a dense model.
- **Budget** (`PlacementPlan.PrefixVramBytes`): planned after everything else. `auto` is the VRAM left when every layer is on the GPU, the KV is reserved at the full context, the expert cache holds every expert (or the model is dense), and the reserves of [design-memory.md](design-memory.md) section 4.1 are kept, minus 1 GiB, at most 2 GiB. If any of those conditions fails the budget is 0. On the dev machine that is 2 GiB for Qwen3.5-9B and Qwen3-8B and 0 for every 30B to 35B MoE model.
- **First to go**: slabs are an `IElasticMemory` item with floor 0 and a residency priority below every expert-cache page (`NORMAL - pages - i`). The governor drops them before level 1 of [design-memory.md](design-memory.md) section 4.3, on the same signals; a growing KV takes slabs before expert pages; a failed allocation while building drops the slab budget before anything else. Dropping is a release: the tier is inclusive. Slabs grow back under the governor's quiet-period rule.
- **Gate**: build it only if a measurement shows a switch that users feel. Expected, *derived*: it saves the upload, 0.15 to 0.2 s per switch on the hybrids and 0.5 s on Qwen3-8B at 17K, against a GPU copy of a few tens of ms. With shadow rows already in place the remainder is rotations of three or more conversations. Phase E measures before it builds.

## 11. Startup and several processes

**Startup.**

- Opening the cache reads `cache.json` and one identity folder's index: a few tens of KiB, on a background task started with the model load. Reconciliation lists two folders. No data file is opened.
- A request that arrives before the index is ready sees an empty disk tier; it is not delayed.
- Leftover `.tmp` files and journals of dead processes are cleaned by whoever takes `gc.lock` first.
- The preload of section 5.4 runs after the first idle second, at low priority, and stops when a request arrives.

**Several processes** (the app and `dllm`, two servers) may share a folder:

- Data files are immutable and named by content, so concurrent writers cannot corrupt each other; two that write the same extent produce the same file and the loser of the rename deletes its temporary file.
- Readers open with read and delete sharing. A file another process evicts while it is read stays readable until closed; one evicted before it is opened is a miss.
- Each process journals to its own file, so use counts need no lock. They meet at compaction.
- Evicting and compacting need `gc.lock` (a file opened without sharing; taken with a try, skipped when held). The holder computes the folder's total from the directory, so the budget holds whoever wrote.
- A process's view of the index may be stale by another's additions until the next compaction or its next open. That costs a missed hit, never a wrong one.

## 12. Privacy

- **The cache holds prompts in a recoverable form.** No text or token id is stored, and chain hashes are salted. But the first attention layer's K and V rows are a function of each token's embedding and position, so anyone with the files and the model can recover the tokens. Treat the folder like the conversation files the app already keeps under the same profile.
- **Per user**: the default folder is inside the user's profile with its access control. A folder set elsewhere gets no special protection; Settings says so when the chosen folder is outside the profile.
- **Off switch**: `--prefix-cache-disk off`, and a toggle in Settings. Off writes nothing and reads nothing; existing files stay until cleared.
- **Clear**: a button in Settings with the size it will free, and `dllm cache clear [--model FILE]`. It deletes the identity folders (all, or one model's) under `gc.lock`; a running engine drops its index.
- **Scope**: the "Keep on disk" setting chooses `System prompts and tools only` (T1 and T2) or `Conversations too` (all triggers).
- **Ageing**: nothing unused for `MaxAgeDays` stays.
- **A request can opt out**: `cache_prompt: false` already means "reuse nothing"; such a request's state is also never written.
- **Not encrypted.** Encryption at rest with a per-user key (DPAPI) would cost CPU on every restore and protect only against someone who can read the files without being the user; the profile's access control and BitLocker cover that case. Recorded as a decision (section 17).

## 13. Observability, options and settings

**Statistics** (`GenerationStats`, extending the RAM tier's fields): reused tokens by source (`live`, `vram`, `ram`, `disk`), restored bytes by source, `DiskReadSeconds`, the restore's settled position, `WrittenBytes` for what the request queued for writing.

**Engine log**, one line per event:

- `prefix-cache: restored 20480 of 20512 tokens from disk (770 MiB, 0.27 s read at 2.9 GB/s, 0.16 s upload)`
- `prefix-cache: restored 17152 tokens: 16896 in place, 256 from RAM (9 MiB, 0.01 s)`
- `prefix-cache: wrote 20480 tokens to disk (1.0 GiB in 6 files, 0.6 s): stable head`
- `prefix-cache: not restored from disk (estimated 19.6 s against a 23 s prefill)`
- `prefix-cache: disk read stopped at its deadline after 4096 of 20480 tokens`
- `prefix-cache: evicted 3 files from disk (12288 tokens, 432 MiB): over budget` (or `: unused for 30 days`, `: low disk space`, `: invalid`)
- `prefix-cache: dropped 2 VRAM slabs (128 MiB): memory pressure`

**Request log** (the Server page): the cached column reads `20.5K restored from disk (0.4 s)`, `17.2K restored from RAM`, `17.2K reused`. The copied log's `prefix` column carries the source.

**`/health`** and the memory JSON: `prefix_cache: { vram: { bytes, budget }, ram: { entries, bytes, budget }, disk: { files, bytes, budget, path, read_bytes_per_second, hits, misses, written_today } }`.

**CLI**:

| Option or command | Meaning |
|---|---|
| `--prefix-cache-disk auto\|off\|SIZE` | The disk budget (5.5) |
| `--prefix-cache-dir PATH` | The cache folder (9.1) |
| `--prefix-cache-vram auto\|off\|SIZE` | The slab budget (10.2) |
| `dllm cache stat [--model FILE]` | Folder, size and budget, per model: prefixes with their length, size, uses, last use and score; no content |
| `dllm cache clear [--model FILE]` | Delete (12) |
| `dllm cache bench [-m MODEL]` | Measure the folder's volume; print the break-even (9.2) |
| Debug keys | `prefix-disk=off`, `prefix-vram=off`, `prefix-anchors=off`, `prefix-disk-write=T1,T2,...` |

`dllm plan` prints the three budgets and, for the disk, the folder, its device kind and its measured rate.

**App settings**, in the existing "Conversation cache" group:

- In memory: `auto`, `off` or a size (as built).
- Keep on disk: off, `System prompts and tools only`, `Conversations too`.
- Disk size: `auto` or a size; the current use beside it.
- Folder: the path, a Browse button (folder picker), the measured read speed, and the hard-disk warning of 9.2.
- Clear, with the size freed.
- A line stating what the folder contains (section 12's first point, in plain words).

## 14. Tests

Deterministic: they assert tokens, sources, files and bytes, never times. Rates and the clock are injected (`TimeProvider`, a scripted rate table), and the file system is a temporary folder.

- **Chain** (no model): equal prefixes give equal hashes at every boundary; a changed token, a changed media key and a changed salt change every hash from that block on; the RAM tier's boundaries and the disk's are the same positions.
- **Score** (no model, synthetic objects): the order under the formula for the table of 5.2; decay over injected time; a use of a tail raises its head; leaf-first; a RAM object that is also on a fast disk goes before one that is not; an anchor's eviction takes its unreachable blocks.
- **Format** (no model): an extent and an anchor round-trip; a reader with another layer table rejects; a prefix of an extent reads only its blocks (a counting stream).
- **Round trip** (in the abstract `SessionTests`, so per model and device: Qwen3-0.6B, Qwen3.5-0.8B, the tiny Qwen4, with and without the MTP head): prefill A, write, dispose the engine, load again, request A's next turn: restored from disk, logits and generated tokens equal an uninterrupted run on the same placement, `ReusedTokens` equal up to the block size. Variants: a prompt that shares only A's first half (KV-only: restored to the block boundary; hybrid: to the anchor); an image in A; a restore into a smaller and a larger context.
- **Anchors** (hybrid tiny models): marks and the grid produce anchors at the expected positions; a second conversation on the same system prompt resumes at the system anchor on the live state; a wanted anchor is taken on the second divergence and used on the third.
- **Admission**: one sighting of an unmarked prefix writes nothing; the second writes; a system head writes at once; a chat turn writes nothing; the write cap and the free-space floor (injected) stop writes.
- **Cost model** (no model): the plan refuses a disk whose scripted rate is under the thresholds, takes a shorter prefix when the tail is slow, and stops at the deadline with a scripted slow reader, restoring what arrived.
- **Fault injection**, each ending in a correct generation and a shorter or absent restore: an extent truncated at every block boundary and in the middle of a block; a flipped byte in a header, in a block, in an anchor; a missing middle extent (`abcde` without `c` restores `ab`); a missing anchor; a leftover `.tmp`; a torn journal record; a missing and a garbage `index.bin`; a folder of another format version; an identity folder copied under another model's key (rejected by the header's identity).
- **Validity**: the same prompts on a model with another content fingerprint, another LoRA scale and another mmproj land in other folders and restore nothing.
- **Concurrency**: two stores on one folder writing overlapping chains from two threads, and from two processes (the test host starts `dllm dev cache-writer`); an eviction during a read; `gc.lock` held by another. The final folder passes a full verification and holds one copy of each extent.
- **Budget**: eviction order on a folder filled past its budget; `MaxAgeDays` with the injected clock; the total stays under the budget with two writers.
- **VRAM**: shadow rows survive a short side request and are counted in place (asserted by uploaded bytes); a shrink clears them; slabs are dropped first by a scripted governor probe and the next restore comes from RAM with equal logits.
- **Server**: the agent fixtures of the RAM tier replayed across a server restart: the first main request after the restart is restored from disk; with `--prefix-cache-disk off` it reuses nothing.
- **Manual, real models**: `tools/agent-probe.ps1` for Claude Code and Crush on Qwen3.5-9B and Qwen4-35B-A3B, first run and after a restart, with the folder on C:, D: and E: (the hard disk), recording section 1's table as measured.

## 15. Requirements for the RAM tier

The `prefix-cache` branch has `PrefixBlocks` (chained hashes at 256-token boundaries and at extra positions) and `SnapshotIdentity`. For the tiers to build on it:

| # | Requirement | Why |
|---|---|---|
| R1 | Block boundaries are multiples of `PrefixBlocks.BlockTokens` = 256 from position 0, and the hash input is exactly the token ids and the non-zero media keys of the positions, in order. Keep the hash function behind one method | The disk uses the same boundaries with a salted 128-bit hash; FNV-1a at 64 bits is fine in RAM, where the token logs are also compared, and not on disk, where they are not |
| R2 | Per entry: hit count, last use as wall-clock time from an injected `TimeProvider` (beside the logical counter the tests use), creation time, token count, prompt length, bytes, restore points | The score's `F` and `last`; persisted statistics |
| R3 | A use is recorded when an entry is restored and also when the live state it covers is reused; expose "this entry was restored at least once" | Trigger T3; ancestor counts |
| R4 | `SnapshotIdentity`: drop the context size from the key; add a content fingerprint of the model, of the mmproj and of each adapter (not file name and length); add a numerics epoch | Section 6.5 |
| R5 | `SessionSnapshot` stays immutable and readable from another thread while the store may evict it (managed arrays do this today; native segments need a reference count), and exposes per layer the row stride of K, V and the indexer keys, so rows `[a, b)` can be sliced without a copy of the whole state | The writer thread |
| R6 | `Prompt` carries template marks: the position after the system block and after each message, set by `RenderSegments` and `TokenizePrompt`; empty for raw prompts | Anchor positions; trigger T1 |
| R7 | `KvCache`: restore recurrent layers from a given state at a position while the attention layers keep or truncate their rows (`Truncate(p, recurrentStates)`), and a query for the recurrent state at a checkpoint without a full `Save` | Anchors on the live state; restoring from blocks |
| R8 | `Session.Eval` accepts cut positions and ends a batch at each, and a hook runs there | Anchor capture |
| R9 | `KvCache.Restore` or a sibling accepts a state shorter than the capacity it was saved with, and stages the token log, M-RoPE positions and media keys from a prompt | Restoring into another context size without stored tokens |
| R10 | The eviction decision is a function over views (bytes, counts, times, a `saved` figure, a child count) that takes the tier's parameters, not LRU inside `PrefixStore.Trim` | One policy for three tiers |
| R11 | `PrefixSource` and the statistics distinguish sources per token range, and the "evicted" memory of `PrefixStore.WasEvicted` is keyed by chain hash | Section 13; the doorkeeper |
| R12 | An eviction by the budget passes the entry to a callback before its memory is released; an eviction under RAM pressure does not | Trigger T4 |
| R13 | A self-describing per-entry layout: per layer its kind and row sizes travel with the snapshot, with `SnapshotIdentity.CurrentLayout` raised on any change | The extent header's layer table is derived from it |

None of these changes the RAM tier's behaviour as built; R6 to R9 are additions the anchors need.

## 16. Tasks

Each phase lands on its own with its tests and its lines in [reference.md](reference.md), [design.md](design.md) and [app.md](app.md). Phases A to C deliver the user's request; D and E are refinements with their own gates.

**Phase A: anchors and the shared pieces.** No disk yet; useful alone on hybrid models.
1. R1 to R5 and R10 to R13 on the RAM tier.
2. Template marks (R6); cut positions in `Eval` (R8); anchor capture at marks, the grid and wanted positions, held by the session within the RAM budget.
3. `KvCache.Truncate(p, recurrentStates)` (R7); `Sync` resumes at an anchor when it beats the settled length by `MinRestoreGain`; parked entries carry their anchors.
4. `PrefixScore` (pure, section 5.2) with its tests; the RAM store evicts by it.
5. Tests: chain, score, anchors.

**Phase B: the disk tier, read and write.**
1. `DiskPrefixStore`: folder layout, `cache.json`, identity folders, extent and anchor formats, checksums, atomic writes, journal, compaction, reconciliation, `gc.lock`.
2. The content fingerprint and the complete identity (6.5).
3. The writer thread and triggers T1, T2 with the doorkeeper; budget, free-space floor, write cap, eviction by score, `MaxAgeDays`.
4. Restore in `Sync` through an assembled `SessionSnapshot` (8.3, the simple path); R9; the cost model with injected rates; the thresholds of 8.1.
5. Volume detection and `Calibration.MeasureSsd` for the folder; the hard-disk rule.
6. `--prefix-cache-disk`, `--prefix-cache-dir`, `EngineOptions`, the server options, `dllm plan`'s lines, the log lines, the statistics, `dllm cache stat|clear|bench`.
7. Tests: format, round trip, admission, cost model, fault injection, validity, budget.
8. Measure section 1's table on the dev machine with the folder on C:, D: and E:; record it here.

**Phase C: conversations, the app, several processes.**
1. Triggers T3, T4 and T5; the scope setting.
2. App settings: the group of section 13 with the folder picker, measured speed, warning and Clear; the request log's column; `/health`.
3. Concurrency tests with two processes; the server fixtures across a restart.
4. Update [design-prefix-cache.md](design-prefix-cache.md) section 10 ("a cold start") and the roadmap's disk-cache item.

**Phase D: faster restores.** Gate: a measured restore that is far from the slower of disk and upload.
1. The read and upload pipeline (8.3) with the deadline of 8.2 acting per block.
2. Prefetch for queued requests; the idle preload for slow disks.
3. RAM entries stored by blocks (the RAM note's phase 4), so parks skip what a fast disk holds.

**Phase E: the VRAM tier.**
1. Shadow rows (10.1) with the storage hold of the RAM note's section 5.7; measure a Crush session and a chat beside an agent before and after.
2. Measure a three-conversation rotation on Qwen3.5-9B and Qwen3-8B. Build slabs (10.2) only if the remaining swap time is felt: the planner's budget, the elastic item, the residency priority, the governor's order.

## 17. Open decisions

1. **Conversations on disk by default?** The design writes shared heads always and conversations when they were returned to, evicted or live at exit (T3 to T5). The alternative default is heads only: less on disk, less privacy exposure, and a restart reads the last conversation again.
2. **Disk budget default**: min(16 GiB, 10% of free space) for all models together. Larger helps users with many models or dense ones.
3. **A hard disk as the default folder's device**: off with a message (chosen), or on and guarded by the cost model alone.
4. **Encryption at rest**: not planned (section 12).
5. **VRAM slabs**: designed, gated on phase E's measurement; expected gain is a few tenths of a second per switch.
6. **Sharing one folder between the packaged app and the CLI**: only when set explicitly; a shared default would need a location outside the package's redirected storage.

## 18. As built

Phases A to C landed on the `prefix-cache-tiers` branch. Defaults, as section 17 proposed: conversations are written too (T1 to T5); the disk budget is min(16 GiB, 10% of the volume's free space), off below 2 GiB; the default folder on a hard disk leaves the tier off with a message, a folder the user chose is used anyway behind the per-request cost model; no encryption at rest (section 12: Clear, the opt-out, `cache_prompt: false` never written); the app and the CLI share a cache only when pointed at the same folder.

Departures from the text above:

- **Template marks** (R6) come from the chat template's end-of-turn tokens in the rendered prompt, not from `RenderSegments`; a raw prompt has none, so it gets the grid anchors only and no stable head (T1).
- **The content fingerprint** (6.5) is computed at each load (the header and sampled pages of the file, a few MiB read), not cached per file.
- **The doorkeeper** (7.1) counts divergence points only; T1 needs no second sighting.
- **The write cap** (2 × budget a day) is counted per process in memory, not in the journal.
- **Reading** is the simple path of 8.3: the extents are read in order into one assembled snapshot, then restored as the RAM tier restores a parked entry; no read and upload pipeline, no prefetch, no idle preload (phase D). The deadline of 8.2 is checked after each extent: a KV-only model keeps what it read; a hybrid model falls back to the highest anchor at or below the KV it reached, and restores nothing when there is none.
- **Draft head rows** (the MTP layer's KV) are written with an extent only when the draft covers it; a restore where they are missing rebuilds them as after a RAM restore.
- **Several processes**: the deterministic test runs two store instances on one folder in one process (two writers of the same extents, a reader during eviction); the end-to-end runs were one server at a time.
- **No VRAM tier** (phase E) and no RAM entries kept by blocks (phase D).
- **A KV format field** (`kv_format`, `f16` today) sits in the identity beside the layout version, so a future quantized KV cache files beside the fp16 one instead of emptying the folder; the context size is not in the identity (R4), so a change of `--context` keeps every prefix.

