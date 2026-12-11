# Qwen4 research notes (release status, lineup, architecture, GGUF, risks)

> **Status (2026-12-11):** Qwen4-35B-A3B (`qwen4exp`) runs on the CPU and the GPU. Split files are supported: `GgufFile` opens a gguf-split model from any shard (`9fe1f41`). The catalog's ggml-org Q4_K_M and Q8_0 entries are three shards, and bartowski's single-file Q4_K_M is also in the catalog. The staged plan in section 7 is done (HC, PLE, QSA, MTP speculation), as are the low-bit types for 2- and 3-bit files and image input via the mmproj. Not done: the dense `qwen4` class (no released model). Not verified here: loading ggml-org's separate MTP file.

Researched 2026-12-09. Sources are listed at the end; local cross-checks are against
`C:\Users\asaka\Source\llama.cpp` at `b13046-24-gb40e0def7` (2026-12-07).
Claims are tagged **[verified]** (read from a primary source: HF model card / config.json / HF API file
listing / llama.cpp source or PR page), **[secondary]** (news or third-party page only) or **[unverified]**.
Web pages were read through a summarising fetcher, so exact wording and some numbers may be slightly off;
re-check anything load-bearing against the raw file before coding against it.

## 0. TL;DR

- Qwen4 is released. The only open-weight Qwen4 model so far is **Qwen/Qwen4-35B-A3B** (HF repo created
  2026-12-03, announced 2026-12-04, Apache-2.0). It is exactly our target class: 35B MoE, ~3B active.
- llama.cpp arch `qwen4exp` = the architecture first shipped as **Qwen3.8-Flash-Next** (Aug 2026, "experimental
  preview of the architecture that will underpin Qwen4"). Qwen4-35B-A3B (`model_type: qwen4_moe`) loads through
  the same `qwen4exp` arch string and graph; PR #33626 only added the class-name mapping, template and tokenizer bits.
- It is a much bigger step from Qwen3.5 than Qwen3.5 was from Qwen3: hyper-connections (4 residual streams)
  replace every layer norm, full-attention layers become sparse (QSA with an indexer), a 20B-parameter n-gram hash
  embedding table ("PLE" / "Engram") is added at one layer, plus an optional 1-block MTP draft head.
- **Target model**: Qwen4-35B-A3B, Q4_K_M class, 33-37 GB on disk depending on the repo; of that, roughly
  11.5-22 GB is the n-gram table, which is only row-gathered (16 rows of 128 values per token) and is designed
  to stay on SSD.
- **Test model**: there is no small real Qwen4. Use a tiny random checkpoint (`tiny-random/qwen4-moe`,
  10.9 MB safetensors, 8 layers, hidden 8) converted with the local `convert_hf_to_gguf.py` and compare logits
  with llama.cpp; real-output sanity has to use the 35B model itself (smallest: ggml-org Q2_K 27.9 GB,
  bartowski IQ1_M 21.8 GB).

## 1. Release status and timeline

| Date | Event | Tag |
|---|---|---|
| 2026-08-24 | `Qwen/Qwen3.8-Flash-Next` on HF, tagged `qwen4_exp`, license qwen-community-1.0. Card: "an experimental preview of the architecture that will underpin Qwen4". Tech report: `github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf` | verified (HF card, HF API) |
| 2026-08-27 | llama.cpp `model: add Qwen3.8-Flash-Next (qwen4exp)` #27742, followed by fixes #27880, #27941, #28023, #28123 | verified (local git log) |
| 2026-09 | Qwen 4 family (Max / Plus / Flash / 27B) previewed at the Apsara keynote; not in the written press release | secondary, low-quality sources |
| 2026-11-16 | Qwen4-Max launched, closed weights, API only. Alibaba said open weights of smaller Qwen4 models would follow | secondary |
| 2026-12-03 | `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8` repos created. transformers "Add qwen4" #51678 merged; llama.cpp "model: qwen4" #33626 merged (commit `74e7f4465`) | verified |
| 2026-12-04 | Public announcement; day-0 support in transformers, llama.cpp, vLLM, SGLang, MLX | secondary + verified repos |
| 2026-12-07/08 | Model card notes an MTP update (2026/12/07) "improved generation speed without changing the main weights"; Unsloth re-added "official Qwen MTP" on Dec 8 | verified (card), secondary (Unsloth docs) |

What "qwen4exp" refers to: the llama.cpp arch enum `LLM_ARCH_QWEN4EXP`, named after the HF `qwen4_exp` model type of
Qwen3.8-Flash-Next. `conversion/qwen4exp.py` registers `Qwen4Exp*`, `Qwen4Moe*` and `Qwen4*` HF classes onto the
same converter and arch **[verified, local]**. So "exp" is historical; the released Qwen4 MoE uses the same GGUF arch string.

## 2. Model lineup

| Model | Type | Params (total / active) | Extra | Context | Modalities | License | Open weights |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | MoE, `qwen4_moe` | 35B / 3B | +20B n-gram table, +2B MTP (HF metadata shows 57B) | 1,048,576 native | text, image, video in; text out | Apache-2.0 | yes (BF16 + FP8 repo) |
| Qwen3.8-Flash-Next | MoE, `qwen4_exp` | 125B / 6B | +51B n-gram, +4B MTP (180B) | 262,144 native, extensible to 1M | text, image, video | qwen-community-1.0 | yes |
| Qwen4-27B | dense, `qwen4` (no PLE, SwiGLU FFN, MTP not yet supported) | 27B | - | ? | ? | ? | **not released**; class exists in transformers #51678, checkpoint name only seen in downstream issues **[unverified]** |
| Qwen4-Max / Plus / Flash | closed | ? | - | - | - | proprietary | no |

All verified from the HF cards except the last two rows. One news item claims HF's blog puts active params at
~3.8B rather than 3B **[secondary]**; plausible if attention/GDN/HC/shared-expert weights are counted.

- Closest to our target: Qwen4-35B-A3B, and it is the only choice.
- Smallest usable for correctness testing: no small Qwen4 exists (no 0.8B/2B/4B/9B like Qwen3.5). Tiny random
  checkpoints with the real architecture and real tokenizer exist **[verified via HF API]**:
  - `tiny-random/qwen4-moe` (= `yujiepan/qwen4-moe-tiny-random`), `model.safetensors` 10,944,512 bytes. text_config:
    hidden 8, 8 layers (3 linear + 1 `indexed_attention`, twice), 32 experts / 8 used, moe_intermediate 128,
    hc_count 4, hc_lowrank 4, ngram_size 3, ngram_vocab_size_base 512, heads_per_ngram 8, ple_layer_ids [2],
    ple_embed_dim 16, split_ngram_parts 128, indexer 4 heads x 128 / budget 2048 / ratio 4, 1 MTP layer,
    vocab 248320, head_dim 64, linear 4 key heads / 8 value heads x 32. Vision tower depth 2.
  - `tiny-random/qwen4-moe-fp8`, `optimum-intel-internal-testing/tiny-random-qwen4-moe`,
    `trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration` (16.3M params).
  - Note the tiny config uses the layer-type string `indexed_attention` while the 35B config uses `full_attention`
    for the same QSA layers; the local converter only tests `== "linear_attention"`, so both work.
  - No tiny GGUF was found; it must be converted locally. Whether the local converter handles these tiny
    checkpoints end-to-end was **not tested**.

## 3. Architecture (Qwen4-35B-A3B)

### 3.1 config.json (text_config) **[verified, fetched from HF]**

```
architectures: Qwen4MoeForConditionalGeneration, model_type: qwen4_moe, transformers 5.26.0.dev0
hidden_size 2048, num_hidden_layers 40, vocab_size 248320, tie_word_embeddings false
layer_types: 10 x [linear_attention x3, full_attention x1]   (full_attention_interval 4)
num_attention_heads 16, num_key_value_heads 2, head_dim 256
linear_num_key_heads 16, linear_num_value_heads 32, linear_key_head_dim 128, linear_value_head_dim 128,
linear_conv_kernel_dim 4, output_gate_type "sigmoid", mamba_ssm_dtype float32
num_experts 256, num_experts_per_tok 8, moe_intermediate_size 512, shared_expert_intermediate_size 512
hc_count 4, hc_lowrank 256
indexer_n_heads 4, indexer_kv_heads 1, indexer_head_dim 128, indexer_budget 2048, indexer_compress_ratio 4
ngram_size 3, heads_per_ngram 8, ngram_vocab_size_base 10000000, make_ngram_vocab_size_divisible_by 512,
ple_layer_ids [2] (1-based), ple_embed_dim 2048, ple_conv_kernel_size 4, split_ngram_parts 128
mtp_num_hidden_layers 1, mtp.layer_types [full_attention], mtp_use_dedicated_embeddings false
rope: theta 1e7, partial_rotary_factor 0.25 (64 rotary dims), mrope_interleaved true, mrope_section [11,11,10]
max_position_embeddings 1048576, rms_norm_eps 1e-6, hidden_act silu
bos = eos = 248044, image_token_id 248056, video_token_id 248057, vision_start/end 248053/248054
vision_config: depth 27, hidden 1152, intermediate 4304, 16 heads, patch 16, spatial_merge 2,
               temporal_patch 2, out_hidden 2048, deepstack_visual_indexes []
```

Parameter sanity: experts = 40 layers x 256 x 3 x 2048 x 512 = 32.2B, i.e. ~92% of the 35B; the per-token
routed-expert work is the same size as Qwen3.5-35B-A3B. N-gram table = 16 heads x ~10M rows x 128 = 20.5B
(40.96 GB at BF16, matching Unsloth's "engram BF16" file).

### 3.2 Components, as implemented in llama.cpp `src/models/qwen4exp.cpp` **[verified, local]**

1. **Hyper-connections (HC), "gated residual"** - the residual is `[n_embd, hc=4, T]` (4 parallel streams, starts
   as 4 copies of the token embedding). There are no per-layer norms and no `output_norm`. Per layer there are two
   HC modules (before the token mixer, before the MoE), plus a final "head" mixer that doubles as the output norm.
   - mix (read): grouped RMSNorm per stream with a `[n_embd, hc]` gamma (converter folds gamma to `1 + w`)
     -> flatten to `hc*n_embd` -> `down` (to rank 256), scaled by 1/hc -> SiLU -> `up` (back to `hc*n_embd`)
     -> sigmoid gate times the normed input -> mean over streams -> `[n_embd, T]` block input.
     The same normed input also goes through `inject` (`hc*n_embd -> hc`, scaled 1/hc) to give per-stream write weights.
   - combine (write): `res[s] += block_out * 2*sigmoid(inject[s])` for each stream.
   - GGUF stores `down` and `inject` merged as one weight `hc_*_down_inject` (`[hc_dim, lr + hc]`); loaders must
     accept the merged or the split form.
2. **Gated DeltaNet linear attention** (30 of 40 layers) - same as Qwen3.5 (conv kernel 4, 16 key heads, 32 value
   heads, dim 128, recurrent state per layer) with **one numerical change: the output gate is sigmoid, not SiLU**.
   Merged weights: `attn_qkv_gate` = `[qkv | gate]`, `ssm_beta_alpha_cat` = `[beta | alpha]`.
3. **QSA (Qwen Sparse Attention)** on the 10 full-attention layers - GQA with 16 query heads, 2 KV heads, head dim
   256, q/k RMS-normed, interleaved M-RoPE, gated output (wq holds `[q | gate]` per head, sigmoid gate) as in Qwen3.5.
   New: an **indexer** picks which cached positions to attend to.
   - `index_q_proj` (4 heads x 128) and `index_k_proj` (1 shared key head x 128) come from one HF tensor `index_qk_proj`.
   - Keys are mean-pooled over blocks of `compress_ratio = 4` consecutive positions (pool the raw keys, then RMS norm,
     then RoPE at the block's first position). Score = sum over heads of ReLU(q.k) / sqrt(128).
   - Keep the top `budget/ratio = 512` blocks (2048 tokens) plus the incomplete tail block; everything else is masked.
   - **Consequence for us**: while the context is <= ~2048 tokens every block is selected, so QSA equals dense
     attention; a first implementation can skip the indexer for short contexts and still be exact. *This is an
     inference from the code (n_top_pool = min(n_pool, 512)), not something tested.*
4. **PLE / n-gram hash embedding ("Engram")**, one layer only (0-based layer 1, a linear-attention layer).
   - For every token, hash the bigram and trigram ending at it: `mixed = xor_j (tok[p-j] * multiplier[j])` (uint64),
     `row = mixed % head_vocab[h] + head_offset[h]`, 8 heads per n-gram order -> 16 rows of 128 floats, concatenated
     to 2048. EOS resets the window; missing predecessors read as EOS; image positions hash the image token id.
     Multipliers / offsets / head vocab sizes are stored as GGUF KV arrays (`qwen4exp.ple.*`), not tensors.
   - `key = ple_key(emb)` (to `hc*n_embd`), `value = ple_value(emb)`; gate per stream =
     `sigmoid(sign(s)*sqrt(|s|))` with `s = <norm(key), norm(residual)> / sqrt(n_embd)`; add `value*gate` to all
     streams, plus a depthwise causal conv (kernel 4, dilation 3, SiLU) over the gated values, which needs a
     per-sequence history of 9 positions kept in the recurrent state.
   - Table tensor `per_layer_token_embd` `[128, ~160M rows]`; optional `.scale` when kept as FP8.
     llama.cpp marks it `TENSOR_READ_LAZY`: under `--lazy-mode auto` (default; lazy for marked tensors > 4 GiB, needs
     mmap) rows are read from disk on demand and prefetched host-side.
5. **MoE FFN** - 256 routed experts, top-8, softmax gating, plus one shared expert with its own sigmoid gate
   (same shape as Qwen3.5-35B-A3B: expert FFN 512, SiLU). Supports the fused `ffn_gate_up_exps` layout.
6. **MTP head** (optional, "nextn") - one extra full-attention QSA block after the trunk. Input per stream is
   `eh_proj([RMSNorm(tok_embd) ; RMSNorm_over_hc*n_embd(h)])`, own HC head mixer, shares the LM head. Used for
   self-speculative decoding (`--spec-type draft-mtp`); can be dropped entirely. ggml-org ships it as a sidecar file,
   Unsloth/bartowski embed it in every quant.
7. **Vision** - unmodified Qwen3-VL ViT (mmproj file); not needed for text.

GGUF metadata keys beyond Qwen3.5 (`gguf-py/gguf/constants.py`): `qwen4exp.hyper_connection.count`,
`.hyper_connection.low_rank`, `.attention.indexer.{head_count,key_length,top_k}`, `.attention.compress_ratios`
(per layer, 0 on linear layers), `.ple.{layers,ngram_size,heads_per_ngram,conv_kernel,layer_multipliers,head_offsets,
head_vocab_sizes,eos_token_id,image_token_id}`, `.embedding_length_per_layer_input` (128). SSM keys are reused as in
Qwen3.5 (`ssm.state_size` = head dim, `ssm.group_count` = key heads, `ssm.time_step_rank` = value heads).
llama.cpp maps 40 layers -> `35B_A3B`, 48 layers -> Flash-Next.

### 3.3 Differences from Qwen3.5-35B-A3B (what DirectLLM has to add)

| Area | Qwen3.5 | Qwen4 |
|---|---|---|
| Residual / norms | single stream, RMSNorm before attn and FFN, output_norm | 4-stream hyper-connections with low-rank (256) gates, no layer norms, no output_norm |
| Full-attention layers | dense GQA | QSA: indexer + top-512-block selection (dense-equivalent below ~2K tokens) |
| GDN output gate | SiLU | sigmoid |
| Extra embedding | none | 20B n-gram hash table at layer 1 + key/value/conv module |
| MTP | none | optional 1-block draft head |
| Attention shape | (see qwen35.md) | 16 heads / 2 KV heads / head dim 256, rope theta 1e7, 64 rotary dims |
| Context | 262K | 1M native |
| Tokenizer | BPE, pre `qwen35` | tiktoken-encoded reference (`ignore_merges`), GGUF pre `qwen4`, handled as the `qwen35` pre-type |
| Unchanged | | GDN recurrence, MoE routing (256 / 8 + shared), interleaved M-RoPE, ChatML tokens |

## 4. GGUF availability

Needs llama.cpp with #33626 (merged 2026-12-03). bartowski's quants were made with release **b12969** and state that
release or newer is required. The local checkout (b13046+24) already has it, including later qwen4exp fixes
(#33702, #33778 MTP; #33786 control vectors).

| Repo | Quants | Notes |
|---|---|---|
| `ggml-org/Qwen4-35B-A3B-GGUF` | Q2_K, Q4_K (= Q4_K_M, identical files), Q8_0; each split in 3 shards | PLE table at IQ4_NL per the README; mmproj Q8_0 (0.61 GB); MTP sidecars BF16 3.76 / Q8_0 2.01 / Q4_0 1.09 GB |
| `ggml-org/Qwen4-35B-A3B-GGUF-old` | BF16 111.1, Q8_0 59.4, Q6_K 51.0, Q4_K_M 36.0 GB | First upload, superseded within a day; PLE at Q8_0 (Q6_K) / Q5_0 (Q4_K_M); reports resident RAM 21.9 GB for Q4_K_M with the table left on disk |
| `unsloth/Qwen4-35B-A3B-GGUF` | "UD" dynamic quants in sub-folders: UD-IQ1_S 21.3, UD-IQ2_XXS 23.4, UD-IQ3_XXS 28.7, UD-IQ4_XS 32.0, UD-Q4_K_XL 36.2, UD-Q8_K_XL 62.3 GB, BF16 ~113 GB; mmproj BF16/F16/F32 | Separate `engram/` n-gram tables: BF16 40.96, Q8_0 21.76, Q5_1 15.36, IQ4_NL 11.52 GB, swappable with a `--ple <path>` flag **[secondary; flag not found in the local checkout's `common/arg.cpp`, may be newer or Unsloth-fork only]**; MTP embedded |
| `bartowski/Qwen4-35B-A3B-GGUF` | 23 single-file quants IQ1_M ... Q6_K, plus Q6_K_L / Q8_0 / bf16 folders | imatrix; MTP embedded (Q4_0 except in Q8_0); `layouts/` has the exact tensor-type file per quant; `perplexity.md` |
| `lmstudio-community/Qwen4-35B-A3B-GGUF`, `mradermacher/...` | - | not inspected |
| Qwen official | none | Qwen publishes only safetensors BF16 and FP8; the card points to the community quant list |

Exact sizes (bytes, from the HF API) **[verified]**:

- ggml-org Q4_K_M: 10,948,032 + 27,989,660,224 + 4,897,230,240 = **32.90 GB** (no MTP inside).
- ggml-org Q2_K: 10,948,256 + 23,459,811,904 + 4,393,913,760 = **27.86 GB**. Q8_0: 42.62 + 6.37 = **49.0 GB**.
- bartowski: Q4_K_M 37,308,182,816 (**37.31 GB**), Q4_K_S 35.79, IQ4_XS 32.23, Q4_0 32.17, Q3_K_M 29.72, Q2_K 26.32,
  IQ2_XS 23.59, IQ1_M 21,796,426,016 (**21.80 GB**, smallest), Q5_K_M 43.15, Q6_K 53.34, Q8_0 60.0, bf16 112.8.

Why the low quants are still > 20 GB: the n-gram table is 36% of the weights, its rows are 128 wide, and llama.cpp's
K / IQ types need 256-wide rows, so every file stores it in a 32-wide type (Q4_0 ... Q8_0 or IQ4_NL) regardless of the
file's nominal quant **[verified, bartowski README]**. For DirectLLM this means: the quant-type mix inside one file is
wider than for Qwen3.5 (IQ4_NL / Q5_0 / Q5_1 / Q4_0 on the table; BF16 on `hc_*`, `ssm_beta/alpha`, `ple_conv1d` in
ggml-org files), and the split-shard layout of the ggml-org repo has to be supported or avoided.

Memory guidance from Unsloth (RAM + VRAM with the table on SSD) **[secondary]**: 2-bit 12-16 GB, 3-bit 17-19 GB,
4-bit 21-25 GB, 8-bit 41 GB.

## 5. Chat template and tokenizer vs Qwen3.5

From `models/templates/Qwen4-35B-A3B.jinja` and `common/parsers/qwen3-coder.cpp` in the local checkout **[verified]**:

- Still ChatML (`<|im_start|>role\n ... <|im_end|>\n`).
- **A system block is always emitted first**: `<|im_start|>system\nReasoning effort is set to {effort}.` followed by
  the tools section if any, then `<|im_end|>`. User/developer system messages come after it as ordinary system turns.
- **Thinking control**: `reasoning_effort` in `xhigh | high (default) | low | off`; `enable_thinking=false` == `off`.
  Generation prompt is `<|im_start|>assistant\n<think>`; with effort `off` it is `<think></think>` (prefilled, closed).
- **Compact thinking format**: `<think>` + reasoning + `</think>` + content with **no newlines** between them.
  Qwen3.5 used `<think>\n ... \n</think>\n\n`. Parsers and history re-rendering must change accordingly.
- `preserve_thinking` defaults to **true**: earlier assistant turns keep their reasoning (Qwen3.5 dropped it by default).
- **Tool calls**: the same Qwen3-Coder XML as Qwen3.5 (`<tool_call>\n<function=name>\n<parameter=arg>\nvalue\n</parameter>\n</function>\n</tool_call>`),
  but the instruction text is shorter and tool definitions are plain JSON lines inside `<tools></tools>`.
- **Tool results** now use their own role: `<|im_start|>tool\n{content}\n<|im_end|>`, instead of
  `<tool_response>` blocks inside a user turn. Text-only result runs are re-ordered to match the call order by `tool_call_id`.
- New content placeholders: audio (`<|audio_start|><|audio_pad|><|audio_end|>`) besides image/video.
- **Tokenizer**: the reference implementation is tiktoken-based (`tiktoken.model`, `tokenization_qwen4.py`,
  `trust_remote_code`); the HF `tokenizer.json` lives in `tokenizer-compat/` and has `ignore_merges` set. The converter
  writes pre-tokenizer `qwen4`, which llama.cpp treats exactly like `qwen35`. Vocab 248,320 (padded), bos = eos = 248044.
  The model card and the template header both warn that the Jinja/compat path yields the same text but
  **token ids can differ from the reference encoder** (the reference tokenizes message data with special tokens disabled).
  Whether DirectLLM's existing Qwen3.5 BPE path reproduces the reference ids for ordinary text was not tested.
- Sampling (card): thinking T=1.0, top_p 0.95, top_k 20; non-thinking T=0.7, top_p 0.8, top_k 20, presence_penalty 1.5.

## 6. Reported performance and benchmarks

Quality (model card, self-reported; the main table is an image and was not readable) **[verified text only]**:
GPQA Diamond 86.9, DeepSWE 61.8, Terminal-Bench 4.1 21.2, plus community-run entries. The New Stack headline
(2026-12-04): "the smartest in its size class, but burns way more tokens" - article body not retrieved **[secondary]**.

Quantisation quality:

- bartowski `perplexity.md` (wiki.test, 100 chunks, vs bf16, PPL 7.536): mean KLD / same-top-token -
  Q8_0 0.0287 / 93.2%, Q6_K 0.0310 / 93.0%, Q5_K_M 0.0381 / 92.3%, **Q4_K_M 0.0586 / 90.4%**, IQ4_XS 0.0661 / 89.8%,
  Q4_0 0.153 / 84.5%, Q3_K_M 0.129 / 85.9%, Q2_K 0.284 / 79.3%, IQ1_M 0.698 / 68.0%.
  Note Q8_0 still only agrees 93% with bf16, so top-token agreement is a noisy metric on this model; do not expect
  bit-level agreement between engines either.
- ggml-org "-old" README: Q4_K_M KLD 0.125 / 87.9%, Q8_0 0.036 / 94.0%; keeping `hc_*`, `ssm_beta/alpha`, `ple_conv1d` at
  BF16 cut KLD by 25-29% for < 1% size. **HC and small gate tensors are quantisation-sensitive.**
- Unsloth: UD-Q4_K_XL 95.0% vs BF16 95.3% on a GSM8K/MATH-500/CRUXEval/MMLU-Pro mix; a Q8_0 n-gram table lowers KLD
  ~6% vs the default; 1-2 bit quants can loop **[secondary]**.

Speed (Unsloth docs, UD-Q4_K_XL) **[secondary]**: RTX 5090 ~170 tok/s decode, 1.28x with MTP depth 1; M5 Max ~91 tok/s;
MTP acceptance 0.89 / 0.68 / 0.5 at depth 1 / 2 / 3; Unsloth Desktop claims 95 tok/s on 8 GB VRAM with a "MoE GPU
cache". llama.cpp issue #34126 asks for faster 5090 decode, i.e. current speeds are not considered final.

## 7. Risks

- **Format churn (high)**. The arch is 3 months old and Qwen4 support is 6 days old. Evidence: ggml-org already has a
  superseded `-old` repo with a different table quant and file layout; merged-tensor variants (`*_down_inject`,
  `attn_qkv_gate`, `ssm_beta_alpha_cat`, `ffn_gate_up_exps`) coexist with split ones; `ple.image_token_id` was added
  later as an optional key; open PRs still touch the QSA path (#33007 K/V row lists, #33912 FP8 KV cache, #34174 mapped
  QSA cache, #34164 PLE conv). A loader should accept both merged and split tensors and treat newer keys as optional.
  Pin one GGUF file by hash for tests.
- **Reference-implementation bugs (medium)**. Open llama.cpp issues: #33751 "greedy output depends on prompt batch
  split", #33871 CUDA crash on ~20K-token prefill, #33673 crash with draft-mtp depth >= 2, several Vulkan/HIP/SYCL
  wrong-output reports. llama.cpp is not yet a fully trustworthy oracle for this model; cross-check against the
  transformers implementation on the tiny checkpoint where results disagree.
- **Three repos, three layouts**. ggml-org = 3 shards + MTP sidecar; Unsloth = sub-folders + separate engram files;
  bartowski = single file with MTP embedded. Tensor-type mixes differ per repo.
- **Implementation size**. HC touches every layer (4x wider residual, two low-rank gate matmuls per sub-block on a
  `hc*n_embd = 8192` wide input); QSA needs a second per-layer key cache and top-k selection; PLE needs uint64 hashing,
  a ~12-22 GB on-disk gather and a conv history in the recurrent state. A staged plan is possible: (1) HC + sigmoid
  GDN + PLE with dense attention (exact up to ~2K tokens, see 3.2), (2) QSA, (3) MTP.
- **No small real model**: only random-weight tiny checkpoints, so correctness testing is logits-vs-reference rather
  than "does the text make sense" until the 35B model runs.
- **Tokenizer divergence**: compat tokenizer ids may differ from the tiktoken reference in edge cases.
- **Unreleased variants**: the dense `qwen4` class (Qwen4-27B) has no PLE and a SwiGLU FFN; llama.cpp's loader already
  has the `n_expert == 0` branch. Nothing is released, so do not design for it yet.

## 8. Recommendation

- **Target**: Qwen4-35B-A3B at Q4_K_M. `bartowski/Qwen4-35B-A3B-GGUF` `Qwen4-35B-A3B-Q4_K_M.gguf` (37.31 GB, single
  file, MTP included, documented per-tensor layout) is the simplest to consume; `ggml-org` Q4_K_M (32.90 GB, 3 shards,
  table at IQ4_NL, MTP separate) is the smallest 4-bit option. The n-gram table should be left on SSD from day one.
- **Test**: `tiny-random/qwen4-moe` (10.9 MB), converted locally to F32/BF16 GGUF, logits compared with llama.cpp
  (and transformers where llama.cpp is in doubt). For a real-weights smoke test use the target file itself, or
  bartowski IQ1_M (21.80 GB) / ggml-org Q2_K (27.86 GB) if a smaller download matters - both are too degraded to judge quality.

## Sources

Primary:
- https://huggingface.co/Qwen/Qwen4-35B-A3B (card) and `/raw/main/config.json`
- https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- https://huggingface.co/api/models?author=Qwen&sort=lastModified (repo dates)
- https://github.com/ggml-org/llama.cpp/pull/33626 ("model: qwen4", merged 2026-12-03)
- https://github.com/huggingface/transformers/pull/51678 ("Add qwen4", merged 2026-12-03)
- https://github.com/ggml-org/llama.cpp/issues?q=is%3Aissue+qwen4 and `/pulls?q=is%3Apr+qwen4`
- https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF (+ `/api/models/.../tree/main`), https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old
- https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF (README, `perplexity.md`, file tree)
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- https://huggingface.co/tiny-random/qwen4-moe (config.json, file tree), https://huggingface.co/trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration
- Local: `conversion/qwen4exp.py`, `src/models/qwen4exp.cpp`, `models/templates/Qwen4-35B-A3B.jinja`,
  `common/parsers/qwen3-coder.cpp`, `gguf-py/gguf/constants.py`, `include/llama.h` (lazy mode), `src/llama-vocab.cpp`

Secondary:
- https://unsloth.ai/docs/models/qwen4 (sizes, memory, engram, MTP, speed)
- https://thenewstack.io/alibaba-qwen4-open-weights/ (headline only), https://thenewstack.io/qwen38-flash-previews-qwen4/
- https://technode.com/2026/12/04/alibaba-opens-qwen4-35b-a3b-with-multimodal-input-and-million-token-context/
- https://letsdatascience.com/news/alibaba-qwen-releases-open-weight-qwen4-35b-a3b-under-apache-dfa38350
- https://tech-insider.org/qwen4-four-variants-no-confirmed-open-weights-alibaba-2026/ (lineup rumours, low confidence)
