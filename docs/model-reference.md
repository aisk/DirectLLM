# Model reference

The model side of what DirectLLM runs, as checked against llama.cpp: the GGUF format and block layouts, the tokenizer, and for each family the math, the GGUF keys and tensors, where llama.cpp (and ds4, for Qwen4) behave differently, and the parity figures that serve as yardsticks. How DirectLLM implements each part is in [`design.md`](design.md); adding a family or a quant type is in [`adding-an-architecture.md`](adding-an-architecture.md) and [`adding-a-quant-type.md`](adding-a-quant-type.md).

Unless a section says otherwise, llama.cpp is commit `b40e0def7` (2026-12-07, release b13046 + 24) and paths are relative to its root. GGUF shapes are written in ggml's `ne` order, `{in, out}` for a weight.

Parity figures are teacher-forced: both engines see the same tokens, and the per-position KL divergence of DirectLLM's distribution from llama.cpp's (`llama-perplexity --kl-divergence-base`) and the top-1 agreement are reported. The machine is the dev machine (Ryzen 7 5700X, 8 threads, 32 GB RAM; RX 6800 16 GB); llama.cpp is its CPU build.

## GGUF format and block layouts

### File layout
Little-endian (`ggml/include/gguf.h`, parser `ggml/src/gguf.cpp`).

| Part | Content |
|---|---|
| Header | magic `GGUF`, u32 version (3), i64 n_tensors, i64 n_kv |
| KV pair | key (string), i32 value type, value |
| String | u64 length + bytes, no NUL |
| Array | i32 element type, u64 count, elements |
| Tensor info | name, u32 n_dims (<= 4), i64 ne[n_dims] (the rest are 1), i32 ggml type, u64 offset from the data section |
| Data | starts at the end of the tensor infos padded to `general.alignment` (u32 power of 2, default 32); a tensor is at data start + offset |

Value types: 0 U8, 1 I8, 2 U16, 3 I16, 4 U32, 5 I32, 6 F32, 7 BOOL (1 byte), 8 STRING, 9 ARRAY, 10 U64, 11 I64, 12 F64.

ggml type ids (`ggml/include/ggml.h`): F32 0, F16 1, Q4_0 2, Q4_1 3, Q5_0 6, Q5_1 7, Q8_0 8, Q8_1 9, Q2_K 10, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, Q8_K 15, IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ1_S 19, IQ4_NL 20, IQ3_S 21, IQ2_S 22, IQ4_XS 23, IQ1_M 29, BF16 30, TQ1_0 34, TQ2_0 35, MXFP4 39, NVFP4 40, F8_E4M3 43.

Tensor geometry:
- `ne[0]` is the contiguous dimension; quant blocks run along it, so `nb[1] = type_size * ne[0] / block_size`.
- A weight `{n_in, n_out}` is row-major `[n_out][n_in]` in memory (as torch's `Linear.weight`): `y[o] = sum_i W[o, i] x[i]`, and each output row is a run of whole blocks.
- Experts: `ffn_gate_exps {n_embd, n_ff_exp, n_expert}`; expert e starts at byte `e * nb[2]`.
- `token_embd {n_embd, n_vocab}`: row t is contiguous (`get_rows`).
- A 256-element type (K and IQ types) needs rows that are a multiple of 256. Tensors with 128-wide rows (Qwen4's n-gram table) or widths such as 4304 (the vision FFN) are stored in a 32-element type whatever the file's nominal quant.
- gguf-split files (`-00001-of-00003.gguf`) split the tensors over shards; every shard has its own header.

### Block layouts
`QK_K` = 256, `K_SCALE_SIZE` = 12, `half` = IEEE fp16; BF16 to f32 is `bits << 16`. Sources: `ggml/src/ggml-common.h` (structs) and `ggml/src/ggml-quants.c` (`dequantize_row_*`).

| Type | Bytes (elements) | Layout | Dequantization |
|---|---|---|---|
| Q4_0 | 18 (32) | half d; u8 qs[16] | `y[j] = ((qs[j] & 0xF) - 8) * d; y[j+16] = ((qs[j] >> 4) - 8) * d` |
| Q4_1 | 20 (32) | half d; half m; u8 qs[16] | `y[j] = (qs[j] & 0xF) * d + m; y[j+16] = (qs[j] >> 4) * d + m` |
| Q5_0 | 22 (32) | half d; u8 qh[4]; u8 qs[16] | below, minus 16, times d |
| Q5_1 | 24 (32) | half d; half m; u8 qh[4]; u8 qs[16] | below, times d plus m |
| Q8_0 | 34 (32) | half d; i8 qs[32] | `y = qs * d` |
| Q4_K | 144 (256) | half d; half dmin; u8 scales[12]; u8 qs[128] | below |
| Q5_K | 176 (256) | half d; half dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] | below |
| Q6_K | 210 (256) | u8 ql[128]; u8 qh[64]; i8 scales[16]; half d | below |
| Q8_K | 292 (256) | float d; i8 qs[256]; i16 bsums[16] | activations only |

Q5_0 / Q5_1 (qh read as a little-endian u32):
```c
xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
xh_1 = ((qh >> (j + 12))     ) & 0x10;
x0 = ((qs[j] & 0x0F) | xh_0) - 16;   // Q5_1: no -16, then * d + m
x1 = ((qs[j] >>   4) | xh_1) - 16;
y[j] = x0 * d; y[j + 16] = x1 * d;
```

K types:
```c
static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}
// Q4_K, per block
const float d = fp16(x.d), min = fp16(x.dmin); int is = 0;
for (int j = 0; j < QK_K; j += 64) {
    get_scale_min_k4(is + 0, x.scales, &sc, &m); d1 = d * sc; m1 = min * m;
    get_scale_min_k4(is + 1, x.scales, &sc, &m); d2 = d * sc; m2 = min * m;
    for (l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
    for (l = 0; l < 32; ++l) *y++ = d2 * (q[l]  >> 4) - m2;
    q += 32; is += 2;
}
// Q5_K: as Q4_K, plus the fifth bit from qh; qh is not advanced, the bit masks move instead
u1 = 1; u2 = 2;
for (int j = 0; j < QK_K; j += 64) {
    ... d1, m1, d2, m2 as Q4_K ...
    for (l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
    for (l = 0; l < 32; ++l) *y++ = d2 * ((ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
}
// Q6_K, per block
for (int n = 0; n < QK_K; n += 128) {
    for (int l = 0; l < 32; ++l) {
        int is = l / 16;
        q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l +  0] = d * sc[is + 0] * q1;  y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;  y[l + 96] = d * sc[is + 6] * q4;
    }
    y += 128; ql += 64; qh += 32; sc += 8;
}
```

The other types follow the same pattern with lattice grids and sign tables; their structs and `dequantize_row_*` are the reference (DirectLLM generates its tables from `ggml-common.h`, see [Low-bit quant types](design.md#low-bit-quant-types)). Block sizes:

| Type | Bytes (elements) | Type | Bytes (elements) |
|---|---|---|---|
| Q2_K | 84 (256) | IQ3_S | 110 (256) |
| Q3_K | 110 (256) | IQ4_NL | 18 (32) |
| IQ2_XXS | 66 (256) | IQ4_XS | 136 (256) |
| IQ2_XS | 74 (256) | MXFP4 | 17 (32) |
| IQ2_S | 82 (256) | IQ1_S | 50 (256) |
| IQ3_XXS | 98 (256) | IQ1_M | 56 (256) |

For a matrix product ggml quantizes the activations to the weight type's `vec_dot_type`: Q8_0 for the 32-element types (Q8_1 for Q4_1 / Q5_1), Q8_K for the 256-element ones. This rounding is part of what parity against llama.cpp's CPU build measures.

## Tokenizer and sampling defaults

### BPE
Every family DirectLLM runs uses GPT-2 byte-level BPE (`tokenizer.ggml.model = gpt2`); `tokenizer.ggml.pre` picks the pre-tokenizer.

| `pre` | Split |
|---|---|
| `qwen2` (Qwen3, Qwen2.5) | `(?:'[sS]\|'[tT]\|'[rR][eE]\|'[vV][eE]\|'[mM]\|'[lL][lL]\|'[dD])\|[^\r\n\p{L}\p{N}]?\p{L}+\|\p{N}\| ?[^\s\p{L}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` (`src/llama-vocab.cpp`) |
| `qwen35` (Qwen3.5) | `qwen2` with combining marks in letter runs: `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` and ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` (hand-written `unicode_regex_split_custom_qwen35`) |
| `qwen4` (Qwen4) | `qwen35` plus `ignore_merges`: a word that is itself a vocabulary token is emitted as that token without merging |

- **Bytes to symbols** (GPT-2): bytes 0x21-0x7E, 0xA1-0xAC and 0xAE-0xFF map to themselves; the others map, in ascending order, to 256 + n (space to U+0120, `\n` to U+010A).
- **Merges** (`tokenizer.ggml.merges`): "A B", split at the first space after the first character; the rank is the index, lower merges first. llama.cpp keeps a bigram priority queue, pops the lowest rank and skips stale entries. Unknown symbols fall back to byte tokens.
- **Token types**: 0 undefined, 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte. Before the regex, raw text is split on exact matches of the control and user-defined token texts.
- **Special ids** come from `tokenizer.ggml.{bos,eos,eot,padding}_token_id`; end of generation also includes `<|im_end|>` and `<|endoftext|>`. Qwen3: `<|endoftext|>` 151643, `<|im_start|>` 151644, `<|im_end|>` 151645. Qwen3.5 and Qwen4 share a vocabulary of 248320 (padded) with `<|im_end|>` 248046; no BOS.
- **Normalization**: Qwen3.5's GGUF says NFC in `tokenizer.ggml.normalizer`, but llama.cpp does not normalize.
- **Qwen4's reference encoder** is tiktoken-based (`tokenization_qwen4.py`); the HF `tokenizer.json` in `tokenizer-compat/` has `ignore_merges` set, which is what the GGUF reproduces. The model card and the template header warn that the template path gives the same text but token ids can differ from the reference encoder, which tokenizes message data with special tokens disabled.

### Chat templates
All three Qwen generations use ChatML (`<|im_start|>role\n...<|im_end|>\n`). The GGUF's `tokenizer.chat_template` jinja is the reference.

| | Qwen3 | Qwen3.5 | Qwen4 |
|---|---|---|---|
| Template file in llama.cpp | `models/templates/Qwen-Qwen3-0.6B.jinja` | GGUF jinja | `models/templates/Qwen4-35B-A3B.jinja` |
| First turn | the system message, if any | the system message, if any | always `system`: `Reasoning effort is set to {xhigh\|high\|low\|off}.`, then the tools; a user system message follows as its own turn |
| Contents | as given | trimmed | as given |
| Past reasoning | stripped | kept only after the last user message | kept in every turn (`preserve_thinking`, default true) |
| Reasoning format | `<think>\n...\n</think>\n\n` | same | compact `<think>r</think>a`, no newlines |
| Generation prompt, thinking on | `<|im_start|>assistant\n` | `<|im_start|>assistant\n<think>\n` | `<|im_start|>assistant\n<think>` |
| Thinking off | adds `<think>\n\n</think>\n\n` | `<think>\n\n</think>\n\n` | `<think></think>` (effort `off`; `enable_thinking=false` is the same) |
| Default | thinking on | thinking off unless `enable_thinking` | effort `high` |
| Tool results | `<tool_response>` in a user turn | same | `tool` role; a text-only run of results is reordered to the call order by `tool_call_id` |
| Tool calls | JSON in `<tool_call>` | Qwen3-Coder XML: `<tool_call>\n<function=name>\n<parameter=arg>\nvalue\n</parameter>\n</function>\n</tool_call>` | same XML; tool definitions as plain JSON lines in `<tools></tools>` |
| Other roles | | | `developer` renders as `system` |

### Sampling defaults
llama.cpp's defaults (`common/common.h`): temperature 0.8, top-k 40, top-p 0.95, min-p 0.05, penalty_last_n 64, repeat 1.0, frequency 0, presence 0. Order: penalties, (DRY), top-k, (typical), top-p, min-p, temperature, then the draw (or greedy).

Repeat penalty: `logit <= 0 ? logit *= r : logit /= r`, then `logit -= count * freq + (count > 0) * present`.

The model cards' defaults per family (which DirectLLM uses) are listed under `Sampler` in [design.md](design.md#runtime). ds4 uses Qwen4's card values (thinking 1.0 / top-p 0.95 / top-k 20; non-thinking 0.7 / 0.8 / 20 with presence 1.5) and adds no default system prompt.

## Qwen3

`qwen3` and `qwen3moe` (`src/models/qwen3.cpp`, `qwen3moe.cpp`).

**Tensors** (`.weight`): `token_embd`, `output_norm`, `output` (absent: tied to `token_embd`); per block `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_q_norm`, `attn_k_norm` (`{head_dim}`, shared by all heads), `ffn_norm`; dense `ffn_gate`, `ffn_up`, `ffn_down`; MoE `ffn_gate_inp {n_embd, n_expert}`, `ffn_gate_exps` and `ffn_up_exps {n_embd, n_ff_exp, n_expert}`, `ffn_down_exps {n_ff_exp, n_embd, n_expert}`. No biases.

**Keys** (prefix `qwen3.` / `qwen3moe.`): `block_count`, `context_length`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length` (the head dim, 128; read it rather than dividing), `attention.value_length`, `attention.layer_norm_rms_epsilon`, `rope.freq_base` (1e6), `rope.dimension_count`, `expert_count`, `expert_used_count`, `expert_feed_forward_length` (fallback `n_ff / n_expert_used`).

**Layer.**
```
h = rms_norm(x) * attn_norm                  # rms_norm(x) = x / sqrt(mean(x^2) + eps)
q, k, v = Wq h, Wk h, Wv h
q, k = rms_norm per head * q_norm / k_norm   # before RoPE
q, k = rope_neox(q, k, pos)
x += Wo · attention(q, k, v)                 # causal, GQA, scale 1/sqrt(head_dim)
h = rms_norm(x) * ffn_norm
x += down(silu(gate h) * (up h))             # or the MoE below
logits = output · (rms_norm(x) * output_norm)
```

**NEOX RoPE** pairs dim i with i + d/2: `theta = pos * base^(-2i/d)`, `out[i] = x0 cos - x1 sin`, `out[i + d/2] = x0 sin + x1 cos`. (Llama 3's adjacent-pair RoPE is ggml's NORM mode.)

**MoE routing.** `logits = gate_inp · h`; softmax over all experts; top-k by probability; the k weights are divided by their sum (clamped at >= 6.1035e-5); `out = sum_k w_k * down_e(silu(gate_e h) * up_e h)`.

## Qwen3.5 (Gated DeltaNet)

`qwen35` and `qwen35moe`. llama.cpp `b40e0def7`: `src/models/qwen35.cpp`, `qwen35moe.cpp`, `delta-net-base.cpp`, `models.h` (`build_gdn_l2_norm`), `src/llama-memory-recurrent.cpp`, `ggml/src/ggml-cpu/ops.cpp` (`ssm_conv`, `gated_delta_net`), the converter `conversion/qwen.py` (`Qwen3NextModel`, `_LinearAttentionVReorderBase`, `Qwen3_5TextModel`). DirectLLM's side is [Qwen3.5 hybrid models](design.md#qwen35-hybrid-models).

### Structure
Qwen3-Next's hybrid design at more sizes, dense and MoE: three Gated DeltaNet (linear attention) layers, then one gated full-attention layer, repeated. A multi-token-prediction (MTP, "nextn") block follows the trunk; plain decoding ignores it.
```
x = embd(tok)
for each layer l:
    h  = rms_norm(x) * attn_norm
    x += recurrent(l) ? gated_delta_net(h) : gated_attention(h)
    h  = rms_norm(x) * post_attention_norm
    x += ffn(h)                      # dense SwiGLU, or MoE + sigmoid-gated shared expert
logits = output(rms_norm(x) * output_norm)    # output tied to token_embd in the small models
```

### Qwen3.5 hyperparameters
| Key (`qwen35.*`) | Meaning | 0.8B | 9B | 35B-A3B (`qwen35moe`) |
|---|---|---|---|---|
| `block_count` | trunk + MTP layers | 25 (24 + 1) | 33 (32 + 1) | 41 (40 + 1) |
| `nextn_predict_layers` | MTP layers after the trunk | 1 | 1 | 1 |
| `embedding_length` | n_embd | 1024 | 4096 | 2048 |
| `feed_forward_length` | dense n_ff | 3584 | 12288 | (expert 512, shared 512) |
| `attention.head_count` / `head_count_kv` | full attention | 8 / 2 | 16 / 4 | 16 / 2 |
| `attention.key_length` = `value_length` | head dim | 256 | 256 | 256 |
| `rope.dimension_count` | rotated dims (partial_rotary_factor 0.25) | 64 | 64 | 64 |
| `rope.dimension_sections` | M-RoPE sections | [11, 11, 10, 0] | same | same |
| `rope.freq_base` | | 1e7 | 1e7 | 1e7 |
| `attention.layer_norm_rms_epsilon` | | 1e-6 | 1e-6 | 1e-6 |
| `ssm.conv_kernel` | conv1d taps | 4 | 4 | 4 |
| `ssm.state_size` | DeltaNet head dim d (k and v) | 128 | 128 | 128 |
| `ssm.group_count` | key heads Hk | 16 | 16 | 16 |
| `ssm.time_step_rank` | value heads Hv | 16 | 32 | 32 |
| `ssm.inner_size` | Hv x d | 2048 | 4096 | 4096 |
| `attention.recurrent_layers` | bool per block (MTP false) | 3 of every 4 | | |
| `full_attention_interval` | fallback when the array is absent | 4 | 4 | 4 |
| `expert_count` / `expert_used_count` | | | | 256 / 8 |

Vocabulary 248320 (`tokenizer.ggml.pre = qwen35`), context 262144. The `ssm.*` names are Mamba's keys reused by Qwen3-Next; the recurrence is not Mamba2's.

### Qwen3.5 tensors
One DeltaNet layer (0.8B shapes):

| Tensor | Shape | Notes |
|---|---|---|
| `attn_norm` | {1024} | |
| `attn_qkv_gate` | {1024, 8192} | rows q (2048) \| k (2048) \| v (2048) \| z (2048); older GGUFs: `attn_qkv` {1024, 6144} + `attn_gate` {1024, 2048} |
| `ssm_conv1d` | {4, 6144} F32 | 4 taps per channel, oldest input first; no bias |
| `ssm_beta_alpha` | {1024, 32} | beta (16) \| alpha (16); older GGUFs: `ssm_beta` + `ssm_alpha` |
| `ssm_dt.bias` | {16} F32 | |
| `ssm_a` | {16} F32 | already `-exp(A_log)` |
| `ssm_norm` | {128} F32 | shared by all heads; stored as is (not + 1) |
| `ssm_out` | {2048, 1024} | |
| `post_attention_norm` | {1024} | the FFN's pre-norm |
| `ffn_gate` / `ffn_up` / `ffn_down` | {1024, 3584} x 2 / {3584, 1024} | |

One full-attention layer: `attn_q` {1024, 4096} holds per head [q (256) | gate (256)]; `attn_k`, `attn_v` {1024, 512}; `attn_q_norm`, `attn_k_norm` {256}; `attn_output` {2048, 1024}.

- **Norm weights.** Qwen's norms are `(1 + w)`; the converter adds the 1, so the GGUF's `attn_norm`, `post_attention_norm`, `output_norm` and the q/k norms are used as plain multipliers. `ssm_norm` is the exception: stored as is.
- **F32 only:** the conv taps, `ssm_a`, `ssm_dt` and the norms (all converters write them so). The matrices take any quant type.
- **Value-head order.** When Hv > Hk (9B, 35B: 32 over 16), the converter permutes every value-head-indexed row or column (qkv's v part, z, beta, alpha, A_log, dt_bias, the conv's v channels, `ssm_out`'s input columns) so that value head h uses key head `h % Hk` (ggml broadcasting) instead of HF's `h / (Hv / Hk)`. Read from a GGUF, the mapping is `h % Hk`.
- **MTP block** (`blk.24` in the 0.8B): a full-attention layer plus `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`. Not every conversion keeps it (see [Speculative decoding](design.md#speculative-decoding-mtp)).

### Gated DeltaNet layer
`build_layer_attn_linear`, per token, with d = 128:
1. `qkv | z = W_qkvz · h`; `beta | alpha = W_ba · h`.
2. Causal depthwise conv1d over the q|k|v channels (2 x key dim + value dim; 6144 in the 0.8B) with the last `kernel - 1 = 3` inputs as history (`ggml_ssm_conv`: the dot of the window with the taps, in float), then SiLU.
3. q and k per head: L2 norm as `rms_norm(x, eps/d) / sqrt(d)` = `x / sqrt(sum x^2 + eps)` (`build_gdn_l2_norm`).
4. `beta = sigmoid(b)`; `g = softplus(alpha + dt_bias) * ssm_a`, a negative log-decay (ggml's softplus is `x > 20 ? x : log1p(exp(x))`).
5. The gated delta rule per value head, state S [d x d] (key index i, value index j):
   ```
   S      *= exp(g_t)
   delta   = beta_t (v_t - S^T k_t)
   S      += k_t delta^T
   o_t     = S^T q_t / sqrt(d)
   ```
6. Gated RMSNorm per head: `rms_norm(o) * ssm_norm * silu(z)` (Qwen4: `sigmoid(z)`), then `ssm_out`.

State per layer and sequence, constant in the context length: conv `(kernel - 1) x channels` fp32 (3 x 6144 = 72 KiB in the 0.8B) and delta `Hv x d x d` fp32 (0.8B 1 MiB; 9B and 35B 2 MiB).

### Chunked form
For a chunk of C tokens starting from state S0, with `A_t = exp(g_1 + ... + g_t)` inside the chunk (`A_t / A_s <= 1` for s < t, so nothing overflows):
```
(I + L) Delta = diag(beta) (V - diag(A) K S0),   L[t,s] = beta_t (A_t/A_s) (k_t . k_s) for s < t (strictly lower)
o_t  = scale (A_t S0^T q_t + sum_{s<=t} (A_t/A_s) (k_s . q_t) delta_s)
S_C  = A_C S0 + sum_s (A_C/A_s) k_s delta_s^T
```
`(I + L)^-1 diag(beta)` does not depend on S0 (the WY / UT form of the FLA kernels), so a chunk is: the C x C Gram matrices `K K^T` and `Q K^T` with the decay mask `exp(gamma_t - gamma_s)`, one triangular solve (forward substitution or a blocked inverse), and C x d by d x d products for the S0 terms and the state update. The gain over the recurrence is turning C serial rank-1 updates into matrix products with the state read once per chunk.

- `DeltaNetReference.Chunked` (tests) implements it in double precision; `DeltaNetKernelTests.ChunkedMatchesSequential` checks it against the recurrence across chunk boundaries (1e-9).
- llama.cpp's CPU op (`ggml_compute_forward_gated_delta_net_f32`) runs the recurrence token by token for prefill too (state transposed so rows are contiguous; one (head, sequence) per work item). CUDA has a recurrent kernel and a chunked tensor-core one (`gated-delta-net-mma.cu`: a lower-triangular inverse per chunk, bf16 hi/lo splits to keep fp32 accuracy); Vulkan has a recurrent kernel and cooperative-matrix chunked ones (chunk 16).
- Why DirectLLM has no chunked kernel: in a 2140-token prefill of the 0.8B on the RX 6800 (about 360 ms of GPU time), the recurrence took 38 ms and the conv 9 ms; the matmuls dominate, and the 9B has more weight bytes per layer.

### Gated full-attention layer
`build_layer_attn`: Qwen3's attention with
- a Q projection twice as wide, [q | gate] per head;
- q_norm / k_norm per head;
- RoPE on the first 64 of 256 dims;
- `attn * sigmoid(gate)` before `attn_output`; scale 1/sqrt(256).

The RoPE type is IMROPE (interleaved M-RoPE, sections [11, 11, 10, 0], `src/llama-model.cpp`). Rotated pair i (0..31) takes its position from section `i % 3` (0 = t, 1 = h, 2 = w) while `i < 3 x section`; pairs 30 and 31 fall back to t and h. For text llama.cpp sets the positions to `[p, p, p, 0]`, so text RoPE is plain NEOX over the first 64 dims with `theta_scale = base^(-2/64)`. Image positions are under [Image input](#image-input-vision-encoder).

### MoE variant
`qwen35moe`: the mixer layers are the same. The FFN is softmax top-k routing over 256 experts (8 used, normalized weights, SwiGLU experts of 512) plus a shared SwiGLU expert of 512 scaled by `sigmoid(ffn_gate_inp_shexp · h)` (one scalar per token). Expert tensors as in qwen3moe, or a fused `ffn_gate_up_exps`.

### Recurrent state in llama.cpp
- `build_inp_mem_hybrid` gives a KV cache for the attention layers and a recurrent-state cache (`llama_memory_recurrent`) for the DeltaNet layers (`n_embd_r` = conv state, `n_embd_s` = delta state per sequence).
- A recurrent state cannot drop tokens. `llama_memory_recurrent::seq_rm` refuses a partial removal, except a short rollback within the last micro-batch: `rs_replay` (QWEN35, QWEN4EXP and a few others, with `n_rs_seq > 0`, for speculative decoding) keeps the committed state plus the inputs of the last short micro-batch (k, v, gate, beta; conv columns) and replays the kept ones before the next tokens (`delta-net-base.cpp`, #31669).
- **Prompt reuse** goes through the server's context checkpoints (`--ctx-checkpoints`, default 32 per slot, at least 8192 tokens apart; `tools/server/server-context.cpp`): full copies of the recurrent state, taken at the start of the last user message and 4 and 4 + n_ubatch tokens before the end of each prompt (the last tokens are processed as separate batches to create them). A new prompt resumes from the last checkpoint inside the common prefix, else re-processes the prompt.
- The MTP block is loaded only with `load_mtp`; a separate `LLM_GRAPH_TYPE_DECODER_MTP` graph drafts tokens.

### Qwen3.5 parity against llama.cpp
`dllm parity` against llama-perplexity, chunks of 256 tokens (2 chunks = 254 scored positions, 1 chunk = 127). Qwen3-0.6B Q8_0 on the same corpus, for scale: top-1 99.2%, KL mean 2.4e-3, median 3.5e-4.

| Model | Path | Top-1 | KL mean | KL median |
|---|---|---|---|---|
| 0.8B Q8_0 (ggml-org), 254 positions | CPU | 98.03% | 7.8e-4 | 1.6e-4 |
| | GPU, all layers | 98.03% | 1.22e-3 | 2.0e-4 |
| | GPU 14 layers + CPU | 97.24% | 1.39e-3 | 2.4e-4 |
| 9B Q4_K_M (unsloth), 127 positions | CPU | 95.28% | 3.8e-3 | 1.0e-4 |
| | GPU, all layers | 95.28% | 5.1e-3 | 1.9e-4 |
| | GPU 18 layers + CPU | 95.28% | 5.8e-3 | |
| 35B-A3B Q4_K_M (unsloth), 127 positions | CPU | 97.64% | 5.1e-3 | 3.4e-4 |
| | GPU, experts on the CPU | 96.85% | 4.2e-3 | 2.4e-4 |
| | GPU 20 layers + CPU | 97.64% | 3.7e-3 | 2.8e-4 |

- The 0.8B has 5 near-ties among its 254 positions, so its tests ask 97% top-1 with Qwen3's KL bounds.
- **The 9B agrees with llama.cpp on only 95.28% of the 127 positions on the CPU path too** (6 near-ties), so its GPU test asks 94% top-1 where Qwen3-8B's asks 97%. The KL medians stay under Qwen3's 1e-3 bound on every path.
- The 0.8B's llama-tokenize corpus (Devanagari, Thai and combining-mark cases included) matches exactly.

## Qwen4

`qwen4exp`. llama.cpp `b40e0def7`: `src/models/qwen4exp.cpp` (the whole model), `src/llama-memory-hybrid-idx.cpp`, `src/models/delta-net-base.cpp`, `src/llama-arch.cpp`, `src/llama-hparams.cpp`, `conversion/qwen4exp.py`, `gguf-py/gguf/constants.py`, `tensor_mapping.py`, `models/templates/Qwen4-35B-A3B.jinja`. ds4: `ds4.c` (CPU reference `ds4.c:70536-71066`), `ds4_qwen4_cuda.cuh`, `ds4_qwen4_index.cuh`. The reference file is bartowski's `Qwen4-35B-A3B-Q4_K_M.gguf`. DirectLLM's side is [Qwen4](design.md#qwen4).

### Naming and classes
- `qwen4exp` was added for Qwen3.8-Flash-Next (#27742), the preview of the architecture; #33626 ("model: qwen4") maps the released HF classes `Qwen4ForCausalLM`, `Qwen4MoeForCausalLM` and the `...ForConditionalGeneration` ones onto the same arch (`conversion/qwen4exp.py`). There is no `qwen4.cpp`: dense and MoE share `qwen4exp`.
- llama.cpp names the model type by trunk depth: 40 layers `35B.A3B` (Qwen4-35B-A3B), 48 `A3B` (Qwen3.8-Flash-Next).
- The converter's summary: Qwen3.5's gated DeltaNet and interleaved M-RoPE, plus hyper-connections in place of every layer norm, QSA sparse attention on the full-attention layers, and PLE n-gram hash embeddings on a single layer.
- Merged tensors (`*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) arrived after the first GGUFs; loaders accept the merged and the split layouts. Keys added later (`ple.image_token_id`) are optional.

### Forward pass
```
e = token_embd[tok]                            # [n_embd]
R = repeat(e, hc)                              # [n_embd, hc]: the residual is hc parallel streams
for layer l in 0 .. n_layer-1:
    if is_ple(l): R = ple(R, ngram_rows(tokens))     # one layer only, before its first mixer
    x, inj = hc_mix(R, hc_attn_*)              # x [n_embd], inj [hc]
    y      = is_recurrent(l) ? gated_delta_net(x) : gated_attention_qsa(x)
    R      = hc_combine(R, y, inj)
    x, inj = hc_mix(R, hc_ffn_*)
    y      = n_expert == 0 ? swiglu_ffn(x) : moe(x) + shared_expert(x)
    R      = hc_combine(R, y, inj)
x, _   = hc_mix(R, output_hc_*)                # the head mixer is the output norm
logits = output · x                            # output tied to token_embd when absent
```
- The layer pattern is Qwen3.5's: `attention.recurrent_layers`, else every `full_attention_interval`-th (4) layer is attention. `block_count` includes the MTP blocks.
- There are no `attn_norm`, `post_attention_norm` or `output_norm` tensors.

### Hyper-connections
The residual is `[n_embd, hc, n_tokens]` (`hc = hyper_connection.count` > 1). This is not DeepSeek-V4's hyper-connection (no Sinkhorn, no comb matrix); llama.cpp only reuses its `dsv4_hc_*` ops.

`build_hc_mix`, per token, with `lr = hyper_connection.low_rank`:
1. Grouped RMSNorm: RMS over each stream's n_embd values, times gamma `[n_embd, hc]` (stored as `1 + w`): `xn [hc * n_embd]`.
2. `lo = silu((W_down · xn) / hc)` `[lr]`.
3. `gate = W_up · lo` `[hc * n_embd]`.
4. `mixed[i] = (1/hc) * sum_s xn[i, s] * sigmoid(gate[i, s])`: the block input `[n_embd]`. It is built from the normed streams, so it replaces the pre-norm.
5. `inject = (W_inject · xn) / hc` `[hc]` (no inject in the head mixer). W_down and W_inject read the same input and are stored merged as `hc_*_down_inject` (rows: lr down, then hc inject); llama.cpp scales the merged product by 1/hc once.

`build_hc_combine`: `R[i, s] += y[i] * 2 * sigmoid(inject[s])`. A zero inject is a plain residual add on every stream.

### Gated DeltaNet differences
- The recurrence, conv, L2 norm, gates, value-head order (`h % Hk`) and tensors are Qwen3.5's (`build_layer_attn_linear`, the same `ggml_gated_delta_net_ext` op).
- **The output gate is `rms_norm(o) * ssm_norm * sigmoid(z)`** where Qwen3.5 has `silu(z)` (HF `output_gate_type: "sigmoid"`).
- The input is the mixer's x, not `rms_norm(R) * attn_norm`.

### QSA sparse attention
The full-attention layers are Qwen3.5's gated attention (`[q | gate]` per head, per-head q/k norms, IMROPE, GQA, sigmoid output gate, scale 1/sqrt(head_dim)) with QSA: an indexer picks the KV cells each token attends to. Active on a layer when `attention.compress_ratios[l] > 0` and the indexer tensors exist (`build_qsa_sel`, `build_attn_qsa`).

With `idx_dim = attention.indexer.key_length`, `kpool = compress_ratio`:
1. **Raw key** per token: `k_raw = indexer.k_proj · x` `[idx_dim]`, cached un-normed and un-rotated, one row per KV cell (`[k_raw | pooled slot]`, 2 x idx_dim).
2. **Pools**: the cells of a sequence, in order, in groups of kpool consecutive cells from the sequence's first token. All QSA layers share one ratio.
3. When a pool completes: `pooled = rope(rms_norm(mean(k_raw of its members)) * indexer.k_norm, position of its first member)`. Only pools a micro-batch completes (or a sequence edit regroups) are re-pooled.
4. **Query**: `q_idx = rope(rms_norm(indexer.q_proj · x) * indexer.q_norm, pos)` as `[idx_dim, n_idx_head]`.
5. **Score** per visible pool (one that ends at or before the token): `sum_h relu(q_idx[h] · pooled) / sqrt(idx_dim)` (`ggml_lightning_indexer` with equal head weights).
6. **Keep** the top `indexer.top_k / kpool` pools, plus the tail: the up to kpool - 1 newest cells of the token's unfinished pool, the token included.
7. Dense GQA attention over the kept cells only: the selection is the mask (0 / -inf) in place of the causal mask. Backends with sparse flash attention gather the `top_k + kpool - 1` finite cells.

Consequences:
- **Dense below the budget.** A token sees at most `top_k / kpool` complete pools before position `(top_k/kpool + 1) x kpool - 1`, so up to there every pool is kept and QSA equals causal attention exactly. For Qwen4-35B-A3B (top_k 2048, kpool 4) the first sparse token is at position 2051 = (512 + 1) x 4 - 1; ds4 has the same boundary (`ds4.c:1082`). DirectLLM's `Qwen4ModelTests.ForcedDenseMatchesBelowTheBudget` checks bit-identical logits below it and different ones after it.
- The indexer rotates with the main RoPE parameters, so `idx_dim >= rope.dimension_count`. The HF checkpoint has one `index_qk_proj`; the converter splits it into `indexer.q_proj` and `indexer.k_proj`.
- Pools are grouped by cell order, not position, because image tokens share positions; for text the two are the same.
- **Truncation**: pools are fixed relative to the first position, so appending never regroups; a truncation at length L invalidates the pools ending after L, which the next micro-batch re-pools from the raw keys.

### M-RoPE, MoE and FFN
- IMROPE as Qwen3.5; `rope.dimension_sections` is required (4 entries; the converter writes [11, 11, 10, 0] when the checkpoint omits it); `rope.dimension_count = head_dim x 0.25`.
- MoE as `qwen35moe`: softmax top-k (`ffn_gate_inp`), SwiGLU experts, normalized weights, `expert_weights_scale`, a shared expert gated by `sigmoid(ffn_gate_inp_shexp · x)`; fused `ffn_gate_up_exps` or separate gate/up.
- `expert_feed_forward_length` may be a scalar or a per-layer array, but llama.cpp's loader uses layer 0's value for every layer.
- `n_expert == 0` selects a dense SwiGLU FFN (`ffn_gate/up/down`): the dense `qwen4` class (Qwen4-27B, no PLE) is in transformers but no checkpoint is released.

### PLE n-gram embedding
Present when `ple.layers` exists; llama.cpp supports exactly one PLE layer, and it must be recurrent. (The converter tolerates a config without `ple_layer_ids`.)

**Rows** (host side; ggml has no int64 or xor). For the token at position p and each n-gram order n = 2 .. `ngram_size`:
```
mixed_n = (t[p]*m[0]) ^ (t[p-1]*m[1]) ^ ... ^ (t[p-n+1]*m[n-1])    # uint64, wrapping; m = ple.layer_multipliers
row[h]  = mixed_n % head_vocab_sizes[h] + head_offsets[h]          # the heads_per_ngram heads of order n
```
- An EOS (`ple.eos_token_id`) among the predecessors cuts the window: it and everything before it read as EOS. Missing predecessors (sequence start) read as EOS.
- Image positions hash `ple.image_token_id` (or EOS).
- `(ngram_size - 1) x heads_per_ngram` rows of `per_layer_token_embd` `[ple_head_dim, n_rows]` are gathered per token and concatenated.
- HF's torch code hashes in int64 with `remainder`; llama.cpp in uint64 with `%`. They agree while `token x multiplier < 2^63`: 248k x 2.4e13 ≈ 5.9e18 < 9.2e18, and XOR of non-negative values stays non-negative. `Qwen4ModelTests.NgramRowsMatchTransformers` checks DirectLLM's rows against HF's `Qwen4MoeTextNGramEmbedding`.
- llama.cpp marks the table `TENSOR_READ_LAZY` (lazy under the default `--lazy-mode auto` for marked tensors over 4 GiB, mmap required) and prefetches rows on the host (`llama_prefetch_rows`).

**Block** (`build_ple`, on the PLE layer before its first mixer), with `emb` the gathered rows:
1. `key = ple_key · emb` `[hc * n_embd]`; `value = ple_value · emb` `[n_embd]`.
2. Per stream s: `sc_s = (grouped_norm(key)_s · grouped_norm(R)_s) / sqrt(n_embd)` (gammas `ple_norm_key`, `ple_norm_query`).
3. `gate_s = sigmoid(sign(sc_s) * sqrt(max(|sc_s|, 1e-6)))`; `gated[:, s] = value * gate_s`.
4. `conv_in = grouped_norm(gated) * ple_norm_conv`; causal depthwise conv over the hc x n_embd channels, kernel K = `ple.conv_kernel`, **dilation `ple.ngram_size`**: `out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k) * dil]`; then SiLU.
5. `R += gated + conv_out`.

The conv needs `(K - 1) x ngram_size` previous inputs per channel (9 rows of 8192 in Qwen4-35B-A3B): a second recurrent state on that layer. llama.cpp reads the previous token ids for the hash back from the KV cells' stored ids (`get_prev_tokens`).

### MTP head
One extra block at index n_layer (`graph_mtp`): a full-attention QSA layer with its own hyper-connection modules and FFN.
- Input per stream s: `eh_proj · [enorm(e) ; hnorm(h)_s]`, where h is the trunk's hc x n_embd residual before the head mixer and `hnorm` is one RMSNorm over the whole hc x n_embd width (#33778).
- Output through its own head mixer (`nextn.hc_head_*`) and the shared LM head.
- The converter merges HF `mtp.fc_embedding | mtp.fc_hidden` into `eh_proj`.
- ggml-org ships it as a separate file; unsloth and bartowski embed it in every quant (bartowski: Q4_0 except in the Q8_0 file).

### Qwen4 GGUF keys
Prefix `qwen4exp.` (key strings in `src/llama-arch.cpp`); the 35B-A3B column is bartowski's Q4_K_M.

| Key | Type | Meaning | 35B-A3B |
|---|---|---|---|
| `block_count`, `nextn_predict_layers` | u32 | trunk + MTP blocks; MTP count | 41, 1 |
| `embedding_length` | u32 | n_embd | 2048 |
| `attention.head_count` / `head_count_kv` / `key_length` = `value_length` | u32 | gated attention | 16 / 2 / 256 |
| `context_length` | u32 | | 1048576 (HF `max_position_embeddings`) |
| `feed_forward_length` | u32 | dense n_ff, or fallback for expert widths | |
| `expert_count`, `expert_used_count`, `expert_weights_scale` | | MoE (0 experts = dense) | 256, 8 |
| `expert_feed_forward_length` | u32 or u32[] | expert width (layer 0's value is used) | 512 (scalar) |
| `expert_shared_feed_forward_length` | u32 | shared expert width | 512 |
| `attention.layer_norm_rms_epsilon` | f32 | every RMS norm (hyper-connection, q/k, ssm, PLE, indexer, L2 eps) | 1e-6 |
| `rope.dimension_sections` | i32[4] | required | [11, 11, 10, 0] |
| `rope.dimension_count`, `rope.freq_base` | | partial rotary | 64, 1e7 |
| `ssm.conv_kernel`, `ssm.inner_size`, `ssm.state_size`, `ssm.time_step_rank`, `ssm.group_count` | u32 | taps, Hv x d, d, Hv, Hk; all required non-zero | 4, 4096, 128, 32, 16 |
| `attention.recurrent_layers` | bool[] | per block | layers 3, 7, ..., 39 and the MTP layer are attention |
| `full_attention_interval` | u32 | fallback | 4 |
| `hyper_connection.count` | u32 | hc, > 1 | 4 |
| `hyper_connection.low_rank` | u32 | lr, > 0 | 256 |
| `attention.indexer.head_count` | u32 | indexer query heads | 4 |
| `attention.indexer.key_length` | u32 | idx_dim | 128 |
| `attention.indexer.top_k` | u32 | cell budget, a multiple of the ratio | 2048 |
| `attention.compress_ratios` | u32[] | per block: 0 on DeltaNet layers, kpool on attention layers and MTP | 4 |
| `ple.layers` | u32[] | 0-based PLE layer; only one supported; absent = no PLE | [1] |
| `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel` | u32 | ngram 2..8, heads <= 64 | 3, 8, 4 |
| `ple.eos_token_id`, `ple.image_token_id` (optional) | u32 | hash reset; image stand-in | 248044, 248056 |
| `embedding_length_per_layer_input` | u32 | table row width (ple_head_dim) | 128 |
| `ple.layer_multipliers` | u64[] (>= ngram_size) | hash multipliers (about 45 bits) | [23703573157769, 20109073645365, 8052911324071] |
| `ple.head_offsets`, `ple.head_vocab_sizes` | u64[] (>= heads) | row range of each head; must fit int32 | 16 heads of about 10M rows |
| `tokenizer.ggml.pre` | str | | `qwen4` |

Defined nearby but not read by `qwen4exp`: `hyper_connection.sinkhorn_iterations/epsilon/magnitude`, `attention.indexer.kpool*`, `block_size`.

Tokens: eos 248046 (`<|im_end|>`), pad 248044; HF's config has bos = eos = 248044, which is also `ple.eos_token_id`.

### Qwen4 tensors
`hc_dim = hc x n_embd`. Global:

| Tensor | Shape | 35B-A3B (bartowski Q4_K_M) |
|---|---|---|
| `token_embd` | {n_embd, n_vocab} | |
| `output` (optional, else tied) | {n_embd, n_vocab} | Q8_0, not tied |
| `output_hc_norm` | {n_embd, hc}, may be stored flat | F32 |
| `output_hc_down` / `output_hc_up` | {hc_dim, lr} / {lr, hc_dim} | BF16 |
| `per_layer_token_embd` | {ple_head_dim, n_rows}, n_rows >= max(offset + vocab) | [128, 160003584] Q5_0, 14.08 GB |
| `per_layer_token_embd.scale` (optional) | {1} F32, when the table is FP8 (type 43) | absent |

Every block `blk.N.`:

| Tensor | Shape | 35B-A3B |
|---|---|---|
| `hc_attn_norm`, `hc_ffn_norm` | {n_embd, hc}, gamma `1 + w` | F32, flat [8192] |
| `hc_attn_up`, `hc_ffn_up` | {lr, hc_dim} | [256, 8192] Q8_0 |
| `hc_attn_down_inject`, `hc_ffn_down_inject` | {hc_dim, lr + hc}, or `hc_*_down` {hc_dim, lr} + `hc_*_inject` {hc_dim, hc} | merged [8192, 260] Q8_0 |
| `ffn_gate_inp` | {n_embd, n_expert} | F32 |
| `ffn_gate_up_exps`, or `ffn_gate_exps` + `ffn_up_exps` | {n_embd, 2 n_ff_exp, n_expert}, or 2 x {n_embd, n_ff_exp, n_expert} | gate Q4_K; up and down mix Q4_K, Q6_K, Q8_0 |
| `ffn_down_exps` | {n_ff_exp, n_embd, n_expert} | |
| `ffn_gate_inp_shexp` | {n_embd} | 1-D |
| `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` | {n_embd, n_ff_shexp} x 2, {n_ff_shexp, n_embd} | |
| `ffn_gate`, `ffn_up`, `ffn_down` | dense variant only | |

DeltaNet blocks add `attn_qkv_gate` {n_embd, 2 key_dim + 2 value_dim} (or `attn_qkv` + `attn_gate`), `ssm_conv1d` {conv_kernel, 2 key_dim + value_dim}, `ssm_dt.bias` {Hv}, `ssm_a` {Hv} (no suffix, already `-exp(A_log)`), `ssm_beta_alpha` {n_embd, 2 Hv} (or `ssm_beta` + `ssm_alpha`), `ssm_norm` {d}, `ssm_out` {value_dim, n_embd}. In the 35B: `attn_qkv_gate` Q8_0, `ssm_beta_alpha` F32.

Attention blocks add `attn_q` {n_embd, 2 head_dim n_head} ([2048, 8192] in the 35B), `attn_k`, `attn_v` {n_embd, head_dim n_head_kv}, `attn_output` {head_dim n_head, n_embd}, `attn_q_norm`, `attn_k_norm` {head_dim}, `indexer.q_proj` {n_embd, n_idx_head idx_dim}, `indexer.k_proj` {n_embd, idx_dim} (BF16 in the 35B), `indexer.q_norm`, `indexer.k_norm` {idx_dim} (gammas `1 + w`). The loader also accepts a fused `attn_qkv` here, but the graph reads `wq/wk/wv`, so separate tensors are what works.

The PLE block adds `ple_key` {n_embd, hc_dim}, `ple_value` {n_embd, n_embd} (Q8_0), `ple_norm_key`, `ple_norm_query`, `ple_norm_conv` {n_embd, hc}, `ple_conv1d` {conv_kernel, 1, hc_dim}, stored squeezed 2-D ([4, 8192] F16).

The MTP block (`blk.{n_layer}`) adds `nextn.eh_proj` {2 n_embd, n_embd}, `nextn.enorm` {n_embd}, `nextn.hnorm` {hc_dim}, `nextn.hc_head_norm` {n_embd, hc}, `nextn.hc_head_down` {hc_dim, lr}, `nextn.hc_head_up` {lr, hc_dim}.

HF name mapping: `gguf-py/gguf/tensor_mapping.py` (`attn_hyper_connection.hc_norm / input_mix_weight_down / input_mix_weight_up / block_inject_weight`, `mlp_hyper_connection.*`, `hyper_connection_mixer.*`, `ple.key_proj`, ...).

**Quantization.** llama-quantize keeps the hyper-connection up/down matrices, `attn_qkv_gate`, `ple_key` and `ple_value` in Q8_0; the indexer projections and the output mixer in BF16; the norms, `ssm_beta_alpha` and `ffn_gate_inp` in F32; `ple_conv1d` in F16. ggml-org's files keep `hc_*`, `ssm_beta/alpha` and `ple_conv1d` in BF16; their first upload reported 25-29% lower KL for under 1% of size, so these small tensors are quantization-sensitive. FP8 (type 43) and NVFP4 (40) tensors with `.scale` companions exist only in checkpoints converted without requantization.

### Qwen4-35B-A3B
HF `config.json` (text_config), as far as the GGUF does not already say it:
- 40 layers, `layer_types` 10 x [linear_attention x 3, full_attention]; `tie_word_embeddings` false.
- DeltaNet: 16 key heads, 32 value heads, head dims 128, conv 4, `mamba_ssm_dtype` float32.
- Indexer: `indexer_n_heads` 4, `indexer_kv_heads` 1, `indexer_head_dim` 128, budget 2048, compress ratio 4.
- PLE: `ple_layer_ids` [2] (1-based, so GGUF layer 1), `ngram_vocab_size_base` 10000000, `make_ngram_vocab_size_divisible_by` 512, `ple_embed_dim` 2048 (16 rows of 128 per token), `split_ngram_parts` 128.
- MTP: 1 layer (`full_attention`), no dedicated embeddings.
- Special ids: image 248056, video 248057, vision start / end 248053 / 248054.
- Vision tower: 27 blocks, width 1152 (see [Image input](#image-input-vision-encoder)).
- The tiny test checkpoint `tiny-random/qwen4-moe` names its QSA layers `indexed_attention`; the converter only tests for `linear_attention`, so both names work.

Sizes: the routed experts are 40 x 256 x 3 x 2048 x 512 = 32.2B parameters (about 92% of the 35B), the same per-token expert work as Qwen3.5-35B-A3B. The n-gram table is 16 heads x about 10M rows x 128 = 20.5B parameters (40.96 GB in BF16); its 128-wide rows rule out K and IQ types, so every file stores it in a 32-element type (Q4_0 to Q8_0 or IQ4_NL), which keeps even the 1-bit files above 20 GB.

| Repo | Layout | Table type | MTP |
|---|---|---|---|
| bartowski `Qwen4-35B-A3B-GGUF` | single file per quant (Q4_K_M 37.31 GB, IQ1_M 21.80 GB) | Q5_0 in Q4_K_M | embedded |
| ggml-org `Qwen4-35B-A3B-GGUF` | 3 shards per quant (Q2_K 27.86, Q4_K_M 32.90, Q8_0 49.0 GB) | IQ4_NL | separate file (BF16 / Q8_0 / Q4_0) |
| unsloth `Qwen4-35B-A3B-GGUF` | sub-folders per quant, n-gram tables also as separate `engram/` files | per quant | embedded |

### State in llama.cpp
`llama_memory_hybrid_idx` is the hybrid memory (KV for attention layers, recurrent cache for DeltaNet layers) plus a cache of indexer rows.

| State | Where | Size per sequence | Kind |
|---|---|---|---|
| K, V | attention layers | `n_ctx x n_head_kv x head_dim x 2` | positional |
| Indexer rows `[k_raw \| pooled]` | QSA layers, same cell index as the KV cache | `n_ctx x 2 x idx_dim` | raw keys positional, pooled keys derived |
| DeltaNet conv history and state | DeltaNet layers | as Qwen3.5 | recurrent |
| PLE conv history | the PLE layer | `(K - 1) x ngram_size x hc x n_embd` fp32 | recurrent |
| Previous ids for the hash | read back from the KV cells | ngram_size - 1 tokens | |

- `rs_replay` covers QWEN4EXP; the PLE conv history uses the same window + pending layout (`build_conv_state_replay`).
- Prompt reuse goes through the server's context checkpoints, as for Qwen3.5.
- The MTP context has its own memory with the MTP block's attention and indexer only.
- llama.cpp rejects an FP8 KV cache for this arch.

### llama.cpp, ds4 and DirectLLM
ds4's Qwen4 math matches llama.cpp's, and DirectLLM follows both:

| Part | ds4 | Agreement |
|---|---|---|
| Hyper-connections | `qwen4_ref_hc_mix` :70618, `hc_combine` :70648 | same; the head is a mixer without inject, then `output` |
| Gated DeltaNet | :70737 | same, sigmoid output gate, value head j reads key head `j % Hk` |
| QSA selection | `qwen4_ref_select` :70804 | same pools, pooled key, score, top 512 + tail; dense up to 2050 |
| PLE | `qwen4_ple_step` :70657, `qwen4_ref_ple` :70679 | same hash, EOS cut, gate, dilated conv; on layer 1 before its attention mixer |
| MTP | `qwen4_ref_mtp` :71022 | same |
| Template | :46121-46177 | same |

Differences, none of which change results for a sequence that starts at position 0:
- **QSA score scale**: ds4 does not divide by sqrt(128); the scale is monotonic, so the top-k is the same.
- **QSA tail**: llama.cpp counts `(p - pos_min + 1) % 4`, ds4 `(p + 1) % 4` from position 0.
- **QSA ties**: many relu scores are 0, so ties are common. ds4 keeps the lower pool index (strict `>` on the CPU, an exact radix select on the float bits on the GPU, `ds4_qwen4_index.cuh:22-70`); `ggml_top_k` leaves tie order to the backend. DirectLLM keeps the lower index.
- **Batch split** (llama.cpp #33751): llama.cpp selects pools per micro-batch, so its sparse logits can depend on `-ub`. ds4 forces one chunk shape and found chunk 128 and 2048 byte-identical; DirectLLM selects per token (`BatchSplitDoesNotChangeTheLogits`).

ds4 refuses bartowski's Q4_K_M: its dense weights must be Q8_0, Q4_0, F16, BF16 or F32 (this file has Q4_K, Q5_K, Q6_K), and its n-gram table must be BF16 and the last tensor of the file. ds4 reads the table without the mmap: one 256-byte `pread` per BF16 row, `FADV_RANDOM`, no row cache, batches of 256 rows or more sorted, deduplicated and read by 16 threads; prefill gathers every 8192 tokens with a prefetch thread.

GPU kernel counterparts in ds4 (`ds4_qwen4_cuda.cuh` lines; the ROCm port has the same):

| Part | ds4 | Note |
|---|---|---|
| Mixer norm | `hc_norm` :1691 | also computes the inject dots |
| Low rank, mix | `hc_lo` :1800, `hc_mix` :1752, `hc_rows` :1805 | `hc_mix` fuses silu(lo / hc), the up projection and the mix |
| Combine | `hc_combine` :1791, `moe_reduce` :648 | the MoE reduction (routed + shared) is fused with the combine in decode |
| Pooled key | `block_key` :77 | fp16 |
| Score, select | `idx_score` :95, `idx_select` (`ds4_qwen4_index.cuh:26-70`), `idx_expand` :121 | exact radix select, ties to the lower pool |
| Sparse attention | `attention` :132 | |
| DeltaNet output gate | `gdn_out` :1893 | |
| N-gram gate, conv | `ngram_gate` :1902, `ngram_conv` :1928 | the history is the last 9 rows |

strata's GLM sparse prefill is prior art for long sparse prefill: its indexer also has top_k 2048 (dense below it), it groups rows whose selections overlap and expands the union of each group once, and group fragmentation was its bottleneck (126x more expansion at 8K than at 2.6K). QSA's K/V are not latent, so only the grouping and the page-level union carry over.

### Qwen4 parity yardsticks
Precision differences against llama.cpp's CPU build:
- llama.cpp rounds the activations of BF16 matmuls (indexer projections, output mixer) to BF16; DirectLLM keeps them in fp32.
- For an F16 conv kernel (`ple_conv1d`) llama.cpp rounds the inputs to f16; DirectLLM does the same. BF16 taps DirectLLM widens to fp32 and keeps the inputs in fp32.
- On Q8_0 weights llama.cpp quantizes the activations to Q8_0 (DirectLLM's CPU path too; its GPU path keeps fp32), and random weights amplify that.
- In long runs the rest of the gap is the fp16 indexer cache flipping near-tied pools.

| Model / reference | Positions | Mean KL | Median KL | Max KL | Top-1 |
|---|---|---|---|---|---|
| tiny without PLE, CPU vs llama.cpp, c256 | 254 | 5.2e-8 | 1.3e-8 | 2.2e-6 | 100% |
| tiny without PLE, CPU vs llama.cpp, c3072 (sparse from 2051), batch 512 | 1535 | 2.7e-6 | 2.2e-7 | 3.5e-4 | 99.93% |
| tiny with PLE, CPU vs transformers (fp32 eager), c256 | 254 | ≈0 | ≈0 | 2.0e-6 | 100% |
| tiny with PLE, CPU vs transformers, c3072 | 1535 | 2.2e-6 | 1.7e-7 | 1.7e-4 | 99.80% |
| 35B-A3B Q4_K_M, CPU vs llama.cpp, c256 | 127 | 3.4e-2 | 2.7e-4 | 1.10 | 94.49% |
| **llama.cpp vs itself (`-ub` 32 vs 256), c256** | 127 | 1.6e-2 | 3.2e-4 | 0.21 | 95.28% |

The tiny model is `tiny-random/qwen4-moe` (8 layers, n_embd 8) converted to F32; its random `output.weight` is scaled x64 (`gen_qwen4_tiny.py`), since unscaled every logit is within 0.25 and KL means nothing. llama.cpp rejects its PLE tensors (the n-gram embedding is 16 wide and n_embd 8), so it is compared with llama.cpp without PLE and with transformers with it. The GPU figures (tiny-wide model and the 35B) are under [Qwen4](design.md#qwen4).

The 35B is sensitive: llama.cpp against itself with another micro-batch already reaches a mean KL of 1.6e-2. bartowski's perplexity table (wiki.test, against BF16) shows the same: Q8_0 agrees on the top token 93.2% of the time (mean KL 0.0287), Q4_K_M 90.4% (0.0586), so top-1 is a noisy metric for this model.

## Image input (vision encoder)

llama.cpp commit `42db93ea2`: `tools/mtmd/models/qwen3vl.cpp`, `mtmd-graph.cpp`, `mtmd-model.cpp`, `mtmd-image.cpp` (`calc_size_preserved_ratio`, Pillow resampling), `mtmd.cpp` and `mtmd-helper.cpp` (markers, decoder positions); ds4 `qwen4_mrope_pos`. DirectLLM's side is [Image input](design.md#image-input).

### mmproj
Qwen3.5 (every size) and Qwen4 are natively multimodal. Their vision weights are never in the community GGUFs: llama.cpp converts them to a separate mmproj GGUF (`general.architecture = clip`, `general.type = mmproj`, `clip.projector_type = qwen3vl_merger`). (ds4's own Qwen4 GGUFs append a vision GGUF to the language model file.) Qwen3-VL is a different text architecture (`qwen3vl`, deepstack features added inside the LLM).

Qwen3.5 and Qwen4 mmprojs share the projector, tensor names and graph; Qwen4's tower is the Qwen3.5-35B-A3B one (same dims, 334 tensors).

| clip key | Qwen3.5-0.8B | Qwen3.5-35B-A3B / Qwen4-35B-A3B |
|---|---|---|
| `vision.block_count` | 12 | 27 |
| `vision.embedding_length` | 768 | 1152 |
| `vision.attention.head_count` (head dim) | 12 (64) | 16 (72) |
| `vision.feed_forward_length` | 3072 | 4304 |
| `vision.patch_size`, `spatial_merge_size` | 16, 2 | 16, 2 |
| `vision.projection_dim` (= LLM n_embd) | 1024 | 2048 |
| `vision.image_size` (position grid) | 768 (48 x 48 = 2304 rows) | 768 |
| `image_mean`, `image_std` | 0.5, 0.5 | 0.5, 0.5 |
| `attention.layer_norm_epsilon` | 1e-6 | 1e-6 |
| `use_gelu` | true (tanh form, HF `gelu_pytorch_tanh`) | true |
| `is_deepstack_layers` | all false | all false |
| Types (ggml-org Q8_0) | Q8_0 matrices; F32 norms, biases, patch, positions | Q8_0, but `ffn_down` F16 (4304 is not a multiple of 32) |

Neither mmproj stores min / max pixels. ggml-org's Q8_0 mmprojs: Qwen3.5-0.8B 115.9 MB, Qwen4-35B-A3B 614.2 MB.

### Encoder
Tensors: `v.patch_embd.weight` and `v.patch_embd.weight.1` (F32 `[16, 16, 3, n]`, the two temporal halves of HF's Conv3d), `v.patch_embd.bias`, `v.position_embd.weight` `[n, 2304]`; per block `v.blk.N.{ln1,ln2}.{weight,bias}`, `attn_qkv.{weight,bias}` `[n, 3n]`, `attn_out`, `ffn_up`, `ffn_down` (each with bias); `v.post_ln.{weight,bias}`; the merger `mm.0` `[4n, 4n]` and `mm.2` `[4n, n_embd_llm]` (with biases).
```
patches = conv2d(img, W0, stride 16) + conv2d(img, W1, stride 16)   # a still image is both temporal frames
          reordered into 2x2 merge blocks: token (ty, tx, dy, dx) = patch (2ty+dy, 2tx+dx)
x       = patches + patch_bias + pos_embd           # 48x48 table resized to h x w, reordered the same way
for each block:
    h  = layernorm(x) * ln1.w + ln1.b
    q, k, v = split(h · Wqkv + bqkv)                # heads of d = n / n_head
    q, k = rope2d(q, k)                             # (y, x) of each patch
    x += attention(q, k, v) · Wo + bo              # full, non-causal, scale 1/sqrt(d)
    h  = layernorm(x) * ln2.w + ln2.b
    x += gelu(h · Wup + bup) · Wdown + bdown
x   = layernorm(x) * post_ln.w + post_ln.b
m   = reshape(x, [n_patches / 4, 4n])              # the 4 patches of a merge block, (dy, dx) order
out = gelu(m · W0 + b0) · W2 + b2                   # [n_tokens, n_embd_llm]
```
- **No window attention and no deepstack**: Qwen2.5-VL's windowed layers are not in this projector, and every deepstack flag is false, so the output is the merger's alone.
- **2D RoPE** (`ggml_rope_multi`, `GGML_ROPE_TYPE_VISION`, sections d/4 each, base 10000): pairs are (i, i + d/2) for i < d/2. Pairs i < d/4 rotate by `y * 10000^(-4i/d)`, pairs d/4 <= i < d/2 by `x * 10000^(-4(i - d/4)/d)` (theta restarts at the second section). This is HF's `rotate_half` with `cat(h_freqs, w_freqs)`.
- **Position table**: the 2304 rows are a 48 x 48 grid (row-major, y then x), resized with `ggml_interpolate` bilinear and align corners: `src = dst * (in - 1) / (out - 1)`, neighbours clamped (HF's `fast_pos_embed_interpolate` uses the same `linspace(0, 47, h)`).
- **GELU**: llama.cpp's CPU backend reads the tanh GELU from an fp16 table (`GGML_GELU_FP16`), so its values are rounded to fp16; one source of the parity tolerance.
- **Debug dumps**: `llama-mtmd-cli` with `MTMD_DEBUG_EMBEDDINGS=<file>` writes the encoder output `[n_tokens][n_embd]` (int32 header); `llama-mtmd-debug` traces layer by layer.

### Preprocessing
`mtmd_image_preprocessor_qwen3vl` (images take the `dyn_size` path):
1. **Decode** to 8-bit RGB (stb_image; alpha dropped, no EXIF rotation).
2. **Size** (`calc_size_preserved_ratio`, transformers' `smart_resize`), factor f = patch x merge = 32: `w' = max(f, round(w/f) * f)` with round half to even, same for h. If `w'h' > max_pixels`: `beta = sqrt(h w / max_pixels)`, `h' = max(f, floor(h / beta / f) * f)`, same for w. Else if `w'h' < min_pixels`: `beta = sqrt(min_pixels / (h w))`, `h' = ceil(h * beta / f) * f`, same for w. Example: 480 x 128 becomes 992 x 288 (279 tokens).
3. **Limits**: llama.cpp min 8, max 2116 (46 x 46) tokens, set by `--image-min-tokens` / `--image-max-tokens` (pixels = tokens x 1024). HF's processor for Qwen3.5: `shortest_edge` 65536 pixels (64 tokens), `longest_edge` 16777216 (16384 tokens).
4. **Resize** with Pillow's separable bicubic (a = -0.5, support 2 x scale when downsampling, 22-bit fixed-point weights, horizontal pass then vertical, each rounded and clamped to 8 bits), no padding.
5. **Normalize**: `(v / 255 - 0.5) / 0.5`, interleaved RGB.

Token count: `(w'/32) x (h'/32)`; 448 x 448 gives 196 tokens, 1472 x 1472 gives 2116.

### Splicing and M-RoPE positions
- **Template.** An image content part renders as `<|vision_start|><|image_pad|><|vision_end|>` (Qwen3.5 optionally prefixes `Picture N: ` with `add_vision_id`; system messages may not hold images), and the processor repeats `<|image_pad|>` once per merged token. Ids: `<|vision_start|>` 248053, `<|vision_end|>` 248054, `<|image_pad|>` 248056, `<|video_pad|>` 248057. Qwen3.5 trims a user message's rendered content, markers included, as a whole. Qwen4's template also has audio placeholders (`<|audio_start|><|audio_pad|><|audio_end|>`).
- **Embeddings.** mtmd feeds `<|vision_start|>`, then the image rows as an embedding batch, then `<|vision_end|>`. Equivalent: embed every id and overwrite the `<|image_pad|>` rows with the encoder output in row-major order over the merged grid. Image tokens are causal for Qwen (`mtmd_decode_use_non_causal` is false).
- **Positions** (HF `get_rope_index`, `mtmd_image_tokens_get_decoder_pos`, ds4 `qwen4_mrope_pos`). Text has t = h = w = p. An image starting when the counter is P gets, for merged token k of a W x H grid, `t = P, h = P + k / W, w = P + k % W`; the counter then advances by max(W, H), so the next text token is at P + max(W, H). After an image a token's position is its cache index minus `W H - max(W, H)` per image: llama.cpp keeps a 4-component position per KV cell, ds4 keeps the delta with its snapshots.
- **Qwen4.** QSA ropes each pooled key with the M-RoPE position of the pool's first member (`new_pool_pos`); the n-gram hash uses `ple.image_token_id` at image positions, which is 248056, the pad id, so a token log holding the pad ids hashes the same. The image rows go into every hyper-connection stream.
- **Prefix reuse.** Two images of the same size give the same run of pad ids. llama.cpp's server compares chunk ids (the bitmap id, an FNV hash of the pixels); ds4 includes the image bytes in its cache keys.

### Encoder parity
Cosine per output token against `MTMD_DEBUG_EMBEDDINGS` (Qwen3.5-0.8B Q8_0 mmproj, 256..2116 tokens on both sides):

| Image | Size | Mean | Median | Min |
|---|---|---|---|---|
| stripes | 448 x 640 | 0.9954 | 0.9994 | 0.82 |
| hello | 992 x 288 | 0.9966 | 0.9992 | 0.93 |
| shapes | 640 x 448 | 0.9981 | 0.9997 | 0.87 |

The low tokens are numerically sensitive: llama-mtmd-cli with and without flash attention differs by as much (min 0.71, mean 0.9958). Layer traces against `llama-mtmd-debug` on 64, 256 and 768 pixel inputs match block by block. With the F16 mmproj the GPU encoder, the CPU encoder and mtmd agree to cosine 1.0000. End to end, Qwen3.5-0.8B and Qwen4-35B-A3B give the answers llama-mtmd-cli gives on the test images ("HELLO 123", a red circle and a blue square, a red top stripe).
