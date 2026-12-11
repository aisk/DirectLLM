# llama.cpp reference notes (GGUF, quants, Qwen3, tokenizer, sampling)

> **Status (2026-12-11):** Reference notes; still accurate for the GGUF format, the block layouts listed, Qwen3 and the qwen2 BPE tokenizer. They do not cover the types and families added later (Q2_K, Q3_K, the IQ types, MXFP4; qwen35, qwen4exp, qwen2, llama, granite): see `docs/design.md` and the other research notes.

Paths are relative to `C:\Users\asaka\Source\llama.cpp`.

## 1. GGUF format
Little-endian. Header: magic "GGUF", u32 version (3), i64 n_tensors, i64 n_kv (`ggml/include/gguf.h`, parser `ggml/src/gguf.cpp:442-810`).
- KV: key string, i32 value type, value. String = u64 len + bytes (no NUL). Array = i32 elem type, u64 count, elems.
- Value types: 0 U8, 1 I8, 2 U16, 3 I16, 4 U32, 5 I32, 6 F32, 7 BOOL(1B), 8 STRING, 9 ARRAY, 10 U64, 11 I64, 12 F64.
- Tensor info: name, u32 n_dims (<=4), i64 ne[n_dims] (rest = 1), i32 ggml type, u64 offset (relative to data section).
- `general.alignment` (u32 power of 2) default 32. data_start = PAD(pos after tensor infos, alignment). Tensor bytes at data_start + offset.
- ggml types: F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, Q8_K=15, BF16=30.
- ne[0] is the contiguous dim; quant blocks run along ne[0]. nb[1] = type_size * ne[0]/blck.
- Weights are `{n_in, n_out}` => memory is row-major [n_out][n_in] (like torch Linear.weight). y[o] = sum_i W[o,i] x[i]; each output row is contiguous blocks.
- Experts: `ffn_gate_exps {n_embd, n_ff_exp, n_expert}`: expert e at byte offset e*nb[2].
- `token_embd {n_embd, n_vocab}`: row t contiguous (get_rows).

## 2. Block layouts (ggml-common.h, ggml-quants.c)
QK_K=256, K_SCALE_SIZE=12. half = IEEE fp16. BF16 -> f32: bits << 16.

| Type | Bytes/block (elems) | Layout | Dequant |
|---|---|---|---|
| Q4_0 | 18 (32) | half d; u8 qs[16] | y[j]=((qs[j]&0xF)-8)*d; y[j+16]=((qs[j]>>4)-8)*d |
| Q4_1 | 20 (32) | half d; half m; u8 qs[16] | y[j]=(qs[j]&0xF)*d+m; y[j+16]=(qs[j]>>4)*d+m |
| Q5_0 | 22 (32) | half d; u8 qh[4]; u8 qs[16] | see below, -16, *d |
| Q5_1 | 24 (32) | half d; half m; u8 qh[4]; u8 qs[16] | see below, *d+m |
| Q8_0 | 34 (32) | half d; i8 qs[32] | y=qs*d |
| Q4_K | 144 (256) | half d; half dmin; u8 scales[12]; u8 qs[128] | below |
| Q5_K | 176 (256) | half d; half dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] | below |
| Q6_K | 210 (256) | u8 ql[128]; u8 qh[64]; i8 scales[16]; half d | below |
| Q8_K | 292 (256) | float d; i8 qs[256]; i16 bsums[16] | activations only |

Q5_0/Q5_1 (qh as LE u32):
```c
xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
xh_1 = ((qh >> (j + 12))     ) & 0x10;
x0 = ((qs[j] & 0x0F) | xh_0) - 16;   // Q5_1: no -16, then *d + m
x1 = ((qs[j] >>   4) | xh_1) - 16;
y[j] = x0*d; y[j+16] = x1*d;
```

```c
static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
        *m = (q[j+4] >>  4) | ((q[j-0] >> 6) << 4);
    }
}
// Q4_K
for (int i = 0; i < nb; i++) {
    const uint8_t * q = x[i].qs;
    const float d = fp16(x[i].d), min = fp16(x[i].dmin);
    int is = 0; uint8_t sc, m;
    for (int j = 0; j < QK_K; j += 64) {
        get_scale_min_k4(is + 0, x[i].scales, &sc, &m); const float d1 = d * sc, m1 = min * m;
        get_scale_min_k4(is + 1, x[i].scales, &sc, &m); const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l]  >> 4) - m2;
        q += 32; is += 2;
    }
}
// Q5_K
for (int i = 0; i < nb; i++) {
    const uint8_t * ql = x[i].qs; const uint8_t * qh = x[i].qh;
    const float d = fp16(x[i].d), min = fp16(x[i].dmin);
    int is = 0; uint8_t sc, m; uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < QK_K; j += 64) {
        get_scale_min_k4(is + 0, x[i].scales, &sc, &m); const float d1 = d * sc, m1 = min * m;
        get_scale_min_k4(is + 1, x[i].scales, &sc, &m); const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l]  >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;   // qh not advanced
    }
}
// Q6_K
for (int i = 0; i < nb; i++) {
    const float d = fp16(x[i].d);
    const uint8_t * ql = x[i].ql; const uint8_t * qh = x[i].qh; const int8_t * sc = x[i].scales;
    for (int n = 0; n < QK_K; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l/16;
            const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l +  0] = d * sc[is + 0] * q1;  y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;  y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}
```

## 3. Qwen3 / Qwen3MoE (src/models/qwen3.cpp, qwen3moe.cpp)
Tensors (.weight): token_embd, output_norm, output (optional => tied to token_embd); blk.N.{attn_norm, attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm, ffn_norm}; dense: ffn_gate/up/down; MoE: ffn_gate_inp {n_embd,n_expert}, ffn_gate_exps/ffn_up_exps {n_embd,n_ff_exp,n_expert}, ffn_down_exps {n_ff_exp,n_embd,n_expert}. No biases. q/k norm weights are {head_dim}, shared across heads.

Metadata (prefix qwen3 / qwen3moe): block_count, context_length, embedding_length, feed_forward_length, attention.head_count, attention.head_count_kv, attention.key_length (head_dim, read it; 128), attention.value_length, attention.layer_norm_rms_epsilon, rope.freq_base (1e6), rope.dimension_count, expert_count, expert_used_count, expert_feed_forward_length (fallback n_ff/n_expert_used).

RoPE NEOX: pair i with i+d/2. th = pos * base^(-2i/d); out[i]=x0 cos - x1 sin; out[i+d/2]=x0 sin + x1 cos.

Layer: h=rms(x)*attn_norm; Q,K,V; per-head RMS QK-norm (before RoPE); RoPE Q,K; attention scale 1/sqrt(head_dim), causal, GQA; Wo; residual; h=rms(x)*ffn_norm; FFN down(silu(gate h)*(up h)); residual. Final rms*output_norm, logits=output·x. RMS: x/sqrt(mean(x^2)+eps)*w.

MoE: logits=gate_inp·h; probs=softmax over all experts; top-k by prob; weights normalized by their sum (clamp >= 6.1035e-5); out = sum w_k * down_e(silu(gate_e h)*up_e h).

## 4. Tokenizer (gpt2 BPE, pre=qwen2)
Regex (llama-vocab.cpp:395-401):
```
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```
Byte->unicode (GPT-2): bytes 0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF map to themselves; the rest in ascending order map to 256+n (space -> U+0120, \n -> U+010A).
Merges `tokenizer.ggml.merges` "A B" (split at first space after first char); rank = index, lower first. BPE: bigram priority queue, pop lowest rank, skip stale. Unknown symbols fall back to byte tokens.
Token types: 0 undef, 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte. Special-token partition: split raw text on exact matches of CONTROL/USER_DEFINED token texts before regex.
Ids from tokenizer.ggml.{bos,eos,eot,padding}_token_id; EOG also includes <|im_end|>, <|endoftext|>. Typical: <|endoftext|>=151643, <|im_start|>=151644, <|im_end|>=151645.
Chat template (models/templates/Qwen-Qwen3-0.6B.jinja), ChatML:
```
<|im_start|>system\n{sys}<|im_end|>\n
<|im_start|>user\n{content}<|im_end|>\n
<|im_start|>assistant\n{content}<|im_end|>\n   (past <think> stripped)
<|im_start|>assistant\n
<think>\n\n</think>\n\n   (only if enable_thinking == false)
```

## 5. Sampling defaults (common/common.h)
temp 0.8, top_k 40, top_p 0.95, min_p 0.05, penalty_last_n 64, repeat 1.0, freq 0, present 0.
Order: penalties, (DRY), top_k, (typical), top_p, min_p, temperature, dist/greedy.
Repeat penalty: logit<=0 ? logit*=r : logit/=r; then logit -= count*freq + (count>0)*present.
