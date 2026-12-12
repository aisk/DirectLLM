# Qwen4 (`qwen4exp`) in llama.cpp: research for DirectLLM

> **Status (2026-12-11):** Everything this note leaves for later (sections 7 and 8) has shipped. Fused hyper-connection mixers: `hc_pre`/`hc_mixf`, plus the combine folded into `moe_combine` `HC`. GQA-grouped sparse prefill attention: `attn_group.hlsl`, `GpuKernels.SparseGroupAttention`. A Qwen4 CPU expert warmer: `ExpertWarmer` with the family's `IRouterInput`, `Cpu/RouterInput.cs`. The MTP head with speculative decoding: `GpuMtpHead`, `MtpSpeculator`, on by default. Tool calls: `Qwen4ChatTemplate`, `4d0609b`. Image input also shipped (vision.md). The speed figures in sections 7-8 predate these changes; `docs/design.md` has the current ones.

Sources: llama.cpp at `C:\Users\asaka\Source\llama.cpp`, commit `b40e0def7` (2026-12). Files read: `src/models/qwen4exp.cpp` (1518 lines, the whole model), `src/models/models.h:3141`, `src/models/delta-net-base.cpp`, `src/llama-arch.cpp/.h`, `src/llama-model.cpp`, `src/llama-hparams.h/.cpp`, `src/llama-memory-hybrid-idx.h/.cpp`, `src/llama-memory-recurrent.cpp`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `src/llama-vocab.cpp`, `ggml/include/ggml.h`, `ggml/src/ggml-cpu/ops.cpp`, `conversion/qwen4exp.py`, `conversion/qwen.py`, `gguf-py/gguf/constants.py`, `tensor_mapping.py`, `gguf_writer.py`, `tests/test-backend-ops.cpp`, `tests/test-llama-archs.cpp`, `models/templates/Qwen4-35B-A3B.jinja`, and the git history of `qwen4exp.cpp`.

**No Qwen4 GGUF was available locally** (`d:\downloads` has only Qwen3 / Qwen3.5 files) when sections 1-6 were written, so every concrete dimension in them is either read from code, or marked *(inferred)* when it comes from test fixtures or commit messages. **Section 7 answers the open questions** from bartowski's Qwen4-35B-A3B Q4_K_M and tiny-random/qwen4-moe, with DirectLLM's CPU implementation and its parity. ds4 and strata are cross-checked in [qwen4-ds4.md](qwen4-ds4.md).

Naming: the architecture string is `qwen4exp`. It was added for "Qwen3.8-Flash-Next" (#27742, 2026-08-27) and PR #33626 "model: qwen4" (2026-12-03) mapped the released HF classes `Qwen4ForCausalLM`, `Qwen4MoeForCausalLM` (and the `...ForConditionalGeneration` ones) onto the same arch (`conversion/qwen4exp.py:17-19`). There is no separate `qwen4.cpp` / `qwen4moe.cpp`; dense and MoE share `qwen4exp`.

## 1. Architecture as implemented

Converter docstring (`conversion/qwen4exp.py:22-27`): "Shares the Qwen3.5 gated delta net and interleaved mrope, and adds three things: hyper-connections in place of every layer norm, QSA sparse attention on the full attention layers, and PLE n-gram hash embeddings on a single layer."

```
e      = token_embd[tok]                              # [n_embd]
R      = repeat(e, hc)                                # [n_embd, hc]   the residual is hc parallel streams
for layer l in 0 .. n_layer-1:
    if is_ple(l):  R = ple(R, ngram_rows(tokens))     # one layer only; needs its own conv history
    x, inj = hc_mix(R, hc_attn_*)                     # x [n_embd], inj [hc]
    y      = is_recr(l) ? gated_delta_net(x) : gated_attention_qsa(x)
    R      = hc_combine(R, y, inj)                    # R[:, s] += y * 2*sigmoid(inj[s])
    x, inj = hc_mix(R, hc_ffn_*)
    y      = n_expert == 0 ? swiglu_ffn(x) : moe(x) + shared_expert(x)
    R      = hc_combine(R, y, inj)
x, _   = hc_mix(R, output_hc_*)                       # the final mixer is the output norm
logits = output · x                                   # output tied to token_embd when absent
```
(main loop `qwen4exp.cpp:460-588`.)

### 1.1 Layer pattern
- `attention.recurrent_layers` (bool per block) decides; fallback: every layer except each `full_attention_interval`-th (default 4) is recurrent (`qwen4exp.cpp:151-159`). So the pattern is Qwen3.5's 3 GDN : 1 full attention.
- Model types: 40 trunk layers = `35B.A3B`, 48 = `A3B` (`qwen4exp.cpp:168-172`). 48 layers is Qwen3.8-Flash-Next (36 GDN layers per commit 749db7f03); 40 is the Qwen4-35B-A3B added by #33626 *(inferred from the type switch and the template name)*.
- `block_count` includes `nextn_predict_layers` MTP blocks after the trunk, as in Qwen3.5.
- There are **no** `attn_norm`, `post_attention_norm` or `output_norm` tensors (`gguf-py/gguf/constants.py:3951`, `qwen4exp.cpp:188`).

### 1.2 Hyper-connections ("hc", multi-stream residual)
The residual is `[n_embd, hc, n_tokens]` (`hc = hyper_connection.count`, must be > 1, `qwen4exp.cpp:45-54`). This is a *different* HC from DeepSeek-V4's (no sinkhorn, no comb matrix); it only reuses the `dsv4_hc_*` ggml ops and `hparams.dsv4_hc_mult`.

`build_hc_mix` (`qwen4exp.cpp:360-428`), per token:
1. Grouped RMSNorm: RMS over each stream's `n_embd` separately, times gamma `[n_embd, hc]` (the converter stored `1 + w`). Call it `xn` `[hc*n_embd]`.
2. `lo = silu((W_down · xn) / hc)` `[lr]`, `lr = hyper_connection.low_rank`.
3. `gate = W_up · lo` `[hc*n_embd]`.
4. `mixed[i] = (1/hc) * sum_s xn[i, s] * sigmoid(gate[i, s])` → `[n_embd]`: the block input. Note it is built from the *normalized* streams, so it replaces the pre-norm.
5. `inject = (W_inject · xn) / hc` `[hc]` (absent for the head mixer).
`W_down` and `W_inject` read the same input and are normally stored merged as `hc_*_down_inject` (rows `lr` then `hc`).

`build_hc_combine` (`qwen4exp.cpp:430-458`): `R[i, s] += y[i] * 2*sigmoid(inject[s])`. A zero injection is a plain residual add on every stream.

The head mixer (`output_hc_norm/down/up`) is step 1-4 only, then the LM head (`qwen4exp.cpp:576-587`).

### 1.3 Gated DeltaNet layers (the "SSM" part)
**Same recurrence as Qwen3.5, not Mamba2.** The `ssm.*` keys are the Qwen3-Next reuse of Mamba key names: `ssm.state_size` = head dim (k and v), `ssm.group_count` = key heads, `ssm.time_step_rank` = value heads, `ssm.inner_size` = value heads x head dim, `ssm.conv_kernel` = conv taps (`qwen4exp.cpp:232-238`, `conversion/qwen.py:462-466`). The graph class derives from `llm_build_delta_net_base` and calls the same `ggml_gated_delta_net_ext` op (`delta-net-base.cpp:36,267`; CPU kernel `ggml/src/ggml-cpu/ops.cpp:11294`):
```
S *= exp(g_t);  delta = beta_t (v_t - S^T k_t);  S += k_t delta^T;  o_t = S^T q_t / sqrt(d)
```
`build_layer_attn_linear` (`qwen4exp.cpp:1099-1229`) is line-for-line Qwen3.5: `qkv|z` projection (`attn_qkv_gate`), `beta|alpha` (`ssm_beta_alpha`), `beta = sigmoid`, `g = softplus(alpha + ssm_dt) * ssm_a`, causal depthwise conv over `2*key_dim + value_dim` channels + SiLU, L2 norm of q and k (`build_gdn_l2_norm`, `models.h:14`), recurrence, gated RMSNorm, `ssm_out`. Value heads are in the same tiled order (`h % Hk`), since the converter class inherits `_LinearAttentionVReorderBase`.

**The one numerical difference** (`qwen4exp.cpp:718-728`): the output gate is `rms_norm(o) * ssm_norm * sigmoid(z)`, where Qwen3.5 uses `silu(z)` (`qwen35moe.cpp:277`).

The input is the HC-mixed `x`, not `rms_norm(R) * attn_norm`.

### 1.4 Full-attention layers: gated attention + QSA
`build_layer_attn` (`qwen4exp.cpp:1022-1097`). The dense part is Qwen3.5's gated attention: `attn_q` is `[q | gate]` per head (twice as wide), `attn_q_norm` / `attn_k_norm` per head, IMROPE on q and k (`llama-model.cpp:4025`), GQA, `attn * sigmoid(gate)`, `attn_output`. Scale `1/sqrt(head_dim)`.

New: **QSA** (block-sparse attention through an indexer), active on a layer when `attention.compress_ratios[l] > 0` and the indexer tensors exist (`qwen4exp.cpp:1033`). `build_qsa_sel` (`qwen4exp.cpp:825-960`):
1. Raw indexer key per token: `k_raw = indexer.k_proj · x` `[idx_dim]` (`idx_dim = attention.indexer.key_length`). Stored un-normed and un-rotated in a side cache, one row per KV cell: `[k_raw | pooled slot]` (`2*idx_dim`).
2. Cells of a sequence are grouped, in sequence order, into **pools** of `kpool = compress_ratio` consecutive cells, starting at the sequence's first token (`indexer_kpool_by_order = true`, `qwen4exp.cpp:80-83`). All QSA layers must share one ratio (`qwen4exp.cpp:64-79`).
3. When a pool completes: `pooled = rope(rms_norm(mean(k_raw of the kpool members)) * indexer.k_norm, pos of the pool's first member)`, written to the pooled slot of one member row. Only the pools a ubatch completes (or that a sequence edit regrouped) are re-pooled.
4. Query: `q_idx = rope(rms_norm(indexer.q_proj · x) * indexer.q_norm, pos)` as `[idx_dim, n_idx_head]`.
5. Score per visible pool: `sum_h relu(q_idx[h] · pooled) / sqrt(idx_dim)` (`ggml_lightning_indexer` with all head weights equal, `qwen4exp.cpp:883-887`; CPU `ops.cpp:12721`). A pool is visible to a token when it ends at or before it (`llama-memory-hybrid-idx.cpp:937`).
6. Keep the top `indexer.top_k / kpool` pools (`ggml_top_k`), plus the **tail**: the up to `kpool - 1` most recent cells of the token's incomplete pool, itself included (`llama-memory-hybrid-idx.cpp:~975-1000`).
7. Ordinary dense GQA attention over the kept cells only: the selection becomes the mask (0 / -inf) and replaces the causal mask (`build_attn_qsa`, `qwen4exp.cpp:963-1020`); backends with sparse flash-attention gather just the `n_sel = top_k + kpool - 1` finite cells (`ggml_flash_attn_ext_set_n_kv_max`, `llama-graph.cpp:3265`).

*(Inferred from 5-6)*: while a sequence has at most `top_k / kpool` complete pools, i.e. roughly `n_ctx <= indexer.top_k`, every visible pool is picked and QSA equals dense causal attention exactly. The indexer only changes results on longer contexts.

The indexer rotates with the main RoPE parameters, so `idx_dim >= rope.dimension_count` (`tests/test-llama-archs.cpp:610`). The HF checkpoint has one `index_qk_proj`; the converter splits it into `indexer.q_proj` and `indexer.k_proj` (`conversion/qwen4exp.py:199-204`).

### 1.5 M-RoPE
`LLAMA_ROPE_TYPE_IMROPE` as Qwen3.5 (`llama-model.cpp:4018-4027`); `rope.dimension_sections` is required (4 entries, `qwen4exp.cpp:31`), the converter writes `[11, 11, 10, 0]` when the checkpoint omits it (`conversion/qwen.py:745`). `rope.dimension_count = head_dim * partial_rotary_factor (0.25)` (`conversion/qwen.py:476-478`). For text the Qwen3.5 analysis in `qwen35.md` (plain NEOX over the rotated dims) should carry over *(inferred; same code path)*.

### 1.6 MoE / FFN
`build_layer_ffn` (`qwen4exp.cpp:1231-1285`) is Qwen3.5-MoE's: softmax top-k routing (`ffn_gate_inp`), SwiGLU experts, normalized weights, `expert_weights_scale`, plus a shared expert gated by `sigmoid(ffn_gate_inp_shexp · x)` (one scalar per token). Expert weights may be the fused `ffn_gate_up_exps` or separate gate/up (`llama-model.cpp:4231`).
- `expert_feed_forward_length` may be a scalar **or a per-layer array** (`get_key_or_arr` into `n_ff_exp_arr`, `qwen4exp.cpp:27`), but the tensor loader uses `n_ff_exp()` = layer 0's value for every layer (`qwen4exp.cpp:229`), so as implemented the expert width is uniform.
- `n_expert == 0` selects a dense SwiGLU FFN (`ffn_gate/up/down`, added by #33626, `qwen4exp.cpp:301-306`): dense Qwen4 models exist *(inferred)*.

### 1.7 PLE: n-gram hash per-layer embedding
Present only when `ple.layers` exists; exactly one layer is supported, and it must be a recurrent layer (`qwen4exp.cpp:85-166`). #33626 made the converter tolerate a missing/empty `ple_layer_ids` (`conversion/qwen4exp.py:138`), so **some released Qwen4 configs may have no PLE at all** *(inferred)*.

Hash (host side, `qwen4exp.cpp:1287-1386`): for token at position p with predecessors `t[p-1] ..`, for each n-gram order `n = 2 .. ngram_size`:
```
mixed_n = (t[p]*m[0]) ^ (t[p-1]*m[1]) ^ ... ^ (t[p-n+1]*m[n-1])      # uint64, wrapping
row[h]  = mixed_n % head_vocab_sizes[h] + head_offsets[h]            # heads h of order n: (n-2)*heads_per_ngram ...
```
An EOS (`ple.eos_token_id`) among the predecessors cuts the window: it and everything before it read as EOS; missing predecessors (sequence start) read as EOS. Image/embedding positions hash `ple.image_token_id` (or EOS). `ple_n_heads = (ngram_size - 1) * heads_per_ngram` rows are gathered per token from one shared table `per_layer_token_embd` `[head_dim, n_rows]` and concatenated to `[head_dim * n_heads]`. *(Inferred from fixtures: Qwen4-Exp uses 16 rows of 160 = 2560 = n_embd per token, `tests/test-backend-ops.cpp:16127`.)* The table is loaded lazily (`TENSOR_READ_LAZY`, mmap, rows prefetched with `llama_prefetch_rows`, `qwen4exp.cpp:217,1376-1383`); the converter comment says the shards concatenate to "well over 100 GB" for Qwen3.8-Flash-Next (`conversion/qwen4exp.py:227`).

`build_ple` (`qwen4exp.cpp:1446-1518`), on the PLE layer before its first HC mix:
1. `key = ple_key · emb` `[hc*n_embd]`, `value = ple_value · emb` `[n_embd]`.
2. Per stream s: `sc_s = (grouped_norm(key)_s · grouped_norm(R)_s) / sqrt(n_embd)` (norm gammas `ple_norm_key`, `ple_norm_query`).
3. `gate_s = sigmoid(sign(sc_s) * sqrt(max(|sc_s|, 1e-6)))`; `gated[:, s] = value * gate_s`.
4. `conv_in = grouped_norm(gated) * ple_norm_conv`; causal depthwise conv over the `hc*n_embd` channels, kernel `ple.conv_kernel`, **dilation = `ple.ngram_size`**: `out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dil]`; then SiLU.
5. `R += gated + conv_out`.
The conv needs `(K - 1) * ngram_size` previous inputs per channel: a second recurrent state row on that layer.

### 1.8 MTP head
One extra block at index `n_layer` (`graph_mtp`, `qwen4exp.cpp:590-683`): a full-attention QSA layer with its own HC modules and FFN. Input per HC stream s: `eh_proj · [enorm(e) ; hnorm(h)_s]`, where `h` is the trunk's `hc*n_embd` residual before the head mixer and `hnorm` is one RMSNorm over the whole `hc*n_embd` width (#33778). Output through its own head mixer (`nextn.hc_head_*`) and the shared LM head. Loaded only with `load_mtp`; plain decoding never runs it. The converter merges HF `mtp.fc_embedding | mtp.fc_hidden` into `eh_proj` (`conversion/qwen4exp.py:190-197`).

### 1.9 Tokenizer and template
- `tokenizer.ggml.pre = "qwen4"`: the qwen35 pre-tokenizer plus `ignore_merges = true` (a word that is itself a vocab token is emitted directly; `llama-vocab.cpp:2585-2589`, `:740`).
- Template (`models/templates/Qwen4-35B-A3B.jinja`): ChatML; `developer` role maps to `system`; assistant turns render as `<think>{reasoning}</think>{content}`; the generation prompt is `<|im_start|>assistant\n<think>` and, with `effort == 'off'`, `</think>` right after (no newlines, unlike Qwen3.5); tool results as `<|im_start|>tool`.
- Vision tower: unmodified Qwen3-VL ViT (`conversion/qwen4exp.py:288-291`); out of scope.

## 2. GGUF keys and tensors

### 2.1 KV keys (prefix `qwen4exp.`)
| key | type | meaning | read at |
|---|---|---|---|
| `block_count`, `nextn_predict_layers` | u32 | trunk + MTP blocks; MTP count | generic, `conversion/qwen.py:372` |
| `embedding_length`, `attention.head_count`, `head_count_kv`, `key_length`, `value_length`, `context_length` | u32 | as Qwen3.5 (k and v head dims must match, `qwen4exp.cpp:464`) | generic |
| `feed_forward_length` | u32 | dense n_ff, or fallback for expert widths | generic |
| `expert_count`, `expert_used_count`, `expert_weights_scale` | | MoE (0 experts = dense) | generic |
| `expert_feed_forward_length` | u32 **or u32[]** | expert width (layer 0's value is used) | `qwen4exp.cpp:27` |
| `expert_shared_feed_forward_length` | u32 | shared expert width | `:28` |
| `attention.layer_norm_rms_epsilon` | f32 | all RMS norms (HC, q/k, ssm, PLE, indexer, L2 eps) | `:29` |
| `rope.dimension_sections` | i32[4] | required | `:31` |
| `rope.dimension_count`, `rope.freq_base` | | partial rotary | generic |
| `ssm.conv_kernel`, `ssm.inner_size`, `ssm.state_size`, `ssm.time_step_rank`, `ssm.group_count` | u32 | GDN: taps, Hv*d, d, Hv, Hk; all required non-zero | `:33-42` |
| `attention.recurrent_layers` | bool[] | per block | `:152` |
| `full_attention_interval` | u32 | fallback (4) | `:153-158` |
| `hyper_connection.count` | u32 | hc streams, > 1 | `:45-52` |
| `hyper_connection.low_rank` | u32 | lr of the mix gate, > 0 | `:46,53` |
| `attention.indexer.head_count` | u32 | indexer query heads | `:56` |
| `attention.indexer.key_length` | u32 | idx_dim | `:57` |
| `attention.indexer.top_k` | u32 | cell budget; multiple of the ratio | `:58,76` |
| `attention.compress_ratios` | u32[] | per block: 0 on GDN layers, kpool on attention layers (and MTP) | `:62-79` |
| `ple.layers` | u32[] | 0-based PLE layer(s); only 1 supported; absent = no PLE | `:89-104` |
| `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel` | u32 | ngram 2..8; heads <= 64 | `:106-126` |
| `ple.eos_token_id`, `ple.image_token_id` (optional) | u32 | hash reset / image stand-in | `:109-111` |
| `embedding_length_per_layer_input` | u32 | table row width (head dim) | `:112` |
| `ple.layer_multipliers` | **u64[]** (>= ngram_size) | hash multipliers (~45 bit) | `:132` |
| `ple.head_offsets`, `ple.head_vocab_sizes` | **u64[]** (>= n_heads) | row range of each head; must fit int32 | `:135-148` |
| `tokenizer.ggml.pre` | str | `qwen4` | `llama-vocab.cpp:2586` |

Key strings: `src/llama-arch.cpp:233-429`. Not read by qwen4exp although defined nearby: `hyper_connection.sinkhorn_iterations/epsilon/magnitude`, `attention.indexer.kpool*`, `block_size`.

### 2.2 Tensors (ggml `ne` order = {in, out}; `hc_dim = hc * n_embd`)
Global (`qwen4exp.cpp:186-224`):
| tensor | shape |
|---|---|
| `token_embd.weight` | {n_embd, n_vocab} |
| `output.weight` (optional, else tied) | {n_embd, n_vocab} |
| `output_hc_norm.weight` | {n_embd, hc} (may be stored flat, `TENSOR_ALLOW_RESHAPE`) |
| `output_hc_down.weight` / `output_hc_up.weight` | {hc_dim, lr} / {lr, hc_dim} |
| `per_layer_token_embd.weight` | {ple_head_dim, n_rows}, n_rows >= max(offset + vocab) |
| `per_layer_token_embd.scale` (optional) | {1} F32, when the table is kept as FP8 (`GGML_TYPE_F8_E4M3` = 43) |

Every block `blk.N.` (`qwen4exp.cpp:257-315`):
| tensor | shape | notes |
|---|---|---|
| `hc_attn_norm`, `hc_ffn_norm` | {n_embd, hc} | gamma already `1 + w` |
| `hc_attn_up`, `hc_ffn_up` | {lr, hc_dim} | |
| `hc_attn_down_inject`, `hc_ffn_down_inject` | {hc_dim, lr + hc} | or separate `hc_*_down` {hc_dim, lr} + `hc_*_inject` {hc_dim, hc} |
| `ffn_gate_inp` | {n_embd, n_expert} | MoE |
| `ffn_down_exps` | {n_ff_exp, n_embd, n_expert} | |
| `ffn_gate_up_exps` or `ffn_gate_exps` + `ffn_up_exps` | {n_embd, 2*n_ff_exp, n_expert} or 2 x {n_embd, n_ff_exp, n_expert} | |
| `ffn_gate_inp_shexp` | {n_embd} | |
| `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` | {n_embd, n_ff_shexp} x2, {n_ff_shexp, n_embd} | |
| `ffn_gate`, `ffn_up`, `ffn_down` | dense variant only (n_expert == 0) | |

GDN blocks add: `attn_qkv_gate` {n_embd, 2*key_dim + 2*value_dim} (or `attn_qkv` + `attn_gate`), `ssm_conv1d` {ssm.conv_kernel, 2*key_dim + value_dim}, `ssm_dt.bias` {Hv}, `ssm_a` {Hv} (no suffix, already `-exp(A_log)`), `ssm_beta_alpha` {n_embd, 2*Hv} (or `ssm_beta` + `ssm_alpha`), `ssm_norm` {d}, `ssm_out` {value_dim, n_embd}.

Attention blocks add: `attn_q` {n_embd, 2*head_dim*n_head}, `attn_k`, `attn_v` {n_embd, head_dim*n_head_kv}, `attn_output` {head_dim*n_head, n_embd}, `attn_q_norm`, `attn_k_norm` {head_dim}, `indexer.q_proj` {n_embd, n_idx_head*idx_dim}, `indexer.k_proj` {n_embd, idx_dim}, `indexer.q_norm`, `indexer.k_norm` {idx_dim} (gammas `1 + w`). The loader also accepts a fused `attn_qkv` here (`create_tensor_qkv`, `llama-model.cpp:4248`), but the graph reads `wq/wk/wv` directly, so separate tensors are what works.

PLE block adds (`qwen4exp.cpp:292-299`): `ple_key` {n_embd, hc_dim}, `ple_value` {n_embd, n_embd}, `ple_norm_key`, `ple_norm_query`, `ple_norm_conv` {n_embd, hc}, `ple_conv1d` {ple.conv_kernel, 1, hc_dim} (stored squeezed 2D).

MTP block (`blk.{n_layer}`) adds: `nextn.eh_proj` {2*n_embd, n_embd}, `nextn.enorm` {n_embd}, `nextn.hnorm` {hc_dim}, `nextn.hc_head_norm` {n_embd, hc}, `nextn.hc_head_down` {hc_dim, lr}, `nextn.hc_head_up` {lr, hc_dim} (`qwen4exp.cpp:323-334`).

HF name mapping: `gguf-py/gguf/tensor_mapping.py:3478` (`attn_hyper_connection.hc_norm / input_mix_weight_down / input_mix_weight_up / block_inject_weight`, `mlp_hyper_connection.*`, `hyper_connection_mixer.*`, `ple.key_proj`, ...).

To confirm with a real Qwen4-35B-A3B GGUF: n_embd, hc, lr, head counts, expert count/width, indexer head count / key length / top_k / ratio, whether `ple.*` keys exist, the quant types of the HC / indexer / PLE matrices, and whether `expert_feed_forward_length` is an array. Fixture hints *(inferred)*: Qwen4-Exp `n_embd = 2560`, `hc = 4` (`tests/test-backend-ops.cpp:16142`); PLE conv kernel 4 with dilation 3 (history 9 tokens, `:16538`).

## 3. State and memory semantics in llama.cpp

`llama_memory_hybrid_idx` = `llama_memory_hybrid` (KV cache for attention layers + recurrent cache for GDN layers) plus a third cache for the indexer keys (`llama-memory-hybrid-idx.h:17`, created at `llama-model.cpp:3459-3505`).

| state | where | size per sequence |
|---|---|---|
| KV (k, v) | attention layers | `n_ctx * n_head_kv * head_dim * 2`, as Qwen3.5 |
| Indexer rows `[k_raw | pooled]` | QSA layers, one row per KV cell, same cell index as the KV cache | `n_ctx * 2 * idx_dim` (`llama-memory-hybrid-idx.cpp:52-56`) |
| Pool layout (which cells form which pool) | host bookkeeping per sequence | small |
| GDN conv history `cache_r_l` | GDN layers | `(kernel - 1) * (2*key_dim + value_dim)` fp32 |
| GDN state `cache_s_l` | GDN layers | `Hv * d * d` fp32 (`llama-hparams.cpp:246-272`) |
| PLE conv history `cache_ple_r_l` | the PLE layer | `(ple_kernel - 1) * ngram_size * hc * n_embd` fp32 (`llama-hparams.cpp:283-290`, `llama-memory-recurrent.cpp:138-148`) |
| Previous tokens for the n-gram hash | read back from the attention KV cells' stored token ids (`get_prev_tokens`, `llama-kv-cache.cpp:2159`) | `ngram_size - 1` tokens |

Recurrent (cannot drop tokens): GDN conv + state, PLE conv history. Positional (can be truncated): KV, indexer raw keys. Derived: pooled keys.

- **Pooled keys and edits.** Pools are fixed relative to the sequence's first position, so appending never regroups. `seq_rm` / `seq_add` etc. mark a stale position; the next ubatch re-pools from there out of the still-valid raw keys (`llama-memory-hybrid-idx.cpp:156-181, 631-640`). A truncation at length L simply invalidates pools ending after L.
- **Rollback.** As Qwen3.5: `llama_memory_recurrent::seq_rm` refuses a partial removal except a rollback inside the last short ubatch (`llama-memory-recurrent.cpp:234-260`). With `n_rs_seq > 0`, `rs_replay` is enabled for QWEN4EXP (`llama-context.cpp:193-199`): the cache keeps one committed state plus the inputs (k, v, gate, beta; conv columns) of up to `n_rs_seq + 1` pending tokens, and the GDN op replays the kept ones before the new tokens (`delta-net-base.cpp:127-283`, #31669). The PLE conv history uses the same window + pending layout (`build_conv_state_at` → `build_conv_state_replay`, `qwen4exp.cpp:1390-1421`).
- **Prompt reuse** relies on the server's context checkpoints (full copies of the recurrent state), as documented in `qwen35.md` section 2; nothing Qwen4-specific was found in `qwen4exp.cpp`.
- **Session files** append the indexer section after attention and recurrent (`llama-memory-hybrid-idx.cpp:254-294`).
- **MTP context**: its own memory with the MTP block's attention + indexer only, no recurrent layer (`llama-model.cpp:3499-3505`).
- FP8 KV cache is rejected for this arch (`llama-context.cpp:4559`).

## 4. New or unusual ops and their cost

| op | used for | CPU impl | GPU backends with it | cost |
|---|---|---|---|---|
| `ggml_dsv4_hc_pre_gated` | HC mix step 4 (fused sigmoid gate + stream mean) | `ops.cpp:11697` | CUDA, Metal, Vulkan, OpenCL, SYCL; unfused fallback = mul/sigmoid/add | elementwise over `hc*n_embd` |
| `ggml_dsv4_hc_post` (identity comb) | HC combine | `ops.cpp:11777` | same | elementwise over `hc*n_embd` |
| grouped `rms_norm` * gamma | HC, PLE | plain ops | all | `hc` norms of `n_embd` |
| `ggml_lightning_indexer` | QSA pool scores | `ops.cpp:12721` | CUDA, Metal, Vulkan, OpenCL, SYCL | `n_pool * n_idx_head * idx_dim` per token |
| `ggml_top_k` | pick pools | `ops.cpp:8913` | Vulkan has a radix-select variant for QSA (`ggml-vulkan.cpp:4272`) | per token over `n_pool` scores |
| `ggml_top_k_mask` | selection → attention mask | `ops.cpp:11871` | CUDA (`top-k-mask.cu`), Metal, Vulkan, OpenCL, SYCL; fallback = `set_rows` scatter | writes `n_kv` mask entries per token |
| sparse flash attention (`set_n_kv_max`) | attention over the selected cells only | | CUDA (#28770), Metal (#28098) | `n_sel` instead of `n_ctx` keys |
| `ggml_gated_delta_net_ext` (+ replay) | GDN | `ops.cpp:11294` | CUDA, Metal, Vulkan, WebGPU, ... | as Qwen3.5 |
| `ggml_ssm_conv` | GDN conv | existing | all | as Qwen3.5 |
| `ggml_im2col` + `mul_mat` | PLE dilated depthwise conv | existing | all | `K` taps x `hc*n_embd` channels |
| lazy `get_rows` on an mmapped (FP8) table | PLE gather | host + `llama_prefetch_rows` | | `n_heads` random row reads per token |
| host uint64 hash | PLE rows | `qwen4exp.cpp:1315` | host only ("ggml has no int64 and no xor") | trivial |

Decode (1 token), relative to Qwen3.5-MoE of the same widths:
- The matmuls on the block input are unchanged (inputs are `n_embd`). HC adds per layer two `hc_dim → lr + hc` and two `lr → hc_dim` matvecs: `4 * hc_dim * (lr + hc/2)` MACs, small unless `lr` is large (unknown), plus elementwise work on an `hc`-times wider residual (40 KiB per token at 2560 x 4).
- QSA layers add two small projections, the pool scoring (`n_ctx / kpool` pools) and a top-k; in exchange attention reads at most `top_k + kpool - 1` cells. Until the context exceeds `top_k`, it is pure overhead with identical output *(see 1.4)*.
- PLE adds, once per token: `n_heads` table rows (cold rows = SSD reads), two matvecs (`n_embd → hc_dim`, `n_embd → n_embd`), and a `K`-tap conv over `hc_dim` channels.

Prefill (n tokens): hidden state and every HC intermediate are `hc` times larger (`n * hc_dim` floats); QSA builds a score matrix `[n_pool, n]` and a mask `[n_kv, n]` (f16) per QSA layer, noted as a large compute buffer in the unfused path (`qwen4exp.cpp:919`); GDN is sequential within the batch as before; PLE gathers `n * n_heads` rows.

Memory: the indexer cache adds `2 * idx_dim / (2 * n_head_kv * head_dim)` of the KV size on the attention layers (small); the PLE table can dwarf the rest of the model and is designed to stay on disk.

## 5. Delta vs Qwen3.5 in DirectLLM

Current seams: `ModelConfig` (`Model/ModelConfig.cs:44`, supported archs; `:89` `Linear`), `LinearAttentionConfig` (`Model/Qwen35Config.cs`), blocks update the hidden state in place including the residual add (`Model/Blocks.cs:96-108`), per-layer `IKvLayer` with `RestorableLength` (`Model/Blocks.cs:117-137`), `Transformer.ForwardInto` (`Model/Transformer.cs:74-126`), CPU blocks `Cpu/Qwen35Blocks.cs` (`CpuGatedAttnBlock:20`, `CpuDeltaNetBlock:143`), `Cpu/DeltaNet.cs`, `Cpu/DeltaNetState.cs`, `Cpu/Qwen35Moe.cs`, GPU `Gpu/GpuQwen35Blocks.cs` (`GpuDeltaNetStateLayer:52`, `GpuDeltaNetBlock:207`, `GpuGatedAttnBlock:353`), `Gpu/GpuQwen35Moe.cs`, `Gpu/GpuKernels.Qwen35.cs`, shaders `gdn_*.hlsl`, `gated_qk_norm_rope.hlsl`, `sigmoid_gate.hlsl`, `shexp_scale.hlsl`.

Effort is a rough guess for CPU + GPU + tests, in working days.

| # | item | reuse | new work | effort |
|---|---|---|---|---|
| 1 | Config / loader | `ModelConfig`, `LinearAttentionConfig.FromGguf` unchanged for `ssm.*`, recurrent layers, MTP exclusion | arch `qwen4exp`; HC, indexer, PLE configs; `expert_feed_forward_length` as scalar or array; u64 arrays (`GgufFile` already parses UInt64 arrays, `Gguf/GgufFile.cs:372`); no norm tensors (`FfnNormName`, `ModelConfig.cs:42` has no equivalent) | 1-2 |
| 2 | Wide residual (HC) | `HiddenState` can simply be `hc * n_embd` wide; the "block owns its residual add" seam fits: each block does hc_mix → body → hc_combine | embedding lookup replicates `hc` times; CPU hc_mix / hc_combine; GPU kernels (grouped rmsnorm*gamma, gated stream mean, combine); matvecs with a fused residual add (`ssm_out`, `attn_output`, FFN down, MoE combine) must write a temp `y` instead; GPU↔CPU boundary transfers are `hc` times larger | 5-8 |
| 3 | Output head | LM head matvec | head mixer instead of `output_norm` | 1 |
| 4 | GDN block | everything: conv, L2 norm, recurrence kernels, state layers, checkpoints, tiled value heads, fused/separate tensor layouts | `sigmoid(z)` instead of `silu(z)` in the gated norm (`Cpu/Qwen35Blocks.cs:326`, `gdn_norm_gate.hlsl`); input from hc_mix instead of `attn_norm` | 1 |
| 5 | Gated attention (dense) | `CpuGatedAttnBlock`, `GpuGatedAttnBlock`, `gated_qk_norm_rope`, DML MHA | input from hc_mix; valid as-is while `n_ctx <= indexer.top_k` *(inferred, 1.4)* | 0.5-1 |
| 6 | QSA | KV cache; DML attention accepts a mask (`attn_mask.hlsl` builds the causal one today) | indexer key cache (`IKvLayer` extension, truncation = drop pools past the length); pooled-key maintenance; scoring, top-k, mask kernels; to actually save time the own `attn.hlsl` path needs gathered keys (DML with a mask stays O(n_ctx)) | CPU 4-6, GPU 7-10 |
| 7 | PLE | `DeltaNetStateLayer`-style conv history with checkpoints | host hash needs the previous `ngram_size - 1` token ids: `BlockContext` (`Model/Blocks.cs:94`) carries no tokens today; lazy mmap gather from a table that may be FP8 (type 43 + `.scale`) or far larger than RAM (fits the SSD tier idea); key/value matvecs, gate, dilated conv; second state on a GDN layer | 4-7 (0 if the target file has no `ple.*`) |
| 8 | MoE | routing, expert cache, VRAM/RAM/SSD tiers, `CpuSharedExpertBlock` / `GpuSharedExpertBlock`, fused `ffn_gate_up_exps` | the blocks and `ExpertWarmer` read a norm tensor by `FfnNormName`; here the normed input comes from hc_mix and the output goes to hc_combine, so the norm/residual ends of `CpuMoeBlock` / `GpuMoeBlock` / `GpuMoeShared` need a seam | 2-4 |
| 9 | Dense FFN variant | `CpuFfnBlock` / GPU FFN | same norm/residual seam as 8 | 0.5 |
| 10 | MTP | skipped like Qwen3.5 (`block_count - nextn_predict_layers`) | none (optional later: draft head) | 0 |
| 11 | Tokenizer / template | qwen35 pre-tokenizer (`Tokenizer/BpeTokenizer.cs:101,145`) | `qwen4` = qwen35 + `ignore_merges` (not implemented in DirectLLM); new `ChatTemplateKind` (`<think>` without newline, effort off → `</think>`, developer role) | 1-2 |
| 12 | Planner / inventory | `ModelInventory.SessionBytes`, `PlacementSolver` | weight bytes of HC / indexer / PLE tensors; session bytes for the indexer cache and PLE state; PLE table as a disk-resident tensor; prefill stream stays off for hybrids (`ModelInventory.cs:131`) | 2 |
| 13 | Parity | `dllm parity`, per-layer trace hooks | reference dumps from llama.cpp (`hc_mixed`, `hc_combine`, `indexer_score`, `ple_conv_out` callbacks exist) | 2-3 |

Suggested order: 1, 2, 3, 4, 5, 8 (CPU first) gives a working model for contexts up to `indexer.top_k` on files without PLE; then 11, 12, GPU kernels; then 7 and 6 as the target file requires.

## 6. Open questions and risks

- **"exp" = experimental.** The arch name, the HF class `Qwen4ExpFor...` and the churn (about 45 commits to `qwen4exp.cpp` between 2026-08-27 and 2026-12-05, including fixes to MTP norm semantics two days after the Qwen4 PR) say the format is young. Merged tensors (`*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) were added after the first GGUFs, so both layouts exist in the wild; the loader must accept both.
- **Real dimensions unknown.** No Qwen4 GGUF was inspected. `hc`, `lr`, indexer sizes, `top_k`, PLE presence and the table size decide most of the cost above.
- **Is PLE in the released Qwen4-35B-A3B?** #33626 made `ple_layer_ids` optional; if absent, item 7 disappears. If present, a table of "well over 100 GB" (Flash-Next figure) changes the download and storage story entirely.
- **QSA exactness below the budget** (1.4) is my reading of the visibility mask + top-k, not a statement in the source; verify on a real model by comparing dense vs QSA logits before relying on it.
- **Per-layer `n_ff_exp`.** The key can be an array but the loader uses layer 0's value; a model with truly varying expert widths would not load in llama.cpp today either.
- **Hash arithmetic.** llama.cpp hashes in uint64 with `%`; the reference is int64 torch code. They agree while `mixed` stays below 2^63; DirectLLM should copy llama.cpp bit for bit and compare rows on a real prompt.
- **Quantization of the new tensors.** Whether `llama-quantize` leaves HC / indexer / PLE matrices in F16/F32 or quantizes them (and to what) is not visible in the model code; FP8 (`F8_E4M3`, 43) and NVFP4 (40) tensors with `.scale` companions exist for checkpoints converted without re-quantization (#28898, #32669), which DirectLLM does not decode.
- **Truncation with a recurrent PLE state.** The PLE conv history is one more state that only returns to checkpoints; it sits on a GDN layer, so it can share that layer's checkpoint schedule.
- **GPU cost of the wide residual on RDNA2.** HC kernels are elementwise but touch `hc` times more data per layer; the fused-residual matvec variants in DirectLLM lose their fusion. Needs a measurement, not an estimate.
- **Multimodal positions.** Pools are grouped by cell order, not position, because image tokens share a position; a text-only engine can group by position, which is the same thing for text.

## 7. Answers from the real files (2026-12-09)

Files inspected:
- bartowski `Qwen_Qwen4-35B-A3B-GGUF`, Q4_K_M: 37.3 GB, 41 blocks.
- `tiny-random/qwen4-moe`, converted with `convert_hf_to_gguf.py` to F32.

DirectLLM runs both on the CPU, and on the GPU since phase 2 (design: [design.md#qwen4](../design.md#qwen4); GPU results in section 8). The ds4 and strata cross-check is in [qwen4-ds4.md](qwen4-ds4.md).

**Dimensions (Qwen4-35B-A3B).**
- **Layers.** `block_count` is 41: 40 trunk layers plus an MTP layer (`blk.40.nextn.*`, Q4_0), which DirectLLM skips. n_embd is 2048.
- **Hyper-connections.** hc = 4 and lr = 256.
  - `hc_*_down_inject` is merged, [8192, 260] Q8_0. `hc_*_up` is [256, 8192] Q8_0. `hc_*_norm` is F32, stored flat as [8192].
  - `output_hc_down/up` are BF16, `output_hc_norm` is F32, and `output.weight` is Q8_0 and not tied.
- **Attention.**
  - Layers 3, 7, …, 39 are attention layers, plus the MTP layer.
  - `attn_qkv_gate` is merged (Q8_0); `attn_q` is the gated [2048, 8192].
  - 16 heads and 2 KV heads, head_dim 256, RoPE dims 64, freq base 1e7.
- **Indexer.** 4 heads × 128, `top_k` 2048, `compress_ratios` 4 on every attention layer. `indexer.q/k_proj` are BF16.
- **DeltaNet.** `ssm_beta_alpha` is merged (F32). The output gate is sigmoid.
- **Experts.**
  - The expert gate is Q4_K; up and down mix Q4_K, Q6_K and Q8_0.
  - `expert_feed_forward_length` is a scalar (512), and so is the shared expert's.
  - `ffn_gate_inp` is F32.
- **Tokenizer.** Pre-tokenizer `qwen4`. eos is 248046 and pad is 248044.

**The open questions of section 6.**
- **Real dimensions.** See above. Both files use only the merged tensors (`*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`). DirectLLM also accepts the older split layout (`*_down` + `*_inject`, `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`); no file with that layout has been tested.
- **PLE is present.**
  - Metadata:
    - `ple.layers` [1], `ngram_size` 3, `heads_per_ngram` 8, `conv_kernel` 4
    - `ple.eos_token_id` 248044, `embedding_length_per_layer_input` 128
    - multipliers [23703573157769, 20109073645365, 8052911324071]
    - 16 heads of about 10M rows each
  - The table `per_layer_token_embd` is [128, 160003584] Q5_0, 14.08 GB, one 88-byte row per head.
  - `ple_conv1d` is F16 [4, 8192]; `ple_key` and `ple_value` are Q8_0.
  - DirectLLM reads 16 rows per token straight from the mmap and never loads the table, so the 37 GB file runs on a 32 GB machine.
- **QSA exactness below the budget.** It is dense-equivalent up to position 2050, as section 1.4 read it. The first sparse token is at position 2051 = (512 + 1) × 4 − 1, because a token sees at most 512 complete pools before that. ds4 agrees (`ds4.c:1082`).
  - DirectLLM runs dense attention below that point. `Qwen4ModelTests.ForcedDenseMatchesBelowTheBudget` checks that the logits are bit-identical there and differ after it.
  - The default context (4096) does reach the sparse range, so QSA is implemented on the CPU: per-token top-512 pools, with equal scores keeping the lower index.
- **Per-layer `n_ff_exp`.** It is a scalar in this file.
- **Hash arithmetic.** llama.cpp hashes in uint64, while HF's torch code uses int64 and `remainder`. They agree because `token × multiplier` stays below 2^63: 248k × 2.4e13 ≈ 5.9e18 < 9.2e18, and the XOR of non-negative values is non-negative. DirectLLM copies llama.cpp. `Qwen4ModelTests.NgramRowsMatchTransformers` checks its rows against HF's `Qwen4MoeTextNGramEmbedding`.
- **Quantization of the new tensors.** llama-quantize kept the HC up/down matrices, `attn_qkv_gate`, `ple_key` and `ple_value` in Q8_0. It kept the indexer projections and the output mixer in BF16, the norms, `ssm_beta_alpha` and `ffn_gate_inp` in F32, `ple_conv1d` in F16, and quantized the n-gram table to Q5_0. There are no FP8 or NVFP4 tensors.
- **Truncation with PLE.** The PLE conv history (9 rows × 8192) and the last 2 tokens live in layer 1's `DeltaNetStateLayer` as extra floats, so they share its checkpoints. `Qwen4ModelTests.SyncResumesFromACheckpoint` checks a resumed prompt against a fresh one.
- **GPU cost of HC.** Measured in phase 2 (section 8): the mixers add about 1 ms of GPU time per decoded token on the 35B, and decode matches Qwen3.5-35B-A3B.

**Parity (teacher-forced log-probs, `LogitsParity`).**

| Model / reference | Positions | Mean KL | Median KL | Max KL | Top-1 |
|---|---|---|---|---|---|
| tiny without PLE vs llama.cpp, c256 | 254 | 5.2e-8 | 1.3e-8 | 2.2e-6 | 100% |
| tiny without PLE vs llama.cpp, c3072 (sparse from 2051), batch 512 | 1535 | 2.7e-6 | 2.2e-7 | 3.5e-4 | 99.93% |
| tiny with PLE vs transformers (fp32 eager), c256 | 254 | ≈0 | ≈0 | 2.0e-6 | 100% |
| tiny with PLE vs transformers, c3072 | 1535 | 2.2e-6 | 1.7e-7 | 1.7e-4 | 99.80% |
| Qwen4-35B-A3B Q4_K_M vs llama.cpp (CPU), c256 | 127 | 3.4e-2 | 2.7e-4 | 1.10 | 94.49% |
| llama.cpp vs itself (-ub 32 vs 256), c256 | 127 | 1.6e-2 | 3.2e-4 | 0.21 | 95.28% |

Notes on the parity setup:
- The tiny model's random `output.weight` is scaled ×64 (`tests/DirectLLM.Tests/Data/gen_qwen4_tiny.py`); unscaled, every logit is within 0.25 and KL is meaningless.
- llama.cpp rejects the tiny PLE tensors, because the n-gram embedding is 16 wide and n_embd is 8. So the tiny file is compared against llama.cpp without PLE, and against transformers with it.
- In the c3072 runs, the rest of the gap is the fp16 indexer cache flipping near-tied pools.
- The 35B differs in precision. llama.cpp rounds the activations into BF16 matmuls (indexer projections, output mixer) to BF16, where DirectLLM keeps them in fp32. For an F16 conv kernel, llama.cpp rounds the inputs to f16, and DirectLLM does the same.

**llama.cpp #33751 (batch-split dependence).**
- llama.cpp selects pools per micro-batch, so its sparse logits can depend on `-ub`. DirectLLM selects per token, so a batch of 64 and a batch of 512 give the same logits (`BatchSplitDoesNotChangeTheLogits`, 2560 tokens).
- The parity runs use llama.cpp's default micro-batch of 512 and DirectLLM's batch 512.

**Speed (CPU, 8 threads, 32 GB RAM, model on SSD, warm page cache).**
- DirectLLM: decode 5.6 tok/s, prefill about 17 tok/s (256 tokens in 15.4 s).
- llama.cpp `llama-bench -ngl 0 -t 8`: tg32 6.66 tok/s, pp256 31.3 tok/s.

The 35B is sensitive: llama.cpp against itself with another micro-batch already reaches a mean KL of 1.6e-2. DirectLLM matches its median and top-1; its mean is about twice that, which fits the BF16 activation rounding above.

**Left for later** (phase 1; the GPU kernels and the planner are done in phase 2, section 8).
- The MTP head.
- Tool definitions and calls in the template.
- A faster sparse path for long prefill (strata's union-of-selection grouping, see qwen4-ds4.md).

## 8. Phase 2: the GPU path (2026-12-09)

Design: [design.md#qwen4](../design.md#qwen4). Every Qwen4 part runs on the GPU; the default 35B run puts all 40 layers and the head on the GPU with a VRAM expert cache of 3490 slots (1 GiB pages), like `qwen35moe`.

**Kernels and their ds4 counterparts** (`ds4_qwen4_cuda.cuh:N`, `ds4_qwen4_index.cuh:N`):

| DirectLLM shader | ds4 | Difference |
|---|---|---|
| `rmsnorm.hlsl` with `GROUPS` | `hc_norm` :1691 | ds4 also computes the inject dot products in the norm kernel; DirectLLM gets them from the merged `down_inject` matvec. |
| `hc_lo.hlsl`, matvec, `hc_mix.hlsl` | `hc_lo` :1800, `hc_mix` :1752, `hc_rows` :1805 | ds4's `hc_mix` fuses silu(lo / hc), the up projection and the mix; DirectLLM runs three dispatches. |
| `hc_combine.hlsl` | `hc_combine` :1791, `moe_reduce` :648 | ds4 fuses the MoE reduction (routed + shared) with the combine in decode. |
| `qsa_store`, `qsa_pool.hlsl` | `block_key` :77 | Same pooled key: rope(rmsnorm(mean of the raw keys) · k_norm) at the pool's first position, fp16. |
| `qsa_query`, `qsa_score.hlsl` | `idx_score` :95 | Same score, divided by sqrt(d) (monotonic). |
| `qsa_select.hlsl` | `idx_select` (index :26-70), `idx_expand` :121 | Both: exact radix select on the float bits, ties keep the lower pool; DirectLLM selects and expands in one kernel. |
| `attn.hlsl` `SPARSE` + `attn_combine.hlsl` | `attention` :132 | Split over chunks of the selection with an online-softmax merge. |
| `gdn_norm_gate.hlsl` `SIGMOID` | `gdn_out` :1893 | |
| `ple_gate.hlsl`, `ple_conv.hlsl` | `ngram_gate` :1902, `ngram_conv` :1928 | Same history layout (the last 9 rows); DirectLLM rounds the conv inputs to f16 when the taps are F16, as llama.cpp does; BF16 taps are widened to F32 and the inputs stay fp32. |

**Choices.**
- **BF16** (indexer projections, output mixer): widened to F32 at upload at first (no BF16 matvec kernel); since 2026-12-12 they stay BF16 (`matvec_bf16.hlsl`, the GEMM's WTYPE 30) at 2 bytes per weight.
- **n-gram table**: the host hashes the rows and dequantizes the 16 rows a token needs from the mmap (Q5_0) into a write-combined staging buffer that the queue copies in. Nothing of the 14 GB table is resident; `dllm plan` lists it as left in the mmap. A Q5_0 GPU kernel is not needed.
- **Recurrent state**: the PLE conv history follows layer 1's DeltaNet state in VRAM, and the last two token ids its host side, both in its 4 checkpoints, so rewinds behave as on the CPU.
- **Sparse selection** is per token (`Qwen4GpuKernelTests.SelectionDoesNotDependOnTheBatchSplit`; `Qwen4GpuTests.BatchSplitDoesNotChangeTheLogits`: batches of 64 and 512 agree to 2.5e-10 KL past 2100).
- **DirectML for long sparse prefill**: not used. MHA1 has no gather of selected keys, so it would compute the whole masked rectangle over the context; the own sparse kernel reads at most 2051 keys per token. Dense batches below position 2051 still use DirectML past 1536 keys (dml-evaluation.md).

**Test models.** The tiny model (n_embd 8) is below the GPU kernels' 32-element rows. `tests/DirectLLM.Tests/Data/gen_qwen4_wide.py` keeps its metadata and writes random-weight models with n_embd 256, lr 32 and an 8 × 32 n-gram embedding (= n_embd, so llama.cpp loads it with PLE): Q8_0 / BF16 / F16 / Q5_0 tensors like the 35B (`tiny-qwen4-wide.gguf`), the same without PLE, and an F32-matrix variant (`tiny-qwen4-wide-f32.gguf`).

**Parity** (teacher-forced log-probs; llama.cpp on the CPU: its build here has no GPU backend).

| Model / reference | Positions | Mean KL | Median KL | Max KL | Top-1 |
|---|---|---|---|---|---|
| tiny-wide F32, GPU vs CPU path, 2560 tokens, dense part (< 2051) | 2051 | 7.3e-10 | | 1.7e-7 | 99.95% |
| tiny-wide F32, GPU vs CPU path, sparse part (2051-2559) | 509 | 7.5e-10 | | 4.8e-8 | 100% |
| tiny-wide F32, GPU vs llama.cpp, c256 | 254 | 1e-8 | 4.3e-9 | 1.8e-6 | 99.61% |
| tiny-wide F32, GPU vs llama.cpp, c3072 (sparse from 2051), batch 512 | 1535 | 1.9e-7 | 1.4e-7 | 5.7e-6 | 100% |
| tiny-wide Q8_0 with PLE, GPU vs llama.cpp, c256 | 254 | 4.3e-5 | 4.3e-5 | 6.3e-5 | 95.67% |
| tiny-wide Q8_0 without PLE, GPU vs llama.cpp, c256 | 254 | 1.7e-3 | 1.5e-3 | 5.1e-3 | 88.19% |
| (CPU path vs llama.cpp, the same two) | 254 | 3.2e-5 / 2.9e-4 | | | 96.06% / 95.28% |
| Qwen4-35B-A3B Q4_K_M, GPU vs llama.cpp, c256 | 127 | 2.3e-2 | 5.2e-4 | 0.28 | 94.49% |
| Qwen4-35B-A3B Q4_K_M, GPU vs llama.cpp, c3072 (QSA sparse from 2051), batch 512 | 1535 | 2.0e-2 | 1.5e-5 | 1.82 | 97.07% |

On Q8_0 weights llama.cpp (and DirectLLM's CPU path) quantize the activations to Q8_0, the GPU keeps them in fp32; the random weights amplify that difference. On F32 weights the GPU matches both to about 1e-9 including the sparse range. The 35B on the GPU is as close to llama.cpp as the CPU path (phase 1: 3.4e-2 / 2.7e-4 / 94.49%) and as llama.cpp to itself with another micro-batch (1.6e-2 / 3.2e-4 / 95.28%).

**Speed** (RX 6800, Ryzen 7 5700X, 32 GB, warm page cache, idle machine; `dllm run`, greedy).
- Decode: 46.5-46.7 tok/s (256 tokens after a 33-token prompt), Qwen3.5-35B-A3B on the same prompt: 45.9-46.3. 40 tok/s at 11K context (QSA sparse). With a cold page cache the first runs give 10-32 tok/s (CPU expert misses read from the SSD).
- Prefill: 224 tok/s (884 tokens, batch 256), 344 tok/s (4448 tokens, batch 512), 364 tok/s (11120 tokens, batch 512).
- llama.cpp: no GPU build on this machine (`build\bin` has only `ggml-cpu.dll`), so no llama-bench GPU numbers; the CPU numbers are in section 7.
- Profile (`DLLM_PROFILE=1`), decode: the route syncs and the CPU experts of cache misses dominate as for Qwen3.5; the mixer kernels (norm, lo, mix, combine) take about 0.9 ms of GPU time per token and their Q8_0 matvecs about 2 ms. Prefill of 4.4K tokens: expert uploads of misses dominate (about half), the sparse attention takes 8% (about 1 TFLOPS: one (token, head) per group, no K/V sharing within the GQA group).

**Left for later.**
- Fusing the mixer as ds4 does (up + mix, MoE reduce + combine) and a GQA-shared sparse attention kernel for long prefill.
- A CPU expert warmer for Qwen4 (the existing one predicts from the FFN norm, which Qwen4 does not have).
- The MTP head; tools in the template.
