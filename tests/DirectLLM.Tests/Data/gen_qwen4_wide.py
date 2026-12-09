# Builds the GPU-sized tiny Qwen4 test models (TestModels.Qwen4Wide, Qwen4WideNoPle) from the metadata of
# tiny-qwen4-moe-x64.gguf (see gen_qwen4_tiny.py), with random weights:
#   python gen_qwen4_wide.py <llama.cpp>/gguf-py <dir>/tiny-qwen4-moe-x64.gguf
# writes tiny-qwen4-wide.gguf, tiny-qwen4-wide-nople.gguf and tiny-qwen4-wide-f32.gguf next to it.
#
# The tiny model's n_embd of 8 is below the GPU kernels' row granularity (32), so this one keeps every Qwen4 feature
# and the tiny model's head, SSM, expert and indexer shapes, but widens the residual to what the GPU path needs:
# n_embd 256, hyper-connection low rank 32 (hc 4, so 1024-wide streams), and an n-gram embedding of 8 heads x 32
# (= n_embd, which llama.cpp requires). Tensor types follow Qwen4-35B-A3B where the tools can write them: Q8_0
# matrices (gguf-py has no K-quant quantizer), BF16 indexer projections and output mixer, an F16 n-gram conv, a Q5_0
# n-gram table, F32 norms and SSM vectors. Random weights with the tiny model's statistics (std 0.02, norms ~1);
# output.weight gets std 0.15 so the logits spread enough for KL to mean something.
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402

Q = gguf.GGMLQuantizationType

E = 256          # n_embd
HC = 4           # hyper-connection streams
HCD = HC * E     # residual width
LR = 32          # hyper-connection low rank
HEADS, HD, KV = 16, 64, 2
QD, KVD = HEADS * HD, KV * HD
SSM_GROUPS, SSM_STATE, SSM_RANK, SSM_INNER, SSM_CONV = 4, 32, 8, 256, 4
SSM_CH = 2 * SSM_GROUPS * SSM_STATE + SSM_INNER
EXPERTS, FF, SHFF = 32, 128, 128
IDX_HEADS, IDX_DIM = 4, 128
PLE_NGRAM, PLE_HEADS_PER, PLE_DIM, PLE_CONV = 3, 4, 32, 4
PLE_HEADS = (PLE_NGRAM - 1) * PLE_HEADS_PER
PLE_VOCAB = [521, 523, 541, 547, 557, 563, 569, 571]
PLE_OFFSETS = [int(x) for x in np.cumsum([0] + PLE_VOCAB[:-1])]
PLE_ROWS = sum(PLE_VOCAB)

rng = np.random.default_rng(20261209)


def randn(*shape, std=0.02):
    return (rng.standard_normal(shape) * std).astype(np.float32)


def norm(n):
    # The converter stores 1 + w.
    return (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)


def tensors(vocab, layers, recurrent, ratios, ple_layers, nextn, with_ple):
    # (name, numpy shape [rows..., cols], data, type); GGUF dims are the reverse.
    out = []

    def add(name, data, qtype=Q.F32):
        out.append((name, data, qtype))

    add("token_embd.weight", randn(vocab, E), Q.Q8_0)
    add("output.weight", randn(vocab, E, std=0.15), Q.Q8_0)
    add("output_hc_norm.weight", norm(HCD))
    add("output_hc_down.weight", randn(LR, HCD), Q.BF16)
    add("output_hc_up.weight", randn(HCD, LR), Q.BF16)
    if with_ple:
        add("per_layer_token_embd.weight", randn(PLE_ROWS, PLE_DIM), Q.Q5_0)
    for i in range(layers):
        p = f"blk.{i}."
        for mix in ("hc_attn_", "hc_ffn_"):
            add(p + mix + "norm.weight", norm(HCD))
            add(p + mix + "down_inject.weight", randn(LR + HC, HCD), Q.Q8_0)
            add(p + mix + "up.weight", randn(HCD, LR), Q.Q8_0)
        if recurrent[i]:
            add(p + "ssm_a", -np.exp(rng.standard_normal(SSM_RANK) * 0.5).astype(np.float32))
            add(p + "ssm_conv1d.weight", randn(SSM_CH, SSM_CONV, std=0.2))
            add(p + "ssm_dt.bias", (1.0 + rng.standard_normal(SSM_RANK) * 0.1).astype(np.float32))
            add(p + "ssm_beta_alpha.weight", randn(2 * SSM_RANK, E))
            add(p + "attn_qkv_gate.weight", randn(SSM_CH + SSM_INNER, E), Q.Q8_0)
            add(p + "ssm_norm.weight", norm(SSM_STATE))
            add(p + "ssm_out.weight", randn(E, SSM_INNER), Q.Q8_0)
        else:
            add(p + "attn_q.weight", randn(2 * QD, E), Q.Q8_0)
            add(p + "attn_k.weight", randn(KVD, E), Q.Q8_0)
            add(p + "attn_v.weight", randn(KVD, E), Q.Q8_0)
            add(p + "attn_output.weight", randn(E, QD), Q.Q8_0)
            add(p + "attn_q_norm.weight", norm(HD))
            add(p + "attn_k_norm.weight", norm(HD))
            if ratios[i] > 0:
                add(p + "indexer.q_proj.weight", randn(IDX_HEADS * IDX_DIM, E), Q.BF16)
                add(p + "indexer.k_proj.weight", randn(IDX_DIM, E), Q.BF16)
                add(p + "indexer.q_norm.weight", norm(IDX_DIM))
                add(p + "indexer.k_norm.weight", norm(IDX_DIM))
        add(p + "ffn_gate_inp.weight", randn(EXPERTS, E, std=0.1))
        add(p + "ffn_gate_exps.weight", randn(EXPERTS, FF, E), Q.Q8_0)
        add(p + "ffn_up_exps.weight", randn(EXPERTS, FF, E), Q.Q8_0)
        add(p + "ffn_down_exps.weight", randn(EXPERTS, E, FF), Q.Q8_0)
        add(p + "ffn_gate_shexp.weight", randn(SHFF, E), Q.Q8_0)
        add(p + "ffn_up_shexp.weight", randn(SHFF, E), Q.Q8_0)
        add(p + "ffn_down_shexp.weight", randn(E, SHFF), Q.Q8_0)
        add(p + "ffn_gate_inp_shexp.weight", randn(1, E, std=0.1))
        if with_ple and i in ple_layers:
            add(p + "ple_key.weight", randn(HCD, PLE_HEADS * PLE_DIM, std=0.1), Q.Q8_0)
            add(p + "ple_value.weight", randn(E, PLE_HEADS * PLE_DIM, std=0.1), Q.Q8_0)
            add(p + "ple_norm_key.weight", norm(HCD))
            add(p + "ple_norm_query.weight", norm(HCD))
            add(p + "ple_norm_conv.weight", norm(HCD))
            add(p + "ple_conv1d.weight", randn(HCD, PLE_CONV, std=0.3), Q.F16)
        if i >= layers - nextn:
            add(p + "nextn.eh_proj.weight", randn(E, 2 * E))
            add(p + "nextn.enorm.weight", norm(E))
            add(p + "nextn.hnorm.weight", norm(HCD))
            add(p + "nextn.hc_head_norm.weight", norm(HCD))
            add(p + "nextn.hc_head_down.weight", randn(LR, HCD))
            add(p + "nextn.hc_head_up.weight", randn(HCD, LR))
    return out


def variant(src, dst, with_ple, f32=False):
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()

    def get(key):
        return r.fields[f"{arch}.{key}"].contents()

    overrides = {
        f"{arch}.embedding_length": E,
        f"{arch}.hyper_connection.low_rank": LR,
        f"{arch}.ple.heads_per_ngram": PLE_HEADS_PER,
        f"{arch}.embedding_length_per_layer_input": PLE_DIM,
        f"{arch}.ple.head_offsets": PLE_OFFSETS,
        f"{arch}.ple.head_vocab_sizes": PLE_VOCAB,
        "general.name": "Tiny Qwen4 Moe Wide",
        "general.file_type": int(gguf.LlamaFileType.MOSTLY_Q8_0),
    }
    w = gguf.GGUFWriter(dst, arch)
    for field in r.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF.") or field.name == "general.size_label":
            continue
        if not with_ple and (field.name.startswith(arch + ".ple.") or
                             field.name == arch + ".embedding_length_per_layer_input"):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        value = overrides.get(field.name, field.contents())
        w.add_key_value(field.name, value, vt, sub_type=st)

    vocab = next(int(t.shape[1]) for t in r.tensors if t.name == "token_embd.weight")
    layers = int(get("block_count"))
    recurrent = list(get("attention.recurrent_layers"))
    ratios = [int(x) for x in get("attention.compress_ratios")]
    ple_layers = [int(x) for x in get("ple.layers")]
    nextn = int(get("nextn_predict_layers"))
    assert get("attention.head_count") == HEADS and get("attention.key_length") == HD
    assert get("attention.head_count_kv") == KV and get("hyper_connection.count") == HC
    assert get("ssm.state_size") == SSM_STATE and get("ssm.group_count") == SSM_GROUPS
    assert get("ssm.time_step_rank") == SSM_RANK and get("ssm.inner_size") == SSM_INNER
    assert get("expert_count") == EXPERTS and get("expert_feed_forward_length") == FF
    assert get("attention.indexer.head_count") == IDX_HEADS and get("attention.indexer.key_length") == IDX_DIM
    assert get("ple.ngram_size") == PLE_NGRAM and get("ple.conv_kernel") == PLE_CONV

    rng.bit_generator.state = np.random.default_rng(20261209).bit_generator.state
    data = []
    for name, x, qtype in tensors(vocab, layers, recurrent, ratios, ple_layers, nextn, with_ple):
        if f32 and qtype in (Q.Q8_0, Q.BF16) and name != "token_embd.weight":
            qtype = Q.F32
        if qtype == Q.F32:
            q = x.astype(np.float32)
        elif qtype == Q.F16:
            q = x.astype(np.float16)
        else:
            q = gguf.quants.quantize(x, qtype)
        data.append((name, q, qtype))
    for name, q, qtype in data:
        w.add_tensor_info(name, q.shape, q.dtype, q.nbytes, qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, q, _ in data:
        w.write_tensor_data(q)
    w.close()


src = sys.argv[2]
d = os.path.dirname(os.path.abspath(src))
variant(src, os.path.join(d, "tiny-qwen4-wide.gguf"), with_ple=True)
variant(src, os.path.join(d, "tiny-qwen4-wide-nople.gguf"), with_ple=False)
# The same weights unquantized (but the embedding and the n-gram table): the CPU path then multiplies in fp32 like the
# GPU, without quantizing the activations, so the two can be compared tightly.
variant(src, os.path.join(d, "tiny-qwen4-wide-f32.gguf"), with_ple=True, f32=True)
