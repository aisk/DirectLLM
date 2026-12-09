# Builds the tiny Qwen4 test models (TestModels.Qwen4Tiny, Qwen4TinyNoPle) from tiny-random/qwen4-moe:
#   python convert_hf_to_gguf.py <tiny-qwen4-moe> --outtype f32 --outfile <dir>/tiny-qwen4-moe-f32.gguf
#   python -I gen_qwen4_tiny.py <llama.cpp>/gguf-py <dir>/tiny-qwen4-moe-f32.gguf
# writes tiny-qwen4-moe-x64.gguf (output.weight x 64, so the random logits spread enough for KL to mean something)
# and tiny-qwen4-moe-x64-nople.gguf (also without the PLE layer, which llama.cpp rejects for this tiny config:
# its n-gram embedding is wider than n_embd).
import os, sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import gguf  # noqa: E402

SCALE = 64.0


def variant(src: str, dst: str, nople: bool) -> None:
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(dst, arch)
    for field in r.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        if nople and (field.name.startswith(arch + ".ple.") or field.name == arch + ".embedding_length_per_layer_input"):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    tensors = []
    for t in r.tensors:
        if nople and (".ple_" in t.name or t.name.startswith("per_layer_token_embd")):
            continue
        data = np.array(t.data)
        if t.name == "output.weight":
            assert t.tensor_type == gguf.GGMLQuantizationType.F32
            data = (data * np.float32(SCALE)).astype(np.float32)
        tensors.append((t, data))
    for t, data in tensors:
        w.add_tensor_info(t.name, data.shape, data.dtype, data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t, data in tensors:
        w.write_tensor_data(data)
    w.close()


src = sys.argv[2]
d = os.path.dirname(os.path.abspath(src))
variant(src, os.path.join(d, "tiny-qwen4-moe-x64.gguf"), nople=False)
variant(src, os.path.join(d, "tiny-qwen4-moe-x64-nople.gguf"), nople=True)
