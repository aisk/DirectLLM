# Builds the tiny Qwen4 test models (TestModels.Qwen4Tiny, Qwen4TinyNoPle) from tiny-random/qwen4-moe. Run by
# tools/gen-test-models.ps1, or by hand:
#   python convert_hf_to_gguf.py <tiny-qwen4-moe> --outtype f32 --outfile <dir>/tiny-qwen4-moe-f32.gguf
#   python -I gen_qwen4_tiny.py <llama.cpp>/gguf-py <dir>/tiny-qwen4-moe-f32.gguf
# writes tiny-qwen4-moe-x64.gguf (output.weight x 64, so the random logits spread enough for KL to mean something)
# and tiny-qwen4-moe-x64-nople.gguf (also without the PLE layer, which llama.cpp rejects for this tiny config:
# its n-gram embedding is wider than n_embd). Needs numpy and the gguf-py of a llama.cpp with qwen4exp.
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf  # noqa: E402
import qwen4_gguf  # noqa: E402

SCALE = 64.0


def variant(src: str, dst: str, nople: bool) -> None:
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(dst, arch)
    qwen4_gguf.copy_kv(r, w, arch, drop_ple=nople)
    tensors = []
    for t in r.tensors:
        if nople and qwen4_gguf.is_ple_tensor(t.name):
            continue
        data = np.array(t.data)
        if t.name == "output.weight":
            assert t.tensor_type == gguf.GGMLQuantizationType.F32
            data = (data * np.float32(SCALE)).astype(np.float32)
        tensors.append((t.name, data, t.tensor_type))
    qwen4_gguf.write(w, tensors)


src = sys.argv[2]
d = os.path.dirname(os.path.abspath(src))
variant(src, os.path.join(d, "tiny-qwen4-moe-x64.gguf"), nople=False)
variant(src, os.path.join(d, "tiny-qwen4-moe-x64-nople.gguf"), nople=True)
