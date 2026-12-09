# Shared by gen_qwen4_tiny.py and gen_qwen4_wide.py: copying the metadata of a Qwen4 GGUF (optionally without the PLE
# keys, with overrides) and writing a GGUF from (name, data, type) tensors. The caller puts llama.cpp's gguf-py on
# sys.path before importing this module.
import gguf


def is_ple_key(arch: str, name: str) -> bool:
    return name.startswith(arch + ".ple.") or name == arch + ".embedding_length_per_layer_input"


def is_ple_tensor(name: str) -> bool:
    return ".ple_" in name or name.startswith("per_layer_token_embd")


def copy_kv(r: gguf.GGUFReader, w: gguf.GGUFWriter, arch: str, drop_ple: bool, skip=(), overrides=None) -> None:
    """Copies every key of r into w but the architecture (the writer has it) and the GGUF.* header fields."""
    overrides = overrides or {}
    for field in r.fields.values():
        if field.name == "general.architecture" or field.name.startswith("GGUF.") or field.name in skip:
            continue
        if drop_ple and is_ple_key(arch, field.name):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, overrides.get(field.name, field.contents()), vt, sub_type=st)


def write(w: gguf.GGUFWriter, tensors) -> None:
    """Writes the header, the metadata and the tensors (name, numpy data, GGMLQuantizationType), then closes w."""
    for name, data, qtype in tensors:
        w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, data, _ in tensors:
        w.write_tensor_data(data)
    w.close()
