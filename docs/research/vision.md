# Image input (vision): research

> **Status (2026-12-11):** The plan in section 5 shipped for Qwen3.5 and Qwen4. The images go through WIC (`Vision/Wic.cs`, own COM interop rather than Vortice), then `CpuVisionEncoder`, or `GpuVisionEncoder` next to a GPU trunk. Image prefixes are reused in the cache, the catalog pins and downloads the mmproj, and server image parts work (section 6). Still open: video input, and windowed attention or tiling for images beyond `MaxTokens`.

Which DirectLLM models can see images, where their vision weights live, how the encoder works and how its output enters the language model. Sources: llama.cpp at `C:\Users\asaka\Source\llama.cpp` (commit 42db93ea2): `tools/mtmd/models/qwen3vl.cpp`, `mtmd-graph.cpp` (`build_inp_temporal_merge`, `resize_position_embeddings`, `build_norm`, `build_ffn`, `build_attn`), `mtmd-model.cpp` (hparams, tensors, token counts), `mtmd-subcontext.cpp` (vision positions, `MTMD_DEBUG_EMBEDDINGS`), `mtmd-image.cpp` (`calc_size_preserved_ratio`, Pillow resampling), `mtmd.cpp` (image markers, decoder positions), `mtmd-helper.cpp` (M-RoPE batches), `ggml/src/ggml-cpu/ops.cpp` (rope, upscale); `src/models/qwen4exp.cpp` (pooled-key positions). ds4 at `C:\Users\asaka\Source\ds4`: `ds4.c` (`qwen4_mrope_pos`), `docs/QWEN4_35B.md`, `docs/SERVER.md`. HF configs and `preprocessor_config.json` of Qwen/Qwen3.5-0.8B and Qwen3.5-35B-A3B, and the HF API file listings (2026-12-11). strata has no vision path for these models.

## 1. What exists

Every model family DirectLLM runs except Qwen3 has a vision tower: Qwen3.5 (all sizes, 0.8B to 397B-A17B) and Qwen4 are natively multimodal (image and video in, text out). Qwen3 (`qwen3`, `qwen3moe`) is text only; its vision sibling Qwen3-VL is a different text architecture (`qwen3vl`, deepstack features added inside the LLM) that DirectLLM does not run.

**The vision weights are never in the main GGUF** of the community quants: llama.cpp converts them into a separate `mmproj` GGUF (`general.architecture = clip`, `general.type = mmproj`, `clip.projector_type = qwen3vl_merger`). None of the GGUFs in `d:\downloads` holds a `v.*` tensor (the Qwen3.5-0.8B / 9B / 35B-A3B and Qwen4-35B-A3B files were inspected with `dllm inspect`). ds4's own Qwen4 GGUFs are the exception: a complete vision GGUF is appended after the language model in the same file.

mmproj files on Hugging Face (sizes from the API):

| Repo | File | Size | Notes |
|---|---|---|---|
| ggml-org/Qwen3.5-0.8B-GGUF | mmproj-Qwen3.5-0.8B-Q8_0.gguf | 115.9 MB | matches the local `Qwen3.5-0.8B-Q8_0.gguf` (same repo) |
| ggml-org/Qwen3.5-0.8B-GGUF | mmproj-Qwen3.5-0.8B-BF16.gguf | 207.3 MB | |
| unsloth/Qwen3.5-0.8B-GGUF | mmproj-F16 / BF16 / F32 | 205.0 / 207.3 / 402.4 MB | |
| unsloth/Qwen3.5-35B-A3B-GGUF | mmproj-F16 / BF16 / F32 | 899 / 903 / 1786 MB | |
| ggml-org/Qwen4-35B-A3B-GGUF | mmproj-Qwen4-35B-A3B-Q8_0.gguf | 614.2 MB | |
| unsloth/Qwen4-35B-A3B-GGUF | mmproj-F16 / BF16 / F32 | 899 / 903 / 1786 MB | |
| ggml-org/Qwen3-VL-2B-Instruct-GGUF, Qwen/Qwen3-VL-2B-Instruct-GGUF | mmproj Q8_0 / F16 | 445 / 819 MB | needs the `qwen3vl` text model (not supported) |

Qwen's own org publishes no Qwen3.5 or Qwen4 GGUFs. Downloaded for this work into `D:\dllm-small-models\mmproj`: the ggml-org Qwen3.5-0.8B Q8_0 and Qwen4-35B-A3B Q8_0 mmprojs and the unsloth Qwen3.5-0.8B F16 one.

**Test model.** Qwen3.5-0.8B (Q8_0, 834 MB) with its 116 MB mmproj is the smallest real vision model DirectLLM runs. `tiny-random/qwen4-moe` has a two-layer vision tower in its safetensors, which a local `convert_hf_to_gguf.py --mmproj` could turn into a tiny Qwen4 mmproj (not done).

**One encoder for both families.** The Qwen3.5 and Qwen4 mmprojs have the same projector type, tensor names and graph; only the sizes differ. Qwen4's tower is the Qwen3.5-35B-A3B tower ("unmodified Qwen3-VL ViT"): same dims, same 334 tensors.

| clip key | Qwen3.5-0.8B | Qwen3.5-35B-A3B / Qwen4-35B-A3B |
|---|---|---|
| vision.block_count | 12 | 27 |
| vision.embedding_length (ViT width) | 768 | 1152 |
| vision.attention.head_count (head dim) | 12 (64) | 16 (72) |
| vision.feed_forward_length | 3072 | 4304 |
| vision.patch_size, spatial_merge_size | 16, 2 | 16, 2 |
| vision.projection_dim (= LLM n_embd) | 1024 | 2048 |
| vision.image_size (pos-embd grid) | 768 (48 x 48 = 2304 rows) | 768 |
| image_mean, image_std | 0.5, 0.5 | 0.5, 0.5 |
| attention.layer_norm_epsilon | 1e-6 | 1e-6 |
| use_gelu | true (GELU, tanh form: HF `gelu_pytorch_tanh`) | true |
| is_deepstack_layers | all false | all false |
| weight types (ggml-org Q8_0) | Q8_0 matrices, F32 norms/biases/patch/pos | Q8_0, but F16 `ffn_down` (4304 is not a multiple of 32) |

## 2. Encoder architecture (Qwen3-VL ViT, as `mtmd_graph_qwen3vl`)

Tensors: `v.patch_embd.weight` and `v.patch_embd.weight.1` (F32 `[16,16,3,n]`, the two temporal halves of HF's Conv3d), `v.patch_embd.bias`, `v.position_embd.weight` (`[n, 2304]`), per block `v.blk.N.{ln1,ln2}.{weight,bias}`, `attn_qkv.{weight,bias}` (`[n, 3n]`), `attn_out.{weight,bias}`, `ffn_up.{weight,bias}`, `ffn_down.{weight,bias}`, then `v.post_ln.{weight,bias}` and the merger `mm.0.{weight,bias}` (`[4n, 4n]`) and `mm.2.{weight,bias}` (`[4n, n_embd_llm]`).

```
patches   = conv2d(img, W0, stride 16) + conv2d(img, W1, stride 16)   # a still image is both temporal frames
            reordered into 2x2 merge blocks: token (ty, tx, dy, dx) = patch (2ty+dy, 2tx+dx)
x         = patches + patch_bias + pos_embd          # 48x48 learned table, bilinear (align corners) to h x w,
                                                     # reordered the same way
for each block:
    h = layernorm(x) * ln1.w + ln1.b
    q, k, v = split(h · Wqkv + bqkv)                 # heads of d = n / n_head
    q, k = rope2d(q, k)                              # positions (y, x) of each patch
    x += attention(q, k, v) · Wo + bo               # full, non-causal, scale 1/sqrt(d)
    h = layernorm(x) * ln2.w + ln2.b
    x += gelu(h · Wup + bup) · Wdown + bdown
x   = layernorm(x) * post_ln.w + post_ln.b
m   = reshape(x, [n_patches / 4, 4n])               # the 4 patches of a merge block, in (dy, dx) order
out = gelu(m · W0 + b0) · W2 + b2                    # [n_tokens, n_embd_llm]
```

- **No window attention and no deepstack.** Qwen2.5-VL's windowed layers (`n_wa_pattern`) are not in this projector; Qwen3-VL's deepstack taps exist in the graph but every layer has `is_deepstack_layers = false`, so the output is the merger's alone.
- **2D RoPE** (`ggml_rope_multi`, `GGML_ROPE_TYPE_VISION`, sections d/4 each, base 10000): rotated pairs are (i, i + d/2) for i < d/2. Pairs i < d/4 rotate by y · 10000^(-4i/d), pairs d/4 <= i < d/2 by x · 10000^(-4(i - d/4)/d) (the theta restarts at the second section). This is HF's `rotate_half` with `cat(h_freqs, w_freqs)`.
- **Position embedding.** The 2304-row table is a 48 x 48 grid (row-major, y then x). When the patch grid differs it is resized with `ggml_interpolate` bilinear + align corners: `src = dst * (in - 1) / (out - 1)`, the four neighbours clamped (HF's `fast_pos_embed_interpolate` uses the same `linspace(0, 47, h)`).
- **GELU.** The tanh form. llama.cpp's CPU backend reads it from an fp16 table (`GGML_GELU_FP16`), so its values are rounded to fp16; this is one source of the parity tolerance.

## 3. Preprocessing

`mtmd_image_preprocessor_qwen3vl` (images use the `dyn_size` path):
1. **Decode** to 8-bit RGB (stb_image in llama.cpp; alpha dropped, no EXIF rotation).
2. **Size** (`calc_size_preserved_ratio`, transformers' `smart_resize`): factor f = patch x merge = 32. `w' = max(f, round(w/f)·f)` with Python's round half to even, same for h. If `w'h' > max_pixels`: `beta = sqrt(h·w/max_pixels)`, `h' = max(f, floor(h/beta/f)·f)`, same for w. Else if `w'h' < min_pixels`: `beta = sqrt(min_pixels/(h·w))`, `h' = ceil(h·beta/f)·f`, same for w. The computation is in float.
3. **Limits.** llama.cpp: min 8 tokens, max 2116 (46 x 46) tokens by default, `--image-min-tokens` / `--image-max-tokens` override (pixels = tokens x 1024). HF's processor for Qwen3.5: `shortest_edge` 65536 pixels (64 tokens) and `longest_edge` 16777216 (16384 tokens). Neither mmproj stores min/max pixels.
4. **Resize** with Pillow's separable bicubic (a = -0.5, support 2 x scale when downsampling, 22-bit fixed-point weights, horizontal pass then vertical, each rounded and clamped to 8 bits), no padding.
5. **Normalize**: `(v/255 - 0.5) / 0.5`, interleaved RGB.
6. The image is one frame; the two temporal halves of the patch kernel both see it, i.e. the effective kernel is W0 + W1.

Token count: `(w'/32) x (h'/32)`; e.g. 448 x 448 → 196 tokens, 1472 x 1472 → 2116.

## 4. Splicing into the language model

**Chat template.** The Qwen3.5 and Qwen4 templates render an image content part as `<|vision_start|><|image_pad|><|vision_end|>` (Qwen3.5: optionally preceded by `Picture N: ` with `add_vision_id`; system messages may not hold images). HF's processor then repeats `<|image_pad|>` once per merged token. Token ids (Qwen3.5 and Qwen4 share the vocabulary): `<|vision_start|>` 248053, `<|vision_end|>` 248054, `<|image_pad|>` 248056, `<|video_pad|>` 248057. Qwen3.5 trims a user message's rendered content (markers included) as a whole.

**Embeddings.** llama.cpp's mtmd tokenizes `<|vision_start|>`, feeds the image embeddings directly as an embedding batch (no token ids), then `<|vision_end|>`. Equivalent: run the token embedding for every id and overwrite the rows of the `<|image_pad|>` positions with the encoder output, in token order (row-major over the merged grid). Image tokens are causal for Qwen (`mtmd_decode_use_non_causal` is false).

**M-RoPE positions.** The Qwen3.5 / Qwen4 text models use interleaved M-RoPE (IMROPE) over the first 64 of 256 head dims, sections [11, 11, 10, 0] in pairs. Pair i (0..31) takes its position from section `i % 3` (0 = t, 1 = h, 2 = w) while `i < 3·section`; pairs 30 and 31 fall back to t and h. Text tokens have t = h = w = p, so this is plain NEOX RoPE (what DirectLLM runs today). Image tokens (HF `get_rope_index`, `mtmd_image_tokens_get_decoder_pos`, ds4 `qwen4_mrope_pos`):
- an image starting when the position counter is P gets, for merged token k with grid width W: t = P, h = P + k / W, w = P + k % W;
- the counter then advances by max(W, H), not by the W·H tokens; the next text token is at P + max(W, H).

So after an image, a token's rope position is its cache index minus a delta (`W·H - max(W, H)` per image). ds4 keeps the delta with its snapshots; llama.cpp keeps a 4-component position per KV cell. Qwen4's QSA pools rope each block's pooled key with the M-RoPE position of the block's first member (`new_pool_pos`), and its n-gram embedding hashes `ple.image_token_id` at image positions (248056 in the bartowski Q4_K_M, the `<|image_pad|>` id, so a token log holding the pad ids hashes the same).

**Prefix reuse.** The token ids of two different images are the same run of `<|image_pad|>`, so a cache that compares ids only would reuse the wrong image. llama.cpp's server compares chunk ids (the bitmap id, an FNV hash of the pixels); ds4 includes the image bytes in its cache keys.

## 5. Plan for DirectLLM

- Family: **Qwen3.5** (0.8B test model, CPU and GPU), and **Qwen4** shares the encoder (only its QSA pooled-key positions need the per-cell M-RoPE positions in addition).
- Load the mmproj next to the model (`--mmproj`, or found beside the GGUF), decode images with WIC (Vortice.Direct2D1's WIC bindings), preprocess as above, run the encoder on the CPU (reference) and on the GPU with the existing GEMM kernels, and splice the rows into the prompt's embedding.
- Keep per-cell rope positions in the KV cache once a session holds an image; the full-attention layers rotate by them (CPU table per chunk, GPU table per chunk or offset into the shared table).
- Key the cache on image content: every `<|image_pad|>` cell carries the image's hash, and the common-prefix search compares it.
- Parity: `llama-mtmd-cli` with `MTMD_DEBUG_EMBEDDINGS=<file>` dumps the encoder output `[n_tokens][n_embd]` (int32 header), to compare against DirectLLM on the same images with the same min/max tokens.

## 6. Results

- **Done:** Qwen3.5 and Qwen4 end to end on the CPU and the GPU. WIC decoding uses DirectLLM's own COM interop (`Vision/Wic.cs`), not Vortice. The encoder runs on the GPU next to a GPU trunk (`GpuVisionEncoder`), else on the CPU. The GPU attention of the LLM reads M-RoPE positions from a per-slot cos/sin table, so no LLM shader changed.
- **Size limits.** DirectLLM defaults to 256..2116 tokens per image, not llama.cpp's 8..2116, so that small images keep enough tokens to read. The parity tests pass `--image-min-tokens 256 --image-max-tokens 2116` to llama-mtmd-cli. The resize is computed in double and rounds half to even, as llama.cpp's current `smart_resize` does (480 x 128 becomes 992 x 288, 279 tokens, in both).
- **Encoder parity** (Q8_0 mmproj, `VisionEncoderParityTests`, cosine per output token against `MTMD_DEBUG_EMBEDDINGS`):

  | Image | Size | Mean | Median | Min |
  |---|---|---|---|---|
  | stripes | 448 x 640 | 0.9954 | 0.9994 | 0.82 |
  | hello | 992 x 288 | 0.9966 | 0.9992 | 0.93 |
  | shapes | 640 x 448 | 0.9981 | 0.9997 | 0.87 |

  Layer-by-layer traces against `llama-mtmd-debug`, on 64, 256 and 768 pixel inputs, match block by block. The low tokens are numerically sensitive: llama-mtmd-cli with flash attention and without it differs by as much (min 0.71, mean 0.9958).
- **End to end** (Qwen3.5-0.8B Q8_0, greedy):
  - It reads "HELLO 123".
  - It names a red circle and a blue square.
  - It describes the stripes image as llama-mtmd-cli does, with the same answer on the CPU and the GPU.
- **GPU encoder** (`GpuVisionEncoderTests`): the GEMMs of the GPU backend plus four shaders (LayerNorm, bias + GELU, full attention with the 2D RoPE, Q8_0 activation rounding). Rounding the activations to Q8_0 before each Q8_0 GEMM, as ggml does, is what brings it to the CPU's numbers: fp32 activations gave a mean of 0.991-0.998 against the CPU.

  | Image | GPU vs CPU mean / median | GPU vs mtmd mean | CPU vs mtmd mean |
  |---|---|---|---|
  | stripes | 0.9976 / 0.9995 | 0.9961 | 0.9954 |
  | hello | 0.9986 / 0.9998 | 0.9957 | 0.9966 |
  | shapes | 0.9985 / 0.9997 | 0.9982 | 0.9981 |
  | shapes, F16 mmproj | 1.0000 / 1.0000 | 1.0000 | 1.0000 |

  Encode time of a 1024 x 1024 image (1024 tokens), RX 6800 against 16 CPU threads, the test host also running other work:

  | mmproj | CPU | GPU | VRAM | Mean cosine |
  |---|---|---|---|---|
  | Qwen3.5-0.8B Q8_0 (12 x 768) | 37.1 s | 0.64 s | 359 MiB | 0.9967 |
  | Qwen3.5-0.8B F16 | 121.7 s | 1.38 s | 447 MiB | 1.0000 |
  | Qwen4-35B-A3B Q8_0 (27 x 1152) | 124.2 s | 0.84 s | 955 MiB | 0.9997 |

  On a quiet machine the 0.8B CPU encode is about 8 s and the GPU one 0.26 s.
- **Qwen4-35B-A3B** (Q4_K_M, Q8_0 mmproj, `VisionGpuChatTests.Qwen4AnswersImageQuestions`): with the trunk, the expert cache, the MTP head and the encoder (955 MiB) on an RX 6800, greedy, thinking off, it reads "HELLO 123", answers "There is a red circle and a blue square.", names the top stripe red and, in a follow-up turn that reuses the 317 prompt tokens with the image, the diagonal line green. llama-mtmd-cli (CPU build, thinking on) supports the Qwen4 tower (`qwen4exp` uses IMROPE) and gives the same answers: "HELLO 123", a red circle and a blue square, a red top stripe. Nothing in the splice is Qwen4 specific beyond what section 4 lists: no deepstack layers in this mmproj, the same IMROPE sections, the image rows written into every hyper-connection stream, the QSA pooled keys at their first slot's M-RoPE position, and the n-gram table hashing the pad id.
- **Prefix cache** (`VisionGpuChatTests.PrefixCacheReusesTheSameImageOnly`, Qwen3.5-0.8B on the GPU): asking about the same image again reuses the prompt up to its last 4 tokens (301 of 305) and skips the encoder; the same-size image with inverted colours (identical token ids) reuses nothing past the image start and is encoded. The hybrid models' recurrent layers return to the end of the previous prompt, so a different question in a fresh conversation re-runs the image; a follow-up turn keeps it.
- **Remaining:**
  - Video input.
  - Windowed attention or tiling for images beyond `MaxTokens`.
