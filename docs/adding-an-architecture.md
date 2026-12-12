# Adding a model architecture

How to make DirectLLM load a new `general.architecture`. The dense families Qwen2.5, Llama 3 and Granite 4.2 were added this way in one commit (380de00), on top of Qwen3's blocks. Read [`design.md`](design.md) first: [the block seam](design.md#the-block-seam-and-placement), [the weight manifest](design.md#planner-and-calibration) and [the chat pipeline](design.md#chat-pipeline). [`model-reference.md`](model-reference.md) has the math and GGUF layouts of the supported families, and [`roadmap.md`](roadmap.md#models) ranks the next families by how much they change.

## What a family is

A family is one `IModelArchitecture` (`src/DirectLLM/Runtime/Architectures/`), listed in `ModelArchitectures.All`. Nothing outside it tests the family: the builder, the planner, the support check, the hosts and the server ask the architecture. It answers for:

| Member | What it decides |
|---|---|
| `Name`, `GgufNames` | The display name and the `general.architecture` values it takes |
| `Configure(f, common)` | The full `ModelConfig` from the GGUF keys, on top of `ModelConfig.ReadCommon`. Reject here what the blocks do not implement (MoE in a dense family, biases the blocks lack), with a `NotSupportedException` that names the key or tensor |
| `CreateAttention`, `CreateFfn` | Each layer's blocks on the device the plan gives it (`onGpu`), from a `BlockBuild` (file, config, CPU backend, GPU backend, MoE state) |
| `CreateEmbedding`, `CreateHead` | The token embedding (always on the CPU) and the output head |
| `DescribeLayer`, `DescribeHead`, `DescribeGlobals` | The weight manifest: what the GPU build uploads, in upload order, with decode kernel counts, shape checks and session state per context. The planner, `ModelManifest.CheckGpu` and the arena simulation read only this |
| `GpuScratch` | The VRAM scratch buffers of the family's GPU parts |
| `ChatTemplate`, `DefaultSampling` | The chat format (an `IChatTemplate`) and the model card's sampling for thinking on and off |
| `ExpertHitCurve`, `CpuExpertLayerSeconds`, `CreateRouterInput` | MoE only: the cache hit curve of the cost model and what the expert lookahead predicts from |
| `DecodeAttentionBytes`, `DmlKeyCapacity`, `PleRowsPerToken`, `MRopeAlignment` | Cost and capacity details where the family's attention differs |
| `CreateMtp`, `DescribeMtp`, `SpeculatesByDefault`, ... | Only for a model with a multi-token-prediction layer |

Derive from the closest family instead of implementing the interface from scratch. `DenseArchitecture` (Qwen3's dense blocks; `DenseArchitectures.cs`) takes a family whose layers are Qwen3's with a different attention prologue: it overrides only `Style` (an `AttentionStyle`: QK norm, q/k/v biases, interleaved RoPE, a Q scale), the template and the sampling. Qwen3.5 and Qwen4 (`QwenArchitecture.cs`) show how a family composes the shared bodies (`IGpuBody`, `ICpuBody`) under its own wrappers.

## Steps

1. **Config.** Add what the family needs to `ModelConfig` (a record of its own, as `Qwen4Config`, when there is more than a field or two) and read it in `Configure`. Keep the validation in `ModelConfig.Validated`.
2. **Blocks.** Reuse the bodies and wrappers where the math is the same; a new operation gets a CPU implementation first (`Cpu/`), then a GPU one (`Gpu/` and a shader in `Gpu/Shaders/`, listed in the [kernel table](design.md#kernel-table)). The CPU path is the reference: it quantizes activations like llama.cpp, so parity against llama.cpp is checked there first.
3. **Manifest.** Each GPU part declares its weights (`WeightSpec`: name, role, form) and kernels next to its constructor, and `DescribeLayer` composes them the way `CreateAttention` and `CreateFfn` build them. After loading, `GpuModel.LoadWarnings` compares the arena's allocations with the manifest, so a mismatch shows in the first GPU test.
4. **Register.** Add the class to `ModelArchitectures.All`. `ArchitectureTests` lists the supported names and the error text for an unknown one; update both.
5. **Tokenizer.** If `tokenizer.ggml.pre` is new, add its pre-tokenizer (`BpeTokenizer.SupportedPreTokenizers`; `Qwen2PreTokenizer`, `Gpt2PreTokenizer`) and data from `llama-tokenize` for `TokenizerTests`. Only GPT-2 byte-level BPE vocabularies are supported.
6. **Chat template.** A new format is a class deriving from `ChatTemplateBase`, listed in `ChatTemplate.All` with a `ChatTemplateKind` name and returned by the architecture's `ChatTemplate`. Add the GGUF's Jinja source to `tests/DirectLLM.Tests/Data/templates`, its cases to `gen_chat_templates.py`, and regenerate `chat_templates.json` for `ChatTemplateGoldenTests`. A new tool-call syntax also needs its parser in `Hosting/Chat/ToolCallParser.cs` (see [Chat templates](design.md#runtime)).
7. **Sampling.** Add a preset to `SamplingOptions` from the model card or the GGUF's `general.sampling.*` keys.
8. **Tests.** At least:
   - a synthetic model of the family in `TestSupport/SyntheticModels.cs` (written by the tests, so CI loads and decodes it on the CPU and the GPU with no download);
   - parity of teacher-forced logits against `llama-perplexity` on a small real model, CPU and GPU, with bounds in `ParityBounds` (see `DenseFamilyTests`);
   - the real model in `TestModels` and, if it is small, in the default `DLLM_MODELS_DIR` list of [`reference.md`](reference.md#tests).
9. **Catalog.** Add the GGUFs to `src/DirectLLM.Models/catalog-sources.json` and rebuild `catalog.json` with `dllm dev catalog` (see [`reference.md`](reference.md)); `CatalogTests` checks that the stored headers plan like the files.
10. **Docs.** The supported-models row of the three READMEs, the goals list and a section in `design.md`, and the limits.

## Checks before a pull request

- `dllm dev parity` (or the family's parity test) against llama.cpp on the CPU and the GPU: mean KL and top-1 in the range of llama.cpp against itself with flash attention on and off.
- `dllm plan` on the real file: the GPU layers, the VRAM figures and the estimate are plausible, and `dllm run --verbose` loads without manifest warnings.
- Greedy text equality with `llama-simple` is a smoke test only; the logits are the check.
