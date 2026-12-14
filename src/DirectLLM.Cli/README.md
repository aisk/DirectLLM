# dllm

The command-line tool of [DirectLLM](https://github.com/aisk/DirectLLM), a local LLM inference engine for Windows written in C#. It runs GGUF models on any Direct3D 12 GPU (AMD, NVIDIA, Intel, Qualcomm), on the CPU, or split between the two, so models larger than the GPU's memory still run on small cards.

Requirements: Windows 10/11 x64, the .NET 10 runtime, a D3D12 GPU or an x64 CPU with AVX2/FMA.

```powershell
dotnet tool install -g dllm

dllm recommend                     # pick models for this PC from the catalog
dllm pull <model>                  # download one from Hugging Face
dllm run -m <model>                # chat
dllm serve -m <model>              # OpenAI and Anthropic APIs on http://127.0.0.1:3556
```

Supported models: Qwen3 and Qwen3.5 (dense and MoE), Qwen4 MoE, Qwen2.5, Llama 3 and Granite 4.2, in every common GGUF quant type, with image input, LoRA adapters, speculative decoding and long context.

- [Every command and option](https://github.com/aisk/DirectLLM/blob/master/docs/reference.md)
- [Design and measured performance](https://github.com/aisk/DirectLLM/blob/master/docs/design.md)
- [Third-party notices](https://github.com/aisk/DirectLLM/blob/master/THIRD-PARTY-NOTICES.md)

BSD-3-Clause.
