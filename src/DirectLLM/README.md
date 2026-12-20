# DirectLLM

The engine of [DirectLLM](https://github.com/aisk/DirectLLM), a local LLM inference engine for Windows written in C#. It loads GGUF models and runs them on any Direct3D 12 GPU (AMD, NVIDIA, Intel, Qualcomm), on the CPU, or split between the two, so models larger than the GPU's memory still run on small cards.

Requirements: Windows 10/11 x64, .NET 10, a D3D12 GPU or an x64 CPU with AVX2/FMA.

```csharp
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

using var engine = Engine.Load(@"C:\models\Qwen3-8B-Q4_K_M.gguf", new EngineOptions { Context = 8192 });
using var session = engine.CreateSession();

var prompt = session.BuildChatPrompt([ChatMessage.User("Why is the sky blue?")], ReasoningEffort.Off);
await foreach (var piece in session.GenerateAsync(prompt, engine.DefaultSampling(thinking: false),
                   new GenerationOptions { RenderSpecial = false, MaxTokens = 512 }))
    Console.Write(piece.Text);
```

- **Models**: Qwen3 and Qwen3.5 (dense and MoE), Qwen4 MoE, Qwen2.5, Llama 3 and Granite 4.2, in every common GGUF quant type.
- **Options** (`EngineOptions`): `Context` (`ContextSize.Auto` by default, `ContextSize.Max` or a token count), `Device` (`ComputeDevice.Auto`, `Gpu`, `Cpu`), `VramLimit`, `RamLimit`, `Threads`, `Sessions`, `Adapters` (LoRA), `Mmproj` (image input), `LoadProgress`.
- **Logging and files**: `Logger` takes an `ILogger` (nothing is logged without one); `PrefixCacheDirectory` keeps long prefixes on disk across restarts (no disk cache without it); `CacheDirectory` holds the compiled shaders and the hardware calibration (`%LOCALAPPDATA%\DirectLLM` by default) and, when set, the hot-expert lists: a MoE model then uploads the experts its VRAM cache held last time while the engine is idle after a load (`PreloadHotExperts`, on by default). The engine reads no environment variable.
- **Images**: with the model's mmproj GGUF, `ChatMessage.User(ImageData.Load("photo.png"), "What is in it?")`.
- **Structured output**: `new GenerationOptions { Grammar = Grammar.FromJsonSchema(schemaJson) }` (namespace `DirectLLM.Runtime.Constraints`).
- **Raw prompts**: `engine.Tokenize(text)` gives the ids `Session.Generate` takes; `engine.Detokenize(ids)` turns ids back into text.
- **Statistics**: `session.LastStats` (prompt and decode speed, reused prefix, finish reason).

The engine plans where each layer runs from the VRAM and RAM Windows grants, keeps a prefix cache in RAM so a conversation that continues does not prefill again, and shrinks its MoE expert caches when other programs need the memory.

- [Library reference](https://github.com/aisk/DirectLLM/blob/master/docs/reference.md#library)
- [Design and measured performance](https://github.com/aisk/DirectLLM/blob/master/docs/design.md)
- [Third-party notices](https://github.com/aisk/DirectLLM/blob/master/THIRD-PARTY-NOTICES.md)

BSD-3-Clause. The package carries Microsoft's `DirectML.dll` (`licenses/`).
