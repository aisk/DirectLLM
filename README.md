# DirectLLM

[![CI](https://github.com/aisk/DirectLLM/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/aisk/DirectLLM/actions/workflows/ci.yml) [![NuGet: dllm](https://img.shields.io/nuget/v/dllm?label=dllm)](https://www.nuget.org/packages/dllm) [![NuGet: DirectLLM](https://img.shields.io/nuget/v/DirectLLM?label=DirectLLM)](https://www.nuget.org/packages/DirectLLM)

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

DirectLLM is a local LLM inference engine for Windows, written in C#. It loads GGUF models and runs them on any D3D12 GPU, on the CPU, or split between the two. Models larger than the GPU's memory still run on small cards. It comes as a .NET library, a command-line tool (`dllm`), an HTTP server that speaks the OpenAI and Anthropic APIs, and a Windows app that can keep serving from the tray.

<a href="https://apps.microsoft.com/detail/9NBG99WDNF59">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://get.microsoft.com/images/en-us%20light.svg">
    <img src="https://get.microsoft.com/images/en-us%20dark.svg" width="200" alt="Get it from Microsoft">
  </picture>
</a>

![The DirectLLM app: the local server that code agents connect to](docs/images/app-server.png)

## What it supports

| Area | Supported |
|---|---|
| **Models** | Qwen3 dense and MoE (`qwen3`, `qwen3moe`); Qwen3.5 dense and MoE (`qwen35`, `qwen35moe`: Gated DeltaNet hybrid); Qwen4 MoE (`qwen4exp`: hyper-connections, QSA sparse attention, n-gram embedding); dense Qwen2.5 (`qwen2`), Llama 3 (`llama`) and Granite 4.2 (`granite`); Muse Glimmer 30B (`muse-glimmer`: sliding-window attention; text only) |
| **Quant types** | CPU and GPU: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, the K-quants (Q2_K to Q6_K), the IQ types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) and MXFP4 |
| **Image input** | Qwen3.5 and Qwen4 with the model's mmproj GGUF (Qwen3-VL vision encoder, on the GPU or the CPU): `dllm run --image`, `/image` in the chat, the app, and image parts in every server API |
| **LoRA adapters** | llama.cpp's GGUF LoRA adapters applied at run time on the GPU and the CPU, dense matrices, MoE experts and the embedding alike, one or several at a time: `--lora FILE`, `--lora-scaled FILE:SCALE`, or the app's settings |
| **Speculative decoding** | The model's own MTP layer drafts tokens and one pass verifies them (Qwen4, and Qwen3.5 GGUFs that keep the layer). On by default for Qwen4 and for Qwen3.5 on the GPU, and only while it measures faster than plain decoding |
| **Long context** | `--context auto` grows the context toward the model's trained length (at most 128K) while it costs no GPU layer and a full context still decodes at 75% of the speed at 4K (or at most 7.5 ms a token slower), and so does a short turn (prefill and decode): 16K on Qwen3-8B and Qwen3-30B-A3B, 64K on Qwen3.5-35B-A3B, 128K on Qwen4-35B-A3B on a 16 GB card. `auto:agents`, the default of `dllm serve`, goes up to 256K where the whole context is read from nothing within an estimated 10 minutes. The KV cache grows as the conversation fills it, taking VRAM back from the expert cache, so short chats keep the speed of a 4K context; `max` goes up to the trained length |
| **Memory** | Plans against the VRAM Windows grants. While running it shrinks its MoE expert caches in VRAM and RAM when other programs need the memory, and grows them back when they leave |
| **Models** | `dllm recommend` plans a catalog of Qwen, Llama, Granite and Muse Glimmer GGUFs on this PC and picks two; `dllm pull` downloads them, or any supported GGUF repository on Hugging Face |
| **Server** | `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and Anthropic's `/v1/messages`: SSE streaming, reasoning, tool calls, structured output from a JSON schema, model loading on demand |
| **Windows app** | Chat with Markdown and images, model downloads with recommendations, the server, and a tray icon to keep serving with the window closed |
| **Hardware** | Any D3D12 GPU (developed on an AMD RX 6800), x64 CPU with AVX2/FMA, Windows 10/11 |

## Why

- **Windows first, not Windows too.** Most consumer GPUs sit in Windows PCs, where local inference usually means WSL, a CUDA/ROCm toolkit or a Vulkan port. DirectLLM targets Windows directly, so it can tune for its memory manager, its I/O stack (unbuffered and overlapped reads, the page cache behind memory-mapped files) and its thread scheduling, and ship as a single .NET app with no SDK to install.
- **Direct3D 12 runs on nearly every GPU.** That covers AMD, NVIDIA and Intel (Arc and integrated), Qualcomm Adreno on Snapdragon X laptops, and any other GPU with a WDDM driver. On Windows, D3D12 is the API every vendor ships, certifies and tunes for games. It is also the one drivers keep working when the CUDA or ROCm toolkits don't cover a device.
- **No Vulkan.** On Windows, Vulkan driver quality varies by vendor, especially for compute and on Intel and Qualcomm hardware. D3D12 avoids that whole class of driver bugs and gaps.
- **Direct3D features with no cross-platform equivalent**, some already in use and some possible in theory:
  - **DXGI memory budgets.** The engine plans against the OS VRAM budget, wakes on budget-change notifications and gives its expert cache a lower residency priority than its other buffers, so it shrinks the cache as other applications claim VRAM and grows it back when they leave. `SetVideoMemoryReservation` could also reserve VRAM from the OS.
  - **DirectStorage.** NVMe reads straight into GPU memory, with GPU decompression. This fits expert streaming once a model no longer fits in RAM.
  - **Unified memory.** Integrated GPUs (Intel, AMD APUs, Snapdragon) share memory with the CPU. D3D12 heaps the CPU can see could run them without copies.
  - **Newer shader models.** Wave intrinsics (already used), SM 6.8 work graphs to keep MoE routing on the GPU without CPU round trips, and Shader Model 6.10's LinAlg matrix operations (in preview since April 2026) for the matrix units in recent GPUs.
  - **DirectML / Windows ML for NPUs.** On Copilot+ PCs, some work could go to the NPU.
  - **System integration.** Task Manager shows GPU usage per process. Hardware-accelerated GPU scheduling and process priorities let inference share the GPU politely with the desktop and games. Shared resources and PIX profiling work as they do for any D3D12 app.

## How it works

- **GPU.** Own HLSL compute kernels on D3D12, which read 4-bit and 8-bit weights directly with no fp16 copies. For prompt processing (prefill), the activations can be quantized to int8 the way llama.cpp's CPU path does it, so the matrix products use packed int8 dot products (shader model 6.4); a calibration on your GPU checks each such kernel choice and, over the first loads, times it against the plain one, keeping the faster. DirectML is used only where it measures faster: its matrix products are candidates in that calibration, and its long-context prefill attention runs only for head layouts the own attention kernels do not cover.
- **CPU.** AVX2/FMA kernels for every quant type, covering whatever the GPU doesn't hold.
- **Three tiers: VRAM, RAM and disk** (the GGUF file itself, memory-mapped). A planner (`dllm plan`) uses the calibrated bandwidths of your machine to decide which layers go to the GPU and how many MoE experts to cache in VRAM.
  - **MoE expert misses.** In decode, the CPU computes them from RAM. In prefill, they are uploaded.
  - **Hybrid models (Qwen3.5, Qwen4).** They keep checkpoints of their recurrent state, so a conversation can rewind and reuse its prefix.
- **Speculation.** The MTP layer drafts the next tokens on the GPU or the CPU, and the trunk verifies them in one batch; a rejected draft rolls the KV cache and the recurrent state back exactly, without recomputing.
- **Correctness.** Logits are checked against llama.cpp (`dllm dev parity` and the test suite).

Details: [`docs/design.md`](docs/design.md). The measurements behind the main choices: [`docs/decisions.md`](docs/decisions.md).

### Speed by tier

Each tier down costs speed. Here is Qwen3-30B-A3B Q4_K_M (18.6 GB, 17 GB of it MoE experts) decoding on the dev machine as its weights spill down from a 16 GB card:

| Where the experts are | Decode (tok/s) | |
|---|---|---|
| VRAM: 12 GB of them cached on a 16 GB card | ~86 | ███████████████ |
| VRAM and RAM: a smaller cache on an 8 GB card, the CPU computes the misses | ~51 | █████████ |
| RAM: all computed on the CPU (`--debug experts=cpu`; a 4 GB card keeps a small cache, ~29) | ~23 | ████ |
| Disk, NVMe SSD (8 GB of RAM for experts; est.) | ~10 | ██ |
| Disk, SATA SSD (8 GB of RAM for experts) | ~6 | █ |
| Disk, HDD (est.) | ~1 | ▏ |

Measured as in the table below (after a 486-token prompt; after a short prompt the first row gives about 77). Smaller cards and less RAM are simulated (`--debug hog-vram=N`, `--debug expert-arena=SIZE`), and the estimates come from the bytes read per token (65 MiB) and the compute time measured alongside. While the model fits in RAM, the disk only matters for loading. Once experts are read from it during decode, the disk sets the pace, so an NVMe SSD is recommended. All the measurements: [`docs/design.md`](docs/design.md#performance-measured).

## Performance

These figures come from an RX 6800 16 GB, a Ryzen 7 5700X, 32 GB of RAM and a SATA SSD, using the default plan and speculative decoding (`auto`). Each is the median of 3 runs after a warm-up run: a 486-token English prompt, then 256 tokens with greedy sampling and thinking off. They are in tokens per second.

| Model | Prefill | Decode |
|---|---|---|
| Qwen3-0.6B Q8_0 | ~4700 | ~294 |
| Qwen3-8B Q4_K_M | ~1060 | ~78 |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | ~310 | ~86 |
| Qwen3.5-0.8B Q8_0 | ~4200 | ~324 (~306 without speculation) |
| Qwen3.5-9B Q4_K_M | ~980 | ~70 |
| Qwen3.5-35B-A3B Q4_K_M (22 GB) | ~252 | ~69 |
| Qwen4-35B-A3B Q4_K_M (37 GB) | ~256 | ~66 (~57 without speculation) |
| Qwen2.5-0.5B Instruct Q8_0 | ~5700 | ~400 |
| Llama 3.2 1B Instruct Q8_0 | ~4000 | ~256 |
| Granite 4.2 3B Q4_K_M | ~1740 | ~123 |
| Muse Glimmer 1.5 30B Q4_K (15.7 GB) | ~350 | ~18 (~22 with `-c 4096`) |
| Qwen3-30B-A3B on a simulated 4 GB card (`--debug hog-vram=12G`) | ~173 | ~29 |
| Qwen3-30B-A3B, CPU only | ~41 | ~14 |

Measured on 2026-12-22, except Qwen2.5, Llama and Granite (2026-12-12) and Muse Glimmer (2026-12-30). Speculation applies to the models whose GGUF keeps the MTP layer (here Qwen3.5-0.8B and Qwen4); the Qwen3.5-9B file measured does not have it.

This prompt is a single batch that starts with an empty expert cache, so the MoE models' prefill above is bound by copying experts to the GPU. Long prompts run much faster: from 8K to 64K tokens of context Qwen4-35B-A3B prefills about 1400 tokens/s, and Qwen3.5-35B-A3B about 1500 at 8K, falling to about 500 at 64K as attention grows (`dllm dev ctxbench`).

More setups, the exact conditions and llama.cpp numbers for comparison are in [`docs/design.md`](docs/design.md#performance-measured).

## Quick start

Install the command-line tool from NuGet (Windows 10/11 x64, with the .NET 10 runtime):

```
dotnet tool install -g dllm

dllm recommend                                            # which catalog models suit this PC, with estimated speed
dllm pull qwen3-30b-a3b-q4_k_m                            # download one (resumable, SHA-256 checked)
dllm run  -m qwen3-30b-a3b-q4_k_m                         # run it by catalog id, repository or file path
dllm pull unsloth/Qwen3.5-9B-GGUF:Q8_0                    # any supported GGUF repository on Hugging Face
dllm plan -m Qwen4-35B-A3B-Q4_K_M.gguf                    # where each part will live, and the estimated speed
dllm run  -m Qwen4-35B-A3B-Q4_K_M.gguf                    # interactive chat (/help lists its commands)
dllm run  -m Qwen3-8B-Q4_K_M.gguf -p "Hello" --reasoning-effort off   # one prompt
dllm serve -m Qwen3-30B-A3B-Q4_K_M.gguf --port 3556       # OpenAI and Anthropic API server
```

`dllm recommend` picks two models for this PC: the most capable one that still runs at 5 tok/s or more, and the best experience, at 25 tok/s or more without reading the disk while it writes. `dllm pull` saves models under `%USERPROFILE%\DirectLLM\models` (`--models-dir` for another folder; Ctrl+C pauses and the same command resumes), where `-m` finds them. Split GGUFs (`-00001-of-00003.gguf`) load from any shard.

The server works with the official OpenAI clients:
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:3556/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)
```

And from .NET, with the [`DirectLLM`](https://www.nuget.org/packages/DirectLLM) package (`dotnet add package DirectLLM`):
```csharp
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

using var engine = Engine.Load(@"Qwen3-8B-Q4_K_M.gguf", new EngineOptions { Context = 8192 });
using var session = engine.CreateSession();
ChatMessage[] messages = [ChatMessage.User("Hello")];
await foreach (var piece in session.GenerateAsync(session.BuildChatPrompt(messages, ReasoningEffort.Off), engine.DefaultSampling(thinking: false),
                   new GenerationOptions { RenderSpecial = false }))
    Console.Write(piece.Text);
```

`EngineOptions` also takes an `ILogger` (`Logger`; nothing is logged without one), the folder of the prefix cache on disk (`PrefixCacheDirectory`; no disk cache without one) and the folder of the shader, calibration and hot-expert caches (`CacheDirectory`; with it, a MoE model uploads the experts its VRAM cache held last time while idle after a load, `PreloadHotExperts`).

To build from source you need the .NET 10 SDK: `dotnet build -c Release` puts `dllm.exe` in `src\DirectLLM.Cli\bin\Release\net10.0`. The Windows app builds with the rest; `dotnet run --project src/DirectLLM.App -c Release` starts it. Without a model it shows the recommended models for this PC and downloads one.

## Documentation

- [`docs/app.md`](docs/app.md): the desktop app's user guide: first run, getting models, chatting, settings, the server and tray, logs and troubleshooting.
- [`docs/reference.md`](docs/reference.md): building and testing, every CLI command and option, environment variables, the HTTP endpoints, the desktop app, the library API and the source layout.
- [`docs/design.md`](docs/design.md): architecture, the planner, the GPU kernels, the MoE cache, measured performance and known limits.
- [`docs/README.md`](docs/README.md): an index of all the docs, with the contributor guides, the decisions log and the roadmap.

## Contributing performance data

The engine is tuned on one PC (an RX 6800), and numbers from other hardware are the most useful contribution: NVIDIA RTX, Intel Arc, Radeon RX 7000/9000, integrated and Snapdragon GPUs above all. The repository carries an [Agent Skill](https://agentskills.io) that does the work: open a checkout in your coding agent and ask it to run the `tune-for-my-hardware` skill (`/tune-for-my-hardware` in Claude Code, Cursor and GitHub Copilot, `$tune-for-my-hardware` in Codex). Gemini CLI, Antigravity and OpenCode read the same folder; so far the skill has been run end to end only in Claude Code. It records your hardware, benchmarks with a fixed protocol, tries the config-level settings (debug keys and per-adapter defaults; no kernel or architecture changes) and opens a pull request from your fork: a per-hardware default when one measurably wins, otherwise a report under `docs/hardware/`. It asks before each download and long run; expect one to three hours. The rules it follows are in [`.agents/skills/tune-for-my-hardware`](.agents/skills/tune-for-my-hardware/SKILL.md).

## Status and limits

- Only the architectures listed above; Qwen2.5, Llama 3 and Granite 4.2 only as dense models.
- Muse Glimmer takes text only (no images, no DFlash draft model). On a 16 GB card its Q4_K file keeps one of 52 layers on the CPU at a 4K context. In a conversation longer than about 7000 tokens, going back more than 4096 tokens (editing an early message) reads the whole prompt again.
- IQ1_S, IQ1_M, TQ1_0, TQ2_0 and NVFP4 are not supported: files that use them do not load.
- An engine serves several sessions, but runs one forward pass at a time; the server answers one request at a time.
- Images only for Qwen3.5 and Qwen4; no video or audio.
- Tuned on one GPU (an RX 6800); see above for how to help.

## License

BSD 3-Clause, see [`LICENSE`](LICENSE); the bundled third-party components and their licenses are listed in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).
