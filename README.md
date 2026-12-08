# DirectLLM

Local LLM inference in C# on Windows: GGUF models, D3D12 compute shaders (via the Vortice.Windows checkout used by NaiveDiffusion, with DirectML available), and AVX2 CPU kernels.
It is a library with a CLI (`dllm`) and an OpenAI-compatible HTTP server.

Weights can live in three tiers: VRAM, host RAM and SSD (the GGUF file itself).
Layers or MoE experts that don't fit in VRAM run on the CPU or are cached and uploaded on demand. This lets low-VRAM cards run models bigger than their memory, more slowly.
On the host, MoE experts come either from the memory-mapped file (OS page cache; the default when they fit in RAM) or from an explicit RAM arena of fixed slots filled by unbuffered SSD reads (the default when RAM is short, or with `--ram-budget`). See "RAM / SSD tiers" in `docs/design.md`.

## Status
- Models: Qwen3 dense (`qwen3`) and Qwen3 MoE (`qwen3moe`).
- Quant types: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K on the CPU. The GPU kernels cover Q8_0, Q4_K, Q6_K, F16 and F32.
- Correctness: teacher-forced logits are compared against llama.cpp (`dllm parity`). Top-1 agreement is 98-100% and the mean KL is 2-8e-3, the same order as llama.cpp with flash attention on vs off.

Measured on an RX 6800 16 GB, Ryzen 7 5700X and 32 GB RAM, Release build. All figures are tok/s.

| Model | Setup | Prefill | Decode |
|---|---|---|---|
| Qwen3-8B Q4_K_M | all on GPU | ~520 | ~68 |
| Qwen3-8B Q4_K_M | `--hog 12` (about a 4 GB card) | ~51 | ~10 |
| Qwen3-8B Q4_K_M | CPU only | ~28 | ~5-7 |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | GPU + VRAM expert cache | ~280 | ~50 |
| Qwen3-30B-A3B Q4_K_M | `--hog 8` (about an 8 GB card) | ~190 | ~28 |
| Qwen3-30B-A3B Q4_K_M | CPU only | ~32 | ~11-14 |
| Qwen3-30B-A3B Q4_K_M | `--hog 12 --backend gpu --ram-budget 8G` (SATA SSD, 562 MB/s) | ~5.6 | ~5 |
| Qwen3-30B-A3B Q4_K_M | `--hog 12 --backend gpu --ram-budget 4G` (SATA SSD) | ~5.6 | ~1.6 |

With a RAM budget smaller than the experts, decode is bound by the SSD: `dllm run` prints the SSD MiB read per token and the RAM arena hit rate, and `dllm plan` estimates both.

## Build
Requirements:
- .NET 10 SDK.
- A checkout of Vortice.Windows next to this repository (`..\Vortice.Windows`).
- An x64 CPU with AVX2/FMA.
- For the GPU path, a D3D12 GPU.

```
dotnet build -c Release
dotnet test -c Release            # DLLM_SLOW_TESTS=1 adds the 8B/30B parity tests
```
The CLI ends up at `src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe`.

## CLI
```
dllm inspect  -m model.gguf
dllm plan     -m model.gguf [--hog 8] [--ram-budget 8G]  # placement and estimated speed, without loading weights
dllm calibrate [-m model.gguf]                   # measure the cost model; with -m also the SSD holding the model
dllm run      -m model.gguf -p "prompt" [-n 256] [--temp 0] [--no-think] [--raw]
dllm chat     -m model.gguf                      # REPL: /clear /stats /quit
dllm serve    -m model.gguf [--port 8080] [--api-key KEY]
dllm tokenize -m model.gguf -p "text"
dllm parity   ...                                # logits vs llama.cpp (llama-perplexity KL base file)
```
Options shared by run, chat and serve:

| Option | Meaning |
|---|---|
| `--backend auto\|cpu\|gpu` | Where to run. Auto picks the GPU when the plan says it is faster. |
| `-ngl N` | Layers on the GPU, counted from the first. -1 means as many as fit. |
| `--hog GiB` | Occupy this much VRAM first, to simulate a smaller card. |
| `--experts auto\|resident\|cache\|cpu` | Where MoE experts of GPU layers live. |
| `--expert-slots N` | Cap on VRAM expert cache slots. |
| `--miss cpu\|upload`, `--prefill-miss cpu\|upload` | What to do on an expert cache miss. |
| `--expert-source auto\|mmap\|arena` | Host copy of the experts: the mmap (page cache) or a RAM arena over unbuffered SSD reads. Auto uses the arena when the experts don't fit comfortably in free RAM. |
| `--ram-budget SIZE` | Size of the RAM arena (`4G`, `512M`); implies the arena. |
| `--prefetch auto\|on\|off` | Read ahead the next layer's predicted experts into the arena. Auto enables it only on SSDs calibrated at 2 GB/s or more. |
| `-c` | Context size. |
| `-b` | Prefill batch size. |
| `-t` | CPU threads. |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed` | Sampling. |

## HTTP server
Endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`: SSE streaming, `reasoning_content` for Qwen3 thinking, `usage`, `stop`, `enable_thinking` / `chat_template_kwargs.enable_thinking`.
- `POST /v1/completions`
- `POST /v1/tokenize`
- `POST /v1/detokenize`

Defaults and behaviour:
- It binds to 127.0.0.1. When a key is set, a bearer API key is required on every endpoint except /health.
- Requests run one at a time from a bounded queue (503 when full), and the KV prefix is reused across turns.

Works with the official OpenAI clients:
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)
```

## Library
```csharp
using var engine = Engine.Load(@"d:\downloads\Qwen3-8B-Q4_K_M.gguf", new EngineOptions { ContextSize = 4096 });
using var session = engine.CreateSession();
await foreach (var piece in session.ChatAsync(messages, SamplingOptions.Qwen3NoThinking, new ChatOptions { EnableThinking = false }))
    Console.Write(piece.Text);
```

## Layout
- `src/DirectLLM`: the engine.
  - `Gguf`: GGUF reader.
  - `Quant`: dequantization.
  - `Cpu`: AVX2 kernels and CPU blocks.
  - `Gpu`: D3D12 device, HLSL shaders, GPU blocks, MoE cache.
  - `Model`: config, block seam, forward pass.
  - `Tokenizer`: BPE and ChatML.
  - `Runtime`: engine, session, sampler, planner.
- `src/DirectLLM.Server`: the OpenAI-compatible server.
- `src/DirectLLM.Cli`: `dllm`.
- `tools/GpuSpike`: GPU measurements from phase 0.
- `docs/`: design, research notes, spike results and reviews.
