# DirectLLM

DirectLLM runs LLMs locally, in C#, on Windows. It reads GGUF models and runs them on D3D12 compute shaders (through the Vortice.Windows checkout that NaiveDiffusion uses), on AVX2 CPU kernels, or on both. DirectML is available but optional.
It is a library with a CLI (`dllm`) and an OpenAI-compatible HTTP server.

Weights live in three tiers: VRAM, host RAM and SSD (the GGUF file itself).
- **Dense layers that don't fit in VRAM** run on the CPU.
- **MoE experts that don't fit in VRAM** are cached and uploaded on demand.
- **On the host, MoE experts** come from one of two sources:
  - the memory-mapped file (the OS page cache), the default when they fit in RAM;
  - a RAM arena of fixed slots filled by unbuffered SSD reads, the default when RAM is short, or whenever `--ram-budget` is given.

This lets a low-VRAM card run a model bigger than its memory, more slowly. [`docs/design.md`](docs/design.md) describes the architecture.

## Status
- **Models:** Qwen3 dense (`qwen3`) and Qwen3 MoE (`qwen3moe`); Qwen3.5 dense (`qwen35`, Gated DeltaNet hybrid) on the CPU only for now (see [`docs/research/qwen35.md`](docs/research/qwen35.md)); Qwen4 MoE (`qwen4exp`: hyper-connections, QSA sparse attention, n-gram embedding) on the CPU and the GPU (see [`docs/research/qwen4-llamacpp.md`](docs/research/qwen4-llamacpp.md)).
- **Quant types:** F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K and Q6_K on the CPU. The GPU kernels cover F32, F16, Q8_0, Q4_K and Q6_K.
- **Correctness:** `dllm parity` compares teacher-forced logits against llama.cpp. Top-1 agreement is 98-100% and the mean KL is 2-8e-3, the same order as llama.cpp with flash attention on vs off.

### Performance
Measured on an RX 6800 16 GB, a Ryzen 7 5700X, 32 GB RAM and a SATA SSD (562 MB/s), Release build. All figures are tok/s.

| Model | Setup | Prefill | Decode |
|---|---|---|---|
| Qwen3-8B Q4_K_M | all on GPU | ~520 | ~74 |
| Qwen3-8B Q4_K_M | `--hog 12` (about a 4 GB card) | ~51 | ~10.6 |
| Qwen3-8B Q4_K_M | CPU only | ~28 | ~5-7 |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | default: GPU + VRAM expert cache | ~210-240 | ~70 (54-61 after a 903-token prompt) |
| Qwen3-30B-A3B Q4_K_M | `--hog 8` (about an 8 GB card) | ~173 | ~41 (26-28 after a 903-token prompt) |
| Qwen3-30B-A3B Q4_K_M | `--hog 12` (experts on the CPU) | ~59 | ~19 |
| Qwen3-30B-A3B Q4_K_M | CPU only | ~32 | ~11-14 |
| Qwen3-30B-A3B Q4_K_M | `--hog 12 --backend gpu --ram-budget 8G` | ~5.6 | ~5 |
| Qwen3-30B-A3B Q4_K_M | `--hog 12 --backend gpu --ram-budget 4G` | ~5.6 | ~1.6 |

Decode figures are for 256 generated tokens unless noted. The `docs/design.md` performance section gives the exact conditions and the planner's estimates.

With a RAM budget smaller than the experts, decode is bound by the SSD:
- `dllm run` prints the SSD MiB read per token and the RAM arena hit rate.
- `dllm plan` estimates both.

## Build
Requirements:
- .NET 10 SDK.
- A checkout of Vortice.Windows next to this repository (`..\Vortice.Windows`).
- An x64 CPU with AVX2/FMA.
- For the GPU path, a D3D12 GPU.

```
dotnet build -c Release
dotnet test -c Release
```
The CLI ends up at `src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe`.

### Tests
Some tests need more than the build. Those skip, with a reason, when the machine lacks what they need. They carry a `Category` trait so `--filter` can select them:

| Category | Needs |
|---|---|
| `Gpu` | a hardware D3D12 adapter, and `DLLM_NO_GPU` not set to 1 |
| `Model` | GGUF test models in `DLLM_MODELS_DIR` (default `d:\downloads`): `Qwen3-0.6B-Q8_0.gguf`, `Qwen3-8B-Q4_K_M.gguf`, `Qwen3-30B-A3B-Q4_K_M.gguf` |
| `Slow` | `DLLM_SLOW_TESTS=1` (8B/30B parity, the 8K-context prefill; several minutes) |

The llama.cpp parity tests also use `llama-perplexity.exe`, which is found in this order:
1. `DLLM_LLAMA_BIN`;
2. a `llama.cpp\build\bin` next to the repository, or next to one of its parent folders.

```
dotnet test -c Release --filter "Category!=Gpu&Category!=Model"   # pure unit tests: no GPU, no models
dotnet test -c Release --filter "Category!=Slow"                  # everything but the slow tests
dotnet test -c Release --filter "Category=Gpu"                    # only the GPU tests
$env:DLLM_SLOW_TESTS=1; dotnet test -c Release                    # everything, slow tests included (PowerShell)
```

## CLI
```
dllm inspect   -m model.gguf [--all]
dllm tokenize  -m model.gguf -p "text" [--ids] [--no-parse-special]
dllm plan      -m model.gguf [--hog 8] [--ram-budget 8G]   # placement and estimated speed, without loading weights
dllm calibrate [-m model.gguf]                             # measure the cost model; with -m also the SSD holding the model
dllm run       -m model.gguf -p "prompt" [-n 256] [--raw] [--system S] [--no-think]
dllm chat      -m model.gguf [--system S] [-n 2048]        # REPL: /clear /stats /quit
dllm serve     -m model.gguf [--host 127.0.0.1] [--port 8080] [--api-key KEY]
dllm parity    -m model.gguf --kl-base file [--chunks N]   # logits vs llama.cpp (llama-perplexity --kl-divergence-base file)
```

### Options

**Device and placement.** `run`, `chat`, `serve`, `parity` and `plan` take all of these. The ones marked "plan" change the plan.

| Option | Meaning |
|---|---|
| `--backend auto\|cpu\|gpu` | Where to run. Auto picks the GPU when there is one, and for MoE models only when the plan says it is faster. With `cpu`, `plan` prints the CPU-only plan (plan). |
| `-ngl`, `--gpu-layers N` | Layers on the GPU, counted from the first. -1 means as many as fit (plan). |
| `--adapter N` | DXGI adapter index. -1 means the first hardware GPU (plan). |
| `--hog GiB` | Occupy this much VRAM first, to simulate a smaller card (plan). |
| `--experts auto\|resident\|cache\|cpu` | Where the MoE experts of GPU layers live (plan). |
| `--expert-slots N` | Cap on VRAM expert cache slots. 0 means as many as fit (plan). |
| `--miss cpu\|upload` | Expert cache misses in decode. Default `cpu` (plan). |
| `--prefill-miss cpu\|upload` | Expert cache misses in prefill. Default `upload`. |
| `--expert-source auto\|mmap\|arena` | Host copy of the experts: the mmap (page cache), or a RAM arena over unbuffered SSD reads. Auto uses the arena when the experts don't fit comfortably in free RAM (plan). |
| `--ram-budget SIZE` | Size of the RAM arena (`4G`, `512M`). Implies the arena (plan). |
| `--prefetch auto\|on\|off` | Read the next layer's predicted experts ahead into the arena. Auto enables it only on SSDs calibrated at 2 GB/s or more. |
| `--dml-attention auto\|on\|off` | Prefill attention over long contexts (batches whose keys reach 1536) through DirectML MultiheadAttention, 1.1-1.7x faster prompt processing from 2K to 8K context. Auto reserves its VRAM only when the plan has some to spare (weights first); on reserves it even at the cost of GPU layers. |
| `--prefill-stream auto\|on\|off` | Prefill batches of a partial offload's CPU layers run on the GPU, with their weights streamed per layer over PCIe, when the calibrated cost model says that is faster for the batch (8B on the dev machine: 12+ tokens); several times faster prompt processing on small cards. Auto reserves VRAM for a quarter of a layer plus a context-size KV buffer (55 MiB for Qwen3-8B at 4K) when it fits, or when the prefill gain of a typical turn outweighs the decode loss of the GPU layer it costs; not on integrated (UMA) GPUs. On forces it. |

**Run, chat and serve.** The context, batch and thread options also apply to `plan` and `parity` where they make sense.

| Option | Meaning |
|---|---|
| `-c`, `--ctx N` | Context size in tokens (default 4096). |
| `-b`, `--batch N` | Prefill batch size (default 256). |
| `-t`, `--threads N` | CPU threads (default: physical cores). |
| `--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed` | Sampling. Without them, the Qwen3 presets for thinking on or off apply. |
| `--repeat-penalty`, `--frequency-penalty`, `--presence-penalty` | Penalties (defaults 1, 0 and 0). |
| `--no-think` | Disable Qwen3 thinking (an empty think block). |

**Serve only.**

| Option | Meaning |
|---|---|
| `--host ADDR`, `--port N` | Bind address (default 127.0.0.1) and port (default 8080). |
| `--api-key KEY` | Require this bearer token on every endpoint except `/health` (or set `DLLM_API_KEY`). |
| `--allowed-host H` | Also accept this Host header (repeatable; `*` disables the check). |
| `--max-queue N` | Requests that may wait before a 503 (default 16). |
| `--cors` | Allow cross-origin requests from any origin. |
| `-a`, `--alias NAME` | Model id reported by the API (default: the file name). |

Sampling flags given to `serve` become the server's defaults. Without them, each request's own settings apply.

### Environment variables
Every variable is read once, by `EnvKnobs` (`src/DirectLLM/Runtime/EnvKnobs.cs`). This table copies `EnvKnobs.All`.

| Variable | Type | Default | Effect |
|---|---|---|---|
| `DLLM_PROFILE` | flag (=1) | off | CPU section timing, printed after `dllm run`; also per-kernel GPU regions unless `DLLM_PROFILE_GPU=0` |
| `DLLM_PROFILE_GPU` | flag (=0 turns off) | on | with `DLLM_PROFILE=1`: per-kernel GPU regions (their barriers serialize the GPU) |
| `DLLM_GPU_DECODE_LAYERS_PER_SUBMIT` | int > 0 | 4 | layers recorded per GPU submission for batches under 16 tokens |
| `DLLM_GPU_FRAMES` | int >= 2 | 8 | command allocators in flight |
| `DLLM_GPU_FRAME_SPIN_US` | long >= 0 | 500 | microseconds to spin on a frame fence before blocking |
| `DLLM_GPU_COMPUTE_UNITS` | int > 0 | 60 | compute units (AMD CUs, NVIDIA SMs) the GEMM tile choice assumes |
| `DLLM_DML_ATTENTION` | auto / on / off / int > 0 | unset | overrides --dml-attention; a number = on, with that minimum key count |
| `DLLM_PREFILL_STREAM_MIN_TOKENS` | int > 0 | unset | prefill stream: stream batches of at least this many tokens instead of the cost decision |
| `DLLM_EXPERT_PER_LAYER` | 1 / 0 | auto | force per-layer (1) or global (0) LRU partitions of the VRAM expert cache |
| `DLLM_EXPERT_IO` | "buffered" | unbuffered | expert arena SSD reads through the OS page cache |
| `DLLM_CPU_PREFETCH` | flag (=0 turns off) | on | CPU decode: idle threads prefetch the next step's weights (and the next layer's predicted CPU experts) into the CPU caches |
| `DLLM_TRACE` | flag (=1) | off | `dllm run`: print hidden-state checksums of every block |
| `DLLM_API_KEY` | string | none | `dllm serve`: bearer token when `--api-key` is not given |
| `DLLM_SLOW_TESTS` | flag (=1) | off | tests: run the slow model parity tests |
| `DLLM_NO_GPU` | flag (=1) | off | tests: skip the GPU tests |
| `DLLM_MODELS_DIR` | path | `d:\downloads` | tests: directory of the GGUF test models |
| `DLLM_LLAMA_BIN` | path | (dev machine) | tests: llama.cpp binaries for reference logits (else `llama.cpp\build\bin` next to the repository or a parent folder) |

## HTTP server
Endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`: SSE streaming, `reasoning_content` for Qwen3 thinking, `usage`, `stop`, and `enable_thinking` / `chat_template_kwargs.enable_thinking`.
- `POST /v1/completions`
- `POST /v1/tokenize`
- `POST /v1/detokenize`

Defaults and behaviour:
- **Binding and auth.** The server binds to 127.0.0.1. When a key is set, every endpoint except `/health` requires it as a bearer token.
- **Queueing.** Requests run one at a time from a bounded queue (503 when it is full), and the KV prefix is reused across turns.
- **Device loss.** If the GPU device is lost, that request gets a 503 `device_lost` and the engine recovers before the next request.

It works with the official OpenAI clients:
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
`EngineOptions.Placement` (`PlacementOptions`) holds the device and tier options; `EngineOptions.GpuLayers` and the other placement properties forward to it, so set `Placement` first in an initializer (after them it throws). `Engine.Plan(path, options)` returns the plan without loading the weights.

## Layout
- `src/DirectLLM`: the engine.
  - `Gguf`: the GGUF reader.
  - `Quant`: dequantization and activation quantization.
  - `Cpu`: AVX2 kernels and CPU blocks.
  - `Gpu`: the D3D12 device, HLSL shaders, GPU blocks and the MoE expert cache (`Gpu/Dml`: DirectML prefill attention).
  - `Model`: config, the block seam, KV cache, MoE routing and the forward pass.
  - `Storage`: the host expert arena and unbuffered SSD reads.
  - `Tokenizer`: BPE and ChatML.
  - `Runtime`: engine, session, sampler, model builder and calibration (`Runtime/Planning`: the placement planner).
- `src/DirectLLM.Server`: the OpenAI-compatible server.
- `src/DirectLLM.Cli`: `dllm`.
- `tools/GpuSpike`: the phase 0 GPU measurements.
- `tools/GpuBench`: the kernel benchmark.
- `tests/`: engine and server tests (`tests/DirectLLM.Tests/TestSupport`: shared helpers).
- `docs/`: design, project history, research notes, spike results and reviews (index in [`docs/README.md`](docs/README.md)).
