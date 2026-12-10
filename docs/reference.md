# DirectLLM reference

How to build, test and use DirectLLM: the CLI and its options, environment variables, the HTTP server and the library API. For what DirectLLM is and how it works, see the [README](../README.md) and [`design.md`](design.md).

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

## Tests
Some tests need more than the build. Those skip, with a reason, when the machine lacks what they need. They carry a `Category` trait so `--filter` can select them:

| Category | Needs |
|---|---|
| `Gpu` | a hardware D3D12 adapter, and `DLLM_NO_GPU` not set to 1 |
| `Model` | GGUF test models in `DLLM_MODELS_DIR` (default `d:\downloads`): the files listed in `tests/DirectLLM.Tests/TestSupport/TestModels.cs` (Qwen3 0.6B/8B/30B-A3B, Qwen3.5 0.8B/9B/35B-A3B, Qwen4-35B-A3B, the generated tiny Qwen4 models) |
| `Slow` | `DLLM_SLOW_TESTS=1` (8B/30B/35B parity, the 8K-context prefill, the 3072-token tiny Qwen4 parity that holds 3 GB of logits, a 30B device-loss recovery; several minutes) |

The tiny Qwen4 models (random weights; 31 MB for the CPU ones, 185-476 MB for the GPU-sized ones, so they are not in the repository) are built by a script; without them every Qwen4 model test skips with a reason that names it:
```
pwsh tools\gen-test-models.ps1                  # into $env:DLLM_MODELS_DIR (default d:\downloads)\tiny-qwen4-moe
pwsh tools\gen-test-models.ps1 -LlamaCpp e:\src\llama.cpp -Force
```
It downloads `tiny-random/qwen4-moe` (pinned revision), converts it with llama.cpp's `convert_hf_to_gguf.py` (a llama.cpp checkout with `qwen4exp`, found next to the repository like the binaries below), then runs `tests/DirectLLM.Tests/Data/gen_qwen4_tiny.py` and `gen_qwen4_wide.py`. With `uv` on the PATH it brings its own Python packages (torch, numpy, transformers 5); otherwise pass `-Python` with them installed. The outputs are deterministic. Set `DLLM_REQUIRE_TEST_MODELS=1` on a machine that must run the Qwen4 tests: a missing generated model then fails instead of skipping.

The llama.cpp parity tests also use `llama-perplexity.exe`, which is found in this order:
1. `DLLM_LLAMA_BIN`;
2. a `llama.cpp\build\bin` next to the repository, or next to one of its parent folders.

```
dotnet test -c Release --filter "Category!=Gpu&Category!=Model"   # pure unit tests: no GPU, no models
dotnet test -c Release --filter "Category!=Slow"                  # everything but the slow tests
dotnet test -c Release --filter "Category=Gpu"                    # only the GPU tests
$env:DLLM_SLOW_TESTS=1; dotnet test -c Release                    # everything, slow tests included (PowerShell)
```

## Commands
```
dllm run       -m model.gguf [--system S] [--reasoning-effort off]   # interactive chat (/help lists its commands)
dllm run       -m model.gguf -p "prompt" [-n 256] [--raw]             # one reply, then exit
dllm serve     -m model.gguf [--host 127.0.0.1] [--port 8080] [--api-key KEY]
dllm plan      -m model.gguf [--hog 8] [--ram-budget 8G]   # placement and estimated speed, without loading weights
dllm inspect   -m model.gguf [--all]
dllm calibrate [-m model.gguf]                             # measure the cost model; with -m also the SSD holding the model
```

Developer tools, hidden from `dllm --help` (`dllm dev` lists them):
```
dllm dev tokenize -m model.gguf -p "text" [--ids] [--no-parse-special]
dllm dev parity   -m model.gguf --kl-base file [--chunks N]   # logits vs llama.cpp (llama-perplexity --kl-divergence-base file)
dllm dev memory   [--probe-gib N] [--watch S]                 # the memory signals (DXGI, PDH, D3DKMT, RAM); with --probe-gib, N 1 GiB buffers and their read bandwidth
dllm dev hog      --gib G [--seconds S]                       # hold G GiB of VRAM in a second process until killed (pressure tests)
```

The chat (`dllm run` without `-p`):
```
Qwen3 0.6B Instruct (qwen3) · ctx 4096 · loaded in 1.3s
gpu: 28/28 layers on AMD Radeon RX 6800 + output head · VRAM 0.7 GiB, RAM 0.8 GiB
Type a message, or /help for commands. """ starts a multi-line block; Ctrl+C stops a reply.

> What is 2+3? Answer briefly.
Thinking…
Okay, the user is asking what 2 plus 3 is. ... 2 plus 3 equals 5.

2 + 3 = 5
18 prompt tokens · 97 generated · 255.1 tok/s
```
- Loading shows one `Loading <file>…` status line on a terminal, then a two-line summary: the model and context, where it runs and the memory it takes. `-v`/`--verbose` prints the placement, upload and memory details instead (as `serve` does). Warnings and memory-governor actions are always printed.
- The reasoning streams grey under `Thinking…`, the answer in the normal colour; `--show-thinking summary` replaces the reasoning with `thought for N tokens / Xs`, `none` leaves it out. Tool calls the model writes show as `tool call: name {arguments}` lines. Think and tool call tags never show (the reasoning comes from the session's token pieces, the calls from the server's tool call parser).
- Input: `> ` prompts a message. A line ending in `\` continues on the next; a line starting with `"""` opens a block (for pasting) that the next `"""` closes. A message that starts with `//` is sent with one leading `/`.
- Commands: `/help`, `/clear` (forget the conversation, keep the system prompt), `/system [TEXT]` (set the system prompt; no text clears it), `/think [on|off]` (no argument: toggle), `/reasoning [off|low|high|xhigh|default]` (no argument: show), `/show-thinking [full|summary|none]`, `/stats` (the last reply's full statistics, KV cache, expert cache and memory), `/quit`.
- Ctrl+C stops a reply and keeps what it wrote (a reply stopped before any answer is dropped with its message). At the prompt, Ctrl+C asks for a second one; the second, `/quit` or the end of the input exits.
- After each reply a grey line gives the prompt tokens (and how many came from the cache), the generated tokens and the decode speed.
- Colours use ANSI escapes (virtual terminal processing on Windows); they are off when the output is redirected or `NO_COLOR` is set. Input and output are UTF-8.

With `-p` the reply goes to stdout the same way, and the full statistics line to stderr (with `--verbose` also the expert-cache total and the memory lines). When stdout is redirected, only the answer is written there unless `--show-thinking` says otherwise, so `dllm run -m m.gguf -p "..." > answer.txt` gets just the answer.

Memory reporting:
- `dllm plan` prints the VRAM budget, the physically free VRAM (the card minus what all processes use), the usable VRAM and the bound that set it: `bound by the DXGI budget`, `bound by physically free - 816 MiB margin` (another program holds memory) or the VRAM limit. The plan's `GPU:` line repeats the bound.
- `dllm run --verbose` prints three `memory:` lines after loading and after a `-p` reply (`serve` after loading), and `/stats` in the chat prints them with the KV and expert-cache totals:
  ```
  memory: DXGI 12.9/14.9 GiB budget, non-local 0.1 GiB; adapter 13.4/16.0 GiB used by all processes (2.5 GiB physically free); ours 12.9 GiB dedicated + 0.1 GiB shared; demoted 0.0 GiB; RAM 23.2/31.9 GiB free, commit headroom 14.6 GiB, working set 1.0 GiB
  memory: expert cache 12/12 pages (12119/12119 MiB), last probe 459 456 469 490 496 496 503 468 497 496 496 493 GB/s
  memory: governor on (RAM, DXGI, PDH, D3DKMT), 1 checks, 0 pages released (0 MiB)
  ```
  `ours ... shared` and `demoted` rise when Windows moves our buffers to system memory; the probe line gives each expert-cache page's read bandwidth (`-` = dropped). Each governor action is logged as it happens: `memory: dropped expert cache pages 2,3 (2.0 GiB in system memory; D3DKMT reports 2.0 GiB demoted to system memory (+1.2 GiB); 3.5 GiB of VRAM held by other processes); 9/12 pages left`.

## Options

**Device and placement.** `run`, `serve`, `plan` and `dev parity` take all of these. The ones marked "plan" change the plan.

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

| `--speculative auto\|on\|off` | Speculative decoding with the model's multi-token-prediction (MTP) layer: each decode step drafts tokens with it and verifies them in one pass. The output is the same as without it (greedy: token for token). Auto turns it on where it measured faster: Qwen4 decoding on the CPU. On the GPU the draft layer (on the CPU) and the larger verify batch cost more than they save. Models without an MTP layer ignore it. |
| `--speculative-depth N` | Drafts per step, 1 to 3 (0: the model's default, 1). |

**Run and serve.** The context, batch and thread options also apply to `plan` and `dev parity` where they make sense.

| Option | Meaning |
|---|---|
| `-c`, `--ctx N` | Context size in tokens (default 4096). |
| `-b`, `--batch N` | Prefill batch size (default 256). |
| `-t`, `--threads N` | CPU threads (default: physical cores). |
| `--temperature`, `--top-k`, `--top-p`, `--presence-penalty`, `--seed` | Sampling. Each flag left out keeps the model card's value for thinking on or off: Qwen3 temperature 0.6 / top-p 0.95 / top-k 20 thinking, 0.7 / 0.8 / 20 not; Qwen3.5 1.0 / 0.95 / 20 thinking and 0.7 / 0.8 / 20 not, both with presence penalty 1.5; Qwen4 1.0 / 0.95 / 20 thinking, 0.7 / 0.8 / 20 with presence penalty 1.5 not thinking. The seed is random by default. Min-p, repeat and frequency penalties are server request fields only. |
| `--reasoning-effort off\|low\|high\|xhigh` | Thinking. `off` disables it (an empty think block); the default is the model's (thinking on; Qwen4: high). Qwen4 takes the level (the template's "Reasoning effort is set to ..." line); Qwen3 and Qwen3.5 only think or not, so `low`, `high` and `xhigh` mean thinking on. |

**Run only.**

| Option | Meaning |
|---|---|
| `-p`, `--prompt TEXT` | Answer this prompt and exit. Without it, `run` is an interactive chat (see [Commands](#commands); `/help` lists its commands, Ctrl+C stops a reply). |
| `--system TEXT` | System prompt. |
| `--show-thinking full\|summary\|none` | How the reasoning shows: streamed grey (`full`), one `thought for N tokens / Xs` line (`summary`) or not at all. Default: `full`, except `none` when `-p`'s stdout is redirected. `/show-thinking` changes it in the chat. |
| `-v`, `--verbose` | Print the placement, upload and memory details while loading (instead of the two-line summary), and after a `-p` reply. |
| `-n`, `--max-tokens N` | Most tokens per reply. Default: no limit; a reply ends at the end of the turn or when the context is full. |
| `--raw` | Complete the prompt as plain text, without the chat template, with the model's non-thinking sampling (needs `-p`). |
| `--show-top N` | Print the top N candidates after the prompt (debug; needs `-p`). |

**Serve only.**

| Option | Meaning |
|---|---|
| `--host ADDR`, `--port N` | Bind address (default 127.0.0.1) and port (default 8080). |
| `--api-key KEY` | Require this bearer token on every endpoint except `/health` (or set `DLLM_API_KEY`). |
| `--allowed-host H` | Also accept this Host header (repeatable; `*` disables the check). |
| `--max-queue N` | Requests that may wait before a 503 (default 16). |
| `--cors` | Allow cross-origin requests from any origin. |
| `--alias NAME` | Model id reported by the API (default: the file name). |

The sampling and `--reasoning-effort` flags given to `serve` are defaults, field by field. Each request starts from the model's preset for its own thinking mode (text completions: not thinking), the flags replace the fields they set, and the request's own fields replace both. `--reasoning-effort` applies to requests that set neither `reasoning_effort` nor `enable_thinking`.

## Environment variables
Every variable is read once, by `EnvKnobs` (`src/DirectLLM/Runtime/EnvKnobs.cs`). This table copies `EnvKnobs.All`.

| Variable | Type | Default | Effect |
|---|---|---|---|
| `DLLM_PROFILE` | flag (=1) | off | CPU section timing, printed after `dllm run`; also per-kernel GPU regions unless `DLLM_PROFILE_GPU=0` |
| `DLLM_PROFILE_GPU` | flag (=0 turns off) | on | with `DLLM_PROFILE=1`: per-kernel GPU regions (their barriers serialize the GPU) |
| `DLLM_GPU_DECODE_LAYERS_PER_SUBMIT` | int > 0 | 4 | layers recorded per GPU submission for batches under 16 tokens |
| `DLLM_GPU_FRAMES` | int >= 2 | 8 | command allocators in flight |
| `DLLM_GPU_FRAME_SPIN_US` | long >= 0 | 500 | microseconds to spin on a frame fence before blocking |
| `DLLM_GPU_COMPUTE_UNITS` | int > 0 | 60 | compute units (AMD CUs, NVIDIA SMs) the GEMM tile choice assumes |
| `DLLM_DML_ATTENTION` | auto / on / off / int > 0 | unset | the mode when --dml-attention is auto (the flag wins); a number = on, with that minimum key count |
| `DLLM_PREFILL_STREAM_MIN_TOKENS` | int > 0 | unset | prefill stream: stream batches of at least this many tokens instead of the cost decision |
| `DLLM_EXPERT_PER_LAYER` | 1 / 0 | auto | force per-layer (1) or global (0) LRU partitions of the VRAM expert cache |
| `DLLM_EXPERT_IO` | "buffered" | unbuffered | expert arena SSD reads through the OS page cache |
| `DLLM_MEMORY_GOVERNOR` | flag (=0 turns off) | on | the memory governor's checks at step boundaries (drops expert-cache pages found in system memory); reporting stays on |
| `DLLM_KMT` | flag (=0 turns off) | on | read D3DKMTQueryStatistics (undocumented; used only after its layout check passes) |
| `DLLM_CPU_PREFETCH` | flag (=0 turns off) | on | CPU decode: idle threads prefetch the next step's weights (and the next layer's predicted CPU experts) into the CPU caches |
| `DLLM_HC_FUSED` | flag (=0 turns off) | on | Qwen4 on the GPU: the fused hyper-connection mixer kernels in decode-sized batches |
| `DLLM_TRACE` | flag (=1) | off | `dllm run`: print hidden-state checksums of every block |
| `DLLM_API_KEY` | string | none | `dllm serve`: bearer token when `--api-key` is not given |
| `DLLM_SLOW_TESTS` | flag (=1) | off | tests: run the slow model parity tests |
| `DLLM_NO_GPU` | flag (=1) | off | tests: skip the GPU tests |
| `DLLM_MODELS_DIR` | path | `d:\downloads` | tests: directory of the GGUF test models |
| `DLLM_LLAMA_BIN` | path | (dev machine) | tests: llama.cpp binaries for reference logits (else `llama.cpp\build\bin` next to the repository or a parent folder) |
| `DLLM_REQUIRE_TEST_MODELS` | flag (=1) | off | tests: fail instead of skip when a generated test model (`tools\gen-test-models.ps1`) is missing |

## HTTP server
Endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`: SSE streaming, `reasoning_content` for thinking, `usage`, `stop`, `reasoning_effort` (`off`, `low`, `high`, `xhigh`; every model, levels as for `--reasoning-effort`) and its older switch `enable_thinking` (`false` with an effort other than `off` is a 400), `preserve_thinking` (Qwen4), all three at the top level or in `chat_template_kwargs`, and tool calling (below).
- `POST /v1/completions`
- `POST /v1/tokenize`
- `POST /v1/detokenize`

Defaults and behaviour:
- **Sampling and length.** Request fields `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `repeat_last_n` (-1 = whole context), `seed` (negative = random) and `cache_prompt` (default true) apply over the `serve` defaults and the model's preset. `max_tokens` / `max_completion_tokens` default to the rest of the context.
- **Binding and auth.** The server binds to 127.0.0.1. When a key is set, every endpoint except `/health` requires it as a bearer token.
- **Queueing.** Requests run one at a time from a bounded queue (503 when it is full), and the KV prefix is reused across turns.
- **Device loss.** If the GPU device is lost, that request gets a 503 `device_lost` and the engine recovers before the next request.
- **Memory.** `/health` has a `memory` object (null without a model governor), read without waiting for a running request. Bytes; `null` marks a signal this machine does not provide:
  - `vram_budget`, `vram_usage`, `non_local_usage`: DXGI, this process (accounting: demoted buffers stay in `vram_usage`).
  - `adapter_dedicated_total`, `adapter_dedicated_used`, `physical_free`: the card, all processes (PDH).
  - `process_dedicated`, `process_shared`: this process (PDH; demoted buffers count as shared).
  - `demoted`: bytes Windows demoted to system memory (D3DKMT); `demotion_detected`: that, or a probed page below the system-memory bandwidth.
  - `ram_available`, `ram_total`, `commit_available`, `working_set`.
  - `sources` (the signals in use), `governor` (`on`/`off`), `checks` (read probes run), `pages_released`, `bytes_released`, `last_action`, `last_action_time`.
  - `elastic`: per shrinkable item (the expert cache) `name`, `bytes`, `max_bytes`, `pages`, `live_pages`, `last_probe_gb_per_s` (per page; null = dropped or not probed).

Tool calling (chat, OpenAI format; Qwen3 writes JSON calls, Qwen3.5 and Qwen4 Qwen3-Coder XML calls, rendered and parsed as their GGUF templates define them):
- **Request.** `tools` (`[{"type": "function", "function": {"name", "description", "parameters"}}]`), `tool_choice` (`"auto"` default, `"none"`, `"required"`, `{"type": "function", "function": {"name": "f"}}`) and `parallel_tool_calls` (default true; false ends the reply after the first call). History: assistant messages with `tool_calls` (`id`, `function.name`, `function.arguments` as a JSON string) and `tool` messages with `tool_call_id`. `reasoning_content` (or `reasoning`) on assistant messages is passed to the template.
- **Response.** `message.tool_calls` (`id` `call_...`, `type` `function`, `function.arguments` a JSON object as a string), `content` null when there is no text, `finish_reason` `"tool_calls"`. Streaming sends `delta.tool_calls` chunks: the first of a call has `index`, `id`, `type` and `function.name` with empty arguments, later ones `index` and `function.arguments` fragments (Qwen3.5/Qwen4: one parameter at a time; Qwen3: the whole call at its end). Reasoning still streams as `reasoning_content`; stop strings apply only to the answer text.
- **tool_choice.** `none` leaves the tools out of the prompt. `required` and a named function make the answer start with a call (after the think block when thinking); there is no grammar, so the arguments are the model's own and are not validated against the schema. Output that only looks like a call (its start does not parse) is returned as content.

It works with the official OpenAI clients:
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)

tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r = client.chat.completions.create(model="x", tools=tools, messages=[{"role": "user", "content": "Weather in Paris?"}])
print(r.choices[0].finish_reason, r.choices[0].message.tool_calls)
```

## Library
```csharp
using var engine = Engine.Load(@"d:\downloads\Qwen3-8B-Q4_K_M.gguf", new EngineOptions { ContextSize = 4096 });
using var session = engine.CreateSession();
await foreach (var piece in session.ChatAsync(messages, SamplingOptions.Qwen3NoThinking, new ChatOptions { ReasoningEffort = ReasoningEffort.Off }))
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
- `docs/`: design, project history, research notes, spike results and reviews (index in [`README.md`](README.md)).
