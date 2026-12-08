# DirectLLM design (v1)

Local LLM inference engine in C# on Windows, built on the Vortice.Windows checkout NaiveDiffusion uses (D3D12 + DirectML).
First version: a library, a CLI, and an OpenAI-compatible HTTP server. A GUI may follow.
Research notes: `docs/research/*.md`.

## Goals and constraints
- GGUF input (Qwen3 dense, Qwen3 MoE first). Quant types: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K. Own quant format later if needed.
- Must run on low-VRAM GPUs, slower is acceptable. Weights may live in VRAM, host RAM, or on SSD (the GGUF file itself). Parts may run on the CPU.
- Dev machine: RX 6800 16 GB (RDNA2), Ryzen 7 5700X (8C/16T, AVX2), 32 GB RAM, .NET 10. Low VRAM is simulated with a budget option plus a VRAM "hog" (NaiveDiffusion `--hog`).
- Correctness reference: llama.cpp CPU build at `C:\Users\asaka\Source\llama.cpp\build\bin` (llama-simple, llama-tokenize, llama-eval-callback, llama-perplexity, llama-cli).
- Test models in `d:\downloads`: Qwen3-0.6B-Q8_0, Qwen3-8B-Q4_K_M, Qwen3-30B-A3B-Q4_K_M.

## Why not "DirectML graphs only"
DirectML operators are compiled per shape and their only weight quantization is int8 Dequantize into a temporary fp16 buffer.
For an autoregressive LLM this is a structural mismatch:
1. Decode is a batch-1 matrix-vector product, memory-bandwidth bound. A separate dequantize-to-fp16 pass reads 4-bit weights and writes and re-reads 16-bit ones: roughly 3-5x the bytes of a fused kernel. Q4_K/Q6_K block layouts can't be expressed with DML Dequantize at all.
2. The KV length changes every token. DML graphs need fixed sizes: we would have to compile per length or bucket, and masks only exist inside MultiheadAttention.
3. NaiveDiffusion itself runs its Qwen3 text encoder on the CPU for exactly reason 2.

Decision: **one D3D12 device shared by DirectML and our own HLSL compute shaders, recorded into the same command list.**
- Custom HLSL ("shader extensions") for everything shape-dynamic or quantization-specific: fused dequant matvec, embedding lookup, RMSNorm, RoPE, KV-cache write, attention over the cache, SiLU*mul, residual add, MoE router top-k, expert-indexed matvec.
- DirectML operators where shapes are static and they win: prefill GEMMs on fp16 weights (DML GEMM uses vendor metacommands), maybe prefill attention via MultiheadAttention with padded sizes. This is an optimization phase after correctness, kept behind the same op interface, benchmarked against our own tiled GEMM. If DML loses or is too awkward, drop it without changing the rest.
- Shaders compiled at runtime with Vortice.Dxc (dxcompiler.dll from Vortice.Dxc.Native), SM 6.0+, cached on disk by source hash. Bindings: root signature with root constants + root UAV/SRV descriptors on raw ByteAddressBuffers (GPU virtual addresses). This needs no descriptor heap for custom kernels; DML still uses its descriptor heap and binding table.

## Solution layout (created with dotnet CLI)
```
DirectLLM.slnx
Directory.Build.props / Directory.Build.targets   (net10.0, unsafe, nullable; strip Vortice runtimes tree like NaiveDiffusion)
src/DirectLLM/            classlib - engine
  Gguf/          GgufFile (mmap reader, metadata, tensor table), GgmlType + block sizes
  Quant/         CPU dequant + dot kernels per ggml type (scalar reference + AVX2)
  Tokenizer/     BPE (gpt2 byte-level, qwen2 pre-tokenizer), special-token partition, ChatTemplate (ChatML for Qwen3)
  Model/         ModelConfig (from GGUF metadata), Qwen3Model (dense + MoE), forward pass written against IOps
  Compute/       IOps abstraction, tensors/handles, placement types
    Cpu/         CpuOps (multithreaded, SIMD)
    Gpu/         GpuDevice (D3D12 + DML device, queue, fence), buffers/heaps, ShaderCompiler (Dxc), Kernels (one class per HLSL), GpuOps
    Gpu/Shaders/*.hlsl  (embedded resources)
  Runtime/       Planner (placement), WeightStore (tiers: VRAM / host / file), ExpertCache, KvCache, Session (prefix reuse), Sampler, Generator
src/DirectLLM.Server/     classlib - ASP.NET Core minimal API (FrameworkReference Microsoft.AspNetCore.App), OpenAI-compatible
src/DirectLLM.Cli/        console - `dllm` (System.CommandLine)
tests/DirectLLM.Tests/    xunit - GGUF, dequant, tokenizer, op parity CPU vs GPU, end-to-end vs llama.cpp
```
Vortice referenced by ProjectReference to `..\..\..\Vortice.Windows\src\` (Direct3D12, DXGI, DirectML, Dxc), like NaiveDiffusion. Any Vortice gap: a branch in a git worktree beside the checkout (NaiveDiffusion keeps using main), with a change log file.

## Core abstractions
- `GgufFile`: memory-mapped, zero-copy `ReadOnlySpan<byte>` / pointer per tensor, offsets validated. Holds the file for the SSD tier: an mmap page that isn't touched isn't in RAM.
- `WeightRef`: tensor name, ggml type, shape (ne0 = n_in), byte range in the file. Expert tensors are sliced per expert.
- `IOps`: the operations the model forward needs, on `Tensor` handles that live on one device:
  `Embed, RmsNorm, RmsNormHeads, MatMul(weight, x[n_tokens]) , Rope, KvStore, Attention(causal, past length), SiluMul, Add, MoeRoute (softmax, top-k, normalize), MoeExperts, CopyTo(other device)`.
  CpuOps executes immediately. GpuOps records into the current command list; `Flush()` submits and waits (sync points: end of token, readback of router ids when experts aren't all resident, CPU/GPU boundary).
- Forward is written once against IOps; per-layer placement picks the IOps instance. The hidden state crosses devices only at placement boundaries (n_embd floats per token).
- Activations fp32. KV cache fp16 (configurable later). Weights stay in their GGUF quant format on every tier; dequant happens inside kernels.

## Kernels (GPU)
- `matvec_<type>`: one workgroup per (group of) output rows, wave/groupshared reduction, fused dequant. Variants for n_tokens = 1 and a small-batch variant (n <= 8). Types: Q8_0, Q4_K, Q6_K, F16, F32 first (covers the test models), then Q4_0/Q4_1/Q5_0/Q5_1/Q5_K/BF16.
- `gemm_<type>`: prefill tile GEMM, dequant tile into groupshared. Later optionally DML GEMM on fp16.
- `get_rows_<type>`, `rmsnorm`, `rmsnorm_heads`, `rope_neox`, `kv_store`, `attn_decode` (split-K flash-decoding over the cache, GQA), `attn_prefill` (causal, tiled), `silu_mul`, `add`, `softmax_topk` (MoE router), `matvec_expert_<type>` (expert ids from a buffer, so fully-resident MoE needs no readback).
- Logits read back to the host each step; sampling on the CPU.

## Placement and tiers (planner)
Strata-shaped: inventory (from GGUF headers) -> pure solver (inventory, hardware, options) -> plan; `dllm plan --dry-run` prints it.
- Hardware probe: DXGI budget (QueryVideoMemoryInfo), physical RAM, available RAM.
- Options: `--vram-budget`, `--ram-budget`, `--ctx`, `--placement auto|gpu|cpu`, `--hog`.
- Fixed costs first: KV cache for ctx, activations/scratch, logits, upload ring.
- Dense models: per layer one of
  - `Gpu`: weights resident in VRAM.
  - `GpuStreamed`: weights copied from host (mmap'd file pages or a host buffer) into a double-buffered VRAM window each forward (good for prefill, PCIe-bound for decode).
  - `Cpu`: layer computed by CpuOps straight from the mmap (DRAM-bound; usually better than streaming for decode).
  Layers fill VRAM in order (embeddings lookup stays on CPU from the mmap, output head kept on GPU if it fits). The rest are Cpu by default, GpuStreamed during prefill when n_tokens is large (option).
- MoE models: non-expert weights (attention, norms, router, embeddings/head) are resident; routed experts get a VRAM slot cache (LRU, O(1) intrusive list, all hits pinned before misses evict) filled from the file via the upload ring. The canonical copy is the GGUF mmap (OS page cache = RAM tier; cold pages come from SSD). Per MoE layer: router on GPU -> read back expert ids -> ensure slots -> expert kernels read slot table. Later: CPU computes misses instead of uploading, prefetch, hot-list preload.
- SSD: v1 relies on mmap + OS page cache (simple, works when the file is bigger than RAM). Later: unbuffered overlapped reads (FILE_FLAG_NO_BUFFERING) into an aligned host arena for experts, to avoid page-cache double copies.
- VRAM pitfalls from NaiveDiffusion: max buffer < 4 GiB (split weight heaps), avoid near-4 GiB sizes, MakeResident before submit, wide margin because the DXGI budget shrinks, check device-removed after every wait.

## Runtime
- `Session`: token history + KV cache; `Sync(tokens)` reuses the longest common prefix (ds4 session_sync).
- `Sampler`: greedy, temperature, top-k, top-p, min-p, repeat/frequency/presence penalties, seed. llama.cpp order.
- `Generator`: prefill in chunks (e.g. 512 tokens), then decode; streaming `IAsyncEnumerable<TokenPiece>`; stop on EOG ids or stop strings; incremental UTF-8 detokenization. Separates `<think>...</think>` into reasoning for the server.

## Library API (sketch)
```csharp
using var engine = Engine.Load("d:/downloads/Qwen3-8B-Q4_K_M.gguf", new EngineOptions { ContextSize = 4096, VramBudget = 2L << 30 });
using var chat = engine.CreateSession();
await foreach (var piece in chat.ChatAsync(messages, new SamplingOptions { Temperature = 0.6f }, ct))
    Console.Write(piece.Text);
```

## CLI (`dllm`)
- `dllm inspect -m model.gguf` - metadata, tensors, types, sizes.
- `dllm plan -m ... [--vram-budget 4G]` - placement dry run.
- `dllm run -m ... -p "prompt" [-n 256] [--raw]` - one-shot.
- `dllm chat -m ...` - REPL (`/clear`, `/stats`, `/quit`).
- `dllm serve -m ... [--host 127.0.0.1] [--port 8080]`.
- `dllm bench -m ...` - prefill / decode tok/s.
- Common: `--ctx --vram-budget --ram-budget --placement --hog --threads --backend gpu|cpu --temp --top-k --top-p --min-p --seed --no-think`.

## HTTP server
ASP.NET Core minimal API. One inference worker thread with a request queue (single session at a time in v1, KV prefix reuse across requests).
`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (stream via SSE, `data: [DONE]`, `reasoning_content`, `usage`), `POST /v1/completions`, `POST /v1/tokenize`.

## Testing
- Unit: GGUF parse, dequant per type vs reference values from llama.cpp (`llama-eval-callback` dumps or a small C# port checked against them), tokenizer vs `llama-tokenize` on a varied corpus (CJK, emoji, code, whitespace runs, digits).
- Op parity: every GPU kernel vs CpuOps on random data (tolerances per type).
- End-to-end: greedy continuation matches `llama-simple` for the same prompt (first N tokens); logits top-k overlap; perplexity close to `llama-perplexity` on a small text.
- Low-VRAM: same outputs with `--vram-budget` 1/2/4 GB and with `--placement cpu`.

## Phases
1. Skeleton + GGUF + dequant + tokenizer + CpuOps + Qwen3 dense forward + sampler + generator. `dllm run` produces llama.cpp-matching greedy text on 0.6B and 8B (CPU only).
2. GPU device + shader compiler + kernels + GpuOps; full-VRAM GPU run matches CPU. Prefill GEMM.
3. CLI completion + HTTP server.
4. Planner + per-layer placement (Gpu / Cpu / GpuStreamed) + VRAM budget/hog; low-VRAM runs of 8B.
5. MoE: Qwen3-30B-A3B with resident non-experts + VRAM expert cache + mmap/SSD tier.
6. Performance: AVX2 CPU kernels, DML GEMM experiment for prefill, expert prefetch, unbuffered SSD reads.
Phases 1 and 2 can be built in parallel once IOps is fixed (GPU kernels are tested against CpuOps / Quant reference).
