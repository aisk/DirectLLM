# DirectLLM history

The project log: the original v1 design, the review decisions, and the notes and measurements of each phase, in the
order they were written. It used to be `design.md`; that file now describes the current architecture, and its
performance table is the one place for current numbers. Entries below are kept as written (paths, option names and
numbers are those of their time; for example `--vram-budget` became `--hog` / `-ngl`, and `GpuStreamed` was never
built).

Later work (not phase-logged here): the RAM / SSD tier failure-path fixes (`reviews/storage-tiers-review.md`) and the
tech-debt refactor (`reviews/tech-debt-assessment.md`: PlacementOptions and `Engine.Plan`, GpuDevice / GpuMoe split into
files, EnvKnobs, `Runtime/ModelBuilder` and `Runtime/Planning`, test regrouping, this split of the docs).

The features that followed the phase notes (speculation, the server APIs, the memory governor, the catalog, the
new quant types, image input, the app, the dense families) are summarized at the end, followed by the measurement logs
moved out of `design.md` when its performance table was re-measured.

## Original v1 design

Local LLM inference engine in C# on Windows, built on the Vortice.Windows checkout NaiveDiffusion uses (D3D12 + DirectML).
First version: a library, a CLI, and an OpenAI-compatible HTTP server. A GUI may follow.
Research notes: `docs/research/*.md`.

### Goals and constraints
- GGUF input (Qwen3 dense, Qwen3 MoE first). Quant types: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K. Own quant format later if needed.
- Must run on low-VRAM GPUs, slower is acceptable. Weights may live in VRAM, host RAM, or on SSD (the GGUF file itself). Parts may run on the CPU.
- Dev machine: RX 6800 16 GB (RDNA2), Ryzen 7 5700X (8C/16T, AVX2), 32 GB RAM, .NET 10. Low VRAM is simulated with a budget option plus a VRAM "hog" (NaiveDiffusion `--hog`).
- Correctness reference: llama.cpp CPU build at `C:\Users\asaka\Source\llama.cpp\build\bin` (llama-simple, llama-tokenize, llama-eval-callback, llama-perplexity, llama-cli).
- Test models in `d:\downloads`: Qwen3-0.6B-Q8_0, Qwen3-8B-Q4_K_M, Qwen3-30B-A3B-Q4_K_M.

### Why not "DirectML graphs only"
DirectML operators are compiled per shape and their only weight quantization is int8 Dequantize into a temporary fp16 buffer.
For an autoregressive LLM this is a structural mismatch:
1. Decode is a batch-1 matrix-vector product, memory-bandwidth bound. A separate dequantize-to-fp16 pass reads 4-bit weights and writes and re-reads 16-bit ones: roughly 3-5x the bytes of a fused kernel. Q4_K/Q6_K block layouts can't be expressed with DML Dequantize at all.
2. The KV length changes every token. DML graphs need fixed sizes: we would have to compile per length or bucket, and masks only exist inside MultiheadAttention.
3. NaiveDiffusion itself runs its Qwen3 text encoder on the CPU for exactly reason 2.

Decision: **one D3D12 device shared by DirectML and our own HLSL compute shaders, recorded into the same command list.**
- Custom HLSL ("shader extensions") for everything shape-dynamic or quantization-specific: fused dequant matvec, embedding lookup, RMSNorm, RoPE, KV-cache write, attention over the cache, SiLU*mul, residual add, MoE router top-k, expert-indexed matvec.
- DirectML operators where shapes are static and they win: prefill GEMMs on fp16 weights (DML GEMM uses vendor metacommands), maybe prefill attention via MultiheadAttention with padded sizes. This is an optimization phase after correctness, kept behind the same op interface, benchmarked against our own tiled GEMM. If DML loses or is too awkward, drop it without changing the rest.
- Shaders compiled at runtime with Vortice.Dxc (dxcompiler.dll from Vortice.Dxc.Native), SM 6.0+, cached on disk by source hash. Bindings: root signature with root constants + root UAV/SRV descriptors on raw ByteAddressBuffers (GPU virtual addresses). This needs no descriptor heap for custom kernels; DML still uses its descriptor heap and binding table.

### Solution layout (created with dotnet CLI)
```
DirectLLM.slnx
Directory.Build.props / Directory.Build.targets   (net10.0, unsafe, nullable; strip Vortice runtimes tree like NaiveDiffusion)
src/DirectLLM/            classlib - engine
  Gguf/          GgufFile (mmap reader, metadata, tensor table), GgmlType + block sizes
  Quant/         CPU dequant + dot kernels per ggml type (scalar reference + AVX2)
  Tokenizer/     BPE (gpt2 byte-level, qwen2 pre-tokenizer), special-token partition, ChatTemplate (ChatML for Qwen3)
  Model/         ModelConfig (from GGUF metadata), Qwen3 layer plan, IBlockExecutor + block kinds, forward driver
  Cpu/           CPU kernels (AVX2 dot, rmsnorm, rope, attention), thread pool, Cpu*Block
  Gpu/           GpuDevice (D3D12 + DML device, queue, fence, timestamps), buffers/heaps, ShaderCompiler (Dxc, disk cache), kernels, Gpu*Block
  Gpu/Shaders/*.hlsl  (embedded resources, logical name DirectLLM.Shaders.<file>)
  Runtime/       Planner, ExpertCache, KvCache, Session (prefix reuse), Sampler, Generator
tools/GpuSpike/           console - phase 0 GPU measurements
src/DirectLLM.Server/     classlib - ASP.NET Core minimal API (FrameworkReference Microsoft.AspNetCore.App), OpenAI-compatible
src/DirectLLM.Cli/        console - `dllm` (System.CommandLine)
tests/DirectLLM.Tests/    xunit - GGUF, dequant, tokenizer, op parity CPU vs GPU, end-to-end vs llama.cpp
```
Vortice referenced by ProjectReference to `..\..\..\Vortice.Windows\src\` (Direct3D12, DXGI, DirectML, Dxc), like NaiveDiffusion. Any Vortice gap: a branch in a git worktree beside the checkout (NaiveDiffusion keeps using main), with a change log file.

### Core abstractions (revised after review, see "Review decisions")
- `GgufFile`: memory-mapped, zero-copy span / pointer per tensor, offsets validated. The mmap is the RAM/SSD tier.
- `WeightRef`: tensor name, ggml type, shape (ne0 = n_in), byte range. Expert tensors sliced per expert.
- **The seam is the block, not the op.** `IBlockExecutor` per layer and kind:
  `AttnBlock.Run(hidden[n_tokens x n_embd], positions, kv)`, `FfnBlock.Run(hidden)`, `MoeBlock.Run(hidden)`.
  The only cross-device contract is the fp32 hidden state (host array). CPU and GPU implementations are concrete classes that do not share an op-level interface; each has its own kernels.
  - `CpuAttnBlock/CpuFfnBlock/CpuMoeBlock` use `Cpu/Kernels` (AVX2 dot products, persistent thread pool).
  - `GpuAttnBlock/...` record dispatches into the current command list; a contiguous run of GPU layers is submitted together, the hidden state is read back only at the GPU->CPU boundary.
  - `MoeBlock` owns routing, the expert cache and the CPU fallback for misses; prefill groups tokens per expert, decode loops over the top-k.
- Placement is static per session in v1: each layer lives on one device, and **its KV cache belongs to that device** (`KvCache.Export/Import(layer, range)` reserved for later). The planner counts KV for GPU layers against VRAM and for CPU layers against RAM.
- Activations fp32. KV fp16. File and RAM tiers keep the GGUF block layout; **VRAM may hold a repacked layout** (e.g. 4-byte aligned SoA for Q8_0/Q6_K whose blocks are 34/210 bytes), decided by the spike.

### Kernels (GPU)
- Bindings: root constants + root SRV/UAV raw buffers (GPU VA). No bounds checks in hardware: every offset/count is validated in C#. Each tensor < 4 GiB.
- No wave intrinsics for reductions in v1 (RDNA2 wave32/64 is not fixed): groupshared tree reduction or one thread per row; pick by benchmark.
- `matvec_<type>` (n_tokens = 1), `gemm_<type>` (prefill, dequant tile to groupshared), `get_rows`, `rmsnorm`, `rmsnorm_heads`, `rope_neox`, `kv_store`, `attn_decode` (simple per-head loop over the cache), `attn_prefill` (causal), `silu_mul`, `add`, `softmax_topk`, `matvec_expert_<type>`.
- v1 types: Q8_0, Q4_K, Q6_K, F16, F32. Later: Q4_0/Q4_1/Q5_x/BF16.
- TDR: bound each dispatch's work (split rows), submit prefill per layer (or few layers) so one Execute stays well under ~0.5 s; output head only for the last prefill token.
- After a DML dispatch, re-set descriptor heaps, compute root signature and PSO.
- Logits read back each step; sampling on CPU.

### Placement and tiers (planner)
Strata-shaped: inventory (GGUF headers) -> pure solver (inventory, hardware probe, options) -> plan; `dllm plan` prints it.
- Hardware probe: DXGI budget, RAM, measured bandwidths (DRAM, PCIe upload, SSD) cached on disk; cost model with per-item decode_read_bytes.
- VRAM budget is a hard limit (Windows silently spills to shared memory = performance cliff, not an error); watch budget-change notifications.
- Dense v1: GPU prefix + CPU suffix (like llama.cpp -ngl). Tied `output`/`token_embd`: one copy where the head runs; embedding lookup reads the mmap. GpuStreamed is cut from v1.
- MoE: non-expert weights resident; routed experts through a VRAM slot cache (O(1) LRU, hits pinned before misses evict), canonical copy = GGUF mmap (RAM via page cache, SSD when cold). Router on GPU -> read back ids per layer -> ensure slots or compute misses on CPU. Fully resident MoE keeps ids on GPU (`matvec_expert`). On the 16 GB dev card the 18.6 GB Q4_K_M model makes the cache path the main path: measure hit rate early.
- The host copy of the experts is either the mmap or an explicit RAM arena over unbuffered SSD reads, with advisory prefetch (see "RAM / SSD tiers"). Later: hot lists.

### Runtime
- `Session`: token history + KV cache; `Sync(tokens)` reuses the longest common prefix (ds4 session_sync).
- `Sampler`: greedy, temperature, top-k, top-p, min-p, repeat/frequency/presence penalties, seed. llama.cpp order.
- `Generator`: prefill in chunks (e.g. 512 tokens), then decode; streaming `IAsyncEnumerable<TokenPiece>`; stop on EOG ids or stop strings; incremental UTF-8 detokenization. Separates `<think>...</think>` into reasoning for the server.

### Library API (sketch)
```csharp
using var engine = Engine.Load("d:/downloads/Qwen3-8B-Q4_K_M.gguf", new EngineOptions { ContextSize = 4096, VramBudget = 2L << 30 });
using var chat = engine.CreateSession();
await foreach (var piece in chat.ChatAsync(messages, new SamplingOptions { Temperature = 0.6f }, ct))
    Console.Write(piece.Text);
```

### CLI (`dllm`)
- `dllm inspect -m model.gguf` - metadata, tensors, types, sizes.
- `dllm plan -m ... [--vram-budget 4G]` - placement dry run.
- `dllm run -m ... -p "prompt" [-n 256] [--raw]` - one-shot.
- `dllm chat -m ...` - REPL (`/clear`, `/stats`, `/quit`).
- `dllm serve -m ... [--host 127.0.0.1] [--port 8080]`.
- `dllm bench -m ...` - prefill / decode tok/s.
- Common: `--ctx --vram-budget --ram-budget --placement --hog --threads --backend gpu|cpu --temp --top-k --top-p --min-p --seed --no-think`.

### HTTP server
ASP.NET Core minimal API. One inference worker thread with a request queue (single session at a time in v1, KV prefix reuse across requests).
`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (stream via SSE, `data: [DONE]`, `reasoning_content`, `usage`), `POST /v1/completions`, `POST /v1/tokenize`.
After the server review: `--api-key` covers every endpoint except `/health`; POSTs need `Content-Type: application/json` (415); loopback binds accept only localhost/127.0.0.1/[::1] Host headers (`--allowed-host` adds more); non-loopback binds without a key log a warning. Only a single leading think block is reasoning; stop strings apply to content only. Streaming requests get SSE headers on enqueue and `: keep-alive` comments while queued; errors after that become an SSE `{"error":...}` event. Cancelled queued requests free their slot at once; shutdown cancels running and queued jobs. Unsupported fields (non-text `response_format`, `logprobs`, `logit_bias`, `n > 1`, tools) give 400; control tokens inside message contents are not parsed.

### Testing
- Unit: GGUF parse, dequant per type, tokenizer vs `llama-tokenize` on a varied corpus (CJK, emoji, code, whitespace, digits).
- Kernel parity GPU vs CPU on random data; block parity GPU vs CPU.
- End-to-end: **teacher-forced per-position logits** vs llama.cpp (max abs error, top-1 agreement), and perplexity vs `llama-perplexity`. Greedy text equality is only a smoke test: llama.cpp quantizes activations to Q8_K for K-quant dot products, so fp32 paths can diverge slightly.
- Low-VRAM: same results with several `--vram-budget` values and with everything on CPU.

### Phases (revised)
0. GPU spike on the RX 6800: D3D12 device, runtime dxc, root-descriptor binding, Q4_K and Q8_0 matvec, one DML fp16 GEMM in the same command list, GPU timestamps. Measure matvec GB/s, DML GEMM vs own tiled GEMM, PCIe upload GB/s. Decide VRAM layout and reduction style. (parallel with 1)
1. CPU path: GGUF, tokenizer, chat template, AVX2 kernels + thread pool, CPU blocks, Qwen3 dense forward, sampler, generator, `dllm run`; teacher-forced parity on 0.6B and 8B.
2. GPU blocks: full-VRAM dense model, then prefill GEMM. Parity vs CPU.
3. Planner: static GPU prefix / CPU suffix, budget + hog, `dllm plan`.
4. MoE: resident non-experts, slot cache, CPU for misses.
5. CLI completion + HTTP server (upper layer, can run in parallel any time after 1).
6. Performance and streaming tiers (GpuStreamed, unbuffered SSD, prefetch, DML GEMM if the spike says it wins).

## Review decisions (fable review, 2026-12-09)
Accepted: block-level seam; static per-layer placement with device-owned KV; AVX2 CPU kernels in phase 1; teacher-forced parity; phase 0 spike; no wave intrinsics; TDR bounds; cut GpuStreamed / split-K / small-batch matvec / extra quant types / extra endpoints from v1; missing items below.
Kept, against the review's lean: DirectML stays in scope as the user prefers it, but only where the spike shows it wins (prefill GEMM); the engine does not depend on it.
Missing items to cover: context overflow policy (stop with finish_reason=length in v1), cancellation checks per token/layer, device-removed recovery in the server, GPU timestamp queries, chat template read from GGUF and checked against ChatML, page-fault stats in /stats.

## Phase 2 notes (GPU dense path)
- Foundation (after `reviews/gpu-foundation-review.md`): `Submit` returns a fence, 3 rotating frames, fence-deferred release, state tracking per command-list epoch with automatic UAV barriers/transitions, exact binding counts parsed from the HLSL, range-checked `GpuBufferRange`s, `_lost` + `DeviceRemovedException`, shader cache validation, PSO cache keyed by (file, defines), arenas with tail padding, no implicit flushes (Upload/Readback refuse buffers the open list uses), InfoQueue messages in debug. `MakeResident` was removed: committed buffers are resident at creation and nothing evicts them.
- Numerics: the GPU keeps activations fp32 (the CPU path quantizes them to Q8 like llama.cpp), so GPU and CPU are not bit-identical; parity is judged against llama.cpp logits. RoPE cos/sin is computed on the CPU (`CpuOps.RopeCache`) and uploaded. `f32tof16` truncates on RDNA2, so KV stores and Q rounding use a manual round-to-nearest-even. Q is rounded to fp16 for batches under 64 tokens, like `CpuAttention.RoundQueryToF16` and llama.cpp's CPU flash attention.
- Attention: one split-K kernel (chunks of 128 keys, online softmax) plus a combine kernel serves decode and causal prefill; KV is fp16 in device-owned buffers per layer.
- Residency: `HiddenState` can be owned by a device (`IHiddenStateDevice`); consecutive GPU blocks never touch the host, and host accessors download on demand, so a GPU prefix / CPU suffix crosses PCIe once per forward. The output head runs on the GPU only when every layer does, and only for requested rows.
- Submission: per layer for batches of 16+ tokens, every 4 layers for decode (TDR, desktop responsiveness); the CPU waits only for logits or at the GPU->CPU boundary.
- Placement: first N layers (`--gpu-layers`, -1 = as many as fit); the planner uses min(92% of free budget, free - 512 MiB), because filling the budget makes Windows demote resources (measured 6 vs 10 tok/s). Explicit counts that do not fit fail with the largest count that does.
- MoE: `--backend gpu` runs attention on the GPU and the MoE FFN on the CPU (two PCIe round-trips per layer, slower than all-CPU on a 5700X: 5.9 vs 10.9 tok/s on 30B-A3B), so `auto` keeps MoE models on the CPU until GPU experts land.

## Phase 4 notes (MoE on the GPU, planner)
- Pieces: `MoeRouting` (softmax top-k, renormalized) -> `MoePlan` (pairs grouped per expert) -> `IExpertWeightProvider` (mmap). `CpuMoeBlock` and `GpuMoeBlock` share them; `CpuExpertCompute` also runs the CPU share of a GPU layer.
- GPU block: router matvec + `moe_topk` on the GPU; expert slots laid out [gate|up|down] (gate+up = one fused matrix) in up to 4 page buffers (<4 GiB each). Decode: `matvec_expert` (one dispatch per matrix, `SV_GroupID.z` = pair, slot table SRV). Prefill (n >= 8): `gemm_expert`, a grouped GEMM over a {slot, start, count} tile table. Then `moe_swiglu`, `moe_combine` (adds the CPU experts' output, if any).
- Expert modes (planner): Resident (no readback), Cache (per layer: read back the routed ids = one host sync, pin hits, upload or CPU-compute misses), Cpu.
- Cache: O(1) LRU with free stack and pinning. Prefill inserts (>= 32 tokens) are demoted to the LRU end after their batch (plain LRU hit 0% on cyclic prefill sweeps; now 27-75%). When the cache holds fewer than two tokens' worth of experts the LRU is partitioned per layer (a global one hit 0% in decode at hog 12). Prefill with more misses than free slots runs the layer in passes (record GEMMs, unpin, reuse the slots) instead of computing the rest on the CPU (hog 12 prefill 66 -> 179 tok/s).
- Uploads: ring of 8 HostVisible staging buffers filled by parallel memcpy (~9 GB/s from the page cache), `Copy` recorded into the open list, submit every 2 uploads.
- Miss policy defaults (measured): decode = Cpu (misses run on the CPU while the GPU computes the hits, plus at most 1 upload per layer so the cache still adapts): hog 8 27.4 vs 22.2 tok/s (upload), hog 12 17.2 vs 7.9, default budget equal (48 vs 47). Prefill = Upload (GPU GEMM beats the CPU 6x even when every expert is uploaded).
- Sync: `GpuBackend.WaitSpin` polls the fence up to 3 ms before blocking; 48 route syncs per token made event wakeup latency dominant (decode 37 -> 54 tok/s).
- Planner: `ModelInventory` (GGUF headers only) + `HardwareInfo.Probe` -> `PlacementSolver.Solve` (pure, unit tested). Cost model: VRAM 350 GB/s, CPU 25 GB/s, PCIe 9 GB/s, 0.25 ms per sync; decode hit rate estimated as 1-(1-f)^3 (fitted to Qwen3-30B). The expert cache leaves min(768 MiB, 1/8 of the budget) free: with less, Windows demoted dense weights to system memory (hog 8: attention matvecs 15x slower). `dllm plan` prints the plan; auto uses the GPU only when the estimate beats the CPU.
- Locking: `Engine.Gate` serializes forward passes of all sessions of an engine (the backends share scratch), FIFO (see the fix-pass notes).
- Gaps (phase 4): the route readback (one sync per layer) is still ~40% of decode time (speculative/overlapped routing is the next step); cold page-cache numbers not measured (no admin rights to flush the standby list); no expert prefetch; the hit-rate model is fitted to one model.

## Robustness notes (after `reviews/gpu-phase2-review.md`)
- Attention: a causal batch is split by tokens so each pass covers at most `AttentionWorkBudget` query-key pairs (default 2^25, about 20 ms on the RX 6800; measured 8.3M pairs in 5.3 ms), with a submit between passes. A slice is the same problem with Q/output ranges offset by t0 and pos0 + t0, so the shaders are unchanged.
- VRAM plan: `GpuArena.Simulate` replays the arena's chunking over the per-layer upload order (`ModelInventory.LayerArenaRequests`), so chunk tails and dedicated buffers are counted; dedicated buffers also reduce `ExpectedBytes`. KV is reserved for `EngineOptions.Sessions` sessions; a session beyond the budget fails with `OutOfVideoMemoryException` at creation. The head stays on the CPU when its type has no kernel, and is type-checked before uploads. After loading, arena size vs plan and usage vs budget are logged as warnings.
- Failure paths: a Submit whose allocator wait times out marks the device lost. A forward that throws or is cancelled submits its recorded work (or discards it and resets the expert cache) and keeps the completed chunks: `Session.Tokens` always equals the KV length. `KvCache.Length` is no longer publicly writable.
- Device loss: `DeviceRemovedException` in a forward marks the engine lost and bumps its generation. Sessions drop their KV and history, and `Engine.RecoverDevice` (automatic before the next forward) rebuilds the device and reuploads the weights, or falls back to the CPU. The server answers 503 `device_lost` (an SSE error event once streaming has started) and queues the recovery. `Engine.Dispose` cancels running forwards and waits for the gate.
- Shader bindings: parsed from DXC-preprocessed source (#if, macros, comments), with cbuffer constants laid out using HLSL packing rules.


## Performance notes (GPU pass, RX 6800)
Measured with `tools/GpuBench` (whole-submission timestamps; sections `matvec`, `gemm`, `record decode`, `sync`, `expert`) and `dllm run` on a 637-token prompt.
- Matvec (`matvec_main.hlsl` + `mv_*.hlsl`): each thread issues the weight loads of all its NR rows before any math (rows clamped to n_out-1 instead of branching), unaligned 2-byte data (Q6_K scales/d, Q8_0 blocks) is read branch-free (one extra dword + `funnel_any`), and the reduction is two-stage in groupshared memory. Shapes per type and n_in are in `GpuKernels.MatVecShape`. Q6_K needed no repack: the branch-free in-shader loads bring it to 400-490 GB/s. Cold GB/s on 8B shapes (q/o, k/v, gate/up, down, head): Q4_K 325/264/404/381/474 -> 372/310/448/407/493; Q6_K 349/292/433/401/487 -> 396/300/457/454/493; Q8_0 442/401/484/462/501 -> 467/407/490/486/499; F16 309/451/398/354 -> 440/315/482/443.
- Shader codegen is fragile: merely declaring the buffer-parameter load helpers (`wload_b.hlsl`) in the GEMM kernels made them ~20% slower, so they have their own include. Tried and rejected: x in groupshared memory for matvec (slower), runs of 4 consecutive rows/columns per GEMM thread (LDS conflicts), software-pipelined GEMM loads (no gain), BM=128 tiles (only gate/up gains 4%). Prefill GEMM stays at ~10-12 TFLOPS fp32.
- Kernel lookup is a struct-keyed cache (`GpuKernels.Kernel`), no strings or closures per dispatch: CPU record cost 0.78 ms (625 KB allocated) -> ~0.33 ms (<1 KB) per 8B token.
- Decode logits are fetched with `WaitSpin`; decode attention uses 128-key chunks (`AttentionChunks`). 8B GPU time per token 14.1 -> 12.5 ms; decode 64.9 -> 73.6 tok/s.
- A submit -> fence -> CPU wake round trip costs ~58 us; gating the queue on a CPU-signaled fence costs the same, so it cannot hide CPU work.
- MoE decode (Cache mode, Cpu miss policy): `moe_map.hlsl` turns routed ids into slot indices through a GPU-resident slot map (`GpuMoeShared.SlotMap`, kept in step with the LRU), so the expert kernels are recorded and submitted before the CPU sees the routing; the route readback overlaps them and only CPU misses wait for it. Misses never upload synchronously: the highest-weight ones are copied by background tasks (`ExpertUploader.TryBeginAsync`) and committed at a later layer. 30B decode 44 -> 57 tok/s at the default budget; `--hog 8` (~26 tok/s) and prefill are unchanged.
- Leads: decode attention is latency-bound (~24-39 us per layer); CPU expert compute for misses is ~640 us per call (likely mmap soft faults) and bounds `--hog`; the prefill GEMM.

## MoE fix pass (after the perf/robustness review)
- Frames in flight 3 -> 8 (`DLLM_GPU_FRAMES`), allocator waits spin 500 us first: two submits per cache-mode MoE layer had spent 350 ms per 256 tokens in `gpu.frame-wait`. 30B decode 69.5 -> 70.3 tok/s (default), 40.3 -> 41.2 (`--hog 8`): the GPU is the bottleneck, so the gain is small.
- Discarded work: `GpuDevice.Abandon` raises `WorkDiscarded` once (`GpuBackend.PendingWorkDiscarded` forwards it). `GpuMoeShared` then resets the LRU and marks the slot map stale; the next use waits for the map staging ring, resets `_mapNext` and copies an all-Skip buffer over `SlotMap`. Mapped decode also checks the GPU table against the LRU and resets on a mismatch.
- Non-finite router logits: `moe_topk` sets a per-layer status word (ids stay distinct); readback paths check it at once, resident decode at the end of the chunk (`IForwardParticipant.CompleteChunk`); the CPU routing throws `NonFiniteRouterLogitsException` (layer, token).
- Resident prefill keeps the id readback: the grouped GEMM needs per-expert token lists built on the CPU; a GPU count/scan/scatter is possible, but prefill is GEMM-bound, so one sync per layer is not worth removing yet.
- Gate/up of different types: the slot is [gate|up|down] either way; unfused layers run two gate/up kernels and `moe_swiglu` with `SPLIT`. The CPU quantizes the activations twice when the vec-dot types differ.
- `Engine.Gate` is a FIFO ticket gate (`EngineGate`): blocking `Enter` (reentrant per thread) and `EnterAsync` (the streaming path queues without holding a thread).
- The Q8_0 expert matvec did not compile (the once-per-file include put `wload_b.hlsl` inside the Q6_K branch); fixed.
- Cost model: `dllm calibrate` (~2 s) measures VRAM matvec bandwidth, CPU Q4_K dot bandwidth, upload and GPU copy bandwidth, round trip, submit, per-kernel and per-CPU-expert-call costs, cached in `%LOCALAPPDATA%\DirectLLM\calibration` keyed by adapter, driver, CPU and threads; the fitted constants remain the fallback and `dllm plan` says which is used. Per token: GPU bytes / VRAM bandwidth + kernels x dispatch; syncs and submits per layer; CPU miss bytes / CPU bandwidth + calls; background uploads (CPU memcpy and GPU copy). Miss bytes are counted once. Hit rate `1-exp(-5.7 f^0.75)` for a global LRU, capped at slots/(layers k) for per-layer partitions, 0 for a global LRU smaller than layers x k. The solver compares a small cache against Cpu experts. `--expert-slots` below the minimum working set is an error.
- Estimates vs measured (RX 6800, 256 tokens, tok/s): 30B default 73.6 vs 70.3, `--hog 8` 38.3 vs 41.0, `--hog 12` 23.1 vs 18.7; 8B default 75.1 vs 74.2, `--hog 12` 11.6 vs 10.6.

## RAM / SSD tiers (host expert arena)
The routed experts have three explicit tiers: VRAM slot cache -> host RAM arena -> SSD (the GGUF file). Non-expert weights keep using the mmap (small and resident).
- `Storage/HostExpertArena`: one committed allocation of fixed-size slots (largest expert, 64-byte stride), keys = layer x n_expert + expert. O(1) intrusive LRU over the ready, unpinned slots only, a free stack, pin counts. Reserve/publish: a slot being filled is mapped (nobody reads the same expert twice) but reported as loading; waiters block on its read, so it is never handed out half-read. `Abort` drops a failed fill; a slot someone pinned meanwhile is orphaned: the pinner re-reads and publishes it, or it is freed with its last pin. Advisory (prefetch) reservations only take free slots or an LRU tail last used before the previous step, and are stamped with the current step, so an unused L+1 prefetch is not evicted by the L+2 one.
- `Storage/ExpertFileReader`: `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` (`FileOptions.Asynchronous | 0x20000000`), 4 reader threads doing synchronous `RandomAccess.Read` on the overlapped handle (4 reads in flight), offsets and lengths aligned to the volume's sector size (FILE_STORAGE_INFO, else GetDiskFreeSpace; at least 4 KiB) into an aligned bounce buffer per thread, then a memcpy into the slot; a short read that ends on a sector boundary is continued, one inside a sector is end of file. Extents are split at 8 MiB, sorted and merged when their aligned ranges touch. Gate, up and down of one expert live in three different GGUF tensors, so an expert is three ~1 MB reads; consecutive experts of one matrix merge (prefill). Demand groups are queued ahead of advisory ones. If the volume refuses unbuffered I/O (on open, or error 87/1784 on a read) the reader falls back to buffered reads with a warning; lanes that hit the refusal after another lane switched retry on the buffered handle. Dispose fails queued reads, waits 5 s for those in flight, cancels them (`CancelIoEx`), and after another 5 s abandons stuck lanes (their groups fail; they never copy into a slot again), so a hung disk cannot hang `Engine.Dispose` or device-loss recovery. `ReadFault` is a test hook that injects errors or stalls. `DLLM_EXPERT_IO=buffered` forces buffered reads (the arena then fills from the page cache).
- `Storage/ExpertStore` + `ArenaExpertWeights` (an `IExpertWeightProvider`): blocks `Acquire` the experts of a step (hits pinned, misses read as one group, in-flight prefetches waited for), `Get` pointers into the slots, and `Release` at the end of the step. `Hold` pins one expert for a background upload until its memcpy is done (not counted as a hit or miss); `Dispose` waits up to 10 s for holds and leaks the arena rather than free memory under a running copy. A demand miss that finds every slot pinned or loading waits for prefetches and holds to release one (30 s at most) and fails only when nothing is outstanding. A failed Acquire waits for its own reads before freeing their slots. `Transformer.Dispose` disposes every resource even if one throws, so recovery never leaks a store. Forward-thread-only members assert in debug builds that no two threads are inside them. The CPU expert path computes straight from the slots. GPU uploads copy from them into staging; prefill misses are acquired in windows of 32 so their reads overlap. Loading resident experts still reads the mmap.
- Prefetch (ds4 lookahead): in decode, layer L applies layer L+1's `ffn_norm` and router to its pre-MoE residual on the CPU (~45 us; the GPU path reads the residual back with the routing). It then queues reads for the predicted top-k experts that are in neither VRAM nor RAM, behind L's own demand reads. About 88-90% of the predictions are used (e.g. 10894 of 12112). On the dev machine's SATA SSD it is still a net loss: `D:` is a Samsung 850 PRO (561 MB/s sequential, 562 MB/s for 3 MiB random reads, unbuffered). Demand reads already saturate it, and wrong guesses plus the evictions they cause add 15-25% traffic. Measured with prefetch vs without: `--hog 12` 4 GiB 1.50 vs 1.61 tok/s, 8 GiB 4.76 vs 5.05; CPU 8 GiB 3.93 vs 4.03. So `--prefetch auto` turns it on only when the calibrated SSD reaches 2 GB/s random and demand misses average at least 16 MiB/token. An uncalibrated SSD counts as unknown, and auto stays off with a load-time note pointing to `dllm calibrate -m` and `--prefetch on`: guessing "fast" costs the measured 6% on SATA, guessing "slow" costs nothing on a disk nobody measured. This is untested here, because no fast SSD on this machine holds the model. `--prefetch on|off` force it.
- The prefill "scan" demotion of the VRAM cache is off for the arena: the last chunk's experts are the most likely ones for the decode that follows.
- Source (`--expert-source auto|mmap|arena`, `EngineOptions.ExpertSource`): auto keeps the mmap while the host experts plus the other host-read weights fit in 75% of free RAM. Otherwise it uses an arena of free RAM minus 4 GiB. `--ram-budget` (`EngineOptions.RamBudget`) selects the arena with that size, raised to `ExpertStore.MinSlots` (n_expert + max(4k, 24 prefetches + 2 holds) slots) with a note. The arena's reads bypass the page cache, so a budget simulates a small-RAM machine honestly even when the file is cached.
- Planner: `dllm calibrate -m model` also measures unbuffered sequential reads (8 MiB, queue depth 4) and 3 MiB random reads (queue depth 4) of the model file, read-only. They are cached per volume (`ssd-<hash>.json`, keyed by the volume GUID path from `GetFinalPathNameByHandle`, so junctions, mount points and subst drives resolve to the real volume), independent of the adapter/CPU/threads key, so the CPU-only probe finds them too (`HardwareCalibration.WithSsdOf`). The estimate adds SSD bytes / random bandwidth per token. The RAM hit rate uses the VRAM fraction + RAM fraction of the host experts on a curve fitted to the arena runs (`EstimateHostHitRate`, miss rate exp(-6.2 f^1.15), normalized so f = 1 gives exactly 1). `dllm plan` prints the arena (slots, size, estimated hit rate of host lookups) and the SSD MiB per token. Stats: `ExpertStats` gains arena hits/misses, SSD bytes/reads and prefetched/used, which `dllm run` prints for prefill and decode.

Measured (Release, 30B-A3B Q4_K_M, 903-token prompt + 128 tokens unless noted). Other agents shared the machine, so allow +-15%:

| Setup | Prefill tok/s | Decode tok/s | SSD MiB/token (decode) | Notes |
|---|---|---|---|---|
| default, mmap, warm page cache | 209-240 | 54-61 | - | the default; first run of the session 174 / 67 |
| default, mmap after its pages were evicted | 43-90 | 44-53 | (faults) | CPU expert call 0.95-1.6 ms |
| default, arena (cold, unbuffered) | 23 | 20 | 3.6 | reads 13 GB at 0.5 GB/s first |
| `--hog 8`, mmap | 173 | 26-28 | - | CPU expert call 358-370 us |
| `--hog 8`, arena cold / buffered fill | 30 / 86 | 23 / 22 | 3.7 | CPU expert call 331-347 us |
| `--hog 12 --backend gpu`, mmap | 59 | 19.0 | - | planner puts the experts on the CPU: 2.95 ms per layer |
| `--hog 12 --backend gpu`, arena (cold) | 23 | 16.7 | 3.7 | 2.71 ms per layer; the gap is the 477 MiB of cold reads |
| `--hog 12 --backend gpu --ram-budget 4G`, 128-token prompt | 5.6 | 1.61 | 268 (est. 240) | SSD ceiling 268 MiB at 562 MB/s = 2.0 tok/s; plan est. 2.0 |
| `--hog 12 --backend gpu --ram-budget 8G`, 128-token prompt | 5.6 | 5.05 | 65 (est. 53) | SSD ceiling 8.3 tok/s; plan est. 7.0 |
| `--backend cpu --ram-budget 8G`, 128-token prompt, 64 tokens | 5.3 | 4.03 | 86 | |

Conclusions:
- The 600+ us CPU expert calls were mmap faults. From the arena a call costs what the kernels cost (about 290-350 us for 1.5-2.5 experts), and it stays there. Through the mmap the cost is the same while the pages are mapped, but 3-5x higher after something evicts them (another process's memory, or a model larger than RAM).
- The default stays the mmap when the experts fit comfortably. The arena starts cold and fills from the SSD (13 GB at 0.5 GB/s before the default run is warm), while the page cache usually holds the file already. The arena is the default when RAM is short: it bounds memory instead of thrashing the page cache, and it is the only honest way to run with a RAM budget.
- With a small RAM budget decode is SSD-bound, at 60-80% of the ceiling the SSD's measured rate gives for the measured bytes per token. Prefill reads every expert used in each 256-token chunk (86 MiB/token for a 128-token prompt, ~20 s).
- Gaps: the arena is not locked in memory (Windows may page it out under pressure); prefetch benefit on NVMe is unmeasured; no hot-expert preload.

## Low-VRAM prefill pass
Profile of the low-VRAM cases (Release, RX 6800, 474-token prompt, 128 tokens, `DLLM_PROFILE=1`):
- **Qwen3-8B `--hog 12`** (17/36 layers on the GPU). Decode is bound by the RAM bandwidth of the 19 CPU layers. Prefill (51 tok/s) is about 90% CPU layers: ffn.gate_up, ffn.down and attn.qkv are matmuls at about 1 ms per layer per token.
- **Qwen3-30B-A3B `--hog 12`** (48 layers on the GPU, experts on the CPU). Decode is bound by the CPU experts at about 1 ms per layer (about 23 GB/s). Prefill (57 tok/s) ran every expert on the CPU, although the GPU grouped GEMM with uploaded experts is several times faster even when every expert misses.

Changes:
- **Prefill-only expert slots.** When the planner prefers Cpu experts for decode, it keeps the slots it would have given a cache, for prefill only (`PrefillExpertSlots`). Grouped-GEMM batches run the layer in Cache mode with uploads, and decode is unchanged. Prefill: 57 to 138 tok/s.
- **Prefill stream** (`GpuLayerStream`, `--prefill-stream auto|off`). Prefill batches of 32 or more tokens run the CPU layers of a dense partial offload on the GPU, with their weights streamed in four parts through a 41 MiB buffer and the host KV copied in and out. Prefill: 51 to 411 tok/s. The 55 MiB reservation costs one GPU layer (17 to 16), so decode goes from 10.2 to 9.7 tok/s.

Before / after (medians of 3 alternating runs; the reviewer shared the GPU, so contended runs were re-run):

| Setup | Prefill before | Prefill after | Decode before | Decode after |
|---|---|---|---|---|
| 8B `--hog 12` | 51.2 | 411.8 | 10.18 | 9.69 |
| 8B `--hog 8` (all on GPU) | 601 | 602 | 74.3 | 74.3 |
| 8B CPU | 29.1 | 28.9 | 6.31 | 6.32 |
| 8B full GPU | 600.6 | 600.0 | 74.25 | 74.24 |
| 30B `--hog 12` | 56.8 | 138.0 | 20.58 | 20.38 |
| 30B `--hog 8` | 152.2 | 152.5 | 30.25 | 30.26 |
| 30B CPU | 40.0 | 40.0 | 13.69 | 13.66 |
| 30B full GPU | 185.6 | 184.5 | 73.39 | 73.04 |

llama.cpp CPU (llama-bench, 8 threads): 8B pp474 51.7, tg128 6.8; 30B pp474 64.5, tg128 14.7. A llama.cpp Vulkan comparison was not run.

## CPU decode pass (low-VRAM MoE and CPU-only decode)
Profile (Release, Ryzen 7 5700X, DDR4-2667 dual channel, `DLLM_PROFILE=1`, now split into prompt and decode reports). `tools/CpuBench` measures the parts alone:
- **Bandwidth.** Streaming reads reach 35.8 GB/s with 4 threads, 34.2 with 8 and 32.6 with 16 (contiguous ranges per thread; interleaved 4 KB chunks: 28.6).
- **Kernels.** The Q4_K / Q6_K x Q8_K dots are already faithful ports of the ggml-cpu AVX2 kernels. With the expert pages mapped, one 30B MoE layer (8 experts, about 22.9 MB) takes 0.71 ms (31-32 GB/s), near the bandwidth roofline (0.65 ms). The kernels are not the bottleneck.
- **`--hog 12` (30B).** Per layer: CPU experts 0.78 ms, waiting for the GPU attention and route readback about 0.25 ms. The CPU idles during that wait.
- **Activation quantization and partitioning** are small next to the weight streams. First-touch page faults of the mmap inflate short-prompt CPU expert times. A long prefill maps most experts.

Changes (all bit-identical to the paths they replace; the tests compare them):
- **Expert warmer** (`ExpertWarmer`). With CPU experts beside GPU layers, each layer leaves its MoE input residual plus MoE output. While the next layer's GPU work runs, the CPU applies that layer's norm and router (a Q8_0 copy) to it, takes the top-k and queues the predicted experts for idle prefetch (gate and up in rank order, then down, at most half the L3). About 90% of the warmed experts are used. CPU expert time drops from 0.78 to 0.68 ms per layer.
- **Idle prefetch** in `CpuThreadPool` (`QueuePrefetch`, `DLLM_CPU_PREFETCH=0` turns it off): idle workers, and the caller while it waits, pull queued memory into the caches 8 KB at a time. CPU blocks queue the next decode step's weights (`CpuBackend.PrefetchNext`).
- **One parallel region per step** for one-token calls: MoE experts (contiguous row ranges over gate/up, then down, with per-expert ready flags and the weighted sum in selection order), FFN gate + up + SiLU + down activations (`CpuMatMul.GateUpSilu`), and q/k/v (`ComputeOne`).
- **Grouped decode attention**: the query heads of a KV head share each fp16 to fp32 conversion of the K and V rows.
- **Vectorized Q8_K quantization** (max search and narrowing).

Before / after (474-token prompt, 128 tokens, medians of 3 alternating runs). Another agent ran 30B / 8B benchmarks and GPU tests throughout, so runs flagged as overlapping were re-run, and the spread is larger than usual:

| Setup | Prefill before | Prefill after | Decode before | Decode after |
|---|---|---|---|---|
| 30B `--hog 12` | 145.9 | 143.3 | 18.37 | 20.16 |
| 30B CPU | 37.9 | 37.7 | 12.81 | 13.17 |
| 8B CPU | 22.8 | 28.5 | 5.98 | 6.26 |
| 8B `--hog 12` | 387.7 | 406.3 | 9.50 | 9.47 |
| 8B full GPU | 591.1 | 595.7 | 73.81 | 73.95 |
| 30B full GPU | 195.8 | 194.5 | 60.03 | 60.61 |

30B full GPU had only one clean pair; the other runs overlapped another agent's GPU tests.

The `--hog 12` MoE gain (about +10%) is the warmer. The dense and CPU-only cases are within noise: they stream every weight once per token, close to the measured bandwidth, so there is little idle time to fill. llama.cpp CPU (llama-bench, 8 threads, measured in the previous pass): 8B tg128 6.8, 30B tg128 14.7. The remaining gap to it is about 7% on 30B.

Parity: `dllm parity` gives identical reports before and after for 8B CPU (batch 1 and 256), 30B CPU (batch 1) and 30B `--hog 12` (batch 1). Batch 1 runs every position through the new one-token paths. For example, 30B: top-1 97.64%, mean KL 6.8e-3.

## Qwen3.5 review fixes (after `reviews/qwen35-cpu-decode-review.md`)
- **Expert warmer.** Built with the model's FFN norm (qwen35moe: `post_attention_norm`); runs only in decode steps (`BlockContext.Decode`), and never for layer 0, which used to predict from the previous token's last remembered layer (wasted prefetch, inflated `Warmed`). Test: qwen35moe `GpuMoeShared` + warmer + shared-expert blocks against the CPU.
- **Decode cancel.** A decode step checks cancellation only before it starts; it took no checkpoint, so stopping it between layers rolled the recurrent state back to the end of the prompt and the next turn re-ran the whole reply. Prompt chunks still stop between layers.
- **Checkpoints** after every prompt batch whatever its size (a 1-token chunk, e.g. a 5-token rest or (rest - 4) % batch == 1, took none).
- **VRAM state.** `GpuDeltaNetStateLayer` allocates its 4 checkpoints up front (`CheckKvBudget` counted only the live state) and handles `WorkDiscarded`: snapshots of the discarded list are dropped, a lost live state is restored before the next update or the session truncates to an older checkpoint (`KvCache.HoldsLength`).
- **Scores scratch** of the gated attention sized by `CpuAttention.ScratchFloats` (the grouped head-dim-128 decode path needs more than threads x capacity).
- **Template.** `ChatMessage.ReasoningContent`, tool results as `<tool_response>` user turns, and `ArgumentException` (400) where the jinja raises. NFC (GGUF `normalizer`) is not applied, as in llama.cpp.
- **Q5_K expert kernels**, so qwen35moe gets a VRAM expert cache, and the host source: experts held by the VRAM cache no longer count against the mmap's RAM comfort test. Qwen3-30B-A3B keeps its expert cache (4153 slots); on this machine with about 20 GiB free it now also gets the mmap (it got an arena of 15.8 GiB): 256 tokens 29.7 (before, mmap) / 29.9 (after), and from a cold arena 17.9 with a 1.6 tok/s prompt. Measurements in `research/qwen35.md`.

## 1 GiB expert cache pages (30B decode at 31 tok/s)
Qwen3-30B-A3B full-GPU decode had dropped from about 73 to 31 tok/s on an idle machine (256 tokens, 23-token prompt). It was not a code regression: a6757b7, measured the same day, also ran at 31.5, and with the fix below it gives 64.7 against 68-70 for master.

Cause: the expert cache used up to four page buffers of 4 GiB less 64 MiB. With a browser and the desktop holding about 1.5-2 GB of VRAM, Windows placed the third page (and any page after it) in system memory at creation, at about 9.5 GB of process VRAM on a 16 GB card. PDH `GPU Process Memory` showed 9.5 GB dedicated and 4.1 GB shared; DXGI still reported 13.2 GB of local usage under a 15.6 GB budget. The kernels then read a third of the cache over PCIe: `matvec_expert.Q4_K` took 4.1 s per 256 tokens instead of 0.67 s. A probe allocating Device buffers next to the same other processes: 3 x 4 GiB, 2 resident; 6 x 2 GiB, 4 resident; 8 x 1.5 GiB, 6 resident; 12 x 1 GiB and 24 x 512 MiB, all resident (12.1-12.3 GB).

Fix: 1 GiB pages, up to 16 of them (t0..t15, root SRVs raised from 6 to 18: 60 of 64 root dwords), as the weight arena already used 1 GiB chunks. The whole 13.2 GB plan is now resident and only a page past what fits would land in system memory. Decode, 256 tokens, idle machine: 30B 31 -> 67-70, Qwen3.5-35B-A3B about 41 -> 46, 8B 73-74 (unchanged, no expert kernels). `MultiPageCacheMatchesCpu` now spreads the cache over all 16 pages (with four-way page switches left in a kernel it failed at page 4).

## Qwen4 fused mixers and grouped sparse attention
- **Fused mixers** (decode, up to 4 tokens). `hc_pre` does the per-stream norm and the 260 x 8192 Q8_0 down+inject matvec in one pass (per-stream partial dots, scaled at the end), `hc_mixf` does lo, the 8192 x 256 up matvec and the mix. The attention block's combine is applied by the FFN mixer, the FFN combine by `moe_combine` `HC`. Dispatches per layer: 12 → 4. Matvec rows per group of `hc_pre`: 8 beat 4 and 16; splitting a weight block over 2 or 4 threads was slower. A first version that loaded Q8_0 blocks with per-lane alignment branches and gated the per-stream sums ran at 13-14 µs per kernel, no faster than the five kernels it replaced; branch-free loads (as `mv_q8_0`) brought it to about 10 and 8.5 µs. Decode, 256 tokens: 49.1-49.9 → 50.0-50.9 tok/s; the mixer kernels went from 224 ms (matvecs) + 232 ms (small kernels) to 420 ms per 256 tokens.
- **Grouped sparse attention.** `attn_sparse_group` takes a (token, KV head, chunk) per group, so the 8 heads of a GQA group share each selected K/V row. Microbench (512 tokens x 2048 cells x 16 heads of 256): `attn.hlsl` SPARSE 21.7 ms (0.79 TFLOPS); one thread per (head, cell) with q in groupshared memory 5.2 ms (3.3); 2 heads per score thread with q in registers and 4 heads per P·V thread 6.7 ms at first, since P·V read a uint4 per lane to use one dword and p as 4 scalars; dword reads of V and a float4 of p: 4.2 ms; the tile maximum by WaveActiveMax: 3.9 ms (4.4 TFLOPS). Model: 10838-token prompt 3.7 s → 0.68 s of attention, prompt 299-301 → 328 tok/s; 4349 tokens 284-294 → 310. Parity against the build before: KL mean 6e-7 (c3072, batch 512), top-1 100%.
- Not done: a union of the selections of a batch's tokens (strata), and overlapping the PLE row upload (2.2 s on a cold page cache at 11K, 28 ms warm).

## Qwen3 and Qwen3.5 decode pass, planner hit curves (2026-12-11)
- **Profile** (`--debug profile=all`, ctxbench at 1K, 128 decoded tokens). Qwen3.5-35B-A3B at its default cache (93% hits, 50.4 tok/s): `gpu.wait-route` 38% of the wall time (the host waits for each MoE layer's routing, which is the GPU work up to it), 310 Q8_0 matvecs a token (507 ms), CPU experts 288 ms, the warmer's start 154 ms, `gdn_recurrent` 49 ms (about 330 GB/s, near the matvec rate), about 930 dispatches a token, summed GPU kernel time about 9.3 of 18.5-20 ms. Prefill at 1K: `moe.resolve` 36%, the miss uploads' memcpy 31%, the route wait 15%, the expert GEMMs 10%. Of Qwen4's techniques, the expert warmer already runs for both families (`FfnNormRouterInput`), layers per submit do not matter where every MoE layer submits for its route, and the DeltaNet kernels have nothing large left; what remained was the dispatch count.
- **Stacked projections** (design.md, Blocks): projections with the same input and type in one matrix, one matvec in decode, row views for the prefill GEMMs; the shared expert's SwiGLU and gate in one kernel (`shexp_scale` `SWIGLU`). Qwen3.5-35B-A3B: Q8_0 matvecs 310 → 190 a token. Logits bit-identical to the build before (`dev parity --save`, prefill batch 1 and 256) on Qwen3-0.6B, 8B, 30B-A3B, Qwen3.5-0.8B, 35B-A3B and Qwen4-35B-A3B (MoE with `decode-miss=upload`). A/B (1347-token prompt, 256 tokens, greedy, 4 alternating rounds after a dropped one, warm):

  | Model | Prefill new / base | Decode new / base |
  |---|---|---|
  | Qwen3-8B Q4_K_M | 688.8 / 689.2 | 76.46 (76.42-76.51) / 75.42 (75.40-75.44), +1.4% |
  | Qwen3-30B-A3B Q4_K_M | 331.4 / 316-334 | 67.32 (66.35-67.94) / 64.3-68.6 (one cold round of 37.7 left out), within noise |
  | Qwen3.5-35B-A3B Q4_K_M | 332.9 / 332.2 | 59.33 (58.77-59.70) / 58.10 (57.04-58.59), +2.1% |
  | Qwen4-35B-A3B Q4_K_M (spot check, default speculation) | 248.2 / 247.0 | 42.77 / 42.74 |
- **Planner hit curves** (long-context.md 5.6): per-family curves and clustered layer misses. Default plan at 1K/8K/32K: Qwen3.5-35B-A3B's estimate from +13-16% to within 2%; Qwen3-30B-A3B +10/−11/−2% (before +14/−8/0), Qwen4 +16/+6/+1% (before +17/+6/+2), the 1K outliers being texts that route off the cache.
- **Qwen3.5 MTP.** Of the Qwen3.5 GGUFs checked, only ggml-org's 0.8B Q8_0 and bartowski's 9B keep the MTP layer (`nextn_predict_layers`, the `nextn` tensors); unsloth's 0.8B-35B and the 35B-A3B conversions (unsloth, ggml-org Q8_0) drop it. On the 9B one draft gains 7-23% (`on`) and auto 2-21%, so auto now speculates for Qwen3.5 on the GPU (design.md, Speculative decoding).
- Not done: fewer route syncs (a layer's CPU misses need its routing before the next layer starts; the wait is mostly the GPU's own work up to the route), and Qwen4's remaining 8-10% at its measured hit rate.

## Int8 prefill GEMM (2026-12-12)
- **Profile before** (`--debug profile=all`, RX 6800). Qwen3-8B, ctxbench at 512: 689 tok/s, the GEMMs 624 of about 745 ms of GPU time (Q4_K 537, Q6_K 87; 13.9 GFLOP a token, about 11.4 TFLOPS), attention 28 ms, split-K reduce 8; at 2K (a 1528-token segment) 659 tok/s, GEMMs 1888 ms (11.2 TFLOPS), attention 382 ms (17%). Qwen4-35B-A3B, the bench prompt (497 tokens, warm): 218 tok/s in 2.28 s, of which `moe.resolve` 1642 ms (the miss uploads' memcpy 1500 ms at about 8.9 GB/s, 7307 misses, 26.8 MiB a token), `gpu.wait-route` 526 ms, expert GEMMs 298 ms, dense GEMMs (Q8_0) 156 ms, `gdn_recurrent` 20 ms, attention 6 ms; at 2K resolve 5.9 s and the PLE gather 1.8 s against 1.4 s of GEMMs. Qwen3-30B-A3B (486 tokens, warm): 225 tok/s, resolve 1579 ms, route wait 514 ms, expert GEMMs 387 ms (about 4.5 TFLOPS), dense GEMMs 80 ms. So the dense models are GEMM-bound at about 70% of the fp32 peak (16.2 TFLOPS), the MoE models bound by the expert uploads.
- **Kernels** (design.md, Kernel table): `quant_q8_1` quantizes a GEMM's input rows once to int8, `gemm_q8` / `gemm_q8_expert` unpack the weight blocks to int8 in LDS and accumulate `dot4add_i8packed` sums per block (SM 6.4; the RX 6800 reports 6.7), folding the K-quant mins through the block sums. The quantized rows are reused by the next GEMMs over the same input (Q/K/V, gate/up) while a device-wide command count says nothing ran (or was dropped) since. `gemm-int8=off` keeps the fp32 kernels; devices below SM 6.4 use them.
- **Tuning** (GpuBench gemm, M = 512, 8B shapes q/o, k/v, gate/up, down, TFLOPS): fp32 Q4_K 12.2 / 10.8 / 12.0 / 12.5, Q8_0 12.6 / 11.2 / 12.5 / 12.9. Int8 with one block per LDS stage, 128×128: Q4_K 16.9 / 14.0 / 17.5 / 17.7; two blocks per stage: 17.2 / 14.2 / 18.0 / 18.0 (Q8_0 19.2 / 15.5 / 20.2 / 20.3). A contiguous thread-to-row mapping was slower (k/v 10.7), and so was keeping the integer sums of half the thread's rows at a time (128×128 14.6 / 14.0 / 18.6 / 14.7). The 128×128 tile holds 64 integer sums beside the 64 accumulators per thread and fits one group per CU; 64×128 ran Q4_K at 18.9 / 16.3 / 22.5 / 18.7, so the int8 GEMMs cap the tile at 64 rows.
- **Activation rounding.** The first version quantized every input per 32 values with an fp32 scale (Q8_1 style). Against llama.cpp (`dllm dev parity`, c256) that raised Granite 4.2 3B Q4_K_M's mean KL from 9.3e-3 (fp32 GEMMs) to 1.4e-2 and failed its greedy test, Llama 3.2 1B from 9.5e-4 to 1.5e-3. llama.cpp's CPU path, which made the reference logits, quantizes the activations too, by weight type: Q8_0 (an fp16 scale per 32, nearest-even rounding in the AVX2 code) for Q8_0, Q4_0 and IQ4_NL, Q8_K (a scale per 256 from the signed peak, mins through the quantized sums) for the K-quants. Quantizing the same way (`ActivationBlock`; `f32tof16` truncates, so the scale goes through `round_f16`) brought Granite to 5.8e-3 and Qwen3-8B from 3.2e-3 (fp32) to 1.8e-3. Llama 3.2 1B stays at 1.4e-3 and Qwen3-0.6B goes from 2.6e-3 to 3.6e-3, as our own CPU path, which rounds as llama.cpp does, sits at 1.2e-3 on Llama: within llama.cpp's own flash-attention on/off spread (2e-3).
- **Parity** against llama.cpp (`dllm dev parity`, c256, 127 positions, one run each), fp32 → int8: Qwen3-8B KL mean 3.3e-3 → 1.8e-3, top-1 100% → 100%; Qwen3-30B-A3B 7.5e-3 → 9.4e-3, 98.4% → 96.1%; Qwen3.5-35B-A3B 4.0e-3 → 4.3e-3, 96.9% → 97.6%; Qwen4-35B-A3B 2.25e-2 → 2.32e-2, 94.5% → 94.5% (the MoE models move by a routing flip or two either way: the first int8 version gave 7.2e-3 / 4.2e-3 / 1.9e-2). Greedy text with the first version: Qwen3-8B as with fp32 GEMMs for 128 tokens, Qwen3-30B-A3B for 96; Qwen3.5-35B-A3B parts after about 70 tokens and Qwen4-35B-A3B after about 10, both into equally sound text.
- **Tests.** The int8 kernels against a double-precision product on activations already on the int8 grid (every tile, split-K, accumulate, the expert tile table; < 1e-5) and against the fp32 GEMM on random ones (RMS < 1e-2); the reuse of the quantized input across uploads, overlapping Y and dropped work. The tests that compare a resumed or re-batched evaluation with a fresh one at summation-order tolerances (Qwen3.5 and Qwen4 sessions, grouped vs per-head attention, batch splits, prefix reuse) run on fp32 GEMMs: a rounding step that flips with the order of a sum moves single logits by up to 0.27 there (KL 1e-6 to 6e-4, top-1 100%). Granite's greedy test allows a gap of 2 (its three paths differ by 13% RMS in the logits).
- **A/B** (`bench.ps1`, 486-token prompt, 3 alternating runs after a warm one; 256 tokens with speculation `auto` as the performance table, except the last three rows: 128 tokens, speculation off):

  | Model | Prefill fp32 / int8 | Decode fp32 / int8 |
  |---|---|---|
  | Qwen3-0.6B Q8_0 | 3552 / 4087 (+15%) | 305 / 306 |
  | Qwen3-8B Q4_K_M | 691 / 1082 (+57%) | 78.7 / 78.4 |
  | Qwen3-30B-A3B Q4_K_M | 220 / 247 (+12%) | 82.0 / 81.8 |
  | Qwen3.5-0.8B Q8_0 | 4098 / 4806 (+17%) | 329 / 328 |
  | Qwen3.5-9B Q4_K_M | 670 / 1022 (+53%) | 70.4 / 70.3 |
  | Qwen4-35B-A3B Q4_K_M | 211 / 232 (+10%) | 51.1 / 51.0 |
  | Qwen2.5-0.5B Instruct Q8_0 | 4754 / 5742 (+21%) | 400 / 403 |
  | Llama 3.2 1B Instruct Q8_0 | 3029 / 3968 (+31%) | 256 / 256 |
  | Granite 4.2 3B Q4_K_M | 1190 / 1738 (+46%) | 124 / 123 |
  | Qwen3.5-35B-A3B Q4_K_M (128, off) | 217 / 242 (+12%) | 55.9 / 56.0 |
  | Qwen4-35B-A3B Q4_K_M (128, off) | 216 / 240 (+11%) | 44.8 / 44.8 |
  | Qwen3-8B Q4_K_M (128, off, first version) | 690 / 1081 (+57%) | 78.2 / 77.9 |

  Decode does not use the GEMMs (within noise). The 8B profile after: Q4_K GEMMs 537 → 293 ms, Q6_K 87 → 57, `quant_q8` 2.7 ms. `dllm dev ctxbench` (docs text, 16 decoded tokens), prefill tok/s of the segment, fp32 / int8: Qwen3-8B 2K 684 / 1052, 8K 455 / 588 (attention grows with the context); Qwen4-35B-A3B (page cache warm) 2K 309 / 353, 8K 374 / 443.
- Not done: fusing the quantization into the RMSNorm before it (2.7 ms of 745), a repacked weight layout, and the MoE models' real bound, the expert uploads (resolve and the route wait, about 70% of their prefill), which an overlap of the uploads with the GEMMs would attack next.

## Pipelined MoE prefill (2026-12-12)
- **Profile before** (`--debug profile=cpu`, the bench prompt, page cache warm, a fresh process so the VRAM cache starts cold). Qwen4-35B-A3B (497 tokens): 2.07 s, of which `moe.resolve` 1.67 s (the misses' memcpy 1.52 s: 7295 misses, 26.8 MiB a token, about 8.7-9 GB/s, the calibrated copy rate; PCIe is 14.2 GB/s) and `gpu.wait-route` 300 ms. The GPU sat idle during the whole memcpy of a layer: its GEMMs were recorded after the last upload. A 493-token batch touches 160-181 of a layer's 256 experts (6860 in all); per expert 1 / 2 / 3-4 / 5-8 / 9-16 / 17+ tokens: 894 / 636 / 793 / 956 / 1133 / 2448, so a third of the uploads serve 4 tokens or fewer. The 4-token recurrent tail (`RecurrentCheckpointTail`) adds about 435 uploads (5%). Qwen3-30B-A3B: resolve 1.82 s of 2.18 s; Qwen3.5-35B-A3B: 1.68 of 2.03 s. At 4K the share is the same (resolve 40-46%, route wait 6-15%; Qwen4's PLE gather 13%).
- **Pipelined passes** (0ac97b5). A prefill layer submits its hits' GEMMs before the first upload and then the GEMMs of every 16 uploaded experts (`PrefillPassExperts`; 8 and 32 measured the same), so the GPU computes while the CPU copies. One parallel memcpy fills up to four staging buffers (`ExpertUploader.Upload` over several experts, 256 KiB pieces), and the ring grew from 8 to 32 buffers: at 32K the ring of 8 waited 26 s for its buffers in a 127K run, and 32K prefilled 441 against 462 tok/s. The passes reuse the kernels and tiles of one pass, so the output is bit for bit the same (`PrefillPassesAreBitExact`). The batched memcpy did not raise the copy rate (still about 9 GB/s from the page cache): the gain is the overlap. Speculative verifies keep one upload at a time (faaa245): batching their few misses held the GPU's copy until the CPU had filled all of them, and cost Qwen4 3% of its speculative decode.
- **Rejected.** A copy queue for the uploads (its own fence and a wait on the compute queue before a pass): 474 against 463 tok/s at 32K, the same at the bench prompt, since the GPU copies already run behind the memcpy. Frequency admission for prefill inserts, simulated on a 32K trace: hit rate 0.317 against 0.363 for the scan-resistant LRU at 2400 slots (a static oracle 0.417). Computing the experts with few tokens on the CPU: about a third of the uploads, but it changes the numerics of the prefill, so it was left for later. A batch of 256 instead of 512: 195 against 261 tok/s.
- **A/B** (`bench.ps1`, master 67f20c7 against the branch, 3 alternating runs after a warm one, 256 tokens, speculation `auto`; greedy outputs identical):

  | Model | Prefill master / branch | Decode master / branch |
  |---|---|---|
  | Qwen3-8B Q4_K_M (control) | 1078 / 1079 | 78.3 / 78.3 |
  | Qwen3-30B-A3B Q4_K_M | 244 / 303 (+24%) | 84.2 / 83.7 |
  | Qwen3.5-35B-A3B Q4_K_M | 239 / 258 (+8%) | 64.6 / 64.5 |
  | Qwen4-35B-A3B Q4_K_M | 233 / 254 (+9%) | 52.4 / 52.4 |

  `dllm dev ctxbench` at 4K (prefill tok/s, 3 alternating runs each): Qwen3-30B-A3B 564 / 627 (+11%), Qwen3.5-35B-A3B 550 / 591 (+7%), Qwen4-35B-A3B 404 / 429 (+6%). Qwen3-30B-A3B gains most: its prefill routes all 48 layers on the GPU with fewer misses a layer, so the GEMMs of a pass cover more of a layer's memcpy. The profile after, Qwen4 bench prompt: 1.92 s, route wait 205 ms (from 300), memcpy unchanged.
- **The 16-minute needle** (`Qwen4FindsTheNeedle`, 128K). Alone on master it took 6.8 minutes (406 s wall, prefill 331 tok/s); the 16 minutes were the `slow` chunk, whose other tests (8B and 9B parity, the CPU tests) ran beside it and took RAM, page cache and memory bandwidth from a model larger than RAM. KV growth was not the cause: the main KV is reserved for the whole prompt at once. Two things did cost time in the 127K run (ctxbench on master, profiled: 281 tok/s, 470 s): the PLE table rows, random 4 KiB reads from the SATA SSD because the expert uploads keep evicting the 14 GB table from the page cache (`ple.gather` 106 s, a fifth of the prefill), and the MTP head's KV, which grew chunk by chunk and took a fourth cache page that the governor grew back and gave away again. The next chunk's rows are now prefetched while the current one runs (a5c485f; `ple.gather` 1.3 s), and the MTP head's KV is reserved with the prompt (1ecf034): the same run took 341 s at 390 tok/s (profiled). The needle test alone on the branch: 377-408 s (prefill 335-356 tok/s), within its run-to-run spread of master's 406 s; a single 127K call of ctxbench with speculation on prefills 411 tok/s on the branch, so what holds the test back is not found yet. In the `slow` chunk the test now takes 7.0 minutes (the chunk 14.1).
- **Long context** (`dllm dev ctxbench --text docs --speculative off`, decode 64, Qwen4-35B-A3B, prefill tok/s of the segment, master / branch): 8K 444-461 / 487, 32K 360 / 502, 64K 353 / 481, 127K 338 / 437; the whole 127K prompt 352 / 410 (+16%). Decode within noise (33-43 tok/s on both).

## BF16 weights (2026-12-12)
- **Why.** An uncensored Qwen4-35B-A3B fine-tune (AtomicChat, Q4_K_M in 2 shards) keeps `ple_conv1d` in BF16 (the bartowski file has it in F16) besides the BF16 indexer projections. The GPU refused the conv taps (F32/F16 only) and the CPU fallback refused them too.
- **Matrices.** BF16 stays BF16 on the GPU instead of being widened to F32 at upload: `matvec_bf16.hlsl` is `matvec_f16.hlsl` with `asfloat(v << 16)` for the f16 conversion (F16's compiled code is unchanged), and the GEMM got WTYPE 30. The planner counts BF16 at 2 bytes a weight (`GpuWeight.StoredType` no longer maps it to F32), which moved the tiny Qwen4 golden plans. On the CPU, `VecDot.BF16` now uses F32's four accumulators and order, so a BF16 row gives the bits of the same row in F32; `Dequant` widens BF16 8 at a time.
- **Small tensors.** Norms, biases, `rope_freqs` and conv taps may be F32, F16 or BF16: `GgufFile.F32Data` widens the others once and keeps the copy until the file is disposed (`CpuBlockUtil.F32Vector`, `GpuBackend.UploadVectors`, the router predictors, the vision encoder's vectors and patch kernel). BF16 PLE conv taps keep fp32 inputs (llama.cpp's BF16 mul_mat would round them to bf16; F16 taps keep rounding them to f16).
- **MTP experts.** The fine-tune's MTP layer has Q8_0 experts (3264 KiB) where the trunk's widest are 2248 KiB; the expert staging buffers were sized from the trunk, so loading the GPU draft head overran them (an access violation in `ExpertUploader`). They are now sized over the MTP layers too, and an upload larger than the staging throws.
- **Tests.** A synthetic Qwen3 in BF16 everywhere (matrices, the tied embedding, norms) gives the logits of its F32 twin exactly on the CPU and the GPU (16 positions, prefill and decode), and the GPU-sized tiny Qwen4 with every float tensor but the experts in BF16 matches its F32 twin (GPU KL 2e-11, CPU bit-exact). `Qwen4UncensoredGpuTests` (Huge): 40/40 layers on the GPU, "中国的首都是哪座城市？" → "中国的首都是北京。", "What is the capital of Japan?" → "The capital of Japan is Tokyo."; on "The capital of France is" its next-token distribution is KL 0.27 from the base model's, same top-1.
- **Speed** (`bench.ps1`, 497-token prompt, 256 tokens, speculation `auto`, median of 3): the fine-tune prefills 172 tok/s and decodes 40.4, the bartowski file 249 / 50.3 on the same build. The gap is the fine-tune's quant mix, not BF16: its experts take 19.1 GiB (Q5_K/Q6_K in 10 layers), and its 1.2 GiB of Q8_0 MTP experts do not fit beside the expert cache, so its draft head runs on the CPU (5.0 ms a draft against 1.4 ms).

## LoRA adapters (2026-12-12)
- **Why.** AtomicChat's uncensored Qwen4-35B-A3B comes as llama.cpp LoRA adapters: a Repair LoRA for their edited model (`output.weight`, rank 8, F16, alpha 8) and an uncensoring LoRA for the unedited base at `--lora-scaled FILE:1.8` (rank 1, F32; `attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps` of layers 0-39, `blk.1.ple_value`, `token_embd`; its alpha key is `adapter.lora_alpha`, which llama.cpp does not read, so the scale stays 1.8).
- **Design.** Run-time terms, not merged weights, so adapters stay small beside quantized weights, combine, and take their scale at load; llama.cpp's rules for the file and its arithmetic (docs/design.md, LoRA adapters).
- **Correctness.** Synthetic adapters against merged weights: 1e-6 to 2e-5 with F32 matrices, 1.0-1.7% of the adapter's effect on lattice Q8_0 experts (every GPU expert path); scale 0 bit-identical. The real adapters against llama.cpp: KL mean 0.019 (Repair) and 0.026 (uncensoring, GPU), effect 1.02 and 0.77-0.79 times llama.cpp's.
- **Cost.** Prefill within noise; decode -6% with the 121-pair uncensoring LoRA (dispatch and barrier latency, not GPU time; the fused matvec epilogue measured the same and was dropped), above the 3% aimed at. Fewer barriers (the down terms added in `moe_combine`, the dense terms in a consumer that already waits) are what is left to try.

## Features after the phase notes (2026-12-10 to 2026-12-11)
Written on 2026-12-12 from the commits and the docs of the time; the commit hashes say where to look. `design.md` describes each feature as it is now.

- **Tool calls and reasoning effort** (4d0609b, cfa7ed8, 745fdc7). The chat templates render tools and calls as each GGUF's Jinja does (Qwen3 JSON in `<tool_call>`, Qwen3.5 and Qwen4 as Qwen3-Coder XML), the server parses calls incrementally and forces the opening of a call for `tool_choice: required` or a named function. `--reasoning-effort` maps Qwen4's levels and turns thinking off for the others. `dllm run` shows reasoning, answer and calls apart.
- **Options review** (`reviews/options-review.md`; 22f5a58, c4da108, 96e63f0, d95f97a, 82acdea). The flags became goals and limits (`--context auto|max|N`, `--device auto|cpu|gpu|gpu:N`, `--vram-limit`, `--ram-limit`), and the mechanism flags and tuning variables one table of debug keys (`--debug key=value`, `DLLM_DEBUG`, `dllm dev keys`). `--context auto` takes the largest context up to 32K that keeps the GPU layers and 90% of the decode estimate (c32bf5b counted attention's KV reads in the estimate, so the half-full context is planned); the GPU plan picks the prefill batch from 512, 256 and 128 the same way, within 2%. Calibration runs on first use, and the compute units come from a table of known adapters.
- **Split models** (9fe1f41): a gguf-split model opens from any shard, and header-only models let the planner run on a file that is not on disk.
- **Speculative decoding** (e7f9988, d19b067, 34a3258, 33e58bc, da630ac, bc4b3ca). First a CPU draft head over the MTP layer with one verify pass per step and exact rollback (the recurrent state's per-row speculation slots, 597ee79), then the head on the GPU with resident Q4_0 experts (294012e ran Q4_0 on the GPU for it) and uploaded verify misses, then `auto`, which measures speculative and plain steps per session and drafts from the whole vocabulary when the text needs it. Auto was turned on for Qwen4 on the GPU, then for Qwen3.5 GGUFs with an MTP layer on the GPU. The plan's speculative estimate (1.5 plain steps plus the draft per step) came last. The A/B tables are below under the moved measurement logs.
- **Grouped attention** (c5668c7, 4d97ed6). `attn_group.hlsl` reads each K/V row once per GQA group in decode and prefill, dense and sparse: Qwen3 decode at 32K doubled. It prefills as fast as DirectML's MultiheadAttention on RDNA2, so DirectML attention now runs only for the shapes it does not cover (Qwen3-0.6B) and its reservation goes to the expert cache.
- **Models: catalog, pull, recommend** (4dc674b, 2cda4ef, 2c6efd2, 1383fa8, 24da250, ea335e3; design in `research/gui-design.md` 4.3-4.5). `DirectLLM.Models`: a Hugging Face client, a resumable downloader that checks SHA-256, a catalog of GGUFs with reduced headers at pinned commits (and the mmproj of the models that take images), and a recommender that plans each entry on this PC. `dllm pull`, `dllm recommend`, and `-m` by catalog id or repository. Models already on the PC are found in the download folder, `--models-dir` and `DLLM_MODEL_PATH`.
- **Structured output** (22db572). A JSON schema compiles into a byte-level grammar that constrains the sampler over a token trie; the mask is computed only when the model's own choice is refused. `response_format`, `GenerationOptions.Grammar` and `dllm run --json-schema`.
- **Three server APIs** (d748558, c21500b, f6688a9). The OpenAI Responses API (`/v1/responses`, items, typed events, `previous_response_id` over a response store) and Anthropic's Messages API (`/v1/messages`, thinking and tool-use blocks, `count_tokens`, `x-api-key`) beside chat and text completions; then loading on demand (`IEngineSource`, `dllm serve --load-on-demand`), with `/health` and `/v1/models` that never load.
- **Memory governor** (0bf0f16, b718b8e, 2e0013b, 7d7a172, 48e2d9c, 57a8b6a; `research/adaptive-memory.md`). Expert-cache pages that Windows moved to system memory are dropped at step boundaries (a read probe finds them), out of video memory at load backs off one step at a time, and memory is reported in `run`, `/stats` and `/health`. Then residency priorities below every other buffer, D3DKMT's demoted bytes split by priority class, growing back one page at a time after a quiet period with a dead band, the RAM arena committing only live slots and giving them back under RAM pressure, events, and the opt-in layer rebuild (`memory-rebuild=on`) that moves every session's state into a model with fewer or more GPU layers. Pressure test on Qwen3-30B with a second process taking 8 GiB: decode 39-25 tok/s under pressure and back to 60-68 after it left, where it had stayed at 20-23 without the governor.
- **Quant types** (294012e, 5c78c87, 4d05194, 28e986d, b3e0acc; `research/next-models.md`). Q4_0 on the GPU (expert kernels; dense matrices converted to Q8_0 on upload), then Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and MXFP4 on the CPU (bit for bit against ggml's dequantization) and Q4_1, Q5_0, Q5_1 and all of those on the GPU (matvec, GEMM and expert kernels), checked against llama.cpp on llama-quantize mixes of Qwen3-0.6B and an MXFP4 requantization of the wide tiny Qwen4. A consistency test keeps the type lists of the CPU, the GPU and the shaders in agreement.
- **Image input** (1ca8c32, bf8ce6a, 13ee016, ddbd78d, 6d2522d; `research/vision.md`). WIC decoding and mtmd's preprocessing, the Qwen3-VL vision encoder on the CPU (checked against llama-mtmd-cli), image embeddings spliced into Qwen3.5 and Qwen4 prompts at M-RoPE positions on both devices with the prefix cache keyed on the image, images in every server API, the encoder counted in the plan, then the encoder on the GPU: a 1024 x 1024 image in 0.6-0.8 s instead of 37-124 s.
- **The desktop app** (26a1600 to 77ce07b, then f53cb44, 5b3dedc, 40d332f; `research/gui-design.md`, `app.md`). A WinUI 3 app built from the dotnet CLI on the Windows App SDK component packages (so the engine keeps its own DirectML.dll), on `DirectLLM.Hosting` (f8d9f8b: the engine host that loads on demand and shares one job queue between chat turns and the server). In order: the model menu and plan dialog with a status bar, the landing screen with recommendations and downloads, chat with streaming and reasoning effort, conversations, Markdown answers, settings and live status, finding the user's models and calibrating before recommending, images, the tray and start at sign-in, load progress, the catalog browser, Add from Hugging Face and notifications; then logs and crash records, CI and the unsigned MSIX, and test signing.
- **Dense families** (380de00, ea335e3, 05dbaa4; `research/next-models.md`). Qwen2.5 (`qwen2`), Llama 3 (`llama`) and Granite 4.2 (`granite`) on Qwen3's dense blocks: q/k/v biases, interleaved RoPE with `rope_freqs` factors, a Q scale for `attention.scale`, the Llama 3 and GPT-2 pre-tokenizers, their chat templates and tool-call syntax, checked against llama.cpp on the CPU and the GPU.
- **Tech-debt assessments 2 and 3** (`reviews/tech-debt-assessment-2.md`, `reviews/tech-debt-assessment-3.md`). The family seam (`IModelArchitecture`, the weight manifest, bodies and wrappers, dc09fde to 6c27e55), then the hosts (one chat pipeline and one `LoadSettings` in Hosting, 227c0cb and c8e631c; one `EngineHost`, 110c1a3), the engine's typed errors, cancellable loads and the split of `ModelBuilder`, `Session.Generate` and the large files, synthetic test models written by the tests, and the docs (an index, status blocks, the app guide, this history and the contributor pages).

## Measurement logs moved from design.md (2026-12-12)
`design.md` keeps one performance table, re-measured on 2026-12-12 with the tuning skill's rig (486-token prompt, 256 greedy tokens, median of 3 after a warm-up). The A/B logs and the table it replaced moved here, as written.

### Speculation estimate against measured decode
RX 6800, warm, 256 tokens, greedy, thinking off; tok/s, mean of 3 runs per mode:

| Model (plan) | prompt | off | auto (acceptance) | est. plain / with speculation (range) |
|---|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M (2989 slots, ctx 32K) | code | 42.6 | 44.6 (87%) | 40.3 / 42.7 (40.3-49.2) |
| | English chat | 42.3 | 44.7 (67%) | |
| Qwen3.5-9B Q4_K_M (bartowski, 2 runs) | code | 68.7 | 83.9 (91%) | 61.7 / 64.2 (61.7-73.9) |
| | English chat | 68.7 | 72.9 (70-74%) | |

Qwen4's speculative estimate is 4% under the measured auto speed on both prompts. On Qwen3.5-9B the plain estimate is 10% low, which carries over; at the measured acceptance the formula gives 82.2 tok/s for the code prompt (measured 83.9). Single runs of one mode varied by 10% between sessions (Qwen4 off: 39.6 in one, 43.8-44.4 in the next), and so did the gain (+10% then +2-4%).

### Speculation depth (Qwen4-35B-A3B, before the vocabulary fallback)
Greedy, 256 tokens after a short prompt, warm, RX 6800; another process loaded the machine during the A/B runs, so single runs vary by up to 30%; ratios are within one binary.

A/B before the vocabulary fallback (base: the CPU draft head and CPU verify misses; mean of 2 alternating runs, tok/s; another process loaded the machine):

  | prompt (k=1 acceptance) | off | k=1 | k=2 | k=3 | base k=1 / off |
  |---|---|---|---|---|---|
  | code (92%) | 36.5 | 44.8 | 40.2 | 31.0 | 36.7 / 31.6 |
  | chat (74%) | 37.7 | 46.6 | 44.8 | 34.0 | 38.1 / 32.4 |
  | Chinese (50%) | 41.8 | 39.9 | 39.8 | 30.5 | 35.3 / 30.4 |

### Speculation auto against off and on
A/B, Qwen4-35B-A3B, RX 6800, warm, 256 tokens, thinking off, greedy (temperature 0, no presence penalty) except the sampled row (the model card's non-thinking sampling, seed 7); mean of 3 alternating runs, tok/s, with the vocabulary fallback; the same binary for all modes:

  | prompt | off | on (k=1) | auto | auto vs off / vs on | acceptance on / auto | plain steps in auto |
  |---|---|---|---|---|---|---|
  | code (Python + pytest) | 39.35 | 44.48 | 44.21 | +12.4% / -0.6% | 91% / 91% | 5 of 137 |
  | English chat (travel plan) | 44.69 | 49.93 | 49.36 | +10.4% / -1.1% | 74% / 73% | 5 of 150 |
  | Chinese prose | 54.54 | 60.21 | 58.73 | +7.7% / -2.5% | 61% / 59% | 5 of 163 |
  | mixed (Chinese explanation of Python) | 40.59 | 45.82 | 44.88 | +10.6% / -2.1% | 84% / 83% | 8 of 144 |
  | Chinese prose, sampled | 50.45 | 52.71 | 51.52 | +2.1% / -2.3% | 51% / 49% | 5 of 174 |

  The same prompts on Qwen3.5 (greedy, mean of 2-3 alternating runs, tok/s; off / on / auto, acceptance in auto): bartowski's 9B Q4_K_M code 69.2 / 84.7 / 83.8 (90%), English chat 69.2 / 75.8 / 75.5 (75%), Chinese prose 69.1 / 73.9 / 70.3 (64%), mixed 69.4 / 82.0 / 80.6 (83%); the 0.8B Q8_0, dispatch-bound at 320 tok/s, 319.1 / 358.5 / 351.1 (88%), 320.6 / 326.9 / 322.2 (64%), 321.0 / 298.2 / 303.9 (51%: auto plain for 176 of 229 steps, 5% below `off` from the loaded head's upkeep), 322.0 / 355.8 / 346.5 (81%). Before, auto left Qwen3.5 plain.

  Runs of one mode agree within 1% (the sampled row within 8%: its first run was slower in every mode). Auto trails `on` by its probes and its plain warm-up, and by a slightly different reply where plain steps compute CPU misses (59% against 61% acceptance on the Chinese prompt).

### DirectML prefill attention against the grouped kernel
Measured against the grouped kernel (RX 6800, `dllm dev ctxbench --points 2K,8K,16K,32K`, warm, average prefill tok/s from 0 to the point, own / DirectML; long-context.md 5.7): Qwen3-8B 687/667, 496/494, 359/350, 228/221; Qwen3-30B-A3B (expert slots pinned at 2800 in both) 348/336, 369/333, 305/252, 216/165; Qwen3.5-35B-A3B 382/371, 463/445, 443/422, 399/369; Qwen4-35B-A3B (DirectML covers only its dense window below 2051 keys) 326/318, 386/383, 395/394, 393/393. The reservation cost Qwen3.5-35B-A3B 195 expert slots at 32K (decode at 32K 49.6 → 47.2 tok/s), Qwen3-30B-A3B 104 at 8K and Qwen4 22; on Qwen3-8B it held 308 MiB at 8K and 1.2 GiB at 32K.

### The performance table before 2026-12-12
These are all the current numbers in one place. Machine: RX 6800 16 GB, Ryzen 7 5700X, 32 GB RAM, SATA SSD (562 MB/s), Release build. Numbers are tok/s unless noted. `history.md` has how each one was obtained and the numbers that came before them.

| Model | Setup | Prefill | Decode | Conditions |
|---|---|---|---|---|
| Qwen3-8B Q4_K_M | all on GPU | ~520 | 73.2-74.2 (est. 75.1) | decode: 256 tokens, 23-token prompt, idle machine (browser and desktop holding about 1.5-2 GB of VRAM); prefill from the first README |
| Qwen3-8B Q4_K_M | `hog-vram=12G` (about a 4 GB card): 16 layers + prefill stream | 411 | 9.7 (est. 10.9) | 474-token prompt, 128 tokens; `prefill-stream=off` (17 layers): 51 and 10.2 |
| Qwen3-8B Q4_K_M | CPU only | 29 | 6.3 | 474-token prompt, 128 tokens |
| Qwen3-0.6B, low-bit mixes | all on GPU / CPU only | - | Q4_K_M 282 / 67; Q2_K 263 / 83; Q3_K_M 278 / 65; Q4_1 305 / 63; Q5_1 286 / 56; IQ4_NL 255 / 67; IQ4_XS 247 / 63; IQ3_XXS 238 / 52; IQ3_M 240 / 45; IQ2_XXS 261 / 49; IQ2_XS 259 / 49; IQ2_M 232 / 38 | 128 tokens after an 8-token prompt, one run each (`dllm run --raw`); the GPU figures are dispatch-bound at this size |
| Qwen3-30B-A3B Q4_K_M | default (VRAM expert cache, mmap) | 209-240 | 67.2-70.3 (est. 73.6); 54-61 | 256 tokens after a 23-token prompt, idle machine, 1 GiB expert pages (4 GiB pages: 31); second figure after a 903-token prompt on a shared machine |
| Qwen3-30B-A3B Q4_K_M | `hog-vram=8G` (about an 8 GB card) | 173 | 41.0 (est. 38.3); 26-28 | same two conditions |
| Qwen3-30B-A3B Q4_K_M | `hog-vram=12G` (experts on the CPU, 203 prefill-only VRAM slots) | 143 | 20.2 (est. 23.1) | 474-token prompt, 128 tokens; median of 3 on a shared machine (18.4 without the expert warmer) |
| Qwen3-30B-A3B Q4_K_M | `hog-vram=12G`, `--device gpu`, `expert-arena=8G` | 5.6 | 5.05 (est. 7.0) | 128-token prompt; 65 MiB SSD reads/token |
| Qwen3-30B-A3B Q4_K_M | `hog-vram=12G`, `--device gpu`, `expert-arena=4G` | 5.6 | 1.61 (est. 2.0) | 128-token prompt; 268 MiB SSD reads/token, SSD-bound |
| Qwen3-30B-A3B Q4_K_M | `--device cpu`, `expert-arena=8G` | 5.3 | 4.03 | 128-token prompt, 64 tokens |
| Qwen3-30B-A3B Q4_K_M | CPU only | 38-40 | 13.2-13.7 | 474-token prompt, 128 tokens |
| Qwen3.5-35B-A3B Q4_K_M | default (VRAM expert cache of 6060 slots, mmap) | 117-152 | 46.0; 31-42 (est. 67) | first figure: 23-token prompt, 256 tokens, idle machine, 1 GiB expert pages (4 GiB pages: about 41); then 444-token prompt, 512 tokens, warm page cache; from a cold arena 13.8 / 38-41; before the Q5_K expert kernels (experts on the CPU): 7.7 / 4.8 |
| Qwen4-35B-A3B Q4_K_M | default (VRAM expert cache of 3490 slots, mmap) | 224; 344-364 | 46.5-46.7; 40 | first figures: 884-token prompt (batch 256), then 4448- and 11120-token prompts (batch 512, QSA sparse past 2050); decode: 256 tokens after a 33-token prompt, warm page cache (cold: 10-32), then 64 tokens at 11K context |
| Qwen4-35B-A3B Q4_K_M | the same, fused mixers and grouped sparse attention, A/B against the build before | 177; 310; 328 (before: 176; 284-294; 299-301) | 50.0-50.9 (before: 49.1-49.9) | 891-, 4349- and 10838-token prompts from the parity corpus (batch 256, 512, 512), alternating runs; sparse attention 3.7 s → 0.68 s of the 10838-token prompt (0.8 → 4.3 TFLOPS); decode: 256 tokens after a 39-token prompt, warm |
| Qwen4-35B-A3B Q4_K_M | expert warmer (`HcStreamMeanRouterInput`), A/B against the build without it | | default (92% decode hits): 45.2 (before: 45.4-45.9); `hog-vram=5G` (78.5% hits): 34.8-35.1 (before: 34.4-34.8); `hog-vram=7G` (68%): 29.4-30.5 (before: 30.4); `experts=cpu`: 25.7-25.9 (before: 24.3-24.4) | 42-token prompt, 256 tokens, greedy, warm, alternating runs (first run of each set dropped: cold page cache); with the full FFN mixer as predictor: 44.2, 34.3 and 24.4. Qwen3-30B and Qwen3.5-35B unchanged (same warmed / used counts; 67.0 and 50.5 default, 21.0 and 26.9 with `experts=cpu`) |
| Qwen3.5-0.8B Q8_0 | CPU only | 122-140 | 18-26 | 772-token prompt, 128 tokens, on a machine shared with another benchmark; llama-bench at the same time: pp474 172 ± 57, tg128 19 ± 7 |

With the same 474-token prompt and 128 tokens, all on the GPU:
- Qwen3-8B: 600 prefill, 74.2 decode.
- Qwen3-30B-A3B: 185 prefill, 73 decode. With `hog-vram=8G`: 152 and 30.

llama.cpp CPU, for comparison (llama-bench, 8 threads, pp474 / tg128):
- Qwen3-8B: 51.7 / 6.8.
- Qwen3-30B-A3B: 64.5 / 14.7.

Kernel-level numbers (RX 6800):
- **Matvec, cold.** Q8_0 467-499 GB/s, Q4_K 310-493 GB/s, Q6_K 300-493 GB/s and F16 315-482 GB/s across the 8B shapes. Peak is about 512 GB/s.
- **Prefill GEMM.** About 10-12 TFLOPS fp32.
- **Overheads.** A submit → fence → CPU wake round trip costs about 58 µs. CPU record cost is about 0.33 ms per 8B token.
- **Transfers.** PCIe upload is 14.2 GB/s (GPU copy), and parallel memcpy from the page cache into staging about 9 GB/s.
- **Correctness.** Top-1 agreement with llama.cpp is 98-100% and the mean KL 2-8e-3, the same order as llama.cpp with flash attention on vs off.
