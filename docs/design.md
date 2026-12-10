# DirectLLM design

DirectLLM is a local LLM inference engine in C# for Windows. It reads GGUF models and runs them on D3D12 compute shaders, on AVX2 CPU kernels, or on both. It ships as a library, a CLI (`dllm`) and an OpenAI-compatible HTTP server.

This document describes the architecture as it is now. The phase-by-phase log (plans, review decisions, experiments, rejected ideas and the measurements behind each choice) is in [`history.md`](history.md). Research notes are in [`research/`](research), the phase 0 GPU spike in [`spike-results.md`](spike-results.md), and the review notes in [`reviews/`](reviews).

## Goals and constraints
- **Input.** GGUF files. The architectures are Qwen3 dense (`qwen3`) and Qwen3 MoE (`qwen3moe`), and Qwen3.5 dense and MoE (`qwen35`, `qwen35moe`: Gated DeltaNet layers between gated full-attention layers), see [Qwen3.5](#qwen35-hybrid-models), and Qwen4 MoE (`qwen4exp`: hyper-connections, QSA sparse attention, an n-gram embedding), see [Qwen4](#qwen4). The quant types are F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K and Q6_K on the CPU, and F32, F16, Q8_0, Q4_K, Q5_K and Q6_K on the GPU (BF16 matrices are widened to F32 and Q4_0 matrices converted to Q8_0 on upload; Q4_0 experts have their own kernels).
- **Low VRAM must work.** Being slower is acceptable. Weights live in three tiers: VRAM, host RAM and SSD (the GGUF file itself). Layers that don't fit run on the CPU, and MoE experts that don't fit are cached.
- **Correctness reference: llama.cpp.** Teacher-forced per-position logits are compared with `llama-perplexity --kl-divergence-base`. Greedy text equality is only a smoke test, because llama.cpp quantizes activations to Q8 for its dot products.
- **Dev machine.** AMD Radeon RX 6800 16 GB (RDNA2), Ryzen 7 5700X (8C/16T, AVX2/FMA), 32 GB RAM, a SATA SSD (Samsung 850 PRO), Windows 11, .NET 10. Smaller cards are simulated with `--debug hog-vram=N` (occupy VRAM first) or planned for with `--vram-limit`, and smaller RAM with `--ram-limit` or `--debug expert-arena=N`.
- **Dependencies.** A Vortice.Windows checkout next to the repository (D3D12, DXGI, DirectML, Vortice.Dxc), the same one NaiveDiffusion uses. Build properties resolve it from the repository or from an agent worktree (`Directory.Build.props`).

## Why D3D12 compute, with DirectML optional
DirectML compiles operators per shape. Its only weight quantization is an int8 Dequantize into a temporary fp16 buffer. That fits an autoregressive LLM badly:
1. **Decode is a batch-1 matrix-vector product bound by memory bandwidth.** Dequantizing 4-bit weights to fp16 first reads and writes 3-5x the bytes a fused kernel reads. DML Dequantize cannot express the Q4_K and Q6_K block layouts at all.
2. **The KV length changes every token.** DML graphs need fixed sizes, and masks exist only inside MultiheadAttention.
3. **The spike found no prefill win.** At M=512 the own fused-dequant Q4_K GEMM matches or beats the DML fp16 GEMM while reading 4-bit weights. DML won only at M=64 with small N, and would need a resident fp16 copy of every weight (3.6x the VRAM). See `spike-results.md`.

The engine therefore runs its own HLSL compute shaders on one D3D12 device. Shaders are compiled at runtime with DXC and cached on disk. They bind through root constants and root SRV/UAV descriptors on raw buffers, with no descriptor heap.

DirectML is used where it measurably wins, isolated behind the GPU kernels:
- `GpuDeviceOptions.EnableDirectML` creates the DML device, recorder and descriptor heap (`GpuDevice.Dml.cs`). `DirectMLOptional` (what the engine uses) leaves the device without DML instead of failing when DirectML.dll or the driver can't provide it.
- `Gpu/Dml/DmlOperator.cs` records a compiled graph into the same command list as the custom kernels, with one binding set per distinct binding.
- `Gpu/Dml/DmlAttention.cs` is the one production use: prefill attention over long contexts (below).
- `DmlGemm` and `DmlLinear` exist for the benchmarks only.

**DirectML policy.** The user's policy is to use DirectML on the paths where it measurably wins, and the engine's own HLSL elsewhere. Each candidate is benchmarked against the own kernel on the same shapes before it is enabled. The evaluation ([`reviews/dml-evaluation.md`](reviews/dml-evaluation.md)) found:
- For linear layers, own kernels win or tie for every supported type. DML's int8 dequant is not fused (24 GB/s), and K-quants can't be expressed in DML.
- DML MultiheadAttention beats the own prefill attention by about 2.5x once a pass covers 1.5K or more keys. It is on by default (`dml-attention=auto`), see [DirectML prefill attention](#directml-prefill-attention).

## Module map
```
src/DirectLLM/                 the engine (classlib)
  Gguf/       DirectLLM.Gguf       GgufFile (memory-mapped reader, validated tensor table, split models, header-only
                                   models for planning), GgmlType, block geometry
  Quant/      DirectLLM.Quant      scalar reference dequant, activation quantization (Q8_0 / Q8_K), fp16 / bf16
  Cpu/        DirectLLM.Cpu        AVX2 VecDot / VecDotX4, CpuMatMul, CpuAttention, CpuOps, thread pool, topology,
                                   CpuBackend (+ CpuTuning), CPU blocks: Qwen3's dense CpuAttnBlock / CpuFfnBlock, and
                                   bodies (ICpuBody: CpuDeltaNetBody + DeltaNet kernels and state, CpuGatedAttention +
                                   CpuQsaIndexer / CpuQsaKvLayer, CpuMoeBody, CpuSharedExpertBody) under wrappers
                                   (CpuPreNormBlock, CpuHyperConnectionBlock + CpuHcMixer, CpuPle), CpuOutputHead
                                   (+ ICpuHeadNorm), embeddings, CpuExpertCompute, ExpertWarmer (predicted-expert
                                   prefetch beside GPU layers), CpuProfiler
  Gpu/        DirectLLM.Gpu        GpuDevice (partial files: lifecycle, resources, dispatch, submit, transfers, timing,
                                   memory/hog, Dml), GpuBuffer/GpuArena, ShaderCompiler, ComputeKernel, GpuKernels,
                                   GpuBackend, GPU blocks: Qwen3's dense GpuAttnBlock / GpuFfnBlock, and bodies
                                   (IGpuBody: GpuDeltaNetBody, GpuGatedAttention + GpuQsaIndexer, GpuMoeBody,
                                   GpuSharedExpertBody) under wrappers (GpuPreNormBlock, GpuHyperConnectionBlock +
                                   GpuHcMixer, GpuPle), GpuOutputHead (+ IGpuHeadNorm), MoE state (GpuMoeShared,
                                   GpuExpertCache, ExpertSlotLru, ExpertUploader, ExpertSlotLayout, MoeReadbackLayout),
                                   GpuLayerStream (prefill of CPU layers on the GPU), GpuModel checks
  Gpu/Shaders/                     HLSL, embedded as DirectLLM.Shaders.<file>
  Gpu/Dml/                         DirectML: DmlOperator, DmlAttention (prefill attention); DmlGemm, DmlLinear (bench)
  Model/      DirectLLM.Model      ModelConfig, WeightRef, the block seam (Blocks.cs), HiddenState, KvCache,
                                   Transformer (forward driver), MoE routing / plan / expert providers / stats
  Storage/    DirectLLM.Storage    HostExpertArena, ExpertFileReader (unbuffered SSD reads), ExpertStore
  Tokenizer/  DirectLLM.Tokenizer  BPE (GPT-2 byte level, Qwen2 pre-tokenizer), ChatTemplate (ChatML), streaming detokenizer
  Runtime/    DirectLLM.Runtime    Engine, EngineOptions, TuningOptions, DebugKeys, ContextSize, ModelBuilder, Session,
                                   Sampler, EngineGate, Calibration, LogitsParity, ByteSize
  Runtime/Architectures/           IModelArchitecture (one per family: Qwen3, Qwen35, Qwen4; resolved from
                                   general.architecture by ModelArchitectures): the family's config, its CPU and GPU
                                   blocks, embedding and head, chat template and sampling defaults
  Runtime/Planning/                ModelInventory, HardwareInfo, CostModel, PlanOptions, PlacementSolver (+ cost model),
                                   PlacementPlan, PlanReport
  Runtime/Memory/                  the memory governor: MemorySnapshot / IMemoryProbe, WindowsMemoryProbe (DXGI, PDH,
                                   D3DKMT, RAM), MemoryPolicy, MemoryGovernor, IElasticMemory (the VRAM expert cache:
                                   GpuExpertCacheMemory in Gpu/, with ResidencyProbe and probe_read.hlsl)
src/DirectLLM.Models/          HuggingFaceClient (tree listing, resolve, ranges), Downloader (resumable .part, SHA-256,
                                   shards), Catalog (catalog.json with reduced GGUF headers), Recommender, ModelLibrary
                                   and ModelResolver (-m by catalog id or repository); uses the engine's GgufFile and
                                   Engine.Plan only
src/DirectLLM.Server/          OpenAI-compatible HTTP server (ASP.NET Core minimal API)
src/DirectLLM.Cli/             dllm (System.CommandLine); CliOptions maps flags to EngineOptions / SamplingOptions
tools/GpuSpike/                phase 0 GPU measurements (matvec variants, upload, DML vs own GEMM)
tools/GpuBench/                kernel benchmark on Qwen3-8B shapes (matvec GB/s, GEMM TFLOPS)
tools/CpuBench/                CPU decode benchmark: DRAM bandwidth, one-token MoE layer, dense layer matvecs
tests/DirectLLM.Tests/         engine tests; TestSupport/ holds the shared helpers
tests/DirectLLM.Server.Tests/  server tests
```
The dependencies point downwards, by `using` directives:
- `Gguf` depends on nothing.
- `Quant`, `Model` and `Tokenizer` depend only on `Gguf`. `Model` defines the seam interfaces.
- `Cpu`, `Gpu` and `Storage` implement blocks and expert providers against `Model`. `Gpu` uses the CPU backend for MoE misses and the store for arena-backed experts.
- `Runtime` assembles everything.

One cycle remains: Cpu ↔ Storage. The CPU MoE block reads experts from `ExpertStore`, and the store's lookahead uses the CPU backend. The Gpu ↔ Runtime and Model → Runtime cycles were removed in the refactor (`ModelBuilder`, `KvCache` in Model), and Gpu ↔ Storage after it: `Storage` no longer reads `ExpertUploader.AsyncSlots` (`ExpertStore.MaxHolds` is a literal, and a test checks that it covers the uploader's slots), so only `Gpu` → `Storage` is left.

No layer reads the environment: the kernel switches are per engine, in `TuningOptions`, not process statics. `TuningOptions.Cpu` (`CpuTuning`: the CPU fast paths: grouped decode attention, fused decode matmuls, the expert decode path, idle prefetch) goes to the `CpuBackend`, and `TuningOptions.Attention` (`AttentionTuning`: fp16 query rounding below `AttentionNumerics.RoundQueryBelow` tokens, dense QSA) to both backends, so CPU and GPU layers of one engine round the same way; the GPU frames, layers per submit and compute units go to the device and backend `ModelBuilder` creates. Only the ISA gate `VecDot.UseAvx2` and the profiler switch `CpuProfiler.Enabled` remain process-wide.

## The block seam and placement
**The seam is the block, not the op.** A layer is an attention block plus an FFN block, or plus a MoE block for MoE models (`IBlockExecutor`, `IAttentionBlock` in `Model/Blocks.cs`). A block reads and updates the hidden state in place, residual add included. CPU and GPU blocks are separate classes with their own kernels. They don't share an op-level interface.

- **Hidden state.** It is fp32 `[n_tokens x n_embd]`. `HiddenState` can be owned by a device (`IHiddenStateDevice`): consecutive GPU blocks never touch the host, and any host accessor downloads on demand. A GPU prefix with a CPU suffix therefore crosses PCIe once per forward pass.
- **Hidden sink.** `Transformer.ForwardInto` takes an optional `IHiddenSink`, which receives each chunk's final hidden state (after the last layer, before the head; hc x n_embd per row for Qwen4) with its position. The state may still be on a device; nothing is copied without a sink. A multi-token-prediction draft head reads its input from it (`eh_proj · [enorm(e); hnorm(h)]`).
- **MTP layers.** `ModelConfig.NextnLayers` (`nextn_predict_layers`) counts the multi-token-prediction blocks stored after the trunk (`BlockCount` = trunk + MTP). The forward pass does not run them, but the per-layer kinds (`IsRecurrent`, `IsQsa`, compress ratios) cover them, so the architecture's factories build their attention and FFN blocks at layer n_layer from `blk.{n_layer}.*` (the trunk's tensor names; the MTP-only tensors are `blk.{n_layer}.nextn.*`), and a `KvCache` with `firstLayer` = n_layer holds their KV under their own layer numbers. The draft head and the speculative loop are in [Speculative decoding (MTP)](#speculative-decoding-mtp).
- **Placement is static per session.** Layers 0..N-1 run on the GPU and the rest on the CPU, like llama.cpp `-ngl` (`--debug gpu-layers=N` forces the count). Each layer's KV cache belongs to the device the layer runs on (`IKvLayer`, created by the attention block), and is fp16 on both devices.
- **Bodies and wrappers.** A Qwen3 MoE, Qwen3.5 or Qwen4 block is a body (the layer's math) inside a wrapper (the residual handling), on both devices, so the families share their bodies. The GPU shape is in [Blocks: bodies and wrappers](#blocks-bodies-and-wrappers); the CPU one mirrors it:
  - Body (`ICpuBody`, `Cpu/CpuBody.cs`): `Forward(input, n, output, accumulate, residual, ctx)` reads `input` [n x n_embd] and writes `output`, or computes the whole result and then adds it (so the sums are those of a separate residual add). `residual` is the hidden state, read only by the MoE lookahead. Token mixers also create their session state (`ICpuAttentionBody.CreateKvLayer`). The bodies: `CpuDeltaNetBody` (`sigmoidGate` for Qwen4, extra state for the n-gram embedding), `CpuGatedAttention` (dense, or with `CpuQsaIndexer` as its key selector for Qwen4), `CpuMoeBody`, and `CpuSharedExpertBody` around it (routed experts added first, then the shared expert).
  - Wrappers: `CpuPreNormBlock` / `CpuPreNormAttention` (Qwen3 MoE, Qwen3.5: RMSNorm, then the body adds into the hidden state; the MoE one queues the next step's idle prefetch first) and `CpuHyperConnectionBlock` / `CpuHyperConnectionAttention` (Qwen4: `CpuPle` on its layer, the `CpuHcMixer` mix, the body writes Y, the combine adds Y into every stream).
  - Output head: `CpuOutputHead` with an `ICpuHeadNorm`, `CpuRmsHeadNorm` (output_norm) or `CpuHcHeadNorm` (Qwen4's `output_hc_` mixer, `CpuOutputHead.HyperConnection`).
  - Qwen3's dense `CpuAttnBlock` and `CpuFfnBlock` stay single blocks (they register their weights for the idle prefetch), and so does the dense `CpuFfnBlock` Qwen3.5 uses.
- **Output head.** It runs on the GPU only when every layer does and its type has a kernel, and only for the requested rows (the last token in prefill). The embedding lookup always reads the mmap on the CPU. A tied `output`/`token_embd` keeps one copy.
- **The forward driver.** `Transformer` runs embedding → blocks → head. It checks cancellation per layer. A forward pass that fails or is cancelled submits or discards its recorded work and keeps its completed chunks, so `Session.Tokens` always equals the KV length (`IForwardParticipant`).
- **Assembly.** `Runtime/ModelBuilder` plans and assembles the mixed model: the GPU backend, the CPU backend, the GPU MoE state and the expert store. It asks the model's architecture (`IModelArchitecture`, `Runtime/Architectures/`) for each layer's blocks on the device the plan gives it, and for the embedding and head, so the CPU and GPU builds share one loop and every family gets the planned expert store. `Engine.Load` and `Engine.Plan` (`dllm plan`) go through the same `ModelBuilder.Plan`, so the printed plan is the one loading builds.

## Storage tiers
| Tier | What lives there | How |
|---|---|---|
| VRAM | GPU-layer weights; the KV of GPU layers; routed experts (all resident, or a slot cache) | `GpuArena` chunks (each tensor below 4 GiB, tail padding for 2-byte-aligned blocks); expert pages of fixed slots (1 GiB each) |
| Host RAM | CPU-layer weights; non-expert weights; CPU KV; the host copy of routed experts | the GGUF mmap (OS page cache), or the **host expert arena**: one committed allocation of fixed slots |
| SSD | the GGUF file | page faults on the mmap, or explicit unbuffered reads into the arena |

**Split models.** A model split with llama.cpp's gguf-split (`name-00001-of-00003.gguf`, `split.no` / `split.count` / `split.tensors.count`) opens from any of its shards. `GgufFile` maps every shard, takes the metadata from the first and the union of the tensor tables, and records each tensor's shard (`GgufTensor.Shard`). Everything that reads through `TensorData` pointers (the CPU blocks, GPU uploads, the layer stream) needs nothing else. The unbuffered reader takes one handle per shard: each `FileExtent` names its file, and the read plan merges adjacent extents only within one file. `FileLength` and the inventory's `FileBytes` are the sum of the shards; the SSD calibration and the volume probe use the first shard. `GgufFile.FromHeaders` builds a header-only model from the first bytes of each shard, so the planner can run on a model that is not on disk (the catalog, below).

**The routed experts have three explicit tiers:** VRAM slot cache → host source → SSD. The host source is either the mmap or the arena (`--expert-source auto|mmap|arena`).
- **Mmap.** This is the default while the host experts plus the other host-read weights fit in 75% of free RAM. It costs nothing when the file is already cached.
- **Arena** (`Storage/`).
  - `HostExpertArena` is a slot LRU with pins and reserve/publish. A slot that is still being filled is never handed out.
  - `ExpertFileReader` reads with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`: 4 reads in flight, sector-aligned bounce buffers, extents merged and split at 8 MiB, demand reads before prefetches. If the volume refuses unbuffered I/O, it falls back to buffered reads. Dispose has bounded waits and abandons stuck reads.
  - `ExpertStore` implements the `IExpertWeightProvider` protocol: Acquire, Get, Release, and Hold for background uploads.
  - A RAM budget (`--debug expert-arena=SIZE`, or what `--ram-limit` leaves) selects the arena. Its reads bypass the page cache, so a small budget simulates a small-RAM machine honestly. Without a budget, auto picks the arena when RAM is short, sized at free RAM minus 4 GiB. The experts a VRAM slot cache holds do not count as short: the host then serves only the cache's misses, and the mmap stays warm in the page cache across runs while the arena starts cold every time (Qwen3.5-35B-A3B on 32 GB: prefill 117-152 tok/s instead of 14 from a cold arena).
- **Prefetch** (`--debug ssd-prefetch=auto|on|off`). In decode, layer L runs layer L+1's norm and router on its own residual, which takes about 45 µs on the CPU. It then queues reads for the predicted experts that are not cached, and 88-90% of the predictions are used. On the SATA SSD it is a net loss, because demand reads already saturate the disk. Auto therefore enables it only for an SSD calibrated at 2 GB/s or more random reads with at least 16 MiB of misses per token.

## Planner and calibration
The planner has three inputs and one pure function:
- `ModelInventory` reads GGUF headers only, so no weights are touched. It reads the model's **weight manifest** (below) and records bytes per layer and class (attention, FFN, router and norms, experts, head, embedding, n-gram table), the arena request lists the GPU build will make, each layer's session state and decode kernel count.
- `HardwareInfo.Probe` reads the DXGI budget and usage (after any hog), the adapter's dedicated memory in use by all processes (PDH, through `WindowsMemoryProbe`) and free RAM, and loads the cached calibration.
- `PlacementSolver.Solve(inventory, hardware, PlanOptions)` returns a `PlacementPlan`: GPU layers, head placement, expert mode and slots, host expert source and arena size, KV bytes, estimated tok/s on the GPU and on the CPU, and notes. `dllm plan` prints it.

**Weight manifest and scratch.** The architecture (`IModelArchitecture`) declares what its GPU build takes, so the planner, the support check and the build read one list instead of testing the family:
- `DescribeLayer` returns a `LayerManifest`: the attention and FFN `BlockManifest`s, the session state as a function of the context (KV cache, recurrent state with checkpoints, QSA indexer keys) and the prefill stream's buffer (Qwen3 dense only). A `BlockManifest` is the block's weights in upload order, its dependent decode kernels, and its shape checks. `DescribeHead` and `DescribeGlobals` cover the head and the weights that stay in the mmap (token embedding, n-gram table).
- Each weight is a `WeightSpec`: tensor name(s), role (attention, dense FFN, router, expert, embedding, head, n-gram), form (`Matrix` for the matmul kernels, BF16 widened; packed F32 `Vectors`; `WidenedF32` conv taps; `Experts`, which go to expert slots; `Host`, which stays in the mmap) and its raw arena request. The form fixes the type requirements.
- The bodies and wrappers state their own part (`GpuDeltaNetBody.Manifest`, `GpuHcMixer.Manifest`, `GpuPreNormBlock.Manifest`, ...) next to their constructors, and the architecture composes them the way `CreateAttention` / `CreateFfn` build them. The inventory sums the footprints by role, `ModelManifest.CheckGpu` checks every weight and shape before any upload, the arena simulation uses the request list, and after loading `GpuModel.LoadWarnings` compares the arena's actual allocations with it (and reserved with planned). The head check covers what the head uploads, so Qwen4's `output_hc_` mixer counts.
- Scratch: each part declares its buffers (`ScratchBuffer`: name, bytes as a function of batch and context). `GpuBackend` allocates one `GpuScratchPool` from the union by name (the largest size wins: the gated attention's `[q | gate]` and the DeltaNet's `q|k|v|z` share `qkvz`; the PLE borrows the mixer's buffers). Buffers that grow with the context (the RoPE table, QSA scores) are sized at session creation. The plan's scratch figure is `ScratchBuffer.TotalBytes` of the same list plus 8 MiB (`MiscVramBytes`).

The rules it applies:
- **VRAM budget.** The usable VRAM is the smallest of three bounds (`HardwareInfo.UsableVram`; `VramBoundBy` names the one that applies, and `dllm plan` and the load log print it):
  - the DXGI budget: min(92% of the free budget, free − 512 MiB). Filling the budget makes Windows demote resources to system memory, which is a performance cliff rather than an error;
  - the physically free VRAM: the adapter's dedicated memory minus what all processes use (PDH `GPU Adapter Memory`), minus a margin of max(512 MiB, 5% of the card) (819 MiB on 16 GB). The budget is a per-process cue that does not subtract other processes' memory: a browser and DWM holding 4 GB left a 15.6 GB budget on a card with 12 GB free, and the plan filled it. The margin covers what other programs allocate between two governor checks; strata keeps 15% of the free memory and ds4 8 GiB because they never adapt after load, llama.cpp's `--fit` 1 GiB. UMA adapters skip this bound;
  - a user limit (`HardwareInfo.VramLimit`, for the planned `--vram-limit`; `VramReserve` replaces the margin for `--vram-reserve`). No CLI option sets them yet.

  On an idle machine the budget bound is the smaller one, so plans are unchanged. The arena chunking is simulated (`GpuArena.Simulate`), so chunk tails count. KV is reserved for `Sessions` sessions.
- **Out of video memory while loading** is a size hint, not an error (`ModelBuilder.CreateGpu`): everything built so far is released and the build is planned again one step smaller (`BackOff`): one expert-cache page less (the experts on the CPU below the minimum slots; resident experts become a cache a page smaller), then the MTP draft head off the GPU, then DirectML attention off, then an eighth of the GPU layers. At most 8 retries, each logged as a warning. A KV cache that cannot be allocated when a session is created releases expert-cache pages one at a time and retries (`Transformer.CreateKvCache`).
- **Expert modes for GPU MoE layers:**
  - Resident: every expert in VRAM, no readback.
  - Cache: a slot cache. It leaves min(768 MiB, 1/8 of the budget) free for the dense weights.
  - Cpu: the experts run on the CPU. Also the only mode when the expert kernels do not cover a layer's expert types (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K); forcing `experts=resident|cache` then is an error.

  A thrashing small cache is compared against Cpu experts. `expert-slots=` below the minimum working set is an error. When Cpu experts win for decode, the slots stay reserved for prefill (`PrefillExpertSlots`, with `prefill-miss=upload`): grouped-GEMM prefill batches run the layer in Cache mode with uploaded experts, which beats the CPU experts several times over, while decode never touches the slots. `experts=cpu` gets the same prefill-only slots from the VRAM left after everything else (it fixes decode on the CPU, not prefill); `prefill-miss=cpu` keeps prefill on the CPU too, and `expert-slots=` caps them.
- **Prefill stream** (`--debug prefill-stream=auto|on|off`, default auto). A partial dense offload can reserve VRAM for a `GpuLayerStream`, which runs prefill batches of the CPU layers on the GPU, with their weights streamed over PCIe, the way llama.cpp offloads large batches. Each batch streams only when the cost model says it is faster (see [Prefill of the CPU layers](#prefill-of-the-cpu-layers)).
  - The reservation is the largest of a layer's four parts (attention; ffn_norm + gate; up; down) plus a VRAM KV buffer of the context size. That is 55 MiB for Qwen3-8B at 4K context. Its host side (a write-combined staging ring of 4-16 x 16 MiB and the K/V readback buffer, capped at 256 MiB) is listed in the plan: about 100 MiB for 8B.
  - **When it is reserved (auto).** If it fits next to the layers, always: each batch still picks the faster side, so it cannot lose. If it costs GPU layers, only when a typical turn gains: the prefill time it saves on a 512-token prompt (in batches of the prefill batch, from position 0, with the per-batch decisions) must exceed the decode time lost over 256 generated tokens (the decode estimate with one layer fewer, times 256). On the dev machine at `hog-vram=12G`, 8B: about 7 s saved against 0.7 s lost, so it is reserved; a CPU as fast as the streamed GPU path would keep the layer. `dllm plan` prints the numbers.
  - Layers come first for an explicit `gpu-layers=N`: when it only fits without the stream, the stream is dropped with a note (with `on`, that is an error). A single layer in auto mode also drops it.
  - **UMA adapters** (integrated GPUs, D3D12 architecture UMA): auto skips the stream with a note. Their "VRAM" is system memory, so streaming would copy weights from RAM to RAM through a staging buffer, and the budget is better spent on resident layers. `on` forces it.
  - `on` always reserves (also when it costs layers) and streams every prefill batch of 2 or more tokens; `prefill-stream-min-tokens=n` replaces the per-batch decision by a fixed minimum.
  - A stream that fails to build (out of memory, no streamable layer) logs one warning and is dropped; the GPU layers stay.
  - MoE models skip the stream; the prefill expert slots above play its part.
- **Cost model.** Each decode token costs GPU bytes / VRAM bandwidth, plus kernels × dispatch cost, plus syncs and submits per layer, plus CPU miss bytes / CPU bandwidth and calls, plus background uploads, plus SSD bytes / random SSD bandwidth.
  - Attention reads K and V of every cached position (`PlacementSolver.DecodeAttentionBytes`): `KvDim × 4` bytes per key and full-attention layer, none for DeltaNet layers, and for a Qwen4 QSA layer at most 2051 selected rows plus the pooled indexer keys it scores. GPU layers read them at the VRAM bandwidth (the grouped decode kernel streams them at about the matvec rate: 445 GB/s on Qwen3-8B against 405 calibrated), times the GQA group where the per-head kernel runs; CPU layers at the CPU bandwidth. Plans are estimated with the context half full (`PlanOptions.DecodeKeys`); `dllm plan` also prints the empty and full estimates. Against `dllm dev ctxbench` on the RX 6800: Qwen3-8B 75.0 empty, 67.5 at 4K, 61.3 at 8K, 51.8 at 16K, 39.6 at 32K, measured 75.2, 70.8, 64.8, 53.0, 42.0; the MoE models scatter around their estimate by the expert hit rate of the text (docs/research/long-context.md, 5.6).
  - Kernels per layer come from the manifest (Qwen3: attention 8, dense FFN 5, MoE norm 1; Qwen3.5: 8-10 per DeltaNet or gated attention body plus the pre-norm, 5 for the shared expert; Qwen4: two fused mixers of 2 with their combines folded in (unfused: 5-6 each plus 2 combines), the QSA indexer's 2 in the dense range, PLE 4) plus the routed experts' by mode (`GpuMoeBody.DecodeKernels`: resident 6, cache 7, CPU 3), and the head's (2, or 6 with Qwen4's mixer).
  - The VRAM-cache hit rate is `1 − exp(−5.7 f^0.75)` for a global LRU. With per-layer partitions it is capped at slots / (layers × k).
  - The host hit rate uses a curve fitted to arena runs: miss rate `exp(−6.2 f^1.15)`, normalized so that f = 1 gives a hit rate of exactly 1.
  - `Auto` uses the GPU only when the estimate beats the CPU estimate.
- **MTP draft head** (`PlanOptions.Mtp`, set when the build loads one: `--speculative on`, or auto where the family speculates). `PlanMtp` puts it on the GPU (`PlacementPlan.MtpBytes`, `dllm plan` prints it) when every layer and the head are there, the kernels cover it (`ModelManifest.Mtp`, an `MtpManifest`: the layer's blocks from `DescribeLayer(n_layer)`, the head's own weights from `GpuMtpHead.Manifest`, the resident experts) and its VRAM fits: the weights' arena growth (simulated after the head's requests, which the build makes in the same order), 256 resident experts, its KV for every session and its buffers (`ModelInventory.MtpBytes`; Qwen4-35B-A3B at 4K: 521 MiB). It is paid out of the expert cache (Qwen4-35B-A3B on 16 GB: 3426 → 3250 slots, est. hit rate 92% → 91%) as long as the expert mode stays and the estimated decode speed drops by at most `MtpCacheTolerance` (5%): the CPU head costs a step about 5 ms, the GPU one about 1.4. Otherwise the head runs on the CPU, and the plan says why (`MtpNote`).
- **DirectML attention.** Its temporary and mask are reserved like scratch, see the rule under [DirectML prefill attention](#directml-prefill-attention).
- **Calibration** (`dllm calibrate`, about 3 s). It measures VRAM matvec bandwidth, CPU Q4_K dot bandwidth, upload and copy bandwidth, round trip, submit, dispatch, the cost of a CPU expert call, and the prefill rates of the stream decision: CPU batched matmul (64 tokens, 460 GFLOP/s on the dev machine) and GPU GEMM (256 tokens, 8.9 TFLOP/s). An older cache without the prefill rates uses conservative defaults (0.6 TFLOP/s CPU, 5 TFLOP/s GPU) with a 2x margin.
  - The result is cached in `%LOCALAPPDATA%\DirectLLM\calibration`, keyed by adapter, driver, CPU and threads. A CPU-only plan or load (no device) uses the most recent calibration of the same CPU and threads, whatever its adapter, so `dllm calibrate` on a machine with a GPU also calibrates `--device cpu` and `gpu-layers=0`. `run`, `serve` and `plan` measure on first use when there is no entry.
  - `dllm calibrate -m model` also measures unbuffered sequential and random reads on the model's volume, cached per volume GUID.
  - Without a cache the fitted constants (`CostModel.Default`) apply, and `dllm plan` says which one it used. Estimates vs measured are listed under [Performance](#performance-measured).

## GPU
### Device and submission
- **`GpuDevice`.** It manages:
  - one always-open command list, with automatic transitions and UAV barriers tracked per command-list epoch;
  - 8 frames in flight (`gpu-frames`); allocator waits spin 500 µs before blocking;
  - fence-deferred release of resources;
  - range-checked `GpuBufferRange` bindings;
  - timestamp regions (`--debug profile=all`);
  - `HoldVideoMemory` (the hog), and device-loss detection (`DeviceRemovedException`, `SimulateDeviceLoss` for tests).

  It is not thread-safe. The engine gate serializes its use.
- **Bindings.** Every kernel uses one root signature: `cbuffer Constants : register(b0)` (at most 16 dwords), `ByteAddressBuffer` t0..t5 and `RWByteAddressBuffer` u0..u3 as root descriptors. Root descriptors have no hardware bounds checks, so C# validates every offset and count. Binding counts are parsed from the DXC-preprocessed source.
- **Shaders.** Kernels are compiled at runtime with Vortice.Dxc (SM 6.x) and cached on disk by source hash, defines and compiler version. Kernel lookup is a struct-keyed cache, so a dispatch allocates nothing.
- **`GpuBackend`.** It submits per layer for batches of 16 or more tokens (`LayerSubmitMinTokens`), and every 4 layers in decode (`gpu-layers-per-submit`), which keeps each submission short for TDR and desktop smoothness. The CPU waits only for logits, at a GPU→CPU boundary, or for MoE routing. Decode logits are fetched with `WaitSpin`, which polls the fence for up to 3 ms before blocking.
- **Numerics.**
  - Activations are fp32 on the GPU, while the CPU path quantizes them to Q8 like llama.cpp. GPU and CPU are therefore close but not bit-identical, and parity is judged against llama.cpp.
  - RoPE cos/sin come from the CPU.
  - fp16 stores use round-to-nearest-even, because `f32tof16` truncates on RDNA2.
  - Q is rounded to fp16 for batches under 64 tokens (`AttentionNumerics.RoundQueryBelow`), like llama.cpp's CPU flash attention.
- **Attention.** Split-K kernels (flash-decoding: chunks of keys, online softmax) plus a combine kernel, for decode and causal prefill alike. `attn_group.hlsl` takes one thread group per (KV head, chunk, token), so each K/V row is read once for the 4 or 8 query heads of its GQA group (head dim 128 or 256: every Qwen3 model from 8B, Qwen3.5, Qwen4); other shapes (Qwen3-0.6B's 2 heads per KV head, head dim 64) use `attn.hlsl`, one group per query head. Decode chunks are cut so a token has about 256 groups in flight, from one 32-key tile per chunk up to 512 keys per chunk. A causal batch is sliced so each pass stays under `AttentionWorkBudget` query-key pairs (2^25 by default, about 20 ms), with a submit between passes. Long prefill batches go through DirectML when the plan reserves it (next section).

### Blocks: bodies and wrappers
A Qwen3.5 or Qwen4 GPU block is a body inside a wrapper. The body is the layer's math; the wrapper is the residual handling, so both families run the same bodies.
- **Body** (`IGpuBody`, `Gpu/GpuBody.cs`). `Record(input, n, ctx, output, accumulate)` reads `input` [n x n_embd] and writes `output.Range`, or adds into it. `Begin` and `End` open and commit the session state around the wrapper's work: a recurrent body checks its position and advances or checkpoints, attention checks for context overflow. A body touches neither `Hidden` (except the MoE body's one-token readback for the decode lookahead, see [MoE expert cache](#moe-expert-cache)) nor the wrapper's scratch, and leaves `EnsureOnGpu`, `MarkOnDevice` and the layer submit to the wrapper. Token mixers also create their session state (`IGpuAttentionBody.CreateKvLayer`).
  - `GpuDeltaNetBody`: Gated DeltaNet; `sigmoidGate` picks Qwen4's output gate, and a wrapper part can reserve extra state after it (Qwen4's n-gram history).
  - `GpuGatedAttention`: gated full attention (Qwen3.5 and Qwen4). Its optional key selector is `GpuQsaIndexer`, Qwen4's QSA: same projections and gate, indexer keys stored next to K/V, and past the dense range the sparse attention over each token's selection.
  - `GpuMoeBody`: router, top-k and the routed experts in any expert mode. `GpuSharedExpertBody` adds the gated shared expert around it: added after the routed experts into an accumulated output, written before them into a written one.
- **Wrappers.**
  - `GpuPreNormBlock` / `GpuPreNormAttention` (Qwen3 MoE, Qwen3.5): `RmsNorm(Hidden)` into `Norm`, then the body accumulates into `Hidden`. One norm per block: Qwen3.5's shared expert and routed experts share it.
  - `GpuHyperConnectionBlock` / `GpuHyperConnectionAttention` (Qwen4): `GpuPle` on its layer, the `GpuHcMixer` mix into `Norm`, the body writes `Y`, and the combine adds Y into every stream.
  - FFN and MoE wrappers end the layer (`EndLayer`).
- **Fusion seam.** A fused mixer is another wrapper over the same bodies. The body's output is a `GpuBodyOutput` the wrapper creates once. The MoE body's last kernel, the weighted expert combine, goes through `GpuBodyOutput.AddExperts`, so a wrapper can fold its hyper-connection combine into it (ds4's `moe_reduce`) without changing the body.
- **Output head.** `GpuOutputHead` is the one head. An `IGpuHeadNorm` normalizes the requested rows: `GpuRmsHeadNorm` (output_norm) or `GpuHcHeadNorm` (Qwen4's `output_hc_` mixer, `GpuOutputHead.HyperConnection`). Then come the projection and the readback, in passes of `GpuOutputHead.RowsPerPass` rows.
- Qwen3's dense `GpuAttnBlock` and `GpuFfnBlock` stay single blocks. The prefill stream records them with streamed weights.

### DirectML prefill attention
`DmlAttention` runs causal GQA prefill attention through DirectML MultiheadAttention1 (feature level 6.3) over the fp16 KV cache, as one graph per shape: Cast(fp32 Q → fp16) → MHA1 with a Boolean causal mask (written by `attn_mask.hlsl`) → Cast(fp16 → fp32). Our split-K kernel runs at about 0.8 TFLOPS in long prefill; DML at about 2 TFLOPS even though it computes the whole masked rectangle.
- **Selection** (`GpuKernels.TryDmlAttention`). A batch goes through DML when it has at least 64 queries and its last query sees at least `DmlAttentionMinKeys` keys (1536). Decode, short prompts and the tail of a chunked prompt stay on the own kernel. Below 64 rows DML loses at every key count; 64-row passes only win from about 3K keys.
- **Shapes.** Compiling a shape is about a millisecond; its initializer is recorded into the open list ahead of the first pass (no wait). An 8K prompt spends about 150 ms in total on its shapes. Shapes are bucketed and cached:
  - query rows: the power of two covering the batch, from 128 (64 at 3K+ keys) up to the row cap (256). A larger batch runs as several passes, the last one overlapping the previous; a smaller one is padded into the spare rows of the Q and output buffers. Rows are independent, so overlapped or padded rows are harmless.
  - keys: rounded up to multiples of 512 (1024 past 8K, 2048 past 16K), at least 2048, at most the KV capacity. 2048 is the smallest bucket because 1024-1792 keys hit slow per-shape algorithms (128 rows: 3.6-6.3 ms at 1024-1792 keys against 3.45 ms at 2048). Padded keys are masked, but MHA1 still multiplies them: a masked score becomes the finite filter value (-10000), so NaN or Inf in a padded K or V row poisons every output row and a huge K overflows. The slots past the batch hold no valid position but may hold stale entries of an older, longer conversation (after a truncate or reset), so `TryDmlAttention` zeroes the padded slots `[pos0 + n, bucket)` of K and V (`zero.hlsl`, at most 2047 rows a layer) before the passes; then they contribute nothing.

  An 8K prompt in 256-token chunks builds 13 shapes. At most 48 shapes are kept: least recently used ones are released, except the shapes of the batch being recorded (pinned from `Prepare` on, so a batch needing more shapes than the cache keeps still records every pass).
- **Resources.** One execution temporary is shared by all shapes. With a plan it and the largest mask are allocated when the model is built, so the VRAM budget check of a new session's KV cache sees them, and a shape that would not fit them runs on the own kernel; if they cannot be allocated, DML attention is off with a warning. Without a plan (tests, benchmarks) they grow on demand, with a flush first and every shape rebound. Each shape has one binding set per distinct binding (layer x session x query offset; `DmlAttention.QueryOffsetsPerShape` sizes the sets from the passes of the largest batch that share a key bucket): DML writes descriptors on the CPU at bind time and the GPU reads them at execution, so a set is never rebound while work using it may be in flight; when the sets run out (or the mask is replaced) the device flushes first.
- **VRAM rule** (`PlacementSolver`, `--debug dml-attention=auto|on|off`):
  - The reservation is the temporary of the largest pass (row cap x the context) plus its mask. When planning on a device, `HardwareInfo.WithDmlAttention` compiles those shapes and uses the sizes DirectML reports; otherwise `DmlAttention.EstimateTemporaryBytes` (fitted, 3-8% above the reported sizes). For Qwen3-8B at 8K context with 256 rows: 300 MiB + 8 MiB of mask.
  - `auto` (default): weights come first. The reservation is taken only from VRAM the plan leaves over: it must not cost a GPU layer, the output head or resident experts, and may cost an expert cache at most 2% of its estimated decode speed. Otherwise the row cap steps down (256 → 128 → 64, each about half the temporary and 15-20% slower per row), and if nothing fits DML attention is off. A partial offload (`gpu-layers=N` or a model that doesn't fit) therefore normally runs without it.
  - `on`: the reservation counts like weights and may cost layers; an explicit `gpu-layers=N` that only fits without it is an error that says so.
  - `off`, an unsupported device (no DirectML, feature level below 6.3, a probe graph that fails), or a context below the threshold: no reservation.
  - At run time a shape whose reported temporary exceeds the reservation runs on the own kernel, so DML never allocates more than planned.
  - `dllm plan` prints the reservation in the VRAM line and a "Prefill attention" line with the reason when it is off.
- **Failure.** A DirectML error (operator creation, compile, initialization, descriptor exhaustion; `DmlAttentionException`) logs one warning and disables the instance; that batch and all later ones run on the own kernel. Device loss, running out of video memory and failures outside DirectML (a submit, the own mask or zero dispatches) propagate as usual, and recovery builds a new `DmlAttention` with the new device (`DeviceLossTests`).
- **Scope.** Only GPU attention layers use it (partial offload: the GPU prefix; MoE models too, since attention is dense). The KV cache must be on the GPU.
- **Numerics.** Q and the output are fp16 inside DML (about 1e-3 relative against the own kernel). Parity with llama.cpp is unchanged (dml-evaluation.md).

### Kernel table
| Shader | Purpose | Types / variants |
|---|---|---|
| `matvec_main.hlsl` + `matvec_<type>.hlsl`, `mv_<type>.hlsl` | Decode matvec `y = W x`, optionally `y += W x` (fused residual). Each thread issues all its rows' loads up front, reads unaligned data branch-free, and reduces in two stages through groupshared memory. Shapes per type and n_in are in `GpuKernels.MatVecShape`. `MC`: up to 4 rows of X, column-interleaved groups, each row computed exactly as alone (speculative verify batches). | F32, F16, Q8_0 (GGUF 34-byte blocks), Q4_K, Q6_K (GGUF 210-byte blocks; no repack needed) |
| `gemm.hlsl` + `gemm_body.hlsl` | Prefill GEMM with fused dequant: BM×BN tiles of 256 threads, K step 32, fp32 accumulate, optional accumulate into Y. `SPLITK` splits n_in over the z groups and stores partials. `GpuKernels.ChooseGemmTile` picks the tile and split by shape (see below) | F32, F16, Q8_0, Q4_K, Q5_K, Q6_K; BM 16-128, BN 64/128 |
| `gemm_reduce.hlsl` | Split-K reduction: sums the partials in a fixed order (bitwise reproducible), optionally into Y | fp32 |
| `rmsnorm.hlsl` | RMSNorm of rows; `GROUPS` cycles the weight over row groups (Qwen4's per-stream norm) | fp32 |
| `qk_norm_rope.hlsl` | Qwen3 attention prologue: per-head q/k RMSNorm, NEOX RoPE, Q rounding, K/V stored as fp16 into the cache | head dim HD |
| `attn.hlsl`, `attn_combine.hlsl` | Causal GQA over the fp16 KV cache, one group per (query head, key chunk, token), then merged; the shapes `attn_group.hlsl` does not cover | head dim HD |
| `attn_group.hlsl` | Causal GQA, one group per (KV head, key chunk, token): each K/V row is read once for the GQA group's 4 or 8 heads, staged as fp16 in groupshared memory; scores with the query dims in registers, P·V with one conversion per value for 4 heads. `SPARSE`: over each token's selected cells (Qwen4 QSA) | head dim 128 / 256 |
| `silu_mul.hlsl` | `G = silu(G) * U` (dense FFN) | fp32 |
| `moe_topk.hlsl` | Router softmax + top-k + renormalize, one token per group; sets a status word on non-finite logits | fp32 |
| `moe_map.hlsl` | Routed ids → cache slots through the GPU-resident slot map (decode records expert kernels before the host sees the routing) | uint |
| `matvec_expert.hlsl` | One matvec per (token, expert) pair, all pairs in one dispatch, slot table SRV, paged slots | Q8_0, Q4_0, Q4_K, Q5_K, Q6_K |
| `gemm_expert.hlsl` | Grouped expert GEMM for prefill over a {slot, start, count} tile table | Q8_0, Q4_0, Q4_K, Q5_K, Q6_K |
| `moe_swiglu.hlsl` | SwiGLU over fused [gate\|up] expert outputs (`SPLIT` when gate and up have different types) | fp32 |
| `moe_combine.hlsl` | Weighted sum of the expert outputs + residual (+ the CPU-computed experts) | fp32 |
| `hc_lo.hlsl`, `hc_mix.hlsl`, `hc_combine.hlsl` | Qwen4 hyper-connection mixer: lo = silu(down / hc); mixed = mean_s(xn_s · sigmoid(gate_s)); R_s += y · 2 sigmoid(inject_s / hc) | fp32 |
| `hc_pre.hlsl`, `hc_mixf.hlsl` (`hc_w32.hlsl`) | Qwen4 fused mixer for decode (up to 4 tokens): per-stream RMSNorm and the merged down+inject matvec in one pass (D = Σ_s scale_s · W_s · (γ_s R_s)), then lo, the up matvec and the mix; `PENDING` applies the previous block's combine first and stores the combined residual | F32 / Q8_0 |
| `moe_combine.hlsl` `HC` | Expert combine fused with Qwen4's hyper-connection combine: R_s += (Y + Σ w · D) · 2 sigmoid(inject_s / hc) | fp32 |
| `qsa_store.hlsl`, `qsa_pool.hlsl`, `qsa_query.hlsl`, `qsa_score.hlsl`, `qsa_select.hlsl` | Qwen4 QSA indexer: raw keys to fp16, pooled keys (mean of `ratio`, k_norm, RoPE), queries (q_norm, RoPE), pool scores sum_h relu(q_h · k) / sqrt(d), per-token top-k by radix select (ties keep the lower pool) expanded to cells | fp32 / fp16 cache |
| `attn.hlsl` `SPARSE` | Attention over each token's selected cells (SEL / CNT) instead of [0, pos], per query head (shapes `attn_group.hlsl` does not cover) | head dim HD |
| `ple_gate.hlsl`, `ple_conv.hlsl` | Qwen4 n-gram embedding: per-stream key/query norms and sigmoid gate; normed dilated causal conv with history, added to the residual | fp32 |
| `common.hlsl`, `wload.hlsl`, `wload_b.hlsl`, `expert_pages.hlsl` | Shared helpers: binding layout, unaligned loads, weight loads from one buffer / a parameter buffer / slot pages | - |

Prefill GEMM tiles: 128×128 does the most work per K step, so it is used while it still gives half a group per CU (D3D12 and DXGI do not report the count: `GpuKernels.ComputeUnitsOf` reads it from a table of known adapters by name, else 60; `gpu-compute-units` overrides it); smaller tiles below that. Each group walks K serially, so with few groups per CU the GPU waits on memory. Split-K raises the group count to about 16 per CU, in at most 64 parts of at least 256 elements of K, within the attention partial buffer the backend lends as scratch. On Qwen3 shapes at M = 16-256 this is 1.3-7x faster than the old fixed 64×128 tile (k/v and o/down gain most), and 5-15% at M = 512-2048. `GpuBench gemmtune` sweeps tiles and splits per shape.

`tools/GpuSpike/Shaders/gemm_q4_k.hlsl` is the spike's GEMM and is not used by the engine. Codegen is fragile: merely declaring the `wload_b.hlsl` helpers inside the GEMM kernels made them about 20% slower, so the helpers have their own include.

### Prefill of the CPU layers
In a partial offload the CPU layers dominate prefill: a Qwen3-8B layer costs about 1 ms per token on the CPU. `GpuLayerStream` runs them on the GPU instead, through `StreamedAttnBlock` / `StreamedFfnBlock`, which wrap the CPU blocks and fall back to them for decode, for the batches the cost model gives to the CPU, and for batches that would end past the stream's KV buffer.
- **Decision per batch** (`StreamCostModel`, built by the planner, so `dllm plan` shows the runtime's decisions). Per layer, streamed: (layer weights + KV prefix [0, pos0)) / calibrated upload rate (the whole staging path: parallel memcpy into write-combined memory, then the GPU copy) + a submit per chunk + FLOPs / GPU GEMM rate. On the CPU: layer weights / CPU read bandwidth (each batch reads them from RAM once; this dominates small batches) + FLOPs / CPU prefill rate. FLOPs are the layer's matmuls plus attention over pos0 + n/2 keys. The batch streams when streamed × margin < CPU (margin 1.2 calibrated, 2 with default rates). The KV prefix is 4 KiB per position and layer for 8B, so at 32K positions it adds about 128 MiB per layer to the streamed side. On the dev machine, 8B streams batches of 12+ tokens at position 0 and at 2048 (measured at 16 tokens: streamed 39-43 tok/s, CPU 16-30 tok/s).
- **Weights.** Each layer streams in four parts, each copied into one VRAM buffer right before the kernels that read it. The copies and the kernels serialize on the one queue anyway, so the buffer only needs the largest part. The CPU fills a ring of write-combined staging buffers from the mmap with a parallel memcpy, while the GPU copies and computes the previous part. The next layer's attention part and KV prefix are staged while this layer's FFN runs.
- **KV.** The cache stays in host memory, where decode reads it. A streamed layer copies its KV prefix [0, pos0) into a VRAM KV buffer and runs the GPU blocks' kernels (`GpuAttnBlock.Record`, `GpuFfnBlock.Record`; DirectML attention applies to them like to GPU layers). The new K/V rows go to a readback buffer, and `CompleteChunk` writes them into the host cache before the chunk's KV is committed. The readback buffer is capped at 256 MiB; a batch that streams more layers than it holds writes the rows so far into the host caches mid-batch (one wait) and reuses it. Rows past the committed length are not read before they are rewritten, so an abort stays consistent.
- **Cost.** About 110 MiB of PCIe copies per Qwen3-8B layer and batch, against about 1 ms per token on the CPU, so a 256-token batch is several times faster. The reservation can cost one GPU layer, about 5% of decode, which the reservation rule above weighs.

### MoE expert cache
The pieces are shared by both devices:
- `MoeRouting` does softmax top-k with renormalized weights, and rejects non-finite logits with `NonFiniteRouterLogitsException`.
- `MoePlan` groups the selected pairs per expert, so each expert is read once per batch.
- `IExpertWeightProvider` hands out expert weights, from the mmap or from the arena.

**GPU MoE body** (`GpuMoeBody` under the FFN norm or Qwen4's mixer, state shared by all layers in `GpuMoeShared`):
- **Layout.** The router matvec and `moe_topk` run on the GPU. An expert slot is laid out `[gate|up|down]`. When gate and up have the same type they form one fused matrix, so one kernel computes both. Slots live in up to 16 page buffers of 1 GiB (`ExpertSlotLayout`, `GpuExpertCache`), bound at t0..t15. Windows places each buffer whole: with other processes holding VRAM, buffers of 1.5 GiB and more went to system memory past about 8 GiB on the 16 GB card while 1 GiB buffers filled it, so 4 GiB pages left a third of the 30B cache in system memory (31 instead of 68-70 tok/s).
- **Resident mode.** The expert kernels read the routed ids directly, with no host sync.
- **Cache mode:**
  - **Decode.** `moe_map` turns ids into slots through a GPU-resident slot map kept in step with the LRU. The expert kernels are recorded and submitted before the host has seen the routing. The route readback overlaps them, and only CPU-computed misses wait for it.
  - **Misses in decode** (`decode-miss=cpu`, the default). Misses are computed on the CPU while the GPU computes the hits. At most one background upload per layer (`ExpertUploader.TryBeginAsync`) lets the cache adapt.
  - **Misses in prefill** (`prefill-miss=upload`, the default). Misses are uploaded through a ring of 8 write-combined staging buffers filled by parallel memcpy, because the GPU GEMM beats the CPU even when every expert has to be uploaded. When a layer has more misses than free slots it runs in passes.
- **LRU** (`ExpertSlotLru`).
  - O(1) with a free stack. Hits are pinned before misses evict.
  - Prefill inserts are demoted to the LRU end after their batch, so a cyclic sweep doesn't flush the cache. This is off with the arena.
  - When the cache holds fewer than two tokens' worth of experts, the LRU is partitioned per layer (`expert-lru=layer|global` forces either choice).
- **Robustness.** Discarded work (`GpuDevice.Abandon` → `WorkDiscarded`) resets the LRU and marks the slot map stale. Mapped decode checks the GPU table against the LRU and resets on a mismatch.
- **Decode lookahead.** While layer L+1's GPU work runs, the CPU predicts its experts from the residual layer L read back, so a CPU miss is cheaper. Two users: `ExpertWarmer` (experts from the mmap: idle workers pull the predicted experts' rows into the CPU caches) and `ExpertStore.Lookahead` (the arena: the predicted experts are read from the SSD in the background). Both apply the layer's router to a predicted router input and rank the experts; only the ranking is used, and a wrong guess costs idle bandwidth.
  - **Router-input seam** (`IRouterInput`, `Cpu/RouterInput.cs`, from `IModelArchitecture.CreateRouterInput`). `Predict(layer, residual, x)` turns one token's residual (`Width` floats) into the layer's approximate router input. `AddsBlockOutput` says whether a block output the host computed can be added to the residual (pre-norm only). `GpuMoeShared.RouterInput` sizes the residual readback (`MoeReadbackLayout`), and the store gets the same instance.
  - Qwen3 / Qwen3.5: `FfnNormRouterInput`, the layer's FFN norm of the residual (the pre-norm FFN's own input).
  - Qwen4: `HcStreamMeanRouterInput`, the per-stream RMSNorm with the FFN mixer's gamma, summed over the 4 streams, without the mixer's gate. The readback is the whole residual [hc x n_embd]. On Qwen4-35B-A3B decode (320 tokens, 12.4K layer samples), the next layer's true top-8 was covered by each predictor's top-8 / 10 / 12 / 16 as follows: stream mean 66 / 72 / 77 / 82%; the current layer's mixed FFN input (ds4's lookahead) 59 / 65 / 69 / 75%; stream 0 alone 37%; the full FFN mixer (with the gate) 75 / 82 / 86 / 91%. The full mixer reads 4.3 MB of low-rank projections per layer, which cost more CPU time than the better guesses saved: 24.4 tok/s against 25.8 with `experts=cpu`. For comparison, the FFN-norm predictor covers 88% on Qwen3-30B and 79% on Qwen3.5-35B.
- **Stats.** `ExpertStats` counts hits, misses, uploads, CPU experts, arena hits and misses, SSD bytes, and prefetches issued and used. `dllm run` prints them for prefill and decode.
- **Droppable pages.** `GpuExpertCache.DropPage` releases one page between steps: its slots are retired in the LRU (`ExpertSlotLru.Retire`; `Allocate` never hands them out again), every expert they held is set to Skip in the GPU slot map in stream order, the page's binding points at a 256-byte placeholder no slot table refers to, and the buffer is released after the GPU work recorded so far. Slot numbers of the other pages do not move, and the per-layer partitions lose slots unevenly (a layer with none left computes on the CPU). The memory governor uses it.

### Memory governor
Windows does not fail an allocation when other processes take VRAM: it places or moves whole buffers into system memory, and the only symptom is speed (a browser and DWM took Qwen3-30B decode from 75 to 14 tok/s). The governor (`Runtime/Memory`, design in `docs/research/adaptive-memory.md`) measures that and shrinks the expert cache instead.
- **Signals** (`WindowsMemoryProbe`, one `MemorySnapshot`): DXGI local and non-local budget and usage of our process; PDH `GPU Adapter Memory` (dedicated and shared usage of all processes) and `GPU Process Memory` of our process, collected by a background timer once a second (0.4 ms per collect); `D3DKMTQueryStatistics` (process segment group: budget, usage, demoted bytes by priority class), undocumented, so its layout (Windows SDK 10.0.28000 header) is used only after a runtime check that its local budget and usage match DXGI's, from a zeroed buffer larger than the struct so a wrong layout cannot write past it (`kmt=off` turns it off); RAM free, commit headroom and our working set. Sampling is microseconds and safe from any thread.
- **Measured on the RX 6800** (8 x 1 GiB buffers, then a second process taking 10 GiB): D3DKMT's demoted bytes rose by exactly the demoted page at the next sample; PDH's shared usage of our process one second later; the DXGI budget fell below our usage; DXGI's **non-local usage did not move** (a demoted buffer stays charged to the local group). When the other process exited, the demoted page came back to VRAM by itself.
- **Read probe** (`ResidencyProbe`, `probe_read.hlsl`): one dispatch per page reads two 16 MiB windows (start and end) inside a timestamp region, three rounds in three submissions, median kept, windows moving each round so the 128 MiB Infinity Cache cannot serve a repeat. VRAM pages read at 300-500 GB/s, a demoted page at 13 GB/s; below `min(60 GB/s, VRAM bandwidth / 4)` a page counts as demoted. 12 pages take about 6 ms.
- **When** (`MemoryGovernor.OnStepBoundary`, called by `Session.BeginForward` under the gate, where no MoE batch is open): a timestamp compare per step; once a second a sample; a probe when `MemoryPolicy.Decide` sees D3DKMT's demoted bytes rise by 64 MiB, our PDH shared usage by 256 MiB, DXGI usage cross over the budget, or physically free VRAM fall under 512 MiB (each against the best state since the last probe), and every 30 s regardless. After load, every page is probed once (pages placed in system memory are dropped before the first token).
- **What**: the pages read below the threshold are dropped at once (`GpuExpertCacheMemory.DropDemoted`); below `PlacementSolver.MinSlots` live slots the rest goes too. Their experts take the existing CPU-miss path (decode) or are uploaded into the remaining pages (prefill), which beats a GPU reading them over PCIe. When D3DKMT reports exactly 0 demoted, slow reads are noise and nothing is dropped. KV, recurrent state and dense weights are never touched, and the cache does not grow back yet (phase 5 of the design). Each action is one `memory:` line on the log; `memory-governor=off` turns the actions off (reporting stays).
- **Reporting** (`MemoryStatus`, `Engine.MemoryStatus`, read without the gate): `dllm run --verbose` prints it after loading and after a one-shot reply, `/stats` in the chat, `/health` returns it as `memory`.
- **Pressure test** (Qwen3-30B, two 400-token chat turns, a second process holding 8 GiB from 3 s into the first turn): with the governor, it dropped 7 of 12 pages in four steps (Windows moved the other process's buffers into the freed VRAM and demoted the next of ours) and the second turn decoded at 54 tok/s, the speed of a 5-page cache planned that way (53); without it, 4 GiB of the cache stayed in system memory and decode ran at 20-23 tok/s. Idle: 66 and 77 tok/s.

## Runtime
- **`Engine`.** It owns the GGUF mmap, the tokenizer, the forward driver and the device state.
  - `Engine.Load(path, EngineOptions)` builds the model. `Engine.Plan` plans without loading. `Engine.CreateSession()` creates a session with its own KV cache.
  - **The gate.** Every forward pass and KV allocation takes `Engine.Gate`, a FIFO ticket gate (`EngineGate`). It is reentrant per thread, and `EnterAsync` lets streaming wait without holding a thread. Sessions on different threads therefore interleave but never overlap.
  - **Device loss.** On `DeviceRemovedException` the engine marks the device lost and bumps its generation. Sessions drop their KV and history. Before the next forward, `RecoverDevice` rebuilds the device and re-uploads the weights, or falls back to the CPU.
  - **Dispose.** `Dispose` cancels running forwards and waits for the gate.
- **`EngineOptions`.** Goals and limits: the context (`ContextSize`: auto, max or a count), the device and adapter, `VramLimit`, `RamLimit`, threads, sessions, speculation and logging. The mechanisms are in an embedded `TuningOptions` record, one property per debug key (GPU layers, hog, expert mode and slots, miss policies, expert source and arena, prefetch, DirectML attention, the prefill stream and batch, GPU submission, profiling, the governor); its defaults leave every choice to the planner. `ModelBuilder.Options` (internal) is the resolved form: the context and the prefill batch the plan chose, fixed after the first build so a device rebuild keeps them.
- **`Session`.**
  - **Prefix reuse.** `Sync(tokens)` keeps the longest common prefix of the cached tokens and the new prompt (ds4 `session_sync`).
  - **Generation.** Prefill runs in batch-size chunks, then decode. `Generate` / `GenerateAsync` / `ChatAsync` stream `TokenPiece`s with incremental UTF-8 detokenization and `<think>` marking. `GenerationOptions.RenderTokens` renders chosen control tokens as text (the server renders the template tags, which Qwen4's vocabulary makes control tokens, so its parsers see them). Generation stops on EOG tokens, stop strings, the token limit or a full context (finish reason `length`; `ContextOverflowException` when the prompt alone does not fit).
- **`Sampler`.** It uses llama.cpp's order: repeat/frequency/presence penalties, top-k, top-p, min-p, temperature, then a seeded draw (greedy at temperature 0). The architecture's `DefaultSampling` picks the defaults from the model cards: Qwen3 thinking 0.6 / top-p 0.95 / top-k 20 / min-p 0, non-thinking 0.7 / 0.8 / 20; Qwen3.5 (general tasks) 1.0 / 0.95 / 20 and 0.7 / 0.8 / 20, both with presence penalty 1.5; Qwen4 thinking 1.0 / 0.95 / 20 / min-p 0, non-thinking 0.7 / 0.8 / 20 with presence penalty 1.5. Flags and request fields override them field by field.
- **Tokenizer.** It is a GPT-2 byte-level BPE with Qwen2 pre-tokenization (llama.cpp's Unicode tables) and a priority-queue merge, with special tokens split first.
- **Chat templates** (`Tokenizer/ChatTemplate.cs`). `ChatTemplate` renders the three Qwen GGUF templates in C# (no Jinja engine) and checks the GGUF template with `LooksLikeChatMl`; the architecture picks the flavour (`IModelArchitecture.ChatTemplate`).
  - `ChatTemplateOptions`: kind, generation prompt, thinking, Qwen4 reasoning effort and preserve_thinking, and the tool definitions (`JsonNode`s as the request gives them). `ChatMessage` carries `ReasoningContent`, `ToolCalls` (`ToolCall`: name, arguments as JSON text, id) and `ToolCallId`.
  - Tools and calls render as each template does: JSON lines in the system turn (`PyJson`: Python's `json.dumps(ensure_ascii=False)`, the `tojson` of transformers and llama.cpp); Qwen3 calls as `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`, Qwen3.5 and Qwen4 calls as Qwen3-Coder XML (`<function=f>`, `<parameter=k>`; Qwen3.5 prints non-JSON values with Python's `str`, so `True` / `None`, Qwen4 with `tojson`).
  - `RenderSegments` returns text and tags (`ChatSegment`): only the template's own `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>` (and closers) are tags, and `ChatTemplate.Tokenize` encodes them as special tokens and everything else without parsing control tokens. Message data therefore cannot inject control tokens, and Qwen4's think and tool-call tags, which are control tokens in its vocabulary, are encoded as such (ds4 encodes per field the same way).
  - Golden renders: `tests/DirectLLM.Tests/Data/templates/*.jinja` are the GGUFs' templates (Qwen3-0.6B, Qwen3.5-35B-A3B, Qwen4-35B-A3B); `Data/gen_chat_templates.py` renders them with jinja2 as transformers does into `chat_templates.json`, which `ChatTemplateGoldenTests` compares against.
- **`LogitsParity`.** It reads llama-perplexity KL base files and compares teacher-forced log-probs (max/mean error, top-1 agreement, KL). `dllm dev parity` and the parity tests use it.

## Qwen3.5 hybrid models
`qwen35` and `qwen35moe` (issue #1; research, the GPU design and phase 2 results in [`research/qwen35.md`](research/qwen35.md)):
- **Layers.** `ModelConfig.Linear` (`LinearAttentionConfig`) holds the DeltaNet hyperparameters and which layers are recurrent, for the trunk and the MTP layer after it. On the CPU (`Cpu/Qwen35Blocks.cs`) a layer's attention block is the attn_norm pre-norm wrapper around a body: `CpuDeltaNetBody` for a DeltaNet layer (projection, causal conv1d + SiLU, L2-normed q/k, the gated delta rule per value head, gated RMSNorm, out projection; kernels in `Cpu/DeltaNet.cs`), `CpuGatedAttention` for a full-attention layer (sigmoid output gate, partial NEOX RoPE over 64 of 256 dims, which is what interleaved M-RoPE reduces to for text). The FFN is `CpuFfnBlock` with `post_attention_norm`.
- **Token log.** `KvCache` owns the session's token ids (`Tokens`, `History(pos)`): the forward pass stages a batch's ids at the cache end (`Stage`) and `Advance` commits them, so the log always matches the cache length, including after a rewind or a failed pass. `Session.Tokens` is a view of it. Parts that need earlier ids read the log instead of keeping their own copy in the state (Qwen4's n-gram hashes).
- **Recurrent state.** The DeltaNet block's `CreateKvLayer` returns a `DeltaNetStateLayer` (conv history + delta state, fp32), so the session's `KvCache` carries it like KV. It cannot drop tokens: it returns to 0, its position or one of its checkpoints (up to 4, taken after every prompt batch whatever its size, never after a decode step: `BlockContext.Decode`). `IKvLayer.RestorableLength` lets `KvCache.Truncate` settle on a length every layer can restore, `Session.Sync` re-evaluates from there, and on a recurrent model it runs the last 4 prompt tokens as their own batch so the next chat turn finds a checkpoint before the generation prompt's think block. After a failed or cancelled forward the session truncates to the cache length, rolling layers that ran ahead back to the last checkpoint. A decode step checks cancellation only before it starts, so a cancelled generation keeps its whole reply (a step stopped between layers would roll back to the prompt's checkpoint).
- **Snapshots.** Both state layers keep their snapshots in a `CheckpointRing` (Model): up to 4 prompt checkpoints and `SpeculationSlots` = 3 speculation slots, a spare stack, and a tag per snapshot (the GPU submission epoch). The layers only supply the buffers and the copies, and dispose every buffer the ring allocated.
- **Speculation.** `KvCache.BeginSpeculation` / `EndSpeculation` bracket speculative decoding (MTP drafts). While speculating, a recurrent layer keeps its state after each of the newest tokens in the slots: after every row but the last of a batch (the last is the live state), and, when a batch's rows do not fill the slots (single-token verify steps), the live state at the batch start. `KvCache.Truncate` then lands exactly on any of the last 3 positions (a verify batch of a token and 3 drafts), so rejected drafts roll back without re-evaluating the accepted ones; KV layers truncate anywhere anyway.
  - Inside a batch the parts write their own share of a slot as they pass the row: the CPU conv history by shifting a copy of the old history by r + 1 rows (`ConvShift`), the delta state by running the recurrence per head in segments that end at the kept rows, the PLE history from the conv inputs. The GPU dispatches `gdn_conv` and `gdn_recurrent` per segment (a `beta_offset` constant lets a segment read its betas from the whole batch's `gb`) and copies each part into the slot; the PLE copies from the old history before `ple_conv` and from the normed inputs after it. The conv and the recurrence are token by token, so a speculative batch computes the same bits as a plain one (tested).
  - Why per-row slots rather than ds4's snapshot-before-draft plus replay: a rejected draft would cost a full forward pass of the accepted tokens (one 35B decode step, about 25 ms, at a rejection rate around 0.3), while a slot copy is the state only (about 63 MB per copy over the 30 DeltaNet layers of the 35B models, well under a millisecond on the GPU). ds4 also snapshots inside the verify batch (after rows 0 and 1, plus the pre-verify state) and restores by swapping buffers; here restores copy, so the planner counts fixed buffers.
- **Recurrent state in VRAM.** `GpuDeltaNetStateLayer` allocates its 4 checkpoint and 3 speculation buffers with the live state (`CheckKvBudget` and the plan count all 8). Work that is discarded instead of submitted (`GpuDevice.WorkDiscarded`) never ran: the layer drops the snapshots recorded in that list and, if the live state was written in it, restores it before the next update (from 0 or a checkpoint at its position, e.g. a discarded restore) or makes `KvCache.HoldsLength` false so the session truncates to an older checkpoint first.
- **Tokenizer and template.** The `qwen35` pre-tokenizer (combining marks join letter runs) and `ChatTemplateKind.Qwen35` (trimmed contents, `<think>
` generation prompt with thinking on). The template follows the GGUF jinja, tools and calls included: `ChatMessage.ReasoningContent` (the server's `reasoning_content`) is used as it is and the content then is not split at `</think>`; `tool` messages become one user turn of `<tool_response>` blocks; a system message after the first, an unknown role or no user query throw `ArgumentException` (400 from the server) where the jinja raises. The GGUF's `tokenizer.ggml.normalizer` says NFC, but neither DirectLLM nor llama.cpp normalizes; prompts are tokenized as given.
- **Devices.** GPU kernels for the DeltaNet conv, gates, recurrence and gated norm; gated attention (head dim 256, 64-dim partial RoPE, sigmoid output gate) reuses the attention and DirectML paths. The recurrent state and its checkpoints live in VRAM for GPU layers with the CPU semantics. Prefill runs the recurrence sequentially within a batch (no chunked kernel: about 10% of prefill GPU time on 0.8B).
- **Planner.** KV is counted for full-attention layers only, DeltaNet layers as state x 8 (state + 4 checkpoints + 3 speculation slots); `gpu-layers` / `hog-vram` work; the prefill stream is off for hybrid models.
- **MoE.** `qwen35moe` puts the shared expert and its sigmoid gate around the routed-experts body on both devices (`CpuSharedExpertBody`, `GpuSharedExpertBody`), under the FFN pre-norm.

## Qwen4
`qwen4exp` (research and answers from the real GGUF in [`research/qwen4-llamacpp.md`](research/qwen4-llamacpp.md); ds4 and strata in [`research/qwen4-ds4.md`](research/qwen4-ds4.md)). It runs on the CPU and on the GPU (below), with the planner, `gpu-layers` and the VRAM expert cache like `qwen35moe`.
- **Config.** `ModelConfig.Qwen4` (`Qwen4Config`) holds the hyper-connection, indexer and n-gram embedding settings. `HiddenWidth` = hc x n_embd is the width of the residual (`HiddenState`). The DeltaNet hyperparameters stay in `Linear`.
- **Blocks** (`Cpu/Qwen4Blocks.cs`).
  - Each layer's attention and FFN block is the hyper-connection wrapper `CpuHyperConnectionBlock` around a body. Its `CpuHcMixer` reduces the 4 streams to one input and computes the inject weights; `Combine` adds the body's output back into every stream.
  - The bodies are the ones Qwen3.5 runs under its pre-norm:
    - `CpuDeltaNetBody` with a sigmoid output gate
    - `CpuGatedAttention` with `CpuQsaIndexer` as its key selector
    - `CpuSharedExpertBody` around `CpuMoeBody`
  - Embedding: the token row is copied into every stream. Head: `CpuOutputHead` with `CpuHcHeadNorm` (a mixer without inject), then `output`.
- **QSA** (`Cpu/CpuQsaIndexer.cs`, `CpuQsaKvLayer.cs`). The attention layers use gated attention with Qwen4's indexer.
  - Below position (top_k/ratio + 1) x ratio - 1 (`Qwen4Config.SparseFrom`, 2051), every pool is kept, so `CpuAttention.Run` runs the layer dense.
  - From there each token attends to its top 512 pools plus its unfinished pool. Equal scores keep the lower index.
  - K/V and the indexer keys are rounded to fp16, like llama.cpp's cache.
  - Selection is per token, so the batch split does not change it (unlike llama.cpp #33751).
- **N-gram embedding (PLE)** (`Cpu/Qwen4Ple.cs`).
  - Rows of the 14 GB table are hashed per token and dequantized from the mmap; the table is never read whole.
  - The conv history is stored in the DeltaNet layer's state (`DeltaNetStateLayer.Extra`), so it follows its checkpoints. The n-gram hashes read the batch's ids (`BlockContext.Tokens`) and the ids before it from the cache's token log (`BlockContext.History`), so a rewind needs nothing restored for them.
  - `PleTable` (shared by both devices) validates the table, hashes the rows and gathers them (dequantize, then scale) on `CpuBackend.Pool`.
- **Tokenizer and template.**
  - Pre-tokenizer `qwen4`: the `qwen35` rules plus ignore_merges (a word in the vocabulary is one token).
  - `ChatTemplateKind.Qwen4`:
    - always opens with a system turn "Reasoning effort is set to {xhigh|high|low|off}."
    - assistant turns render as compact `<think>r</think>a` and keep their reasoning
    - native `tool` role (a text-only run of results is reordered to the call order by `tool_call_id`); developer is rendered as system
    - tools after the effort line, calls as Qwen3-Coder XML right after the content
    - `preserve_thinking` (default true): off drops the reasoning of replies before the last user message
    - generation prompt `<think>`, or `<think></think>` with thinking off
  - The server accepts `reasoning_effort` and `preserve_thinking`, at the top level or in `chat_template_kwargs`; `dllm run/serve --reasoning-effort` sets the effort (every family: `off` disables thinking, the levels are Qwen4's).
- **GPU** (`Gpu/GpuQwen4Blocks.cs`, kernels in `GpuKernels.Qwen4.cs`). The residual [n x hc x n_embd] lives in `GpuBackend.Hidden`. Each block is the hyper-connection wrapper `GpuHyperConnectionBlock` around a Qwen3.5 body (see [Blocks: bodies and wrappers](#blocks-bodies-and-wrappers)): it mixes the residual into `Norm`, the body writes the `hc-y` scratch (Y), and the combine adds Y into every stream.
  - `GpuHcMixer`: grouped RMSNorm (4 streams, one dispatch), the merged down+inject matvec, `hc_lo`, the up matvec, `hc_mix`; the inject values stay in `HcDown` until `Combine`. The head (`GpuOutputHead` with `GpuHcHeadNorm`) mixes only the requested rows.
  - Fused mixers (decode, up to 4 tokens, F32 or Q8_0 matrices; `hc-fused=off` or `GpuBackend.FuseHyperConnections` turns them off): `hc_pre` + `hc_mixf`, 2 dispatches instead of 5. The attention block's combine is left pending (`GpuBackend.PendingCombine`, an `HcPendingCombine`) and the FFN block's mixer applies it as it reads the residual; a download or the head flushes it, an upload or an aborted forward drops it. A MoE body's combine is fused into its expert combine (`moe_combine` `HC`) through `GpuBodyOutput.AddExperts`, in prefill too. Per layer in decode: 12 mixer and combine dispatches before, 4 now.
  - Bodies: `GpuDeltaNetBody` with the sigmoid output gate (`gdn_norm_gate`); `GpuSharedExpertBody` over `GpuMoeBody` (the shared expert writes Y, the routed experts' combine adds to it). The CPU expert warmer and the arena lookahead predict from the whole residual (`HcStreamMeanRouterInput`, see [MoE expert cache](#moe-expert-cache)).
  - `GpuGatedAttention` with `GpuQsaIndexer` as its key selector. Raw indexer keys and pooled keys are fp16 in `GpuQsaKvLayer` next to K/V; a batch rebuilds the pools it completes (pools past a truncation are stale until rebuilt, as on the CPU). Up to position 2050 the layer runs the dense attention (own kernel or DirectML); from 2051 each token scores the pools it sees, selects its top 512 plus its unfinished pool (`qsa_select`, per token, so the batch split does not change it) and attends to exactly those cells (`attn_group.hlsl` with `SPARSE`, in batches and decode). Long sparse prefill does not use DirectML: MHA would compute the full masked rectangle over the whole context, while the sparse kernel reads at most 2051 keys per token (docs/reviews/dml-evaluation.md).
  - `GpuPle`: the host hashes each token's 16 rows and dequantizes them from the mmap (Q5_0, 88 bytes each) into a write-combined staging buffer that is copied in on the queue: the 14 GB table never reaches VRAM. Key/value matvecs, `ple_gate` and `ple_conv` run on the GPU. The conv history lives after the layer's DeltaNet state in VRAM (`GpuDeltaNetStateLayer.Extra`), so checkpoints and rewinds cover it; the previous ids come from the token log. The rows are gathered on the CPU pool (the GPU records on the forward thread, so the pool is free).
  - Planner: the hyper-connection, indexer (BF16 counted as F32) and n-gram weights are per-layer arena requests; QSA layers count K/V + raw + pooled indexer keys; the PLE layer's state counts the conv history x 7. The n-gram table is listed by `dllm plan` as staying in the mmap and is in neither the VRAM nor the RAM figures.
  - Kernels need rows that are multiples of 32: the tiny test model (n_embd 8) stays on the CPU (`--device gpu` fails with the reason). `tests/DirectLLM.Tests/Data/gen_qwen4_wide.py` (run by `tools\gen-test-models.ps1`) writes a GPU-sized tiny model (n_embd 256) for the GPU tests.
  - Parity (teacher-forced, 256 tokens unless noted; llama.cpp on the CPU, no GPU build here):
    - tiny-wide F32 weights, GPU vs CPU over 2560 tokens (sparse from 2051): KL mean 7e-10, top-1 99.95-100%. Against llama.cpp: KL 1e-8 (256), 1.9e-7 at 3072 tokens with QSA engaged, top-1 99.6-100%.
    - tiny-wide Q8_0 against llama.cpp: KL 4.3e-5 (with PLE) and 1.7e-3 (without); the CPU path 3.2e-5 and 2.9e-4. llama.cpp and the CPU path quantize activations to Q8_0, the GPU does not, and random weights amplify the difference.
    - Qwen4-35B-A3B on the GPU against llama.cpp: KL mean 2.3e-2, median 5.2e-4, top-1 94.5% (c256; the CPU path 3.4e-2 / 2.7e-4 / 94.5%, llama.cpp against itself with another micro-batch 1.6e-2 / 3.2e-4 / 95.3%); c3072 with QSA sparse from 2051: 2.0e-2 / 1.5e-5 / 97.1% (slow tests in `Qwen4GpuTests`).

## Speculative decoding (MTP)
Models with a multi-token-prediction layer (Qwen4-35B-A3B, Qwen3.5-0.8B; not Qwen3.5-35B-A3B or 9B) can draft tokens with it and verify them in one trunk pass (`EngineOptions.Speculative`, `--speculative auto|on|off`, `--speculative-depth 1-3`).
- **Draft head** (`IMtpHead`: `Gpu/GpuMtpHead.cs` or `Cpu/CpuMtpHead.cs`, built by `IModelArchitecture.CreateMtp`, owned by `Transformer.Mtp`).
  - The MTP row at position q reads the token at q and the trunk's feature of q - 1 (zeros where it is unknown): x = eh_proj · [enorm(embd(token)); hnorm(h)]. Then the layer's attention and FFN run, built by the family's factories at layer n_layer. Then come the head norm and the projection.
  - Qwen4: h is the hc-stream residual before the head mixer (what the `IHiddenSink` gets), hnorm is one RMSNorm over all 4 x 2048 values, and eh_proj maps [e; h_s] per stream. The head norm is the `nextn.hc_head_` mixer, and the chained feature is the layer's residual.
  - Qwen3.5: h is output_norm(trunk), and the head norm is `nextn.shared_head_norm`, whose output is also the chained feature.
  - Features live in slots of a feature store on the head's device (`IMtpHead.StoreFeatures`, `FeatureSlots` = chunk + 2 x deferred rows + a chain slot); `Run` takes a slot per row (-1: zeros), so the speculator never copies hidden states to the host.
  - **On the GPU** (`GpuMtpHead`, when the plan puts it there, below). The layer's blocks are the trunk's GPU blocks at layer n_layer (`GpuHyperConnectionBlock` / `GpuPreNormBlock` around `GpuGatedAttention` and `GpuMoeBody`). It runs on its own device hidden state (`GpuBackend.UseHidden`), so the trunk's is untouched. `StoreFeatures` copies the trunk's `Hidden` (Qwen3.5: its output_norm) into the store in the same submit as the trunk's forward: no readback. eh_proj is uploaded as its two column halves (`GpuWeight.UploadColumns`), W_h · hnorm(h) over the n x hc stream rows plus W_e · enorm(e) with the embedding repeated per stream, so no concat kernel is needed. Only the token embeddings go up (dequantized from the mmap on the CPU) and only the draft's logits come back. A step costs about 1.4 ms (the CPU head: about 5 ms).
  - Q4_0 (Qwen4's MTP layer): dense matrices are converted to Q8_0 on upload (`GpuWeight.StoredType`; exact, 34 vs 18 bytes per block); the routed experts stay Q4_0 and get their own expert kernels (`mv_q4_0.hlsl` for the matvec, a Q4_0 branch of `dequant8` in `gemm_body.hlsl` for the grouped GEMM). They are always resident (`GpuMoeBody` at layer >= n_layer: 256 x 1.77 MiB = 453 MiB), so the draft layer never reads its routing back.
  - **On the CPU** (`CpuMtpHead`) otherwise: every weight (its experts too) is read from the mmap, so it costs no VRAM.
  - The projection is the trunk head's matrix on the head's device (`GpuDraftProjection` over `GpuOutputHead.Weight`, or `CpuDraftProjection`). It covers the first `DraftVocabulary` rows (Qwen4: 98304, as in ds4) and returns the argmax.
  - **Vocabulary fallback** (ds4's rule, `MtpSpeculator.VocabularyFallback`, `--debug draft-vocab-fallback=off` turns it off): when 2 of the last 32 text tokens (control tokens such as the chat delimiters do not count) are past the draft rows, the draft picks from the whole vocabulary (`IDraftProjection.WholeVocabulary`; the logits buffers hold the whole vocabulary). About half of Qwen4's Chinese tokens are past 98304, so without it those tokens can never be drafted: on a Chinese prose prompt it raises the acceptance of one draft from 45% to 61%, for 0.8 ms more per draft (the projection reads 515 instead of 206 MiB).
  - Deeper drafts chain the layer on its own output feature at the next position. Those rows leave the MTP cache again after the draft.
- **Session side** (`Runtime/MtpSpeculator.cs`). It is the forward pass's `IHiddenSink` and keeps the trunk features. A prompt chunk runs its MTP rows at once, so the draft layer attends over the whole conversation (about 3% of prefill for a 41-token prompt). The few rows of a verify step wait for the next draft, which runs them in one batch with the new token's row. Plain decode steps (auto speculation off, or a generation at depth 0) leave one row each; they run in batches of up to 64 (`MtpSpeculator.LazyRows`), and a draft first runs all but the last few (`CatchUpPending`). Batches of 8 cost a plain Qwen4 step about 6%, batches of 64 about 1%.
  - The MTP KV cache (`KvCache` with `firstLayer` = n_layer) never runs ahead of the session's. `Session.Truncate`, failed forwards and device loss carry over to it.
- **Verify** (`Session.SpeculativeStep`).
  - Inside `KvCache.BeginSpeculation`, one decode-mode forward evaluates [token, drafts] with all logits.
  - The sampler walks the rows with `Sampler.SampleSpeculative`. Greedy accepts the argmax. Otherwise it accepts the draft with probability p(draft), the min(1, p/q) of a point-mass drafter, and a rejection draws from p without the draft. Either way the output is distributed as plain sampling.
  - The first rejection is replaced by the sampled token; after all drafts the last row samples one more. The cache truncates to the accepted rows through the speculation slots.
  - `Generate` emits the decided tokens one at a time through the usual EOG, stop-string, length and streaming logic. At exit (finally) it truncates the cache to the length plain decoding would have left and ends the speculation. Penalties see the same history, because each decided token is `Accept`ed before the next row is sampled.
- **Exactness.** Greedy output with MTP equals plain greedy output token for token, at every depth, with the same cache afterwards (`SessionTests.SpeculativeGreedyMatchesPlain`: Qwen3.5-0.8B and the tiny Qwen4s on both devices (the GPU ones with the GPU draft head), and Qwen4-35B on the CPU and on the GPU with `decode-miss=upload`). This needs each verify row to compute a decode step's bits (`VerifyBatchMatchesDecodeSteps`):
  - The GPU runs batches of up to 4 rows (`GpuKernels.MatVecMaxRows`) as column-interleaved multi-row matvecs (`MC`, `matvec_cols.hlsl`) instead of the GEMM.
  - MoE batches of decode-mode rows use the decode miss policy and the mapped decode path.
  - With the default CPU misses a decode step depends on the expert cache's contents, so speculative and plain runs can diverge after a near tie. That is the same nondeterminism two plain runs with different cache histories show.
- **Cost.** These numbers are for Qwen4-35B, greedy, 256 tokens after a short prompt, warm, RX 6800 (another process loaded the machine during the A/B runs, so single runs vary by up to 30%; ratios are within one binary).
  - The GPU draft head costs a step about 1.4 ms (input 0.3, layer 0.1 of CPU time, the draft's logits wait 1 ms) instead of the CPU head's 5.
  - The verify's misses decide the rest. Two rows pick about twice a token's distinct experts and the hit rate drops (82% vs 86%), so with CPU misses a verify step paid 15.6 ms of CPU experts against a token's 6.5. Uploading them instead (`GpuMoeOptions.VerifyMissPolicy`, default Upload; `--debug verify-miss=cpu` turns it off) makes k=1 5-6% faster (47 vs 44.5 tok/s on the code prompt), and the uploads stay cached. Sharing a miss between the rows already happens (`MoePlan` reads each expert once per batch). Warming the draft token's experts is not possible before the verify: its routing is known only in the verify itself.
  - A/B before the vocabulary fallback (base: the CPU draft head and CPU verify misses; mean of 2 alternating runs, tok/s; another process loaded the machine):

    | prompt (k=1 acceptance) | off | k=1 | k=2 | k=3 | base k=1 / off |
    |---|---|---|---|---|---|
    | code (92%) | 36.5 | 44.8 | 40.2 | 31.0 | 36.7 / 31.6 |
    | chat (74%) | 37.7 | 46.6 | 44.8 | 34.0 | 38.1 / 32.4 |
    | Chinese (50%) | 41.8 | 39.9 | 39.8 | 30.5 | 35.3 / 30.4 |

  - k=2 and k=3 lose to k=1 everywhere, so the default depth is 1.
  - On the CPU backend (6.2 tok/s plain), k=1 gains (7.0 tok/s), because a second row costs the CPU MoE much less than a second step.
- **Auto: speculation that measures itself** (`Runtime/SpeculationController.cs`, one per session, kept across its generations). With `--speculative auto` the draft head is loaded for Qwen4 on both devices (`IModelArchitecture.SpeculatesByDefault`), and `Generate` asks the controller before each step whether to speculate.
  - A step's cost is the wall time from its start to the next step's start (forward passes, sampling, emitting its tokens), its yield the tokens it decided: 1 for a plain step, the accepted drafts + 1 for a speculative one. Moving averages (mean of the first samples, then weight 0.2) give the two speeds; speculation stays on while its speed is at least the plain one and comes back only 2% above it. So the acceptance rate enters through the yield, and the draft (about 1.4 ms) and the wider verify pass (its extra expert misses) through the time: the break-even is measured, not a fixed acceptance (with Qwen4's costs a speculative step takes about 1.5 plain steps, so it pays above about 50% acceptance).
  - Warm-up: speculative and plain steps alternate, speculative first, until 3 speculative and 2 plain steps are measured; the first step of a generation is not measured (it pays the prompt tail's expert misses). Then the mode not in use is probed: a speculative step every 8 plain ones (`--debug spec-probe=N`; 0 speculates on every step) and a plain step every 64 speculative ones, so a change of text turns it back both ways.
  - A plain step between speculative ones ends the cache's speculation first (`KvCache.EndSpeculation`; every row is decided), so the recurrent layers do not copy their state into a speculation slot on every plain step; the next speculative step begins it again. The MTP rows plain steps leave run before the next speculative step's clock starts (`MtpSpeculator.CatchUpPending`): they are the plain steps' upkeep.
  - Greedy output is the plain output whatever the controller chooses (`SessionTests.SpeculativeGreedyMatchesPlain` mixes the two kinds; with `decode-miss=upload` the 35B's replies to the four prompts below are identical with `off`, `on` and `auto`). With the default CPU decode misses a plain step's experts are computed on the CPU and a verify row's on the GPU, so a reply can take another path after a near tie, as two plain runs with different cache histories can.
  - A/B, Qwen4-35B-A3B, RX 6800, warm, 256 tokens, thinking off, greedy (temperature 0, no presence penalty) except the sampled row (the model card's non-thinking sampling, seed 7); mean of 3 alternating runs, tok/s, with the vocabulary fallback; the same binary for all modes:

    | prompt | off | on (k=1) | auto | auto vs off / vs on | acceptance on / auto | plain steps in auto |
    |---|---|---|---|---|---|---|
    | code (Python + pytest) | 39.35 | 44.48 | 44.21 | +12.4% / -0.6% | 91% / 91% | 5 of 137 |
    | English chat (travel plan) | 44.69 | 49.93 | 49.36 | +10.4% / -1.1% | 74% / 73% | 5 of 150 |
    | Chinese prose | 54.54 | 60.21 | 58.73 | +7.7% / -2.5% | 61% / 59% | 5 of 163 |
    | mixed (Chinese explanation of Python) | 40.59 | 45.82 | 44.88 | +10.6% / -2.1% | 84% / 83% | 8 of 144 |
    | Chinese prose, sampled | 50.45 | 52.71 | 51.52 | +2.1% / -2.3% | 51% / 49% | 5 of 174 |

    Runs of one mode agree within 1% (the sampled row within 8%: its first run was slower in every mode). Auto trails `on` by its probes and its plain warm-up, and by a slightly different reply where plain steps compute CPU misses (59% against 61% acceptance on the Chinese prompt).
  - Where speculation loses, auto decodes plainly with the draft head loaded: its VRAM (594 MiB, about 200 expert slots of 3172) and the upkeep of the MTP rows. Forced to plain steps it decoded the Chinese prompt 1.5% slower than `off` (53.6-53.9 against 54.2-54.7 tok/s; with the upkeep in batches of 8, as before, 3-7% slower). Without the vocabulary fallback (`--debug draft-vocab-fallback=off`, 45% acceptance) `on` still beat `off` on that prompt (56.7 against 54.6), so on this card none of the test prompts makes speculation lose.
- **Memory.** On the GPU the draft head is planned VRAM (`PlacementPlan.MtpBytes`, above): weights (eh_proj halves and the layer's Q4_0 matrices as Q8_0), 453 MiB of resident Q4_0 experts, its KV and the feature store. The draft projection's row and logits buffers are part of the head's VRAM (`ModelInventory.HeadBufferBytes`). The extra recurrent state copy per DeltaNet layer (the third slot) is in `StateCopies`. The CPU draft head's KV cache is CPU RAM (context x 512 x 2 floats for Qwen4, plus the indexer keys).

## Server
`DirectLLM.Server` is an ASP.NET Core minimal API (`DirectLlmServer`).
- **Endpoints:**
  - `GET /health`
  - `GET /v1/models`
  - `POST /v1/chat/completions`: SSE streaming, `reasoning_content`, `usage`, `stop`, `enable_thinking` / `chat_template_kwargs`, and tool calling (`tools`, `tool_choice`, `parallel_tool_calls`; `tool` messages and assistant `tool_calls` in the history).
  - `POST /v1/completions`
  - `POST /v1/tokenize`
  - `POST /v1/detokenize`
- **One inference worker** (`InferenceQueue`) owns the session, so the KV prefix is reused across requests. The queue is bounded: 503 when full, and a cancelled queued request frees its slot at once.
- **Streaming.** Streaming requests get SSE headers on enqueue and `: keep-alive` comments while they wait. An error after streaming has started becomes an SSE `{"error":...}` event.
- **Output filtering** (`OutputFilter`). `ThinkParser` splits a single leading think block into reasoning; with tools a `<tool_call>` also ends it (a model may start a call without closing the block, as llama.cpp's Qwen parser allows). `ToolCallParser` then splits the content into text and calls, incrementally: `ToolCallSyntax.Json` for Qwen3 (a call is emitted at its `</tool_call>`), `ToolCallSyntax.Xml` for Qwen3.5 and Qwen4 (announced at `<function=name>`, arguments grow one parameter at a time; values are JSON when they parse and the schema does not declare a string). Text that may start a call, and whitespace before it, is held back. A call whose start does not parse comes out as text; a call cut off after its start is closed with the arguments seen, and text inside a function ends the call there. `StopStringFilter` applies stop strings to the answer text only.
- **Tool calling.** Responses carry `message.tool_calls` (`call_` ids, arguments as a JSON string, content null when empty) and `finish_reason: "tool_calls"`; streams send OpenAI `delta.tool_calls` chunks (the first of a call with id, type and name, then argument fragments). `tool_choice`: `auto`; `none` leaves the tools out of the prompt (as ds4 does) so nothing is parsed; `required` and a named function force the opening of a call (`<tool_call>\n`, plus `<function=f>\n` or `{"name": "f", "arguments": ` when named) where the answer starts: there is no grammar, so the arguments are the model's. With thinking the run has two steps (`GenerationRunner`): generate until `</think>`, then continue from the same tokens plus the forced text, which reuses the cached prefix. `parallel_tool_calls: false` ends the reply after the first call.
- **Security defaults.**
  - The server binds to 127.0.0.1. A loopback bind accepts only localhost Host headers (`--allowed-host` adds more).
  - `--api-key` (or `DLLM_API_KEY`) covers every endpoint except `/health`. A non-loopback bind without a key logs a warning.
  - POSTs need `Content-Type: application/json`. Unsupported fields (legacy `functions`, `n > 1`, `logprobs`, `logit_bias`, non-text `response_format`, tools on `/v1/completions`) give 400. Control tokens inside message contents are not parsed.
- **Device loss.** The request gets 503 `device_lost`, or an SSE error event once streaming has started. The engine recovers before the next request.

## CLI
`dllm run | serve | plan | inspect | calibrate | recommend | pull`, plus the hidden `dllm dev keys | tokenize | parity | memory | hog | catalog`, built on System.CommandLine with one file per command (`src/DirectLLM.Cli/Commands`). `run` without `-p` is the interactive chat. The sampling flags are `SamplingOverrides` over the model's preset (`IModelArchitecture.DefaultSampling`); on `serve` they are per-field defaults under each request's fields, and each request's thinking mode still picks the preset.
- The options are goals and limits (docs/reviews/options-review.md): `--context auto|max|N`, `--device auto|cpu|gpu|gpu:N`, `--vram-limit`, `--ram-limit`, `--threads`, `--speculative`. The planner and the calibration choose the mechanisms; `--debug key=value` forces one.
- `CliOptions` is the one mapping from flags to `EngineOptions`, `TuningOptions` and `SamplingOverrides`.
- run, serve and dev parity take the load options. `plan` takes them too, plus `--threads`: every option `ToEngineOptions` reads is declared, because an undeclared option reads as default(T). `plan --device gpu` without a hardware adapter prints an error; `plan` with auto prints the CPU-only plan on a machine without a GPU. [`reference.md`](reference.md) has the option table.
- `AutoCalibration` measures the cost model on the first `run`, `serve` or `plan` of a configuration that has no cached calibration.

**Models: catalog, recommendation, download** (`src/DirectLLM.Models`, design in [`research/gui-design.md`](research/gui-design.md) 4.3-4.5):
- The catalog stores, per file, its path, size, LFS SHA-256 at a pinned commit and its GGUF header reduced (string arrays emptied, long strings cut, tensor offsets kept) and gzipped. Not a serialized `ModelInventory`: the manifest records are the planner's own logic, so each build derives the inventory from the header with its own code (`GgufFile.FromHeaders` → `ModelInventory.FromGguf`), and a test checks that the inventory and plans from the stored header equal the file's. `dllm dev catalog` writes it from `catalog-sources.json` with the Hub API and range reads; `--verify` and a `Network` test check it against the Hub.
- `Recommender` plans each entry with `Engine.Plan(file, hardware)` on steady figures (dedicated VRAM, nothing in use; RAM minus max(4 GiB, a quarter)), on the CPU when a MoE model is faster there; the fit (VRAM, GPU + RAM, GPU + RAM + disk, RAM + disk, CPU) comes from the plan's GPU layers, expert residency and host source. Picks use the estimate × 0.8 against 5 and 25 tok/s; a plan that reads the disk per token is not "best experience", nor anything on an HDD.
- `Downloader` writes `FILE.part` plus a sidecar naming the endpoint, repository, commit, size and hash; a mismatching sidecar restarts the file. A 206 must match the asked range, a 200 restarts from zero, a 416 at the end is complete. Redirects are followed by hand so the token goes to the endpoint host only; a 403/404 from the CDN is an expired link and is retried through the endpoint. The hash is checked over the whole file after the last byte, then the file is renamed.

## Debug keys
Mechanism overrides live in one table, `DebugKeys.All` (`src/DirectLLM/Runtime/DebugKeys.cs`): a key, its values, its default and its effect, and how it sets its `TuningOptions` property. `--debug key=value` and `DLLM_DEBUG=key=value,...` (the flag wins) both go through `DebugKeys.Apply`; `dllm dev keys --markdown` prints the table [`reference.md`](reference.md) copies. `TuningOptions` reaches every consumer through `ModelBuilder` (device frames and spin, layers per submit, compute units, the profiler, the memory governor, D3DKMT, the expert cache partitions and I/O, the CPU warmer, the fused hyper-connection mixers), so nothing reads the environment below the CLI. The only other variable is `DLLM_API_KEY` (serve); the test variables are read by `TestEnvironment` in the test projects.

## Testing
Tests are xUnit with `Xunit.SkippableFact`. Tests that need something the machine lacks skip with a reason:
- a test model in `DLLM_MODELS_DIR` (default `d:\downloads`: Qwen3-0.6B-Q8_0, Qwen3-8B-Q4_K_M, Qwen3-30B-A3B-Q4_K_M, Qwen3.5-0.8B-Q8_0, and the tiny Qwen4 models that `tools\gen-test-models.ps1` generates, whose skip reason names the script; `DLLM_REQUIRE_TEST_MODELS=1` turns their skips into failures);
- a GPU;
- the llama.cpp tools in `DLLM_LLAMA_BIN`, or a `llama.cpp\build\bin` next to the repository or one of its parent folders;
- `DLLM_SLOW_TESTS=1`.

**Layers of tests:**
- **Units:**
  - GGUF parsing and fuzzing; dequant per type; vec-dot against the scalar reference; the tokenizer against `llama-tokenize` data (CJK, emoji, code, whitespace, digits);
  - the sampler, the thread pool and the engine gate;
  - MoE routing and plans; the slot LRU;
  - the planner and calibration (synthetic inventories in `TestSupport/PlannerInputs`);
  - the arena, the reader and the store, including injected I/O faults;
  - the server's filters and queue.
- **GPU kernel parity.** Each kernel runs on random valid blocks against the CPU or a double-precision reference (`GpuKernelTests`). GPU blocks are compared with CPU blocks on real weights (`GpuBlockTests`, `GpuMoeTests`, `GpuMoeRobustnessTests`, `StorageGpuTests`). Device behaviour is tested too: submit timeouts, transfers, guards, KV budget (`GpuDeviceTests`) and device loss (`DeviceLossTests`).
- **End to end.**
  - Greedy text vs `llama-simple` on 0.6B, for the CPU and the GPU.
  - Teacher-forced logits vs llama.cpp (`ParityTests`, `GpuParityTests`, `GpuMoeParityTests`). The 0.6B runs always; 8B and 30B are slow.
  - An 8K-context prefill on the GPU vs the CPU (slow).
  - The prefill stream through the engine (`PrefillStreamTests`, 0.6B with 8 GPU layers): multi-batch prompts at pos0 > 0 and turns after CPU decode against the stream off (and against all layers on the GPU), truncate and rewind, an abort mid-batch, device loss, DirectML attention over the stream KV, a stream that fails to build and the per-batch decision. Block level (`GpuBlockTests`): streamed batches equal the GPU blocks bitwise, also with a mid-batch readback flush, and batches past the stream's capacity fall back to the CPU. Prefill-only expert slots with `experts=cpu` on 30B (slow).
  - The HTTP server end to end on 0.6B, including device loss.
  - Sessions over recurrent models (`SessionTests`, one abstract class run per model and device): prefix reuse through the checkpoints, a rewind past evicted checkpoints, a rewind after decode, chat continuation, cancellation in prefill and in decode, one-token prompt chunks, (Qwen4) a rewind into the sparse range followed by decode steps, and speculation: a trivial drafter verified one decode step at a time and rolled back must match plain greedy decoding bit for bit (logits and CPU state), and a batched verify must give the plain batch's logits and roll back to every row; with the MTP draft head, a verify batch must give each row its decode step's bits and greedy generation at depths 1-3 the plain tokens and cache, and a cancelled speculative decode keeps exactly the yielded reply. The session fixtures load the MTP head (`--speculative on`, depth 3), so every generation test of a model with an MTP layer speculates. Each compares a resumed session with a fresh one. Qwen3.5-0.8B and the tiny Qwen4 models run always (CPU and GPU); Qwen3.5-35B-A3B and Qwen4-35B-A3B on both devices are slow, in the `gpu` collection so one 35B model is loaded at a time. On the 35B GPU models they compare by KL: a prompt batch and decode steps can route to other experts.
  - Parity thresholds are `ParityBounds` (top-1, mean and median KL) per model and backend.
- **Categories** (`[Trait("Category", ...)]`): `Gpu` (needs a D3D12 GPU, in the `gpu` collection so they run one at a time), `Model` (needs a GGUF test model), `Slow` (also needs `DLLM_SLOW_TESTS=1`: big models, and tests that hold gigabytes of logits). Tests without a category need nothing. [`reference.md`](reference.md) lists the `dotnet test --filter` lines.
- **Process statics.** Tests compare the CPU fast paths with their reference paths through per-engine or per-instance switches (`CpuTuning`, `AttentionTuning.ForceDenseQsa` on a second engine, `CpuExpertCompute.UseDecodePath`, `CpuAttention.Run`'s arguments), so they run in parallel. The one process-wide switch a test flips, `HardwareCalibration.Directory`, puts its class in the `process statics` collection, which xUnit runs alone after the parallel ones.
- **Long prompts.** The Qwen4 tests past the dense range (2560 tokens) compare two sessions chunk by chunk (`PairedEval`, `LogitsDiff`) instead of holding `[tokens x vocab]` logits (2.5 GB per side at a 248K vocabulary).
- **Shared helpers** live in `tests/DirectLLM.Tests/TestSupport`:
  - `TestModels`, `Slow` and `GpuGate` (one DLLM_NO_GPU + hardware check) are linked into the server tests too;
  - `GpuFixture`, `TestData` (random hidden states, pattern files, the long corpus), `LogitsDiff` / `PairedEval`, `ProcessStaticsCollection`, `PlannerInputs`, `QuantRandom` and `MixedExpert` serve the engine tests.

## Performance (measured)
These are all the current numbers in one place. Machine: RX 6800 16 GB, Ryzen 7 5700X, 32 GB RAM, SATA SSD (562 MB/s), Release build. Numbers are tok/s unless noted. `history.md` has how each one was obtained and the numbers that came before them.

| Model | Setup | Prefill | Decode | Conditions |
|---|---|---|---|---|
| Qwen3-8B Q4_K_M | all on GPU | ~520 | 73.2-74.2 (est. 75.1) | decode: 256 tokens, 23-token prompt, idle machine (browser and desktop holding about 1.5-2 GB of VRAM); prefill from the first README |
| Qwen3-8B Q4_K_M | `hog-vram=12G` (about a 4 GB card): 16 layers + prefill stream | 411 | 9.7 (est. 10.9) | 474-token prompt, 128 tokens; `prefill-stream=off` (17 layers): 51 and 10.2 |
| Qwen3-8B Q4_K_M | CPU only | 29 | 6.3 | 474-token prompt, 128 tokens |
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

## Known limits and next steps
- The memory governor only shrinks the expert cache; it does not grow it back after the other program exits, set residency priorities, shrink the RAM arena, or rebuild with fewer layers (phases 4-8 of `docs/research/adaptive-memory.md`). Dense models have nothing it can shrink.
**Scope:**
- Only Qwen3, Qwen3.5 (dense and MoE) and Qwen4 MoE.
- API: no `/v1/responses` or Anthropic `/v1/messages` (ds4 has both), no images, audio or video (the templates' media placeholders are not rendered), no JSON mode / `response_format` schemas, and no grammar-constrained tool arguments (llama.cpp constrains them; here a forced call only forces its opening). Qwen4's exact reference token ids (its encoder tokenizes data and tags per field) are approximated by the tag/text split. Qwen3.5 and Qwen4 have no chunked prefill kernel and no prefill stream yet.
- Qwen4: the batched sparse attention runs at about 4.4 TFLOPS: a group shares the selected K/V across the GQA group's heads, but each token still reads its own selection (no union over the tokens of a batch whose selections overlap, as strata groups them). Prefill mixers (more than 4 tokens) stay unfused (5 dispatches over GEMMs); only their FFN combine folds into the expert combine. Long prefill is bound by expert uploads (`moe.resolve`), not by attention. The Qwen4 expert warmer gains little while most experts hit VRAM: its predictor covers two thirds of the next layer's experts (Qwen3: 88%), and Qwen4's Q6_K up/down experts are more compute-bound on the CPU.
- GPU kernels for F32, F16, Q8_0, Q4_K, Q5_K and Q6_K only (plus Q4_0: converted to Q8_0, experts natively). Other types keep their layers on the CPU.
- One session at a time per engine (FIFO), and static placement (no KV migration between devices).

**Performance gaps:**
- The route readback still costs one sync per Cache-mode MoE layer.
- Resident prefill reads the ids back to build per-expert token lists.
- Decode attention is latency-bound at short context (about 15-20 µs per layer) and reads the whole KV cache per token: Qwen3-8B decodes 75 tok/s at 1K and 42 at 32K (docs/research/long-context.md).
- CPU expert calls bound the `hog-vram` cases. They run at 31-32 GB/s of about 34 GB/s measured streaming bandwidth once the pages are mapped; the expert warmer hides part of the rest behind the GPU phase.

**Tiers:**
- The arena is not locked in memory, so Windows may page it out under pressure.
- The prefetch benefit on NVMe is unmeasured, and there is no hot-expert preload.
- The hit-rate curves are fitted to one model on one machine.
- Cold page-cache numbers for the mmap need admin rights to measure.

**Next:**
- Prefill attention: an own tiled flash-attention kernel (LDS-tiled Q·K, causal tile skipping) should beat DML MultiheadAttention, which computes the whole masked rectangle, and would remove the VRAM reservation and the per-shape setup.
- Own GEMM tile choice / split-K for small n_out at M ≤ 256 (DML F16 is 1.7-3.3x faster there).
- Overlapped or speculative routing for Cache mode.
- Faster prefill GEMM (register tiles, double-buffered LDS).
- Fast-SSD measurements of prefetch.
- More architectures and quant types on the GPU.
- A GUI.
