# DirectLLM

[English](README.md) | 简体中文 | [日本語](README.ja.md)

DirectLLM 是一个用 C# 编写的 Windows 本地 LLM 推理引擎。它加载 GGUF 模型，可以跑在任意 D3D12 显卡上，也可以跑在 CPU 上，或者两者分摊。即使模型比显存还大，小显存的卡也能跑。提供三种形态：.NET 库、命令行工具（`dllm`）和兼容 OpenAI 的 HTTP 服务。

## 支持范围

| 类别 | 支持情况 |
|---|---|
| **模型** | Qwen3 稠密与 MoE（`qwen3`、`qwen3moe`）；Qwen3.5 稠密与 MoE（`qwen35`、`qwen35moe`：Gated DeltaNet 混合架构）；Qwen4 MoE（`qwen4exp`：hyper-connections、QSA 稀疏注意力、n-gram embedding） |
| **图像输入** | Qwen3.5 与 Qwen4，需配合模型的 mmproj GGUF（Qwen3-VL 视觉编码器，在 CPU 上运行）：`dllm run --image`、对话中的 `/image`，以及 OpenAI、Responses 和 Anthropic 接口中的图像内容 |
| **量化类型** | CPU 与 GPU：F32、F16、BF16、Q8_0、Q4_0、Q4_1、Q5_0、Q5_1、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_NL、IQ4_XS、MXFP4（BF16 和 Q4_0 上传时转换） |
| **硬件** | 任意 D3D12 显卡（开发机为 AMD RX 6800）、支持 AVX2/FMA 的 x64 CPU、Windows 10/11 |
| **接口** | .NET 库、`dllm` CLI（run、serve、plan、inspect…）、兼容 OpenAI 的服务，支持 SSE 流式输出和思考内容输出 |

## 为什么做这个

- **Windows 优先，而不是顺带支持 Windows。** 大多数消费级显卡都装在 Windows 电脑里，而在 Windows 上做本地推理，通常意味着要用 WSL、装 CUDA/ROCm 工具链，或者依赖 Vulkan 移植版。DirectLLM 直接面向 Windows，因此可以针对它的内存管理器、I/O 栈（无缓冲读和重叠 I/O、内存映射文件背后的页缓存）以及线程调度做专门优化，最终以单个 .NET 应用发布，不需要安装任何 SDK。
- **Direct3D 12 几乎所有显卡都能跑。** AMD、NVIDIA、Intel（Arc 和核显）、骁龙 X 笔记本上的 Qualcomm Adreno，以及其他任何有 WDDM 驱动的 GPU 都在覆盖范围内。在 Windows 上，D3D12 是每家厂商都会随驱动提供、做认证、并为游戏专门调优的 API；当 CUDA 或 ROCm 工具链不支持某个设备时，驱动依然能保证 D3D12 可用。
- **不用 Vulkan。** Windows 上的 Vulkan 驱动质量因厂商而异，计算场景以及 Intel、Qualcomm 硬件上尤其明显。用 D3D12 就绕开了这一整类驱动 bug 和功能缺失。
- **一些没有跨平台对应物的 Direct3D 能力**，有的已经在用，有的理论上可以用上：
  - **DXGI 显存预算。** 引擎已经按系统给出的显存预算来做规划。借助 `SetVideoMemoryReservation`、预算变更通知和驻留优先级，还可以向系统预留显存，并在其他应用启动或退出时动态收缩或扩大专家缓存。
  - **DirectStorage。** 从 NVMe 直接读到显存，并由 GPU 解压。模型大到内存放不下时，正好用来流式加载专家。
  - **统一内存。** 核显（Intel、AMD APU、骁龙）和 CPU 共用内存，用 CPU 可见的 D3D12 堆就能做到零拷贝运行。
  - **新版 Shader Model。** Wave intrinsics（已在使用）；SM 6.8 的 work graphs 可以让 MoE 路由完全留在 GPU 上，省去与 CPU 之间的往返；SM 6.9 的 cooperative vectors 可以用上新显卡里的矩阵单元。
  - **面向 NPU 的 DirectML / Windows ML。** 在 Copilot+ PC 上，可以把一部分计算交给 NPU。
  - **系统集成。** 任务管理器能按进程显示 GPU 占用。借助硬件加速 GPU 调度和进程优先级，推理可以和桌面、游戏友好地共享 GPU。共享资源和 PIX 性能分析也和普通 D3D12 应用一样可用。

## 工作原理

- **GPU。** 基于 D3D12 自研 HLSL 计算 kernel，直接读取 4-bit 和 8-bit 权重，不需要先转成 fp16 副本。DirectML 只用在基准测试证明它更快的地方（长上下文 prefill 的注意力计算）。
- **CPU。** 每种量化类型都有 AVX2/FMA kernel，GPU 放不下的部分都由 CPU 承担。
- **三级存储：显存、内存和磁盘**（即通过内存映射直接使用 GGUF 文件本身）。规划器（`dllm plan`）根据本机实测校准的带宽，决定哪些层放到 GPU 上、显存里缓存多少个 MoE 专家。
  - **MoE 专家未命中。** 解码阶段由 CPU 直接从内存计算；预填充（prefill）阶段则上传到 GPU。
  - **混合架构模型（Qwen3.5、Qwen4）。** 会为循环状态保存检查点，因此对话可以回退并复用已有前缀。
- **正确性。** logits 与 llama.cpp 逐一比对（`dllm dev parity` 和测试套件）。

详细设计见 [`docs/design.md`](docs/design.md)，各项取舍背后的考虑见 [`docs/history.md`](docs/history.md)。

### 磁盘

任何磁盘都能用，但推荐 NVMe SSD。
- **模型能放进内存时**，磁盘只影响加载速度，以及首次访问冷权重时的速度。
- **放不下时**，解码过程中要从磁盘读取 MoE 专家，磁盘速度直接决定生成速度。

下表以 Qwen3-30B-A3B 为例，把它 17 GB 的专家权重压进一块更小的内存区（`--debug expert-arena=SIZE`）。
- SATA 一列和“全部在内存”的基准值（`--debug hog-vram=12G`，相当于 4 GB 显存的卡）为实测值；百分比是相对这个基准的降速幅度。
- 其他列是估算值：按每个 token 的读取量（8 GB 时 65 MiB，4 GB 时 268 MiB）加上同时测得的计算耗时推算。

| 专家可用内存 | 专家全部在内存（不读盘） | HDD（估算） | SATA SSD, 560 MB/s | NVMe PCIe 3, ~3 GB/s（估算） | NVMe PCIe 4, ~6 GB/s（估算） |
|---|---|---|---|---|---|
| 8 GB | 19 tok/s | ~1-1.5 tok/s (−93%) | 5.0 tok/s (−73%) | ~10 tok/s (−47%) | ~11 tok/s (−42%) |
| 4 GB | 19 tok/s | ~0.3 tok/s (−98%) | 1.6 tok/s (−92%) | ~4.5-5 tok/s (−75%) | ~6 tok/s (−68%) |

## 性能

测试平台：RX 6800 16 GB、Ryzen 7 5700X、32 GB 内存、SATA SSD；使用默认规划（模型可完全放入内存），页缓存已预热。单位为 token/s。

| 模型 | Prefill | 解码 |
|---|---|---|
| Qwen3-8B Q4_K_M | ~520 | ~74 |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | ~210-240 | ~70 |
| Qwen3.5-35B-A3B Q4_K_M (22 GB) | ~120-150 | ~46 |
| Qwen4-35B-A3B Q4_K_M (37 GB) | ~220-360 | ~46 |
| Qwen3-30B-A3B，模拟 4 GB 显存（`--debug hog-vram=12G`） | ~140 | ~20 |
| Qwen3-30B-A3B，纯 CPU | ~40 | ~13 |

更多配置下的数据、具体测试条件以及 llama.cpp 的对比数据，见 [`docs/design.md`](docs/design.md#performance-measured)。

## 快速上手

需要 .NET 10 SDK，并把 [Vortice.Windows](https://github.com/amerkoleci/Vortice.Windows) 克隆到本仓库同级目录（`..\Vortice.Windows`）。

```
dotnet build -c Release
set DLLM=src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe

%DLLM% recommend                                            # which catalog models suit this PC, with estimated speed
%DLLM% pull qwen3-30b-a3b-q4_k_m                            # download one (resumable, SHA-256 checked)
%DLLM% run  -m qwen3-30b-a3b-q4_k_m                         # run it by catalog id, repository or file path
%DLLM% pull unsloth/Qwen3.5-9B-GGUF:Q8_0                    # any supported GGUF repository on Hugging Face
%DLLM% plan -m Qwen4-35B-A3B-Q4_K_M.gguf                    # where each part will live, and the estimated speed
%DLLM% run  -m Qwen4-35B-A3B-Q4_K_M.gguf                    # interactive chat (/help lists its commands)
%DLLM% run  -m Qwen3-8B-Q4_K_M.gguf -p "Hello" --reasoning-effort off   # one prompt
%DLLM% serve -m Qwen3-30B-A3B-Q4_K_M.gguf --port 8080       # OpenAI-compatible server
```

`dllm recommend` 会按这台电脑的配置给出两个推荐：一个是能力最强、仍能跑到 5 tok/s 以上的模型；另一个是体验最好、能到 25 tok/s 以上且生成时不读硬盘的模型。`dllm pull` 默认把模型存到 `%USERPROFILE%\DirectLLM\models`（用 `--dir` 换目录）；按 Ctrl+C 可以暂停，再运行同一条命令就能断点续传。之后 `-m` 直接写模型目录里的 id 或仓库名即可。分卷 GGUF（`-00001-of-00003.gguf`）指定其中任意一卷都能加载。

服务端可以直接用 OpenAI 官方客户端调用：
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)
```

在 .NET 中使用：
```csharp
using var engine = Engine.Load(@"Qwen3-8B-Q4_K_M.gguf", new EngineOptions { ContextSize = 4096 });
using var session = engine.CreateSession();
await foreach (var piece in session.ChatAsync(messages, SamplingOptions.Qwen3NoThinking, new ChatOptions { ReasoningEffort = ReasoningEffort.Off }))
    Console.Write(piece.Text);
```

## 文档

- [`docs/reference.md`](docs/reference.md)：构建与测试、所有 CLI 命令和选项、环境变量、HTTP 接口、库 API 以及源码结构。
- [`docs/design.md`](docs/design.md)：架构、规划器、GPU kernel、MoE 缓存、实测性能和已知限制。
- [`docs/README.md`](docs/README.md)：全部文档的索引，包括 Qwen3.5 和 Qwen4 的研究笔记以及评审记录。

## 贡献性能数据

引擎目前只在一台电脑（RX 6800）上调优过，所以其他硬件上测出的数据是最有价值的贡献，尤其欢迎 NVIDIA RTX、Intel Arc、Radeon RX 7000/9000、核显和骁龙 GPU。仓库自带一个 [Claude Code](https://www.anthropic.com/claude-code) skill，可以替你完成这些工作：在 Claude Code 里打开克隆下来的仓库，运行 `/tune-for-my-hardware` 即可。它会记录你的硬件信息，按固定的流程跑基准测试，尝试配置层面的设置（调试键和按显卡区分的默认值，不改 kernel，也不改架构），然后从你的 fork 发起 pull request：某项设置有可测量的提升时，提交一个只对这类硬件生效的默认值；没有的话，就在 `docs/hardware/` 下提交一份测试报告。每次下载和长时间运行之前它都会先征得你的同意，整个过程大约需要一到三个小时。它遵循的规则见 [`.claude/skills/tune-for-my-hardware`](.claude/skills/tune-for-my-hardware/SKILL.md)。

## 现状与限制

- 目前只支持 Qwen 系列架构。
- 每个引擎同一时间只能有一个会话。
- Q4_0、Q4_1、Q5_0、Q5_1 和 BF16 还没有 GPU kernel，这些类型的层会在 CPU 上运行。
- Qwen4 的 MTP 头（投机解码）暂未启用。
