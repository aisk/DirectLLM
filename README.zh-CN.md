# DirectLLM

[![CI](https://github.com/aisk/DirectLLM/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/aisk/DirectLLM/actions/workflows/ci.yml) [![NuGet: dllm](https://img.shields.io/nuget/v/dllm?label=dllm)](https://www.nuget.org/packages/dllm) [![NuGet: DirectLLM](https://img.shields.io/nuget/v/DirectLLM?label=DirectLLM)](https://www.nuget.org/packages/DirectLLM)

[English](README.md) | 简体中文 | [日本語](README.ja.md)

DirectLLM 是一个用 C# 编写的 Windows 本地 LLM 推理引擎。它加载 GGUF 模型，可以跑在任意 D3D12 显卡上，也可以跑在 CPU 上，或者两者分摊。即使模型比显存还大，小显存的卡也能跑。提供四种形态：.NET 库、命令行工具（`dllm`）、兼容 OpenAI 和 Anthropic 接口的 HTTP 服务，以及可以常驻托盘继续提供服务的 Windows 应用。

<a href="https://apps.microsoft.com/detail/9NBG99WDNF59">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://get.microsoft.com/images/zh-cn%20light.svg">
    <img src="https://get.microsoft.com/images/zh-cn%20dark.svg" width="200" alt="从 Microsoft Store 获取">
  </picture>
</a>

![DirectLLM 应用：供编程 Agent 连接的本地服务器](docs/images/app-server.png)

## 支持范围

| 类别 | 支持情况 |
|---|---|
| **模型** | Qwen3 稠密与 MoE（`qwen3`、`qwen3moe`）；Qwen3.5 稠密与 MoE（`qwen35`、`qwen35moe`：Gated DeltaNet 混合架构）；Qwen4 MoE（`qwen4exp`：hyper-connections、QSA 稀疏注意力、n-gram embedding）；稠密的 Qwen2.5（`qwen2`）、Llama 3（`llama`）和 Granite 4.2（`granite`）；Muse Glimmer 30B（`muse-glimmer`：滑动窗口注意力，仅文本） |
| **量化类型** | CPU 与 GPU：F32、F16、BF16、Q8_0、Q4_0、Q4_1、Q5_0、Q5_1、K 系列（Q2_K 到 Q6_K）、IQ 系列（IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_NL、IQ4_XS）以及 MXFP4 |
| **LoRA 适配器** | 在运行时套用 llama.cpp 格式的 GGUF LoRA 适配器，GPU 和 CPU 均可，覆盖密集矩阵、MoE 专家和词嵌入，可同时加载多个：`--lora FILE`、`--lora-scaled FILE:SCALE`，或在桌面应用的设置中选择 |
| **图像输入** | Qwen3.5 与 Qwen4，需配合模型的 mmproj GGUF（Qwen3-VL 视觉编码器，在 GPU 或 CPU 上运行）：`dllm run --image`、对话中的 `/image`、桌面应用，以及服务端所有接口中的图像内容 |
| **投机解码** | 用模型自带的 MTP 层起草后续 token，再一次性验证（Qwen4，以及保留了该层的 Qwen3.5 GGUF）。Qwen4 默认开启，Qwen3.5 在 GPU 上默认开启，且只在实测比普通解码快时才投机 |
| **长上下文** | `--context auto` 会在不牺牲任何 GPU 层、上下文占满时解码速度仍不低于 4K 时 75%（或每个 token 最多慢 7.5 毫秒）、短对话轮次（预填充加解码）也不低于 4K 时 75% 的前提下，把上下文向模型训练长度（最多 128K）扩展：16 GB 显卡上Qwen3-8B 和 Qwen3-30B-A3B 为 16K，Qwen3.5-35B-A3B 为 64K，Qwen4-35B-A3B 为 128K。`dllm serve` 默认的 `auto:agents` 最多到 256K，条件是从零读完整个上下文预计不超过 10 分钟。KV 缓存随对话增长，从专家缓存收回显存，所以短对话保持 4K 上下文时的速度；`max` 则用到模型训练时的最大长度 |
| **内存** | 按 Windows 分配的显存预算做规划。运行中其他程序需要显存或内存时，会收缩显存和内存里的 MoE 专家缓存，等它们释放后再扩回来 |
| **模型获取** | `dllm recommend` 在这台电脑上为内置的 Qwen、Llama、Granite 和 Muse Glimmer GGUF 目录逐一做规划并推荐两个；`dllm pull` 负责下载，也可以下载 Hugging Face 上任何受支持的 GGUF 仓库 |
| **服务端** | `/v1/chat/completions`、`/v1/completions`、`/v1/responses` 以及 Anthropic 的 `/v1/messages`：SSE 流式输出、思考内容、工具调用、按 JSON schema 约束的结构化输出、按需加载模型 |
| **Windows 应用** | 支持 Markdown 和图片的对话、带推荐的模型下载、内置服务端，以及关掉窗口后仍可在托盘里继续提供服务 |
| **硬件** | 任意 D3D12 显卡（开发机为 AMD RX 6800）、支持 AVX2/FMA 的 x64 CPU、Windows 10/11 |

## 为什么做这个

- **Windows 优先，而不是顺带支持 Windows。** 大多数消费级显卡都装在 Windows 电脑里，而在 Windows 上做本地推理，通常意味着要用 WSL、装 CUDA/ROCm 工具链，或者依赖 Vulkan 移植版。DirectLLM 直接面向 Windows，因此可以针对它的内存管理器、I/O 栈（无缓冲读和重叠 I/O、内存映射文件背后的页缓存）以及线程调度做专门优化，最终以单个 .NET 应用发布，不需要安装任何 SDK。
- **Direct3D 12 几乎所有显卡都能跑。** AMD、NVIDIA、Intel（Arc 和核显）、骁龙 X 笔记本上的 Qualcomm Adreno，以及其他任何有 WDDM 驱动的 GPU 都在覆盖范围内。在 Windows 上，D3D12 是每家厂商都会随驱动提供、做认证、并为游戏专门调优的 API；当 CUDA 或 ROCm 工具链不支持某个设备时，驱动依然能保证 D3D12 可用。
- **不用 Vulkan。** Windows 上的 Vulkan 驱动质量因厂商而异，计算场景以及 Intel、Qualcomm 硬件上尤其明显。用 D3D12 就绕开了这一整类驱动 bug 和功能缺失。
- **一些没有跨平台对应物的 Direct3D 能力**，有的已经在用，有的理论上可以用上：
  - **DXGI 显存预算。** 引擎按系统给出的显存预算做规划，监听预算变更通知，并把专家缓存的驻留优先级设得比其他缓冲区低，因此其他应用占用显存时会收缩缓存，它们退出后再扩回来。借助 `SetVideoMemoryReservation` 还可以向系统预留显存。
  - **DirectStorage。** 从 NVMe 直接读到显存，并由 GPU 解压。模型大到内存放不下时，正好用来流式加载专家。
  - **统一内存。** 核显（Intel、AMD APU、骁龙）和 CPU 共用内存，用 CPU 可见的 D3D12 堆就能做到零拷贝运行。
  - **新版 Shader Model。** Wave intrinsics（已在使用）；SM 6.8 的 work graphs 可以让 MoE 路由完全留在 GPU 上，省去与 CPU 之间的往返；Shader Model 6.10 的 LinAlg 矩阵运算（2026 年 4 月起预览）可以用上新显卡里的矩阵单元。
  - **面向 NPU 的 DirectML / Windows ML。** 在 Copilot+ PC 上，可以把一部分计算交给 NPU。
  - **系统集成。** 任务管理器能按进程显示 GPU 占用。借助硬件加速 GPU 调度和进程优先级，推理可以和桌面、游戏友好地共享 GPU。共享资源和 PIX 性能分析也和普通 D3D12 应用一样可用。

## 工作原理

- **GPU。** 基于 D3D12 自研 HLSL 计算 kernel，直接读取 4-bit 和 8-bit 权重，不需要先转成 fp16 副本。处理提示词（prefill）时，可以像 llama.cpp 的 CPU 路径那样把激活量化为 int8，再用打包的 int8 点积做矩阵乘法（需要 shader model 6.4）；校准会在你的 GPU 上检查每个这样的 kernel 选择，并在最初几次加载中与普通 kernel 对比计时，保留更快的那个。DirectML 只用在实测更快的地方：它的矩阵乘法是这次校准中的候选之一，而长上下文 prefill 的注意力计算只用于自研注意力 kernel 都未覆盖的 head 布局。
- **CPU。** 每种量化类型都有 AVX2/FMA kernel，GPU 放不下的部分都由 CPU 承担。
- **三级存储：显存、内存和磁盘**（即通过内存映射直接使用 GGUF 文件本身）。规划器（`dllm plan`）根据本机实测校准的带宽，决定哪些层放到 GPU 上、显存里缓存多少个 MoE 专家。
  - **MoE 专家未命中。** 解码阶段由 CPU 直接从内存计算；预填充（prefill）阶段则上传到 GPU。
  - **混合架构模型（Qwen3.5、Qwen4）。** 会为循环状态保存检查点，因此对话可以回退并复用已有前缀。
- **投机解码。** MTP 层在 GPU 或 CPU 上起草后续 token，主干模型一次批量验证；草稿被拒时，KV 缓存和循环状态都能精确回滚，无需重新计算。
- **正确性。** logits 与 llama.cpp 逐一比对（`dllm dev parity` 和测试套件）。

详细设计见 [`docs/design.md`](docs/design.md)，主要取舍背后的实测依据见 [`docs/decisions.md`](docs/decisions.md)。

### 各层级的速度

权重每往下落一层，速度就慢一截。下面是 Qwen3-30B-A3B Q4_K_M（18.6 GB，其中 17 GB 是 MoE 专家）在开发机上的解码速度，看权重从 16 GB 显卡一路往下溢出时的变化：

| 专家放在哪里 | 解码（tok/s） | |
|---|---|---|
| 显存：16 GB 显卡上缓存了 12 GB 专家 | ~86 | ███████████████ |
| 显存加内存：8 GB 显卡上缓存较小，未命中的专家由 CPU 计算 | ~51 | █████████ |
| 内存：全部由 CPU 计算（`--debug experts=cpu`；4 GB 显卡会保留一个小缓存，约 29） | ~23 | ████ |
| 磁盘，NVMe SSD（专家可用内存 8 GB；估算） | ~10 | ██ |
| 磁盘，SATA SSD（专家可用内存 8 GB） | ~6 | █ |
| 磁盘，HDD（估算） | ~1 | ▏ |

测法与下面的性能表相同（提示词 486 个 token；换成很短的提示词时，第一行约为 77）。更小的显卡和内存是模拟出来的（`--debug hog-vram=N`、`--debug expert-arena=SIZE`）；估算值按每个 token 的读盘量（65 MiB）加上同时测得的计算耗时推算。模型能放进内存时，磁盘只影响加载；一旦解码要从磁盘读专家，速度就由磁盘决定，所以推荐 NVMe SSD。全部测量数据见 [`docs/design.md`](docs/design.md#performance-measured)。

## 性能

测试平台：RX 6800 16 GB、Ryzen 7 5700X、32 GB 内存、SATA SSD；使用默认规划和默认的投机解码（`auto`）。每个数字是预热一次之后 3 次运行的中位数：先输入 486 个 token 的英文提示词，再以贪心采样、关闭思考生成 256 个 token。单位为 token/s。

| 模型 | Prefill | 解码 |
|---|---|---|
| Qwen3-0.6B Q8_0 | ~4700 | ~294 |
| Qwen3-8B Q4_K_M | ~1060 | ~78 |
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | ~310 | ~86 |
| Qwen3.5-0.8B Q8_0 | ~4200 | ~324（不投机时 ~306） |
| Qwen3.5-9B Q4_K_M | ~980 | ~70 |
| Qwen3.5-35B-A3B Q4_K_M (22 GB) | ~252 | ~69 |
| Qwen4-35B-A3B Q4_K_M (37 GB) | ~256 | ~66（不投机时 ~57） |
| Qwen2.5-0.5B Instruct Q8_0 | ~5700 | ~400 |
| Llama 3.2 1B Instruct Q8_0 | ~4000 | ~256 |
| Granite 4.2 3B Q4_K_M | ~1740 | ~123 |
| Muse Glimmer 1.5 30B Q4_K (15.7 GB) | ~350 | ~18（`-c 4096` 时 ~22） |
| Qwen3-30B-A3B，模拟 4 GB 显存（`--debug hog-vram=12G`） | ~173 | ~29 |
| Qwen3-30B-A3B，纯 CPU | ~41 | ~14 |

测于 2026-12-22，Qwen2.5、Llama 和 Granite（2026-12-12）以及 Muse Glimmer（2026-12-30）除外。投机解码只对保留了 MTP 层的 GGUF 生效（这里是 Qwen3.5-0.8B 和 Qwen4）；测试用的 Qwen3.5-9B 文件没有这一层。

这个提示词只有一个批次，而且从空的专家缓存开始，所以上表中 MoE 模型的 prefill 受限于把专家拷到 GPU 的速度。长提示词要快得多：上下文从 8K 到 64K，Qwen4-35B-A3B 的 prefill 约 1400 token/s；Qwen3.5-35B-A3B 在 8K 约 1500，随着注意力增长，到 64K 降到约 500（`dllm dev ctxbench`）。

更多配置下的数据、具体测试条件以及 llama.cpp 的对比数据，见 [`docs/design.md`](docs/design.md#performance-measured)。

## 快速上手

从 NuGet 安装命令行工具（Windows 10/11 x64，需要 .NET 10 运行时）：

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

`dllm recommend` 会按这台电脑的配置给出两个推荐：一个是能力最强、仍能跑到 5 tok/s 以上的模型；另一个是体验最好、能到 25 tok/s 以上且生成时不读硬盘的模型。`dllm pull` 默认把模型存到 `%USERPROFILE%\DirectLLM\models`（用 `--models-dir` 换目录）；按 Ctrl+C 可以暂停，再运行同一条命令就能断点续传。之后 `-m` 直接写模型目录里的 id 或仓库名即可。分卷 GGUF（`-00001-of-00003.gguf`）指定其中任意一卷都能加载。

服务端可以直接用 OpenAI 官方客户端调用：
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:3556/v1", api_key="none")
print(client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content)
```

在 .NET 中使用 [`DirectLLM`](https://www.nuget.org/packages/DirectLLM) 包（`dotnet add package DirectLLM`）：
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

`EngineOptions` 还可以传入 `ILogger`（`Logger`，不传则不输出日志）、磁盘前缀缓存的目录（`PrefixCacheDirectory`，不传则不启用磁盘缓存），以及着色器、校准和热专家缓存的目录（`CacheDirectory`；指定后，MoE 模型加载完成后会在空闲时上传上次 VRAM 缓存中的专家，`PreloadHotExperts`）。

从源码构建需要 .NET 10 SDK：`dotnet build -c Release` 会把 `dllm.exe` 生成到 `src\DirectLLM.Cli\bin\Release\net10.0`。Windows 应用会随其他项目一起构建，用 `dotnet run --project src/DirectLLM.App -c Release` 启动。还没有模型时，它会列出适合这台电脑的推荐模型并帮你下载。

## 文档

- [`docs/app.md`](docs/app.md)：桌面应用的使用指南：首次运行、获取模型、对话、设置、服务器与托盘、日志和故障排除。
- [`docs/reference.md`](docs/reference.md)：构建与测试、所有 CLI 命令和选项、环境变量、HTTP 接口、桌面应用、库 API 以及源码结构。
- [`docs/design.md`](docs/design.md)：架构、规划器、GPU kernel、MoE 缓存、实测性能和已知限制。
- [`docs/README.md`](docs/README.md)：全部文档的索引，包括贡献指南、决策记录和路线图。

## 贡献性能数据

引擎目前只在一台电脑（RX 6800）上调优过，所以其他硬件上测出的数据是最有价值的贡献，尤其欢迎 NVIDIA RTX、Intel Arc、Radeon RX 7000/9000、核显和骁龙 GPU。仓库自带一个 [Agent Skill](https://agentskills.io)，可以替你完成这些工作：用你的编程 agent 打开克隆下来的仓库，让它运行 `tune-for-my-hardware` 这个 skill 即可（在 Claude Code、Cursor 和 GitHub Copilot 里输入 `/tune-for-my-hardware`，在 Codex 里输入 `$tune-for-my-hardware`）。Gemini CLI、Antigravity 和 OpenCode 也读取同一个目录；不过到目前为止，完整流程只在 Claude Code 里跑通过。它会记录你的硬件信息，按固定的流程跑基准测试，尝试配置层面的设置（调试键和按显卡区分的默认值，不改 kernel，也不改架构），然后从你的 fork 发起 pull request：某项设置有可测量的提升时，提交一个只对这类硬件生效的默认值；没有的话，就在 `docs/hardware/` 下提交一份测试报告。每次下载和长时间运行之前它都会先征得你的同意，整个过程大约需要一到三个小时。它遵循的规则见 [`.agents/skills/tune-for-my-hardware`](.agents/skills/tune-for-my-hardware/SKILL.md)。

## 现状与限制

- 只支持上面列出的架构；Qwen2.5、Llama 3 和 Granite 4.2 只支持稠密模型。
- Muse Glimmer 只支持文本（不支持图片，也不支持 DFlash 草稿模型）。在 16 GB 显卡上，Q4_K 文件在 4K 上下文时有一层（共 52 层）留在 CPU 上。对话超过约 7000 个 token 后，如果回退超过 4096 个 token（例如编辑较早的消息），会重新读取整个提示词。
- 不支持 IQ1_S、IQ1_M、TQ1_0、TQ2_0 和 NVFP4，使用这些类型的文件无法加载。
- 一个引擎可以有多个会话，但同一时间只跑一次前向计算；服务端一次只处理一个请求。
- 图像输入仅限 Qwen3.5 和 Qwen4，不支持视频和音频。
- 目前只在一块显卡（RX 6800）上调优过，欢迎按上文的方式贡献数据。

## 许可证

BSD 3-Clause，见 [`LICENSE`](LICENSE)；随附的第三方组件及其许可证列在 [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md)。
