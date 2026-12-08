using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>Where the model runs.</summary>
public enum ComputeBackend
{
    /// <summary>GPU when a hardware D3D12 adapter is available and the model is dense, otherwise CPU; falls back to
    /// the CPU if the GPU cannot be initialized.</summary>
    Auto,

    /// <summary>Everything on the CPU.</summary>
    Cpu,

    /// <summary>The first <see cref="EngineOptions.GpuLayers"/> layers on the GPU (all by default), the rest on the
    /// CPU. MoE FFN blocks always stay on the CPU (attention of those layers runs on the GPU).</summary>
    Gpu,
}

public sealed record EngineOptions
{
    /// <summary>KV cache capacity per session, in tokens (clamped to the model's training context).</summary>
    public int ContextSize { get; init; } = 4096;

    /// <summary>CPU worker threads; 0 = physical cores.</summary>
    public int Threads { get; init; }

    /// <summary>Tokens per forward step during prefill.</summary>
    public int BatchSize { get; init; } = 256;

    /// <summary>Receives warnings (e.g. a chat template that does not look like ChatML). Defaults to stderr.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>CPU, GPU, or pick automatically.</summary>
    public ComputeBackend Backend { get; init; } = ComputeBackend.Auto;

    /// <summary>Layers placed on the GPU, counted from the first (like llama.cpp -ngl); -1 = all that fit. The output
    /// head runs on the GPU only when every layer does.</summary>
    public int GpuLayers { get; init; } = -1;

    /// <summary>DXGI adapter index (high-performance order); -1 = first hardware adapter.</summary>
    public int AdapterIndex { get; init; } = -1;

    /// <summary>Bytes of VRAM to occupy before loading, to simulate a smaller card (0 = none).</summary>
    public long VramHog { get; init; }
}

/// <summary>A loaded model: the memory-mapped GGUF, its tokenizer and the forward driver.
/// Sessions (each with its own KV cache) are created from it; one session runs at a time.</summary>
public sealed class Engine : IDisposable
{
    public GgufFile File { get; }
    public ModelConfig Config { get; }
    public BpeTokenizer Tokenizer { get; }
    public Transformer Model { get; }
    public EngineOptions Options { get; }
    public string? ChatTemplateSource { get; }
    public bool ChatTemplateIsChatMl { get; }
    public int ContextSize { get; }
    public int Threads { get; }

    /// <summary>The backend actually used (never Auto).</summary>
    public ComputeBackend Backend { get; }

    /// <summary>GPU placement when any layer runs on the GPU, else null.</summary>
    public GpuPlacement? Placement { get; }

    /// <summary>One-line description of where the model runs.</summary>
    public string DeviceSummary => Placement is { } p ? $"gpu ({p})" : $"cpu ({Threads} threads)";

    private Engine(string path, EngineOptions options)
    {
        Options = options;
        Action<string> log = options.Log ?? (s => Console.Error.WriteLine(s));
        File = GgufFile.Open(path);
        try
        {
            Config = ModelConfig.FromGguf(File);
            Tokenizer = BpeTokenizer.FromGguf(File);
            ChatTemplateSource = File.GetStringOrDefault("tokenizer.chat_template");
            ChatTemplateIsChatMl = ChatTemplate.LooksLikeChatMl(ChatTemplateSource);
            if (!ChatTemplateIsChatMl)
            {
                log("warning: tokenizer.chat_template does not look like ChatML; chat uses ChatML anyway");
            }
            ContextSize = Math.Clamp(options.ContextSize, 16, Config.ContextLength);
            CpuCapabilities.EnsureSupported();
            Threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;

            ComputeBackend backend = options.Backend;
            if (backend == ComputeBackend.Auto)
            {
                if (options.GpuLayers == 0 || !GpuDevice.IsHardwareAvailable())
                {
                    backend = ComputeBackend.Cpu;
                }
                else if (Config.IsMoe)
                {
                    log("note: MoE layers run on the CPU (GPU MoE is not implemented yet); use --backend gpu to put " +
                        "their attention on the GPU");
                    backend = ComputeBackend.Cpu;
                }
                else
                {
                    backend = ComputeBackend.Gpu;
                }
            }

            Transformer? model = null;
            if (backend == ComputeBackend.Gpu && options.GpuLayers != 0)
            {
                var gpuOptions = new GpuModel.Options
                {
                    GpuLayers = options.GpuLayers,
                    AdapterIndex = options.AdapterIndex,
                    VramHog = options.VramHog,
                    MaxBatch = options.BatchSize,
                    ContextSize = ContextSize,
                    Threads = Threads,
                    Log = log,
                };
                try
                {
                    model = GpuModel.Create(File, Config, gpuOptions, out GpuPlacement placement);
                    if (placement.GpuLayers > 0)
                    {
                        Placement = placement;
                    }
                }
                catch (Exception e) when (options.Backend == ComputeBackend.Auto && e is not OperationCanceledException)
                {
                    log($"warning: GPU initialization failed ({e.Message}); running on the CPU");
                    model = null;
                }
            }
            Model = model ?? CpuModel.Create(File, Config, Threads, options.BatchSize);
            Backend = Placement is null ? ComputeBackend.Cpu : ComputeBackend.Gpu;
        }
        catch
        {
            File.Dispose();
            throw;
        }
    }

    public static Engine Load(string path, EngineOptions? options = null) => new(path, options ?? new EngineOptions());

    public Session CreateSession() => new(this);

    public void Dispose()
    {
        Model?.Dispose();
        File.Dispose();
    }
}
