using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>Where the model runs.</summary>
public enum ComputeBackend
{
    /// <summary>GPU when a hardware D3D12 adapter is available (for MoE models only when the planner's cost model
    /// says the GPU plan beats the CPU), otherwise CPU; falls back to the CPU if the GPU cannot be initialized.</summary>
    Auto,

    /// <summary>Everything on the CPU.</summary>
    Cpu,

    /// <summary>The first <see cref="EngineOptions.GpuLayers"/> layers on the GPU (all by default), the rest on the
    /// CPU. Routed experts of GPU MoE layers are resident, cached or on the CPU as planned.</summary>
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

    /// <summary>Force the expert placement of GPU MoE layers (null = planner).</summary>
    public ExpertMode? ExpertMode { get; init; }

    /// <summary>Cap on expert cache slots (0 = as many as fit).</summary>
    public int MaxExpertSlots { get; init; }

    /// <summary>Expert cache misses in decode: upload into VRAM, or compute on the CPU.</summary>
    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Upload;

    /// <summary>Expert cache misses in prefill.</summary>
    public ExpertMissPolicy PrefillMissPolicy { get; init; } = ExpertMissPolicy.Upload;
}

/// <summary>A loaded model: the memory-mapped GGUF, its tokenizer and the forward driver.
/// Sessions (each with its own KV cache) are created from it.
///
/// Thread safety: the blocks share per-model scratch (CPU thread pool, native buffers, GPU scratch, the expert cache
/// and the D3D12 command list), so every forward pass and every KV allocation/release takes <see cref="Gate"/>, an
/// engine-wide lock. Sessions may be used from different threads; their forward passes run one at a time (a
/// generation step of one session can interleave with a step of another, but never overlap it).</summary>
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
    public PlacementPlan? Placement { get; }

    /// <summary>Engine-wide lock around forward passes and KV allocation (see the class summary).</summary>
    public object Gate { get; } = new();

    /// <summary>Cumulative routed-expert statistics (expert cache hits/misses, uploads), when MoE runs on the GPU.</summary>
    public ExpertStatsSnapshot? ExpertStats
    {
        get
        {
            lock (Gate)
            {
                return Model.ExpertStats?.Snapshot();
            }
        }
    }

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
                    ExpertMode = options.ExpertMode,
                    MaxExpertSlots = options.MaxExpertSlots,
                    DecodeMissPolicy = options.DecodeMissPolicy,
                    PrefillMissPolicy = options.PrefillMissPolicy,
                    MaxBatch = options.BatchSize,
                    ContextSize = ContextSize,
                    Threads = Threads,
                    Log = log,
                };
                try
                {
                    // Auto + MoE: only when the cost model says the GPU plan is faster than the CPU.
                    bool onlyIfFaster = options.Backend == ComputeBackend.Auto && Config.IsMoe;
                    model = GpuModel.Create(File, Config, gpuOptions, out PlacementPlan placement, onlyIfFaster);
                    if (model is not null && placement.GpuLayers > 0)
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

    public Session CreateSession()
    {
        lock (Gate)
        {
            return new Session(this);
        }
    }

    public void Dispose()
    {
        Model?.Dispose();
        File.Dispose();
    }
}
