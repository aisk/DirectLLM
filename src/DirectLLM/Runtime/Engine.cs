using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;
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

    /// <summary>After the GPU device is lost (driver reset, TDR), rebuild it on the next forward pass (or session
    /// creation) instead of failing every call; see <see cref="Engine.RecoverDevice"/>.</summary>
    public bool AutoRecoverDevice { get; init; } = true;

    /// <summary>The CPU kernels' fast-path switches of this engine (defaults from the environment).</summary>
    public CpuTuning CpuTuning { get; init; } = CpuTuning.Default;

    /// <summary>The attention switches this engine's CPU and GPU layers share (fp16 query rounding, dense QSA).</summary>
    public AttentionTuning AttentionTuning { get; init; } = AttentionTuning.Default;

    /// <summary>Speculative decoding with the model's MTP layer (auto: the family's default).</summary>
    public SpeculativeOptions Speculative { get; init; } = new();

    /// <summary>Where the weights go (GPU layers, experts, host tiers, device). The placement properties below
    /// forward to it. In one initializer, set Placement before them: <c>{ GpuLayers = 0, Placement = p }</c> throws
    /// <see cref="InvalidOperationException"/> (p would replace GpuLayers); <c>{ Placement = p, GpuLayers = 0 }</c>
    /// applies GpuLayers to p.</summary>
    public PlacementOptions Placement
    {
        get => _placement;
        init
        {
            _forwarded.ThrowIfSet(this, nameof(EngineOptions));
            _placement = value;
        }
    }

    private PlacementOptions _placement = new();
    private ForwardingMark _forwarded;

    private void Forward(PlacementOptions placement)
    {
        _placement = placement;
        _forwarded.Set(this);
    }

    /// <inheritdoc cref="PlacementOptions.GpuLayers"/>
    public int GpuLayers { get => Placement.GpuLayers; init => Forward(_placement with { GpuLayers = value }); }

    /// <inheritdoc cref="PlacementOptions.AdapterIndex"/>
    public int AdapterIndex { get => Placement.AdapterIndex; init => Forward(_placement with { AdapterIndex = value }); }

    /// <inheritdoc cref="PlacementOptions.VramHog"/>
    public long VramHog { get => Placement.VramHog; init => Forward(_placement with { VramHog = value }); }

    /// <inheritdoc cref="PlacementOptions.ExpertMode"/>
    public ExpertMode? ExpertMode { get => Placement.ExpertMode; init => Forward(_placement with { ExpertMode = value }); }

    /// <inheritdoc cref="PlacementOptions.MaxExpertSlots"/>
    public int MaxExpertSlots { get => Placement.MaxExpertSlots; init => Forward(_placement with { MaxExpertSlots = value }); }

    /// <inheritdoc cref="PlacementOptions.DecodeMissPolicy"/>
    public ExpertMissPolicy DecodeMissPolicy
    {
        get => Placement.DecodeMissPolicy;
        init => Forward(_placement with { DecodeMissPolicy = value });
    }

    /// <inheritdoc cref="PlacementOptions.PrefillMissPolicy"/>
    public ExpertMissPolicy PrefillMissPolicy
    {
        get => Placement.PrefillMissPolicy;
        init => Forward(_placement with { PrefillMissPolicy = value });
    }

    /// <inheritdoc cref="PlacementOptions.Sessions"/>
    public int Sessions { get => Placement.Sessions; init => Forward(_placement with { Sessions = value }); }

    /// <inheritdoc cref="PlacementOptions.ExpertSource"/>
    public ExpertSource ExpertSource { get => Placement.ExpertSource; init => Forward(_placement with { ExpertSource = value }); }

    /// <inheritdoc cref="PlacementOptions.RamBudget"/>
    public long RamBudget { get => Placement.RamBudget; init => Forward(_placement with { RamBudget = value }); }

    /// <inheritdoc cref="PlacementOptions.Prefetch"/>
    public PrefetchMode Prefetch { get => Placement.Prefetch; init => Forward(_placement with { Prefetch = value }); }

    /// <inheritdoc cref="PlacementOptions.PrefillStream"/>
    public PrefillStreamMode PrefillStream
    {
        get => Placement.PrefillStream;
        init => Forward(_placement with { PrefillStream = value });
    }

    /// <inheritdoc cref="PlacementOptions.DmlAttention"/>
    public DmlAttentionMode DmlAttention
    {
        get => Placement.DmlAttention;
        init => Forward(_placement with { DmlAttention = value });
    }

    /// <inheritdoc cref="PlacementOptions.DmlAttentionMinKeys"/>
    public int DmlAttentionMinKeys
    {
        get => Placement.DmlAttentionMinKeys;
        init => Forward(_placement with { DmlAttentionMinKeys = value });
    }
}

/// <summary>A loaded model: the memory-mapped GGUF, its tokenizer and the forward driver.
/// Sessions (each with its own KV cache) are created from it.
///
/// Thread safety: the blocks share per-model scratch (CPU thread pool, native buffers, GPU scratch, the expert cache
/// and the D3D12 command list), so every forward pass and every KV allocation/release takes <see cref="Gate"/>, an
/// engine-wide FIFO gate. Sessions may be used from different threads; their forward passes run one at a time, in
/// arrival order (a generation step of one session can interleave with a step of another, but never overlap it;
/// <see cref="Session.GenerateAsync"/> waits for its turn without blocking a thread).
/// <see cref="Dispose"/> cancels running forward passes and waits for the gate, so nothing in use is freed.
///
/// Device loss: when a forward pass fails with <see cref="DeviceRemovedException"/> the engine marks the device
/// lost and every session's KV cache invalid (sessions clear their token history and re-prefill on their next
/// request). <see cref="RecoverDevice"/> (called automatically before the next forward unless
/// <see cref="EngineOptions.AutoRecoverDevice"/> is off) rebuilds the GPU device and re-uploads the weights, or falls
/// back to the CPU when that fails.</summary>
public sealed class Engine : IDisposable
{
    public GgufFile File { get; }
    public ModelConfig Config { get; }

    /// <summary>The model family: its blocks, chat template and sampling defaults.</summary>
    public IModelArchitecture Architecture { get; }
    public BpeTokenizer Tokenizer { get; }

    /// <summary>The forward driver. Replaced by <see cref="RecoverDevice"/>; read it under <see cref="Gate"/>.</summary>
    public Transformer Model { get; private set; }
    public EngineOptions Options { get; }
    public string? ChatTemplateSource { get; }
    public bool ChatTemplateIsChatMl { get; }

    /// <summary>The ChatML flavour chat prompts are rendered with (picked by <see cref="Architecture"/>).</summary>
    public ChatTemplateKind ChatTemplateKind { get; }
    public int ContextSize { get; }
    public int Threads { get; }

    /// <summary>The backend actually used (never Auto). May change to Cpu after device loss.</summary>
    public ComputeBackend Backend { get; private set; }

    /// <summary>GPU placement when any layer runs on the GPU, else null.</summary>
    public PlacementPlan? Placement { get; private set; }

    /// <summary>Drafts per decode step when generation speculates with the model's MTP draft head (the model was
    /// built with one, <see cref="Transformer.Mtp"/>), else 0.</summary>
    public int SpeculativeDepth => Model.Mtp is null ? 0
        : Math.Clamp(Options.Speculative.Depth > 0 ? Options.Speculative.Depth : Architecture.DefaultSpeculativeDepth,
            1, SpeculativeOptions.MaxDepth);

    private readonly Action<string> _log;
    private readonly CancellationTokenSource _disposeCts = new();
    private bool _disposed;
    private volatile bool _deviceLost;
    private int _generation;

    /// <summary>Incremented whenever the model (and with it every KV cache) is invalidated: device loss and rebuild.
    /// Sessions compare it with the generation their KV cache was created in.</summary>
    internal int Generation => Volatile.Read(ref _generation);

    /// <summary>Cancelled when the engine is disposed: running forward passes stop at the next layer.</summary>
    internal CancellationToken DisposeToken => _disposeCts.Token;

    /// <summary>True after a forward pass hit device loss and before <see cref="RecoverDevice"/> rebuilt the model.</summary>
    public bool IsDeviceLost => _deviceLost;

    /// <summary>Number of completed device recoveries.</summary>
    public int Recoveries { get; private set; }

    /// <summary>Engine-wide FIFO gate around forward passes and KV allocation (see the class summary).</summary>
    public EngineGate Gate { get; } = new();

    /// <summary>Cumulative routed-expert statistics (expert cache hits/misses, uploads), when MoE runs on the GPU.</summary>
    public ExpertStatsSnapshot? ExpertStats
    {
        get
        {
            using (Gate.Enter())
            {
                return Model.ExpertStats?.Snapshot();
            }
        }
    }

    /// <summary>The memory signals and what the memory governor did (<see cref="Memory.MemoryGovernor"/>), with a
    /// fresh sample; null when the model has no governor or the engine is disposed. Does not wait for the gate (the
    /// server's /health reads it while a request runs).</summary>
    public Memory.MemoryStatus? MemoryStatus => _disposed ? null : Model.Memory?.Status();

    /// <summary>One-line description of where the model runs.</summary>
    public string DeviceSummary => (Placement is { } p ? $"gpu ({p})" : $"cpu ({Threads} threads)") +
                                   (ArenaSummary is { } a ? $", {a}" : "");

    /// <summary>The host expert arena, when the experts are read through one.</summary>
    public string? ArenaSummary
    {
        get
        {
            ExpertStore? s = Model.Owned.OfType<ExpertStore>().FirstOrDefault();
            return s is null ? null
                : $"expert arena {s.Arena.Slots} slots ({s.Arena.Bytes >> 20} MiB, {(s.Reader.Unbuffered ? "unbuffered" : "buffered")} SSD reads)";
        }
    }

    private Engine(string path, EngineOptions options)
    {
        Options = options;
        Action<string> log = options.Log ?? (s => Console.Error.WriteLine(s));
        File = GgufFile.Open(path);
        try
        {
            (Architecture, Config) = ModelArchitectures.Resolve(File);
            Tokenizer = BpeTokenizer.FromGguf(File);
            ChatTemplateSource = File.GetStringOrDefault("tokenizer.chat_template");
            ChatTemplateIsChatMl = ChatTemplate.LooksLikeChatMl(ChatTemplateSource);
            ChatTemplateKind = Architecture.ChatTemplate(ChatTemplateSource);
            if (!ChatTemplateIsChatMl)
            {
                log("warning: tokenizer.chat_template does not look like ChatML; chat uses ChatML anyway");
            }
            CpuCapabilities.EnsureSupported();
            _log = log;
            _build = ModelBuilder.Options.From(options, Config, log);
            ContextSize = _build.ContextSize;
            Threads = _build.Threads;

            (Model, Placement) = BuildModel(options.Backend, fallbackToCpu: false);
            Backend = Placement is null ? ComputeBackend.Cpu : ComputeBackend.Gpu;
        }
        catch
        {
            File.Dispose();
            throw;
        }
    }

    /// <summary>The resolved build options (context clamped, threads resolved, placement).</summary>
    private readonly ModelBuilder.Options _build;

    /// <summary>Builds the forward driver for <paramref name="requested"/>. With <paramref name="fallbackToCpu"/>
    /// (recovery) any GPU failure falls back to the CPU, otherwise only for <see cref="ComputeBackend.Auto"/>.</summary>
    private (Transformer Model, PlacementPlan? Placement) BuildModel(ComputeBackend requested, bool fallbackToCpu)
    {
        Transformer? model = null;
        PlacementPlan? placement = null;
        if (ModelBuilder.UsesGpu(requested, Options.GpuLayers))
        {
            try
            {
                if (FailGpuBuildForTest)
                {
                    throw new InvalidOperationException("GPU build disabled by a test");
                }
                // Auto + MoE: only when the cost model says the GPU plan is faster than the CPU.
                bool onlyIfFaster = requested == ComputeBackend.Auto && Config.IsMoe;
                model = ModelBuilder.CreateGpu(File, Config, _build, out PlacementPlan plan, onlyIfFaster);
                if (model is not null && plan.GpuLayers > 0)
                {
                    placement = plan;
                }
            }
            catch (Exception e) when ((fallbackToCpu || requested == ComputeBackend.Auto) &&
                                      e is not OperationCanceledException and not ArgumentException)
            {
                _log($"warning: GPU initialization failed ({e.Message}); running on the CPU");
                model = null;
            }
        }
        return (model ?? ModelBuilder.CreateCpu(File, Config, _build), placement);
    }

    public static Engine Load(string path, EngineOptions? options = null) => new(path, options ?? new EngineOptions());

    /// <summary>The placement <see cref="Load"/> would use, without loading weights: the same option mapping, backend
    /// choice, device probe (after the VRAM hog) and solver call. With GPU layers this is the GPU plan (whose
    /// estimates also say whether Auto would run a MoE model on the CPU instead); otherwise the CPU-only plan.</summary>
    public static PlanReport Plan(string path, EngineOptions? options = null)
    {
        options ??= new EngineOptions();
        using GgufFile file = GgufFile.Open(path);
        ModelConfig config = ModelArchitectures.ReadConfig(file);
        ModelBuilder.Options build = ModelBuilder.Options.From(options, config, options.Log);
        return ModelBuilder.Plan(file, build, ModelBuilder.UsesGpu(options.Backend, options.GpuLayers));
    }

    public Session CreateSession()
    {
        using (Gate.Enter())
        {
            EnsureReady();
            return new Session(this);
        }
    }

    /// <summary>Called under <see cref="Gate"/> before a forward pass: throws if disposed, and rebuilds a lost
    /// device when <see cref="EngineOptions.AutoRecoverDevice"/> is on (else throws
    /// <see cref="DeviceRemovedException"/> until <see cref="RecoverDevice"/> is called).</summary>
    internal void EnsureReady()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_deviceLost)
        {
            if (!Options.AutoRecoverDevice)
            {
                throw new DeviceRemovedException("the GPU device was lost; call Engine.RecoverDevice()");
            }
            RecoverCore();
        }
    }

    /// <summary>Called (inside an exception filter, under <see cref="Gate"/>) when a forward pass failed. Returns
    /// true when the failure means the device is lost; the engine then invalidates every session's KV.</summary>
    internal bool OnForwardFailed(Exception e)
    {
        if (e is DeviceRemovedException || FindGpu()?.Device.IsLost == true)
        {
            if (!_deviceLost)
            {
                _deviceLost = true;
                Interlocked.Increment(ref _generation);
                _log($"warning: GPU device lost ({e.Message}); sessions are reset");
            }
            return true;
        }
        return false;
    }

    /// <summary>Rebuilds the model after device loss: disposes the old one, creates a new GPU device and uploads
    /// the weights again (re-planning against the current budget), or falls back to the CPU if that fails. Every
    /// session's KV cache is invalidated; sessions re-prefill on their next request. Returns true if the model runs
    /// on the GPU afterwards. Does nothing (returns the current state) if the device is not lost, unless
    /// <paramref name="force"/>.</summary>
    public bool RecoverDevice(bool force = false)
    {
        using (Gate.Enter())
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_deviceLost || force)
            {
                RecoverCore();
            }
            return Placement is not null;
        }
    }

    private void RecoverCore()
    {
        Interlocked.Increment(ref _generation);
        try
        {
            Model.Dispose();
        }
        catch (Exception e)
        {
            _log($"warning: releasing the lost device failed: {e.Message}");
        }
        (Model, Placement) = BuildModel(Options.Backend, fallbackToCpu: true);
        Backend = Placement is null ? ComputeBackend.Cpu : ComputeBackend.Gpu;
        _deviceLost = false;
        Recoveries++;
        _log($"recovered from device loss: now {DeviceSummary}");
    }

    /// <summary>Test hook: makes the next GPU model build fail (to exercise the CPU fallback of recovery).</summary>
    internal bool FailGpuBuildForTest { get; set; }

    private GpuBackend? FindGpu() => Model.Owned.OfType<GpuBackend>().FirstOrDefault();

    /// <summary>Test hook: makes the GPU device behave as removed (the next forward pass fails with
    /// <see cref="DeviceRemovedException"/>). Returns false on a CPU-only engine.</summary>
    internal bool SimulateDeviceLoss()
    {
        using (Gate.Enter())
        {
            if (FindGpu() is not { } gpu)
            {
                return false;
            }
            gpu.Device.SimulateDeviceLoss();
            return true;
        }
    }

    /// <summary>Cancels running forward passes, waits for them to stop (the gate), then releases the model and the
    /// file. Sessions become unusable (their calls throw <see cref="ObjectDisposedException"/>); dispose them too.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposeCts.Cancel();
        using (Gate.Enter())
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            Model?.Dispose();
            File.Dispose();
        }
    }

    internal bool IsDisposed => _disposed;
}
