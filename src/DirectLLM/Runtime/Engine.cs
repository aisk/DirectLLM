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
    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    /// <summary>Expert cache misses in prefill.</summary>
    public ExpertMissPolicy PrefillMissPolicy { get; init; } = ExpertMissPolicy.Upload;

    /// <summary>Sessions the GPU plan reserves KV cache VRAM for. Creating more sessions than planned works while
    /// video memory lasts; past the budget it fails with <see cref="OutOfVideoMemoryException"/>.</summary>
    public int Sessions { get; init; } = 1;

    /// <summary>After the GPU device is lost (driver reset, TDR), rebuild it on the next forward pass (or session
    /// creation) instead of failing every call; see <see cref="Engine.RecoverDevice"/>.</summary>
    public bool AutoRecoverDevice { get; init; } = true;

    /// <summary>Host copy of the routed experts: the mmap (page cache), the host arena (fixed RAM budget, unbuffered
    /// SSD reads), or Auto (the planner: arena when the experts do not fit comfortably in free RAM or
    /// <see cref="RamBudget"/> is set).</summary>
    public ExpertSource ExpertSource { get; init; } = ExpertSource.Auto;

    /// <summary>Bytes of host RAM for the expert arena (0 = automatic). Simulates a machine with less RAM: the arena
    /// reads bypass the page cache, so misses really go to the SSD.</summary>
    public long RamBudget { get; init; }

    /// <summary>Advisory read-ahead of the next layer's experts into the arena (decode).</summary>
    public PrefetchMode Prefetch { get; init; } = PrefetchMode.Auto;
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
    public BpeTokenizer Tokenizer { get; }

    /// <summary>The forward driver. Replaced by <see cref="RecoverDevice"/>; read it under <see cref="Gate"/>.</summary>
    public Transformer Model { get; private set; }
    public EngineOptions Options { get; }
    public string? ChatTemplateSource { get; }
    public bool ChatTemplateIsChatMl { get; }
    public int ContextSize { get; }
    public int Threads { get; }

    /// <summary>The backend actually used (never Auto). May change to Cpu after device loss.</summary>
    public ComputeBackend Backend { get; private set; }

    /// <summary>GPU placement when any layer runs on the GPU, else null.</summary>
    public PlacementPlan? Placement { get; private set; }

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

            _log = log;
            (Model, Placement) = BuildModel(options.Backend, fallbackToCpu: false);
            Backend = Placement is null ? ComputeBackend.Cpu : ComputeBackend.Gpu;
        }
        catch
        {
            File.Dispose();
            throw;
        }
    }

    /// <summary>Builds the forward driver for <paramref name="requested"/>. With <paramref name="fallbackToCpu"/>
    /// (recovery) any GPU failure falls back to the CPU, otherwise only for <see cref="ComputeBackend.Auto"/>.</summary>
    private (Transformer Model, PlacementPlan? Placement) BuildModel(ComputeBackend requested, bool fallbackToCpu)
    {
        EngineOptions options = Options;
        ComputeBackend backend = requested;
        if (backend == ComputeBackend.Auto)
        {
            backend = options.GpuLayers == 0 || !GpuDevice.IsHardwareAvailable() ? ComputeBackend.Cpu : ComputeBackend.Gpu;
        }

        Transformer? model = null;
        PlacementPlan? placement = null;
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
                Sessions = Math.Max(1, options.Sessions),
                Log = _log,
                ExpertSource = options.ExpertSource,
                RamBudget = options.RamBudget,
                Prefetch = options.Prefetch,
            };
            try
            {
                if (FailGpuBuildForTest)
                {
                    throw new InvalidOperationException("GPU build disabled by a test");
                }
                // Auto + MoE: only when the cost model says the GPU plan is faster than the CPU.
                bool onlyIfFaster = requested == ComputeBackend.Auto && Config.IsMoe;
                model = GpuModel.Create(File, Config, gpuOptions, out PlacementPlan plan, onlyIfFaster);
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
        return (model ?? CpuModel.Create(File, Config, Threads, options.BatchSize, CpuExpertStore), placement);
    }

    /// <summary>The host expert arena of a CPU-only MoE model, when the planner (or the options) choose it.</summary>
    private ExpertStore? CpuExpertStore(CpuBackend cpu)
    {
        EngineOptions o = Options;
        if (o.ExpertSource == ExpertSource.Mmap)
        {
            return null;
        }
        PlacementPlan plan = PlacementSolver.Solve(ModelInventory.FromGguf(File), HardwareInfo.Probe(null, Threads, File.Path),
            new PlanOptions
            {
                GpuLayers = 0,
                ContextSize = ContextSize,
                MaxBatch = o.BatchSize,
                ExpertSource = o.ExpertSource,
                RamBudget = o.RamBudget,
            });
        return plan.ExpertSource == ExpertSource.Arena
            ? GpuModel.CreateStore(File, Config, plan, o.Prefetch, cpu, _log)
            : null;
    }

    public static Engine Load(string path, EngineOptions? options = null) => new(path, options ?? new EngineOptions());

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
