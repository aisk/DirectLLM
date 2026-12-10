using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>Where the model runs.</summary>
public enum ComputeDevice
{
    /// <summary>GPU when a hardware D3D12 adapter is available (for MoE models only when the planner's cost model
    /// says the GPU plan beats the CPU), otherwise CPU; falls back to the CPU if the GPU cannot be initialized.</summary>
    Auto,

    /// <summary>Everything on the CPU.</summary>
    Cpu,

    /// <summary>The first <see cref="TuningOptions.GpuLayers"/> layers on the GPU (all by default), the rest on the
    /// CPU. Routed experts of GPU MoE layers are resident, cached or on the CPU as planned.</summary>
    Gpu,
}

/// <summary>How to load a model: goals and limits. The planner and the calibration choose the mechanisms;
/// <see cref="Tuning"/> forces them (the debug keys).</summary>
public sealed record EngineOptions
{
    /// <summary>KV cache capacity per session: <see cref="ContextSize.Auto"/> (the planner picks, see there),
    /// <see cref="ContextSize.Max"/> (the model's trained length) or a token count (clamped to the trained length
    /// with a warning). The engine's <see cref="Engine.ContextSize"/> is the result; it does not change afterwards,
    /// not even when the device is rebuilt.</summary>
    public ContextSize Context { get; init; } = ContextSize.Auto;

    /// <summary>Where to run: the CPU, the GPU, or the planner's choice.</summary>
    public ComputeDevice Device { get; init; } = ComputeDevice.Auto;

    /// <summary>DXGI adapter index (high-performance order) of the GPU; null = the first hardware adapter.</summary>
    public int? AdapterIndex { get; init; }

    /// <summary>Bytes of VRAM the plan may use at most (null = what is free minus the measured reserves). The plan
    /// takes the smaller of this and the free figure; at run time the memory governor only shrinks below the plan,
    /// so the limit holds. Unlike <see cref="TuningOptions.VramHog"/> it occupies nothing.</summary>
    public long? VramLimit { get; init; }

    /// <summary>Bytes of RAM the plan may count on for weights read on the host (null = the free RAM). When the
    /// experts do not fit under it, they are read through an arena sized from what remains; for the dense weights of
    /// CPU layers it is a planning input and a warning, not an enforced cap (the page cache belongs to the OS).</summary>
    public long? RamLimit { get; init; }

    /// <summary>CPU worker threads; 0 = physical cores.</summary>
    public int Threads { get; init; }

    /// <summary>Sessions the GPU plan reserves KV cache VRAM for (each session has its own). Creating more sessions
    /// than planned works while video memory lasts; past the budget it fails with
    /// <see cref="OutOfVideoMemoryException"/>.</summary>
    public int Sessions { get; init; } = 1;

    /// <summary>After the GPU device is lost (driver reset, TDR), rebuild it on the next forward pass (or session
    /// creation) instead of failing every call; see <see cref="Engine.RecoverDevice"/>.</summary>
    public bool AutoRecoverDevice { get; init; } = true;

    /// <summary>Receives warnings (e.g. a chat template that does not look like ChatML). Defaults to stderr.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>The load's progress, from planning to the last upload (<see cref="Runtime.LoadProgress"/>), reported
    /// on the loading thread.</summary>
    public IProgress<LoadProgress>? LoadProgress { get; init; }

    /// <summary>Speculative decoding with the model's MTP layer (auto: the family's default).</summary>
    public SpeculativeOptions Speculative { get; init; } = new();

    /// <summary>Mechanism overrides (the debug keys); the defaults leave every decision to the planner.</summary>
    public TuningOptions Tuning { get; init; } = new();

    /// <summary>The vision tower (an mmproj GGUF) for image input: a path, null to use the one
    /// <c>mmproj*.gguf</c> next to the model that fits it, or <see cref="NoMmproj"/> for none.</summary>
    public string? Mmproj { get; init; }

    /// <summary><see cref="Mmproj"/> value that loads no vision tower.</summary>
    public const string NoMmproj = "none";

    /// <summary>How many tokens an image may take; it is resized to fit.</summary>
    public Vision.ImageTokenLimits ImageTokens { get; init; } = new();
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
public sealed partial class Engine : IDisposable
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
    public ComputeDevice Backend { get; private set; }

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

    /// <summary>Raised for each action of the memory governor (<see cref="Memory.MemoryEvent"/>: pages dropped or
    /// added, arena slots released under RAM pressure, warnings), on the thread that runs the forward pass while it
    /// holds the gate; a handler must not block or call into the engine. Survives device-loss rebuilds. The last
    /// events are also in <see cref="MemoryStatus"/>.</summary>
    public event Action<Memory.MemoryEvent>? MemoryEvent;

    private void WatchMemory()
    {
        if (Model.Memory is { } m)
        {
            m.Event += e => MemoryEvent?.Invoke(e);
            m.Sampled = OnMemorySample;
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
            var progress = new LoadReporter(options.LoadProgress);
            progress.Report(LoadStage.Planning, 0.02, "Planning");
            _build = ModelBuilder.Options.From(options, Config, log) with { Progress = progress };
            string? mmproj = ResolveMmproj(path, options, ChatTemplateKind, Config, log);
            _build = WithVision(_build, mmproj, options);
            Threads = _build.Threads;

            (Model, Placement) = BuildModel(options.Device, fallbackToCpu: false);
            if (options.Tuning.MemoryRebuild && Placement is not null && Model.Memory is { } governor)
            {
                _rebuild = new Memory.LayerRebuildMonitor(governor.Policy);
            }
            WatchMemory();
            ContextSize = _build.ContextSize;
            Backend = Placement is null ? ComputeDevice.Cpu : ComputeDevice.Gpu;
            if (mmproj is not null)
            {
                progress.Report(LoadStage.Vision, 0.95, "Loading the vision encoder");
            }
            LoadVision(mmproj);
            progress.Report(LoadStage.Done, 1, "Loaded");
        }
        catch
        {
            DisposeVision();
            Model?.Dispose();
            File.Dispose();
            throw;
        }
    }

    /// <summary>The resolved build options (threads resolved; the context fixed by the first build).</summary>
    private ModelBuilder.Options _build;

    /// <summary>Builds the forward driver for <paramref name="requested"/>. With <paramref name="fallbackToCpu"/>
    /// (recovery) any GPU failure falls back to the CPU, otherwise only for <see cref="ComputeDevice.Auto"/>.</summary>
    private (Transformer Model, PlacementPlan? Placement) BuildModel(ComputeDevice requested, bool fallbackToCpu)
    {
        Transformer? model = null;
        PlacementPlan? placement = null;
        if (ModelBuilder.UsesGpu(requested, Options.Tuning.GpuLayers))
        {
            try
            {
                if (FailGpuBuildForTest)
                {
                    throw new InvalidOperationException("GPU build disabled by a test");
                }
                // Auto + MoE: only when the cost model says the GPU plan is faster than the CPU.
                bool onlyIfFaster = requested == ComputeDevice.Auto && Config.IsMoe;
                model = ModelBuilder.CreateGpu(File, Config, _build, out PlacementPlan plan, onlyIfFaster);
                if (model is not null)
                {
                    _build = _build.WithContext(plan.ContextSize, plan.ContextNote);
                    placement = plan.GpuLayers > 0 ? plan : null;
                }
            }
            catch (Exception e) when ((fallbackToCpu || requested == ComputeDevice.Auto) &&
                                      e is not OperationCanceledException and not ArgumentException)
            {
                _log($"warning: GPU initialization failed ({e.Message}); running on the CPU");
                model = null;
            }
        }
        if (model is null)
        {
            _build = ModelBuilder.ResolveCpuContext(File, _build);
            model = ModelBuilder.CreateCpu(File, Config, _build);
        }
        return (model, placement);
    }

    public static Engine Load(string path, EngineOptions? options = null) => new(path, options ?? new EngineOptions());

    /// <summary>The placement <see cref="Load"/> would use, without loading weights: the same option mapping, backend
    /// choice, device probe (after the VRAM hog) and solver call. With GPU layers this is the GPU plan (whose
    /// estimates also say whether Auto would run a MoE model on the CPU instead); otherwise the CPU-only plan.</summary>
    public static PlanReport Plan(string path, EngineOptions? options = null)
    {
        options ??= new EngineOptions();
        using GgufFile file = GgufFile.Open(path);
        (IModelArchitecture arch, ModelConfig config) = ModelArchitectures.Resolve(file);
        ModelBuilder.Options build = ModelBuilder.Options.From(options, config, options.Log);
        ChatTemplateKind kind = arch.ChatTemplate(file.GetStringOrDefault("tokenizer.chat_template"));
        string? mmproj = ResolveMmproj(path, options, kind, config, options.Log ?? (_ => { }));
        build = WithVision(build, mmproj, options);
        return ModelBuilder.Plan(file, build, ModelBuilder.UsesGpu(options.Device, options.Tuning.GpuLayers));
    }

    /// <summary>The plan for <paramref name="file"/> on the given <paramref name="hardware"/> instead of a probe: no
    /// device is opened and no file is read beyond the header, so <paramref name="file"/> may be header-only
    /// (<see cref="GgufFile.FromHeaders"/>). The option mapping, context and batch choice are those of
    /// <see cref="Plan(string, EngineOptions?)"/>; DirectML attention is not probed (the plan leaves it off). A
    /// hardware without a GPU (<see cref="HardwareInfo.GpuAvailable"/> false) gets the CPU-only plan.</summary>
    public static PlanReport Plan(GgufFile file, HardwareInfo hardware, EngineOptions? options = null)
    {
        options ??= new EngineOptions();
        ModelConfig config = ModelArchitectures.ReadConfig(file);
        ModelBuilder.Options build = ModelBuilder.Options.From(options, config, options.Log);
        return ModelBuilder.PlanOn(file, build, hardware, options.Device != ComputeDevice.Cpu && options.Tuning.GpuLayers != 0);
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
    /// <see cref="DeviceRemovedException"/> until <see cref="RecoverDevice"/> is called). At the start of a turn
    /// (<paramref name="turnStart"/>: a session syncs a prompt) it also acts on a pending layer rebuild.</summary>
    internal void EnsureReady(bool turnStart = false)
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
        else if (turnStart && _rebuild?.Pending is { } request)
        {
            ConsiderRebuild(request);
        }
    }

    // ------------------------------------------------------------------ sessions and layer rebuilds

    private readonly List<WeakReference<Session>> _sessions = new();

    internal void Register(Session session)
    {
        lock (_sessions)
        {
            _sessions.Add(new WeakReference<Session>(session));
        }
    }

    internal void Unregister(Session session)
    {
        lock (_sessions)
        {
            _sessions.RemoveAll(w => !w.TryGetTarget(out Session? s) || ReferenceEquals(s, session));
        }
    }

    private List<Session> LiveSessions()
    {
        lock (_sessions)
        {
            _sessions.RemoveAll(w => !w.TryGetTarget(out _));
            var live = new List<Session>();
            foreach (WeakReference<Session> w in _sessions)
            {
                if (w.TryGetTarget(out Session? s))
                {
                    live.Add(s);
                }
            }
            return live;
        }
    }

    internal void LogWarning(string message) => _log("warning: " + message);

    private Memory.LayerRebuildMonitor? _rebuild;

    /// <summary>The layer rebuild monitor (debug key memory-rebuild; null when off or the model loaded on the CPU).</summary>
    internal Memory.LayerRebuildMonitor? LayerRebuild => _rebuild;

    /// <summary>Rebuilds of the model with another number of GPU layers under memory pressure or after it.</summary>
    public int LayerRebuilds => (_rebuild?.Fewer ?? 0) + (_rebuild?.More ?? 0);

    /// <summary>The decode speed of a finished reply: the layer rebuild's guard.</summary>
    internal void RecordDecode(GenerationStats stats)
    {
        if (_rebuild is { } r && stats.DecodeEvals >= 16 && stats.DecodeTokensPerSecond > 0)
        {
            r.Measured = stats.DecodeTokensPerSecond;
        }
    }

    private void OnMemorySample(Memory.MemorySnapshot s)
    {
        if (_rebuild is not { } r || Model.Memory is not { } governor)
        {
            return;
        }
        bool before = r.Pending is not null;
        int live = governor.Items.Where(i => i.Tier == Memory.MemoryTier.Vram).Sum(i => i.LiveUnits);
        r.OnSample(s, live, Placement?.GpuLayers ?? 0, Config.LayerCount);
        if (!before && r.Pending is { } request)
        {
            if (request.More)
            {
                _log($"memory: {request.Reason}; checking for more GPU layers at the next turn");
            }
            else
            {
                governor.Record(Memory.MemoryEventKind.Warning, s.KmtDemotedCritical ?? 0, Placement?.GpuLayers ?? 0,
                    Config.LayerCount, $"{request.Reason}; the model is rebuilt with fewer GPU layers at the next turn");
            }
        }
    }

    /// <summary>The plan for the memory <paramref name="s"/> reports free to this process if it released its model
    /// (what other processes hold, from PDH, plus an in-process VRAM hog), with <paramref name="extraReserve"/> more
    /// left free; and the usable VRAM it planned with. Null without a GPU build to plan from.</summary>
    private (PlacementPlan? Plan, ulong Usable) PlanFor(Memory.MemorySnapshot s, ulong extraReserve)
    {
        if (Model.Hardware is not { } loaded)
        {
            return (null, 0);
        }
        ulong hog = (ulong)Math.Max(0, Options.Tuning.VramHog);
        HardwareInfo hw = _build.Limit(loaded with
        {
            VramBudget = s.VramBudget > 0 ? s.VramBudget : loaded.VramBudget,
            VramUsage = hog,
            AdapterDedicatedUsed = s.OthersDedicated is { } others ? others + hog : loaded.AdapterDedicatedUsed,
            VramReserve = extraReserve > 0 ? loaded.VramMargin + extraReserve : loaded.VramReserve,
        });
        try
        {
            PlanReport report = ModelBuilder.PlanOn(File, _build, hw, gpu: true);
            return (report.Plan, hw.UsableVram);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            _log($"warning: memory: planning a layer rebuild failed ({e.Message})");
            return (null, 0);
        }
    }

    /// <summary>At the start of a turn, under the gate: plans for the memory free now and rebuilds when
    /// <see cref="Memory.MemoryPolicy.RebuildRefusal"/> has no objection.</summary>
    private void ConsiderRebuild(Memory.RebuildRequest request)
    {
        Memory.LayerRebuildMonitor monitor = _rebuild!;
        if (Placement is not { } live || Model.Memory is not { } governor)
        {
            monitor.Refused(request);
            return;
        }
        Memory.MemorySnapshot s = governor.Sample();
        (PlacementPlan? candidate, ulong usable) = PlanFor(s, 0);
        PlacementPlan? band = request.More ? PlanFor(s, monitor.Policy.RebuildMargin).Plan : null;
        string? refusal = monitor.Policy.RebuildRefusal(request.More, live.GpuLayers, candidate, band, monitor.Measured, s);
        if (refusal is not null)
        {
            monitor.Refused(request);
            _log($"memory: no layer rebuild ({request.Reason}): {refusal}");
            return;
        }
        RebuildLayers(request.More, usable, $"{request.Reason}; planned {candidate!.GpuLayers} GPU layers at " +
            $"{candidate.EstimatedTokensPerSecond:F1} tok/s" + (monitor.Measured is { } m ? $", measured {m:F1}" : ""));
    }

    /// <summary>Rebuilds the model with VRAM capped at <paramref name="vramCap"/> (0 = as free), keeping every session:
    /// each one's KV cache, recurrent states with their checkpoints, token log and draft-head cache are copied to the
    /// host, the model is released and built again (the device-loss path's build, planned against the memory free
    /// now), and the states are copied into the new model's caches on whatever devices their layers moved to. Under
    /// the gate, between forward passes. Raises a <see cref="Memory.MemoryEventKind.Rebuild"/> event.</summary>
    internal void RebuildLayers(bool more, ulong vramCap, string reason)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int before = Placement?.GpuLayers ?? 0;
        Memory.MemoryGovernor? previous = Model.Memory;
        List<Session> sessions = LiveSessions();
        foreach (Session session in sessions)
        {
            session.PrepareForRebuild();
        }
        Model.FlushDevices();
        var states = sessions.Select(x => (Session: x, State: x.SaveForRebuild())).ToList();
        long moved = states.Sum(p => p.State?.Bytes ?? 0);
        Interlocked.Increment(ref _generation);
        DisposeGpuVision();
        try
        {
            Model.Dispose();
        }
        catch (Exception e)
        {
            _log($"warning: releasing the model for a rebuild failed: {e.Message}");
        }
        ulong limit = _build.VramLimit;
        _build = _build with { VramLimit = vramCap == 0 ? limit : limit > 0 ? Math.Min(limit, vramCap) : vramCap };
        try
        {
            (Model, Placement) = BuildModel(Options.Device, fallbackToCpu: true);
        }
        finally
        {
            _build = _build with { VramLimit = limit };
        }
        if (previous is not null)
        {
            Model.Memory?.Inherit(previous);
        }
        WatchMemory();
        Backend = Placement is null ? ComputeDevice.Cpu : ComputeDevice.Gpu;
        BuildGpuVision();
        foreach ((Session session, Session.RebuildState? state) in states)
        {
            try
            {
                session.RestoreAfterRebuild(state);
            }
            catch (Exception e) when (e is not DeviceRemovedException)
            {
                _log($"warning: a session could not get a KV cache after the rebuild ({e.Message}); it starts over");
            }
        }
        _rebuild?.Rebuilt(more);
        int after = Placement?.GpuLayers ?? 0;
        string message = $"rebuilt the model with {after} of {Config.LayerCount} layers on the GPU (was {before}; " +
                         $"{reason}); moved {moved >> 20} MiB of state of {states.Count(p => p.State is not null)} " +
                         $"sessions in {sw.Elapsed.TotalSeconds:F1} s";
        if (Model.Memory is { } governor)
        {
            governor.Record(Memory.MemoryEventKind.Rebuild, (ulong)moved, after, Config.LayerCount, message);
        }
        else
        {
            _log("memory: " + message);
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
        DisposeGpuVision();
        try
        {
            Model.Dispose();
        }
        catch (Exception e)
        {
            _log($"warning: releasing the lost device failed: {e.Message}");
        }
        (Model, Placement) = BuildModel(Options.Device, fallbackToCpu: true);
        WatchMemory();
        Backend = Placement is null ? ComputeDevice.Cpu : ComputeDevice.Gpu;
        _deviceLost = false;
        BuildGpuVision();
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
            DisposeGpuVision();
            Model?.Dispose();
            DisposeVision();
            File.Dispose();
        }
    }

    internal bool IsDisposed => _disposed;
}
