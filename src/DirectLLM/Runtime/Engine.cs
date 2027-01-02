using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Storage;
using DirectLLM.Tokenizer;
using Microsoft.Extensions.Logging;

namespace DirectLLM.Runtime;

/// <summary>Where the model runs.</summary>
public enum ComputeDevice
{
    /// <summary>GPU when a hardware D3D12 adapter is available (for MoE models only when the planner's cost model
    /// says the GPU plan beats the CPU), otherwise CPU; falls back to the CPU if the GPU cannot be initialized.</summary>
    Auto,

    /// <summary>Everything on the CPU.</summary>
    Cpu,

    /// <summary>The first <see cref="DebugOptions.GpuLayers"/> layers on the GPU (all by default), the rest on the
    /// CPU. Routed experts of GPU MoE layers are resident, cached or on the CPU as planned.</summary>
    Gpu,
}

/// <summary>How the KV cache stores its values (<see cref="EngineOptions.KvType"/>).</summary>
public enum KvType
{
    /// <summary>fp16.</summary>
    F16,

    /// <summary>int8 with an fp16 scale per head.</summary>
    Q8,
}

/// <summary>How to load a model: goals and limits. The planner and the calibration choose the mechanisms;
/// <see cref="Debug"/> forces them (the debug keys).</summary>
public sealed record EngineOptions
{
    /// <summary>KV cache capacity per session: <see cref="ContextSize.Auto"/> (the planner picks, see there),
    /// <see cref="ContextSize.Max"/> (the model's trained length) or a token count (clamped to the trained length
    /// with a warning). The engine's <see cref="Engine.ContextSize"/> is the result; it does not change afterwards,
    /// not even when the device is rebuilt.</summary>
    public ContextSize Context { get; init; } = ContextSize.Auto;

    /// <summary>Where to run: the CPU, the GPU, or the planner's choice.</summary>
    public ComputeDevice Device { get; init; } = ComputeDevice.Auto;

    /// <summary>DXGI adapter index of the GPU, in the order of <c>IDXGIFactory6.EnumAdapterByGpuPreference</c> with
    /// high performance first; null = the first hardware adapter. An explicit index may name the software adapter
    /// (WARP, the Microsoft Basic Render Driver), which runs every kernel on the CPU: a device for correctness checks,
    /// not for speed. The library does not list adapters; the CLI's <c>--device warp</c> finds WARP's index.</summary>
    public int? AdapterIndex { get; init; }

    /// <summary>Bytes of VRAM the plan may use at most (null = what is free minus the measured reserves). The plan
    /// takes the smaller of this and the free figure; at run time the memory governor only shrinks below the plan,
    /// so the limit holds. Unlike <see cref="DebugOptions.VramHog"/> it occupies nothing.</summary>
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

    /// <summary>Host RAM for the prefix cache (docs/design-prefix-cache.md): a request that would replace a
    /// conversation in the KV cache parks it in RAM first, and a later request that continues it restores it instead
    /// of reading its prompt again. Null = auto (a quarter of the RAM the plan leaves free, at most 8 GiB), 0 = off,
    /// else the most bytes it holds. Without it a conversation can still be held in VRAM (<see cref="KvFirst"/>).</summary>
    public long? PrefixCacheBytes { get; init; }

    /// <summary>Keep conversations before expert speed. A long conversation stays in VRAM while a short request runs beside
    /// it in a temporary KV, which borrows expert-cache pages until it ends; and with an automatic
    /// <see cref="PrefixCacheBytes"/> parked conversations take RAM from a MoE model's experts where the plan estimates an
    /// agent's turn at most 10% slower (often nowhere, on a PC whose RAM the experts fill). Recommended for agents; on by
    /// default.</summary>
    public bool KvFirst { get; init; } = true;

    /// <summary>How the KV cache stores its values. <see cref="KvType.Q8"/> takes about half the memory per token; the
    /// most likely token differed from fp16's at fewer than 1 to about 7 of 100 positions in our measurements, depending on the model
    /// (docs/decisions.md). The speed can change either way, and DirectML attention is not used. A model whose head size
    /// is not a multiple of 64 keeps fp16, with a line in the log. fp16 by default.</summary>
    public KvType KvType { get; init; }

    /// <summary>Disk for the prefix cache (docs/design-prefix-cache.md): long prefixes (an agent's system prompt
    /// and tools, conversations that were returned to) are kept in <see cref="PrefixCacheDirectory"/> across restarts
    /// and restored instead of read again. A conversation that neither VRAM nor RAM can keep is written before another
    /// one replaces it. Null = auto (min(16 GiB, 10% of the volume's free space), off below 2 GiB), 0 = off, else the
    /// most bytes the folder holds for every model together. Needs <see cref="PrefixCacheDirectory"/>, not the RAM of
    /// <see cref="PrefixCacheBytes"/>.</summary>
    public long? PrefixCacheDiskBytes { get; init; }

    /// <summary>The most the disk tier writes in a day (UTC), to spare the SSD. Null = auto (twice
    /// <see cref="PrefixCacheDiskBytes"/>). The count is kept in <see cref="PrefixCacheDirectory"/>, so it survives a
    /// restart and covers every process on the folder. Past it only system prompts and tools are written.</summary>
    public long? PrefixCacheDiskWriteBytes { get; init; }

    /// <summary>The disk tier's folder, on any drive (the cost model guards each restore); null leaves the disk tier
    /// off. Several engines and processes may share one folder.</summary>
    public string? PrefixCacheDirectory { get; init; }

    /// <summary><see cref="PrefixCacheDirectory"/> is the host's default folder rather than one the user chose: the
    /// disk tier stays off when it is on a hard disk or a removable or network volume.</summary>
    internal bool PrefixCacheDefaultFolder { get; init; }

    /// <summary>The folder of the engine's caches: compiled shaders (<c>shaders</c>), the hardware calibration the
    /// planner reads (<c>calibration</c>) and the hot-expert lists (<c>hot-experts</c>,
    /// <see cref="PreloadHotExperts"/>). Null: <c>%LOCALAPPDATA%\DirectLLM</c>.</summary>
    public string? CacheDirectory { get; init; }

    /// <summary>Keeps the VRAM expert cache warm across loads, for a MoE model whose decode caches experts on the
    /// GPU: the experts the cache holds, most recently used first, are written to <see cref="CacheDirectory"/>
    /// (<c>hot-experts</c>, one small file per model) at unload and every few minutes of use, and after the next
    /// load they are uploaded while the engine is idle (before the first request and between requests; a forward
    /// pass never waits for them), so the first turn decodes near the warm speed instead of filling the cache
    /// through CPU misses. On by default.</summary>
    public bool PreloadHotExperts { get; init; } = true;

    /// <summary>The cache folders: those under <see cref="CacheDirectory"/>, else the process's
    /// (<see cref="CachePaths.Default"/>).</summary>
    internal CachePaths Cache => CacheDirectory is { } c ? new CachePaths(c) : CachePaths.Default;

    /// <summary>Where the GPU device caches compiled shaders (<see cref="Cache"/>).</summary>
    internal string ShaderCacheDirectory => Cache.Shaders;

    /// <summary>Where the planner reads, and the calibration and the disk tier write, the hardware calibration
    /// (<see cref="Cache"/>).</summary>
    internal string CalibrationDirectory => Cache.Calibration;

    /// <summary>What the disk tier keeps: system prompts and tools only, or conversations too (the default).</summary>
    public PrefixCache.PrefixDiskScope PrefixCacheDiskScope { get; init; } = PrefixCache.PrefixDiskScope.Conversations;

    /// <summary>After the GPU device is lost (driver reset, TDR), rebuild it on the next forward pass (or session
    /// creation) instead of failing every call; see <see cref="Engine.RecoverDevice"/>.</summary>
    public bool AutoRecoverDevice { get; init; } = true;

    /// <summary>Receives the engine's log: the plan and load (information), warnings such as a chat template that does
    /// not look like ChatML, memory and vision lines. The event id's name is the part of the engine that wrote the
    /// entry (<c>engine</c>, <c>memory</c>, <c>prefix-cache</c>, ...). Null logs nothing.</summary>
    public ILogger? Logger { get; init; }

    /// <summary>Receives the log lines as text (<c>"[warning: |error: ][source: ]message"</c>), for this repository's
    /// hosts.</summary>
    internal Action<string>? Log { get; init; }

    /// <summary>Receives the same lines as <see cref="Log"/>, typed (<see cref="EngineEvent.Parse"/>).</summary>
    internal Action<EngineEvent>? Events { get; init; }

    /// <summary><see cref="Logger"/>, <see cref="Log"/> and <see cref="Events"/> as one sink, or null when none is
    /// set.</summary>
    internal Action<string>? LogSink
    {
        get
        {
            Action<string>? log = Log;
            Action<EngineEvent>? events = Events;
            if (Logger is { } logger)
            {
                Action<EngineEvent> toLogger = e => logger.Log(e.Level switch
                {
                    EngineLogLevel.Warning => LogLevel.Warning,
                    EngineLogLevel.Error => LogLevel.Error,
                    _ => LogLevel.Information,
                }, new EventId(0, e.Source), e.Message, null, static (m, _) => m);
                events = events is null ? toLogger : events + toLogger;
            }
            return events is null ? log
                : log is null ? line => events(EngineEvent.Parse(line))
                : line =>
                {
                    log(line);
                    events(EngineEvent.Parse(line));
                };
        }
    }

    /// <summary>The load's progress, from planning to the last upload (<see cref="Runtime.LoadProgress"/>), reported
    /// on the loading thread.</summary>
    public IProgress<LoadProgress>? LoadProgress { get; init; }

    /// <summary>Speculative decoding with the model's MTP layer (auto: the family's default).</summary>
    public SpeculativeOptions Speculative { get; init; } = new();

    /// <summary>Mechanism overrides (the debug keys); the defaults leave every decision to the planner.</summary>
    internal DebugOptions Debug { get; init; } = new();

    /// <summary>The vision tower (an mmproj GGUF) for image input: a path, null to use the one
    /// <c>mmproj*.gguf</c> next to the model that fits it, or <see cref="NoMmproj"/> for none.</summary>
    public string? Mmproj { get; init; }

    /// <summary><see cref="Mmproj"/> value that loads no vision tower.</summary>
    public const string NoMmproj = "none";

    /// <summary>How many tokens an image may take; it is resized to fit.</summary>
    public Vision.ImageTokenLimits ImageTokens { get; init; } = new();

    /// <summary>LoRA adapters (llama.cpp's GGUF adapter format) applied at run time, each with its scale (llama.cpp's
    /// <c>--lora</c> / <c>--lora-scaled</c>): every targeted matrix adds scale · alpha / rank · B (A x). An adapter
    /// for another architecture or other shapes fails the load with <see cref="Adapters.LoraAdapterException"/>.</summary>
    public IReadOnlyList<Adapters.LoraSpec> Adapters { get; init; } = [];
}

/// <summary>The prefix cache's state (<see cref="Engine.PrefixCacheStatus"/>): parked conversations, their host bytes and the
/// budget.</summary>
internal sealed record PrefixCacheStatus(int Entries, long Bytes, long BudgetBytes)
{
    /// <summary>Tokens and bytes of the conversations held in VRAM beside a request's temporary KV.</summary>
    public int HeldTokens { get; init; }
    public long HeldBytes { get; init; }

    /// <summary>Whether the disk tier is on: without a budget too, conversations go there then.</summary>
    public bool Disk { get; init; }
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
    internal GgufFile File { get; }
    internal ModelConfig Config { get; }

    /// <summary>The model family: its blocks, chat template and sampling defaults.</summary>
    internal IModelArchitecture Architecture { get; }
    internal BpeTokenizer Tokenizer { get; }

    /// <summary>The forward driver. Replaced by <see cref="RecoverDevice"/>; read it under <see cref="Gate"/>.</summary>
    internal Transformer Model { get; private set; }
    public EngineOptions Options { get; }
    internal string? ChatTemplateSource { get; }
    internal bool ChatTemplateIsChatMl { get; }

    /// <summary>The chat template prompts are rendered and replies parsed with (picked by <see cref="Architecture"/>).</summary>
    internal IChatTemplate Template { get; }

    /// <summary>The name of <see cref="Template"/>.</summary>
    internal ChatTemplateKind ChatTemplateKind => Template.Kind;
    public int ContextSize { get; }
    public int Threads { get; }

    /// <summary>The model's recommended sampling settings with thinking on or off.</summary>
    public SamplingOptions DefaultSampling(bool thinking) => Architecture.DefaultSampling(thinking);

    /// <summary>Tokenizes <paramref name="text"/> for <see cref="Session.Generate"/>. With
    /// <paramref name="parseSpecial"/>, control tokens written in the text (such as &lt;|im_start|&gt;) become their
    /// ids; with <paramref name="addBos"/>, the BOS token leads when the model expects one.</summary>
    public IReadOnlyList<int> Tokenize(string text, bool parseSpecial = true, bool addBos = true) =>
        Tokenizer.Encode(text, parseSpecial, addBos && Tokenizer.AddBos);

    /// <summary>The text of <paramref name="tokens"/>; with <paramref name="special"/>, control tokens are written
    /// out.</summary>
    public string Detokenize(IEnumerable<int> tokens, bool special = true) => Tokenizer.Decode(tokens, special);

    /// <summary>The backend actually used (never Auto). May change to Cpu after device loss.</summary>
    public ComputeDevice Backend { get; private set; }

    /// <summary>GPU placement when any layer runs on the GPU, else null.</summary>
    internal PlacementPlan? Placement { get; private set; }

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
    internal int Recoveries { get; private set; }

    /// <summary>Engine-wide FIFO gate around forward passes and KV allocation (see the class summary).</summary>
    internal EngineGate Gate { get; } = new();

    /// <summary>The background work that runs while the engine is idle (the memory governor's idle check, the hot-expert
    /// preload and list write), each step under <see cref="Gate"/> as a background lease.</summary>
    internal EngineBackground Background { get; }

    /// <summary>How long stopping background work waits for it: one step's copies or a list write, far shorter.</summary>
    private static readonly TimeSpan BackgroundStopTimeout = TimeSpan.FromSeconds(10);

    /// <summary>Cumulative routed-expert statistics (expert cache hits/misses, uploads), when MoE runs on the GPU.</summary>
    internal ExpertStatsSnapshot? ExpertStats
    {
        get
        {
            using (Gate.Enter())
            {
                return _fault is null ? Model.ExpertStats?.Snapshot() : null;
            }
        }
    }

    /// <summary>One-line description of where the model runs.</summary>
    public string DeviceSummary => _fault is not null ? "faulted (no model)"
        : (Placement is { } p ? $"gpu ({p})" : $"cpu ({Threads} threads)") + (ArenaSummary is { } a ? $", {a}" : "");

    /// <summary>The host expert arena, when the experts are read through one.</summary>
    internal string? ArenaSummary
    {
        get
        {
            ExpertStore? s = _fault is null ? Model.Owned.OfType<ExpertStore>().FirstOrDefault() : null;
            return s is null ? null
                : $"expert arena {s.Arena.Slots} slots ({s.Arena.Bytes >> 20} MiB, {(s.Reader.Unbuffered ? "unbuffered" : "buffered")} SSD reads)";
        }
    }

    private Engine(string path, EngineOptions options, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        Options = options;
        Action<string> log = options.LogSink ?? (_ => { });
        Background = new EngineBackground(Gate, log: log);
        // Before the file is opened: what is free now is compared with what is free at the plan.
        using MemorySettle? settle = PlansByFreeMemory(options)
            ? new MemorySettle(() => ModelBuilder.UsesGpu(options.Device, options.Debug.GpuLayers), options.AdapterIndex ?? -1) : null;
        File = OpenModel(path);
        LoadStep step = LoadStep.Config;
        try
        {
            (Architecture, Config) = ModelArchitectures.Resolve(File);
            Config = WithKv(Config, options);
            if (KvFormats.Refusal(options.KvType, Config.HeadDim) is { } refusal)
            {
                log($"KV cache: f16 ({refusal})");
            }
            else if (Config.Kv != KvFormats.F16)
            {
                log("KV cache: q8 (int8 rows, a scale per head, rotated)");
            }
            step = LoadStep.Tokenizer;
            Tokenizer = BpeTokenizer.FromGguf(File);
            ChatTemplateSource = File.GetStringOrDefault("tokenizer.chat_template");
            ChatTemplateIsChatMl = ChatTemplate.LooksLikeChatMl(ChatTemplateSource);
            Template = Architecture.ChatTemplate(ChatTemplateSource);
            if (!Template.LooksLike(ChatTemplateSource))
            {
                log($"warning: tokenizer.chat_template does not look like the {Template.Kind} template; chat uses it anyway");
            }
            foreach (string stop in Template.StopTags)
            {
                Tokenizer.AddEog(stop);
            }
            TurnEndTokens = Template.StopTags.Select(t => Tokenizer.Encode(t, parseSpecial: true, addBos: false))
                .Where(ids => ids.Count == 1).Select(ids => ids[0]).ToHashSet();
            step = LoadStep.Cpu;
            CpuCapabilities.EnsureSupported();
            _log = log;
            var progress = new LoadReporter(options.LoadProgress);
            progress.Report(LoadStage.Planning, 0.02, "Planning");
            _build = ModelBuilder.Options.From(options, Config, log) with { Progress = progress, Cancellation = ct };
            _lora = Adapters.LoraSet.Load(options.Adapters, File, ModelArchitecture(File), log);
            _build = _build with { Lora = _lora };
            if (options.Debug.RouteTrace is { } tracePath)
            {
                _routeTrace = new RouteTraceWriter(tracePath, Config, Path.GetFileName(path), log);
                _build = _build with { RouteTrace = _routeTrace };
                log($"route trace: {_routeTrace.Path}");
            }
            step = LoadStep.Vision;
            string? mmproj = ResolveMmproj(path, options, Template, Config, log);
            _build = WithVision(_build, mmproj, options);
            Threads = _build.Threads;

            step = LoadStep.Build;
            bool CameBack(MemorySettle.Outcome? memory)
            {
                if (memory is not { Rose: true } o)
                {
                    return false;
                }
                log(MemorySettle.Describe(o));
                return true;
            }
            CameBack(settle?.Wait(ct));
            string? shortContext = null;
            _build = _build with
            {
                OnContextChosen = warning => shortContext = warning, MemoryCameBack = () => CameBack(settle?.WaitForMore(ct)),
            };
            (Model, Placement) = BuildModel(options.Device, GpuFallback.Auto);
            // Rebuilds after the load are not the load's to cancel, and do not wait.
            _build = _build with { Cancellation = default, OnContextChosen = null, MemoryCameBack = null };
            if (shortContext is not null && s_warnedShortContext.TryAdd(Path.GetFullPath(path).ToUpperInvariant(), true))
            {
                LogWarning(shortContext);
            }
            if (options.Debug.MemoryRebuild && Placement is not null && Model.Memory is { } governor)
            {
                _rebuild = new Memory.LayerRebuildMonitor(governor.Policy);
            }
            // Without a RAM budget nothing is parked: sessions still hold a conversation in VRAM and write to disk.
            ulong budget = _plannedPrefixCache ?? 0;
            bool hold = options.KvFirst && options.Debug.PrefixHold;
            if (budget > 0 || hold || WantsDiskTier(options))
            {
                PrefixStore = new PrefixStore((long)budget, new PrefixCacheOptions())
                {
                    Identity = SnapshotIdentity.Of(File, options.Adapters, Config.Kv, mmproj),
                };
                OpenDiskTier(options, mmproj);
                if (budget == 0 && !hold && DiskStore is null)
                {
                    PrefixStore = null;
                }
            }
            ContextSize = _build.ContextSize;
            Backend = Placement is null ? ComputeDevice.Cpu : ComputeDevice.Gpu;
            if (mmproj is not null)
            {
                ct.ThrowIfCancellationRequested();
                progress.Report(LoadStage.Vision, 0.95, "Loading the vision encoder");
            }
            step = LoadStep.Vision;
            LoadVision(mmproj);
            WatchMemory();
            StartHotExperts();
            progress.Report(LoadStage.Done, 1, "Loaded");
            // Last: background work may take the gate and use the device from here on, so nothing after it may touch
            // the device without the gate (the vision encoder above is built without it).
            Background.Start();
        }
        catch (Exception e)
        {
            using (Gate.Enter())
            {
                DisposeVision();
                Model?.Dispose();
            }
            _lora?.Dispose();
            _routeTrace?.Dispose();
            File.Dispose();
            if (LoadError(e, step) is { } typed)
            {
                throw typed;
            }
            throw;
        }
    }

    /// <summary>The models whose short context (<see cref="ShortContext"/>) this process has warned about: once each, as a
    /// server may load one again after every pause.</summary>
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> s_warnedShortContext = new();

    /// <summary>Whether the plan of a load leaves something to the free memory: the context, the GPU layers, or the RAM for
    /// parked conversations.</summary>
    private static bool PlansByFreeMemory(EngineOptions options) =>
        options.Context.IsAuto || options.Debug.GpuLayers is null || options.PrefixCacheBytes is null;

    /// <summary>What a load was doing when it failed (<see cref="LoadError"/>).</summary>
    private enum LoadStep
    {
        Config,
        Tokenizer,
        Cpu,
        Vision,
        Build,
    }

    /// <summary>Maps the GGUF reader's rejection of <paramref name="path"/> to <see cref="UnsupportedModelException"/>.</summary>
    private static GgufFile OpenModel(string path)
    {
        try
        {
            return GgufFile.Open(path);
        }
        catch (InvalidDataException e)
        {
            throw new UnsupportedModelException(UnsupportedModelReason.File,
                $"{Path.GetFileName(path)} is not a GGUF model the engine can read: {e.Message}", e);
        }
    }

    /// <summary>The typed exception a load throws for <paramref name="e"/>, raised during <paramref name="step"/>: the
    /// model or its vision encoder is not supported (<see cref="UnsupportedModelException"/>,
    /// <see cref="VisionUnavailableException"/>), or the plan did not fit (<see cref="ModelOutOfMemoryException"/>);
    /// null to rethrow <paramref name="e"/> as it is (typed already, cancelled, or another failure).</summary>
    private static Exception? LoadError(Exception e, LoadStep step) => e switch
    {
        UnsupportedModelException or VisionUnavailableException or ModelOutOfMemoryException or OperationCanceledException
            or Adapters.LoraAdapterException => null,
        OutOfVideoMemoryException => new ModelOutOfMemoryException(MemoryKind.Video,
            $"The model does not fit in video memory: {e.Message}", e),
        OutOfMemoryException => new ModelOutOfMemoryException(MemoryKind.System,
            $"The model does not fit in memory: {e.Message}", e),
        _ when !UnsupportedModelException.Describes(e) => null,
        _ when step == LoadStep.Vision => new VisionUnavailableException(VisionUnavailableReason.InvalidMmproj,
            $"The vision encoder cannot be used: {e.Message}", e),
        _ => UnsupportedModelException.From(e, step switch
        {
            LoadStep.Tokenizer => UnsupportedModelReason.Tokenizer,
            LoadStep.Cpu => UnsupportedModelReason.Cpu,
            _ => UnsupportedModelReason.Feature,
        }),
    };

    /// <summary>The token ids that end a turn of the chat template (its stop tags): the template marks of a prompt
    /// (<see cref="TemplateMarks"/>).</summary>
    internal IReadOnlySet<int> TurnEndTokens { get; } = new HashSet<int>();

    private double _prefillRate;

    /// <summary>The prefix cache's rates: this model's prefill rate (a moving average of prefills of 1024 tokens or
    /// more; a constant before the first of them), the upload rate, and the disk's (<see cref="PrefixRates"/>).</summary>
    internal PrefixRates PrefixRates => new(
        _prefillRate > 0 ? _prefillRate : (Placement is null ? 100 : PrefixRates.Default.PrefillTokensPerSecond),
        PrefixRates.Default.UploadBytesPerSecond,
        DiskStore?.ReadBytesPerSecond ?? 1e9,
        DiskStore?.LatencySeconds ?? 0.005);

    /// <summary>The prefix cache's disk tier (docs/design-prefix-cache.md, "Disk files"); null when it is
    /// off.</summary>
    internal DiskPrefixStore? DiskStore { get; private set; }

    private long _kvBytesPerToken, _anchorBytes;

    /// <summary>Records what a prefix of this model takes on disk (from the first session's cache layouts).</summary>
    internal void RecordPrefixLayouts(KvRowLayout[] layouts)
    {
        if (_kvBytesPerToken == 0)
        {
            _kvBytesPerToken = Math.Max(1, DiskFormat.BlockBytes(layouts, null) / PrefixChain.BlockTokens);
            _anchorBytes = layouts.Where(l => l.Kind == KvLayerKind.Recurrent).Sum(l => 4 * l.StateFloats);
        }
    }

    /// <summary>Bytes a prefix of <paramref name="tokens"/> reads from disk on this model (its KV rows and one anchor
    /// on a hybrid model); null before a session exists.</summary>
    internal long? PrefixRestoreBytes(int tokens) => _kvBytesPerToken == 0 ? null : tokens * _kvBytesPerToken + _anchorBytes;

    /// <summary>The disk tier's figures; null when it is off. Readable from any thread.</summary>
    internal PrefixDiskStatus? PrefixDiskStatus => DiskStore?.Status;

    private static bool WantsDiskTier(EngineOptions options) =>
        options.Debug.PrefixDisk && options.PrefixCacheDiskBytes != 0 && options.PrefixCacheDirectory is not null;

    /// <summary>Opens the disk tier, with or without RAM for parked conversations: its folder's salt names every prefix
    /// from now on, and entries evicted from RAM go through it (T4, <see cref="KeepEvicted"/>).</summary>
    private void OpenDiskTier(EngineOptions options, string? mmproj)
    {
        if (!WantsDiskTier(options) || PrefixStore is not { } store || options.PrefixCacheDirectory is not { } dir)
        {
            return;
        }
        if (Config.Qwen4 is { CompressRatio: > 0 and var ratio } && PrefixChain.BlockTokens % ratio != 0)
        {
            // A block of 256 positions would cut a pool of indexer keys, which the files hold whole.
            Log($"prefix-cache: the disk cache is off: this model pools {ratio} positions, which does not divide {PrefixChain.BlockTokens}");
            return;
        }
        SnapshotIdentity identity;
        try
        {
            identity = SnapshotIdentity.Of(File, options.Adapters, Config.Kv, mmproj, content: true);
        }
        catch (IOException e)
        {
            LogWarning($"prefix-cache: the disk cache is off: the model's content fingerprint failed ({e.Message})");
            return;
        }
        DiskStore = DiskPrefixStore.Open(dir, options.PrefixCacheDiskBytes, identity,
            new DiskTierOptions
            {
                CalibrationDirectory = options.CalibrationDirectory,
                MaxWriteBytesPerDay = options.Debug.PrefixDiskCap ?? options.PrefixCacheDiskWriteBytes,
                HardWriteCap = options.Debug.PrefixDiskCap is not null,
            }, Log, LogWarning,
            modelFile: System.IO.Path.GetFileName(File.Path), defaultFolder: options.PrefixCacheDefaultFolder);
        if (DiskStore is not { } disk)
        {
            return;
        }
        store.Chain = disk.Chain;
        store.AnchorFloorBytes = PrefixCache.PrefixStore.DiskAnchorBytes;
        Log($"prefix-cache: disk cache in {disk.Root} ({DiskPrefixStore.Gib(disk.BudgetBytes)} for every model, " +
            $"at most {DiskPrefixStore.MiB(disk.WriteCapBytes)} written a day" +
            (disk.ReadBytesPerSecond is { } r ? $", read {r / 1e9:F1} GB/s" : "") + ")");
        store.OnEviction = KeepEvicted;
        store.OnSuperseded = (old, longer) =>
        {
            // The write moves on instead of ending: conversations that take turns replace their copies every few seconds,
            // sooner than the write of one is due (DiskTierOptions.ReturnWriteDelaySeconds), which so keeps its time.
            if (disk.Withdraw(old.Id) is { } due)
            {
                Session.WriteFromEntry(longer, disk, PrefixRates.PrefillTokensPerSecond, due);
            }
        };
        store.QueuedBytes = () => DiskStore?.EvictedBytesQueued ?? 0;
    }

    /// <summary>Under the gate: the limits of the writes that what runs now waits for, all of them together; null outside a
    /// <see cref="WaitForWrites"/>.</summary>
    internal DiskWriteLimits? Waits { get; private set; }

    /// <summary>Under the gate: until the result is disposed, the writes of this engine share one deadline and one cost check
    /// (<see cref="DiskTierOptions.SpillSeconds"/> or <paramref name="seconds"/>, <paramref name="waits"/> what they took
    /// before), and <paramref name="ct"/> or the engine's end stops them, <paramref name="inFile"/> before the next
    /// block.</summary>
    internal WriteScope WaitForWrites(CancellationToken ct, DiskWaits waits, bool inFile, double? seconds = null)
    {
        if (DiskStore is not { } disk)
        {
            return default;
        }
        var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, DisposeToken);
        DiskWriteLimits limits = Session.Waiting(disk, linked.Token);
        var scope = new WriteScope(this, Waits, linked);
        Waits = limits with { Waits = waits, CancelInFile = inFile, Seconds = seconds ?? limits.Seconds };
        return scope;
    }

    /// <summary>Ends a <see cref="WaitForWrites"/>.</summary>
    internal readonly struct WriteScope(Engine engine, DiskWriteLimits? outer, CancellationTokenSource linked) : IDisposable
    {
        public void Dispose()
        {
            if (linked is not null)
            {
                engine.Waits = outer;
                linked.Dispose();
            }
        }
    }

    /// <summary>The triggers this engine writes to disk on (the debug key, else the scope).</summary>
    internal DiskTriggers DiskTriggersInUse => Options.Debug.PrefixDiskWrite ??
        (Options.PrefixCacheDiskScope == PrefixDiskScope.Heads ? DiskTriggers.Heads : DiskTriggers.All);

    /// <summary>The memory governor evicts: whether RAM is so short that nothing may wait for the writer, and the limits of a
    /// write on this thread, which only an idle engine does.</summary>
    private (bool Critical, DiskWriteLimits? Now)? _pressure;

    /// <summary>T4, under the gate: a parked conversation that leaves RAM is written when the rule of one that leaves VRAM
    /// says so (<see cref="Session.NotWorthWriting"/>). The writer thread does it when the budget evicts and its queue has
    /// room. Otherwise it is written now, as T6 does it, within the limits of the request that waits
    /// (<see cref="Waits"/>): RAM is short or the queue is full, so its memory has to go before what it gives way to comes.
    /// The memory governor does not stall a reply: see <see cref="EvictForRam"/>.</summary>
    private void KeepEvicted(PrefixEntry e, EvictionReason reason)
    {
        if (DiskStore is not { } disk || PrefixStore is not { } store)
        {
            return;
        }
        long bytes = e.Snapshot.Bytes; // the job must not hold the entry
        Action? released = _pressure is null ? null
            : () => Task.Run(() => // not at the writer's low priority
            {
                store.Release();
                store.NoteReleased(bytes);
            });
        // Never for a job of both kinds: an entry that the writer reads in place is over the queue's limit, so the job made
        // below, which would call it again, is not queued.
        disk.Withdraw(e.Id, released);
        if (!disk.Ready)
        {
            return;
        }
        double rate = PrefixRates.PrefillTokensPerSecond;
        if ((DiskTriggersInUse & DiskTriggers.Evicted) == 0)
        {
            return;
        }
        string? refusal;
        int onDisk = 0;
        try
        {
            if (Session.JobFor(e.Snapshot, disk, DiskTriggers.Evicted, rate, default, out refusal, Session.CapShareOf(e.Returned, disk.Options)) is { } job)
            {
                refusal = Session.NotWorthWriting(job.Length, e.Returned, rate, disk.Options);
                if (refusal is null)
                {
                    bool critical = _pressure is { Critical: true };
                    job.Released = released;
                    if ((reason == EvictionReason.OverBudget || _pressure is not null) && !critical &&
                        disk.Enqueue(job, disk.Options.EvictionQueue(store.BudgetBytes)))
                    {
                        return;
                    }
                    if (_pressure is { Now: null })
                    {
                        refusal = critical ? "RAM is critically short during a reply" : "the queue has no room, and a reply is running";
                    }
                    else
                    {
                        DiskWriteLimits limits = _pressure?.Now ?? Waits ?? Session.Waiting(disk, DisposeToken);
                        DiskWriteResult r = disk.WriteNow(job, limits);
                        (refusal, onDisk) = (r.Refusal, r.Position);
                    }
                }
            }
        }
        catch (Exception x) when (x is IOException or UnauthorizedAccessException or OutOfMemoryException or InvalidOperationException)
        {
            refusal = x.Message;
        }
        if (refusal is not null)
        {
            _log($"prefix-cache: {e.Snapshot.Length} tokens evicted from RAM are not on disk" +
                 (onDisk > 0 ? $", only the first {onDisk}" : "") + $": {refusal}");
        }
    }

    private BackgroundJob? _idleWrites;

    /// <summary>How long the engine is idle before it writes from a live cache.</summary>
    private static readonly TimeSpan IdleBeforeWrite = TimeSpan.FromSeconds(0.5);

    /// <summary>Under the gate: a session has a prefix to write once the engine is idle
    /// (<see cref="Session.WriteWhenIdle"/>). A request that arrives ends the write before its next block, and it goes on
    /// from the files written at the next idle moment.</summary>
    internal void ScheduleIdleWrites()
    {
        if (_idleWrites is { HasEnded: false })
        {
            return;
        }
        _idleWrites = new BackgroundJob("prefix-cache writes", EngineBackground.Priorities.DiskWrites, IdleBeforeWrite, _ =>
        {
            bool again = false;
            if (!_disposed && _fault is null && !_deviceLost)
            {
                using var watch = new RequestWatch(Gate);
                foreach (Session s in LiveSessions())
                {
                    again |= s.WriteWhenIdle(watch.Arrived);
                }
            }
            if (!again)
            {
                _idleWrites = null; // under the gate, so what comes next makes a new job
            }
            return again ? BackgroundStep.Again(IdleBeforeWrite) : BackgroundStep.Done;
        });
        Background.Add(_idleWrites);
    }

    private BackgroundJob? _idleRelease;

    /// <summary>How often the collection of dead copies lets the disk writes go first, <see cref="IdleBeforeWrite"/>
    /// apart.</summary>
    private const int CollectTries = 10;

    /// <summary>Under the gate: once the engine is idle after the turn, frees the parked states that left the store, mostly
    /// copies that a longer one replaced (<see cref="PrefixStore.CollectDead"/>). The collection cannot be ended, so a
    /// request that arrives during it waits for its end; it does not start while one waits. The writes from a live cache and
    /// the disk queue go first, for some tries: what the queue holds cannot be freed.</summary>
    internal void CollectDeadWhenIdle()
    {
        if (_idleRelease is { HasEnded: false } || PrefixStore is not { } s || s.DeadBytes < s.Options.ReleaseDeadBytes)
        {
            return;
        }
        int tries = 0;
        _idleRelease = new BackgroundJob("prefix-cache memory", EngineBackground.Priorities.DeadCopies, IdleBeforeWrite, _ =>
        {
            if (!_disposed && PrefixStore is { } store && store.DeadBytes >= store.Options.ReleaseDeadBytes)
            {
                if (LiveSessions().Any(l => l.InTurn) || Gate.Waiting > 0 ||
                    ((_idleWrites is { HasEnded: false } || DiskStore is { Pending: > 0 }) && ++tries < CollectTries))
                {
                    return BackgroundStep.Again(IdleBeforeWrite);
                }
                long bytes = store.DeadBytes, start = System.Diagnostics.Stopwatch.GetTimestamp();
                store.CollectDead();
                _log($"prefix-cache: collected {(bytes - store.DeadBytes) >> 20} of {bytes >> 20} MiB of entries that left RAM " +
                     $"({System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalSeconds:F2} s)");
            }
            _idleRelease = null; // under the gate, so the next park makes a new job
            return BackgroundStep.Done;
        });
        Background.Add(_idleRelease);
    }

    private bool _savedAtUnload;
    private readonly CancellationTokenSource _saveCut = new();

    /// <summary>Cuts short the writes of an unload (<see cref="SaveAtUnload"/>), under way or still to come: the user does
    /// not want to wait, or Windows ends the session. What is not saved whole then is logged. Callable from any
    /// thread.</summary>
    internal void CutSaveShort() => _saveCut.Cancel();

    /// <summary>Trigger T5 (docs/design-prefix-cache.md, "Write triggers"): writes the conversations of the open sessions,
    /// the parked ones and those queued for the disk, the most valuable first. One that T6 would write (a request returned to
    /// it, or reading it again takes 30 s) gets a quarter of the prefill it saves. The system prompts that no idle moment came
    /// for (<see cref="ScheduleIdleWrites"/>) come next and have 5 s together with the other conversations, and all of them
    /// <see cref="DiskTierOptions.UnloadTotalSeconds"/>; <see cref="Dispose"/> then gives what else is queued 5 s more.
    /// A warning names each that is not kept whole. A host that disposes its sessions before the engine calls this first;
    /// <see cref="Dispose"/> calls it when nobody did. It ends the background work for good, so the engine is only to be
    /// disposed afterwards. Does nothing without a disk tier, or the second time.</summary>
    internal void SaveAtUnload()
    {
        if (DiskStore is not { } disk || _savedAtUnload)
        {
            return;
        }
        _savedAtUnload = true;
        if (_fault is not null)
        {
            return;
        }
        bool conversations = (DiskTriggersInUse & DiskTriggers.Unload) != 0, prefixes = true;
        double rate = PrefixRates.PrefillTokensPerSecond;
        DiskTierOptions o = disk.Options;
        List<PrefixEntry> parked;
        using (Gate.Enter())
        {
            // Before anything is listed, and for good: the saves below leave the gate between two conversations, and the
            // memory governor's idle check would evict entries of the list there, or end a hold, whose write would then
            // save the current conversation in its place and whose copy in RAM no one would write. A step under way sees
            // this wait for the gate as a request and ends; what the idle writes still had to do is done below.
            if (!Background.Stop(BackgroundStopTimeout))
            {
                _log("warning: background work did not stop in time");
            }
            parked = [.. (conversations ? PrefixStore?.Entries : null) ?? []];
        }
        List<UnloadSave> left = LiveSessions().SelectMany(s => s.UnloadSaves(disk, parked)).ToList(), live = [.. left];
        foreach (PrefixEntry e in parked)
        {
            if (Session.JobFor(e.Snapshot, disk, DiskTriggers.Unload, rate, default, out _) is { } job)
            {
                left.Add(new UnloadSave(job.Length, e.Returned, limits => disk.WriteNow(job, limits))
                {
                    ContinuedBy = live.Where(l => l.Continues.Contains(e)).ToList(),
                });
            }
            else if (!e.Snapshot.NoDisk && e.Snapshot.Length >= o.MinDiskTokens)
            {
                LogWarning(DiskPrefixStore.NotSavedLine(e.Snapshot.Length, -1,
                    e.Snapshot.FromStart ? "it has no restore point" : "its first rows left the sliding window"));
            }
        }
        long start = disk.Time.GetTimestamp();
        double others = 0;
        while (true)
        {
            if (conversations)
            {
                left.AddRange(disk.TakeConversations().Select(job => // queued by the rule of T6
                    new UnloadSave(job.Length, Returned: true, limits => disk.WriteNow(job, limits))));
            }
            double Prefill(UnloadSave s) => PrefixScore.Prefill(s.Tokens, rate);
            bool Qualifies(UnloadSave s) => s.Returned || Prefill(s) >= o.SpillUnprovenSeconds;
            UnloadSave? next = left.OrderByDescending(Qualifies).ThenByDescending(s => s.Tokens).ThenByDescending(s => s.Live).FirstOrDefault();
            long from = disk.Time.GetTimestamp();
            if (prefixes && (next is null || !Qualifies(next)))
            {
                prefixes = false;
                foreach (Session s in LiveSessions().TakeWhile(_ => !_deviceLost))
                {
                    try
                    {
                        using (Gate.Enter())
                        {
                            s.WriteWhenIdle(_saveCut.Token, Math.Min(o.WaitedWriteSeconds - disk.Time.GetElapsedTime(from).TotalSeconds,
                                o.UnloadTotalSeconds - disk.Time.GetElapsedTime(start).TotalSeconds));
                        }
                    }
                    catch (Gpu.DeviceRemovedException e)
                    {
                        OnForwardFailed(e);
                    }
                    catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException or OutOfMemoryException)
                    {
                        LogWarning($"prefix-cache: a system prompt was not written to disk ({e.Message})");
                    }
                }
                if (_deviceLost)
                {
                    LiveOnesAreGone(null, "the device was lost");
                }
                others += disk.Time.GetElapsedTime(from).TotalSeconds;
                continue;
            }
            if (next is null)
            {
                return;
            }
            left.Remove(next);
            if (next.ContinuedBy.Any(l => l.SavedTo >= next.Tokens))
            {
                Log($"prefix-cache: the parked copy of {next.Tokens} tokens is not written: the conversation that continues it is on disk");
                continue;
            }
            double seconds = o.WaitedWriteSeconds - others;
            if (Qualifies(next))
            {
                seconds = Math.Max(o.WaitedWriteSeconds, o.SpillCostShare * Prefill(next));
            }
            DiskWriteResult r;
            try
            {
                double rest = o.UnloadTotalSeconds - disk.Time.GetElapsedTime(start).TotalSeconds;
                r = next.Write(new DiskWriteLimits
                {
                    Seconds = Math.Min(seconds, rest), LongestSeconds = Qualifies(next) ? rest : 0,
                    Cancellation = _saveCut.Token, AtUnload = true,
                });
            }
            catch (Gpu.DeviceRemovedException e)
            {
                LiveOnesAreGone(next, e.Message); // recorded by the session
                continue;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException or OutOfMemoryException)
            {
                r = new DiskWriteResult(0, -1, e.Message);
            }
            if (!Qualifies(next))
            {
                others += disk.Time.GetElapsedTime(from).TotalSeconds;
            }
            if (r.Refusal is not { } why)
            {
                next.SavedTo = r.Position;
                continue;
            }
            if (r.NotWorth && Prefill(next) < o.SpillUnprovenSeconds)
            {
                Log($"prefix-cache: not written to disk ({next.Tokens} tokens): {why}");
            }
            else
            {
                LogWarning(DiskPrefixStore.NotSavedLine(next.Tokens, r.Position, why));
            }
        }

        // The conversations in the caches went with the device, those in RAM did not.
        void LiveOnesAreGone(UnloadSave? first, string why)
        {
            List<UnloadSave> gone = [.. left.Where(s => s.Live)];
            left.RemoveAll(s => s.Live);
            if (first is not null)
            {
                gone.Insert(0, first);
            }
            if (gone.Count > 0)
            {
                LogWarning(gone.Count == 1 ? DiskPrefixStore.NotSavedLine(gone[0].Tokens, -1, why)
                    : $"prefix-cache: {gone.Count} conversations of {string.Join(", ", gone.Select(s => s.Tokens))} tokens were not saved whole ({why})");
            }
        }
    }

    /// <summary>T5 at dispose: the conversations, unless a host saved them already, then what else is queued for the
    /// writer.</summary>
    private void CloseDiskTier()
    {
        if (DiskStore is not { } disk)
        {
            return;
        }
        SaveAtUnload();
        disk.DropBorrowed(); // what the next load finds free must not wait for them
        disk.Close(TimeSpan.FromSeconds(disk.Options.WaitedWriteSeconds), _saveCut.Token);
    }

    /// <summary>Records a prefill of <paramref name="tokens"/> evaluated tokens in <paramref name="seconds"/>.</summary>
    internal void RecordPrefill(int tokens, double seconds)
    {
        if (tokens >= 1024 && seconds > 0)
        {
            double rate = tokens / seconds;
            _prefillRate = _prefillRate <= 0 ? rate : 0.7 * _prefillRate + 0.3 * rate;
        }
    }

    /// <summary>The prefix cache's budget the first build planned (null before it).</summary>
    private ulong? _plannedPrefixCache;

    /// <summary>The parked conversations (docs/design-prefix-cache.md); empty with a budget of 0, where sessions only hold
    /// conversations in VRAM; null when that is off too. Used under
    /// <see cref="Gate"/>; it outlives device loss and layer rebuilds (its states fit any build of this model).</summary>
    internal PrefixStore? PrefixStore { get; set; }

    /// <summary>The prefix cache's entries, bytes and budget, and what sessions hold in VRAM; null without RAM for it,
    /// nothing held and no disk tier. Readable from any thread.</summary>
    internal PrefixCacheStatus? PrefixCacheStatus
    {
        get
        {
            if (PrefixStore is not { } p)
            {
                return null;
            }
            (int tokens, long bytes) = (0, 0);
            foreach (Session s in LiveSessions())
            {
                (int t, long b) = s.Held;
                tokens += t;
                bytes += b;
            }
            return p.BudgetBytes == 0 && tokens == 0 && DiskStore is null ? null
                : new PrefixCacheStatus(p.Count, p.Bytes, p.BudgetBytes) { HeldTokens = tokens, HeldBytes = bytes, Disk = DiskStore is not null };
        }
    }

    /// <summary>The resolved build options (threads resolved; the context fixed by the first build).</summary>
    private ModelBuilder.Options _build;

    // The LoRA adapters in host memory (null: none): the backends of every build read them; the engine owns them.
    private Adapters.LoraSet? _lora;

    /// <summary>The routing trace (debug key route-trace), written by the MoE layers of every build of this engine.</summary>
    private RouteTraceWriter? _routeTrace;

    /// <summary>The model's <c>general.architecture</c>, which an adapter's must equal.</summary>
    private static string ModelArchitecture(GgufFile f) => f.GetStringOrDefault("general.architecture") ?? "";

    /// <summary>What <see cref="BuildModel"/> does when the GPU build fails.</summary>
    private enum GpuFallback
    {
        /// <summary>The CPU for <see cref="ComputeDevice.Auto"/>, else throw (the first load).</summary>
        Auto,

        /// <summary>Always the CPU.</summary>
        Cpu,

        /// <summary>Throw (the caller has a fallback of its own, <see cref="SwapModel"/>).</summary>
        Throw,
    }

    /// <summary>Builds the forward driver for <paramref name="requested"/>; <paramref name="fallback"/> says whether a
    /// GPU failure builds a CPU model instead.</summary>
    private (Transformer Model, PlacementPlan? Placement) BuildModel(ComputeDevice requested, GpuFallback fallback)
    {
        if (FailBuildsForTest > 0)
        {
            FailBuildsForTest--;
            throw new InvalidOperationException("model build failed (test)");
        }
        Transformer? model = null;
        PlacementPlan? placement = null;
        _build = WithPrefixStore(_build);
        bool fallbackToCpu = fallback == GpuFallback.Cpu || (fallback == GpuFallback.Auto && requested == ComputeDevice.Auto);
        if (ModelBuilder.UsesGpu(requested, Options.Debug.GpuLayers))
        {
            try
            {
                if (FailGpuBuildForTest)
                {
                    throw new InvalidOperationException("GPU build disabled by a test");
                }
                // Auto: only when the cost model says the GPU plan is faster than the CPU (a dense model on an
                // uncalibrated cost model keeps the GPU, PlacementPlan.AutoUsesGpu).
                bool onlyIfFaster = requested == ComputeDevice.Auto;
                model = ModelBuilder.CreateGpu(File, Config, _build, out PlacementPlan plan, onlyIfFaster);
                if (model is not null)
                {
                    _build = _build.WithPlan(plan);
                    if (plan.NoMtp)
                    {
                        _build = _build with { NoMtpNote = plan.MtpNote };
                    }
                    if (model.Hardware?.BudgetShare is { } share)
                    {
                        // The key's, or the smaller one a demoted load ended with: later builds do not try the larger again.
                        _build = _build with { Debug = _build.Debug with { VramBudgetShare = share } };
                    }
                    placement = plan.GpuLayers > 0 ? plan : null;
                    _plannedPrefixCache ??= plan.PrefixCacheBytes;
                    FitPrefixStore(plan);
                }
            }
            catch (Exception e) when (fallbackToCpu && e is not OperationCanceledException and not ArgumentException)
            {
                _log($"warning: GPU initialization failed ({e.Message}); running on the CPU");
                model = null;
            }
        }
        if (model is null)
        {
            // The CPU-only plan picks an automatic context, and at the first build the prefix cache's budget.
            PlanReport? cpu = _build.AutoContext || ((_plannedPrefixCache is null || SplitsRam) && _build.PrefixCacheBytes is null)
                ? ModelBuilder.PlanCpu(File, _build)
                : null;
            if (_build.AutoContext)
            {
                _build = _build.WithPlan(cpu!.Options, gpu: false);
            }
            _plannedPrefixCache ??= _build.PrefixCacheBytes is { } set ? (ulong)set : cpu!.Plan.PrefixCacheBytes;
            if (cpu is not null)
            {
                FitPrefixStore(cpu.Plan);
            }
            // CreateCpu plans again: beside the budget just planned.
            _build = WithPrefixStore(_build);
            model = ModelBuilder.CreateCpu(File, Config, _build);
        }
        return (model, placement);
    }

    /// <summary>Whether plans split the RAM between a MoE model's experts and an automatic budget of parked
    /// conversations (<see cref="EngineOptions.KvFirst"/>).</summary>
    private bool SplitsRam => Options.KvFirst && Config.IsMoe && _build.PrefixCacheBytes is null;

    /// <summary>Host bytes of the sessions' states while <see cref="RebuildLayers"/> replaces the model.</summary>
    private long _rebuildCopies;

    /// <summary><paramref name="build"/> with what a plan after the first needs: the load's budget of parked
    /// conversations, which it keeps and sizes the expert arena beside, and, at a rebuild, the host bytes the engine
    /// holds, so that they and the model's mapped pages do not read as RAM that is gone.</summary>
    private ModelBuilder.Options WithPrefixStore(ModelBuilder.Options build) => build with
    {
        PrefixCacheAtLoad = _plannedPrefixCache,
        RebuildHeld = Generation > 0 ? (ulong)((PrefixStore?.Bytes ?? 0) + _rebuildCopies) : null,
    };

    /// <summary>Gives the store the budget of a rebuild's <paramref name="plan"/>: less than the load's where the
    /// arena's minimum leaves less, and the load's again once the RAM is back.</summary>
    private void FitPrefixStore(PlacementPlan plan)
    {
        if (!SplitsRam || PrefixStore is not { } store || (long)plan.PrefixCacheBytes == store.BudgetBytes)
        {
            return;
        }
        _log($"prefix-cache: the rebuilt model leaves {plan.PrefixCacheBytes >> 20} MiB of RAM for parked conversations " +
             $"(was {store.BudgetBytes >> 20} MiB, {_plannedPrefixCache >> 20} MiB at the load)");
        var evicted = new List<Eviction>();
        // All of them together, also when no request's limits hold already.
        using WriteScope wait = Waits is null ? WaitForWrites(default, new DiskWaits(), inFile: true) : default;
        long freed = store.Resize((long)plan.PrefixCacheBytes, evicted);
        if (freed > 0)
        {
            store.ReturnDead();
            LogEvictions(evicted, freed, "over budget");
        }
    }

    private void LogEvictions(List<Eviction> evicted, long freed, string reason) =>
        _log($"prefix-cache: evicted {evicted.Count} {(evicted.Count == 1 ? "entry" : "entries")} " +
             $"({evicted.Sum(e => e.Tokens)} tokens, {freed >> 20} MiB): {reason}");

    /// <summary>Loads a model: reads the GGUF and its tokenizer, plans the placement, builds the layers and uploads the
    /// GPU layers' weights, then loads the vision encoder. Synchronous; <paramref name="ct"/> cancels it between layers,
    /// between upload chunks and between the steps, releasing everything loaded so far (VRAM, the host expert arena,
    /// the mapping of the file) before <see cref="OperationCanceledException"/> is thrown.</summary>
    public static Engine Load(string path, EngineOptions? options = null, CancellationToken ct = default) =>
        new(path, options ?? new EngineOptions(), ct);

    /// <summary>The placement <see cref="Load"/> would use, without loading weights: the same option mapping, backend
    /// choice, device probe (after the VRAM hog) and solver call. With GPU layers this is the GPU plan (whose
    /// estimates also say whether Auto would run a MoE model on the CPU instead); otherwise the CPU-only plan.</summary>
    internal static PlanReport Plan(string path, EngineOptions? options = null)
    {
        options ??= new EngineOptions();
        using GgufFile file = GgufFile.Open(path);
        (IModelArchitecture arch, ModelConfig config) = ModelArchitectures.Resolve(file);
        config = WithKv(config, options);
        ModelBuilder.Options build = ModelBuilder.Options.From(options, config, options.LogSink);
        IChatTemplate template = arch.ChatTemplate(file.GetStringOrDefault("tokenizer.chat_template"));
        string? mmproj = ResolveMmproj(path, options, template, config, options.LogSink ?? (_ => { }));
        build = WithVision(build, mmproj, options);
        using Adapters.LoraSet? lora = Adapters.LoraSet.Load(options.Adapters, file, ModelArchitecture(file));
        build = build with { Lora = lora };
        return ModelBuilder.Plan(file, build, ModelBuilder.UsesGpu(options.Device, options.Debug.GpuLayers));
    }

    /// <summary>The plan for <paramref name="file"/> on the given <paramref name="hardware"/> instead of a probe: no
    /// device is opened and no file is read beyond the header, so <paramref name="file"/> may be header-only
    /// (<see cref="GgufFile.FromHeaders"/>). The option mapping, context and batch choice are those of
    /// <see cref="Plan(string, EngineOptions?)"/>; DirectML attention is not probed (the plan leaves it off). A
    /// hardware without a GPU (<see cref="HardwareInfo.GpuAvailable"/> false) gets the CPU-only plan.</summary>
    internal static PlanReport Plan(GgufFile file, HardwareInfo hardware, EngineOptions? options = null)
    {
        options ??= new EngineOptions();
        ModelConfig config = WithKv(ModelArchitectures.ReadConfig(file), options);
        ModelBuilder.Options build = ModelBuilder.Options.From(options, config, options.LogSink);
        return ModelBuilder.PlanOn(file, build, hardware, options.Device != ComputeDevice.Cpu && options.Debug.GpuLayers != 0);
    }

    /// <summary>Throws when the options ask for q8 KV and for its simulation, which rewrites fp16 rows.</summary>
    internal static void CheckKvType(KvType type, DebugOptions debug)
    {
        if (type == KvType.Q8 && debug.KvSimulation != Gpu.KvSimulation.None)
        {
            throw new ArgumentException("the debug key kv-sim simulates q8 on an f16 KV cache: it cannot be used with the KV type q8");
        }
    }

    /// <summary>The config with the KV row format of the options.</summary>
    private static ModelConfig WithKv(ModelConfig config, EngineOptions options)
    {
        CheckKvType(options.KvType, options.Debug);
        return config with { Kv = KvFormats.For(options.KvType, config.HeadDim) };
    }

    internal void LogWarning(string message) => _log("warning: " + message);

    internal void Log(string line) => _log(line);

    public Session CreateSession()
    {
        using (Gate.Enter())
        {
            EnsureReady();
            return new Session(this);
        }
    }

    /// <summary>Called under <see cref="Gate"/> before a forward pass: throws if disposed or faulted
    /// (<see cref="EngineFaultedException"/>), and rebuilds a lost
    /// device when <see cref="EngineOptions.AutoRecoverDevice"/> is on (else throws
    /// <see cref="DeviceRemovedException"/> until <see cref="RecoverDevice"/> is called). At the start of a turn
    /// (<paramref name="starting"/>: the session that syncs a prompt) it also acts on a pending layer rebuild.</summary>
    internal void EnsureReady(Session? starting = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        OnForwardStarting();
        if (_fault is not null)
        {
            throw new EngineFaultedException(_fault.Message, _fault.InnerException);
        }
        if (_deviceLost)
        {
            if (!Options.AutoRecoverDevice)
            {
                throw new DeviceRemovedException("the GPU device was lost; call Engine.RecoverDevice()");
            }
            RecoverCore();
        }
        else if (starting is not null && _rebuild?.Pending is { } request)
        {
            ConsiderRebuild(request, starting);
        }
    }

    /// <summary>Cancels running forward passes, waits for them to stop (the gate), then releases the model and the
    /// file. Sessions become unusable (their calls throw <see cref="ObjectDisposedException"/>); dispose them too.
    /// Must not be called from the engine's own background work (a <see cref="MemoryEvent"/> handler): it throws
    /// there, before anything is released.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        if (Background.InStep)
        {
            throw new InvalidOperationException(
                "the engine cannot be disposed from its own background work (a memory event handler); dispose it from another thread");
        }
        _disposeCts.Cancel();
        using (Gate.Enter())
        {
            if (_disposed)
            {
                return;
            }
            CloseDiskTier();
            if (!Background.Stop(BackgroundStopTimeout))
            {
                _log("warning: background work did not stop in time");
            }
            StopHotExperts(save: true);
            _disposed = true;
            DisposeGpuVision();
            if (_fault is null)
            {
                Model.Dispose();
            }
            DisposeVision();
            _lora?.Dispose();
            _routeTrace?.Dispose();
            File.Dispose();
        }
    }

    internal bool IsDisposed => _disposed;
}
