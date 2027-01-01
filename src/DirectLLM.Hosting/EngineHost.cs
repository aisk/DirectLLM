using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using DirectLLM.Gguf;
using DirectLLM.Hosting.Chat;
using DirectLLM.Hosting.Chat.Tools;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting;

public sealed record EngineHostOptions
{
    /// <summary>The load options (context, device, limits). <see cref="EngineOptions.Log"/> is the host's.</summary>
    public EngineOptions Engine { get; init; } = new();

    /// <summary>Jobs that may wait while one runs before the server answers 503 (the app's own turns are never
    /// refused).</summary>
    public int MaxQueue { get; init; } = 16;

    /// <summary>Loads a model (tests replace it): the path, the options with the host's log, a token cancelled when
    /// the host is disposed.</summary>
    public Func<string, EngineOptions, CancellationToken, Engine> Load { get; init; } = (path, options, ct) => Runtime.Engine.Load(path, options, ct);

    /// <summary>Calibrates before the first load on this machine (<see cref="AutoCalibration.Ensure"/>; tests replace
    /// it). Returns whether it measured.</summary>
    public Func<EngineOptions, string?, Action<string>, bool> Calibrate { get; init; } =
        (options, path, log) => AutoCalibration.Ensure(options, path, log);

    /// <summary>Every line the engine and the host report (null: none).</summary>
    public Action<string>? Log { get; init; }
}

/// <summary>The app's engine (docs/design-app.md, "One engine, loaded on demand"): the model in use, loaded on demand
/// and at most one at a time, and the one job queue that chat turns and the HTTP server share, so a load, a calibration
/// and a generation never overlap and requests run in arrival order. It is the server's <see cref="IEngineSource"/>:
/// give <see cref="Queue"/> to the server as well.
///
/// Changing the model in use takes effect at once for new jobs; the old model is released by a job of its own, so a
/// generation that is running keeps it until it ends.</summary>
internal sealed class EngineHost : IEngineHost, IEngineSource, IAsyncDisposable
{
    private readonly EngineHostOptions _options;
    private readonly Lock _lock = new();
    private readonly CancellationTokenSource _disposed = new();
    private readonly List<LoadedModel> _retired = [];
    private string? _path;
    private LoadedModel? _model;
    private string? _modelPath;
    private LoadSummary? _summary;
    private Task<LoadedModel>? _loading;
    private string? _loadingPath;
    private bool _calibrating;
    private bool _calibratingAlone;
    private string? _status;

    /// <summary>The models being released, what the last of them says it is saving, and whether saving is cut short.</summary>
    private readonly List<LoadedModel> _releasing = new();
    private string? _saving;
    private bool _cutSave;
    private double? _loadFraction;

    public double? LoadFraction
    {
        get
        {
            lock (_lock)
            {
                return _loadFraction;
            }
        }
    }

    /// <summary>Reports on the reporting thread (Progress&lt;T&gt; would post to a context).</summary>
    private sealed class Reporter(Action<LoadProgress> report) : IProgress<LoadProgress>
    {
        public void Report(LoadProgress value) => report(value);
    }
    private string? _error;
    private string? _errorPath;
    private int _turns;

    public EngineHost(EngineHostOptions? options = null)
    {
        _options = options ?? new EngineHostOptions();
        Queue = new InferenceQueue<IEngineSource>(this, _options.MaxQueue);
    }

    /// <summary>The job queue (give it to the server so its requests and the chat turns share it).</summary>
    public InferenceQueue<IEngineSource> Queue { get; }

    public event Action? Changed;

    public event Action<Runtime.Memory.MemoryEvent>? MemoryEvent;

    public Func<string, EngineOptions>? OptionsFor { get; set; }

    /// <summary>The load options of <paramref name="path"/>: <see cref="OptionsFor"/>, else the host's.</summary>
    private EngineOptions EngineOptionsOf(string path) => OptionsFor?.Invoke(path) ?? _options.Engine;

    public int Pending => Queue.Waiting + (Queue.Busy ? 1 : 0);

    public MemoryReading ReadMemory() =>
        Current?.Engine is { } e ? MemoryReading.From(e.MemoryStatus, e.PrefixCacheStatus) : MemoryReading.From(null);

    public Task<bool> CalibrateAsync(CancellationToken ct = default)
    {
        var result = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        Queue.Enqueue((_, jct) =>
        {
            void Log(string line)
            {
                _options.Log?.Invoke(line);
                lock (_lock)
                {
                    _status = line;
                }
                Raise();
            }
            lock (_lock)
            {
                _calibratingAlone = true;
                _status = null;
            }
            Raise();
            try
            {
                jct.ThrowIfCancellationRequested();
                EngineOptions options = (ModelPath is { } p ? EngineOptionsOf(p) : _options.Engine) with { Log = Log };
                result.TrySetResult(_options.Calibrate(options, ModelPath, Log));
            }
            catch (Exception e)
            {
                result.TrySetException(e);
            }
            finally
            {
                lock (_lock)
                {
                    _calibratingAlone = false;
                    _status = null;
                }
                Raise();
            }
            return Task.CompletedTask;
        }, ct, out Task done, out _);
        _ = done.ContinueWith(t =>
        {
            if (t.IsCanceled)
            {
                result.TrySetCanceled(ct);
            }
            else if (t.IsFaulted)
            {
                result.TrySetException(t.Exception!.InnerExceptions);
            }
        }, TaskScheduler.Default);
        return result.Task;
    }

    /// <summary>Loads completed (tests).</summary>
    public int Loads { get; private set; }

    public string? ModelPath
    {
        get
        {
            lock (_lock)
            {
                return _path;
            }
        }
    }

    public string? ModelId => ModelPath is { } p ? GgufFile.ModelName(p) : null;

    public HostState State => StateOf(calibration: true);

    /// <summary>The state; with <paramref name="calibration"/>, a calibration that runs on its own (before the first
    /// recommendation) shows as <see cref="HostState.Calibrating"/>.</summary>
    private HostState StateOf(bool calibration)
    {
        {
            lock (_lock)
            {
                if (_calibratingAlone && calibration)
                {
                    return HostState.Calibrating;
                }
                if (_path is null)
                {
                    return HostState.NoModel;
                }
                if (_model is not null && _modelPath == _path)
                {
                    return _turns > 0 ? HostState.Generating : HostState.Ready;
                }
                if (_loading is not null && _loadingPath == _path)
                {
                    return _calibrating ? HostState.Calibrating : HostState.Loading;
                }
                return _error is not null && _errorPath == _path ? HostState.Failed : HostState.Unloaded;
            }
        }
    }

    EngineState IEngineSource.State => StateOf(calibration: false) switch
    {
        HostState.NoModel => EngineState.NoModel,
        HostState.Unloaded => EngineState.Unloaded,
        HostState.Calibrating or HostState.Loading => EngineState.Loading,
        HostState.Failed => EngineState.Failed,
        _ => EngineState.Ready,
    };

    public string? Status
    {
        get
        {
            lock (_lock)
            {
                return _status;
            }
        }
    }

    public string? LoadError
    {
        get
        {
            lock (_lock)
            {
                return _errorPath == _path ? _error : null;
            }
        }
    }

    public LoadSummary? Loaded
    {
        get
        {
            lock (_lock)
            {
                return _model is not null && _modelPath == _path ? _summary : null;
            }
        }
    }

    /// <summary>The loaded model in use, or null; never loads.</summary>
    public LoadedModel? Current
    {
        get
        {
            lock (_lock)
            {
                return _model is not null && _modelPath == _path ? _model : null;
            }
        }
    }

    private void Raise() => Changed?.Invoke();

    public Task UseAsync(string? path)
    {
        lock (_lock)
        {
            if (_path == path)
            {
                return Task.CompletedTask;
            }
            _path = path;
            if (_model is not null && _modelPath != path)
            {
                _retired.Add(_model);
                _model = null;
                _summary = null;
            }
        }
        Raise();
        return Release(all: false);
    }

    public Task UnloadAsync() => Release(all: true);

    /// <summary>Disposes the retired models (and with <paramref name="all"/> the current one) in a job of its own, so
    /// the job that is running keeps the model it uses.</summary>
    private Task Release(bool all)
    {
        Queue.Enqueue(async (_, _) =>
        {
            Task? loading;
            lock (_lock)
            {
                loading = _loading;
            }
            if (loading is not null)
            {
                await loading.ContinueWith(_ => { }, TaskScheduler.Default).ConfigureAwait(false);
            }
            List<LoadedModel> release;
            lock (_lock)
            {
                release = [.. _retired];
                _retired.Clear();
                if (all && _model is not null)
                {
                    release.Add(_model);
                    _model = null;
                    _summary = null;
                }
            }
            Dispose(release);
            if (release.Count > 0)
            {
                Raise();
            }
        }, CancellationToken.None, out Task done, out _);
        return done;
    }

    /// <summary>Releases models, which first save their conversations to the disk prefix cache
    /// (<see cref="Engine.SaveAtUnload"/>, up to about 65 s a model): <see cref="Saving"/> says so meanwhile.</summary>
    private void Dispose(List<LoadedModel> models)
    {
        lock (_lock)
        {
            _releasing.AddRange(models);
            if (_cutSave)
            {
                models.ForEach(m => m.Engine.CutSaveShort());
            }
        }
        foreach (LoadedModel m in models)
        {
            m.Dispose();
            lock (_lock)
            {
                _releasing.Remove(m);
                _saving = null;
            }
        }
    }

    public string? Saving
    {
        get
        {
            lock (_lock)
            {
                return _saving;
            }
        }
    }

    /// <summary>Cuts short what a release saves, now and from here on: the host goes away and nobody wants to wait.</summary>
    public void CutSaveShort()
    {
        lock (_lock)
        {
            _cutSave = true;
            _releasing.ForEach(m => m.Engine.CutSaveShort());
        }
    }

    public Task LoadAsync(CancellationToken ct = default)
    {
        Queue.Enqueue(async (_, jct) => await GetAsync(jct).ConfigureAwait(false), ct, out Task done, out _);
        return done;
    }

    public async ValueTask<LoadedModel> GetAsync(CancellationToken ct)
    {
        while (true)
        {
            Task<LoadedModel> loading;
            bool mine;
            lock (_lock)
            {
                ObjectDisposedException.ThrowIf(_disposed.IsCancellationRequested, this);
                if (_path is null)
                {
                    throw new ModelUnavailableException("no_model", "No model is in use; choose one in DirectLLM");
                }
                if (_model is not null && _modelPath == _path)
                {
                    return _model;
                }
                if (_model is not null)
                {
                    _retired.Add(_model);
                    _model = null;
                    _summary = null;
                }
                mine = _loading is null;
                if (mine)
                {
                    string path = _path;
                    _loadingPath = path;
                    _error = null;
                    _errorPath = null;
                    _status = null;
                    _loading = Task.Run(() => Load(path));
                }
                loading = _loading!;
            }
            if (mine)
            {
                Raise();
            }
            try
            {
                LoadedModel m = await loading.WaitAsync(ct).ConfigureAwait(false);
                lock (_lock)
                {
                    if (ReferenceEquals(m, _model) && _modelPath == _path)
                    {
                        return m;
                    }
                }
                // A load of a model that is no longer in use: load the one that is.
            }
            catch (ModelUnavailableException) when (ModelPathOf(loading) != ModelPath)
            {
                // The failed load was of a model no longer in use.
            }
        }
    }

    private string? ModelPathOf(Task<LoadedModel> loading)
    {
        lock (_lock)
        {
            return ReferenceEquals(loading, _loading) ? _loadingPath : _errorPath;
        }
    }

    private LoadedModel Load(string path)
    {
        Engine? engine = null;
        void Log(string line)
        {
            _options.Log?.Invoke(line);
            lock (_lock)
            {
                _status = line;
                if (_releasing.Count > 0 && line.StartsWith(DiskPrefixStore.SavingPrefix, StringComparison.Ordinal))
                {
                    _saving = line[DiskPrefixStore.LogPrefix.Length..];
                }
            }
            Raise();
        }
        try
        {
            EngineOptions options = EngineOptionsOf(path) with
            {
                Log = Log,
                LoadProgress = new Reporter(p =>
                {
                    lock (_lock)
                    {
                        _loadFraction = p.Fraction;
                    }
                    Raise();
                }),
            };
            lock (_lock)
            {
                _calibrating = true;
            }
            try
            {
                _options.Calibrate(options, path, Log);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                Log($"warning: calibration failed ({e.Message})");
            }
            finally
            {
                lock (_lock)
                {
                    _calibrating = false;
                }
                Raise();
            }
            _disposed.Token.ThrowIfCancellationRequested();
            var sw = Stopwatch.StartNew();
            engine = _options.Load(path, options, _disposed.Token);
            engine.MemoryEvent += e => MemoryEvent?.Invoke(e);
            var model = new LoadedModel(engine, ownsEngine: true);
            LoadSummary summary = LoadSummary.From(engine, sw.Elapsed);
            foreach (string line in summary.Lines())
            {
                _options.Log?.Invoke(line);
            }
            lock (_lock)
            {
                if (_path == path)
                {
                    _model = model;
                    _modelPath = path;
                    _summary = summary;
                    _lastContext = (path, GoalOf(options), engine.ContextSize, engine.Config.Kv.Name);
                }
                else
                {
                    _retired.Add(model);
                }
                _loading = null;
                _loadingPath = null;
                _status = null;
                _loadFraction = null;
                Loads++;
            }
            Raise();
            return model;
        }
        catch (Exception e)
        {
            engine?.Dispose();
            lock (_lock)
            {
                _loading = null;
                _loadingPath = null;
                _status = null;
                _loadFraction = null;
                _error = e.Message;
                _errorPath = path;
            }
            Raise();
            throw new ModelUnavailableException("model_load_failed", $"Loading {GgufFile.ModelName(path)} failed: {e.Message}", e);
        }
    }

    public Task<PlanSummary> PlanAsync(string path, CancellationToken ct = default) =>
        Task.Run(() =>
        {
            EngineOptions options = EngineOptionsOf(path) with { Log = null };
            PlanSummary plan = PlanSummary.Plan(path, options);
            Remember(path, GoalOf(options), plan.ContextSize, plan.KvName);
            return plan;
        }, ct);

    /// <summary>The last context a plan or a load gave: the path, the goal it was chosen by, the token count and the
    /// KV type of the model.</summary>
    private (string Path, (string, bool, KvType) Goal, int Size, string Kv)? _lastContext;

    /// <summary>What a context was chosen by: the goal, whether conversations come first, which moves the goals for
    /// agents, and the KV type asked for, whose rows decide what fits.</summary>
    private static (string, bool, KvType) GoalOf(EngineOptions options) =>
        (options.Context.ToString(), options.KvFirst, options.KvType);

    private void Remember(string path, (string, bool, KvType) goal, int size, string kv)
    {
        lock (_lock)
        {
            _lastContext = (path, goal, size, kv);
        }
    }

    /// <summary>The loaded model's context, else the last plan's or load's for the model in use while its goal and KV
    /// type are still the ones the load options give (<see cref="ServerContext.Planned"/>).</summary>
    public ServerContext? Context
    {
        get
        {
            string? path = ModelPath;
            if (path is null)
            {
                return null;
            }
            EngineOptions options = EngineOptionsOf(path);
            string goal = options.Context.ToString();
            if (Current is { } m)
            {
                return new ServerContext(m.Engine.ContextSize, goal, Planned: false, m.Engine.Config.Kv.Name);
            }
            lock (_lock)
            {
                return _lastContext is { } last && last.Path == path && last.Goal == GoalOf(options)
                    ? new ServerContext(last.Size, goal, Planned: true, last.Kv) : null;
            }
        }
    }

    public async IAsyncEnumerable<ChatEvent> ChatAsync(ChatTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        Channel<ChatEvent> events = Channel.CreateUnbounded<ChatEvent>(new UnboundedChannelOptions { SingleReader = true });
        int ahead = Queue.Waiting + (Queue.Busy ? 1 : 0);
        Queue.Enqueue(async (_, jct) =>
        {
            if (Current is null)
            {
                events.Writer.TryWrite(new ChatEvent.Loading(ModelId ?? "the model"));
            }
            LoadedModel m = await GetAsync(jct).ConfigureAwait(false);
            CheckImages(m.Engine, request.Messages);
            var defaults = new ChatDefaults { ReasoningEffort = request.ReasoningEffort, Sampling = request.Sampling ?? new SamplingOverrides() };
            var turn = new ChatTurn { Messages = request.Messages };
            Interlocked.Increment(ref _turns);
            Raise();
            try
            {
                events.Writer.TryWrite(new ChatEvent.Started());
                ToolLoopResult result = await ToolLoop.RunAsync(new SessionGenerator(m.Session), m.Engine, turn, defaults, request.Tools ?? [], d =>
                {
                    if (d.ToolCall is null && d.Text.Length > 0)
                    {
                        events.Writer.TryWrite(new ChatEvent.Piece(d.Text, d.IsReasoning));
                    }
                    return ValueTask.CompletedTask;
                }, run =>
                {
                    events.Writer.TryWrite(new ChatEvent.Tool(run));
                    return ValueTask.CompletedTask;
                }, jct, m.MaxPromptBytes).ConfigureAwait(false);
                ChatReply reply = result.Reply;
                events.Writer.TryWrite(new ChatEvent.Finished(reply.Stats, reply.Cancelled) { Reply = reply, ToolTurns = result.ToolTurns });
            }
            finally
            {
                Interlocked.Decrement(ref _turns);
                Raise();
            }
        }, ct, out Task done, out _);
        _ = done.ContinueWith(t => events.Writer.TryComplete(
            t.IsFaulted ? t.Exception!.InnerException : t.IsCanceled ? new OperationCanceledException(ct) : null), TaskScheduler.Default);
        if (ahead > 0)
        {
            yield return new ChatEvent.Waiting(ahead);
        }
        await foreach (ChatEvent e in events.Reader.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
        {
            yield return e;
        }
    }

    /// <summary>Throws <see cref="ImageInputException"/> when <paramref name="messages"/> hold images the engine
    /// cannot read.</summary>
    private void CheckImages(Engine engine, IReadOnlyList<ChatMessage> messages)
    {
        if (engine.Vision is not null || !messages.Any(x => x.Images.Count > 0))
        {
            return;
        }
        string name = ModelId ?? "The model";
        throw engine.Template.SupportsImages
            ? new ImageInputException(
                $"{name} can see images with its vision file (an mmproj GGUF), which is not in the model's folder.", ModelPath, needsMmproj: true)
            : new ImageInputException($"{name} cannot see images: it is a text-only model.", ModelPath, needsMmproj: false);
    }

    public async ValueTask DisposeAsync()
    {
        Task? loading;
        lock (_lock)
        {
            if (_disposed.IsCancellationRequested)
            {
                return;
            }
            _disposed.Cancel();
            loading = _loading;
        }
        await Queue.DisposeAsync().ConfigureAwait(false);
        if (loading is not null)
        {
            await loading.ContinueWith(_ => { }, TaskScheduler.Default).ConfigureAwait(false);
        }
        List<LoadedModel> release;
        lock (_lock)
        {
            release = [.. _retired];
            if (_model is not null)
            {
                release.Add(_model);
            }
            _retired.Clear();
            _model = null;
        }
        Dispose(release);
        _disposed.Dispose();
    }
}
