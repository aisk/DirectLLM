using DirectLLM.Runtime;

namespace DirectLLM.Hosting;

/// <summary>Where the server's model stands.</summary>
public enum EngineState
{
    /// <summary>No model is in use: generation requests get 503 <c>no_model</c>.</summary>
    NoModel,

    /// <summary>A model is in use but not loaded; the first request that needs it loads it.</summary>
    Unloaded,

    Loading,
    Ready,

    /// <summary>The last load failed; the next request that needs the model tries again.</summary>
    Failed,
}

/// <summary>What the server needs of a loaded model: the engine, the one session whose KV cache the requests share,
/// and the longest prompt worth tokenizing.</summary>
public sealed class LoadedModel : IDisposable
{
    public Engine Engine { get; }
    public Session Session { get; }

    /// <summary>No token is longer than the longest vocabulary entry, so a text with more UTF-8 bytes than the context
    /// times that cannot fit: such prompts are rejected before tokenizing.</summary>
    public long MaxPromptBytes { get; }

    public LoadedModel(Engine engine)
    {
        Engine = engine;
        int maxTokenBytes = 1;
        for (int id = 0; id < engine.Tokenizer.VocabSize; id++)
        {
            maxTokenBytes = Math.Max(maxTokenBytes, engine.Tokenizer.TokenBytes(id).Length);
        }
        MaxPromptBytes = (long)engine.ContextSize * maxTokenBytes;
        Session = engine.CreateSession();
    }

    /// <summary>Releases the session (the engine belongs to whoever loaded it).</summary>
    public void Dispose() => Session.Dispose();
}

/// <summary>The server's model, loaded or not. <see cref="Current"/> and <see cref="State"/> never load (so
/// <c>/health</c> and <c>/v1/models</c> answer at once); <see cref="GetAsync"/> loads if needed.</summary>
public interface IEngineSource
{
    /// <summary>The id of the model in use (its file name), or null when there is none.</summary>
    string? ModelId { get; }

    EngineState State { get; }

    /// <summary>The loaded model, or null; never loads.</summary>
    LoadedModel? Current { get; }

    /// <summary>Why the last load failed (state <see cref="EngineState.Failed"/>).</summary>
    string? LoadError { get; }

    /// <summary>The loaded model, loading it first if needed. Concurrent callers share one load; cancelling a caller
    /// does not cancel the load. Throws <see cref="ModelUnavailableException"/> when there is no model or the load
    /// fails.</summary>
    ValueTask<LoadedModel> GetAsync(CancellationToken ct);
}

/// <summary>No model in use, or its load failed: <see cref="Code"/> is <c>no_model</c> or <c>model_load_failed</c>.</summary>
public sealed class ModelUnavailableException(string code, string message, Exception? inner = null) : Exception(message, inner)
{
    public string Code { get; } = code;
}

/// <summary>An engine that is loaded already (<c>dllm serve</c>'s default): the source never loads, and the engine
/// stays its caller's.</summary>
public sealed class LoadedEngineSource : IEngineSource, IDisposable
{
    private readonly LoadedModel _model;

    public LoadedEngineSource(Engine engine)
    {
        _model = new LoadedModel(engine);
    }

    public string? ModelId => Gguf.GgufFile.ModelName(_model.Engine.File.Path);
    public EngineState State => EngineState.Ready;
    public LoadedModel? Current => _model;
    public string? LoadError => null;
    public ValueTask<LoadedModel> GetAsync(CancellationToken ct) => ValueTask.FromResult(_model);
    public void Dispose() => _model.Dispose();
}

/// <summary>Loads the model on the first request that needs it (<c>dllm serve --load-on-demand</c>, the GUI's
/// server). The engine it loads is its own and is disposed with it. A failed load is reported to the requests
/// waiting for it, and the next request tries again.</summary>
public sealed class LazyEngineSource : IEngineSource, IDisposable
{
    private readonly Func<CancellationToken, Engine>? _load;
    private readonly Lock _lock = new();
    private LoadedModel? _model;
    private Task<LoadedModel>? _loading;
    private readonly CancellationTokenSource _disposed = new();

    /// <param name="modelId">The id of the model in use, or null for none (every load then fails with
    /// <c>no_model</c>).</param>
    /// <param name="load">Loads the engine (on a pool thread); its token is cancelled when the source is disposed.</param>
    public LazyEngineSource(string? modelId, Func<CancellationToken, Engine>? load)
    {
        ModelId = modelId;
        _load = modelId is null ? null : load;
    }

    public string? ModelId { get; }

    public EngineState State
    {
        get
        {
            lock (_lock)
            {
                return _load is null ? EngineState.NoModel
                    : _model is not null ? EngineState.Ready
                    : _loading is not null ? EngineState.Loading
                    : LoadError is not null ? EngineState.Failed
                    : EngineState.Unloaded;
            }
        }
    }

    public LoadedModel? Current
    {
        get
        {
            lock (_lock)
            {
                return _model;
            }
        }
    }

    public string? LoadError { get; private set; }

    /// <summary>Loads completed (for tests).</summary>
    public int Loads { get; private set; }

    public async ValueTask<LoadedModel> GetAsync(CancellationToken ct)
    {
        Task<LoadedModel> loading;
        lock (_lock)
        {
            if (_model is not null)
            {
                return _model;
            }
            if (_load is null)
            {
                throw new ModelUnavailableException("no_model", "No model is in use; choose one before sending requests");
            }
            ObjectDisposedException.ThrowIf(_disposed.IsCancellationRequested, this);
            _loading ??= Task.Run(Load);
            loading = _loading;
        }
        return await loading.WaitAsync(ct).ConfigureAwait(false);
    }

    private LoadedModel Load()
    {
        Engine? engine = null;
        try
        {
            engine = _load!(_disposed.Token);
            var model = new LoadedModel(engine);
            lock (_lock)
            {
                _model = model;
                _loading = null;
                LoadError = null;
                Loads++;
            }
            return model;
        }
        catch (Exception e)
        {
            engine?.Dispose();
            lock (_lock)
            {
                _loading = null;
                LoadError = e.Message;
            }
            throw new ModelUnavailableException("model_load_failed", $"Loading the model failed: {e.Message}", e);
        }
    }

    public void Dispose()
    {
        Task<LoadedModel>? loading;
        lock (_lock)
        {
            if (_disposed.IsCancellationRequested)
            {
                return;
            }
            _disposed.Cancel();
            loading = _loading;
        }
        try
        {
            loading?.Wait();
        }
        catch (Exception)
        {
        }
        lock (_lock)
        {
            if (_model is { } m)
            {
                m.Dispose();
                m.Engine.Dispose();
                _model = null;
            }
        }
        _disposed.Dispose();
    }
}
