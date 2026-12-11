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

/// <summary>What the server and the app's chat need of a loaded model: the engine, the one session whose KV cache the
/// requests and turns share, and the longest prompt worth tokenizing. Disposing it releases the session, and the engine
/// when <see cref="OwnsEngine"/>.</summary>
public sealed class LoadedModel : IDisposable
{
    private readonly bool _ownsEngine;

    public Engine Engine { get; }
    public Session Session { get; }

    /// <summary>True if the engine is disposed with this (<see cref="EngineHost"/> loaded it); false if it stays its
    /// caller's (<see cref="LoadedEngineSource"/>).</summary>
    public bool OwnsEngine => _ownsEngine;

    /// <summary>No token is longer than the longest vocabulary entry, so a text with more UTF-8 bytes than the context
    /// times that cannot fit: such prompts are rejected before tokenizing.</summary>
    public long MaxPromptBytes { get; }

    public LoadedModel(Engine engine, bool ownsEngine)
    {
        Engine = engine;
        _ownsEngine = ownsEngine;
        int maxTokenBytes = 1;
        for (int id = 0; id < engine.Tokenizer.VocabSize; id++)
        {
            maxTokenBytes = Math.Max(maxTokenBytes, engine.Tokenizer.TokenBytes(id).Length);
        }
        MaxPromptBytes = (long)engine.ContextSize * maxTokenBytes;
        Session = engine.CreateSession();
    }

    public void Dispose()
    {
        Session.Dispose();
        if (_ownsEngine)
        {
            Engine.Dispose();
        }
    }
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

/// <summary>An engine that is loaded already (a program that embeds the server with its own engine): the source never
/// loads, and the engine stays its caller's. <c>dllm serve</c> and the app load through <see cref="EngineHost"/>.</summary>
public sealed class LoadedEngineSource : IEngineSource, IDisposable
{
    private readonly LoadedModel _model;

    public LoadedEngineSource(Engine engine)
    {
        _model = new LoadedModel(engine, ownsEngine: false);
    }

    public string? ModelId => Gguf.GgufFile.ModelName(_model.Engine.File.Path);
    public EngineState State => EngineState.Ready;
    public LoadedModel? Current => _model;
    public string? LoadError => null;
    public ValueTask<LoadedModel> GetAsync(CancellationToken ct) => ValueTask.FromResult(_model);
    public void Dispose() => _model.Dispose();
}
