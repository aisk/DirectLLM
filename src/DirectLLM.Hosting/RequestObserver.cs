using DirectLLM.Runtime;

namespace DirectLLM.Hosting;

/// <summary>Where a request stands while it runs (docs/design-app.md 6.7).</summary>
public enum RequestPhase
{
    /// <summary>Waiting in the queue behind other jobs.</summary>
    Queued,

    /// <summary>Its job loads the model first.</summary>
    Loading,

    /// <summary>Reading the prompt.</summary>
    Prefill,

    /// <summary>Generating.</summary>
    Decode,
}

/// <summary>A request the server received: no body and no header value but the <c>User-Agent</c>.</summary>
public sealed record RequestStart(long Id, DateTimeOffset Time, string Method, string Path, string? UserAgent);

/// <summary>A finished request: its HTTP status (499 when the client went away), the error code and message of a
/// failure (also of a stream that failed after its 200), the finish reason and statistics of a generation, and how
/// long it took.</summary>
public sealed record RequestRecord
{
    public required long Id { get; init; }
    public required int Status { get; init; }
    public string? ErrorCode { get; init; }
    public string? ErrorMessage { get; init; }
    public string? FinishReason { get; init; }

    /// <summary>The reply stopped because the conversation filled the context (a <see cref="FinishReason"/> of
    /// "length" that was not the client's own limit); <see cref="ContextSize"/> is that context.</summary>
    public bool ContextFull { get; init; }
    public int ContextSize { get; init; }
    public GenerationStats? Stats { get; init; }
    public TimeSpan Duration { get; init; }
}

/// <summary>Structured request events for the app's dashboard and request log (docs/design-app.md 6.7). The server
/// raises <see cref="Finished"/> exactly once per <see cref="Started"/>, on every path; <see cref="Progress"/> at most
/// four times a second per request. Calls come from request threads and the queue's worker; an implementation must
/// be thread-safe and quick. <c>/health</c> and <c>/v1/models</c> are not reported (pollers would fill the log).</summary>
public interface IRequestObserver
{
    void Started(RequestStart start);

    void Progress(long id, RequestPhase phase, int promptTokens, int cachedTokens, int outputTokens);

    void Finished(RequestRecord record);
}
