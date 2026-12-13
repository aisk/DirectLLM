using System.Diagnostics;
using System.Runtime.CompilerServices;
using DirectLLM.Hosting;
using DirectLLM.Hosting.Chat;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Microsoft.AspNetCore.Http;

namespace DirectLLM.Server;

/// <summary>One request as <see cref="DirectLlmServerOptions.Observer"/> sees it (docs/design-app.md 6.7): the
/// middleware <see cref="Run"/> raises <see cref="IRequestObserver.Started"/> and, in its <c>finally</c>, exactly one
/// <see cref="IRequestObserver.Finished"/>; the request pipeline adds the phase, the error and the reply through
/// <see cref="Of"/>. An observer that throws never fails the request.</summary>
internal sealed class RequestObservation
{
    private static long _ids;

    private readonly IRequestObserver _observer;
    private readonly long _id;
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private int _status;
    private string? _code;
    private string? _message;
    private ChatReply? _reply;
    private int _prompt;
    private int _output;
    private long _lastProgress;

    private RequestObservation(IRequestObserver observer, long id)
    {
        _observer = observer;
        _id = id;
    }

    /// <summary>The observation of <paramref name="ctx"/>, or null when nobody observes.</summary>
    public static RequestObservation? Of(HttpContext ctx) => ctx.Features.Get<RequestObservation>();

    /// <summary>Paths that are polled, not requests worth a row.</summary>
    private static bool Ignored(HttpRequest req) => HttpMethods.IsOptions(req.Method) ||
        req.Path.Equals("/health", StringComparison.OrdinalIgnoreCase) ||
        req.Path.Equals("/v1/health", StringComparison.OrdinalIgnoreCase) ||
        req.Path.Equals("/v1/models", StringComparison.OrdinalIgnoreCase);

    /// <summary>The middleware: wraps the rest of the pipeline (the error mapping included).</summary>
    public static async Task Run(IRequestObserver observer, HttpContext ctx, RequestDelegate next)
    {
        if (Ignored(ctx.Request))
        {
            await next(ctx);
            return;
        }
        var o = new RequestObservation(observer, Interlocked.Increment(ref _ids));
        ctx.Features.Set(o);
        string? agent = ctx.Request.Headers.UserAgent.ToString() is { Length: > 0 } ua ? ua : null;
        Call(() => observer.Started(new RequestStart(o._id, DateTimeOffset.Now, ctx.Request.Method, ctx.Request.Path.Value ?? "", agent)));
        try
        {
            await next(ctx);
        }
        catch (Exception e)
        {
            o.Fail(500, "server_error", e.Message);
            throw;
        }
        finally
        {
            o.Finish(ctx);
        }
    }

    public void Fail(ApiException e) => Fail(e.Status, e.Code ?? e.Type, e.Message);

    public void Fail(int status, string? code, string message)
    {
        if (_code is null)
        {
            _status = status;
            _code = code;
            _message = message;
        }
    }

    public void Done(ChatReply reply) => _reply = reply;

    public void Phase(RequestPhase phase, int promptTokens = -1)
    {
        if (promptTokens >= 0)
        {
            _prompt = promptTokens;
        }
        Volatile.Write(ref _lastProgress, Stopwatch.GetTimestamp());
        Call(() => _observer.Progress(_id, phase, _prompt, 0, _output));
    }

    /// <summary>One more generated token: a progress report at most four times a second.</summary>
    public void Token()
    {
        _output++;
        long now = Stopwatch.GetTimestamp();
        if (Stopwatch.GetElapsedTime(Volatile.Read(ref _lastProgress), now) >= TimeSpan.FromMilliseconds(250))
        {
            Volatile.Write(ref _lastProgress, now);
            Call(() => _observer.Progress(_id, RequestPhase.Decode, _prompt, 0, _output));
        }
    }

    /// <summary>Wraps <paramref name="inner"/> so its prompt and tokens are reported.</summary>
    public ITokenGenerator Observe(ITokenGenerator inner) => new Generator(this, inner);

    private void Finish(HttpContext ctx)
    {
        bool aborted = ctx.RequestAborted.IsCancellationRequested && _reply is null;
        int status = aborted ? 499 : _code is not null && !ctx.Response.HasStarted ? _status : ctx.Response.StatusCode;
        GenerationStats? stats = _reply?.Stats;
        Call(() => _observer.Finished(new RequestRecord
        {
            Id = _id,
            Status = status,
            ErrorCode = aborted ? "client_closed" : _code,
            ErrorMessage = aborted ? "The client closed the connection" : _message,
            FinishReason = _reply?.FinishReason,
            ContextFull = _reply?.ContextFull == true,
            ContextSize = _reply?.ContextSize ?? 0,
            Stats = stats,
            Duration = _clock.Elapsed,
        }));
    }

    private static void Call(Action report)
    {
        try
        {
            report();
        }
        catch (Exception)
        {
            // An observer's failure is the observer's; the request goes on.
        }
    }

    private sealed class Generator(RequestObservation o, ITokenGenerator inner) : ITokenGenerator
    {
        public BpeTokenizer Tokenizer => inner.Tokenizer;
        public GenerationStats LastStats => inner.LastStats;
        public void Clear() => inner.Clear();

        public async IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions options,
            [EnumeratorCancellation] CancellationToken ct)
        {
            o.Phase(RequestPhase.Prefill, prompt.Count);
            bool first = true;
            await foreach (TokenPiece piece in inner.GenerateAsync(prompt, sampling, options, ct).ConfigureAwait(false))
            {
                if (first)
                {
                    first = false;
                    o.Phase(RequestPhase.Decode);
                }
                o.Token();
                yield return piece;
            }
        }
    }
}
