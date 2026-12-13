using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests.Fakes;

/// <summary>One call of <see cref="ScriptedGenerator.GenerateAsync"/>: what the server asked for.</summary>
internal sealed record GenerateCall(IReadOnlyList<int> Prompt, string PromptText, SamplingOptions Sampling, GenerationOptions Options);

/// <summary>A generator that replays a script instead of running the model. The reply is text in which the chat and
/// tool tags are the tokenizer's special tokens; it is tokenized and emitted token by token (the token limit and
/// cancellation apply as in a session, and the statistics count the tokens and the reused prompt prefix). When the
/// prompt ends with the start of the reply (a forced tool call's opening, or the second step of a forced call after
/// thinking) the reply goes on from there. Tests hold a reply at a token (a gate, no clock) or fail it there.</summary>
internal sealed class ScriptedGenerator(BpeTokenizer tokenizer) : ITokenGenerator
{
    private readonly Lock _lock = new();
    private List<int> _cache = [];

    public BpeTokenizer Tokenizer => tokenizer;
    public GenerationStats LastStats { get; private set; } = new();

    /// <summary>The reply to a call (default "Hello!").</summary>
    public Func<GenerateCall, string> Reply { get; set; } = _ => "Hello!";

    /// <summary>Every call, in order.</summary>
    public ConcurrentQueue<GenerateCall> Calls { get; } = new();

    /// <summary>Times the server cleared the cache (cache_prompt false).</summary>
    public int Clears { get; private set; }

    /// <summary>Before emitting this many tokens a call holds until <see cref="Release"/> completes or it is
    /// cancelled.</summary>
    public int? HoldAfter { get; set; }

    /// <summary>Completed when a call holds (<see cref="HoldAfter"/>).</summary>
    public TaskCompletionSource Holding { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public TaskCompletionSource Release { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    /// <summary>Completed when a held call ends by cancellation.</summary>
    public TaskCompletionSource Cancelled { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    /// <summary>A call throws this before emitting <see cref="FailAfter"/> tokens.</summary>
    public Exception? Fail { get; set; }

    public int FailAfter { get; set; }

    public void Clear()
    {
        lock (_lock)
        {
            _cache = [];
            Clears++;
        }
    }

    public async IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions options,
        [EnumeratorCancellation] CancellationToken ct)
    {
        if (!options.CachePrompt)
        {
            Clear();
        }
        var call = new GenerateCall([.. prompt], tokenizer.Decode(prompt), sampling, options);
        Calls.Enqueue(call);
        string reply = Reply(call);
        List<int> tokens;
        int reused;
        // The prompt may end with the start of the reply: a forced tool call's opening (and, in its second step, what
        // the first generated), or a think block the template opened. The rest is generated.
        int written = reply.Length;
        while (written > 0 && !call.PromptText.EndsWith(reply[..written], StringComparison.Ordinal))
        {
            written--;
        }
        lock (_lock)
        {
            tokens = tokenizer.Encode(reply[written..], parseSpecial: true);
            reused = 0;
            while (reused < _cache.Count && reused < prompt.Count && _cache[reused] == prompt[reused])
            {
                reused++;
            }
            _cache = [.. prompt];
        }

        var detok = new StreamingDetokenizer(tokenizer, options.RenderSpecial, options.RenderTokens);
        var stats = new GenerationStats { PromptTokens = prompt.Count, ReusedTokens = reused, PrefillSeconds = 0.001 };
        int max = options.MaxTokens ?? int.MaxValue;
        int n = 0;
        try
        {
            foreach (int token in tokens)
            {
                if (n == max)
                {
                    break;
                }
                if (Fail is { } fail && n == FailAfter)
                {
                    throw fail;
                }
                if (n == HoldAfter)
                {
                    Holding.TrySetResult();
                    try
                    {
                        await Release.Task.WaitAsync(ct);
                    }
                    catch (OperationCanceledException)
                    {
                        Cancelled.TrySetResult();
                        throw;
                    }
                }
                ct.ThrowIfCancellationRequested();
                await Task.Yield();
                n++;
                lock (_lock)
                {
                    _cache.Add(token);
                }
                yield return new TokenPiece(token, detok.Push(token), false);
            }
        }
        finally
        {
            stats.GeneratedTokens = n;
            stats.DecodeEvals = n;
            stats.DecodeSeconds = 0.001 * Math.Max(1, n);
            stats.FinishReason = n == tokens.Count ? FinishReason.Stop : FinishReason.Length;
            LastStats = stats;
        }
    }
}
