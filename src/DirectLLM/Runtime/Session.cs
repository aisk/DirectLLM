using System.Diagnostics;
using System.Runtime.CompilerServices;
using DirectLLM.Model;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

public enum FinishReason
{
    /// <summary>End-of-generation token or stop string.</summary>
    Stop,

    /// <summary>Token limit or context full.</summary>
    Length,
}

/// <summary>One generated token and the text it completed (may be empty mid-character).
/// <see cref="IsReasoning"/> marks text inside &lt;think&gt;...&lt;/think&gt;.</summary>
public readonly record struct TokenPiece(int Token, string Text, bool IsReasoning);

public sealed record GenerationOptions
{
    /// <summary>Most tokens to generate; null generates until the end of the turn or a full context.</summary>
    public int? MaxTokens { get; init; }
    public IReadOnlyList<string> StopStrings { get; init; } = [];

    /// <summary>Render control tokens (e.g. &lt;think&gt;) as text. EOG tokens are never rendered.</summary>
    public bool RenderSpecial { get; init; } = true;

    /// <summary>Tokens rendered as text even without <see cref="RenderSpecial"/> (e.g. Qwen4's &lt;think&gt; and
    /// &lt;tool_call&gt;, control tokens a parser needs to see); null for none. EOG tokens are never rendered.</summary>
    public IReadOnlySet<int>? RenderTokens { get; init; }
}

public sealed record GenerationStats
{
    public int PromptTokens { get; set; }
    public int ReusedTokens { get; set; }
    public double PrefillSeconds { get; set; }
    public int GeneratedTokens { get; set; }
    public double DecodeSeconds { get; set; }
    public FinishReason? FinishReason { get; set; }

    public double PrefillTokensPerSecond => PrefillSeconds > 0 ? (PromptTokens - ReusedTokens) / PrefillSeconds : 0;

    /// <summary>Decode speed: forward passes after the first sampled token over their time.</summary>
    public double DecodeTokensPerSecond => DecodeSeconds > 0 ? DecodeEvals / DecodeSeconds : 0;

    public int DecodeEvals { get; set; }

    /// <summary>Routed-expert statistics of the prompt and of the generated tokens (null unless MoE runs on the GPU).</summary>
    public Model.ExpertStatsSnapshot? PrefillExperts { get; set; }

    public Model.ExpertStatsSnapshot? DecodeExperts { get; set; }
}

/// <summary>A conversation state: the tokens in the KV cache and the cache itself.
/// <see cref="Sync"/> keeps the longest common prefix of the cached tokens and a new prompt (ds4 session_sync).
///
/// <see cref="Tokens"/> always matches the cache: a forward pass that fails or is cancelled part-way keeps the
/// chunks it completed (and their tokens). After device loss (see <see cref="Engine"/>) the cache is recreated and
/// the token history cleared before the next forward pass, so <see cref="Sync"/> re-prefills the whole prompt.</summary>
public sealed class Session : IDisposable
{
    private readonly Engine _engine;
    private readonly List<int> _tokens = new();
    private KvCache _kv;
    private int _generation;
    private float[]? _lastLogits;
    private bool _lastLogitsShared; // _lastLogits is _decodeLogits (reused per token)
    private float[]? _decodeLogits;
    private bool _disposed;

    /// <summary>The KV cache (replaced after device loss).</summary>
    public KvCache Kv => _kv;
    public IReadOnlyList<int> Tokens => _tokens;
    public GenerationStats LastStats { get; private set; } = new();
    public int ContextSize => _kv.Capacity;

    /// <summary>The engine this session runs on.</summary>
    public Engine Engine => _engine;

    internal Session(Engine engine)
    {
        _engine = engine;
        _generation = engine.Generation;
        _kv = engine.Model.CreateKvCache(engine.ContextSize);
    }

    public void Clear()
    {
        using (_engine.Gate.Enter())
        {
            _tokens.Clear();
            _kv.Clear();
            _lastLogits = null;
        }
    }

    /// <summary>Makes the cache hold <paramref name="tokens"/>: keeps the common prefix, evaluates the rest and
    /// returns the logits of the last token. Returns the number of reused tokens via <paramref name="reused"/>.</summary>
    public float[] Sync(IReadOnlyList<int> tokens, out int reused, CancellationToken ct = default)
    {
        if (tokens.Count == 0)
        {
            throw new ArgumentException("Empty prompt", nameof(tokens));
        }
        if (tokens.Count > _kv.Capacity)
        {
            throw new ContextOverflowException($"Prompt of {tokens.Count} tokens exceeds the context size {_kv.Capacity}");
        }
        using (_engine.Gate.Enter())
        {
            // Before comparing with the history: a recovered device means an empty cache.
            BeginForward();
            int lcp = 0;
            int max = Math.Min(_tokens.Count, tokens.Count);
            while (lcp < max && _tokens[lcp] == tokens[lcp])
            {
                lcp++;
            }
            if (lcp == tokens.Count && lcp == _tokens.Count && _lastLogits != null)
            {
                reused = lcp;
                return _lastLogitsShared ? (float[])_lastLogits.Clone() : _lastLogits;
            }
            // At least one token must be evaluated to get logits.
            if (lcp == tokens.Count)
            {
                lcp--;
            }
            Truncate(lcp);
            // A recurrent model may keep fewer tokens (it returns to its last checkpoint at or before lcp).
            lcp = _kv.Length;
            reused = lcp;
            int[] rest = new int[tokens.Count - lcp];
            for (int i = 0; i < rest.Length; i++)
            {
                rest[i] = tokens[lcp + i];
            }
            if (_kv.IsRecurrent && rest.Length > RecurrentCheckpointTail)
            {
                // The last few prompt tokens get a forward pass of their own, so the recurrent layers checkpoint
                // just before them: the next prompt of a chat re-renders the previous reply without the generation
                // prompt's think block, so it shares the prefix up to about here (llama.cpp's server checkpoints 4
                // tokens before the end of a prompt for the same reason).
                Eval(rest.AsSpan(0, rest.Length - RecurrentCheckpointTail), ct);
                return Eval(rest.AsSpan(rest.Length - RecurrentCheckpointTail), ct);
            }
            return Eval(rest, ct);
        }
    }

    /// <summary>Prompt tokens evaluated separately at the end of a <see cref="Sync"/> on a recurrent model (see there).</summary>
    internal const int RecurrentCheckpointTail = 4;

    /// <summary>Appends tokens to the cache and returns the logits of the last one. After device loss the history
    /// is gone and the tokens start a new sequence (use <see cref="Sync"/> to re-prefill a whole prompt).</summary>
    public float[] Eval(ReadOnlySpan<int> tokens, CancellationToken ct = default)
    {
        float[] logits = new float[_engine.Config.VocabSize];
        using (_engine.Gate.Enter())
        {
            BeginForward();
            _lastLogits = null;
            Forward(tokens, logits, false, ct);
            _lastLogits = logits;
            _lastLogitsShared = false;
        }
        return logits;
    }

    /// <summary>Decode step for <see cref="Generate"/>: logits go into a buffer reused for every token.</summary>
    private float[] EvalDecode(int token, CancellationToken ct)
    {
        using (_engine.Gate.Enter())
        {
            BeginForward();
            _lastLogits = null;
            _decodeLogits ??= new float[_engine.Config.VocabSize];
            Forward([token], _decodeLogits, false, ct, decode: true);
            _lastLogits = _decodeLogits;
            _lastLogitsShared = true;
            return _decodeLogits;
        }
    }

    /// <summary>Evaluates tokens and returns logits for every position [n x vocab] (for parity testing).</summary>
    public float[] EvalAll(ReadOnlySpan<int> tokens, CancellationToken ct = default)
    {
        int vocab = _engine.Config.VocabSize;
        float[] logits = new float[tokens.Length * (long)vocab];
        using (_engine.Gate.Enter())
        {
            BeginForward();
            _lastLogits = null;
            Forward(tokens, logits, true, ct);
            _lastLogits = logits.AsSpan(logits.Length - vocab).ToArray();
            _lastLogitsShared = false;
        }
        return logits;
    }

    /// <summary>Under the gate, before a forward pass: engine checks (disposed, device recovery), then a new KV
    /// cache if the model was rebuilt since this session's cache was made.</summary>
    private void BeginForward()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _engine.EnsureReady();
        if (_generation != _engine.Generation)
        {
            _tokens.Clear();
            _lastLogits = null;
            _kv.Dispose();
            _kv = _engine.Model.CreateKvCache(_engine.ContextSize);
            _generation = _engine.Generation;
        }
        else if (_kv.IsRecurrent && !_kv.HoldsLength)
        {
            // GPU work that updated a recurrent state was discarded (e.g. with another session's failed forward):
            // back to a length every layer still holds.
            Truncate(_kv.Length);
        }
        // A step boundary: no MoE batch is open, so the governor may release expert-cache pages here.
        _engine.Model.Memory?.OnStepBoundary();
    }

    /// <summary>Runs the model (under the gate) and keeps <see cref="Tokens"/> consistent with the cache: tokens of
    /// chunks that completed are recorded even if a later chunk fails or is cancelled. A <paramref name="decode"/>
    /// step takes no recurrent checkpoint and, once started, runs to the end even if cancelled (see
    /// <see cref="Transformer.ForwardInto"/>), so a cancelled generation keeps its reply.</summary>
    private void Forward(ReadOnlySpan<int> tokens, Span<float> logits, bool all, CancellationToken ct,
        bool decode = false)
    {
        int before = _kv.Length;
        int generation = _generation;
        bool completed = false;
        // Engine.Dispose cancels running work through its token.
        using CancellationTokenSource? linked = ct.CanBeCanceled
            ? CancellationTokenSource.CreateLinkedTokenSource(ct, _engine.DisposeToken)
            : null;
        try
        {
            _engine.Model.ForwardInto(tokens, _kv, logits, all, linked?.Token ?? _engine.DisposeToken, decode);
            completed = true;
        }
        catch (Exception e) when (_engine.OnForwardFailed(e))
        {
            // Device lost: the cache is gone; BeginForward makes a new one next time.
            _tokens.Clear();
            _lastLogits = null;
            throw;
        }
        finally
        {
            if (generation == _engine.Generation)
            {
                int done = _kv.Length - before;
                if (done > 0)
                {
                    _tokens.AddRange(tokens[..done]);
                }
                if (!completed && _kv.IsRecurrent)
                {
                    // The failed chunk may have advanced some recurrent layers: back to a state all layers share.
                    Truncate(_kv.Length);
                }
            }
        }
    }

    private void Truncate(int length)
    {
        _kv.Truncate(length);
        // The cache may keep fewer tokens than asked (a recurrent layer returns to a checkpoint).
        if (_kv.Length < _tokens.Count)
        {
            _tokens.RemoveRange(_kv.Length, _tokens.Count - _kv.Length);
        }
        _lastLogits = null;
    }

    /// <summary>Generates from a prompt (token ids), streaming text pieces. Synchronous; see <see cref="GenerateAsync"/>.</summary>
    public IEnumerable<TokenPiece> Generate(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions? options = null,
        CancellationToken ct = default)
    {
        options ??= new GenerationOptions();
        var stats = new GenerationStats { PromptTokens = prompt.Count };
        LastStats = stats;
        BpeTokenizer tok = _engine.Tokenizer;
        var sampler = new Sampler(sampling);
        foreach (int t in prompt)
        {
            sampler.Accept(t);
        }
        var detok = new StreamingDetokenizer(tok, options.RenderSpecial, options.RenderTokens);
        int thinkOpen = tok.Find("<think>") ?? -1, thinkClose = tok.Find("</think>") ?? -1;
        bool reasoning = false;
        var text = new System.Text.StringBuilder();

        var sw = Stopwatch.StartNew();
        Model.ExpertStatsSnapshot? experts0 = _engine.ExpertStats;
        float[] logits = Sync(prompt, out int reused, ct);
        stats.ReusedTokens = reused;
        stats.PrefillSeconds = sw.Elapsed.TotalSeconds;
        Model.ExpertStatsSnapshot? experts1 = _engine.ExpertStats;
        if (experts0 is { } e0 && experts1 is { } e1)
        {
            stats.PrefillExperts = e1 - e0;
        }

        // Thinking already open in the prompt (e.g. a template that opens <think>)?
        for (int i = prompt.Count - 1; i >= 0; i--)
        {
            if (prompt[i] == thinkClose)
            {
                break;
            }
            if (prompt[i] == thinkOpen)
            {
                reasoning = true;
                break;
            }
            if (i < prompt.Count - 8)
            {
                break;
            }
        }

        sw.Restart();
        for (int n = 0; ; n++)
        {
            ct.ThrowIfCancellationRequested();
            if (options.MaxTokens is int max && n >= max)
            {
                stats.FinishReason = FinishReason.Length;
                break;
            }
            int token = sampler.Sample(logits);
            sampler.Accept(token);
            if (tok.IsEog(token))
            {
                stats.FinishReason = FinishReason.Stop;
                break;
            }
            stats.GeneratedTokens++;
            bool isThinkTag = token == thinkOpen || token == thinkClose;
            if (token == thinkOpen)
            {
                reasoning = true;
            }
            string piece = detok.Push(token);
            bool stop = false;
            if (options.StopStrings.Count > 0 && piece.Length > 0)
            {
                int before = text.Length;
                text.Append(piece);
                string all = text.ToString();
                foreach (string s in options.StopStrings)
                {
                    int at = all.IndexOf(s, Math.Max(0, before - s.Length), StringComparison.Ordinal);
                    if (at >= 0)
                    {
                        piece = at > before ? all[before..at] : "";
                        stop = true;
                        break;
                    }
                }
            }
            yield return new TokenPiece(token, piece, reasoning || isThinkTag);
            if (token == thinkClose)
            {
                reasoning = false;
            }
            if (stop)
            {
                stats.FinishReason = FinishReason.Stop;
                break;
            }
            if (_kv.Length >= _kv.Capacity)
            {
                stats.FinishReason = FinishReason.Length;
                break;
            }
            logits = EvalDecode(token, ct);
            stats.DecodeEvals++;
            stats.DecodeSeconds = sw.Elapsed.TotalSeconds;
            if (experts1 is { } d0 && _engine.ExpertStats is { } d1)
            {
                stats.DecodeExperts = d1 - d0;
            }
        }
        string tail = detok.Flush();
        if (tail.Length > 0)
        {
            yield return new TokenPiece(-1, tail, reasoning);
        }
    }

    /// <summary>Async streaming wrapper: waits for the engine gate asynchronously (FIFO with other sessions), then
    /// runs each step on the thread pool while holding it.</summary>
    public async IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling,
        GenerationOptions? options = null, [EnumeratorCancellation] CancellationToken ct = default)
    {
        using IEnumerator<TokenPiece> e = Generate(prompt, sampling, options, ct).GetEnumerator();
        while (true)
        {
            bool more;
            using (EngineGate.Lease lease = await _engine.Gate.EnterAsync(ct).ConfigureAwait(false))
            {
                more = await Task.Run(() => lease.Run(e.MoveNext), ct).ConfigureAwait(false);
            }
            if (!more)
            {
                break;
            }
            yield return e.Current;
        }
    }

    /// <summary>Renders messages with the ChatML template and generates the assistant reply.</summary>
    public IAsyncEnumerable<TokenPiece> ChatAsync(IEnumerable<ChatMessage> messages, SamplingOptions sampling,
        ChatOptions? options = null, CancellationToken ct = default)
    {
        options ??= new ChatOptions();
        List<int> prompt = BuildChatPrompt(messages, options.ReasoningEffort);
        return GenerateAsync(prompt, sampling, options.Generation, ct);
    }

    /// <summary>The prompt of a chat with the engine's template: the template's tags as special tokens, the message
    /// contents as plain text. <paramref name="reasoningEffort"/>: thinking off, or on at the default or a given effort
    /// (effort levels are Qwen4's; the other templates only think or not).</summary>
    public List<int> BuildChatPrompt(IEnumerable<ChatMessage> messages, ReasoningEffort reasoningEffort = ReasoningEffort.Default)
    {
        (bool thinking, string? effort) = reasoningEffort.ForTemplate(_engine.ChatTemplateKind);
        var options = new ChatTemplateOptions { Kind = _engine.ChatTemplateKind, EnableThinking = thinking, ReasoningEffort = effort };
        return ChatTemplate.Tokenize(_engine.Tokenizer, ChatTemplate.RenderSegments(messages.ToList(), options));
    }

    public void Dispose()
    {
        using (_engine.Gate.Enter())
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            _kv.Dispose();
        }
    }
}

public sealed record ChatOptions
{
    /// <summary>Thinking off, or on at the model's default or a given effort.</summary>
    public ReasoningEffort ReasoningEffort { get; init; }

    public GenerationOptions Generation { get; init; } = new() { RenderSpecial = false };
}
