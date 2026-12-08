using System.Diagnostics;
using System.Runtime.CompilerServices;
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
    public int MaxTokens { get; init; } = 512;
    public IReadOnlyList<string> StopStrings { get; init; } = [];

    /// <summary>Render control tokens (e.g. &lt;think&gt;) as text. EOG tokens are never rendered.</summary>
    public bool RenderSpecial { get; init; } = true;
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
/// <see cref="Sync"/> keeps the longest common prefix of the cached tokens and a new prompt (ds4 session_sync).</summary>
public sealed class Session : IDisposable
{
    private readonly Engine _engine;
    private readonly List<int> _tokens = new();
    private float[]? _lastLogits;

    public KvCache Kv { get; }
    public IReadOnlyList<int> Tokens => _tokens;
    public GenerationStats LastStats { get; private set; } = new();
    public int ContextSize => Kv.Capacity;

    internal Session(Engine engine)
    {
        _engine = engine;
        Kv = engine.Model.CreateKvCache(engine.ContextSize);
    }

    public void Clear()
    {
        _tokens.Clear();
        Kv.Clear();
        _lastLogits = null;
    }

    /// <summary>Makes the cache hold <paramref name="tokens"/>: keeps the common prefix, evaluates the rest and
    /// returns the logits of the last token. Returns the number of reused tokens via <paramref name="reused"/>.</summary>
    public float[] Sync(IReadOnlyList<int> tokens, out int reused, CancellationToken ct = default)
    {
        if (tokens.Count == 0)
        {
            throw new ArgumentException("Empty prompt", nameof(tokens));
        }
        if (tokens.Count > Kv.Capacity)
        {
            throw new ContextOverflowException($"Prompt of {tokens.Count} tokens exceeds the context size {Kv.Capacity}");
        }
        int lcp = 0;
        int max = Math.Min(_tokens.Count, tokens.Count);
        while (lcp < max && _tokens[lcp] == tokens[lcp])
        {
            lcp++;
        }
        if (lcp == tokens.Count && lcp == _tokens.Count && _lastLogits != null)
        {
            reused = lcp;
            return _lastLogits;
        }
        // At least one token must be evaluated to get logits.
        if (lcp == tokens.Count)
        {
            lcp--;
        }
        Truncate(lcp);
        reused = lcp;
        int[] rest = new int[tokens.Count - lcp];
        for (int i = 0; i < rest.Length; i++)
        {
            rest[i] = tokens[lcp + i];
        }
        return Eval(rest, ct);
    }

    /// <summary>Appends tokens to the cache and returns the logits of the last one.</summary>
    public float[] Eval(ReadOnlySpan<int> tokens, CancellationToken ct = default)
    {
        _lastLogits = null;
        float[] logits;
        lock (_engine.Gate)
        {
            logits = _engine.Model.Forward(tokens, Kv, false, ct);
        }
        _tokens.AddRange(tokens.ToArray());
        _lastLogits = logits;
        return logits;
    }

    /// <summary>Evaluates tokens and returns logits for every position [n x vocab] (for parity testing).</summary>
    public float[] EvalAll(ReadOnlySpan<int> tokens, CancellationToken ct = default)
    {
        _lastLogits = null;
        float[] logits;
        lock (_engine.Gate)
        {
            logits = _engine.Model.Forward(tokens, Kv, true, ct);
        }
        _tokens.AddRange(tokens.ToArray());
        int vocab = _engine.Config.VocabSize;
        _lastLogits = logits.AsSpan(logits.Length - vocab).ToArray();
        return logits;
    }

    private void Truncate(int length)
    {
        if (length < _tokens.Count)
        {
            _tokens.RemoveRange(length, _tokens.Count - length);
        }
        Kv.Truncate(length);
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
        var detok = new StreamingDetokenizer(tok, options.RenderSpecial);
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
            if (n >= options.MaxTokens)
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
            if (Kv.Length >= Kv.Capacity)
            {
                stats.FinishReason = FinishReason.Length;
                break;
            }
            logits = Eval([token], ct);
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

    /// <summary>Async streaming wrapper: each step runs on the thread pool.</summary>
    public async IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling,
        GenerationOptions? options = null, [EnumeratorCancellation] CancellationToken ct = default)
    {
        using IEnumerator<TokenPiece> e = Generate(prompt, sampling, options, ct).GetEnumerator();
        while (await Task.Run(e.MoveNext, ct).ConfigureAwait(false))
        {
            yield return e.Current;
        }
    }

    /// <summary>Renders messages with the ChatML template and generates the assistant reply.</summary>
    public IAsyncEnumerable<TokenPiece> ChatAsync(IEnumerable<ChatMessage> messages, SamplingOptions sampling,
        ChatOptions? options = null, CancellationToken ct = default)
    {
        options ??= new ChatOptions();
        List<int> prompt = BuildChatPrompt(messages, options.EnableThinking);
        return GenerateAsync(prompt, sampling, options.Generation, ct);
    }

    public List<int> BuildChatPrompt(IEnumerable<ChatMessage> messages, bool enableThinking)
    {
        string text = ChatTemplate.Render(messages, addGenerationPrompt: true, enableThinking: enableThinking);
        return _engine.Tokenizer.Encode(text, parseSpecial: true);
    }

    public void Dispose()
    {
        lock (_engine.Gate)
        {
            Kv.Dispose();
        }
    }
}

public sealed record ChatOptions
{
    public bool EnableThinking { get; init; } = true;
    public GenerationOptions Generation { get; init; } = new() { RenderSpecial = false };
}
