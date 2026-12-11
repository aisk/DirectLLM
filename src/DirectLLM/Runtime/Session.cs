using System.Diagnostics;
using System.Runtime.CompilerServices;
using DirectLLM.Model;
using DirectLLM.Runtime.Constraints;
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

    /// <summary>Drafts per speculative decode step, when the engine loaded the model's MTP draft head: null = the
    /// engine's (<see cref="Engine.SpeculativeDepth"/>), 0 = decode plainly, at most the engine's.</summary>
    public int? SpeculativeDepth { get; init; }

    /// <summary>A grammar the answer must follow (e.g. <see cref="Grammar.FromJsonSchema(string)"/>), or null. Only
    /// the answer is constrained: a think block (opened by the prompt, or by the reply's first token when the prompt
    /// leaves that open) is free, and the grammar starts after &lt;/think&gt;. The reply can end only where the grammar's
    /// sentence is complete. A constrained generation does not speculate.</summary>
    public Grammar? Grammar { get; init; }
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

    /// <summary>Tokens the decode steps advanced (one per plain step; the accepted drafts and one more per
    /// speculative step).</summary>
    public int DecodeEvals { get; set; }

    /// <summary>Speculative decode steps (a draft and its verify pass).</summary>
    public int SpeculativeSteps { get; set; }

    /// <summary>Plain decode steps of a generation that could speculate (<see cref="SpeculativeMode.Auto"/> chose
    /// plain decoding for them).</summary>
    public int PlainSteps => DecodeEvals - AcceptedDrafts - SpeculativeSteps;

    /// <summary>Tokens the MTP draft head proposed, and how many of them the model accepted.</summary>
    public int DraftedTokens { get; set; }

    public int AcceptedDrafts { get; set; }

    /// <summary>Accepted drafts over drafted ones (0 without speculation).</summary>
    public double AcceptanceRate => DraftedTokens > 0 ? (double)AcceptedDrafts / DraftedTokens : 0;

    /// <summary>Routed-expert statistics of the prompt and of the generated tokens (null unless MoE runs on the GPU).</summary>
    public Model.ExpertStatsSnapshot? PrefillExperts { get; set; }

    public Model.ExpertStatsSnapshot? DecodeExperts { get; set; }
}

/// <summary>A conversation state: the tokens in the KV cache and the cache itself.
/// <see cref="Sync"/> keeps the longest common prefix of the cached tokens and a new prompt (ds4 session_sync).
///
/// <see cref="Tokens"/> is the cache's token log (<see cref="KvCache.Tokens"/>), so it always matches the cache: a
/// forward pass that fails or is cancelled part-way keeps the chunks it completed (and their tokens). After device loss (see <see cref="Engine"/>) the cache is recreated and
/// the token history cleared before the next forward pass, so <see cref="Sync"/> re-prefills the whole prompt.</summary>
public sealed class Session : IDisposable
{
    private readonly Engine _engine;
    private KvCache _kv;
    private int _generation;
    private float[]? _lastLogits;
    private bool _lastLogitsShared; // _lastLogits is _decodeLogits (reused per token)
    private float[]? _decodeLogits;
    private float[]? _verifyLogits;
    private MtpSpeculator? _spec;
    private SpeculationController? _adaptive;
    private bool _disposed;

    /// <summary>The KV cache (replaced after device loss).</summary>
    public KvCache Kv => _kv;
    /// <summary>The tokens in the cache (a live view of its token log).</summary>
    public IReadOnlyList<int> Tokens => _kv.Tokens;
    public GenerationStats LastStats { get; private set; } = new();

    /// <summary>The grammar constraint of the last generation (its statistics), or null if it had none.</summary>
    public TokenConstraint? LastConstraint { get; private set; }
    public int ContextSize => _kv.Capacity;

    /// <summary>The engine this session runs on.</summary>
    public Engine Engine => _engine;

    internal Session(Engine engine)
    {
        _engine = engine;
        _generation = engine.Generation;
        _kv = engine.Model.CreateKvCache(engine.ContextSize);
        _spec = CreateSpeculator();
        engine.Register(this);
    }

    /// <summary>A session's state on the host while the engine rebuilds its model (<see cref="SaveForRebuild"/>).</summary>
    internal sealed record RebuildState(KvCacheState Main, KvCacheState? Draft)
    {
        public long Bytes => Main.Bytes + (Draft?.Bytes ?? 0);
    }

    /// <summary>Under the gate, before the engine rebuilds its model with layers on other devices: copies the KV cache
    /// (and the MTP layer's) to the host and releases it. Null when the session has nothing to keep (disposed, or
    /// its cache was lost with the device). The draft head's pending feature rows are run first (all but the last
    /// few, whose features the new head does not have: their MTP rows run on zero features, which only costs draft
    /// acceptance). The device must have no recorded work left (<see cref="Transformer.FlushDevices"/>), which the
    /// engine does after <see cref="PrepareForRebuild"/>.</summary>
    internal RebuildState? SaveForRebuild()
    {
        if (_disposed || _generation != _engine.Generation)
        {
            return null;
        }
        KvCacheState main = _kv.Save();
        KvCacheState? draft = _spec?.Kv.Save();
        _spec?.Dispose();
        _spec = null;
        _kv.Dispose();
        return new RebuildState(main, draft);
    }

    /// <summary>Records what must run before <see cref="SaveForRebuild"/> on the old model: the recurrent layers back to
    /// a length they hold, and the draft head's pending rows.</summary>
    internal void PrepareForRebuild()
    {
        if (_disposed || _generation != _engine.Generation)
        {
            return;
        }
        if (_kv.IsRecurrent && !_kv.HoldsLength)
        {
            Truncate(_kv.Length);
        }
        _spec?.CatchUpPending();
    }

    /// <summary>After the engine rebuilt its model: a new KV cache on the new model's devices holding
    /// <paramref name="state"/> (null: an empty one). If the state cannot be restored (no memory for the cache), the
    /// session starts over as after a device loss.</summary>
    internal void RestoreAfterRebuild(RebuildState? state)
    {
        if (_disposed)
        {
            return;
        }
        // If this throws (no memory for the cache), the generation stays behind and the next forward pass makes a
        // new cache as after a device loss.
        _spec?.Dispose();
        _spec = null;
        _kv.Dispose();
        _kv = _engine.Model.CreateKvCache(_engine.ContextSize);
        _generation = _engine.Generation;
        _spec = CreateSpeculator();
        if (state is null)
        {
            _lastLogits = null;
            return;
        }
        try
        {
            _engine.Model.FlushDevices();
            _kv.Restore(state.Main);
            if (_spec is not null)
            {
                if (state.Draft is { } draft && draft.Layers.Length == _spec.Kv.LayerCount)
                {
                    _spec.Kv.Restore(draft);
                }
                _spec.Truncate(_kv.Length);
            }
        }
        catch (Exception e) when (e is not Gpu.DeviceRemovedException)
        {
            _engine.LogWarning($"a session lost its {state.Main.Length} cached tokens in the rebuild ({e.Message})");
            _lastLogits = null;
            _kv.Clear();
            _spec?.Clear();
        }
    }

    /// <summary>The MTP draft head's side of this session when the model has one (it follows every forward pass of
    /// the session, so it can draft at any point), else null.</summary>
    private MtpSpeculator? CreateSpeculator() =>
        _engine.Model.Mtp is { } head
            ? new MtpSpeculator(head, _kv.Capacity)
            {
                Main = _kv,
                VocabularyFallback = _engine.Options.Tuning.DraftVocabularyFallback,
                IsText = t => _engine.Tokenizer.TypeOf(t) == TokenType.Normal,
            }
            : null;

    /// <summary>Whether <see cref="Generate"/> speculates with the model's MTP draft head
    /// (<see cref="Runtime.Engine.SpeculativeDepth"/>).</summary>
    public bool Speculates => _spec is not null && _engine.SpeculativeDepth > 0;

    /// <summary>The choice between speculative and plain steps of <see cref="SpeculativeMode.Auto"/>, created by the
    /// first generation that speculates (tests set one to speculate adaptively in any mode).</summary>
    internal SpeculationController? Adaptive
    {
        get => _adaptive;
        set => _adaptive = value;
    }

    public void Clear()
    {
        using (_engine.Gate.Enter())
        {
            _kv.Clear();
            _spec?.Clear();
            _lastLogits = null;
        }
    }

    /// <summary>Makes the cache hold <paramref name="tokens"/>: keeps the common prefix, evaluates the rest and
    /// returns the logits of the last token. Returns the number of reused tokens via <paramref name="reused"/>.
    /// A <see cref="Prompt"/> passed as a plain list keeps its images (<see cref="Sync(Prompt, out int, CancellationToken)"/>).</summary>
    public float[] Sync(IReadOnlyList<int> tokens, out int reused, CancellationToken ct = default) =>
        tokens is Prompt prompt ? Sync(prompt, out reused, ct) : Sync(tokens, null, out reused, ct);

    /// <summary><see cref="Sync(IReadOnlyList{int}, out int, CancellationToken)"/> for a prompt with images: a cached
    /// image placeholder counts as common prefix only when it holds the same image.</summary>
    public float[] Sync(Prompt prompt, out int reused, CancellationToken ct = default) =>
        Sync(prompt, prompt.Media, out reused, ct);

    private float[] Sync(IReadOnlyList<int> tokens, PromptMedia? media, out int reused, CancellationToken ct)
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
            BeginForward(turnStart: true);
            int lcp = 0;
            ReadOnlySpan<int> cached = _kv.History(_kv.Length);
            int max = Math.Min(cached.Length, tokens.Count);
            // Image placeholders share one token id: a cached one matches only with the same image (media key).
            while (lcp < max && cached[lcp] == tokens[lcp] && _kv.MediaKey(lcp) == (media?.KeyAt(lcp) ?? 0))
            {
                lcp++;
            }
            if (lcp == tokens.Count && lcp == cached.Length && _lastLogits != null)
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
                int head = rest.Length - RecurrentCheckpointTail;
                Eval(rest.AsSpan(0, head), ct, media, lcp);
                return Eval(rest.AsSpan(head), ct, media, lcp + head);
            }
            return Eval(rest, ct, media, lcp);
        }
    }

    /// <summary>Prompt tokens evaluated separately at the end of a <see cref="Sync"/> on a recurrent model (see there).</summary>
    internal const int RecurrentCheckpointTail = 4;

    /// <summary>Appends tokens to the cache and returns the logits of the last one. After device loss the history
    /// is gone and the tokens start a new sequence (use <see cref="Sync"/> to re-prefill a whole prompt).</summary>
    public float[] Eval(ReadOnlySpan<int> tokens, CancellationToken ct = default) => Eval(tokens, ct, null, 0);

    /// <summary><see cref="Eval(ReadOnlySpan{int}, CancellationToken)"/> for sequence indexes
    /// [<paramref name="mediaIndex"/>, mediaIndex + n) of a prompt with <paramref name="media"/>.</summary>
    private float[] Eval(ReadOnlySpan<int> tokens, CancellationToken ct, PromptMedia? media, int mediaIndex)
    {
        float[] logits = new float[_engine.Config.VocabSize];
        using (_engine.Gate.Enter())
        {
            BeginForward();
            _lastLogits = null;
            Forward(tokens, logits, false, ct, media: media, mediaIndex: mediaIndex);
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
    private void BeginForward(bool turnStart = false)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _engine.EnsureReady(turnStart);
        if (_generation != _engine.Generation)
        {
            _lastLogits = null;
            _spec?.Dispose();
            _spec = null;
            _kv.Dispose();
            _kv = _engine.Model.CreateKvCache(_engine.ContextSize);
            _spec = CreateSpeculator();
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

    /// <summary>Runs the model (under the gate); the cache's token log keeps the tokens of chunks that completed even
    /// if a later chunk fails or is cancelled. A <paramref name="decode"/>
    /// step takes no recurrent checkpoint and, once started, runs to the end even if cancelled (see
    /// <see cref="Transformer.ForwardInto"/>), so a cancelled generation keeps its reply.</summary>
    private void Forward(ReadOnlySpan<int> tokens, Span<float> logits, bool all, CancellationToken ct,
        bool decode = false, PromptMedia? media = null, int mediaIndex = 0)
    {
        int generation = _generation;
        bool completed = false;
        // Engine.Dispose cancels running work through its token.
        using CancellationTokenSource? linked = ct.CanBeCanceled
            ? CancellationTokenSource.CreateLinkedTokenSource(ct, _engine.DisposeToken)
            : null;
        try
        {
            _engine.Model.ForwardInto(tokens, _kv, logits, all, linked?.Token ?? _engine.DisposeToken, decode, _spec,
                media, mediaIndex);
            completed = true;
        }
        catch (Exception e) when (_engine.OnForwardFailed(e))
        {
            // Device lost: the cache is gone; BeginForward makes a new one next time.
            _kv.Forget();
            _lastLogits = null;
            throw;
        }
        finally
        {
            if (generation == _engine.Generation)
            {
                if (!completed && (_kv.IsRecurrent || _spec is not null))
                {
                    // The failed chunk may have advanced some recurrent layers (and the MTP layer): back to a state all
                    // layers share.
                    Truncate(_kv.Length);
                }
            }
        }
    }

    private void Truncate(int length)
    {
        // The cache may keep fewer tokens than asked (a recurrent layer returns to a checkpoint); its token log
        // follows.
        _kv.Truncate(length);
        _spec?.Truncate(_kv.Length);
        _lastLogits = null;
    }

    /// <summary>One speculative decode step after <paramref name="token"/> (sampled, not evaluated yet): the MTP head
    /// drafts up to <paramref name="depth"/> tokens, one forward pass evaluates the token and the drafts, and the
    /// sampler walks the rows: a draft it accepts (greedy: the argmax; else speculative sampling, which keeps the
    /// distribution) is decided and evaluated already; the first one it rejects is replaced by its own sample, and
    /// after all drafts the last row gives one more. Returns the decided tokens, all accepted by the sampler: the
    /// cache holds the token and every decided one but the last. The recurrent layers roll the rejected rows back
    /// through their speculation slots.</summary>
    private int[] SpeculativeStep(int token, Sampler sampler, int depth, GenerationStats stats, CancellationToken ct)
    {
        using (_engine.Gate.Enter())
        {
            BeginForward();
            MtpSpeculator spec = _spec ?? throw new InvalidOperationException("the model has no MTP draft head");
            _lastLogits = null;
            if (!_kv.Speculating)
            {
                _kv.BeginSpeculation();
            }
            int length = _kv.Length;
            // The verify batch must fit the cache: the token and its drafts.
            int n = Math.Min(depth, _kv.Capacity - length - 1);
            int[] drafts = n > 0 ? spec.Draft(token, n, ct) : [];
            int rows = drafts.Length + 1;
            int vocab = _engine.Config.VocabSize;
            _verifyLogits ??= new float[(SpeculativeOptions.MaxDepth + 1) * vocab];
            Span<int> batch = stackalloc int[rows];
            batch[0] = token;
            drafts.CopyTo(batch[1..]);
            Forward(batch, _verifyLogits.AsSpan(0, rows * vocab), all: true, ct, decode: true);

            var decided = new int[rows];
            int accepted = 0;
            while (true)
            {
                ReadOnlySpan<float> row = _verifyLogits.AsSpan(accepted * vocab, vocab);
                if (accepted == drafts.Length)
                {
                    decided[accepted] = sampler.Sample(row);
                    sampler.Accept(decided[accepted]);
                    break;
                }
                int t = sampler.SampleSpeculative(row, drafts[accepted], out bool ok);
                sampler.Accept(t);
                decided[accepted] = t;
                if (!ok)
                {
                    break;
                }
                accepted++;
            }
            stats.SpeculativeSteps++;
            stats.DraftedTokens += drafts.Length;
            stats.AcceptedDrafts += accepted;
            stats.DecodeEvals += accepted + 1;
            if (accepted < drafts.Length)
            {
                int target = length + 1 + accepted;
                int[] history = _kv.History(target).ToArray();
                Truncate(target);
                if (_kv.Length < target)
                {
                    // Not restored from a speculation slot (should not happen): replay the missing rows.
                    Forward(history.AsSpan(_kv.Length), _verifyLogits.AsSpan(0, vocab), all: false, ct, decode: true);
                }
            }
            return decided.AsSpan(0, accepted + 1).ToArray();
        }
    }

    /// <summary>Runs the MTP rows plain decode steps left for the draft head (<see cref="MtpSpeculator.CatchUpPending"/>).</summary>
    private void CatchUpDrafts()
    {
        using (_engine.Gate.Enter())
        {
            if (!_disposed && _generation == _engine.Generation && _spec is { } spec)
            {
                spec.CatchUpPending();
            }
        }
    }

    /// <summary>Stops keeping speculation slots for a plain decode step between speculative ones
    /// (<see cref="SpeculativeMode.Auto"/>): every evaluated row is decided, so nothing is left to roll back, and a
    /// recurrent layer would otherwise copy its state into a slot on every plain step. The next speculative step
    /// starts speculating again.</summary>
    private void PauseSpeculation()
    {
        using (_engine.Gate.Enter())
        {
            if (!_disposed && _generation == _engine.Generation)
            {
                _kv.EndSpeculation();
            }
        }
    }

    /// <summary>Ends the speculation <see cref="Generate"/> started: the cache drops what a speculative step evaluated
    /// beyond <paramref name="keep"/> (the length plain decoding would have reached) and its recurrent layers stop
    /// keeping speculation slots.</summary>
    private void EndSpeculation(int keep)
    {
        using (_engine.Gate.Enter())
        {
            if (_disposed || _generation != _engine.Generation || !_kv.Speculating)
            {
                return;
            }
            if (_kv.Length > keep)
            {
                Truncate(keep);
            }
            _kv.EndSpeculation();
        }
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
        int thinkOpen = tok.Find(_engine.Template.ThinkOpen) ?? -1, thinkClose = tok.Find(_engine.Template.ThinkClose) ?? -1;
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
        bool closedInPrompt = false;
        for (int i = prompt.Count - 1; i >= 0; i--)
        {
            if (prompt[i] == thinkClose)
            {
                closedInPrompt = true;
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

        // A grammar constrains the answer, not the reasoning. A reply that may still open its think block (the prompt
        // neither opened nor closed one) may start with <think>.
        TokenConstraint? constraint = options.Grammar is { } grammar ? new TokenConstraint(grammar, tok) : null;
        LastConstraint = constraint;
        if (constraint != null)
        {
            constraint.Active = !reasoning;
            constraint.ExtraToken = !reasoning && !closedInPrompt ? thinkOpen : -1;
            sampler.Constraint = constraint;
        }

        sw.Restart();
        // Speculative decoding: a step evaluates the sampled token and the MTP head's drafts in one pass and decides
        // the tokens after it (the accepted drafts, evaluated already, and one more that is not); they are emitted
        // one at a time below like sampled ones.
        int depth = Speculates && constraint == null ? Math.Clamp(options.SpeculativeDepth ?? int.MaxValue, 0, _engine.SpeculativeDepth) : 0;
        // Auto measures both kinds of step and keeps the faster one; its averages carry over to the next generation.
        SpeculationController? adaptive = depth == 0 ? null
            : _adaptive ?? (_engine.Options.Speculative.Mode == SpeculativeMode.Auto
                ? _adaptive = new SpeculationController(_engine.Options.Tuning.SpeculativeProbe)
                : null);
        long stepStart = 0;
        int steps = 0;
        bool lastSpeculative = false;
        int lastTokens = 0; // tokens the last step decided (0: no step yet, or the first, which is not measured)
        int[] decided = [];
        int next = 0;
        // The cache length plain decoding would leave behind when the loop stops here (the reply's tokens are all
        // evaluated, except one that stopped it); a speculative step may have evaluated more.
        int keep = prompt.Count;
        try
        {
            for (int n = 0; ; n++)
            {
                ct.ThrowIfCancellationRequested();
                if (options.MaxTokens is int max && n >= max)
                {
                    stats.FinishReason = FinishReason.Length;
                    break;
                }
                int token;
                if (next < decided.Length)
                {
                    token = decided[next++];
                }
                else
                {
                    token = sampler.Sample(logits);
                    sampler.Accept(token);
                }
                if (tok.IsEog(token))
                {
                    stats.FinishReason = FinishReason.Stop;
                    break;
                }
                stats.GeneratedTokens++;
                if (constraint != null)
                {
                    if (constraint.Active && token == constraint.ExtraToken)
                    {
                        constraint.Active = false; // the reply opened its think block
                    }
                    else if (token == thinkClose && !constraint.Active)
                    {
                        constraint.Active = true;
                    }
                    else
                    {
                        constraint.Accept(token);
                    }
                    constraint.ExtraToken = -1;
                }
                // Plain decoding has evaluated every token before this one.
                keep = prompt.Count + stats.GeneratedTokens - 1;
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
                if (keep >= _kv.Capacity)
                {
                    stats.FinishReason = FinishReason.Length;
                    break;
                }
                keep++;
                if (next < decided.Length)
                {
                    continue; // a speculative step evaluated this token, and decided the next one
                }
                bool speculate = depth > 0 && (adaptive?.Next() ?? true);
                if (speculate && adaptive is not null)
                {
                    // The MTP rows that plain steps left are their upkeep: run them before the speculative step's
                    // clock starts.
                    CatchUpDrafts();
                }
                long now = Stopwatch.GetTimestamp();
                if (adaptive is not null && lastTokens > 0)
                {
                    adaptive.Record(lastSpeculative, Stopwatch.GetElapsedTime(stepStart, now).TotalSeconds, lastTokens);
                }
                stepStart = now;
                lastSpeculative = speculate;
                if (lastSpeculative)
                {
                    decided = SpeculativeStep(token, sampler, depth, stats, ct);
                    next = 0;
                    lastTokens = steps == 0 ? 0 : decided.Length;
                }
                else
                {
                    if (depth > 0 && _kv.Speculating)
                    {
                        PauseSpeculation();
                    }
                    logits = EvalDecode(token, ct);
                    stats.DecodeEvals++;
                    lastTokens = steps == 0 ? 0 : 1;
                }
                steps++;
                stats.DecodeSeconds = sw.Elapsed.TotalSeconds;
                if (experts1 is { } d0 && _engine.ExpertStats is { } d1)
                {
                    stats.DecodeExperts = d1 - d0;
                }
            }
        }
        finally
        {
            if (depth > 0)
            {
                EndSpeculation(keep);
            }
            _engine.RecordDecode(stats);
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
        Prompt prompt = BuildChatPrompt(messages, options.ReasoningEffort);
        return GenerateAsync(prompt, sampling, options.Generation, ct);
    }

    /// <summary>The prompt of a chat with the engine's template: the template's tags as special tokens, the message
    /// contents as plain text, each image as its tokens (<see cref="Engine.TokenizePrompt"/>).
    /// <paramref name="reasoningEffort"/>: thinking off, or on at the default or a given effort (effort levels are
    /// Qwen4's; the other templates only think or not).</summary>
    public Prompt BuildChatPrompt(IEnumerable<ChatMessage> messages, ReasoningEffort reasoningEffort = ReasoningEffort.Default)
    {
        IChatTemplate template = _engine.Template;
        (bool thinking, string? effort) = template.Reasoning(reasoningEffort);
        var options = new ChatTemplateOptions { EnableThinking = thinking, ReasoningEffort = effort };
        return _engine.TokenizePrompt(template.RenderSegments(messages.ToList(), options));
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
            _engine.Unregister(this);
            _spec?.Dispose();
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
