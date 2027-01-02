using System.Diagnostics;
using System.Runtime.CompilerServices;
using DirectLLM.Model;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Runtime.PrefixCache;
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
/// <see cref="IsReasoning"/> marks the reasoning, its think tags included.</summary>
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
    internal IReadOnlySet<int>? RenderTokens { get; init; }

    /// <summary>Drafts per speculative decode step, when the engine loaded the model's MTP draft head: null = the
    /// engine's (<see cref="Engine.SpeculativeDepth"/>), 0 = decode plainly, at most the engine's.</summary>
    public int? SpeculativeDepth { get; init; }

    /// <summary>A grammar the answer must follow (e.g. <see cref="Grammar.FromJsonSchema(string)"/>), or null. Only
    /// the answer is constrained: a think block (opened by the prompt, or by the reply's first token when the prompt
    /// leaves that open) is free, and the grammar starts after &lt;/think&gt;. The reply can end only where the grammar's
    /// sentence is complete. A constrained generation does not speculate.</summary>
    public Grammar? Grammar { get; init; }

    /// <summary>Generate one of a few texts instead of a reply (the tool a forced call goes to), or null.</summary>
    internal TokenChoice? Choice { get; init; }

    /// <summary>Reuse the cached prefix of earlier requests (llama.cpp's cache_prompt); false reads the whole prompt
    /// from an empty cache (the prefix cache still parks the conversation it replaces).</summary>
    internal bool CachePrompt { get; init; } = true;
}

/// <summary>A generation of exactly one sentence of <paramref name="Grammar"/>, which holds from the first token whatever
/// the reply's framing says; <paramref name="EndToken"/>, a control token, ends the sentence and the generation.</summary>
internal sealed record TokenChoice(Grammar Grammar, int EndToken);

public sealed record GenerationStats
{
    public int PromptTokens { get; internal set; }
    public int ReusedTokens { get; internal set; }
    public double PrefillSeconds { get; internal set; }
    public int GeneratedTokens { get; internal set; }
    public double DecodeSeconds { get; internal set; }
    public FinishReason? FinishReason { get; internal set; }

    public double PrefillTokensPerSecond => PrefillSeconds > 0 ? (PromptTokens - ReusedTokens) / PrefillSeconds : 0;

    /// <summary>Where the <see cref="ReusedTokens"/> came from: the live cache, or a conversation the prefix cache
    /// restored from RAM (docs/design-prefix-cache.md).</summary>
    public PrefixSource PrefixSource { get; internal set; }

    /// <summary>Tokens of the restored conversation the prompt kept (<see cref="ReusedTokens"/> when restored) and
    /// the bytes uploaded.</summary>
    internal int RestoredTokens { get; set; }
    internal long RestoredBytes { get; set; }

    /// <summary>Tokens and bytes of the live state parked in RAM before this request replaced it.</summary>
    internal int ParkedTokens { get; set; }
    internal long ParkedBytes { get; set; }

    /// <summary>Entries the prefix cache evicted for this request (over its budget or under RAM pressure; not the
    /// ones a newer state of the same conversation replaced), and their tokens.</summary>
    internal int EvictedEntries { get; set; }
    internal long EvictedTokens { get; set; }

    /// <summary>The length of an evicted conversation this prompt starts like, when nothing reusable was left of it
    /// (the request lost a prefix the prefix cache had held); 0 otherwise.</summary>
    internal int LostTokens { get; set; }

    /// <summary>Seconds of parking and restoring (not in <see cref="PrefillSeconds"/>, so the prefill rate stays a
    /// rate).</summary>
    internal double SwapSeconds { get; set; }

    /// <summary>Tokens and bytes of the conversation held in VRAM while this request ran in a temporary KV.</summary>
    internal int HeldTokens { get; set; }
    internal long HeldBytes { get; set; }

    /// <summary>Seconds of the disk read when the prefix came from disk (within <see cref="SwapSeconds"/>).</summary>
    internal double DiskReadSeconds { get; set; }

    /// <summary>Host bytes this request queued for the disk writer (a stable head or a shared prefix, T1 and T2).</summary>
    internal long DiskQueuedBytes { get; set; }

    /// <summary>Decode speed: forward passes after the first sampled token over their time.</summary>
    public double DecodeTokensPerSecond => DecodeSeconds > 0 ? DecodeEvals / DecodeSeconds : 0;

    /// <summary>Tokens the decode steps advanced (one per plain step; the accepted drafts and one more per
    /// speculative step).</summary>
    internal int DecodeEvals { get; set; }

    /// <summary>Speculative decode steps (a draft and its verify pass).</summary>
    internal int SpeculativeSteps { get; set; }

    /// <summary>Plain decode steps of a generation that could speculate (<see cref="SpeculativeMode.Auto"/> chose
    /// plain decoding for them).</summary>
    internal int PlainSteps => DecodeEvals - AcceptedDrafts - SpeculativeSteps;

    /// <summary>Tokens the MTP draft head proposed, and how many of them the model accepted.</summary>
    public int DraftedTokens { get; internal set; }

    public int AcceptedDrafts { get; internal set; }

    /// <summary>Accepted drafts over drafted ones (0 without speculation).</summary>
    public double AcceptanceRate => DraftedTokens > 0 ? (double)AcceptedDrafts / DraftedTokens : 0;

    /// <summary>Routed-expert statistics of the prompt and of the generated tokens (null unless MoE runs on the GPU).</summary>
    internal Model.ExpertStatsSnapshot? PrefillExperts { get; set; }

    internal Model.ExpertStatsSnapshot? DecodeExperts { get; set; }
}

/// <summary>Where a request's reused prompt tokens came from.</summary>
public enum PrefixSource
{
    /// <summary>Nothing was reused.</summary>
    None,

    /// <summary>The live KV cache.</summary>
    Live,

    /// <summary>A conversation the prefix cache had parked in RAM, restored for this request.</summary>
    Restored,

    /// <summary>A prefix the prefix cache kept on disk, restored for this request
    /// (docs/design-prefix-cache.md, "Restore from disk").</summary>
    Disk,
}

/// <summary>A conversation state: the tokens in the KV cache and the cache itself.
/// <see cref="Sync"/> keeps the longest common prefix of the cached tokens and a new prompt (ds4 session_sync).
///
/// <see cref="Tokens"/> is the cache's token log (<see cref="KvCache.Tokens"/>), so it always matches the cache: a
/// forward pass that fails or is cancelled part-way keeps the batches it completed (and their tokens). After device loss (see <see cref="Engine"/>) the cache is recreated and
/// the token history cleared before the next forward pass, so <see cref="Sync"/> re-prefills the whole prompt.</summary>
public sealed partial class Session : IDisposable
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
    private int _livePromptLength; // the prompt of the last Sync on the live state (the prefix cache's continuation test)
    private bool _disposed;

    /// <summary>The KV cache (replaced after device loss).</summary>
    internal KvCache Kv => _kv;

    /// <summary>Test hook: a decode step that would bring the cache to this many tokens fails as a KV cache that cannot
    /// grow does (null: off).</summary>
    internal int? FailKvGrowthAtForTest { get; set; }

    /// <summary>The tokens in the cache (a live view of its token log).</summary>
    public IReadOnlyList<int> Tokens => _kv.Tokens;
    public GenerationStats LastStats { get; private set; } = new();

    /// <summary>The grammar constraint of the last generation (its statistics), or null if it had none.</summary>
    internal TokenConstraint? LastConstraint { get; private set; }
    public int ContextSize => _kv.Capacity;

    /// <summary>The engine this session runs on.</summary>
    public Engine Engine => _engine;

    internal Session(Engine engine)
    {
        _engine = engine;
        _generation = engine.Generation;
        _kv = engine.Model.CreateKvCache(engine.ContextSize);
        engine.RecordPrefixLayouts(_kv.Layouts);
        _spec = CreateSpeculator(_kv);
        HoldPlannedKv();
        engine.Register(this);
    }

    /// <summary>Under the gate, before the engine rebuilds its model with layers on other devices: copies the KV cache
    /// (and the MTP layer's) to the host and releases it. Null when the session has nothing to keep (disposed, or
    /// its cache was lost with the device). The draft head's pending feature rows are run first (all but the last
    /// few, whose features the new head does not have: their MTP rows run on zero features, which only costs draft
    /// acceptance). The device must have no recorded work left (<see cref="Transformer.FlushDevices"/>), which the
    /// engine does after <see cref="PrepareForRebuild"/>.</summary>
    internal SessionSnapshot? SaveForRebuild()
    {
        if (_disposed || _generation != _engine.Generation)
        {
            return null;
        }
        SessionSnapshot state = Snapshot();
        _spec?.Dispose();
        _spec = null;
        _kv.Dispose();
        return state;
    }

    /// <summary>The host copy of the cache and the draft head's cache, after <see cref="PrepareForRebuild"/> and a
    /// flush of the devices.</summary>
    private SessionSnapshot Snapshot()
    {
        KvCacheState main = _kv.Save();
        return new(main, _spec?.Kv.Save(), _livePromptLength, LiveAnchorsUpTo(main.Length), _kv.Layouts)
        {
            DraftLayouts = _spec?.Kv.Layouts,
            NoDisk = _liveNoDisk,
            Displaced = _displaced,
            Returned = _returned,
        };
    }

    /// <summary>Records what must run before <see cref="SaveForRebuild"/> on the old model: the recurrent layers back to
    /// a length they hold, and the draft head's pending rows.</summary>
    internal void PrepareForRebuild()
    {
        if (_disposed || _generation != _engine.Generation)
        {
            return;
        }
        EndHold();
        Settle();
    }

    /// <summary>The live state ready to be saved: the recurrent layers at a length they hold, the draft head's rows run.</summary>
    private void Settle()
    {
        if (_kv.IsRecurrent && !_kv.HoldsLength)
        {
            Truncate(_kv.Length);
        }
        _spec?.CatchUpPending();
    }

    /// <summary>After the engine rebuilt its model: a new KV cache on the new model's devices holding
    /// <paramref name="state"/> (null: an empty one). If the state cannot be restored (no memory for the cache), the
    /// session starts over as after a device loss.</summary>
    internal void RestoreAfterRebuild(SessionSnapshot? state)
    {
        if (_disposed)
        {
            return;
        }
        // A session that missed an earlier replacement of the model still holds caches of the old one.
        DropHeld();
        // If this throws (no memory for the cache), the generation stays behind and the next forward pass makes a
        // new cache as after a device loss.
        _spec?.Dispose();
        _spec = null;
        _kv.Dispose();
        _kv = _engine.Model.CreateKvCache(_engine.ContextSize);
        _generation = _engine.Generation;
        _spec = CreateSpeculator(_kv);
        HoldPlannedKv();
        if (state is null)
        {
            _lastLogits = null;
            _livePromptLength = 0;
            return;
        }
        try
        {
            Load(state);
        }
        catch (Exception e) when (e is not Gpu.DeviceRemovedException)
        {
            _engine.LogWarning($"a session lost its {state.Length} cached tokens in the rebuild ({e.Message})");
            ClearLive();
        }
    }

    /// <summary>Under the gate: a host copy of the session's state that <see cref="Resume"/> can restore later, the live
    /// state unchanged (the recurrent layers settle on a length they hold and the draft head runs its pending rows,
    /// which neither changes what the cache holds).</summary>
    internal SessionSnapshot Park()
    {
        Settle();
        _engine.Model.FlushDevices();
        return Snapshot();
    }

    /// <summary>Under the gate: makes the live cache hold <paramref name="state"/> instead of what it holds. On failure
    /// (no memory to grow the cache) the cache is empty and the exception is rethrown.</summary>
    internal void Resume(SessionSnapshot state)
    {
        try
        {
            Load(state);
        }
        catch
        {
            ClearLive();
            throw;
        }
    }

    /// <summary>Loads <paramref name="state"/> into the current caches.</summary>
    private void Load(SessionSnapshot state)
    {
        _lastLogits = null;
        _engine.Model.FlushDevices();
        _kv.Restore(state.Main, _restoreMedia);
        _spec?.Restore(state.Draft, _kv.Length);
        _livePromptLength = state.WholePromptLength; // a cancelled prompt is not returned to by what shares its beginning
        (_displaced, _returned) = (state.Displaced, state.Returned);
        SetLiveAnchors(state.Anchors);
    }

    /// <summary>Empties the live caches (under the gate).</summary>
    private void ClearLive()
    {
        _lastLogits = null;
        _livePromptLength = 0;
        _displaced = _returned = false;
        SetLiveAnchors([]);
        _kv.Clear();
        _spec?.Clear();
    }

    /// <summary>Takes the VRAM the plan set aside for this session's KV now (<see cref="Transformer.KvPlanned"/>), once both
    /// caches exist: the conversation then reaches the planned context whatever other programs take.</summary>
    private void HoldPlannedKv()
    {
        if (_engine.Model.KvPlanned is { } planned)
        {
            _kv.HoldCapacity(planned);
            _spec?.Kv.HoldCapacity(planned);
        }
    }

    /// <summary>The MTP draft head's side of this session when the model has one (it follows every forward pass of
    /// the session, so it can draft at any point), else null.</summary>
    private MtpSpeculator? CreateSpeculator(KvCache kv)
    {
        if (_engine.Model.Mtp is not { } head)
        {
            return null;
        }
        var spec = new MtpSpeculator(head, kv.Capacity)
        {
            Main = kv,
            IsText = t => _engine.Tokenizer.TypeOf(t) == TokenType.Normal,
        };
        spec.Kv.Reclaim = _engine.Model.KvReclaim;
        return spec;
    }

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
            if (_held is not null)
            {
                if (_engine.IsDeviceLost || _generation != _engine.Generation)
                {
                    DropHeld();
                }
                else
                {
                    try
                    {
                        ReturnToHeld();
                    }
                    catch (Exception e)
                    {
                        if (e is Gpu.DeviceRemovedException)
                        {
                            _engine.OnForwardFailed(e);
                        }
                        ClearLive();
                        throw;
                    }
                }
            }
            ClearLive();
        }
    }

    /// <summary>Makes the cache hold <paramref name="tokens"/>: keeps the common prefix, evaluates the rest and
    /// returns the logits of the last token. Returns the number of reused tokens via <paramref name="reused"/>.
    /// A <see cref="Prompt"/> passed as a plain list keeps its images (<see cref="Sync(Prompt, out int, CancellationToken)"/>).</summary>
    internal float[] Sync(IReadOnlyList<int> tokens, out int reused, CancellationToken ct = default) =>
        tokens is Prompt prompt ? Sync(prompt, out reused, ct) : Sync(tokens, null, true, null, out reused, ct);

    /// <summary><see cref="Sync(IReadOnlyList{int}, out int, CancellationToken)"/> for a prompt with images: a cached
    /// image placeholder counts as common prefix only when it holds the same image.</summary>
    internal float[] Sync(Prompt prompt, out int reused, CancellationToken ct = default) =>
        Sync(prompt, prompt.Media, true, null, out reused, ct);

    /// <summary>What the prefix cache did in the last <see cref="Sync"/> (copied into the generation's statistics).</summary>
    private PrefixEvent _lastPrefix;

    /// <param name="cachePrompt">False: reuse nothing (llama.cpp's cache_prompt false), the cache is refilled from
    /// the first token; the prefix cache still parks the state it replaces.</param>
    /// <param name="maxTokens">The reply limit, which sizes a temporary KV (null: unknown).</param>
    private float[] Sync(IReadOnlyList<int> tokens, PromptMedia? media, bool cachePrompt, int? maxTokens, out int reused,
        CancellationToken ct)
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
            _waits = new DiskWaits();
            using Engine.WriteScope wait = WaitForWrites(ct);
            _lastPrefix = default;
            // Before comparing with the history: a recovered device means an empty cache.
            BeginForward(turnStart: true);
            _prompt = _engine.PrefixStore is { } s0 ? new PromptChain(tokens, media, s0.Chain) : null;
            int lcp = LiveCommonPrefix(tokens, media);
            if (cachePrompt && lcp == tokens.Count && lcp == _kv.Length && _lastLogits != null)
            {
                reused = lcp;
                _returned |= _displaced;
                _lastPrefix = new PrefixEvent { Source = PrefixSource.Live, HeldTokens = Held.Tokens, HeldBytes = Held.Bytes };
                return _lastLogitsShared ? (float[])_lastLogits.Clone() : _lastLogits;
            }
            if (_engine.PrefixStore is { } store)
            {
                lcp = ConsultPrefixCache(store, tokens, media, lcp, cachePrompt, maxTokens, ct);
                if (cachePrompt && lcp == tokens.Count && lcp == _kv.Length && _lastLogits is { } kept)
                {
                    reused = lcp; // the held conversation came back at this very prompt
                    _lastPrefix = _lastPrefix with { Source = PrefixSource.Live };
                    return kept;
                }
            }
            else if (!cachePrompt)
            {
                lcp = 0;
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
            _livePromptLength = tokens.Count;
            _liveNoDisk = !cachePrompt;
            LogRestore(lcp);
            if (lcp > 0 && _lastPrefix.Source == PrefixSource.None)
            {
                _lastPrefix = _lastPrefix with { Source = PrefixSource.Live };
            }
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
                // Batches also end at the anchor positions, where the recurrent states are copied out
                // (docs/design-prefix-cache.md, "Anchors").
                int at = 0;
                try
                {
                    foreach (Cut cut in AnchorCuts(lcp, lcp + head))
                    {
                        Eval(rest.AsSpan(at, cut.Position - lcp - at), ct, media, lcp + at);
                        at = cut.Position - lcp;
                        CaptureAnchor(cut);
                    }
                    Eval(rest.AsSpan(at, head - at), ct, media, lcp + at);
                    return Eval(rest.AsSpan(head), ct, media, lcp + head);
                }
                finally
                {
                    FinishAnchors();
                }
            }
            return Eval(rest, ct, media, lcp);
        }
    }

    /// <summary>The common prefix of the live cache and <paramref name="tokens"/>: token ids, and for image
    /// placeholders (which share one id) the media key.</summary>
    private int LiveCommonPrefix(IReadOnlyList<int> tokens, PromptMedia? media)
    {
        ReadOnlySpan<int> cached = _kv.History(_kv.Length);
        int max = Math.Min(cached.Length, tokens.Count);
        int lcp = 0;
        while (lcp < max && cached[lcp] == tokens[lcp] && _kv.MediaKey(lcp) == (media?.KeyAt(lcp) ?? 0))
        {
            lcp++;
        }
        return lcp;
    }

    /// <summary>Prompt tokens evaluated separately at the end of a <see cref="Sync"/> on a recurrent model (see there).</summary>
    internal const int RecurrentCheckpointTail = 4;

    /// <summary>Appends tokens to the cache and returns the logits of the last one. After device loss the history
    /// is gone and the tokens start a new sequence (use <see cref="Sync"/> to re-prefill a whole prompt).</summary>
    internal float[] Eval(ReadOnlySpan<int> tokens, CancellationToken ct = default) => Eval(tokens, ct, null, 0);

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
    internal float[] EvalAll(ReadOnlySpan<int> tokens, CancellationToken ct = default)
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
        _engine.EnsureReady(turnStart ? this : null);
        if (_generation != _engine.Generation)
        {
            _lastLogits = null;
            DropHeld();
            _spec?.Dispose();
            _spec = null;
            _kv.Dispose();
            _kv = _engine.Model.CreateKvCache(_engine.ContextSize);
            _spec = CreateSpeculator(_kv);
            HoldPlannedKv();
            _generation = _engine.Generation;
            _livePromptLength = 0;
            SetLiveAnchors([]);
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

    /// <summary>Runs the model (under the gate); the cache's token log keeps the tokens of batches that completed even
    /// if a later batch fails or is cancelled. A <paramref name="decode"/>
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
            GrowBesideHeld(tokens.Length, ct);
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
                    // The failed batch may have advanced some recurrent layers (and the MTP layer): back to a state all
                    // layers share.
                    Truncate(_kv.Length);
                }
            }
        }
    }

    private void Truncate(int length)
    {
        // The cache may keep fewer tokens than asked (a recurrent layer returns to a checkpoint, or to an anchor of
        // the prefix cache on this prefix); its token log follows.
        if (_kv.IsRecurrent && AnchorFor(length) is { } anchor && anchor.States is { } states)
        {
            _engine.Model.FlushDevices();
            _kv.Truncate(anchor.Position, states);
            _engine.PrefixStore?.UseAnchor(anchor);
        }
        else
        {
            _kv.Truncate(length);
        }
        _spec?.Truncate(_kv.Length);
        _lastLogits = null;
        DropLiveAnchorsAbove(_kv.Length);
    }

    /// <summary>Generates from a prompt (token ids), streaming text pieces. Synchronous; see <see cref="GenerateAsync"/>.
    /// The prompt is prefilled (<see cref="Prefill"/>), then each step samples a token (or takes one a speculative
    /// step decided, <see cref="SpeculativeDecoder"/>), hands it to the reply (<see cref="ReplyTracker"/>: think block,
    /// grammar, text, stop strings) and evaluates it, until the reply ends.</summary>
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
        var reply = new ReplyTracker(tok, _engine.Template, prompt, options);

        float[] logits = Prefill(prompt, options, stats, ct, out Model.ExpertStatsSnapshot? experts);
        LastConstraint = reply.Constraint;
        if (reply.Constraint is { } constraint)
        {
            sampler.Constraint = constraint;
        }

        var sw = Stopwatch.StartNew();
        // A constrained generation does not speculate.
        int depth = Speculates && reply.Constraint == null
            ? Math.Clamp(options.SpeculativeDepth ?? int.MaxValue, 0, _engine.SpeculativeDepth)
            : 0;
        var decoder = new SpeculativeDecoder(this, depth, stats.PromptTokens - stats.ReusedTokens);
        // The cache length plain decoding would leave behind when the loop stops here (the reply's tokens are all
        // evaluated, except one that stopped it); a speculative step may have evaluated more.
        int keep = prompt.Count;
        bool ended = false;
        try
        {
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
                    if (!decoder.TryTakeDecided(out int token))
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
                    // Plain decoding has evaluated every token before this one.
                    keep = prompt.Count + stats.GeneratedTokens - 1;
                    yield return reply.Push(token, out bool stop);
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
                    if (decoder.HasDecided)
                    {
                        continue; // a speculative step evaluated this token, and decided the next one
                    }
                    try
                    {
                        if (FailKvGrowthAtForTest is int failAt && keep >= failAt)
                        {
                            throw new ContextOverflowException($"The KV cache cannot grow past {keep - 1} tokens ({keep} needed): " +
                                "no video memory is left for it (a failure injected by a test).");
                        }
                        logits = decoder.Step(token, sampler, stats, ct) ?? logits;
                    }
                    catch (ContextOverflowException e)
                    {
                        // The KV cache could not grow (no VRAM left to take back) before the end of the context, which the
                        // check above handles: an error, never a length stop that would pass a cut reply off as a limit
                        // reached. The cache keeps everything before this token (a growth fails before anything is recorded).
                        _engine.LogWarning(e.Message);
                        throw new ContextOverflowException(
                            $"The reply stopped after {stats.GeneratedTokens} tokens, with the conversation at {keep - 1} of " +
                            $"{_kv.Capacity} tokens: {e.Message}");
                    }
                    RecordDecodeStep(stats, sw, experts);
                }
            }
            finally
            {
                try
                {
                    decoder.End(keep);
                }
                catch (Exception e)
                {
                    EndTurn(e);
                    ended = true;
                    throw;
                }
                // Under the gate: the next turn's layer rebuild check reads what RecordDecode writes.
                using (_engine.Gate.Enter())
                {
                    _engine.RecordDecode(stats);
                }
            }
            if (reply.Flush() is { } tail)
            {
                yield return tail;
            }
        }
        finally
        {
            // After the last piece: a long prefix takes a moment to read back.
            if (!ended)
            {
                FinishTurn(options.CachePrompt, ct);
            }
        }
    }

    /// <summary>After a reply: the writes of the disk tier (<see cref="QueueTurnWrites"/>), then the end of the turn.</summary>
    private void FinishTurn(bool cachePrompt, CancellationToken ct)
    {
        Exception? failure = null;
        try
        {
            using (_engine.Gate.Enter())
            {
                // Not when another session's request replaced the model since the last token.
                if (!ct.IsCancellationRequested && !_disposed && _generation == _engine.Generation)
                {
                    QueueTurnWrites(cachePrompt);
                }
            }
        }
        catch (Gpu.DeviceRemovedException e)
        {
            failure = e; // the reply is whole; the next request recovers the device
        }
        catch (Exception e) when (e is IOException or OutOfMemoryException or InvalidOperationException)
        {
            _engine.LogWarning($"prefix-cache: not written to disk ({e.Message})");
        }
        finally
        {
            EndTurn(failure);
        }
    }

    /// <summary>Makes the cache hold <paramref name="prompt"/> (<see cref="Sync(IReadOnlyList{int}, out int, CancellationToken)"/>)
    /// and records the prefill's statistics; <paramref name="experts"/> is the expert statistics after it, from which
    /// the decode's are counted.</summary>
    private float[] Prefill(IReadOnlyList<int> prompt, GenerationOptions options, GenerationStats stats, CancellationToken ct,
        out Model.ExpertStatsSnapshot? experts)
    {
        var sw = Stopwatch.StartNew();
        Model.ExpertStatsSnapshot? before = _engine.ExpertStats;
        float[] logits;
        int reused;
        _inTurn = true;
        try
        {
            logits = Sync(prompt, (prompt as Prompt)?.Media, options.CachePrompt, options.MaxTokens, out reused, ct);
        }
        catch (Exception e)
        {
            EndTurn(e);
            throw;
        }
        PrefixEvent p = _lastPrefix;
        _engine.RecordPrefill(prompt.Count - reused, sw.Elapsed.TotalSeconds - p.SwapSeconds);
        stats.ReusedTokens = reused;
        stats.PrefixSource = reused > 0 ? p.Source : PrefixSource.None;
        stats.RestoredTokens = p.RestoredTokens;
        stats.RestoredBytes = p.RestoredBytes;
        stats.ParkedTokens = p.ParkedTokens;
        stats.ParkedBytes = p.ParkedBytes;
        stats.EvictedEntries = p.EvictedEntries;
        stats.EvictedTokens = p.EvictedTokens;
        stats.LostTokens = p.LostTokens;
        stats.SwapSeconds = p.SwapSeconds;
        stats.HeldTokens = p.HeldTokens;
        stats.HeldBytes = p.HeldBytes;
        stats.DiskReadSeconds = p.DiskReadSeconds;
        stats.PrefillSeconds = Math.Max(0, sw.Elapsed.TotalSeconds - p.SwapSeconds);
        experts = _engine.ExpertStats;
        if (before is { } e0 && experts is { } e1)
        {
            stats.PrefillExperts = e1 - e0;
        }
        return logits;
    }

    /// <summary>After a decode step: the decode time so far (<paramref name="decode"/> started with the first step) and
    /// the expert statistics since <paramref name="prefilled"/>.</summary>
    private void RecordDecodeStep(GenerationStats stats, Stopwatch decode, Model.ExpertStatsSnapshot? prefilled)
    {
        stats.DecodeSeconds = decode.Elapsed.TotalSeconds;
        if (prefilled is { } d0 && _engine.ExpertStats is { } d1)
        {
            stats.DecodeExperts = d1 - d0;
        }
    }

    /// <summary>Async streaming wrapper: waits for the engine gate asynchronously (FIFO with other sessions), then
    /// runs each step on the thread pool while holding it.</summary>
    public async IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling,
        GenerationOptions? options = null, [EnumeratorCancellation] CancellationToken ct = default)
    {
        IEnumerator<TokenPiece> e = Generate(prompt, sampling, options, ct).GetEnumerator();
        bool more = true;
        try
        {
            while (more)
            {
                using (EngineGate.Lease lease = await _engine.Gate.EnterAsync(ct).ConfigureAwait(false))
                {
                    more = await Task.Run(() => lease.Run(e.MoveNext), ct).ConfigureAwait(false);
                }
                if (more)
                {
                    yield return e.Current;
                }
            }
        }
        finally
        {
            if (more)
            {
                // Stopped early (the consumer broke off, a cancellation, an error): the generation's own cleanup takes
                // the gate, so run it under an awaited lease rather than blocking this continuation's thread on it.
                using EngineGate.Lease lease = await _engine.Gate.EnterAsync(CancellationToken.None).ConfigureAwait(false);
                await Task.Run(() => lease.Run(() =>
                {
                    e.Dispose();
                    return true;
                })).ConfigureAwait(false);
            }
            else
            {
                e.Dispose();
            }
        }
    }

    /// <summary>The prompt of a chat with the engine's template: the template's tags as special tokens, the message
    /// contents as plain text, each image as its tokens (<see cref="Engine.TokenizePrompt"/>).
    /// <paramref name="reasoningEffort"/>: thinking off, or on at the default or a given effort
    /// (<see cref="IChatTemplate.SettleEffort"/>).</summary>
    public Prompt BuildChatPrompt(IEnumerable<ChatMessage> messages, ReasoningEffort reasoningEffort = ReasoningEffort.Default)
    {
        IChatTemplate template = _engine.Template;
        var options = new ChatTemplateOptions { EnableThinking = reasoningEffort.Thinks(), ReasoningEffort = reasoningEffort };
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
            DropHeld();
            _spec?.Dispose();
            _kv.Dispose();
        }
    }
}

