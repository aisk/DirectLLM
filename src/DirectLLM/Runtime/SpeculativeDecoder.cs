using System.Diagnostics;

namespace DirectLLM.Runtime;

public sealed partial class Session
{
    /// <summary>The decode steps of one <see cref="Generate"/>: after each emitted token, either a plain step (the
    /// token evaluated, its logits returned for sampling) or, when the model drafts with its MTP head, a speculative
    /// step that evaluates the token with the head's drafts in one pass and decides the tokens after it (the accepted
    /// drafts, evaluated already, and one more that is not), handed out one at a time by <see cref="TryTakeDecided"/>.
    /// With <see cref="SpeculativeMode.Auto"/> it times both kinds of step and keeps the faster one
    /// (<see cref="SpeculationController"/>, whose averages carry over to the session's next generation). The KV cache,
    /// the gate and the forward pass stay the session's.</summary>
    private sealed class SpeculativeDecoder
    {
        private readonly Session _s;
        private readonly int _depth;
        private readonly SpeculationController? _adaptive;
        private int[] _decided = [];
        private int _next;
        private long _stepStart;
        private bool _lastSpeculative;
        private int _lastTokens; // tokens the last step decided
        private bool _measureLast; // whether the last step's time and tokens go to the controller

        /// <summary>Speculates up to <paramref name="depth"/> drafts per step (0: every step is plain) after a prompt that
        /// evaluated <paramref name="prefilled"/> tokens.</summary>
        public SpeculativeDecoder(Session session, int depth, int prefilled = 0)
        {
            _s = session;
            _depth = depth;
            _adaptive = depth == 0 ? null
                : session._adaptive ?? (session._engine.Options.Speculative.Mode == SpeculativeMode.Auto
                    ? session._adaptive = new SpeculationController(session._engine.Options.Debug.SpeculativeProbe)
                    : null);
            _adaptive?.BeginGeneration(prefilled);
        }

        /// <summary>Whether the last speculative step left a decided token to emit (it was evaluated already).</summary>
        public bool HasDecided => _next < _decided.Length;

        /// <summary>The next token the last speculative step decided, if one is left.</summary>
        public bool TryTakeDecided(out int token)
        {
            if (_next < _decided.Length)
            {
                token = _decided[_next++];
                return true;
            }
            token = 0;
            return false;
        }

        /// <summary>Evaluates <paramref name="token"/> (emitted, not evaluated yet) in a plain or a speculative step.
        /// Returns the logits of a plain step; null after a speculative step, whose decided tokens come next.</summary>
        public float[]? Step(int token, Sampler sampler, GenerationStats stats, CancellationToken ct)
        {
            bool speculate = _depth > 0 && (_adaptive?.Next() ?? true);
            if (speculate && _adaptive is not null)
            {
                // The MTP rows that plain steps left are their upkeep: run them before the speculative step's clock
                // starts.
                CatchUpDrafts();
            }
            long now = Stopwatch.GetTimestamp();
            if (_adaptive is not null && _measureLast)
            {
                _adaptive.Record(_lastSpeculative, Stopwatch.GetElapsedTime(_stepStart, now).TotalSeconds, _lastTokens);
            }
            _stepStart = now;
            _lastSpeculative = speculate;
            _measureLast = _adaptive?.Measures ?? false;
            float[]? logits = null;
            if (speculate)
            {
                _decided = Speculate(token, sampler, stats, ct);
                _next = 0;
                _lastTokens = _decided.Length;
            }
            else
            {
                if (_depth > 0 && _s._kv.Speculating)
                {
                    PauseSpeculation();
                }
                logits = _s.EvalDecode(token, ct);
                stats.DecodeEvals++;
                _lastTokens = 1;
            }
            return logits;
        }

        /// <summary>One speculative decode step after <paramref name="token"/> (sampled, not evaluated yet): the MTP
        /// head drafts up to the depth's tokens, one forward pass evaluates the token and the drafts, and the sampler
        /// walks the rows: a draft it accepts (greedy: the argmax; else speculative sampling, which keeps the
        /// distribution) is decided and evaluated already; the first one it rejects is replaced by its own sample, and
        /// after all drafts the last row gives one more. Returns the decided tokens, all accepted by the sampler: the
        /// cache holds the token and every decided one but the last. The recurrent layers roll the rejected rows back
        /// through their speculation slots.</summary>
        private int[] Speculate(int token, Sampler sampler, GenerationStats stats, CancellationToken ct)
        {
            Session s = _s;
            using (s._engine.Gate.Enter())
            {
                s.BeginForward();
                MtpSpeculator spec = s._spec ?? throw new InvalidOperationException("the model has no MTP draft head");
                s._lastLogits = null;
                if (!s._kv.Speculating)
                {
                    s._kv.BeginSpeculation();
                }
                int length = s._kv.Length;
                // The verify batch must fit the cache: the token and its drafts.
                int n = Math.Min(_depth, s._kv.Capacity - length - 1);
                int[] drafts = n > 0 ? spec.Draft(token, n, ct) : [];
                int rows = drafts.Length + 1;
                int vocab = s._engine.Config.VocabSize;
                s._verifyLogits ??= new float[(SpeculativeOptions.MaxDepth + 1) * vocab];
                Span<int> batch = stackalloc int[rows];
                batch[0] = token;
                drafts.CopyTo(batch[1..]);
                s.Forward(batch, s._verifyLogits.AsSpan(0, rows * vocab), all: true, ct, decode: true);

                var decided = new int[rows];
                int accepted = 0;
                while (true)
                {
                    ReadOnlySpan<float> row = s._verifyLogits.AsSpan(accepted * vocab, vocab);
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
                    int[] history = s._kv.History(target).ToArray();
                    s.Truncate(target);
                    if (s._kv.Length < target)
                    {
                        // Not restored from a speculation slot (should not happen): replay the missing rows.
                        s.Forward(history.AsSpan(s._kv.Length), s._verifyLogits.AsSpan(0, vocab), all: false, ct, decode: true);
                    }
                }
                return decided.AsSpan(0, accepted + 1).ToArray();
            }
        }

        /// <summary>Runs the MTP rows plain decode steps left for the draft head (<see cref="MtpSpeculator.CatchUpPending"/>).</summary>
        private void CatchUpDrafts()
        {
            Session s = _s;
            using (s._engine.Gate.Enter())
            {
                if (!s._disposed && s._generation == s._engine.Generation && s._spec is { } spec)
                {
                    int before = spec.Kv.Length;
                    spec.CatchUpPending();
                    if (spec.Kv.Length != before)
                    {
                        // Wait for the rows here, so their GPU time is the plain steps' and not the speculative
                        // step's (after 32 plain steps of a 16K-64K context it doubled the next verify's time).
                        s._engine.Model.FlushDevices();
                    }
                }
            }
        }

        /// <summary>Stops keeping speculation slots for a plain decode step between speculative ones
        /// (<see cref="SpeculativeMode.Auto"/>): every evaluated row is decided, so nothing is left to roll back, and a
        /// recurrent layer would otherwise copy its state into a slot on every plain step. The next speculative step
        /// starts speculating again.</summary>
        private void PauseSpeculation()
        {
            Session s = _s;
            using (s._engine.Gate.Enter())
            {
                if (!s._disposed && s._generation == s._engine.Generation)
                {
                    s._kv.EndSpeculation();
                }
            }
        }

        /// <summary>Ends the speculation of the generation (nothing without drafts): the cache drops what a speculative
        /// step evaluated beyond <paramref name="keep"/> (the length plain decoding would have reached) and its
        /// recurrent layers stop keeping speculation slots.</summary>
        public void End(int keep)
        {
            if (_depth == 0)
            {
                return;
            }
            Session s = _s;
            using (s._engine.Gate.Enter())
            {
                if (s._disposed || s._generation != s._engine.Generation || !s._kv.Speculating)
                {
                    return;
                }
                if (s._kv.Length > keep)
                {
                    s.Truncate(keep);
                }
                s._kv.EndSpeculation();
            }
        }
    }
}
