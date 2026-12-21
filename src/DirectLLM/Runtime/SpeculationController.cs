namespace DirectLLM.Runtime;

/// <summary>Chooses, step by step, between a speculative decode step and a plain one for
/// <see cref="SpeculativeMode.Auto"/>: it measures both and keeps the one that decodes more tokens per second in this
/// session.
///
/// A step's cost is the wall time from its start to the next step's start (the forward passes, the sampling and the
/// emission of the tokens it decided), its yield the tokens it decided: one for a plain step, the accepted drafts and
/// one more for a speculative one. Moving averages of both give the measured speeds; speculation stays on while its
/// speed is at least the plain speed (turned on again only above it by <see cref="Hysteresis"/>). The acceptance rate
/// enters through the yield, and the cost of the draft and of the wider verify pass (its extra expert misses, its
/// attention over the whole context) through the time, so the break-even follows the text, the expert cache and the
/// context length instead of a fixed rate. The mode not in use is probed: one speculative step every
/// <see cref="ProbeInterval"/> plain ones, the interval doubling after each probe that leaves decoding plain up to
/// <see cref="MaxProbeFactor"/> times (where speculation keeps losing, few probes are paid) and back to
/// <see cref="ProbeInterval"/> at each generation's start and when the mode changes; one plain step every
/// <see cref="PlainProbeFactor"/> x <see cref="ProbeInterval"/> speculative ones (the plain time varies less, and a
/// plain probe costs a winning speculation more), so a change in the text (code to prose, one language to another)
/// turns it back. The warm-up alternates the two kinds until both are measured. A generation starts with plain steps
/// that are not measured (<see cref="ColdSteps"/>): the first pays for the expert misses of the prompt's tail, and after
/// a long prompt the expert cache takes tens of steps to hold decode's experts. The session's first speculative step,
/// which sets speculation up, is not measured either.
/// Greedy output does not depend on the choice: both kinds of step decide the tokens plain decoding would.</summary>
internal sealed class SpeculationController
{
    /// <summary>Steps between two probes of the mode not in use (<see cref="DebugOptions.SpeculativeProbe"/>).</summary>
    public const int DefaultProbeInterval = 8;

    /// <summary>A plain probe while speculating comes every this many times <see cref="ProbeInterval"/> steps.</summary>
    public const int PlainProbeFactor = 8;

    /// <summary>A speculative probe while decoding plainly comes at most this many times <see cref="ProbeInterval"/>
    /// steps apart.</summary>
    public const int MaxProbeFactor = 4;

    /// <summary>Weight of the newest step in the moving averages (once <see cref="Warmup"/> steps are in, the mean
    /// before).</summary>
    private const double Alpha = 0.2;

    /// <summary>Speculative steps measured before the speeds decide (alternating with plain ones, speculative first).</summary>
    public const int Warmup = 3;

    /// <summary>Plain steps measured before the speeds decide: fewer, as each costs a winning speculation a step's
    /// gain, and a plain step's time varies less.</summary>
    public const int PlainWarmup = 2;

    /// <summary>Speculation is turned on again only when it measures this much faster than plain decoding, so the
    /// noise of single steps (expert misses) does not flip the mode at the break-even.</summary>
    public const double Hysteresis = 0.02;

    private Average _plainSeconds, _specSeconds, _specTokens;
    private int _sinceProbe;
    private int _interval;
    private int _issuedSpec, _issuedPlain; // warm-up steps chosen (the last one may not be recorded yet)
    private int _cold = 1; // plain steps left before measuring (BeginGeneration)
    private bool _setUp; // a speculative step ran (the first is not measured)

    /// <param name="probeInterval">Steps between probes of the mode not in use; 0: speculate on every step, never
    /// adapt.</param>
    public SpeculationController(int probeInterval)
    {
        ProbeInterval = Math.Max(0, probeInterval);
        _interval = ProbeInterval;
    }

    public int ProbeInterval { get; }

    /// <summary>Plain steps between two speculative probes now (<see cref="ProbeInterval"/> to
    /// <see cref="MaxProbeFactor"/> times it).</summary>
    public int SpeculativeProbeInterval => _interval;

    /// <summary>The current mode: speculative steps (with plain probes), or plain ones (with speculative probes).</summary>
    public bool On { get; private set; } = true;

    /// <summary>Speculative over plain tokens per second as measured so far (NaN until both kinds are measured).</summary>
    public double Gain =>
        _plainSeconds.Count > 0 && _specSeconds.Count > 0 && _specSeconds.Value > 0
            ? _specTokens.Value / _specSeconds.Value * _plainSeconds.Value
            : double.NaN;

    private bool Measured => _specSeconds.Count >= Warmup && _plainSeconds.Count >= PlainWarmup;

    /// <summary>A generation starts after a prompt that evaluated <paramref name="prefilled"/> tokens: its first
    /// <see cref="ColdSteps"/> steps are plain and not measured, and the speculative probes come at
    /// <see cref="ProbeInterval"/> again (the text and the context may have changed).</summary>
    public void BeginGeneration(int prefilled = 0)
    {
        _interval = ProbeInterval;
        _sinceProbe = 0;
        _cold = ColdSteps(prefilled);
    }

    /// <summary>Plain steps a generation starts with, not measured, after a prompt of <paramref name="prefilled"/>
    /// tokens: the first, which pays the expert misses of the prompt's tail, and one more per
    /// <see cref="ColdTokensPerStep"/> prompt tokens, at most <see cref="MaxColdSteps"/>. After a long prompt the expert
    /// cache holds the prompt's experts, and decode's own come in over the first 20-30 steps whatever the prompt's
    /// length (Qwen4-35B-A3B after a 16K or a 127K prompt: a plain step falls from 30-40 to about 25 ms), so speeds
    /// measured then do not last, and a verify's two rows pay those misses twice (16K: verify steps of 50-67 ms
    /// against 30-45 later).</summary>
    public static int ColdSteps(int prefilled) => 1 + Math.Clamp(prefilled / ColdTokensPerStep, 0, MaxColdSteps);

    /// <summary>Prompt tokens per extra cold step (<see cref="ColdSteps"/>).</summary>
    public const int ColdTokensPerStep = 512;

    /// <summary>Most extra cold steps (<see cref="ColdSteps"/>).</summary>
    public const int MaxColdSteps = 32;

    /// <summary>Whether the step <see cref="Next"/> chose last is measured (false for the cold steps of a
    /// generation's start and for the session's first speculative step).</summary>
    public bool Measures { get; private set; }

    /// <summary>Whether the next step speculates.</summary>
    public bool Next()
    {
        Measures = _cold == 0;
        if (ProbeInterval == 0)
        {
            return true;
        }
        if (_cold > 0)
        {
            _cold--;
            return false;
        }
        if (!Measured)
        {
            // Alternate, speculative first, until both kinds are measured. The step before is recorded only after
            // this choice (its time ends where the next one starts), so count the steps issued.
            bool spec = _issuedPlain >= PlainWarmup || _issuedSpec <= _issuedPlain;
            if (spec && !_setUp)
            {
                // The session's first speculative step sets speculation up (Qwen4-35B-A3B: 70-100 ms against 40-50):
                // not measured.
                _setUp = true;
                Measures = false;
            }
            else if (spec)
            {
                _issuedSpec++;
            }
            else
            {
                _issuedPlain++;
            }
            return spec;
        }
        if (++_sinceProbe >= (On ? PlainProbeFactor * ProbeInterval : _interval))
        {
            _sinceProbe = 0;
            return !On;
        }
        return On;
    }

    /// <summary>Records a finished step: its kind, its time and the tokens it decided.</summary>
    public void Record(bool speculative, double seconds, int tokens)
    {
        if (speculative)
        {
            _specSeconds.Add(seconds);
            _specTokens.Add(tokens);
        }
        else
        {
            _plainSeconds.Add(seconds);
        }
        if (Measured)
        {
            double gain = Gain;
            bool on = On ? gain >= 1 : gain >= 1 + Hysteresis;
            if (on != On)
            {
                On = on;
                _interval = ProbeInterval;
                _sinceProbe = 0;
            }
            else if (speculative && !on)
            {
                // A speculative probe that left decoding plain: probe less often.
                _interval = Math.Min(MaxProbeFactor * ProbeInterval, 2 * _interval);
            }
        }
    }

    /// <summary>A moving average: the mean of the first <see cref="Warmup"/> samples, then exponential.</summary>
    private struct Average
    {
        public int Count;
        public double Value;

        public void Add(double x)
        {
            Count++;
            Value += (x - Value) * (Count <= Warmup ? 1.0 / Count : Alpha);
        }
    }
}
