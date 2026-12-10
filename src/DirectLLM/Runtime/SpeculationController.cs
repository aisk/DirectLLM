namespace DirectLLM.Runtime;

/// <summary>Chooses, step by step, between a speculative decode step and a plain one for
/// <see cref="SpeculativeMode.Auto"/>: it measures both and keeps the one that decodes more tokens per second in this
/// session.
///
/// A step's cost is the wall time from its start to the next step's start (the forward passes, the sampling and the
/// emission of the tokens it decided), its yield the tokens it decided: one for a plain step, the accepted drafts and
/// one more for a speculative one. Moving averages of both give the measured speeds; speculation stays on while its
/// speed is at least the plain speed (turned on again only above it by <see cref="Hysteresis"/>). The acceptance rate
/// enters through the yield, and the cost of the draft and of the wider verify pass (its extra expert misses)
/// through the time, so the break-even follows the text and the expert cache instead of a fixed rate. The mode not in
/// use is probed: one speculative step every <see cref="ProbeInterval"/> plain ones, one plain step every
/// <see cref="PlainProbeFactor"/> x <see cref="ProbeInterval"/> speculative ones (the plain time varies less, and a
/// plain probe costs a winning speculation more), so a change in the text (code to prose, one language to another)
/// turns it back. The first step of a generation is not measured: it pays for the expert misses of the prompt's
/// tail. Greedy output does not depend on the choice: both kinds of step decide the
/// tokens plain decoding would.</summary>
internal sealed class SpeculationController
{
    /// <summary>Steps between two probes of the mode not in use (<see cref="TuningOptions.SpeculativeProbe"/>).</summary>
    public const int DefaultProbeInterval = 8;

    /// <summary>A plain probe while speculating comes every this many times <see cref="ProbeInterval"/> steps.</summary>
    public const int PlainProbeFactor = 8;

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

    /// <param name="probeInterval">Steps between probes of the mode not in use; 0: speculate on every step, never
    /// adapt.</param>
    public SpeculationController(int probeInterval)
    {
        ProbeInterval = Math.Max(0, probeInterval);
    }

    public int ProbeInterval { get; }

    /// <summary>The current mode: speculative steps (with plain probes), or plain ones (with speculative probes).</summary>
    public bool On { get; private set; } = true;

    /// <summary>Speculative over plain tokens per second as measured so far (NaN until both kinds are measured).</summary>
    public double Gain =>
        _plainSeconds.Count > 0 && _specSeconds.Count > 0 && _specSeconds.Value > 0
            ? _specTokens.Value / _specSeconds.Value * _plainSeconds.Value
            : double.NaN;

    private bool Measured => _specSeconds.Count >= Warmup && _plainSeconds.Count >= PlainWarmup;

    /// <summary>Whether the next step speculates.</summary>
    public bool Next()
    {
        if (ProbeInterval == 0)
        {
            return true;
        }
        if (!Measured)
        {
            // Alternate, speculative first, until both kinds are measured.
            return _plainSeconds.Count >= PlainWarmup || _specSeconds.Count <= _plainSeconds.Count;
        }
        if (++_sinceProbe >= (On ? PlainProbeFactor * ProbeInterval : ProbeInterval))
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
            On = On ? gain >= 1 : gain >= 1 + Hysteresis;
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
