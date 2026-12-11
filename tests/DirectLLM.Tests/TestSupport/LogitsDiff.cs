using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>A running comparison of two logits streams, one position at a time: the max |dlogit| and, with
/// <c>kl</c>, the mean and max KL(a || b) and the top-1 agreement.</summary>
public sealed class LogitsDiff(int vocab, bool kl = true)
{
    private double _klSum;
    private int _same;

    public int Positions { get; private set; }
    public float MaxAbs { get; private set; }
    public double MaxKl { get; private set; }
    public double MeanKl => Positions > 0 ? _klSum / Positions : 0;
    public double Top1 => Positions > 0 ? (double)_same / Positions : 0;

    /// <summary>Adds one position (<c>vocab</c> logits from each side).</summary>
    public void Add(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        MaxAbs = MathF.Max(MaxAbs, MaxAbsDiff(a, b));
        Positions++;
        if (!kl)
        {
            return;
        }
        double[] pa = LogitsParity.LogSoftmax(a), pb = LogitsParity.LogSoftmax(b);
        double d = 0;
        int ia = 0, ib = 0;
        for (int i = 0; i < pa.Length; i++)
        {
            d += Math.Exp(pa[i]) * (pa[i] - pb[i]);
            ia = pa[i] > pa[ia] ? i : ia;
            ib = pb[i] > pb[ib] ? i : ib;
        }
        _klSum += d;
        MaxKl = Math.Max(MaxKl, d);
        _same += ia == ib ? 1 : 0;
    }

    /// <summary>Adds positions <paramref name="from"/>.. of two [n x vocab] arrays.</summary>
    public LogitsDiff AddAll(ReadOnlySpan<float> a, ReadOnlySpan<float> b, int from = 0)
    {
        for (int t = from; t < a.Length / vocab; t++)
        {
            Add(a.Slice(t * vocab, vocab), b.Slice(t * vocab, vocab));
        }
        return this;
    }

    public static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float max = 0;
        for (int i = 0; i < a.Length; i++)
        {
            max = MathF.Max(max, MathF.Abs(a[i] - b[i]));
        }
        return max;
    }

    public override string ToString() => kl
        ? $"positions {Positions}: KL mean {MeanKl:E2} max {MaxKl:E2}, top-1 {Top1:P2}, max |dlogit| {MaxAbs}"
        : $"positions {Positions}: max |dlogit| {MaxAbs}";
}

/// <summary>Evaluates a long prompt on two sessions chunk by chunk and hands over the logits of each position, so
/// only one chunk of logits per side is alive (a 2560-token <see cref="Session.EvalAll"/> at a 248K vocabulary is
/// 2.5 GB per side). Chunks that are a multiple of an engine's batch size split its batches as one call would.</summary>
public static class PairedEval
{
    public delegate void PositionHandler(int position, ReadOnlySpan<float> a, ReadOnlySpan<float> b);

    /// <summary><paramref name="evalA"/> and <paramref name="evalB"/> each append a chunk to their own session and
    /// return its [chunk x vocab] logits (usually <c>t => session.EvalAll(t)</c>).</summary>
    public static void Run(Func<int[], float[]> evalA, Func<int[], float[]> evalB, int[] tokens, int chunk, int vocab,
        PositionHandler onPosition)
    {
        for (int start = 0; start < tokens.Length; start += chunk)
        {
            int[] part = tokens[start..Math.Min(tokens.Length, start + chunk)];
            float[] a = evalA(part);
            float[] b = evalB(part);
            for (int t = 0; t < part.Length; t++)
            {
                onPosition(start + t, a.AsSpan(t * vocab, vocab), b.AsSpan(t * vocab, vocab));
            }
            // Each chunk leaves two large-object arrays (0.5 GB each at 512 x 248K): collect them now, or the
            // parallel test run piles up gigabytes of them before the GC's large-object budget triggers.
            a = b = [];
            GC.Collect();
        }
    }
}
