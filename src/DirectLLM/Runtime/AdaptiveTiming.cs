using System.Diagnostics;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime;

/// <summary>Timed loops that fit their device: one unit of work first, then as many full passes as a short slice
/// holds. A fixed repetition count costs a fast card a few milliseconds and a slow device minutes (WARP, a CPU
/// software rasterizer at about 3 GB/s and 10 GFLOP/s, spent about 100 s of a 105 s load in the old fixed-count
/// calibration), so the count follows the first measurement instead:
/// <list type="number">
/// <item>Unit 0 runs once (this also creates its pipelines: shader compiles and PSO creation land here). If it took
/// more than <see cref="SlowSeconds"/>, it runs once more, warm, and the faster of the two, scaled to a full pass, is
/// the result: a cold first run alone (a shader cache miss, a driver compiling on first use) is never stored.</item>
/// <item>Otherwise a full pass runs. If it took more than <see cref="SlowSeconds"/>, it runs once more and the faster
/// of the two is the result.</item>
/// <item>Otherwise passes run and are discarded until the device has worked for <see cref="SettleSeconds"/> since the
/// last run that could compile (not for CPU work, <c>settle</c> false): a GPU that idled through a compile can have clocked down, and its first passes read low.</item>
/// <item>Then full passes repeat until <see cref="SliceSeconds"/> of wall clock is used and at least
/// <see cref="MinSamples"/> were taken, capped by the caller's sample count; the result is their median or minimum.
/// The slice starts here: started before the full pass above, a compile in it used the slice up, and a cold
/// calibration took its first 3 passes, low ones (225-320 GB/s of an RX 6800's 405 in 9 of 12 runs).</item>
/// </list>
/// A fast device thus takes the caller's full sample count (the RX 6800's passes are well under a millisecond to a
/// few milliseconds, so the slice never cuts them short).</summary>
internal static class AdaptiveTiming
{
    /// <summary>The version of how the loops sample, part of every kernel selector's stamp
    /// (<see cref="Selection.KernelSelectors.Stamp"/>): raise it when a change can move a comparison, so the selectors
    /// measure again and keep their blacklists. 2: samples start after the compiles, once the device has settled.</summary>
    public const int Version = 2;

    /// <summary>Wall clock the settling of one loop takes on a discrete card, for the kernel calibration's budget:
    /// <see cref="SettleSeconds"/> of work, the pass that runs over it and the gaps between submissions.</summary>
    public const double SettleEstimateSeconds = 0.03;

    /// <summary>Measured work that brings the device to its working clocks before the first sample. Short: an RX 6800
    /// runs about 6% slower again once loaded for some 0.2 s.</summary>
    public const double SettleSeconds = 0.02;

    /// <summary>Wall clock a measurement's repeated passes may use before it stops at <see cref="MinSamples"/>.</summary>
    public const double SliceSeconds = 0.05;

    /// <summary>A single run longer than this is recorded as it is and not repeated.</summary>
    public const double SlowSeconds = 0.5;

    /// <summary>Samples taken before the slice may end the loop.</summary>
    public const int MinSamples = 3;

    /// <summary>How the samples of a measurement are combined.</summary>
    public enum Statistic
    {
        /// <summary>The median (of an even count, the faster of the two middle samples).</summary>
        Median,

        /// <summary>The fastest sample (CPU measurements, where other work only adds time).</summary>
        Best,
    }

    /// <summary>Seconds of one full pass over <paramref name="units"/> units of work. <paramref name="time"/>(first,
    /// count) runs units [first, first + count) and returns their seconds; <paramref name="firstUnitShare"/> is unit
    /// 0's share of a pass's work (1 for a single unit), which scales a slow unit 0 to a pass. The first full pass
    /// only warms up (pipelines, caches) and is the result only when it is slow. <paramref name="settle"/>: false for work
    /// on the CPU alone, which has no idle clocks to leave after its warm-up. <paramref name="clock"/>: the wall
    /// clock of the slice (null: the system's). Returns NaN when no run gave a positive time.</summary>
    public static double SecondsPerPass(Func<int, int, double> time, int units, double firstUnitShare, int maxSamples,
        Statistic statistic, TimeProvider? clock = null, bool settle = true)
    {
        double first = time(0, 1);
        if (first > SlowSeconds)
        {
            return Faster(first, time(0, 1)) / firstUnitShare;
        }
        if (units > 1)
        {
            double pass = time(0, units);
            if (pass > SlowSeconds)
            {
                return Faster(pass, time(0, units));
            }
        }
        return Sample(() => time(0, units), settle, maxSamples, statistic, clock ?? TimeProvider.System);
    }

    /// <summary>Seconds of one repetition of a homogeneous workload: one repetition to warm up (discarded: it holds
    /// the first use's shader compiles and pipeline creation), a second one that sizes the passes (and is the result
    /// when it is slow), then passes of as many repetitions as fit a slice in <see cref="MinSamples"/> passes, at most
    /// <paramref name="maxReps"/> (the fixed count a fast device runs). They are samples from the first one: the sizing
    /// repetition already follows the compiles, and settling on top (32 ms more load) made a calibration of the RX 6800
    /// choose the slower of two int8 tiles in 2 of 13 runs. <paramref name="time"/>(count) runs count repetitions and
    /// returns their seconds.</summary>
    public static double SecondsPerRep(Func<int, double> time, int maxReps, int maxSamples, Statistic statistic,
        TimeProvider? clock = null)
    {
        double cold = time(1);
        double one = time(1);
        if (one > SlowSeconds)
        {
            return Faster(cold, one);
        }
        int reps = one > 0 ? (int)Math.Clamp(SliceSeconds / MinSamples / one, 1, maxReps) : maxReps;
        return Sample(() => time(reps), settle: false, maxSamples, statistic, clock ?? TimeProvider.System) / reps;
    }

    /// <summary>The statistic of up to <paramref name="maxSamples"/> passes, with <paramref name="settle"/> taken once the
    /// device has worked for <see cref="SettleSeconds"/>. The settling counts measured seconds,
    /// not wall clock (gaps between submissions let a GPU idle), and gives up after a slice of wall clock.</summary>
    private static double Sample(Func<double> pass, bool settle, int maxSamples, Statistic statistic, TimeProvider clock)
    {
        long start = clock.GetTimestamp();
        double worked = 0;
        while (settle && worked < SettleSeconds && clock.GetElapsedTime(start).TotalSeconds < SliceSeconds)
        {
            double t = pass();
            worked += t > 0 ? t : 0;
        }
        var samples = new List<double>();
        start = clock.GetTimestamp();
        int runs = 0;
        // Bounded even if every run fails to give a time (no sample is added then).
        while (samples.Count < maxSamples && runs++ < 4 * maxSamples &&
               (samples.Count < MinSamples || clock.GetElapsedTime(start).TotalSeconds < SliceSeconds))
        {
            double t = pass();
            Add(samples, t);
            if (t > SlowSeconds)
            {
                break;
            }
        }
        if (samples.Count == 0)
        {
            return double.NaN;
        }
        samples.Sort();
        return statistic == Statistic.Best ? samples[0] : samples[(samples.Count - 1) / 2];
    }

    /// <summary>GPU seconds of the work <paramref name="record"/> records, run in a submission of its own: the
    /// timestamp region around it, or when the region gives no positive time (WARP returned 0 ms, which made the old
    /// calibration's copy rate 0), the wall clock around the submit and wait.</summary>
    public static double GpuSeconds(GpuDevice device, string what, Action record)
    {
        using (device.Time("calib"))
        {
            record();
        }
        long t0 = Stopwatch.GetTimestamp();
        IReadOnlyList<GpuTiming> t = device.ExecuteAndWait(what);
        double wall = Stopwatch.GetElapsedTime(t0).TotalSeconds;
        return t.Count == 1 && t[0].Milliseconds > 0 ? t[0].Milliseconds * 1e-3 : wall;
    }

    /// <summary>Wall-clock seconds of <paramref name="run"/>.</summary>
    public static double CpuSeconds(Action run)
    {
        long t0 = Stopwatch.GetTimestamp();
        run();
        return Stopwatch.GetElapsedTime(t0).TotalSeconds;
    }

    /// <summary>The smaller of two times that are positive and finite (NaN when neither is).</summary>
    private static double Faster(double a, double b)
    {
        bool okA = double.IsFinite(a) && a > 0, okB = double.IsFinite(b) && b > 0;
        return okA && okB ? Math.Min(a, b) : okA ? a : okB ? b : double.NaN;
    }

    private static void Add(List<double> samples, double seconds)
    {
        if (double.IsFinite(seconds) && seconds > 0)
        {
            samples.Add(seconds);
        }
    }
}
