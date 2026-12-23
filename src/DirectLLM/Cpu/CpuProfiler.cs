using System.Diagnostics;

namespace DirectLLM.Cpu;

/// <summary>Something else measured over the profiler's window (<see cref="CpuProfiler.Reset"/> to
/// <see cref="CpuProfiler.Report"/>), with lines of its own in the report.</summary>
internal interface IProfileSource
{
    void BeginWindow();

    string EndWindow();
}

/// <summary>Coarse wall-clock accounting of CPU kernel sections, enabled with the debug key profile.</summary>
internal static class CpuProfiler
{
    public static bool Enabled { get; set; }

    private static readonly Dictionary<string, (long Ticks, long Calls)> Sections = new();

    private static readonly List<IProfileSource> Sources = [];

    public static long Start() => Enabled ? Stopwatch.GetTimestamp() : 0;

    public static void Stop(string name, long start)
    {
        if (!Enabled)
        {
            return;
        }
        long dt = Stopwatch.GetTimestamp() - start;
        lock (Sections)
        {
            (long t, long c) = Sections.GetValueOrDefault(name);
            Sections[name] = (t + dt, c + 1);
        }
    }

    /// <summary>Adds an externally measured duration (e.g. GPU timestamps) to a section.</summary>
    public static void Add(string name, double milliseconds)
    {
        if (!Enabled)
        {
            return;
        }
        long dt = (long)(milliseconds * Stopwatch.Frequency / 1000.0);
        lock (Sections)
        {
            (long t, long c) = Sections.GetValueOrDefault(name);
            Sections[name] = (t + dt, c + 1);
        }
    }

    /// <summary>Milliseconds and calls of a section so far.</summary>
    public static (double Milliseconds, long Calls) Section(string name)
    {
        lock (Sections)
        {
            (long t, long c) = Sections.GetValueOrDefault(name);
            return (t * 1000.0 / Stopwatch.Frequency, c);
        }
    }

    /// <summary>Adds <paramref name="source"/> to the reports; its window begins now.</summary>
    public static void Attach(IProfileSource source)
    {
        source.BeginWindow();
        lock (Sources)
        {
            Sources.Add(source);
        }
    }

    public static void Detach(IProfileSource source)
    {
        lock (Sources)
        {
            Sources.Remove(source);
        }
    }

    private static IProfileSource[] AllSources()
    {
        lock (Sources)
        {
            return [.. Sources];
        }
    }

    public static string Report()
    {
        // First: a source's window ends here.
        string[] sources = [.. AllSources().Select(s => s.EndWindow())];
        return string.Join("\n", sources.Prepend(SectionReport()));
    }

    private static string SectionReport()
    {
        lock (Sections)
        {
            double total = Sections.Values.Sum(v => v.Ticks);
            return string.Join("\n", Sections.OrderByDescending(kv => kv.Value.Ticks).Select(kv =>
                $"  {kv.Key,-16} {kv.Value.Ticks * 1000.0 / Stopwatch.Frequency,10:F1} ms {kv.Value.Ticks / total,7:P1} {kv.Value.Calls,8} calls"));
        }
    }

    public static void Reset()
    {
        lock (Sections)
        {
            Sections.Clear();
        }
        foreach (IProfileSource source in AllSources())
        {
            source.BeginWindow();
        }
    }
}
