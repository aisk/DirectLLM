using System.Diagnostics;

namespace DirectLLM.Cpu;

/// <summary>Coarse wall-clock accounting of CPU kernel sections, enabled with DLLM_PROFILE=1.</summary>
public static class CpuProfiler
{
    public static bool Enabled { get; set; } = Environment.GetEnvironmentVariable("DLLM_PROFILE") == "1";

    private static readonly Dictionary<string, (long Ticks, long Calls)> Sections = new();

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

    public static string Report()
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
    }
}
