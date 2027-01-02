using System.Diagnostics;

namespace DirectLLM.TestSupport;

/// <summary>Waits of the tests for work on other threads.</summary>
internal static class TestWait
{
    /// <summary>Waits until <paramref name="condition"/> holds, sleeping between the checks: a busy core would slow down
    /// what it waits for. False after <paramref name="limit"/>.</summary>
    public static bool Until(Func<bool> condition, TimeSpan limit)
    {
        long start = Stopwatch.GetTimestamp();
        while (!condition())
        {
            if (Stopwatch.GetElapsedTime(start) >= limit)
            {
                return condition();
            }
            Thread.Sleep(5);
        }
        return true;
    }
}
