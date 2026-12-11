using DirectLLM.Cpu;

namespace DirectLLM.Vision;

/// <summary>Data-parallel loops of the vision code on the engine's CPU pool (the model's
/// <see cref="CpuBackend.Pool"/>), or serial without one.</summary>
internal static class VisionParallel
{
    /// <summary>Runs <paramref name="body"/>(start, end) over [0, <paramref name="count"/>): split across
    /// <paramref name="pool"/>'s workers, or in one call when <paramref name="pool"/> is null.</summary>
    public static void For(CpuThreadPool? pool, int count, Action<int, int> body)
    {
        if (pool is null)
        {
            if (count > 0)
            {
                body(0, count);
            }
            return;
        }
        pool.For(count, body);
    }
}
