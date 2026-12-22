using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>GPU-specific checks of a model build (the build itself is <c>Runtime.ModelBuilder</c>, the support check
/// before it reads the weight manifest, <c>ModelManifest.CheckGpu</c>): the warnings after the weights are
/// uploaded.</summary>
internal static class GpuModel
{
    /// <summary>Checks after loading: the arena allocations <paramref name="made"/> against the manifest's requests
    /// <paramref name="planned"/>, the arena's <paramref name="reserved"/> bytes against its packed layout of the plan's requests, and
    /// video memory usage against the budget (over budget, Windows demotes resources to system memory: a silent
    /// performance cliff).</summary>
    internal static IEnumerable<string> LoadWarnings(IReadOnlyList<(string Name, ulong Bytes)> made,
        IReadOnlyList<ulong> planned, ulong reserved, ulong arenaPlanned, ulong usage, ulong budget)
    {
        int same = 0;
        while (same < made.Count && same < planned.Count && made[same].Bytes == planned[same])
        {
            same++;
        }
        if (same < made.Count || same < planned.Count)
        {
            string at = same < made.Count ? $"{made[same].Name} ({made[same].Bytes} bytes)" : "the end";
            yield return $"the weight uploads differ from the manifest at upload {same} of {planned.Count}: {at}";
        }
        if (reserved != arenaPlanned)
        {
            yield return $"the weight arena reserved {reserved >> 20} MiB, its layout of the plan's requests {arenaPlanned >> 20} MiB";
        }
        if (budget > 0 && usage > budget)
        {
            yield return $"video memory usage {usage >> 20} MiB exceeds the budget of {budget >> 20} MiB; Windows " +
                         "may move resources to system memory (slow); a smaller VRAM limit or context avoids that";
        }
    }
}
