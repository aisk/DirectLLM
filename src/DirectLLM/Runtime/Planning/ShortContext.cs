using System.Globalization;

namespace DirectLLM.Runtime;

/// <summary>An automatic context that little free memory made smaller: what the same choice gives with the memory an idle
/// PC has free (<see cref="HardwareInfo.Idle"/>). The choice itself often names another reason, such as the time to read
/// a full context with the experts on the SSD. A PC that is too small, or a limit the user set, is no such case.</summary>
internal static class ShortContext
{
    /// <summary>The warning, or null. <paramref name="choose"/>: the context chosen on a hardware made from the real
    /// one.</summary>
    public static string? Warning(HardwareInfo hw, int context, int goal, Func<Func<HardwareInfo, HardwareInfo>, int> choose)
    {
        if (context >= goal || hw.Idle(ram: true, vram: true) == hw)
        {
            return null;
        }
        // A quarter: the choice moves a little with every GiB.
        static bool Short(int context, int other) => context <= other * 0.75;
        int idle = choose(h => h.Idle(ram: true, vram: true));
        if (!Short(context, idle))
        {
            return null;
        }
        static string G(ulong b) => (b / (double)(1UL << 30)).ToString("F1", CultureInfo.InvariantCulture);
        string ram = $"{G(hw.RamAvailable)} of {G(hw.RamTotal)} GiB RAM";
        string vram = $"{G(hw.FreeVram)} of {G(hw.DedicatedVram)} GiB VRAM";
        string free = !hw.GpuAvailable || !Short(choose(h => h.Idle(ram: true, vram: false)), idle) ? ram
            : !Short(choose(h => h.Idle(ram: false, vram: true)), idle) ? vram
            : $"{ram} and {vram}";
        return $"the context is {context} tokens, not {idle}, because only {free} were free when the model loaded; " +
               "close other programs and load the model again for the longer one";
    }
}
