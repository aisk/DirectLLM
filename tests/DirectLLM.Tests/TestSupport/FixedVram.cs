using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>Makes every GPU plan of this async flow see the same memory: a DXGI budget of
/// <paramref name="budgetGiB"/>, nothing of it used, and the whole card physically free; on a
/// UMA adapter, whose GPU memory comes out of the free RAM, also half the RAM free. A plan and a later load then
/// agree whatever other processes (another test run, a benchmark) allocate in between. Dispose to restore the live
/// probe.</summary>
public sealed class FixedVram : IDisposable
{
    private readonly Func<HardwareInfo, HardwareInfo>? _previous;

    public FixedVram(double budgetGiB = 6)
    {
        _previous = ModelBuilder.ProbeForTest.Value;
        ulong budget = (ulong)(budgetGiB * (1UL << 30));
        ModelBuilder.ProbeForTest.Value = hw => hw with
        {
            VramBudget = budget,
            VramUsage = 0,
            AdapterDedicatedUsed = hw.AdapterDedicatedUsed is null ? null : 0,
            RamAvailable = hw.Uma ? hw.RamTotal / 2 : hw.RamAvailable,
        };
    }

    public void Dispose() => ModelBuilder.ProbeForTest.Value = _previous;

    /// <summary><see cref="Engine.Load"/> planned against <paramref name="budgetGiB"/> of free VRAM: for tests that
    /// assert where the layers went, which the live probe would make depend on what other processes hold.</summary>
    public static Engine Load(string path, EngineOptions options, double budgetGiB = 6)
    {
        using var vram = new FixedVram(budgetGiB);
        return Engine.Load(path, options);
    }
}
