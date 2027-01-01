using DirectLLM.Runtime;
using DirectLLM.Storage;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The RAM split of <see cref="PlanOptions.KvFirst"/> (<see cref="PlacementSolver.KvFirstSplit"/>).</summary>
public class KvFirstPlanTests
{
    private const ulong G = 1UL << 30;

    private static readonly PlanOptions On = Ctx4K with { ContextSize = 32768 }, Off = On with { KvFirst = false };

    private static (PlacementPlan On, PlacementPlan Off) Plans(HardwareInfo hw, PlanOptions? on = null)
    {
        PlanOptions o = on ?? On;
        return (PlacementSolver.Solve(Moe30B(), hw, o), PlacementSolver.Solve(Moe30B(), hw, o with { KvFirst = false }));
    }

    /// <summary>Whatever the machine, no speed of an agent's turn gets worse than the tolerance, the budget is never
    /// smaller than with the option off, and the VRAM side does not move.</summary>
    [Theory]
    [InlineData(0, 32, false)]
    [InlineData(6, 18, false)]
    [InlineData(6, 18, true)]
    [InlineData(10, 24, true)]
    [InlineData(14, 20, false)]
    [InlineData(14, 20, true)]
    public void EverySpeedOfATurnStaysWithinTheTolerance(double vram, double ram, bool sata)
    {
        (PlacementPlan on, PlacementPlan off) = Plans(Machine(vram, ram, sata ? SataSsd : Measured));
        Assert.True(PlacementSolver.KvFirstLoss(off.Shown, on.Shown).Loss <= PlacementSolver.KvFirstTolerance);
        Assert.InRange(on.PrefixCacheBytes, off.PrefixCacheBytes, PlacementSolver.PrefixCacheCap);
        Assert.Equal((off.GpuLayers, off.ExpertSlots, off.ExpertMode), (on.GpuLayers, on.ExpertSlots, on.ExpertMode));
        Assert.Equal(("off", null, 0.0), (off.KvFirstText, off.KvFirstNote, off.KvFirstExpertShare));
        if (on.PrefixCacheBytes > off.PrefixCacheBytes)
        {
            Assert.True(on.Shown.SsdReadPerToken >= off.Shown.SsdReadPerToken);
            Assert.True(on.Shown.ColdTurnSeconds >= off.Shown.ColdTurnSeconds);
        }
    }

    /// <summary>The split itself, beside an arena of 16 GiB: it asks for the longest conversation, steps down by
    /// 256 MiB, takes the first budget within the tolerance, and says what stopped it when none is.</summary>
    [Fact]
    public void TheLargestBudgetWithinTheToleranceIsTaken()
    {
        ModelInventory inv = Moe30B();
        PlacementPlan off = PlacementSolver.Solve(inv, Machine(6, 18, SataSsd), Off) with { PrefixCacheBytes = 0 };
        var host = new PlacementSolver.HostTier(ExpertSource.Arena, 16384, 1 << 20, 18 * G, 16.0 * G, null);
        HardwareInfo hw = Machine(6, 20, SataSsd);
        var tried = new List<ulong>();
        PlacementPlan Split(ulong longest, double lossPerGiB, PlacementPlan plain) => PlacementSolver.KvFirstSplit(inv.Config, hw, host, 0,
            longest, plain, (h, bytes) =>
            {
                tried.Add(bytes);
                Assert.True((ulong)h.ArenaSlots * h.SlotBytes + bytes <= 16 * G);
                return plain with
                {
                    PrefixCacheBytes = bytes, ArenaSlots = h.ArenaSlots,
                    EstimatedFullTokensPerSecond = plain.EstimatedFullTokensPerSecond * (1 - lossPerGiB * bytes / G),
                };
            });
        Assert.Equal(5 * G + 1, Split(5 * G + 1, 0.01, off).PrefixCacheBytes);
        Assert.Equal(PlacementSolver.PrefixCacheCap, Split(12 * G, 0.01, off).PrefixCacheBytes);
        tried.Clear();
        Assert.Equal(2 * G, Split(2 * G + (600UL << 20), 0.049, off).PrefixCacheBytes);
        Assert.Equal([2 * G + (600UL << 20), 2 * G + (512UL << 20), 2 * G + (256UL << 20), 2 * G], tried);

        PlacementPlan none = Split(5 * G, 0.5, off);
        Assert.Equal((0UL, off.ArenaSlots), (none.PrefixCacheBytes, none.ArenaSlots));
        Assert.Equal(PlacementSolver.PrefixCacheMin, tried[^1]);
        Assert.Contains("a budget of 512 MiB would slow decode with the context full by an estimated 25%", none.KvFirstNote);
        Assert.Contains("the disk cache, if it is on", none.KvFirstNote);
        // A budget the plan has without the option stays.
        PlacementPlan kept = Split(5 * G, 0.5, off with { PrefixCacheBytes = G });
        Assert.Equal(G, kept.PrefixCacheBytes);
        Assert.StartsWith("the RAM split is the same", kept.KvFirstNote);
    }

    /// <summary>Beside the mmap a larger budget pays only for what it adds to the one the plan has without the option.</summary>
    [Fact]
    public void BesideThePageCacheOnlyTheAddedRamIsPriced()
    {
        ModelInventory inv = Moe30B();
        PlacementPlan solved = PlacementSolver.Solve(inv, Machine(14, 20, Measured), Off);
        var host = new PlacementSolver.HostTier(ExpertSource.Mmap, 0, 1 << 20, 18 * G, 16.0 * G, null);
        PlacementPlan With(ulong bytes) => solved with
        {
            PrefixCacheBytes = bytes, BudgetEstimates = null,
            EstimatedFullTokensPerSecond = solved.EstimatedFullTokensPerSecond * (1 - 0.08 * bytes / G),
        };
        PlacementPlan off = solved with { PrefixCacheBytes = G, BudgetEstimates = new BudgetEstimates(() => With(G)) };
        PlacementPlan on = PlacementSolver.KvFirstSplit(inv.Config, Machine(14, 20, Measured), host, 0, 2 * G, off, (h, bytes) =>
        {
            Assert.Equal(16.0 * G - bytes, h.RamExpertBytes);
            return With(bytes);
        });
        // 2 GiB cost 16% against the plan's own estimate, 9% against the shown one, which counts its 1 GiB.
        Assert.Equal(2 * G, on.PrefixCacheBytes);
        Assert.Equal(off.EstimatedFullTokensPerSecond, on.EstimatedFullTokensPerSecond);
        Assert.Equal(With(2 * G).EstimatedFullTokensPerSecond, on.Shown.EstimatedFullTokensPerSecond);
    }

    /// <summary>The shown estimates count the budget with the option on and off; what a choice reads counts it in
    /// neither, so the option changes no choice beside the mmap. The CPU has the same, without GPU layers.</summary>
    [Theory]
    [InlineData(14, 20)]
    [InlineData(0, 24)]
    public void TheBudgetIsInTheShownEstimatesOnly(double vram, double ram)
    {
        HardwareInfo hw = Machine(vram, ram, SataSsd);
        PlanOptions mmap = On with { Debug = On.Debug with { ExpertSource = ExpertSource.Mmap } };
        (PlacementPlan on, PlacementPlan off) = Plans(hw, mmap);
        Assert.True(off.PrefixCacheBytes > 0);
        foreach (PlacementPlan p in new[] { on, off })
        {
            Assert.NotNull(p.BudgetEstimates);
            Assert.True(p.Shown.ColdTurnSeconds > p.ColdTurnSeconds);
            Assert.Null(p.Shown.BudgetEstimates);
            Assert.Equal((p.GpuLayers, p.ExpertSlots, p.PrefixCacheBytes, p.ContextSize, p.TotalBytes),
                (p.Shown.GpuLayers, p.Shown.ExpertSlots, p.Shown.PrefixCacheBytes, p.Shown.ContextSize, p.Shown.TotalBytes));
            Assert.Contains($"Estimated decode: {p.Shown.EstimatedTokensPerSecond:F1} tok/s", p.Describe());
        }
        Assert.Equal((off.EstimatedTokensPerSecond, off.EstimatedFullTokensPerSecond, off.ColdTurnSeconds, off.SsdReadPerToken, off.AutoUsesGpu),
            (on.EstimatedTokensPerSecond, on.EstimatedFullTokensPerSecond, on.ColdTurnSeconds, on.SsdReadPerToken, on.AutoUsesGpu));
        // Without a budget there is nothing to count.
        Assert.Null(PlacementSolver.Solve(Moe30B(), hw, mmap with { PrefixCacheBytes = 0 }).BudgetEstimates);
    }

    /// <summary>A size the user gave for either side stays, and so does a dense model's plan.</summary>
    [Fact]
    public void GivenSizesAndDenseModelsAreLeftAlone()
    {
        HardwareInfo hw = Machine(6, 20, SataSsd);
        foreach (PlanOptions o in new[]
                 {
                     On with { PrefixCacheBytes = 0 }, On with { PrefixCacheBytes = 1L << 30 },
                     On with { Debug = On.Debug with { ExpertSource = ExpertSource.Arena, ExpertArena = 8L << 30 } },
                 })
        {
            (PlacementPlan on, PlacementPlan off) = Plans(hw, o);
            Assert.Equal((off.ArenaSlots, off.PrefixCacheBytes, off.EstimatedTokensPerSecond),
                (on.ArenaSlots, on.PrefixCacheBytes, on.EstimatedTokensPerSecond));
        }
        Assert.Equal(PlacementSolver.Solve(Dense8B(), hw, Off).PrefixCacheBytes, PlacementSolver.Solve(Dense8B(), hw, On).PrefixCacheBytes);
    }

    /// <summary>The split follows the choice of the context and the batch; it does not move them.</summary>
    [Fact]
    public void TheContextAndTheBatchAreTheSame()
    {
        HardwareInfo hw = Machine(6, 20, SataSsd);
        Assert.Equal(PlacementSolver.ChooseContextAndBatch(Moe30B(), _ => hw, Off, 32768),
            PlacementSolver.ChooseContextAndBatch(Moe30B(), _ => hw, On, 32768));
        PlanOptions on = PlacementSolver.ChooseAgentContext(Moe30B(), _ => hw, On, 32768, 32768);
        Assert.Equal(PlacementSolver.ChooseAgentContext(Moe30B(), _ => hw, Off, 32768, 32768).ContextSize, on.ContextSize);
        Assert.True(on.KvFirst);
    }
}
