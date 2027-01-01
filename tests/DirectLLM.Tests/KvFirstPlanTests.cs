using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Storage;
using DirectLLM.TestSupport;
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
        var tried = new List<ulong>();
        PlacementPlan Split(ulong longest, double lossPerGiB, PlacementPlan plain) => PlacementSolver.KvFirstSplit(inv.Config, host, 16 * G,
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
        // A budget the plan has without the option stays.
        PlacementPlan kept = Split(5 * G, 0.5, off with { PrefixCacheBytes = G });
        Assert.Equal(G, kept.PrefixCacheBytes);
        Assert.StartsWith("the RAM split is the same", kept.KvFirstNote);
    }

    /// <summary>The conversations ask for RAM in the rows of the KV format: q8 takes about half of it, and gets a budget
    /// where fp16's would cost the experts too much.</summary>
    [Fact]
    public void Q8AsksForHalfTheRam()
    {
        ModelInventory f16 = Moe30B(), q8 = f16 with { Config = f16.Config with { Kv = KvFormats.Q8Head } };
        Assert.Equal(f16.Config.KvRowBytes * 132 / 256, q8.Config.KvRowBytes);
        PlacementPlan Plan(ModelInventory inv, double vram, double ram) => PlacementSolver.Solve(inv, Machine(vram, ram, Measured), On);
        PlacementPlan full = Plan(f16, 14, 20), half = Plan(q8, 14, 20);
        Assert.True(full.PrefixCacheBytes > 0);
        Assert.Equal(full.PrefixCacheBytes * 132 / 256, half.PrefixCacheBytes);
        Assert.Equal((0UL, PlacementSolver.PrefixCacheMin), (Plan(f16, 0, 24).PrefixCacheBytes, Plan(q8, 0, 24).PrefixCacheBytes));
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
        PlacementPlan on = PlacementSolver.KvFirstSplit(inv.Config, host, 16 * G, 2 * G, off, (h, bytes) =>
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

    /// <summary>A plan that takes RAM from an arena: 18 GiB of experts, and RAM for most of them on a fast SSD.</summary>
    private static HardwareInfo ArenaMachine(CostModel cost, double ram = 20, double vram = 6) => Machine(vram, ram, cost);

    /// <summary>The GPU or the CPU: the same with the option on and off, also where the smaller arena brings the GPU's
    /// estimate under the CPU's, and then the plan says why.</summary>
    [Fact]
    public void TheSplitNeverMovesTheChoiceOfTheSide()
    {
        int splits = 0;
        foreach (CostModel ssd in new[] { Measured, SataSsd, Measured with { SsdRandomBandwidth = 7e9, SsdSequentialBandwidth = 7e9 } })
        {
            foreach (double vram in new[] { 1, 2, 4, 6, 10 })
            {
                foreach (double scale in new[] { 1, 1.5, 2, 3, 4 })
                {
                    HardwareInfo hw = ArenaMachine(ssd with { CpuBandwidth = ssd.CpuBandwidth * scale }, 20, vram);
                    (PlacementPlan on, PlacementPlan off) = Plans(hw);
                    Assert.Equal(off.AutoUsesGpu, on.AutoUsesGpu);
                    splits += on.ExpertSource == ExpertSource.Arena && on.PrefixCacheBytes > 0 ? 1 : 0;
                }
            }
        }
        Assert.True(splits > 0);

        PlacementPlan plan = Plans(ArenaMachine(Measured)).Off with { EstimatedTokensPerSecond = 9.5, EstimatedCpuTokensPerSecond = 10 };
        Assert.False(plan.AutoUsesGpu);
        PlacementPlan kept = plan with { AutoUsesGpuWithoutSplit = true };
        Assert.True(kept.AutoUsesGpu);
        Assert.Contains("-> GPU (chosen without the RAM of parked conversations)", kept.Describe());
    }

    /// <summary>Arena and budget stay within the RAM they share, in the first plan, in a rebuild with fewer layers that
    /// keeps the store's budget, and under a RAM limit.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(14)]
    public void TheArenaAndTheStoreFitTheRamAfterARebuild(int limitGiB)
    {
        ModelInventory inv = Moe30B();
        HardwareInfo hw = ArenaMachine(Measured with { SsdRandomBandwidth = 7e9 }) with { RamLimit = (ulong)limitGiB * G };
        PlanOptions arena = On with { Debug = On.Debug with { ExpertSource = ExpertSource.Arena } };
        // The dense weights, the CPU layers' KV and the reserve come first.
        ulong Shared(PlacementPlan p)
        {
            ulong taken = inv.EmbeddingBytes + (p.HeadOnGpu ? 0 : inv.HeadTensorBytes);
            for (int i = p.GpuLayers; i < inv.Layers; i++)
            {
                taken += inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i] + inv.SessionBytes(i, arena.ContextSize);
            }
            return Math.Min(hw.RamAvailable - taken - PlacementSolver.HostReserveBytes, limitGiB == 0 ? ulong.MaxValue : hw.RamLimit - taken);
        }
        foreach (ulong inUse in new[] { G, 2 * G, 6 * G })
        {
            foreach (int layers in new[] { inv.Layers, inv.Layers / 2, 0 })
            {
                PlacementPlan p = PlacementSolver.Solve(inv, hw, arena with
                {
                    PrefixCacheAtLoad = inUse, Debug = arena.Debug with { GpuLayers = layers },
                });
                Assert.Equal((ExpertSource.Arena, inUse), (p.ExpertSource, p.PrefixCacheBytes));
                Assert.InRange(p.ArenaBytes + p.PrefixCacheBytes, 1UL, Shared(p));
            }
        }
        // No store since the load: the arena has all of it.
        PlacementPlan none = PlacementSolver.Solve(inv, hw, arena with { PrefixCacheAtLoad = 0 });
        PlacementPlan off = PlacementSolver.Solve(inv, hw, arena with { KvFirst = false });
        Assert.Equal((0UL, off.ArenaSlots), (none.PrefixCacheBytes, none.ArenaSlots));
        // Where the arena's minimum leaves less than the store has, the store gives way.
        var host = new PlacementSolver.HostTier(ExpertSource.Arena, 16384, 1 << 20, 18 * G, 16.0 * G, null);
        ulong min = (ulong)DirectLLM.Storage.ExpertStore.MinSlots(inv.Config) << 20;
        PlacementPlan tight = PlacementSolver.KvFirstKeep(inv.Config, host, min + G, 2 * G, off,
            (h, bytes) => off with { ArenaSlots = h.ArenaSlots, PrefixCacheBytes = bytes });
        Assert.Equal((min >> 20, G), ((ulong)tight.ArenaSlots, tight.PrefixCacheBytes));
    }

    /// <summary>A plan whose automatic budget is 0 says what then keeps a replaced conversation; one the user turned off,
    /// or one with a budget, does not.</summary>
    [Fact]
    public void ThePlanSaysWhatNoRamForConversationsMeans()
    {
        foreach (ModelInventory inv in new[] { Moe30B(), Dense8B() })
        {
            PlacementPlan none = PlacementSolver.Solve(inv, Machine(10, 4, SataSsd), On);
            Assert.Equal(0UL, none.PrefixCacheBytes);
            Assert.EndsWith(". " + PlacementSolver.KvFirstWithoutRam, none.KvFirstNote);
            Assert.Contains(PlacementSolver.KvFirstWithoutRam, none.Describe());
            foreach (PlacementPlan p in new[]
                     {
                         PlacementSolver.Solve(inv, Machine(10, 64, SataSsd), On),
                         PlacementSolver.Solve(inv, Machine(10, 4, SataSsd), On with { PrefixCacheBytes = 0 }),
                         PlacementSolver.Solve(inv, Machine(10, 4, SataSsd), On with { KvFirst = false }),
                     })
            {
                Assert.DoesNotContain(PlacementSolver.KvFirstWithoutRam, p.Describe());
            }
        }
    }

    /// <summary>A rebuild while the model's own mapped pages, the parked conversations and the sessions' copies fill the
    /// RAM: they count as free, so the experts stay in the page cache and the conversations keep their budget.</summary>
    [Fact]
    public void ARebuildCountsTheRamThisProcessHolds()
    {
        ModelInventory inv = Moe30B();
        HardwareInfo hw = Machine(10, 28, SataSsd);
        PlacementPlan load = PlacementSolver.Solve(inv, hw, On);
        Assert.Equal(ExpertSource.Mmap, load.ExpertSource);
        Assert.True(load.PrefixCacheBytes > 0);
        const ulong Copies = 9 * G;
        var full = new SystemMemory.Info(Available: G / 2, Total: 32 * G, CommitAvailable: 8 * G, CommitLimit: 48 * G,
            WorkingSet: 28 * G, PrivateBytes: 11 * G, PrivateWorkingSet: 10 * G);
        Assert.Equal(18 * G, full.SharedWorkingSet);
        PlacementPlan Rebuild(ulong ram) => PlacementSolver.Solve(inv, hw with { RamAvailable = ram },
            On with { PrefixCacheAtLoad = load.PrefixCacheBytes });
        PlacementPlan blind = Rebuild(full.Available), rebuilt = Rebuild(full.AvailableForRebuild(Copies));
        Assert.Equal((ExpertSource.Arena, 0UL), (blind.ExpertSource, blind.PrefixCacheBytes));
        Assert.Equal((ExpertSource.Mmap, load.PrefixCacheBytes), (rebuilt.ExpertSource, rebuilt.PrefixCacheBytes));

        // Free, mapped and held RAM each once; copies that were paged out are not in RAM; never more than there is.
        Assert.Equal(G / 2 + 18 * G + Copies, full.AvailableForRebuild(Copies));
        Assert.Equal(G / 2 + 18 * G + 10 * G, full.AvailableForRebuild(12 * G));
        Assert.Equal(32 * G, (full with { Available = 8 * G }).AvailableForRebuild(Copies));
        Assert.Equal(0UL, default(SystemMemory.Info).AvailableForRebuild(Copies));
    }

    /// <summary>The engine over rebuilds (on the CPU): RAM that only its own mapping fills costs no conversation, a real
    /// shortage evicts with the log lines and the disk trigger, and the budget of the load comes back with the
    /// RAM.</summary>
    [Fact]
    public void TheStoreFollowsTheRamOverRebuilds()
    {
        static SystemMemory.Info Ram(ulong available, ulong mapped) => new(available, 32 * G, 20 * G, 64 * G, mapped + G, G, G);
        var log = new List<string>();
        HardwareInfo.RamForTest.Value = () => Ram(20 * G, 0);
        try
        {
            using Engine engine = Engine.Load(SyntheticModels.Qwen3Moe, new EngineOptions
            {
                Context = 256, Device = ComputeDevice.Cpu, Threads = 2, PrefixCacheDiskBytes = 0,
                Log = s => { lock (log) { log.Add(s); } },
            });
            long atLoad = engine.PrefixStore!.BudgetBytes;
            Assert.True(atLoad >= (long)PlacementSolver.PrefixCacheMin);
            using IDisposable small = PrefixCacheScenarios.SmallStore(engine);
            PrefixStore store = engine.PrefixStore!;
            store.BudgetBytes = atLoad;
            int toDisk = 0;
            store.OnEviction = (_, _) => toDisk++;
            using Session s = engine.CreateSession();
            foreach (int first in new[] { 10, 60, 110 })
            {
                s.Sync(Enumerable.Range(first, 40).ToArray(), out _);
            }
            Assert.Equal(2, store.Count);

            void Rebuild(ulong available, ulong mapped)
            {
                log.Clear();
                HardwareInfo.RamForTest.Value = () => Ram(available, mapped);
                engine.RebuildLayers(more: false, 0, "test");
            }
            Rebuild(1 << 20, 18 * G);
            Assert.Equal((atLoad, 2), (store.BudgetBytes, store.Count));
            Assert.DoesNotContain(log, l => l.Contains("evicted"));

            Rebuild(1 << 20, 0);
            Assert.Equal((0L, 0, 2), (store.BudgetBytes, store.Count, toDisk));
            Assert.Contains(log, l => l.Contains("leaves 0 MiB of RAM for parked conversations"));
            Assert.Contains(log, l => l.Contains("evicted 2 entries (80 tokens"));

            Rebuild(20 * G, 0);
            Assert.Equal(atLoad, store.BudgetBytes);
            s.Sync(Enumerable.Range(10, 40).ToArray(), out _);
            Assert.Equal(1, store.Count);
        }
        finally
        {
            HardwareInfo.RamForTest.Value = null;
        }
    }

    /// <summary>The plan's line says why there is no split.</summary>
    [Fact]
    public void TheLineSaysWhyTheSplitDoesNotApply()
    {
        HardwareInfo hw = ArenaMachine(SataSsd);
        string Text(ModelInventory inv, HardwareInfo h, PlanOptions o) => PlacementSolver.Solve(inv, h, o).KvFirstText;
        Assert.Contains("does not apply: the model has no experts in RAM", Text(Dense8B(), hw, On));
        Assert.Contains("does not apply: --prefix-cache sets", Text(Moe30B(), hw, On with { PrefixCacheBytes = 1L << 30 }));
        Assert.Contains("does not apply: the prefix cache is off", Text(Moe30B(), hw, On with { PrefixCacheBytes = 0 }));
        PlacementPlan unknown = PlacementSolver.Solve(Moe30B(), hw with { RamAvailable = 0 }, On);
        Assert.Equal(0UL, unknown.PrefixCacheBytes);
        Assert.Contains("no free RAM is left to share", unknown.KvFirstText);
        PlacementPlan off = Plans(hw).Off with { PrefixCacheBytes = 0, BudgetEstimates = null };
        var host = new PlacementSolver.HostTier(ExpertSource.Arena, 16384, 1 << 20, 18 * G, 16.0 * G, null);
        Assert.Contains("a conversation of the whole context takes 300 MiB",
            PlacementSolver.KvFirstSplit(Moe30B().Config, host, 16 * G, 300UL << 20, off, (_, _) => off).KvFirstNote);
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
