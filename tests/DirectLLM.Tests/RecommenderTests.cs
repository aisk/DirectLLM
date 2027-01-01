using DirectLLM.Models;
using DirectLLM.Runtime;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The two picks of docs/design-app.md, "Recommendation": the floor and comfort thresholds after the safety
/// factor, disk reads, disk space, HDDs, the starter fallback, rough labels; and real plans from the catalog's headers
/// on synthetic machines.</summary>
public class RecommenderTests
{
    private static CatalogEntry Entry(string id, int rank, long size = 1L << 30, bool starter = false) => new()
    {
        Id = id,
        Name = id,
        Arch = "qwen3",
        Quant = "Q4_K_M",
        Rank = rank,
        Starter = starter,
        Repo = "o/" + id,
        Revision = new string('a', 40),
        Files = [new CatalogFile { Path = id + ".gguf", Size = size, Sha256 = new string('0', 64), Header = "x" }],
    };

    private static MachineSurvey Survey(bool calibrated = true, long free = 1L << 40, DiskKind disk = DiskKind.Ssd) => new()
    {
        Hardware = new HardwareInfo { GpuAvailable = true, DedicatedVram = 16UL << 30, RamTotal = 32UL << 30 },
        Calibrated = calibrated,
        Folder = "x",
        FreeDisk = free,
        Disk = disk,
    };

    /// <summary>A fake planner: speed and fit per id.</summary>
    private static Func<CatalogEntry, HardwareInfo, Estimate> Fake(params (string Id, double Tps, FitKind Fit)[] table) =>
        (e, _) =>
        {
            (string _, double tps, FitKind fit) = table.Single(t => t.Id == e.Id);
            return new Estimate { Entry = e, TokensPerSecond = tps, Fit = fit };
        };

    [Fact]
    public void ThresholdsApplyToTheEstimateTimesTheSafetyFactor()
    {
        CatalogEntry big = Entry("big", 100), mid = Entry("mid", 50), small = Entry("small", 10, starter: true);
        // 6.2 x 0.8 = 4.96 < 5: big is not runnable; 31 x 0.8 = 24.8 < 25: mid is not comfortable.
        Recommendation r = Recommender.Recommend([big, mid, small], Survey(),
            plan: Fake(("big", 6.2, FitKind.GpuRam), ("mid", 31, FitKind.Vram), ("small", 200, FitKind.Vram)));
        Assert.Equal("mid", r.MostCapable!.Entry.Id);
        Assert.Equal("small", r.BestExperience!.Entry.Id);
        Assert.False(r.Same);
        // Just at the thresholds: 6.25 x 0.8 = 5, 31.25 x 0.8 = 25.
        r = Recommender.Recommend([big, mid, small], Survey(),
            plan: Fake(("big", 6.25, FitKind.GpuRam), ("mid", 31.25, FitKind.Vram), ("small", 200, FitKind.Vram)));
        Assert.Equal("big", r.MostCapable!.Entry.Id);
        Assert.Equal("mid", r.BestExperience!.Entry.Id);
        Assert.Empty(r.Notes);
    }

    [Fact]
    public void BestExperienceNeedsNoDiskReads()
    {
        CatalogEntry a = Entry("a", 100), b = Entry("b", 50);
        Recommendation r = Recommender.Recommend([a, b], Survey(),
            plan: Fake(("a", 100, FitKind.GpuRamDisk), ("b", 40, FitKind.GpuRam)));
        Assert.Equal("a", r.MostCapable!.Entry.Id);
        Assert.Equal("b", r.BestExperience!.Entry.Id);
    }

    [Fact]
    public void OnePickWhenBothAreTheSame()
    {
        CatalogEntry a = Entry("a", 100), b = Entry("b", 50);
        Recommendation r = Recommender.Recommend([b, a], Survey(), plan: Fake(("a", 60, FitKind.Vram), ("b", 90, FitKind.Vram)));
        Assert.True(r.Same);
        Assert.Equal("a", r.MostCapable!.Entry.Id);
        Assert.Equal(["a", "b"], r.All.Select(e => e.Entry.Id)); // rank order
    }

    [Fact]
    public void NothingComfortableAndNothingRunnable()
    {
        CatalogEntry a = Entry("a", 100), s = Entry("s", 1, starter: true);
        Recommendation r = Recommender.Recommend([a, s], Survey(), plan: Fake(("a", 10, FitKind.GpuRam), ("s", 20, FitKind.Cpu)));
        Assert.Equal("a", r.MostCapable!.Entry.Id);
        Assert.Null(r.BestExperience);
        Assert.Equal([RecommendationNote.NoneComfortable], r.Notes);
        Assert.Contains("comfortable", Recommender.NoteText(r.Notes[0]));
        r = Recommender.Recommend([a, s], Survey(), plan: Fake(("a", 1, FitKind.RamDisk), ("s", 3, FitKind.Cpu)));
        Assert.Equal("s", r.MostCapable!.Entry.Id); // the starter, estimate shown as it is
        Assert.Equal([RecommendationNote.NoneUsable, RecommendationNote.NoneComfortable], r.Notes);
    }

    [Fact]
    public void DiskSpaceAndHddsRuleEntriesOut()
    {
        CatalogEntry big = Entry("big", 100, size: 20L << 30), small = Entry("small", 50, size: 1L << 30);
        Func<CatalogEntry, HardwareInfo, Estimate> plan = Fake(("big", 50, FitKind.GpuRamDisk), ("small", 50, FitKind.Vram));
        // 20 GiB + 2 GiB headroom does not fit in 21 GiB free...
        Recommendation r = Recommender.Recommend([big, small], Survey(free: 21L << 30), plan: plan);
        Assert.Equal("small", r.MostCapable!.Entry.Id);
        Assert.False(r.All[0].FitsDisk);
        // ...unless it is installed already.
        r = Recommender.Recommend([big, small], Survey(free: 21L << 30), installed: e => e.Id == "big", plan: plan);
        Assert.Equal("big", r.MostCapable!.Entry.Id);
        Assert.True(r.All[0].Installed);
        // A plan that reads the disk per token is never recommended on an HDD.
        r = Recommender.Recommend([big, small], Survey(disk: DiskKind.Hdd), plan: plan);
        Assert.Equal("small", r.MostCapable!.Entry.Id);
    }

    [Fact]
    public void UncalibratedEstimatesAreRough()
    {
        CatalogEntry a = Entry("a", 1);
        Assert.True(Recommender.Recommend([a], Survey(calibrated: false), plan: Fake(("a", 50, FitKind.Vram))).Rough);
        Assert.False(Recommender.Recommend([a], Survey(), plan: Fake(("a", 50, FitKind.Vram))).Rough);
    }

    [Theory]
    [InlineData(40.94, "41")]
    [InlineData(7.26, "7.3")]
    [InlineData(312, "310")]
    [InlineData(0, "?")]
    public void SpeedsShowTwoSignificantDigits(double tps, string text) => Assert.Equal(text, Recommender.Speed(tps));

    [Fact]
    public void SpeculativeSpeedShowsBesideThePlainOne()
    {
        Assert.Equal("44 tok/s (50 with speculation)", Recommender.SpeedText(43.8, 49.6));
        Assert.Equal("44 (50)", Recommender.ShortSpeed(43.8, 49.6));
        // No speculation, or none that shows at this rounding.
        Assert.Equal("44 tok/s", Recommender.SpeedText(43.8, 0));
        Assert.Equal("44 tok/s", Recommender.SpeedText(43.8, 44.2));
        Assert.Equal("44", Recommender.ShortSpeed(43.8, 0));
    }

    [Fact]
    public void SteadyFiguresIgnoreWhatElseRuns()
    {
        var live = new HardwareInfo
        {
            GpuAvailable = true, DedicatedVram = 16UL << 30, VramBudget = 15UL << 30, VramUsage = 3UL << 30,
            AdapterDedicatedUsed = 9UL << 30, RamTotal = 32UL << 30, RamAvailable = 5UL << 30,
        };
        HardwareInfo steady = Recommender.Steady(live);
        Assert.Equal(16UL << 30, steady.VramBudget);
        Assert.Equal(0UL, steady.VramUsage);
        Assert.Equal(24UL << 30, steady.RamAvailable); // 32 - max(4, 32 / 4)
        Assert.Equal(12UL << 30, Recommender.Steady(live with { RamTotal = 16UL << 30 }).RamAvailable); // 16 - 4
        Assert.True(steady.UsableVram > 14UL << 30);
    }

    /// <summary>Real plans from the catalog's headers: a small dense model fits a 16 GB card, the 35B MoE models need
    /// RAM for experts, and without a GPU everything runs on the CPU.</summary>
    [Fact]
    public void CatalogPlansOnSyntheticMachines()
    {
        Catalog catalog = Catalog.Embedded();
        HardwareInfo gpu = Recommender.Steady(new HardwareInfo
        {
            Adapter = "test", GpuAvailable = true, DedicatedVram = 16UL << 30, RamTotal = 32UL << 30,
        });
        Estimate nine = Recommender.Plan(catalog.Find("qwen3.5-9b-q4_k_m")!, gpu);
        Assert.Equal(FitKind.Vram, nine.Fit);
        Estimate moe = Recommender.Plan(catalog.Find("qwen3.5-35b-a3b-q4_k_m")!, gpu);
        Assert.Equal(FitKind.GpuRam, moe.Fit);
        Assert.Equal("GPU, experts partly in RAM; no disk reads while writing", moe.FitText);
        HardwareInfo cpu = Recommender.Steady(new HardwareInfo { RamTotal = 16UL << 30 });
        Estimate onCpu = Recommender.Plan(catalog.Find("qwen3-8b-q4_k_m")!, cpu);
        Assert.Equal(FitKind.Cpu, onCpu.Fit);
        Assert.True(onCpu.TokensPerSecond < nine.TokensPerSecond * 3);
        Estimate tooBig = Recommender.Plan(catalog.Find("qwen4-35b-a3b-q8_0")!, cpu);
        Assert.Equal(FitKind.RamDisk, tooBig.Fit);
        // A dense 30B is a pick for no PC that lacks the VRAM for it.
        CatalogEntry muse = catalog.Find("muse-glimmer-1.5-30b-q4_k")!;
        HardwareInfo small = Recommender.Steady(new HardwareInfo
        {
            Adapter = "test", GpuAvailable = true, DedicatedVram = 8UL << 30, RamTotal = 32UL << 30,
        });
        Assert.True(Recommender.Plan(muse, gpu).Counted > Recommender.FloorTokensPerSecond);
        Assert.True(Recommender.Plan(muse, small).Counted < Recommender.FloorTokensPerSecond);
        Assert.True(Recommender.Plan(muse, cpu).Counted < Recommender.FloorTokensPerSecond);
        var survey = new MachineSurvey { Hardware = gpu, Calibrated = false, Folder = "x", FreeDisk = 1L << 40 };
        Recommendation r = Recommender.Recommend(catalog.Entries, survey);
        Assert.NotNull(r.MostCapable);
        Assert.NotNull(r.BestExperience);
        Assert.True(r.MostCapable!.Entry.Rank >= r.BestExperience!.Entry.Rank);
        Assert.All(r.All, e => Assert.Null(e.Error));
    }

    /// <summary>The estimates are of a load with the KV type of the settings, for models outside the catalog too.</summary>
    [Fact]
    public void TheEstimatesFollowTheKvType()
    {
        HardwareInfo hw = Machine(10, 64, Measured);
        CatalogEntry entry = Catalog.Embedded().Find("qwen3-8b-q4_k_m")!;
        Recommendation Of(KvType type) => Recommender.Recommend([entry], Survey() with { Hardware = hw }, kvType: type,
            untracked: [new LocalModel { Path = SyntheticModels.Qwen3, Size = 1 }]);
        Recommendation f16 = Of(KvType.F16), q8 = Of(KvType.Q8);
        Assert.True(q8.Untracked[0].Plan!.PrefixEntryBytes < f16.Untracked[0].Plan!.PrefixEntryBytes);
        Assert.True(q8.All[0].AgentPlan!.ContextSize > f16.All[0].AgentPlan!.ContextSize);
    }
}
