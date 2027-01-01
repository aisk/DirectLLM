using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;

namespace DirectLLM.Models;

/// <summary>How a plan places the model (docs/design-app.md, "Models page").</summary>
public enum FitKind
{
    /// <summary>Every layer and expert on the GPU.</summary>
    Vram,

    /// <summary>GPU layers, with some layers or experts read from RAM.</summary>
    GpuRam,

    /// <summary>GPU layers, and the SSD read per token (experts that do not fit in RAM).</summary>
    GpuRamDisk,

    /// <summary>No GPU layers, and the SSD read per token.</summary>
    RamDisk,

    /// <summary>No GPU layers; everything from RAM.</summary>
    Cpu,
}

/// <summary>What a recommendation says besides its picks.</summary>
public enum RecommendationNote
{
    /// <summary>No model reaches <see cref="Recommender.FloorTokensPerSecond"/>: the pick is the starter model.</summary>
    NoneUsable,

    /// <summary>No model reaches <see cref="Recommender.ComfortTokensPerSecond"/>.</summary>
    NoneComfortable,
}

/// <summary>The kind of disk holding the download folder (unknown counts as an SSD, with a rough estimate).</summary>
public enum DiskKind
{
    Unknown,
    Ssd,
    Hdd,
}

/// <summary>What the recommendation is computed from: the steady hardware figures (<see cref="Recommender.Steady"/>),
/// whether the cost model was calibrated on this machine, and the download volume.</summary>
internal sealed record MachineSurvey
{
    public required HardwareInfo Hardware { get; init; }
    public required bool Calibrated { get; init; }
    public required string Folder { get; init; }
    public required long FreeDisk { get; init; }
    public DiskKind Disk { get; init; } = DiskKind.Unknown;

    /// <summary>Probes this machine: the first hardware adapter (opened briefly, nothing allocated), RAM, the cached
    /// calibration and the SSD rates of <paramref name="folder"/>'s volume, its free space. The memory figures are
    /// made steady (<see cref="Recommender.Steady"/>).</summary>
    public static MachineSurvey Probe(string folder, int threads = 0)
    {
        threads = threads > 0 ? threads : CpuThreadPool.DefaultThreads;
        GpuDevice? device = null;
        try
        {
            if (GpuDevice.IsHardwareAvailable())
            {
                try
                {
                    device = new GpuDevice(new GpuDeviceOptions());
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    device = null; // plan for the CPU
                }
            }
            HardwareInfo hw = HardwareInfo.Probe(device, threads, folder);
            return new MachineSurvey
            {
                Hardware = Recommender.Steady(hw),
                Calibrated = CostCalibration.TryLoad(device, threads) is not null,
                Folder = folder,
                FreeDisk = FreeSpace(folder),
            };
        }
        finally
        {
            device?.Dispose();
        }
    }

    /// <summary>Free bytes on the volume of <paramref name="folder"/> (which need not exist yet).</summary>
    public static long FreeSpace(string folder)
    {
        try
        {
            return new DriveInfo(Path.GetPathRoot(Path.GetFullPath(folder))!).AvailableFreeSpace;
        }
        catch (Exception e) when (e is IOException or ArgumentException or UnauthorizedAccessException)
        {
            return 0;
        }
    }
}

/// <summary>One catalog entry planned on this machine.</summary>
public sealed record Estimate
{
    public required CatalogEntry Entry { get; init; }

    /// <summary>The plan the estimate comes from (null when planning failed: <see cref="Error"/>).</summary>
    internal PlacementPlan? Plan { get; init; }

    /// <summary>What the file holds, from the header the plan was made with (null when it could not be read).</summary>
    public QuantMix? Mix { get; init; }

    /// <summary>The cost model's decode estimate (tok/s), short context.</summary>
    public double TokensPerSecond { get; init; }

    /// <summary><see cref="TokensPerSecond"/> as shown: with the plan's prefix cache budget counted
    /// (<see cref="PlacementPlan.Shown"/>). The picks read <see cref="TokensPerSecond"/>.</summary>
    public double ShownTokensPerSecond => Plan?.BudgetEstimates is null ? TokensPerSecond : Plan.Shown.EstimatedTokensPerSecond;

    /// <summary>The estimate with speculative decoding (<see cref="PlacementPlan.Speculation"/>); 0 when the model
    /// does not speculate here. Shown beside <see cref="TokensPerSecond"/>, never counted.</summary>
    public double SpeculativeTokensPerSecond => Plan?.Shown.Speculation?.TokensPerSecond ?? 0;

    /// <summary>"44 tok/s (50 with speculation)" (<see cref="Recommender.SpeedText"/>).</summary>
    public string SpeedText => Recommender.SpeedText(ShownTokensPerSecond, SpeculativeTokensPerSecond);

    public FitKind Fit { get; init; }

    /// <summary>The plan reads the SSD for every token.</summary>
    public bool ReadsDisk => Fit is FitKind.GpuRamDisk or FitKind.RamDisk;

    /// <summary>The download fits the volume with room to spare, or the model is installed already.</summary>
    public bool FitsDisk { get; init; } = true;

    /// <summary>The model is on this PC already (downloaded, or found in a models folder): nothing to download.</summary>
    public bool Installed { get; init; }

    public string? Error { get; init; }

    /// <summary>The estimate the thresholds apply to: <see cref="TokensPerSecond"/> times the safety factor.</summary>
    public double Counted => TokensPerSecond * Recommender.SafetyFactor;

    /// <summary>A <see cref="FitKind.GpuRam"/> plan with every layer on the GPU: only experts are read from RAM.</summary>
    internal bool OnlyExpertsInRam => Fit == FitKind.GpuRam && Plan is { IsMoe: true } p && p.GpuLayers == p.LayerCount;

    /// <summary>The fit in words, in English (the app has its own strings).</summary>
    public string FitText => Error is not null ? "cannot be planned" : Fit switch
    {
        FitKind.Vram => "Fits entirely in VRAM",
        FitKind.GpuRam => OnlyExpertsInRam
            ? "GPU, experts partly in RAM; no disk reads while writing"
            : "GPU and RAM; no disk reads while writing",
        FitKind.GpuRamDisk => "Larger than RAM: reads the SSD while writing",
        FitKind.RamDisk => "Runs on the CPU and reads the SSD while writing",
        _ => "Runs on the CPU",
    };

    /// <summary>The short fit label of a table row.</summary>
    public string FitLabel => Recommender.FitLabel(Fit);

    /// <summary>The plan for code agents (<c>--context auto:agents</c>, what <c>dllm serve</c> loads); null when it
    /// cannot be planned.</summary>
    internal PlacementPlan? AgentPlan { get; init; }

    /// <summary>How well the model serves code agents on this PC (<see cref="AgentPlan"/>); null without one.</summary>
    internal AgentFit? AgentFit => AgentPlan?.AgentFit;

    /// <summary>"64K, est. 18 tok/s full" for the agent plan; empty without one.</summary>
    public string AgentText => AgentPlan is { } p
        ? $"{p.ContextSize / 1024}K, est. {Recommender.Speed(p.Shown.EstimatedFullTokensPerSecond)} tok/s full"
        : "";
}

/// <summary>A model on this PC that is not in the catalog, planned from its own header.</summary>
public sealed record LocalEstimate
{
    public required LocalModel Model { get; init; }
    internal PlacementPlan? Plan { get; init; }
    public double TokensPerSecond { get; init; }

    /// <summary><see cref="TokensPerSecond"/> as shown (<see cref="Estimate.ShownTokensPerSecond"/>).</summary>
    public double ShownTokensPerSecond => Plan?.BudgetEstimates is null ? TokensPerSecond : Plan.Shown.EstimatedTokensPerSecond;

    public double SpeculativeTokensPerSecond => Plan?.Shown.Speculation?.TokensPerSecond ?? 0;
    public FitKind Fit { get; init; }
    public string? Error { get; init; }
    public string FitLabel => Recommender.FitLabel(Fit);
}

/// <summary>The two picks of the landing screen and <c>dllm recommend</c>, with every entry's estimate.</summary>
public sealed record Recommendation
{
    /// <summary>The highest-ranked entry whose counted speed reaches <see cref="Recommender.FloorTokensPerSecond"/>;
    /// the starter model when none does.</summary>
    public Estimate? MostCapable { get; init; }

    /// <summary>The highest-ranked entry whose counted speed reaches <see cref="Recommender.ComfortTokensPerSecond"/>
    /// without disk reads per token; null when none does.</summary>
    public Estimate? BestExperience { get; init; }

    /// <summary>The most capable model whose agent plan is <see cref="AgentFit.Ok"/> (else <see cref="AgentFit.Slow"/>):
    /// the one to serve code agents with (docs/design.md, "Agent context in the app"); null when none reaches the
    /// agent minimum at a usable speed.</summary>
    public Estimate? BestForAgents { get; init; }

    /// <summary>Every entry, catalog order (best rank first).</summary>
    public required IReadOnlyList<Estimate> All { get; init; }

    /// <summary>Models on this PC of a supported architecture that are not catalog entries; listed, never picked.</summary>
    public IReadOnlyList<LocalEstimate> Untracked { get; init; } = [];

    /// <summary>The estimates use the fitted default cost model, not a calibration of this machine.</summary>
    public bool Rough { get; init; }

    /// <summary>What to say under the picks (nothing comfortable, nothing above the floor).</summary>
    public IReadOnlyList<RecommendationNote> Notes { get; init; } = [];

    public bool Same => MostCapable is not null && ReferenceEquals(MostCapable, BestExperience);
}

/// <summary>Plans every catalog entry on this machine with the real solver (from the header each entry carries, no
/// file and no network) and picks two (docs/design-app.md, "Recommendation").
///
/// The planner's estimate can be off on hardware it was not fitted on, so thresholds apply to the estimate times
/// <see cref="SafetyFactor"/>; the numbers shown are the plain estimates, marked as estimates, and as rough when the
/// cost model was not calibrated here. The thresholds are starting points, not measured preferences.</summary>
public static class Recommender
{
    /// <summary>Below this counted speed a model does not count as runnable.</summary>
    public const double FloorTokensPerSecond = 5;

    /// <summary>A counted speed at or above this is comfortable.</summary>
    public const double ComfortTokensPerSecond = 25;

    /// <summary>Applied to the estimate before the thresholds.</summary>
    public const double SafetyFactor = 0.8;

    /// <summary>Free space a download must leave on the volume to be recommended.</summary>
    public const long DiskHeadroom = 2L << 30;

    /// <summary>RAM left to the rest of the system in a recommendation: the larger of 4 GiB and a quarter.</summary>
    public static ulong RamReserve(ulong total) => Math.Max(4UL << 30, total / 4);

    /// <summary>Figures that do not move with what else runs: the adapter's dedicated VRAM as the budget, nothing in
    /// use (the planner's margin still applies), and total RAM minus <see cref="RamReserve"/> as available. A
    /// recommendation should not change because a browser happens to be open.</summary>
    internal static HardwareInfo Steady(HardwareInfo live) => live with
    {
        VramBudget = live.GpuAvailable ? live.DedicatedVram : 0,
        VramUsage = 0,
        AdapterDedicatedUsed = live.GpuAvailable && !live.Uma ? 0 : null,
        RamAvailable = live.RamTotal > RamReserve(live.RamTotal) ? live.RamTotal - RamReserve(live.RamTotal) : 0,
    };

    /// <summary>The plan of <paramref name="entry"/> on <paramref name="hardware"/>: the engine's choice between the
    /// GPU and the CPU (a MoE model runs on the CPU when that is estimated faster), its decode estimate and fit.</summary>
    internal static Estimate Plan(CatalogEntry entry, HardwareInfo hardware, bool kvFirst = true, KvType kvType = KvType.F16)
    {
        QuantMix? mix = null;
        (PlacementPlan? plan, string? error) = PlanModel(() =>
        {
            GgufFile header = entry.OpenHeader();
            mix = QuantMix.Of(header);
            return header;
        }, hardware, ContextSize.Auto, kvFirst, kvType);
        if (plan is null)
        {
            return new Estimate { Entry = entry, Error = error, Fit = FitKind.Cpu, Mix = mix };
        }
        PlacementPlan? agent = PlanModel(entry.OpenHeader, hardware, ContextSize.Agents, kvFirst, kvType).Plan;
        return new Estimate { Entry = entry, Plan = plan, TokensPerSecond = plan.EstimatedTokensPerSecond, Fit = FitOf(plan), AgentPlan = agent, Mix = mix };
    }

    /// <summary>The plan of a model on this PC that is not in the catalog, from its own header.</summary>
    internal static LocalEstimate Plan(LocalModel model, HardwareInfo hardware, bool kvFirst = true, KvType kvType = KvType.F16)
    {
        (PlacementPlan? plan, string? error) = PlanModel(() => GgufFile.Open(model.Path), hardware, ContextSize.Auto, kvFirst, kvType);
        return plan is null
            ? new LocalEstimate { Model = model, Error = error, Fit = FitKind.Cpu }
            : new LocalEstimate { Model = model, Plan = plan, TokensPerSecond = plan.EstimatedTokensPerSecond, Fit = FitOf(plan) };
    }

    private static (PlacementPlan? Plan, string? Error) PlanModel(Func<GgufFile> open, HardwareInfo hardware, ContextSize context,
        bool kvFirst, KvType kvType)
    {
        try
        {
            using GgufFile header = open();
            var options = new EngineOptions { Context = context, KvFirst = kvFirst, KvType = kvType };
            PlacementPlan plan = Engine.Plan(header, hardware, options).Plan;
            if (hardware.GpuAvailable && !plan.AutoUsesGpu)
            {
                plan = Engine.Plan(header, hardware, options with { Device = ComputeDevice.Cpu }).Plan;
            }
            return (plan, null);
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or KeyNotFoundException
                                      or OutOfVideoMemoryException or ArgumentException or InvalidOperationException
                                      or IOException or UnauthorizedAccessException)
        {
            return (null, e.Message);
        }
    }

    /// <summary>The short fit label of a table row.</summary>
    public static string FitLabel(FitKind fit) => fit switch
    {
        FitKind.Vram => "VRAM",
        FitKind.GpuRam => "GPU + RAM",
        FitKind.GpuRamDisk => "GPU + RAM + disk",
        FitKind.RamDisk => "RAM + disk",
        _ => "CPU",
    };

    internal static FitKind FitOf(PlacementPlan p)
    {
        if (p.GpuLayers == 0)
        {
            return p.SsdReadPerToken > 0 ? FitKind.RamDisk : FitKind.Cpu;
        }
        if (p.SsdReadPerToken > 0)
        {
            return FitKind.GpuRamDisk;
        }
        bool allOnGpu = p.GpuLayers == p.LayerCount && p.HeadOnGpu &&
                        (!p.IsMoe || p.ExpertMode == ExpertMode.Resident) && p.RamReadPerToken == 0 &&
                        p.PcieBytesPerToken == 0;
        return allOnGpu ? FitKind.Vram : FitKind.GpuRam;
    }

    /// <summary>Plans every entry of <paramref name="catalog"/> and picks two. <paramref name="installed"/> says which
    /// entries are on this PC already: their size need not fit the volume, and on a tie (another quantization of the
    /// same model that qualifies for the same pick) the installed entry is picked over one still to download.
    /// <paramref name="untracked"/> are models on this PC outside the catalog: planned and listed, never picked.
    /// <paramref name="kvFirst"/> and <paramref name="kvType"/>: the settings the models load with
    /// (<see cref="EngineOptions.KvFirst"/>, <see cref="EngineOptions.KvType"/>).
    /// <paramref name="plan"/> replaces the planner (tests).</summary>
    internal static Recommendation Recommend(IReadOnlyList<CatalogEntry> catalog, MachineSurvey survey,
        Func<CatalogEntry, bool>? installed = null, Func<CatalogEntry, HardwareInfo, Estimate>? plan = null,
        IReadOnlyList<LocalModel>? untracked = null, bool kvFirst = true, KvType kvType = KvType.F16)
    {
        plan ??= (entry, hardware) => Plan(entry, hardware, kvFirst, kvType);
        installed ??= _ => false;
        var all = new List<Estimate>();
        foreach (CatalogEntry entry in catalog.OrderByDescending(e => e.Rank))
        {
            bool have = installed(entry);
            Estimate e = plan(entry, survey.Hardware) with
            {
                Installed = have,
                FitsDisk = have || entry.Size + DiskHeadroom <= survey.FreeDisk,
            };
            all.Add(e);
        }
        bool Eligible(Estimate e) => e.Error is null && e.FitsDisk && !(e.ReadsDisk && survey.Disk == DiskKind.Hdd);
        bool Capable(Estimate e) => Eligible(e) && e.Counted >= FloorTokensPerSecond;
        bool Comfortable(Estimate e) => Eligible(e) && !e.ReadsDisk && e.Counted >= ComfortTokensPerSecond;
        Estimate? PreferInstalled(Estimate? pick, Func<Estimate, bool> qualifies) =>
            pick is null || pick.Installed ? pick
                : all.FirstOrDefault(e => e.Installed && e.Entry.Name == pick.Entry.Name && qualifies(e)) ?? pick;
        Estimate? capable = PreferInstalled(all.FirstOrDefault(Capable), Capable);
        Estimate? comfortable = PreferInstalled(all.FirstOrDefault(Comfortable), Comfortable);
        bool AgentOk(Estimate e) => Eligible(e) && e.AgentFit == AgentFit.Ok;
        bool AgentSlow(Estimate e) => Eligible(e) && e.AgentFit == AgentFit.Slow;
        Estimate? agents = PreferInstalled(all.FirstOrDefault(AgentOk), AgentOk) ?? PreferInstalled(all.FirstOrDefault(AgentSlow), AgentSlow);
        var notes = new List<RecommendationNote>();
        if (capable is null)
        {
            capable = all.Where(e => e.Entry.Starter && e.Error is null).MinBy(e => e.Entry.Size);
            notes.Add(RecommendationNote.NoneUsable);
        }
        if (comfortable is null)
        {
            notes.Add(RecommendationNote.NoneComfortable);
        }
        return new Recommendation
        {
            MostCapable = capable,
            BestExperience = comfortable,
            BestForAgents = agents,
            All = all,
            Untracked = (untracked ?? []).Select(m => Plan(m, survey.Hardware, kvFirst, kvType)).ToArray(),
            Rough = !survey.Calibrated,
            Notes = notes,
        };
    }

    /// <summary>A note in English (the app has its own strings).</summary>
    public static string NoteText(RecommendationNote note) => note switch
    {
        RecommendationNote.NoneUsable =>
            $"No model reaches {FloorTokensPerSecond:F0} tok/s on this PC; the starter model is the one to try.",
        _ => "No model reaches a comfortable speed on this PC.",
    };

    /// <summary>An estimate rounded to two significant digits, as shown ("est. 41 tok/s").</summary>
    public static string Speed(double tokensPerSecond)
    {
        if (tokensPerSecond <= 0 || double.IsNaN(tokensPerSecond))
        {
            return "?";
        }
        double magnitude = Math.Pow(10, Math.Floor(Math.Log10(tokensPerSecond)) - 1);
        double rounded = Math.Round(tokensPerSecond / magnitude) * magnitude;
        return rounded >= 10 ? rounded.ToString("F0") : rounded.ToString("0.#");
    }

    /// <summary>The speculative estimate when it shows differently from the plain one, rounded as
    /// <see cref="Speed"/>; null otherwise (no speculation, or no gain at this rounding).</summary>
    public static string? SpeculativeSpeed(double plain, double speculative) =>
        speculative > 0 && Speed(speculative) != Speed(plain) ? Speed(speculative) : null;

    /// <summary>"44 tok/s", or "44 tok/s (50 with speculation)" when the model speculates by default here and the
    /// estimate with it (at the assumed draft acceptance, <see cref="PlacementSolver.SpeculativeAcceptance"/>) shows
    /// higher. The plain estimate comes first: it is the one the picks use.</summary>
    public static string SpeedText(double plain, double speculative) =>
        $"{Speed(plain)} tok/s" + (SpeculativeSpeed(plain, speculative) is { } s ? $" ({s} with speculation)" : "");

    /// <summary>"44" or "44 (50)" for a table column, with <see cref="SpeculationNote"/> under the table.</summary>
    public static string ShortSpeed(double plain, double speculative) =>
        Speed(plain) + (SpeculativeSpeed(plain, speculative) is { } s ? $" ({s})" : "");

    /// <summary>The note under a list whose speeds show a speculative figure in parentheses.</summary>
    public const string SpeculationNote =
        "In parentheses: with speculative decoding, which the model's draft head does by default here; how much it " +
        "gains depends on the text (most on code, least on prose in other languages).";
}
