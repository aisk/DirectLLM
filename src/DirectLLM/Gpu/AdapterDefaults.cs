namespace DirectLLM.Gpu;

/// <summary>One row of <see cref="AdapterDefaults"/>: a hardware class and the values it sets. <see cref="Match"/>
/// is a model in the adapter name ("RX 7900 XT", matched as a whole word, the longest match winning, so
/// "RX 6800 XT" is not read as "RX 6800"), or a PCI id: "pci:vvvv:dddd" (vendor:device, for names that are
/// ambiguous such as laptop variants) or "pci:vvvv" (every adapter of a vendor), hexadecimal as in
/// <see cref="GpuDevice.AdapterId"/>. Null values leave the key to a less specific row.</summary>
internal sealed record AdapterRow(string Match)
{
    /// <summary>Compute units the GEMM tile choice assumes (AMD CUs, NVIDIA SMs, Intel Xe cores): the public
    /// specification, never a tuned value. Debug key gpu-compute-units.</summary>
    public int? ComputeUnits { get; init; }


    /// <summary>Microseconds to spin on a frame fence before blocking (debug key gpu-frame-spin-us).</summary>
    public long? FrameSpinMicroseconds { get; init; }

    /// <summary>Layers recorded per GPU submission for small batches (debug key gpu-layers-per-submit).</summary>
    public int? LayersPerSubmit { get; init; }

    /// <summary>Smallest key count of a prefill batch that uses DirectML attention (debug key
    /// dml-attention-min-keys).</summary>
    public int? DmlAttentionMinKeys { get; init; }

    /// <summary>Whether a prefill's expert uploads run on a copy queue beside the compute queue (debug key
    /// copy-queue); null: <see cref="AdapterDefaults.CopyQueueFor"/>'s rule by the device's kind.</summary>
    public bool? CopyQueue { get; init; }

    /// <summary>Kernel-path choices by selector id (<see cref="Runtime.Selection.IKernelSelector"/>): what a hardware
    /// report measured, used until this machine's calibration measures the selector itself, and the prior that
    /// calibration starts from (<see cref="Runtime.Selection.KernelSelectors.PriorOf"/>).</summary>
    public IReadOnlyDictionary<string, string>? Kernels { get; init; }

    internal const string PciPrefix = "pci:";

    internal bool IsPciId => Match.StartsWith(PciPrefix, StringComparison.OrdinalIgnoreCase);
}

/// <summary>The values of the hardware-dependent keys for one adapter, every one set.</summary>
internal sealed record AdapterValues(int ComputeUnits, long FrameSpinMicroseconds, int LayersPerSubmit,
    int DmlAttentionMinKeys);

/// <summary>Where an adapter's compute units come from (<see cref="AdapterDefaults.ComputeUnitsOf"/>).</summary>
internal enum ComputeUnitsSource
{
    /// <summary>A row of <see cref="AdapterDefaults.Rows"/> (the public specification of a named model).</summary>
    Row,

    /// <summary>The device's lane counts (<see cref="DeviceCaps.DerivedComputeUnits"/>), when no row names it.</summary>
    Lanes,

    /// <summary>Neither: <see cref="AdapterDefaults.Fallback"/>, the RX 6800's 60.</summary>
    Fallback,
}

/// <summary>The per-hardware-class defaults: the one table a tuning pull request changes
/// (.agents/skills/tune-for-my-hardware/TUNING-SPACE.md). Each key is resolved on its own, from the most specific
/// row that sets it: a vendor:device id, then the longest adapter-name model, then a vendor id, then
/// <see cref="Fallback"/>. A debug key given by the user wins over the table.</summary>
internal static class AdapterDefaults
{
    /// <summary>The values of an adapter no row sets a key for: those fitted on the RX 6800 the kernels are tuned on.
    /// Every adapter not named in <see cref="Rows"/> gets exactly these.</summary>
    public static AdapterValues Fallback { get; } = new(
        ComputeUnits: 60,
        // A blocking wait wakes up late (tens of microseconds or more), and the oldest frame is usually about to finish.
        FrameSpinMicroseconds: 500,
        LayersPerSubmit: 4,
        // DirectML wins from ~1.3K keys at 256 rows and ~1.5K at 128 (docs/decisions.md, "Thresholds", 2026-12 sweep).
        DmlAttentionMinKeys: 1536);

    private static AdapterRow Cu(string model, int units) => new(model) { ComputeUnits = units };

    private static readonly IReadOnlyDictionary<string, string> Rdna2Kernels =
        new Dictionary<string, string> { ["int8-gemm-tiles"] = "split16-long" };

    /// <summary>A desktop RDNA 2 card: the engine's own card is one of them. The kernels were measured on the RX 6800
    /// (docs/decisions.md, "Expert GEMM tiles of mixed heights"); a calibration starts from them and can choose others.
    /// RDNA 3 and 4 and the integrated RDNA 2 parts were not measured and have no such value.</summary>
    private static AdapterRow Rdna2(string model, int units) => Cu(model, units) with { Kernels = Rdna2Kernels };

    /// <summary>The rows. Compute units come from public specifications; tuned values come with a hardware report
    /// under docs/hardware/ that measured them, or from the RX 6800's own measurements in docs/decisions.md.</summary>
    public static IReadOnlyList<AdapterRow> Rows { get; } =
    [
        // AMD RDNA 2-4: compute units.
        Cu("RX 9070 XT", 64), Cu("RX 9070", 56), Cu("RX 9060 XT", 32),
        Cu("RX 7900 XTX", 96), Cu("RX 7900 XT", 84), Cu("RX 7900 GRE", 80), Cu("RX 7800 XT", 60), Cu("RX 7700 XT", 54),
        Cu("RX 7600 XT", 32), Cu("RX 7600", 32),
        Rdna2("RX 6950 XT", 80), Rdna2("RX 6900 XT", 80), Rdna2("RX 6800 XT", 72), Rdna2("RX 6800", 60),
        Rdna2("RX 6750 XT", 40), Rdna2("RX 6700 XT", 40), Rdna2("RX 6700", 36), Rdna2("RX 6650 XT", 32),
        Rdna2("RX 6600 XT", 32), Rdna2("RX 6600", 28), Rdna2("RX 6500 XT", 16), Rdna2("RX 6400", 12),
        Cu("RX 5700 XT", 40), Cu("RX 5700", 36), Cu("RX 5600 XT", 36), Cu("RX 5500 XT", 22),
        // AMD integrated RDNA 2-3.5 ("AMD Radeon 780M Graphics"); the unnamed "AMD Radeon Graphics" parts use the lanes.
        Cu("Radeon 890M", 16), Cu("Radeon 880M", 12), Cu("Radeon 780M", 12), Cu("Radeon 760M", 8), Cu("Radeon 740M", 4),
        Cu("Radeon 680M", 12), Cu("Radeon 660M", 6),
        // NVIDIA Ampere-Blackwell: streaming multiprocessors.
        Cu("RTX 5090", 170), Cu("RTX 5080", 84), Cu("RTX 5070 Ti", 70), Cu("RTX 5070", 48), Cu("RTX 5060 Ti", 36), Cu("RTX 5060", 30),
        Cu("RTX 4090", 128), Cu("RTX 4080 SUPER", 80), Cu("RTX 4080", 76), Cu("RTX 4070 Ti SUPER", 66), Cu("RTX 4070 Ti", 60),
        Cu("RTX 4070 SUPER", 56), Cu("RTX 4070", 46), Cu("RTX 4060 Ti", 34), Cu("RTX 4060", 24),
        Cu("RTX 3090 Ti", 84), Cu("RTX 3090", 82), Cu("RTX 3080 Ti", 80), Cu("RTX 3080", 68), Cu("RTX 3070 Ti", 48),
        Cu("RTX 3070", 46), Cu("RTX 3060 Ti", 38), Cu("RTX 3060", 28), Cu("RTX 3050", 20),
        // NVIDIA Turing: 64 lanes per SM, so the lane counts would read half of these.
        Cu("RTX 2080 Ti", 68), Cu("RTX 2080 SUPER", 48), Cu("RTX 2080", 46), Cu("RTX 2070 SUPER", 40), Cu("RTX 2070", 36),
        Cu("RTX 2060 SUPER", 34), Cu("RTX 2060", 30), Cu("GTX 1660 Ti", 24), Cu("GTX 1660 SUPER", 22), Cu("GTX 1660", 22),
        Cu("GTX 1650 SUPER", 20), Cu("GTX 1650", 14),
        // Intel Arc: Xe cores.
        Cu("Arc B580", 20), Cu("Arc B570", 18), Cu("Arc A770", 32), Cu("Arc A750", 28), Cu("Arc A580", 24), Cu("Arc A380", 8),
        Cu("Arc A310", 6), Cu("Arc 140V", 8), Cu("Arc 130V", 7),

        // Tuned values: one row per hardware class, with the docs/hardware/ report that measured it.
    ];

    /// <summary>The values for the adapter named <paramref name="adapterName"/> with PCI id
    /// <paramref name="adapterId"/> (<see cref="GpuDevice.AdapterId"/>; null or "unknown" when not known), from
    /// <paramref name="rows"/> (default <see cref="Rows"/>). The compute units of an adapter no row names come from
    /// <paramref name="caps"/>' lane counts when given (<see cref="ComputeUnitsOf"/>).</summary>
    public static AdapterValues For(string? adapterName, string? adapterId = null, IReadOnlyList<AdapterRow>? rows = null,
        DeviceCaps? caps = null)
    {
        AdapterRow[] matching = Matching(adapterName, adapterId, rows ?? Rows);
        T Pick<T>(Func<AdapterRow, T?> key, T fallback) where T : struct =>
            matching.Select(key).FirstOrDefault(v => v.HasValue) ?? fallback;
        return new AdapterValues(
            ComputeUnitsOf(adapterName, adapterId, caps, rows).Units,

            Pick(r => r.FrameSpinMicroseconds, Fallback.FrameSpinMicroseconds),
            Pick(r => r.LayersPerSubmit, Fallback.LayersPerSubmit),
            Pick(r => r.DmlAttentionMinKeys, Fallback.DmlAttentionMinKeys));
    }

    /// <summary>The compute units of an adapter and where they come from: the most specific row that sets them, else
    /// <see cref="DeviceCaps.DerivedComputeUnits"/> of <paramref name="caps"/> (every integrated GPU, laptop part and
    /// workstation card the table does not name), else <see cref="Fallback"/>.</summary>
    public static (int Units, ComputeUnitsSource Source) ComputeUnitsOf(string? adapterName, string? adapterId = null,
        DeviceCaps? caps = null, IReadOnlyList<AdapterRow>? rows = null)
    {
        if (Matching(adapterName, adapterId, rows ?? Rows).Select(r => r.ComputeUnits).FirstOrDefault(v => v.HasValue)
            is int row)
        {
            return (row, ComputeUnitsSource.Row);
        }
        return caps?.DerivedComputeUnits is int derived
            ? (derived, ComputeUnitsSource.Lanes)
            : (Fallback.ComputeUnits, ComputeUnitsSource.Fallback);
    }

    /// <summary>Whether a prefill's expert uploads run on the copy queue (copy-queue=auto): the most specific row that
    /// says so, else on for a discrete GPU, whose copy engine moves the bytes over PCIe while the compute units work
    /// (measured on the RX 6800: docs/decisions.md, "Expert copies on a copy queue, with route-ahead"), and off for an
    /// integrated GPU (UMA: the copy and the kernels share one memory) and the software adapter, where nothing shows it
    /// helps.</summary>
    public static bool CopyQueueFor(string? adapterName, string? adapterId, DeviceCaps caps,
        IReadOnlyList<AdapterRow>? rows = null) =>
        Matching(adapterName, adapterId, rows ?? Rows).Select(r => r.CopyQueue).FirstOrDefault(v => v.HasValue)
            ?? (!caps.Software && !caps.Uma);

    /// <summary>The kernel-path choice of selector <paramref name="selector"/> in the most specific row that sets one
    /// for this adapter, or null.</summary>
    public static string? KernelFor(string selector, string? adapterName, string? adapterId = null,
        IReadOnlyList<AdapterRow>? rows = null) =>
        Matching(adapterName, adapterId, rows ?? Rows)
            .Select(r => r.Kernels?.GetValueOrDefault(selector))
            .FirstOrDefault(v => v is not null);

    /// <summary>The rows that apply, most specific first: vendor:device, then adapter-name models by length, then vendor.</summary>
    private static AdapterRow[] Matching(string? adapterName, string? adapterId, IReadOnlyList<AdapterRow> rows)
    {
        string name = Normalize(adapterName);
        string id = (adapterId ?? "").ToLowerInvariant();
        return rows
            .Select(r => (Row: r, Rank: Specificity(r, name, id)))
            .Where(x => x.Rank > 0)
            .OrderByDescending(x => x.Rank)
            .Select(x => x.Row)
            .ToArray();
    }

    /// <summary>0: the row does not apply; vendor 1; a name model 2 + its length; vendor:device 10000.</summary>
    private static int Specificity(AdapterRow row, string name, string id)
    {
        if (row.IsPciId)
        {
            string match = row.Match[AdapterRow.PciPrefix.Length..].ToLowerInvariant();
            bool applies = match.Length > 0 && id.StartsWith(match, StringComparison.Ordinal) &&
                           (id.Length == match.Length || id[match.Length] == ':');
            return !applies ? 0 : match.Contains(':') ? 10_000 : 1;
        }
        int at = name.IndexOf(row.Match, StringComparison.OrdinalIgnoreCase);
        int end = at + row.Match.Length;
        bool whole = at >= 0 && (at == 0 || !char.IsLetterOrDigit(name[at - 1])) &&
                     (end == name.Length || !char.IsLetterOrDigit(name[end]));
        return whole ? 2 + row.Match.Length : 0;
    }

    /// <summary>"Intel(R) Arc(TM) A770 Graphics" -> "Intel Arc A770 Graphics".</summary>
    private static string Normalize(string? adapterName) =>
        string.Join(' ', (adapterName ?? "").Replace("(R)", " ", StringComparison.OrdinalIgnoreCase)
            .Replace("(TM)", " ", StringComparison.OrdinalIgnoreCase).Split(' ', StringSplitOptions.RemoveEmptyEntries));
}
