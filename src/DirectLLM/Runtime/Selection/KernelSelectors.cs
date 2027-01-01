using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>A candidate forced by the debug key <c>kernel=&lt;selector&gt;:&lt;candidate&gt;</c>.</summary>
internal sealed record KernelForce(string Selector, string Candidate);

/// <summary>The selectors, in the order the calibration runs them (expected value first), and their source stamps.</summary>
internal static class KernelSelectors
{
    /// <summary>Every selector. One whose measurement uses another's choice comes after it
    /// (<see cref="IKernelSelector.DependsOn"/>). The matvec selectors, the GEMM tiles and decode-readback come last: they
    /// must not take the first load's budget from the established ones.</summary>
    public static IReadOnlyList<IKernelSelector> All { get; } =
        [new WaveReductionSelector(), Int8GemmSelector.KQuant, Int8GemmSelector.Q6K, Int8GemmSelector.Block32,
            new ExpertTilesSelector(), new WeightBufferSelector(), new GdnLanesSelector(), new AttnTileShapeSelector(),
            new AttnWaveSelector(), new AttnPrefillSelector(), DmlGemmSelector.Dense, DmlGemmSelector.Q4,
            new MatVecShapeSelector(), new MatVecWaveSelector(), new Int8GemmTilesSelector(),
            new Fp32GemmTilesSelector(), new DecodeReadbackSelector()];

    public static IKernelSelector? Find(string id, IReadOnlyList<IKernelSelector>? selectors = null) =>
        (selectors ?? All).FirstOrDefault(s => s.Id == id);

    /// <summary>The candidate a calibration starts from and keeps unless another beats it by its margin: the adapter's
    /// <see cref="AdapterDefaults"/> row where it names one the device runs, else the class prior. A gain that a report
    /// measured on whole prompts can be too small for the margin of a short workload, which would undo the row.</summary>
    internal static string PriorOf(IKernelSelector selector, DeviceCaps caps, IReadOnlyList<AdapterRow>? rows = null) =>
        RowOf(selector, caps, rows) is { } row && selector.Candidates.Contains(row) && selector.Gate(caps, row) is null
            ? row : selector.Prior(caps);

    private static string? RowOf(IKernelSelector selector, DeviceCaps caps, IReadOnlyList<AdapterRow>? rows) =>
        AdapterDefaults.KernelFor(selector.Id, caps.AdapterName, string.Create(
            System.Globalization.CultureInfo.InvariantCulture, $"{caps.VendorId:x4}:{caps.DeviceId:x4}"), rows);

    /// <summary>Parses the value of <c>kernel=</c>: <c>&lt;selector&gt;:&lt;candidate&gt;</c> (the candidate must be
    /// one of the selector's, whether this device runs it is checked at load), or with a selector pattern ending in
    /// <c>*</c> (<c>gemm-*:fp32</c>: every selector whose id starts with <c>gemm-</c>, each of which must have the
    /// candidate). Throws <see cref="FormatException"/>.</summary>
    public static IReadOnlyList<KernelForce> Parse(string value, IReadOnlyList<IKernelSelector>? selectors = null)
    {
        selectors ??= All;
        int colon = value.IndexOf(':');
        if (colon <= 0 || colon == value.Length - 1)
        {
            throw new FormatException($"'{value}' is not default or <selector>:<candidate> ({Listing(selectors)})");
        }
        string id = value[..colon], candidate = value[(colon + 1)..];
        IKernelSelector[] matched = id.EndsWith('*')
            ? selectors.Where(s => s.Id.StartsWith(id[..^1], StringComparison.Ordinal)).ToArray()
            : Find(id, selectors) is { } one ? [one] : [];
        if (matched.Length == 0)
        {
            throw new FormatException($"no kernel selector '{id}' ({Listing(selectors)})");
        }
        foreach (IKernelSelector selector in matched)
        {
            if (!selector.Candidates.Contains(candidate))
            {
                throw new FormatException(
                    $"{selector.Id} has no candidate '{candidate}' (candidates: {string.Join(", ", selector.Candidates)})");
            }
        }
        return matched.Select(s => new KernelForce(s.Id, candidate)).ToArray();
    }

    /// <summary>"wave-reduction: tree, wave32, wave64; ..." for help texts.</summary>
    public static string Listing(IReadOnlyList<IKernelSelector>? selectors = null) =>
        string.Join("; ", (selectors ?? All).Select(s => $"{s.Id}: {string.Join(", ", s.Candidates)}"));

    /// <summary>The source stamp of <paramref name="selector"/>: a hash of its id, version, candidates and the
    /// expanded sources of its shader files (<paramref name="source"/> gives a file's text as compiled; null: the
    /// embedded shaders), and of its prior on <paramref name="caps"/> (null: left out): a comparison is against the
    /// prior, so its result does not hold for another one. <paramref name="timing"/> is the version of the loops that time
    /// it. A change to any of them measures the selector again;
    /// nothing else does.</summary>
    public static string Stamp(IKernelSelector selector, Func<string, string>? source = null, DeviceCaps? caps = null,
        IReadOnlyList<AdapterRow>? rows = null, int timing = AdaptiveTiming.Version) =>
        Hash(selector, source, caps is null ? null : StampedPrior(selector, caps, rows), timing);

    /// <summary>The prior as the stamp has it: an adapter row's candidate even where the device cannot run it, so a
    /// device opened with DirectML and one without (<see cref="PriorOf"/> differs) give one stamp.</summary>
    private static string StampedPrior(IKernelSelector selector, DeviceCaps caps, IReadOnlyList<AdapterRow>? rows = null) =>
        RowOf(selector, caps, rows) ?? selector.Prior(caps);

    private static string Hash(IKernelSelector selector, Func<string, string>? source, string? prior,
        int timing = AdaptiveTiming.Version)
    {
        var b = new StringBuilder();
        b.Append(selector.Id).Append('|').Append(selector.Version).Append('|')
            .AppendJoin(',', selector.Candidates).Append('|').Append(prior)
            .Append('|').Append(timing).Append('\n');
        return Hash(b, selector.ShaderFiles, source ?? EmbeddedSource);
    }

    /// <summary>The stamp of results that are no selector's: <paramref name="version"/> and the sources of
    /// <paramref name="files"/>.</summary>
    public static string Stamp(string version, IReadOnlyList<string> files, Func<string, string> source) =>
        Hash(new StringBuilder(version).Append('\n'), files, source);

    private static string Hash(StringBuilder b, IReadOnlyList<string> files, Func<string, string> source)
    {
        foreach (string file in files)
        {
            b.Append(file).Append('\n').Append(source(file)).Append('\n');
        }
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(b.ToString())), 0, 8).ToLowerInvariant();
    }

    private static readonly Lazy<ShaderCompiler> s_embedded = new(() => new ShaderCompiler(cacheDirectory: ""));

    private static string EmbeddedSource(string file) => s_embedded.Value.ExpandedSource(file);

    /// <summary>The stamp function of a device: its compiler's sources (which honour a shader source override) and its
    /// priors. A selector's stamp is hashed once per compiler and prior (the embedded shaders: once per process) and kept: a load resolves
    /// and a calibration stores every selector's stamp, each several times.</summary>
    public static Func<IKernelSelector, string> StampsOf(GpuDevice? device)
    {
        if (device is null)
        {
            return s => s_embeddedStamps.GetOrAdd((s, null), key => Hash(key.Selector, null, null));
        }
        ShaderCompiler compiler = device.Compiler;
        DeviceCaps caps = device.Caps;
        ConcurrentDictionary<(IKernelSelector Selector, string? Prior), string> stamps = s_stamps.GetValue(compiler, _ => new());
        return s => stamps.GetOrAdd((s, StampedPrior(s, caps)), key => Hash(key.Selector, compiler.ExpandedSource, key.Prior));
    }

    private static readonly ConcurrentDictionary<(IKernelSelector Selector, string? Prior), string> s_embeddedStamps = new();

    private static readonly ConditionalWeakTable<ShaderCompiler,
        ConcurrentDictionary<(IKernelSelector Selector, string? Prior), string>> s_stamps = new();
}
