using DirectLLM.Gguf;
using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>How prefill cuts the routed pairs into the tiles of the grouped expert GEMM (<see cref="ExpertTilePath"/>):
/// <c>mixed</c> (the default: a tile height per remainder, wide and deep tiles), <c>mixed-small</c> (the same heights
/// with half the registers and a third of the groupshared memory) or <c>uniform</c> (one height per batch, the safe
/// candidate). The candidates trade empty tile rows against dispatches, registers and groupshared memory, so the
/// order depends on the compute units, the register file and the groupshared limit per core. All give the same bits.
///
/// Check: two experts of 200 x 512 in Q4_K, Q6_K and Q8_0 with 1 to 70 pairs (every tile height) on grid activations,
/// against the fp64 product. Workload: the gate + up and down GEMMs of Qwen4-35B-A3B's experts (Q4_K) for a quarter of
/// 1024 tokens' top-8 pairs, over 64 experts whose shares fall geometrically, as routing spreads them.</summary>
internal sealed class ExpertTilesSelector : IKernelSelector
{
    public const string SelectorId = "expert-tiles";

    public const string Mixed = "mixed", MixedSmall = "mixed-small", Uniform = "uniform";

    public string Id => SelectorId;

    public string Description =>
        "tiles of the grouped expert GEMMs in prefill: mixed heights (mixed, mixed-small with fewer registers and less groupshared memory) or one height per batch (uniform)";

    public string Version => "2";

    public IReadOnlyList<string> Candidates { get; } = [Mixed, MixedSmall, Uniform];

    public string Safe => Uniform;

    public IReadOnlyList<string> ShaderFiles { get; } = ["gemm_expert.hlsl", "gemm_q8_expert.hlsl", "quant_q8_1.hlsl"];

    public double Margin => 1.05;

    /// <summary><c>mixed-small</c> needs more than the 3-5% by which the workload rates it better than <c>mixed</c> on the
    /// RX 6800, where whole prefills are 0.4% slower with it.</summary>
    public double MarginFor(string candidate) => candidate == MixedSmall ? 1.06 : Margin;

    public double EstimatedSeconds => 0.1;

    public int SettledLoops => 0;

    /// <summary>The workload's Q4_K experts run int8 or fp32 GEMMs as <c>gemm-q4k</c> chose, and the tile shapes cost
    /// differently on the two.</summary>
    public IReadOnlyList<string> DependsOn { get; } = [Int8GemmSelector.KQuantId];

    public static ExpertTilePath ToPath(string candidate) => candidate switch
    {
        Mixed => ExpertTilePath.Mixed,
        MixedSmall => ExpertTilePath.MixedSmall,
        Uniform => ExpertTilePath.Uniform,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate) => null;

    public string Default(DeviceCaps caps) => Mixed;

    public string Prior(DeviceCaps caps) => Mixed;

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { ExpertTiles = ToPath(candidate) };

    private const int CheckIn = 512, CheckOut = 200;

    private static readonly int[] CheckPairs = [70, 33, 17, 1];

    private static readonly GgmlType[] CheckTypes = [GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0];

    private const int Tokens = 1024, TopK = 8, Experts = 64, Embd = 2048, Ff = 512;

    /// <summary>The routed pairs per expert of the workload: shares falling by 5% from one expert to the next.</summary>
    internal static int[] WorkloadPairs()
    {
        double sum = Enumerable.Range(0, Experts).Sum(e => Math.Pow(0.95, e));
        int[] pairs = [.. Enumerable.Range(0, Experts).Select(e => (int)(Tokens * TopK / 4 * Math.Pow(0.95, e) / sum) + 1)];
        return pairs;
    }

    /// <summary>The tile table and runs of <paramref name="path"/> for experts in slots 0, 1, ... with
    /// <paramref name="counts"/> pairs each, the pair ids in expert order.</summary>
    internal static (uint[] Table, ulong OrderOffset, ExpertTileRun[] Runs) Tiles(ExpertTilePath path, GgmlType type,
        int[] counts)
    {
        int pairs = counts.Sum(), start = 0, tiles = 0;
        var experts = new ExpertPairs[counts.Length];
        for (int e = 0; e < counts.Length; start += counts[e++])
        {
            experts[e] = new ExpertPairs(e, start, counts[e]);
        }
        // No tile is lower than 16 rows, so an expert has at most one that is not full.
        var table = new uint[(pairs / 16 + counts.Length) * ExpertTiles.TileUints];
        var runs = new ExpertTileRun[ExpertTiles.MaxRuns];
        int used = ExpertTiles.Cut(path, ExpertTiles.UniformRows((double)pairs / counts.Length), experts, table,
            ref tiles, runs);
        for (int r = 0; r < used; r++)
        {
            (int bn, int nb) = ExpertTiles.Shape(path, type, runs[r].Bm);
            runs[r] = runs[r] with { Bn = bn, Nb = nb };
        }
        int length = tiles * ExpertTiles.TileUints;
        return ([.. table.AsSpan(0, length), .. Enumerable.Range(0, pairs).Select(p => (uint)p)], (ulong)length * 4,
            runs[..used]);
    }

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        ExpertTilePath path = ToPath(candidate);
        bool int8 = caps.ShaderModel >= Vortice.Direct3D12.ShaderModel.Model6_4;
        foreach (GgmlType type in CheckTypes)
        {
            IEnumerable<int> heights = path == ExpertTilePath.Uniform
                ? type == GgmlType.Q4_K ? [32, 64] : [32]
                : ExpertTiles.Heights.ToArray();
            foreach (int bm in heights)
            {
                (int bn, int nb) = ExpertTiles.Shape(path, type, bm);
                yield return GpuKernels.ExpertGemmSpec(type, bm, bn, nb, int8);
            }
        }
    }

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        var result = new CheckResult(true, 0, null);
        var rng = new Random(61);
        int pairs = CheckPairs.Sum();
        using GpuBuffer quant = d.CreateBuffer(GpuKernels.QuantizedActivationBytes(pairs, CheckIn), GpuBufferKind.Device,
            "calib-expert-q8");
        var k = new GpuKernels(d, context.PathsFor(this, candidate)) { QuantScratch = quant };
        try
        {
            foreach (GgmlType type in CheckTypes)
            {
                ulong stride = (GpuKernels.WeightBytes(type, CheckIn, CheckOut) + GpuKernels.WeightTailPadding + 255) & ~255UL;
                var slots = new byte[stride * (ulong)CheckPairs.Length];
                byte[][] w = [.. CheckPairs.Select(_ => QuantWeights(type, CheckIn, CheckOut, rng))];
                for (int e = 0; e < w.Length; e++)
                {
                    w[e].CopyTo(slots, (long)stride * e);
                }
                float[] x = GridActivations(pairs * CheckIn, GpuKernels.ActivationBlock(type), rng);
                (uint[] table, ulong order, ExpertTileRun[] runs) = Tiles(ToPath(candidate), type, CheckPairs);
                using GpuBuffer wb = Buffer<byte>(d, slots, "calib-expert-w");
                using GpuBuffer xb = Buffer<float>(d, x, "calib-expert-x");
                using GpuBuffer tb = Buffer<uint>(d, table, "calib-expert-tiles");
                using GpuBuffer yb = d.CreateBuffer((ulong)pairs * CheckOut * 4 + 64, GpuBufferKind.Device, "calib-expert-y");
                k.GemmExpert(type, ExpertPages.Single(wb, stride), 0, CheckIn, CheckOut, xb, pairs, 1, tb, order, pairs,
                    runs, pairs, yb);
                float[] y = Read(d, yb, pairs * CheckOut);
                double[] expected = context.CachedReference($"{SelectorId}/check/{type}", () =>
                {
                    var all = new List<double>();
                    int row = 0;
                    for (int e = 0; e < w.Length; row += CheckPairs[e++])
                    {
                        all.AddRange(Reference.Gemm(type, w[e], x[(row * CheckIn)..((row + CheckPairs[e]) * CheckIn)],
                            CheckPairs[e], CheckIn, CheckOut));
                    }
                    return all.ToArray();
                });
                result = result.And(CheckResult.Within(RelError(y, expected), 2e-5, $"{type} expert GEMM"));
            }
        }
        finally
        {
            d.Flush("calibration");
        }
        return result;
    }

    /// <summary><paramref name="paths"/> with the GEMM path chosen for the workload's weights.</summary>
    internal static KernelPaths MeasuredPaths(KernelPaths paths, DeviceCaps caps, Func<string, string?>? chosen) =>
        Int8GemmSelector.KQuant.ApplyChosen(paths, caps, chosen);

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        const GgmlType type = GgmlType.Q4_K;
        ulong upBytes = (GpuKernels.WeightBytes(type, Embd, 2 * Ff) + 255) & ~255UL;
        ulong stride = (upBytes + GpuKernels.WeightBytes(type, Ff, Embd) + GpuKernels.WeightTailPadding + 255) & ~255UL;
        int[] counts = WorkloadPairs();
        int pairs = counts.Sum();
        (GpuBuffer w, GpuBuffer x, GpuBuffer a, GpuBuffer y, GpuBuffer quant) = context.Shared(SelectorId, () =>
            CalibrationBuffers.Keep(owned =>
            {
                var rng = new Random(62);
                return (owned.Add(PatternWeights(d, GgmlType.Q4_K, 256, checked((int)(stride * Experts / 144)), rng, "calib-expert-w")),
                    owned.Add(Buffer<float>(d, Floats(pairs * Embd, rng), "calib-expert-x")),
                    owned.Add(Buffer<float>(d, Floats(pairs * Ff, rng), "calib-expert-a")),
                    owned.Add(d.CreateBuffer((ulong)pairs * Embd * 4, GpuBufferKind.Device, "calib-expert-y")),
                    owned.Add(d.CreateBuffer(GpuKernels.QuantizedActivationBytes(pairs, Embd), GpuBufferKind.Device, "calib-expert-q8")));
            })).Value;
        (uint[] table, ulong order, ExpertTileRun[] runs) = Tiles(ToPath(candidate), type, counts);
        using GpuBuffer tb = Buffer<uint>(d, table, "calib-expert-tiles");
        try
        {
            var k = new GpuKernels(d, MeasuredPaths(context.PathsFor(this, candidate), d.Caps, context.Chosen))
            {
                QuantScratch = quant,
            };
            ExpertPages pages = ExpertPages.Single(w, stride);
            // Many repetitions per sample: on the RX 6800 a pass of mixed takes 1087 or 1135 us at random, so the median
            // of single passes fell on either side of the margin.
            return AdaptiveTiming.SecondsPerRep(reps => AdaptiveTiming.GpuSeconds(d, "calibration expert-tiles", () =>
            {
                for (int i = 0; i < reps; i++)
                {
                    k.GemmExpert(type, pages, 0, Embd, 2 * Ff, x, pairs, 1, tb, order, pairs, runs, pairs, y);
                    k.GemmExpert(type, pages, upBytes, Ff, Embd, a, pairs, 1, tb, order, pairs, runs, pairs, y);
                }
            }), 16, 7, AdaptiveTiming.Statistic.Median);
        }
        finally
        {
            d.Flush("calibration");
        }
    }
}
