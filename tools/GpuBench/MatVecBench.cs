using System.Globalization;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;

/// <summary>Where a dense matvec's time goes and whether rows with few live registers are faster, for GPUs unlike the
/// RX 6800 (integrated ones above all):
///   GpuBench mvslice [--types Q4_K,Q6_K,Q8_0] [--rounds 3] [--only TEXT]
/// Per type: the engine's kernel in several shapes, Shaders/matvec_slice.hlsl reading only, reading and decoding, and
/// whole, with fp32 and fp16 activations. A round times every arm once, so a slow spell of the machine meets them all;
/// the table has the median, the lowest and the highest round. Whole matvecs are checked against the fp64 product.</summary>
internal static class MatVecBench
{
    private const int NIn = 4096, NOut = 12288, CheckOut = 61;

    private sealed record Arm(string Name, string File, Dictionary<string, string> Defines, int RowsPerGroup, bool Half, bool Product)
    {
        public List<double> Rates { get; } = [];
        public ComputeKernel? Kernel { get; set; }
        public string Note { get; set; } = "";
    }

    public static int Run(string[] args)
    {
        string Option(string name, string fallback) =>
            Array.IndexOf(args, name) is >= 0 and var i && i + 1 < args.Length ? args[i + 1] : fallback;
        GgmlType[] types = [.. Option("--types", "Q4_K,Q6_K,Q8_0").Split(',').Select(Enum.Parse<GgmlType>)];
        int rounds = int.Parse(Option("--rounds", "3"), CultureInfo.InvariantCulture);
        string only = Option("--only", "");
        using var gpu = new GpuDevice(new GpuDeviceOptions
        {
            AdapterIndex = -1, ShaderSourceDirectory = Path.Combine(AppContext.BaseDirectory, "Shaders"),
        });
        // More than the last-level cache: 128 MiB on an RX 6800, a few MiB on an integrated GPU.
        int copies = gpu.IsUma ? 2 : 12;
        Console.WriteLine($"{gpu.AdapterName}: {gpu.Caps.Describe()}");
        bool wrong = false;
        foreach (GgmlType type in types)
        {
            List<Arm> arms = [.. Arms(type, gpu.Caps.Native16BitShaderOps).Where(a => a.Name.Contains(only, StringComparison.Ordinal))];
            var rng = new Random(7);
            float[] x = CheckData.Floats(NIn, rng);
            byte[] cw = CheckData.QuantWeights(type, NIn, CheckOut, rng);
            double[] expected = Reference.Gemm(type, cw, x, 1, NIn, CheckOut);
            using GpuBuffer cwb = CheckData.Buffer<byte>(gpu, cw, "check-w");
            using GpuBuffer xb = CheckData.Buffer<float>(gpu, x, "x");
            using GpuBuffer xh = CheckData.Buffer<Half>(gpu, x.Select(v => (Half)v).ToArray(), "x-half");
            using GpuBuffer y = gpu.CreateBuffer(NOut * 4 + 64, GpuBufferKind.Device, "y");
            GpuBuffer[] w = [.. Enumerable.Range(0, copies).Select(i => CheckData.PatternWeights(gpu, type, NIn, NOut, rng, $"w{i}"))];
            foreach (Arm arm in arms)
            {
                try
                {
                    arm.Kernel = gpu.GetKernel(arm.File, arm.Defines, profile: arm.Half ? "cs_6_2" : "cs_6_0");
                    Dispatch(gpu, arm, cwb, arm.Half ? xh : xb, y, CheckOut);
                    double error = CheckData.RelError(CheckData.Read(gpu, y, CheckOut), expected);
                    if (arm.Product)
                    {
                        bool ok = error < (arm.Half ? 2e-3 : 2e-5);
                        wrong |= !ok;
                        arm.Note = string.Create(CultureInfo.InvariantCulture, $"{error:E1}{(ok ? "" : " WRONG")}");
                    }
                }
                catch (Exception e) when (e is not OutOfMemoryException && !gpu.IsLost)
                {
                    (arm.Kernel, arm.Note, wrong) = (null, "failed: " + e.Message.Split('\n')[0], true);
                }
            }
            double bytes = copies * (double)GpuKernels.WeightBytes(type, NIn, NOut);
            for (int round = 0; round < rounds; round++)
            {
                foreach (Arm arm in arms.Where(a => a.Kernel is not null))
                {
                    arm.Rates.Add(bytes / 1e9 / AdaptiveTiming.SecondsPerPass((_, _) => AdaptiveTiming.GpuSeconds(gpu, "mvslice", () =>
                    {
                        foreach (GpuBuffer b in w)
                        {
                            Dispatch(gpu, arm, b, arm.Half ? xh : xb, y, NOut);
                        }
                    }), 1, 1, 9, AdaptiveTiming.Statistic.Median));
                }
            }
            Console.WriteLine($"\n{type} {NIn}x{NOut}, GB/s of weights\n\n| arm | median | low | high | rel. error |\n|---|---|---|---|---|");
            foreach (Arm arm in arms)
            {
                double[] r = [.. arm.Rates.Order()];
                Console.WriteLine(r.Length == 0 ? $"| {arm.Name} | - | - | - | {arm.Note} |" : string.Create(CultureInfo.InvariantCulture,
                    $"| {arm.Name} | {r[r.Length / 2]:F2} | {r[0]:F2} | {r[^1]:F2} | {arm.Note} |"));
            }
            foreach (GpuBuffer b in w)
            {
                b.Dispose();
            }
            gpu.Flush();
        }
        return wrong ? 1 : 0;
    }

    private static IEnumerable<Arm> Arms(GgmlType type, bool native16)
    {
        string engine = type == GgmlType.Q4_K ? "matvec_q4_k.hlsl" : type == GgmlType.Q8_0 ? "matvec_q8_0.hlsl"
            : type == GgmlType.Q6_K ? "matvec_q6_k.hlsl"
            : throw new ArgumentException($"mvslice has no {type}");
        Arm Make(string name, string file, int tpr, int nr, int rpg, int mode, bool half)
        {
            var d = new Dictionary<string, string> { ["TPR"] = $"{tpr}", ["NR"] = $"{nr}", ["RPG"] = $"{rpg}" };
            if (file != engine)
            {
                (d["QT"], d["MODE"], d["HALF"]) = ($"{(int)type}", $"{mode}", half ? "1" : "0");
                if (half)
                {
                    d[ShaderCompiler.Native16Define] = "1";
                }
            }
            return new Arm($"{name} {tpr}x{nr}x{rpg}", file, d, nr * rpg, half, mode == 0);
        }
        foreach ((int tpr, int nr, int rpg) in new[] { (64, 4, 1), (64, 2, 1), (64, 1, 1), (16, 2, 4), (16, 1, 4) })
        {
            yield return Make("engine", engine, tpr, nr, rpg, 0, false);
        }
        foreach ((int mode, string name) in new[] { (1, "read"), (2, "read+decode"), (3, "read+x") })
        {
            yield return Make(name, "matvec_slice.hlsl", 64, 4, 1, mode, false);
            yield return Make(name, "matvec_slice.hlsl", 16, 1, 4, mode, false);
        }
        foreach (bool half in native16 ? new[] { false, true } : [false])
        {
            foreach ((int tpr, int nr, int rpg) in new[] { (64, 8, 1), (64, 4, 1), (64, 2, 1), (32, 4, 2), (16, 4, 4), (16, 2, 4), (1, 1, 64) })
            {
                yield return Make(half ? "slice fp16" : "slice", "matvec_slice.hlsl", tpr, nr, rpg, 0, half);
            }
        }
    }

    private static void Dispatch(GpuDevice gpu, Arm arm, GpuBuffer w, GpuBuffer x, GpuBuffer y, int nOut)
    {
        uint groups = (uint)((nOut + arm.RowsPerGroup - 1) / arm.RowsPerGroup);
        gpu.Dispatch(arm.Kernel!, groups, 1, 1, [NIn, (uint)nOut, groups, 1u], [w, x], [y]);
    }
}
