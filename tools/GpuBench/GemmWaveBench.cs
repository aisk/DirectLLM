using System.Globalization;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;

/// <summary>The fp32 prefill GEMM's tiles against Shaders/gemm_wave.hlsl, which keeps its operands in registers instead of
/// groupshared memory, on GPUs with 16 lanes a wave:
///   GpuBench gemmwave [--types Q4_K,Q8_0] [--ms 16,256] [--rounds 3]
/// Every arm is checked against the fp64 product. The rounds time each arm once in turn.</summary>
internal static class GemmWaveBench
{
    private const int NIn = 4096, NOut = 4096, CheckIn = 1024, CheckOut = 133, CheckRows = 19;

    private sealed record Arm(string Name, string File, Dictionary<string, string> Defines, int Rows, int Columns)
    {
        public List<double> Rates { get; } = [];
        public ComputeKernel? Kernel { get; set; }
        public string Note { get; set; } = "";
    }

    public static int Run(string[] args)
    {
        string Option(string name, string fallback) =>
            Array.IndexOf(args, name) is >= 0 and var i && i + 1 < args.Length ? args[i + 1] : fallback;
        GgmlType[] types = [.. Option("--types", "Q4_K,Q8_0").Split(',').Select(Enum.Parse<GgmlType>)];
        int[] ms = [.. Option("--ms", "16,256").Split(',').Select(v => int.Parse(v, CultureInfo.InvariantCulture))];
        int rounds = int.Parse(Option("--rounds", "3"), CultureInfo.InvariantCulture);
        using var gpu = new GpuDevice(new GpuDeviceOptions
        {
            AdapterIndex = -1, ShaderSourceDirectory = Path.Combine(AppContext.BaseDirectory, "Shaders"),
        });
        Console.WriteLine($"{gpu.AdapterName}: {gpu.Caps.Describe()}");
        bool lanes16 = gpu.Caps is { WaveOps: true, WaveLaneCountMin: 16, WaveLaneCountMax: 16 };
        bool wrong = false;
        foreach (GgmlType type in types)
        {
            var rng = new Random(9);
            float[] cx = CheckData.Floats(CheckIn * CheckRows, rng);
            byte[] cw = CheckData.QuantWeights(type, CheckIn, CheckOut, rng);
            double[] expected = Reference.Gemm(type, cw, cx, CheckRows, CheckIn, CheckOut);
            using GpuBuffer cwb = CheckData.Buffer<byte>(gpu, cw, "check-w");
            using GpuBuffer cxb = CheckData.Buffer<float>(gpu, cx, "check-x");
            using GpuBuffer w = CheckData.PatternWeights(gpu, type, NIn, NOut, rng, "w");
            using GpuBuffer x = CheckData.Buffer<float>(gpu, CheckData.Floats(NIn * ms.Max(), rng), "x");
            using GpuBuffer y = gpu.CreateBuffer((ulong)NOut * (ulong)ms.Max() * 4 + 64, GpuBufferKind.Device, "y");
            foreach (int m in ms)
            {
                List<Arm> arms = [.. Arms(type, lanes16)];
                foreach (Arm arm in arms)
                {
                    try
                    {
                        arm.Kernel = gpu.GetKernel(arm.File, arm.Defines);
                        Dispatch(gpu, arm, cwb, cxb, y, CheckRows, CheckOut, CheckIn);
                        double error = CheckData.RelError(CheckData.Read(gpu, y, CheckRows * CheckOut), expected);
                        wrong |= !(error < 2e-5);
                        arm.Note = string.Create(CultureInfo.InvariantCulture, $"{error:E1}{(error < 2e-5 ? "" : " WRONG")}");
                    }
                    catch (Exception e) when (e is not OutOfMemoryException && !gpu.IsLost)
                    {
                        (arm.Kernel, arm.Note, wrong) = (null, "failed: " + e.Message.Split('\n')[0], true);
                    }
                }
                for (int round = 0; round < rounds; round++)
                {
                    foreach (Arm arm in arms.Where(a => a.Kernel is not null))
                    {
                        double seconds = Enumerable.Range(0, 3).Select(_ => AdaptiveTiming.GpuSeconds(gpu, "gemmwave",
                            () => Dispatch(gpu, arm, w, x, y, m, NOut, NIn))).Order().ElementAt(1);
                        arm.Rates.Add(2.0 * m * NIn * NOut / seconds / 1e9);
                    }
                }
                Console.WriteLine($"\n{type} {NIn}x{NOut}, {m} rows, GFLOP/s\n\n| arm | median | low | high | rel. error |\n|---|---|---|---|---|");
                foreach (Arm arm in arms)
                {
                    double[] r = [.. arm.Rates.Order()];
                    Console.WriteLine(r.Length == 0 ? $"| {arm.Name} | - | - | - | {arm.Note} |" : string.Create(
                        CultureInfo.InvariantCulture, $"| {arm.Name} | {r[r.Length / 2]:F0} | {r[0]:F0} | {r[^1]:F0} | {arm.Note} |"));
                }
            }
            gpu.Flush();
        }
        return wrong ? 1 : 0;
    }

    private static IEnumerable<Arm> Arms(GgmlType type, bool lanes16)
    {
        foreach ((int bm, int bn) in new[] { (16, 64), (32, 64), (32, 128), (64, 64), (64, 128), (128, 128) })
        {
            yield return new Arm($"engine {bm}x{bn}", "gemm.hlsl", new Dictionary<string, string>
            {
                ["WTYPE"] = $"{(int)type}", ["BM"] = $"{bm}", ["BN"] = $"{bn}", ["ACC"] = "0", ["SPLITK"] = "0",
            }, bm, bn);
        }
        foreach (int mr in lanes16 ? new[] { 8, 16 } : [])
        {
            yield return new Arm($"engine wave {mr}x16", "gemm_wave16.hlsl",
                new Dictionary<string, string> { ["WTYPE"] = $"{(int)type}", ["MR"] = $"{mr}", ["ACC"] = "0" }, mr, 16);
        }
        foreach (int mr in lanes16 && (type is GgmlType.Q4_K or GgmlType.Q8_0) ? new[] { 8, 16 } : [])
        {
            yield return new Arm($"wave {mr}x16", "gemm_wave.hlsl",
                new Dictionary<string, string> { ["WTYPE"] = $"{(int)type}", ["MR"] = $"{mr}" }, mr, 16);
        }
    }

    private static void Dispatch(GpuDevice gpu, Arm arm, GpuBuffer w, GpuBuffer x, GpuBuffer y, int m, int nOut, int nIn) =>
        gpu.Dispatch(arm.Kernel!, (uint)((nOut + arm.Columns - 1) / arm.Columns), (uint)((m + arm.Rows - 1) / arm.Rows), 1,
            [(uint)m, (uint)nOut, (uint)nIn, (uint)nIn], [w, x], [y]);
}
