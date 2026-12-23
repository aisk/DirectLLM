using System.Diagnostics;
using System.Runtime.Intrinsics;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;

// CPU micro-benchmarks. Usage:
//   dotnet run -c Release --project tools/CpuBench -- [membw] [moe <30B gguf>] [prefill <30B gguf>] [dense <dense gguf>]
//       [dots] [--threads 8,16] [--iters N] [--tokens 512] [--layers N]
// membw: streaming read bandwidth of a 1 GiB buffer per thread count (the roofline).
// moe:   one decode token's routed experts (top-k random distinct experts) per MoE layer through CpuExpertCompute,
//        cycling over all layers so the weights come from DRAM; reports ms per layer and effective GB/s.
//        --gap us: the caller spins this long between layers (the GPU part of a --hog decode), not timed.
// prefill: a prompt batch's routed experts (--tokens rows, skewed routing) through CpuExpertCompute, over the first
//        --layers MoE layers; reports ms per layer and tokens/s of the experts of all layers.
// dots:  ns per dot product of a cached weight row, one activation row at a time and four (VecDotX4), per quant type.
// dense: one decode token's matvecs (attention q/k/v/o and FFN gate/up/down) per layer through CpuMatMul.
var sections = new List<(string Name, string? Path)>();
int[] threadCounts = [CpuThreadPool.DefaultThreads];
int iters = 5;
double gapUs = 0;
bool prefetch = false;
bool decodePath = true;
int tokens = 512, benchLayers = 4;
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--threads": threadCounts = args[++i].Split(',').Select(int.Parse).ToArray(); break;
        case "--iters": iters = int.Parse(args[++i]); break;
        case "--gap": gapUs = double.Parse(args[++i]); break;
        case "--prefetch": prefetch = true; break;
        case "--old": decodePath = false; break;
        case "--tokens": tokens = int.Parse(args[++i]); break;
        case "--layers": benchLayers = int.Parse(args[++i]); break;
        case "dots": sections.Add(("dots", null)); break;
        case "prefill": sections.Add(("prefill", args[++i])); break;
        case "membw": sections.Add(("membw", null)); break;
        case "moe": sections.Add(("moe", args[++i])); break;
        case "dense": sections.Add(("dense", args[++i])); break;
        case "types": sections.Add(("types", args[++i])); break;
        default: throw new ArgumentException($"unknown argument {args[i]}");
    }
}
if (sections.Count == 0)
{
    sections.Add(("membw", null));
}
foreach ((string name, string? path) in sections)
{
    foreach (int threads in threadCounts)
    {
        switch (name)
        {
            case "membw": Bench.MemBw(threads, iters); break;
            case "moe": Bench.Moe(path!, threads, iters, gapUs, prefetch, decodePath); break;
            case "prefill": Bench.Prefill(path!, threads, iters, tokens, benchLayers); break;
            case "dots": Bench.Dots(iters); break;
            case "dense": Bench.Dense(path!, threads, iters); break;
            case "types": Bench.Types(path!); break;
        }
    }
}

internal static unsafe class Bench
{
    public static void MemBw(int threads, int iters)
    {
        const long bytes = 1L << 30;
        using var buf = new NativeBuffer(bytes);
        System.Runtime.InteropServices.NativeMemory.Fill(buf.Pointer, (nuint)bytes, 1);
        using var pool = new CpuThreadPool(threads);
        foreach (long inter in new long[] { 0, 4096, 16384, 65536, 262144 })
        {
        long chunk = bytes / threads;
        var sink = new long[threads * 16];
        var times = new List<double>();
        for (int it = 0; it < iters + 1; it++)
        {
            long t0 = Stopwatch.GetTimestamp();
            pool.Run((w, n) =>
            {
                Vector256<byte> a0 = default, a1 = default, a2 = default, a3 = default;
                if (inter == 0)
                {
                    byte* p = buf.Pointer + chunk * w;
                    for (long o = 0; o < chunk; o += 128)
                    {
                        a0 ^= Vector256.Load(p + o);
                        a1 ^= Vector256.Load(p + o + 32);
                        a2 ^= Vector256.Load(p + o + 64);
                        a3 ^= Vector256.Load(p + o + 96);
                    }
                }
                else
                {
                    for (long c0 = inter * w; c0 < bytes; c0 += inter * n)
                    {
                        byte* p = buf.Pointer + c0;
                        for (long o = 0; o < inter; o += 128)
                        {
                            a0 ^= Vector256.Load(p + o);
                            a1 ^= Vector256.Load(p + o + 32);
                            a2 ^= Vector256.Load(p + o + 64);
                            a3 ^= Vector256.Load(p + o + 96);
                        }
                    }
                }
                sink[w * 16] = (a0 ^ a1 ^ a2 ^ a3).AsInt64().GetElement(0);
            });
            if (it > 0)
            {
                times.Add(Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
        }
        times.Sort();
        Console.WriteLine($"membw threads {threads,2} interleave {inter,6}: {bytes / times[times.Count / 2] / 1e9:F1} GB/s (best {bytes / times[0] / 1e9:F1})");
        }
    }

    public static void Moe(string path, int threads, int iters, double gapUs, bool prefetch, bool decodePath)
    {
        using GgufFile f = GgufFile.Open(path);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var backend = new CpuBackend(c, threads);
        var compute = new CpuExpertCompute(backend) { UseDecodePath = decodePath };
        int nEmbd = c.EmbeddingLength, k = c.ExpertUsedCount, nExp = c.ExpertCount;
        var layers = new MmapExpertWeights[c.LayerCount];
        long bytesPerToken = 0;
        for (int l = 0; l < c.LayerCount; l++)
        {
            layers[l] = new MmapExpertWeights(f, l, nEmbd, c.ExpertFeedForwardLength, nExp);
            bytesPerToken += layers[l].ExpertBytes * k;
        }
        var rng = new Random(1234);
        float* x = (float*)NativeBufferAlloc(nEmbd * 4);
        float* y = (float*)NativeBufferAlloc(nEmbd * 4);
        for (int i = 0; i < nEmbd; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        var plan = new MoePlan();
        int[] ids = new int[k];
        float[] weights = new float[k];
        // Fault every expert page in once (page cache to working set), like a warm decode.
        long t00 = Stopwatch.GetTimestamp();
        long sum = 0;
        for (int l = 0; l < c.LayerCount; l++)
        {
            for (int e = 0; e < nExp; e++)
            {
                ExpertWeights ew = layers[l].Get(e);
                foreach (WeightRef w in new[] { ew.Gate, ew.Up, ew.Down })
                {
                    for (long o = 0; o < w.ByteSize; o += 4096)
                    {
                        sum += w.Data[o];
                    }
                }
            }
        }
        Console.WriteLine($"prefault {Stopwatch.GetElapsedTime(t00).TotalSeconds:F1} s ({sum & 1})");
        {
            // The decode path must match the batched path bit for bit.
            float* y2 = (float*)NativeBufferAlloc(nEmbd * 4);
            int mismatches = 0;
            for (int l = 0; l < c.LayerCount; l++)
            {
                for (int j = 0; j < k; j++)
                {
                    ids[j] = (l * 7 + j * 13) % nExp;
                    weights[j] = 0.05f + 0.01f * j;
                }
                plan.Build(ids, 1, k, nExp);
                bool keep = compute.UseDecodePath;
                compute.UseDecodePath = true;
                compute.Run(x, plan, weights, layers[l], y);
                compute.UseDecodePath = false;
                compute.Run(x, plan, weights, layers[l], y2);
                compute.UseDecodePath = keep;
                for (int i = 0; i < nEmbd; i++)
                {
                    if (BitConverter.SingleToInt32Bits(y[i]) != BitConverter.SingleToInt32Bits(y2[i]))
                    {
                        mismatches++;
                    }
                }
            }
            Console.WriteLine($"decode vs batched path: {mismatches} mismatching outputs");
        }
        var times = new List<double>();
        for (int it = 0; it < iters + 1; it++)
        {
            double elapsed = 0;
            for (int l = 0; l < c.LayerCount; l++)
            {
                var picked = new HashSet<int>();
                for (int j = 0; j < k; j++)
                {
                    int e;
                    do
                    {
                        e = rng.Next(nExp);
                    }
                    while (!picked.Add(e));
                    ids[j] = e;
                    weights[j] = 1f / k;
                }
                if (gapUs > 0)
                {
                    long g0 = Stopwatch.GetTimestamp();
                    long deadline = g0 + (long)(gapUs * Stopwatch.Frequency / 1e6);
                    if (prefetch)
                    {
                        var ranges = new List<(nint P, long N)>();
                        foreach (int e in ids)
                        {
                            ExpertWeights ew = layers[l].Get(e);
                            ranges.Add(((nint)ew.Gate.Data, ew.Gate.ByteSize));
                            ranges.Add(((nint)ew.Up.Data, ew.Up.ByteSize));
                        }
                        foreach (int e in ids)
                        {
                            ExpertWeights ew = layers[l].Get(e);
                            ranges.Add(((nint)ew.Down.Data, ew.Down.ByteSize));
                        }
                        int next = 0;
                        const int chunk = 16384;
                        backend.Pool.Run((w, nw) =>
                        {
                            while (Stopwatch.GetTimestamp() < deadline)
                            {
                                int ci = Interlocked.Increment(ref next) - 1;
                                // map chunk index ci to (range, offset)
                                long target = (long)ci * chunk;
                                long acc = 0;
                                int r = 0;
                                for (; r < ranges.Count && acc + ranges[r].N <= target; r++)
                                {
                                    acc += ranges[r].N;
                                }
                                if (r == ranges.Count)
                                {
                                    break;
                                }
                                byte* p = (byte*)ranges[r].P + (target - acc);
                                long len = Math.Min(chunk, ranges[r].N - (target - acc));
                                for (long o = 0; o < len; o += 64)
                                {
                                    System.Runtime.Intrinsics.X86.Sse.Prefetch1(p + o);
                                }
                            }
                        });
                    }
                    while (Stopwatch.GetTimestamp() < deadline)
                    {
                        Thread.SpinWait(10);
                    }
                }
                long t0 = Stopwatch.GetTimestamp();
                plan.Build(ids, 1, k, nExp);
                compute.Run(x, plan, weights, layers[l], y);
                elapsed += Stopwatch.GetElapsedTime(t0).TotalSeconds;
            }
            if (it > 0)
            {
                times.Add(elapsed);
            }
        }
        times.Sort();
        double t = times[times.Count / 2];
        Console.WriteLine($"moe   threads {threads,2}: {t * 1000 / c.LayerCount:F3} ms/layer, {bytesPerToken / t / 1e9:F1} GB/s " +
            $"(best {times[0] * 1000 / c.LayerCount:F3} ms/layer), {bytesPerToken / 1e6 / c.LayerCount:F1} MB/layer");
    }

    /// <summary>The routed experts of prompt batches: every token picks its experts from a skewed distribution (weight
    /// 1 / (rank + 8) over a shuffled order per layer), so a batch has experts with a few and with many tokens.</summary>
    public static void Prefill(string path, int threads, int iters, int tokens, int layerCount)
    {
        using GgufFile f = GgufFile.Open(path);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var backend = new CpuBackend(c, threads);
        var compute = new CpuExpertCompute(backend);
        int nEmbd = c.EmbeddingLength, k = c.ExpertUsedCount, nExp = c.ExpertCount;
        layerCount = Math.Min(layerCount, c.LayerCount);
        var rng = new Random(1234);
        float* x = (float*)NativeBufferAlloc((long)tokens * nEmbd * 4);
        float* y = (float*)NativeBufferAlloc((long)tokens * nEmbd * 4);
        for (int i = 0; i < tokens * nEmbd; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        var layers = new MmapExpertWeights[layerCount];
        var ids = new int[layerCount][];
        float[] weights = new float[tokens * k];
        Array.Fill(weights, 1f / k);
        for (int l = 0; l < layerCount; l++)
        {
            layers[l] = new MmapExpertWeights(f, l, nEmbd, c.ExpertFeedForwardLength, nExp);
            int[] order = Enumerable.Range(0, nExp).ToArray();
            rng.Shuffle(order);
            ids[l] = new int[tokens * k];
            for (int t = 0; t < tokens; t++)
            {
                // Weighted sampling without replacement: the k smallest exponentials.
                int[] picked = Enumerable.Range(0, nExp).OrderBy(r => -Math.Log(1 - rng.NextDouble()) * (r + 8)).Take(k).ToArray();
                for (int j = 0; j < k; j++)
                {
                    ids[l][t * k + j] = order[picked[j]];
                }
            }
        }
        var plan = new MoePlan();
        var times = new List<double>();
        for (int it = 0; it < iters + 2; it++)
        {
            long t0 = Stopwatch.GetTimestamp();
            for (int l = 0; l < layerCount; l++)
            {
                plan.Build(ids[l], tokens, k, nExp);
                compute.Run(x, plan, weights, layers[l], y);
            }
            if (it > 1)
            {
                times.Add(Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
        }
        times.Sort();
        double m = times[times.Count / 2];
        Console.WriteLine($"prefill threads {threads,2} tokens {tokens,4}: {m * 1000 / layerCount:F2} ms/layer " +
            $"(best {times[0] * 1000 / layerCount:F2}, worst {times[^1] * 1000 / layerCount:F2}), " +
            $"{tokens / (m / layerCount * c.LayerCount):F1} tok/s of experts over {c.LayerCount} layers");
    }

    public static void Dots(int iters)
    {
        const int n = 2048, rows = 16, acts = 16;
        float* o4 = stackalloc float[4];
        foreach (GgmlType type in new[] { GgmlType.Q8_0, GgmlType.Q6_K, GgmlType.Q5_K, GgmlType.Q4_K, GgmlType.Q5_0, GgmlType.Q4_0 })
        {
            GgmlType vdt = ActivationQuant.VecDotType(type);
            long arb = ActivationQuant.RowBytes(vdt, n), wrb = GgmlTypeInfo.RowSize(type, n);
            byte* w = NativeBufferAlloc(wrb * rows), a = NativeBufferAlloc(arb * acts);
            float* x = (float*)NativeBufferAlloc(n * 4);
            var rng = new Random(1);
            for (long i = 0; i < wrb * rows; i++)
            {
                w[i] = (byte)rng.Next(1, 60); // no NaN or infinite scale in any layout
            }
            for (int t = 0; t < acts; t++)
            {
                for (int i = 0; i < n; i++)
                {
                    x[i] = (float)(rng.NextDouble() * 2 - 1);
                }
                ActivationQuant.QuantizeRow(vdt, x, a + t * arb, n);
            }
            float sum = 0;
            double Time(int step)
            {
                var times = new List<double>();
                for (int it = 0; it < iters + 3; it++)
                {
                    long t0 = Stopwatch.GetTimestamp();
                    for (int rep = 0; rep < 200; rep++)
                    {
                        for (int t = 0; t < acts; t += step)
                        {
                            for (int r = 0; r < rows; r++)
                            {
                                if (step == 1)
                                {
                                    sum += VecDot.Dot(type, w + r * wrb, a + t * arb, n);
                                }
                                else
                                {
                                    VecDotX4.Dot(type, w + r * wrb, a + t * arb, arb, n, o4);
                                    sum += o4[0];
                                }
                            }
                        }
                    }
                    times.Add(Stopwatch.GetElapsedTime(t0).TotalNanoseconds / (200 * rows * acts));
                }
                times.Sort();
                return times[times.Count / 2];
            }
            double one = Time(1), four = Time(4);
            Console.WriteLine($"dots  {type,-5} {n}: one row {one:F1} ns, four rows {four:F1} ns per dot ({one / four:F2}x) {(float.IsNaN(sum) ? "NaN" : "")}");
        }
    }

    public static void Dense(string path, int threads, int iters)
    {
        using GgufFile f = GgufFile.Open(path);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var pool = new CpuThreadPool(threads);
        using var mm = new CpuMatMul(pool);
        string[] names = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
        var ws = new List<WeightRef>();
        long bytes = 0;
        int maxCols = 0, maxRows = 0;
        for (int l = 0; l < c.LayerCount; l++)
        {
            foreach (string n in names)
            {
                GgufTensor t = f.GetTensor($"blk.{l}.{n}.weight");
                var w = new WeightRef(t.Name, t.Type, (int)t.Dims[0], (int)t.Dims[1], f.TensorData(t));
                ws.Add(w);
                bytes += w.ByteSize;
                maxCols = Math.Max(maxCols, w.Cols);
                maxRows = Math.Max(maxRows, w.Rows);
            }
        }
        var rng = new Random(1);
        float* x = (float*)NativeBufferAlloc(maxCols * 4);
        float* y = (float*)NativeBufferAlloc(maxRows * 4);
        for (int i = 0; i < maxCols; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        var times = new List<double>();
        for (int it = 0; it < iters + 1; it++)
        {
            long t0 = Stopwatch.GetTimestamp();
            foreach (WeightRef w in ws)
            {
                mm.Run(w, x, 1, y);
            }
            if (it > 0)
            {
                times.Add(Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
        }
        times.Sort();
        double tm = times[times.Count / 2];
        Console.WriteLine($"dense threads {threads,2}: {tm * 1000:F1} ms/token of layer matvecs, {bytes / tm / 1e9:F1} GB/s " +
            $"(best {times[0] * 1000:F1} ms), {bytes / 1e6:F0} MB");
    }

    /// <summary>Bytes per tensor kind and type (blk.N.&lt;kind&gt; summed over layers).</summary>
    public static void Types(string path)
    {
        using GgufFile f = GgufFile.Open(path);
        foreach (var g in f.Tensors.GroupBy(t => (Kind: t.Name.StartsWith("blk.") ? t.Name.Split('.')[2] : t.Name, t.Type))
                     .OrderBy(g => g.Key.Kind))
        {
            Console.WriteLine($"{g.Key.Kind,-24} {g.Key.Type,-6} {g.Count(),4} tensors {g.Sum(t => t.ByteSize) / 1e6,9:F1} MB  [{string.Join(",", g.First().Dims)}]");
        }
    }

    private static readonly List<NativeBuffer> Keep = [];

    private static byte* NativeBufferAlloc(long bytes)
    {
        var b = new NativeBuffer(bytes);
        Keep.Add(b);
        return b.Pointer;
    }
}
