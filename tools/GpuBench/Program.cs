using DirectLLM.Gguf;
using DirectLLM.Gpu;

// Kernel benchmark on real Qwen3-8B weight shapes: matvec GB/s per weight type
// ("cold": rotates over weight copies larger than the 128 MiB Infinity Cache)
// and prefill GEMM TFLOPS. Times whole regions of many back-to-back dispatches
// (no per-kernel profiling barriers). Usage:
//   dotnet run -c Release --project tools/GpuBench -- [matvec] [gemm] [--m 512] [--types Q4_K,Q6_K]
// DirectML vs own kernels (DmlBench): [dmlinfo] [dmllinear --ms 1,128,512 --models 0.6B,8B,30B-A3B --fp16io --all] [dmlint4]
//   [dmlmha --attn 512,0] [dmlrecord] [dmlsweep --rows 64,128,256 --keys 1024,1536,2048 --models 8B]
var skip = (Environment.GetEnvironmentVariable("BENCH_SKIP") ?? "").Split(',');
var sections = args.Where(a => !a.StartsWith("--")).ToHashSet();
int gemmM = 512;
int[] dmlMs = [1, 128, 512];
string[] dmlModels = ["0.6B", "8B", "30B-A3B"];
var attn = new List<(int N, int Pos0)>();
int[] sweepRows = [64, 128, 256];
int[] sweepKeys = Enumerable.Range(4, 29).Select(i => i * 256).ToArray();
GgmlType[] types = [GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0, GgmlType.F16];
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--m")
    {
        gemmM = int.Parse(args[++i]);
    }
    else if (args[i] == "--ms")
    {
        dmlMs = args[++i].Split(',').Select(int.Parse).ToArray();
    }
    else if (args[i] == "--models")
    {
        dmlModels = args[++i].Split(',');
    }
    else if (args[i] == "--attn")
    {
        // --attn n,pos0[;n,pos0...]
        foreach (string pair in args[++i].Split(';'))
        {
            int[] a = pair.Split(',').Select(int.Parse).ToArray();
            attn.Add((a[0], a[1]));
        }
    }
    else if (args[i] == "--rows")
    {
        sweepRows = args[++i].Split(',').Select(int.Parse).ToArray();
    }
    else if (args[i] == "--keys")
    {
        sweepKeys = args[++i].Split(',').Select(int.Parse).ToArray();
    }
    else if (args[i] == "--types")
    {
        types = args[++i].Split(',').Select(Enum.Parse<GgmlType>).ToArray();
    }
}
if (sections.Count == 0)
{
    sections = ["matvec", "gemm"];
}

using var gpu = new GpuDevice(new GpuDeviceOptions
{
    AdapterIndex = -1, EnableDirectML = sections.Any(s => s.StartsWith("dml")),
});
var kernels = new GpuKernels(gpu);
if (Environment.GetEnvironmentVariable("BENCH_MV") is string mv)
{
    int[] v = mv.Split(',').Select(int.Parse).ToArray();
    // BENCH_MV=tpr,nr,rpg[,tpr2,nr2,rpg2]: the second triple applies to Q6_K (expert down).
    kernels.MatVecShapeOverride = (t, nIn, nOut) =>
        t == GgmlType.Q6_K && v.Length > 3 ? (v[3], v[4], v[5]) : (v[0], v[1], v[2]);
}
if (Environment.GetEnvironmentVariable("BENCH_GEMM_TILE") is string gt)
{
    // BENCH_GEMM_TILE=bm,bn: fixed GEMM tile for every shape.
    int[] v = gt.Split(',').Select(int.Parse).ToArray();
    kernels.GemmTileOverride = (m, nOut, nIn) => (v[0], v[1]);
}
var rng = new Random(1);
Console.WriteLine($"# {gpu.AdapterName}");

// (n_in, n_out, what) of Qwen3-8B: q/o, k/v, gate/up, down, output head.
(int NIn, int NOut, string What)[] shapes =
[
    (4096, 4096, "q/o 4096x4096"),
    (4096, 1024, "k/v 1024x4096"),
    (4096, 12288, "gate/up 12288x4096"),
    (12288, 4096, "down 4096x12288"),
    (4096, 151936, "head 151936x4096"),
];

GpuBuffer RandomBuffer(ulong bytes, string name)
{
    var data = new byte[bytes + GpuKernels.WeightTailPadding];
    rng.NextBytes(data);
    // Keep fp16 fields finite-ish: clear the top exponent bit of every 16-bit word.
    for (int i = 1; i < data.Length; i += 2)
    {
        data[i] &= 0x3F;
    }
    GpuBuffer b = gpu.CreateBuffer((ulong)data.Length, GpuBufferKind.Device, name);
    gpu.Upload(b, data);
    return b;
}

float[] RandomFloats(int n)
{
    var f = new float[n];
    for (int i = 0; i < n; i++)
    {
        f[i] = (float)(rng.NextDouble() * 2 - 1);
    }
    return f;
}

double TimeRegion(Action record, int reps)
{
    var samples = new List<double>();
    for (int r = 0; r < reps; r++)
    {
        using (gpu.Time("bench"))
        {
            record();
        }
        IReadOnlyList<GpuTiming> t = gpu.ExecuteAndWait("bench");
        samples.Add(t.Single().Milliseconds);
    }
    samples.Sort();
    return samples[samples.Count / 2];
}

var dmlBench = new DmlBench(gpu, kernels, TimeRegion);
if (sections.Contains("dmlinfo"))
{
    dmlBench.Info();
}
if (sections.Contains("dmlint4"))
{
    dmlBench.Int4Layout();
}
if (sections.Contains("dmllinear"))
{
    dmlBench.Linear(dmlMs, dmlModels, args.Contains("--fp16io"), args.Contains("--all"));
}
if (sections.Contains("dmlmha"))
{
    foreach ((int n, int pos0) in attn.Count > 0 ? attn : [(512, 0)])
    {
        dmlBench.Attention(n, pos0, dmlModels);
    }
}
if (sections.Contains("dmlsweep"))
{
    dmlBench.AttentionSweep(sweepRows, sweepKeys, dmlModels);
}
if (sections.Contains("dmlrecord"))
{
    dmlBench.RecordCost();
}

if (sections.Contains("sync"))
{
    // Round trip of one tiny dispatch: record, submit, spin until the fence completes.
    using GpuBuffer a = gpu.CreateBuffer(1024, GpuBufferKind.Device, "a");
    using GpuBuffer b = gpu.CreateBuffer(1024, GpuBufferKind.Device, "b");
    for (int pass = 0; pass < 2; pass++)
    {
        const int n = 2000;
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        long submitTicks = 0;
        for (int i = 0; i < n; i++)
        {
            kernels.SiluMul(a, b, 256);
            long s0 = System.Diagnostics.Stopwatch.GetTimestamp();
            ulong f = gpu.Submit("sync");
            submitTicks += System.Diagnostics.Stopwatch.GetTimestamp() - s0;
            while (!gpu.IsComplete(f))
            {
                Thread.SpinWait(20);
            }
        }
        double us = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMicroseconds / n;
        Console.WriteLine($"sync round trip: {us:F1} µs (Submit call {submitTicks * 1e6 / System.Diagnostics.Stopwatch.Frequency / n:F1} µs)");
    }
    // Pre-submitted work gated by a GPU-side wait on a fence the CPU signals.
    var queue = (Vortice.Direct3D12.ID3D12CommandQueue)typeof(GpuDevice)
        .GetField("_queue", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(gpu)!;
    using Vortice.Direct3D12.ID3D12Fence gate = queue.GetDevice<Vortice.Direct3D12.ID3D12Device>().CreateFence(0);
    for (int pass = 0; pass < 2; pass++)
    {
        const int n = 2000;
        ulong baseV = gate.CompletedValue;
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        queue.Wait(gate, baseV + 1);
        kernels.SiluMul(a, b, 256);
        ulong prev = gpu.Submit("gated");
        gate.Signal(baseV + 1);
        for (int i = 1; i < n; i++)
        {
            queue.Wait(gate, baseV + 1 + (ulong)i);
            kernels.SiluMul(a, b, 256);
            ulong f = gpu.Submit("gated");
            while (!gpu.IsComplete(prev))
            {
                Thread.SpinWait(20);
            }
            gate.Signal(baseV + 1 + (ulong)i);
            prev = f;
        }
        while (!gpu.IsComplete(prev))
        {
            Thread.SpinWait(20);
        }
        double us = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMicroseconds / n;
        Console.WriteLine($"gated round trip: {us:F1} µs");
    }
}

if (sections.Contains("expert"))
{
    // Routed-expert matvecs of Qwen3-30B-A3B decode (8 pairs, n_embd 2048, expert ff 768): gate+up Q4_K
    // [1536 x 2048] and down Q6_K [2048 x 768] from a 2 GiB slot page (cold).
    const int nEmbd = 2048, nff = 768, k = 8;
    ulong gu = GpuKernels.WeightBytes(GgmlType.Q4_K, nEmbd, 2 * nff);
    ulong down = GpuKernels.WeightBytes(GgmlType.Q6_K, nff, nEmbd);
    ulong stride = (gu + down + GpuKernels.WeightTailPadding + 255) & ~255UL;
    int slots = (int)((2UL << 30) / stride);
    using GpuBuffer page = RandomBuffer(stride * (ulong)slots, "page");
    ExpertPages pages = ExpertPages.Single(page, stride);
    using GpuBuffer x = gpu.CreateBuffer(nEmbd * 4, GpuBufferKind.Device, "x");
    using GpuBuffer act = gpu.CreateBuffer((ulong)k * nff * 4, GpuBufferKind.Device, "act");
    using GpuBuffer gate = gpu.CreateBuffer((ulong)k * nff * 8, GpuBufferKind.Device, "gu");
    using GpuBuffer y = gpu.CreateBuffer((ulong)k * nEmbd * 4, GpuBufferKind.Device, "y");
    gpu.Upload(x, RandomFloats(nEmbd).AsSpan());
    gpu.Upload(act, RandomFloats(k * nff).AsSpan());
    const int iters = 100;
    var tables = new GpuBuffer[iters];
    for (int i = 0; i < iters; i++)
    {
        var t = new uint[k];
        for (int j = 0; j < k; j++)
        {
            t[j] = (uint)rng.Next(slots);
        }
        tables[i] = gpu.CreateBuffer(k * 4, GpuBufferKind.Device, $"t{i}");
        gpu.Upload(tables[i], t.AsSpan());
    }
    foreach ((string what, bool isDown) in new[] { ("gate+up Q4_K 1536x2048", false), ("down Q6_K 2048x768", true) })
    {
        void Record()
        {
            for (int i = 0; i < iters; i++)
            {
                if (isDown)
                {
                    kernels.MatVecExpert(GgmlType.Q6_K, pages, gu, nff, nEmbd, act, 1, tables[i], k, y);
                }
                else
                {
                    kernels.MatVecExpert(GgmlType.Q4_K, pages, 0, nEmbd, 2 * nff, x, k, tables[i], k, gate);
                }
            }
        }
        TimeRegion(Record, 1);
        double us = TimeRegion(Record, 5) * 1000 / iters;
        ulong bytes = (ulong)k * (isDown ? down : gu);
        Console.WriteLine($"expert {what} x{k}: {us:F1} µs, {bytes / (us * 1e3):F0} GB/s");
    }
    foreach (GpuBuffer t in tables)
    {
        t.Dispose();
    }
}

if (sections.Contains("matvec"))
{
    Console.WriteLine();
    Console.WriteLine("| type | shape | MiB | copies | µs/matvec | GB/s cold |");
    Console.WriteLine("|---|---|---|---|---|---|");
    foreach (GgmlType type in types)
    {
        foreach ((int nIn, int nOut, string what) in shapes)
        {
            ulong bytes = GpuKernels.WeightBytes(type, nIn, nOut);
            if (bytes > (900UL << 20))
            {
                continue;
            }
            int copies = (int)Math.Clamp((512UL << 20) / bytes + 1, 2, 64);
            var ws = new GpuBuffer[copies];
            for (int c = 0; c < copies; c++)
            {
                ws[c] = RandomBuffer(bytes, $"w{c}");
            }
            using GpuBuffer x = gpu.CreateBuffer((ulong)nIn * 4, GpuBufferKind.Device, "x");
            using GpuBuffer y = gpu.CreateBuffer((ulong)nOut * 4, GpuBufferKind.Device, "y");
            gpu.Upload(x, RandomFloats(nIn).AsSpan());
            // ~2 GB of weights per region (a few ms), at least two passes over the copies.
            int iters = (int)Math.Max(2L * copies, (2L << 30) / (long)bytes);
            iters = Math.Min(iters, 2000);
            void Record()
            {
                for (int i = 0; i < iters; i++)
                {
                    kernels.MatVec(type, ws[i % copies], nIn, nOut, x, y);
                }
            }
            TimeRegion(Record, 1); // warm up (compile)
            double ms = TimeRegion(Record, 5);
            double us = ms * 1000 / iters;
            Console.WriteLine($"| {type} | {what} | {bytes / 1048576.0:F1} | {copies} | {us:F1} | {bytes / (us * 1e3):F0} |");
            foreach (GpuBuffer w in ws)
            {
                w.Dispose();
            }
            gpu.Flush();
        }
    }
}

if (sections.Contains("gemm"))
{
    Console.WriteLine();
    Console.WriteLine($"| type | shape | M | ms | TFLOPS |");
    Console.WriteLine("|---|---|---|---|---|");
    foreach (GgmlType type in types)
    {
        foreach ((int nIn, int nOut, string what) in shapes[..4])
        {
            ulong bytes = GpuKernels.WeightBytes(type, nIn, nOut);
            using GpuBuffer w = RandomBuffer(bytes, "w");
            using GpuBuffer x = gpu.CreateBuffer((ulong)gemmM * (ulong)nIn * 4, GpuBufferKind.Device, "x");
            using GpuBuffer y = gpu.CreateBuffer((ulong)gemmM * (ulong)nOut * 4, GpuBufferKind.Device, "y");
            gpu.Upload(x, RandomFloats(gemmM * nIn).AsSpan());
            const int iters = 4;
            void Record()
            {
                for (int i = 0; i < iters; i++)
                {
                    kernels.Gemm(type, w, nIn, nOut, x, gemmM, y);
                }
            }
            TimeRegion(Record, 1);
            double ms = TimeRegion(Record, 5) / iters;
            Console.WriteLine($"| {type} | {what} | {gemmM} | {ms:F3} | {2.0 * gemmM * nIn * nOut / (ms * 1e9):F2} |");
            gpu.Flush();
        }
    }
}

if (sections.Contains("record"))
{
    // CPU cost of recording one Qwen3-8B decode token (36 layers, same dispatch sequence as the GPU blocks; the
    // weights are reused, so the GPU time is not representative).
    const int nEmbd = 4096, nFf = 12288, qDim = 4096, kvDim = 1024, hd = 128, layers = 36;
    GpuBuffer W(GgmlType t, int nIn, int nOut) => RandomBuffer(GpuKernels.WeightBytes(t, nIn, nOut), "w");
    using GpuBuffer wq = W(GgmlType.Q4_K, nEmbd, qDim), wk = W(GgmlType.Q4_K, nEmbd, kvDim),
        wv = W(GgmlType.Q6_K, nEmbd, kvDim), wo = W(GgmlType.Q4_K, qDim, nEmbd), wg = W(GgmlType.Q4_K, nEmbd, nFf),
        wu = W(GgmlType.Q4_K, nEmbd, nFf), wd = W(GgmlType.Q6_K, nFf, nEmbd);
    GpuBuffer F(int n, string name) => gpu.CreateBuffer((ulong)n * 4, GpuBufferKind.Device, name);
    using GpuBuffer hidden = F(nEmbd, "h"), norm = F(nEmbd, "n"), nw = F(nEmbd, "nw"), q = F(qDim, "q"),
        k = F(kvDim, "k"), v = F(kvDim, "v"), att = F(qDim, "att"), g = F(nFf, "g"), u = F(nFf, "u"),
        qkn = F(2 * hd, "qkn"), rope = F(4096 * hd, "rope"), kc = F(4096 * kvDim / 2, "kc"),
        vc = F(4096 * kvDim / 2, "vc"), part = F((int)(GpuKernels.AttentionPartialBytes(65536, hd) / 4), "part");
    gpu.Upload(nw, RandomFloats(nEmbd).AsSpan());
    gpu.Upload(hidden, RandomFloats(nEmbd).AsSpan());
    gpu.Upload(qkn, RandomFloats(2 * hd).AsSpan());
    void Layer(int pos) => DecodeLayer(wq, wk, wv, wo, wg, wu, wd, GgmlType.Q6_K, pos);
    void DecodeLayer(GpuBuffer wq, GpuBuffer wk, GpuBuffer wv, GpuBuffer wo, GpuBuffer wg, GpuBuffer wu, GpuBuffer wd,
        GgmlType vdType, int pos)
    {
        if (!skip.Contains("rms")) kernels.RmsNorm(hidden, nw, norm, 1, nEmbd, 1e-6f);
        kernels.MatVec(GgmlType.Q4_K, wq, nEmbd, qDim, norm, q);
        kernels.MatVec(GgmlType.Q4_K, wk, nEmbd, kvDim, norm, k);
        kernels.MatVec(vdType, wv, nEmbd, kvDim, norm, v);
        if (!skip.Contains("qk")) kernels.QkNormRope(q, k, v, qkn, rope, kc, vc, 1, pos, 32, 8, hd, 1e-6f, true);
        if (!skip.Contains("attn")) kernels.Attention(q, kc, vc, att, part, 65536, 1, pos, 32, 8, hd);
        kernels.MatVec(GgmlType.Q4_K, wo, qDim, nEmbd, att, hidden, accumulate: true);
        if (!skip.Contains("rms")) kernels.RmsNorm(hidden, nw, norm, 1, nEmbd, 1e-6f);
        kernels.MatVec(GgmlType.Q4_K, wg, nEmbd, nFf, norm, g);
        kernels.MatVec(GgmlType.Q4_K, wu, nEmbd, nFf, norm, u);
        if (!skip.Contains("silu")) kernels.SiluMul(g, u, nFf);
        kernels.MatVec(vdType, wd, nFf, nEmbd, g, hidden, accumulate: true);
    }
    if (sections.Contains("decode"))
    {
        // GPU time of one cold 8B decode token: 36 layers of distinct weights (Q4_K_M mix: v/down Q6_K in every
        // other layer) plus the Q6_K head, as one timed submission.
        var lw = new List<GpuBuffer[]>();
        for (int l = 0; l < layers; l++)
        {
            GgmlType vd = l % 2 == 0 ? GgmlType.Q6_K : GgmlType.Q4_K;
            lw.Add([W(GgmlType.Q4_K, nEmbd, qDim), W(GgmlType.Q4_K, nEmbd, kvDim), W(vd, nEmbd, kvDim),
                W(GgmlType.Q4_K, qDim, nEmbd), W(GgmlType.Q4_K, nEmbd, nFf), W(GgmlType.Q4_K, nEmbd, nFf),
                W(vd, nFf, nEmbd)]);
        }
        using GpuBuffer head = W(GgmlType.Q6_K, nEmbd, 151936);
        using GpuBuffer logits = F(151936, "logits");
        void Run()
        {
            for (int l = 0; l < layers; l++)
            {
                GpuBuffer[] x = lw[l];
                DecodeLayer(x[0], x[1], x[2], x[3], x[4], x[5], x[6], l % 2 == 0 ? GgmlType.Q6_K : GgmlType.Q4_K, 300);
            }
            kernels.RmsNorm(hidden, nw, norm, 1, nEmbd, 1e-6f);
            kernels.MatVec(GgmlType.Q6_K, head, nEmbd, 151936, norm, logits);
        }
        TimeRegion(Run, 1);
        double ms = TimeRegion(Run, 7);
        Console.WriteLine($"decode: {ms:F2} ms GPU per token ({1000 / ms:F1} tok/s upper bound)");
        foreach (GpuBuffer[] x in lw)
        {
            foreach (GpuBuffer b in x)
            {
                b.Dispose();
            }
        }
    }
    void Token(int pos)
    {
        for (int l = 0; l < layers; l++)
        {
            Layer(pos);
            if (l % 4 == 3)
            {
                gpu.Submit("layers");
            }
        }
        gpu.Flush();
    }
    Token(100);
    long alloc0 = GC.GetAllocatedBytesForCurrentThread();
    const int tokens = 50;
    var total = System.Diagnostics.Stopwatch.StartNew();
    for (int t = 0; t < tokens; t++)
    {
        Token(100 + t);
    }
    total.Stop();
    long alloc = GC.GetAllocatedBytesForCurrentThread() - alloc0;
    // Record-only cost: the same sequence without submitting.
    var recordTimes = new List<double>();
    for (int rep = 0; rep < 5; rep++)
    {
        long r0 = System.Diagnostics.Stopwatch.GetTimestamp();
        for (int l = 0; l < layers; l++)
        {
            Layer(100);
        }
        recordTimes.Add(System.Diagnostics.Stopwatch.GetElapsedTime(r0).TotalMilliseconds);
        gpu.Flush();
    }
    recordTimes.Sort();
    double recordMs = recordTimes[2];
    Console.WriteLine();
    Console.WriteLine($"record: {recordMs:F3} ms CPU per token ({recordMs * 1000 / (layers * 13):F2} µs per dispatch), " +
                      $"{alloc / tokens} bytes allocated per token, {total.Elapsed.TotalMilliseconds / tokens:F2} ms per token incl. GPU");
}
