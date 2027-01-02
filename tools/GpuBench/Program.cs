using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

// Kernel benchmark on real Qwen3-8B weight shapes: matvec GB/s per weight type
// ("cold": rotates over weight copies larger than the 128 MiB Infinity Cache)
// and prefill GEMM TFLOPS. Times whole regions of many back-to-back dispatches
// (no per-kernel profiling barriers). Usage:
//   dotnet run -c Release --project tools/GpuBench -- [matvec] [gemm] [--m 512] [--types Q4_K,Q6_K]
// DirectML vs own kernels (DmlBench): [dmlinfo] [dmllinear --ms 1,128,512 --models 0.6B,8B,30B-A3B --fp16io --all] [dmlint4]
//   [dmlmha --attn 512,0] [dmlrecord] [dmlsweep --rows 64,128,256 --keys 1024,1536,2048 --models 8B]
// GEMM tile / split-K sweep on Qwen3 0.6B/8B/30B-A3B shapes: [gemmtune --ms 16,64,128,512,2048 --models 8B --types Q4_K]
//   (--quick: only the built-in choice and the old fixed tiles; BENCH_GEMM_PARAMS=groupsPerCu,minSplit)
// Decode attention, per query head (attn.hlsl) vs per GQA group (attn_group.hlsl), over cold KV:
//   [attndecode --keys 1024,8192,32768 --models 8B,30B-A3B]
// Decode attention over q8 KV rows, grouped and per head, against the fp16 grouped kernel, dense and sparse; and what q8's
// dispatches around the attention cost a token and layer (kvpack):
//   [attnq8 --keys 1024,16384,65536 --models 8B,30B-A3B,35B-A3B] [kvpack --models 8B,30B-A3B,35B-A3B]
// Causal prefill attention, the grouped or per-head kernel against every candidate tile shape of attn_tile.hlsl, at
// pos0 = keys - rows (the last batch of a prompt of `keys` tokens):
//   [attntile --rows 512 --keys 2048,8192,32768 --models 0.6B,8B,30B-A3B,9B,35B-A3B,1B], the same over q8 KV rows, the
//   rotations included: [attntileq8] (BENCH_TILE=default: only the shape the engine picks)
// Grouped routed-expert GEMMs (Qwen4-35B-A3B's experts), the cost of a row by tile shape, tiles full:
//   [expertgemm --types Q4_K,Q6_K,Q8_0]
// D3D12 predication for MoE decode without a route wait, on a device of its own (options: PredicationBench.cs):
//   [predication --only skip,boundary,poll,chain --quick --json PATH]
// Expert pages in VRAM that the CPU writes directly, on devices of its own (options: GpuUploadBench.cs):
//   [gpu-upload --file MODEL.gguf --debug-layer --quick --only create,use --json PATH]
// The readback copies of a MoE decode layer against fewer or none, on devices of its own (options: ReadbackBench.cs):
//   [readback --only forms,read,tail,chain --models qwen3,qwen4 --debug-layer --quick --json PATH]
// Expert copies straight from system memory, through a heap over it, on devices of its own (options: ExistingHeapBench.cs):
//   [existing-heap --file MODEL.gguf --debug-layer --quick --only forms,memory --dry-run --json PATH]
// Disk to VRAM: today's paths, unbuffered reads into staging, DirectStorage (options: DiskUploadBench.cs):
//   [disk-upload --file MODEL.gguf --scratch DIR --debug-layer --quick --dry-run --self-test --json PATH]
// Where a dense matvec's time goes, and rows with few live registers for GPUs with small register files (MatVecBench.cs):
//   [mvslice --types Q4_K,Q6_K,Q8_0 --rounds 3 --only TEXT]
// The fp32 GEMM tiles against one without groupshared memory, for GPUs with 16 lanes a wave (GemmWaveBench.cs):
//   [gemmwave --types Q4_K,Q8_0 --ms 16,256 --rounds 3]
// [gemmcheck]: GEMM tiles agree on an 8B shape, and timestamp regions match wall-clock time.
// Random 4 and 8 KiB blocks from VRAM and host memory, what a cold KV tier would read (options: ScatterBench.cs):
//   [scatter --gib 2 --rounds 15]
if (args.Contains("scatter"))
{
    Environment.ExitCode = ScatterBench.Run(args);
    return;
}
if (args.Contains("predication"))
{
    Environment.ExitCode = PredicationBench.Run(args);
    return;
}
if (args.Contains("gpu-upload"))
{
    Environment.ExitCode = GpuUploadBench.Run(args);
    return;
}
if (args.Contains("readback"))
{
    Environment.ExitCode = ReadbackBench.Run(args);
    return;
}
if (args.Contains("existing-heap"))
{
    Environment.ExitCode = ExistingHeapBench.Run(args);
    return;
}
if (args.Contains("disk-upload"))
{
    Environment.ExitCode = DiskUploadBench.Run(args);
    return;
}
if (args.Contains("gemmwave"))
{
    Environment.ExitCode = GemmWaveBench.Run(args);
    return;
}
if (args.Contains("mvslice"))
{
    Environment.ExitCode = MatVecBench.Run(args);
    return;
}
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
    ShaderSourceDirectory = Path.Combine(AppContext.BaseDirectory, "Shaders"),
});
// The int8 GEMMs' quantized activations below (BENCH_INT8=0: the fp32 dequant GEMMs).
KernelPaths defaults = KernelPaths.Defaults(gpu.Caps);
var kernels = new GpuKernels(gpu, Environment.GetEnvironmentVariable("BENCH_INT8") == "0"
    ? defaults with { Int8Classes = Int8GemmClass.None }
    : defaults);
if (Environment.GetEnvironmentVariable("BENCH_MV") is string mv)
{
    int[] v = mv.Split(',').Select(int.Parse).ToArray();
    // BENCH_MV=tpr,nr,rpg[,tpr2,nr2,rpg2]: the second triple applies to Q6_K (expert down).
    kernels.MatVecShapeOverride = (t, nIn, nOut) =>
        t == GgmlType.Q6_K && v.Length > 3 ? (v[3], v[4], v[5]) : (v[0], v[1], v[2]);
}
if (Environment.GetEnvironmentVariable("BENCH_GEMM_TILE") is string gt)
{
    // BENCH_GEMM_TILE=bm,bn[,splitk]: fixed GEMM tile for every shape.
    int[] v = gt.Split(',').Select(int.Parse).ToArray();
    kernels.GemmTileOverride = (m, nOut, nIn) => new GemmTile(v[0], v[1], v.Length > 2 ? v[2] : 1);
}
// Split-K scratch: the attention partials the backend lends (their minimum size, 34 MiB at head_dim 128).
using GpuBuffer gemmScratch = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(65536, 128), GpuBufferKind.Device,
    "gemm-scratch");
kernels.GemmScratch = gemmScratch;
using GpuBuffer quantScratch = gpu.CreateBuffer(GpuKernels.QuantizedActivationBytes(Math.Max(gemmM, 2048), 12288),
    GpuBufferKind.Device, "gemm-q8");
kernels.QuantScratch = quantScratch;
var rng = new Random(1);
Console.WriteLine($"# {gpu.AdapterName}, shader model {gpu.ShaderModel}, int8 GEMMs {(kernels.Int8Gemm ? "on" : "off")}");

// (n_in, n_out, what) of Qwen3-8B: q/o, k/v, gate/up, down, output head.
(int NIn, int NOut, string What)[] shapes =
[
    (4096, 4096, "q/o 4096x4096"),
    (4096, 1024, "k/v 1024x4096"),
    (4096, 12288, "gate/up 12288x4096"),
    (12288, 4096, "down 4096x12288"),
    (4096, 151936, "head 151936x4096"),
];
if (Environment.GetEnvironmentVariable("BENCH_SHAPES") is string bs)
{
    // BENCH_SHAPES=n_in:n_out,... (e.g. Qwen4's mixer 8192:260,256:8192) instead of Qwen3-8B's.
    shapes = bs.Split(',').Select(s => s.Split(':')).Select(p =>
        (int.Parse(p[0]), int.Parse(p[1]), $"{p[1]}x{p[0]}")).ToArray();
}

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

if (sections.Contains("attndecode"))
{
    AttentionDecode(args.Contains("--keys") ? sweepKeys : [1024, 2048, 4096, 8192, 16384, 32768, 65536],
        args.Contains("--models") ? dmlModels : ["0.6B", "8B", "30B-A3B", "35B-A3B"]);
}

foreach (string section in new[] { "attntile", "attntileq8" }.Where(sections.Contains))
{
    AttentionTile(section == "attntileq8" ? KvFormats.Q8Head : KvFormats.F16, args.Contains("--rows") ? sweepRows : [512], args.Contains("--keys") ? sweepKeys : [2048, 8192, 32768],
        args.Contains("--models") ? dmlModels : ["0.6B", "8B", "30B-A3B", "9B", "35B-A3B"]);
}

if (sections.Contains("attnq8"))
{
    AttentionQ8(args.Contains("--keys") ? sweepKeys : [1024, 2048, 4096, 8192, 16384, 32768, 65536],
        args.Contains("--models") ? dmlModels : ["8B", "30B-A3B", "35B-A3B"]);
}

if (sections.Contains("kvpack"))
{
    KvPackCost(args.Contains("--models") ? dmlModels : ["8B", "30B-A3B", "35B-A3B"]);
}

// What q8 rows add to a decoded token per layer outside the attention kernel: the prologue with its two packs against the
// fp16 one, and the two rotations, as the attention over one 32-key tile with and without them (q8 rows, rotated or not).
void KvPackCost(string[] models)
{
    var shapes = new Dictionary<string, (int Heads, int Kv, int Hd)>
    {
        ["0.6B"] = (16, 8, 128), ["8B"] = (32, 8, 128), ["30B-A3B"] = (32, 4, 128), ["Muse"] = (32, 2, 128), ["35B-A3B"] = (16, 2, 256),
    };
    const int layers = 64, slots = 32;
    KvFormats q8 = KvFormats.Q8Head, plain = new(KvFormat.Q8Head(0), KvFormat.Q8Head(0));
    KernelPaths grouped = kernels.Paths with { TiledAttention = TiledAttentionMode.Off };
    Console.WriteLine("model     prologue f16 us   q8 us   rotations us   added us/layer");
    foreach (string model in models)
    {
        (int nHead, int nKv, int hd) = shapes[model];
        int qDim = nHead * hd, kvDim = nKv * hd;
        using GpuBuffer q = RandomBuffer((ulong)qDim * 4, "q"), o = RandomBuffer((ulong)qDim * 4, "o");
        using GpuBuffer k = gpu.CreateBuffer((ulong)kvDim * 4, GpuBufferKind.Device, "k"), v = gpu.CreateBuffer((ulong)kvDim * 4, GpuBufferKind.Device, "v");
        using GpuBuffer norms = gpu.CreateBuffer((ulong)hd * 8, GpuBufferKind.Device, "norms"), rope = gpu.CreateBuffer((ulong)(slots * hd * 4), GpuBufferKind.Device, "rope");
        using GpuBuffer kc = gpu.CreateBuffer((ulong)(slots * kvDim * 2), GpuBufferKind.Device, "kc"), vc = gpu.CreateBuffer((ulong)(slots * kvDim * 2), GpuBufferKind.Device, "vc");
        using GpuBuffer pack = gpu.CreateBuffer((ulong)kvDim * 4, GpuBufferKind.Device, "pack");
        using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(1024, hd), GpuBufferKind.Device, "part");
        gpu.Upload(q, RandomFloats(qDim).AsSpan());
        gpu.Upload(k, RandomFloats(kvDim).AsSpan());
        gpu.Upload(v, RandomFloats(kvDim).AsSpan());
        gpu.Upload(norms, Enumerable.Repeat(1f, 2 * hd).ToArray().AsSpan());
        gpu.Upload(rope, RandomFloats(slots * hd).AsSpan());
        gpu.Upload(kc, new byte[slots * kvDim * 2]);
        gpu.Upload(vc, new byte[slots * kvDim * 2]);
        double Time(KvFormats kv, bool prologue)
        {
            GpuKernels g = kernels.With(grouped.WithKv(kv));
            g.KvPackScratch = pack;
            void Run()
            {
                for (int l = 0; l < layers; l++)
                {
                    if (prologue)
                    {
                        g.QkNormRope(q, k, v, norms, rope, kc, vc, 1, slots - 1, nHead, nKv, hd, 1e-6f);
                    }
                    else
                    {
                        g.Attention(q, kc, vc, o, part, 1024, 1, slots - 1, nHead, nKv, hd);
                    }
                }
            }
            TimeRegion(Run, 1);
            return TimeRegion(Run, 21) / layers * 1e3;
        }
        double a = double.MaxValue, b = a, with = a, without = a;
        for (int rep = 0; rep < 3; rep++)
        {
            (a, b) = (Math.Min(a, Time(KvFormats.F16, true)), Math.Min(b, Time(q8, true)));
            (with, without) = (Math.Min(with, Time(q8, false)), Math.Min(without, Time(plain, false)));
        }
        Console.WriteLine($"{model,-9} {a,15:F2} {b,7:F2} {with - without,14:F2} {b - a + with - without,16:F2}");
    }
}

// Decode attention of one token over an fp16 and a q8 cache (KvFormats.Q8Head) holding the same values (the fp16 rows
// are what the q8 rows give back): time per layer over several layers' KV (cold, over 512 MiB per type), the rotations of
// the query and the output included, the KV bytes read per second, and the largest output difference. The q8 cache also
// through the per-head kernel. Dense: every key; sparse (35B-A3B, Qwen4 QSA): `keys` cells selected at random from a
// 128K cache.
unsafe void AttentionQ8(int[] keyCounts, string[] models)
{
    var shapes = new Dictionary<string, (int Heads, int Kv, int Hd, bool Sparse)>
    {
        ["8B"] = (32, 8, 128, false), ["30B-A3B"] = (32, 4, 128, false), ["Muse"] = (32, 2, 128, false), ["9B"] = (16, 4, 256, false),
        ["35B-A3B"] = (16, 2, 256, false), ["Qwen4-QSA"] = (16, 2, 256, true),
    };
    KvFormats q8 = KvFormats.Q8Head;
    KernelPaths grouped = kernels.Paths with { TiledAttention = TiledAttentionMode.Off };
    GpuKernels f16Kernels = kernels.With(grouped), q8Kernels = kernels.With(grouped.WithKv(q8));
    GpuKernels perHead = kernels.With((grouped with { TiledAttention = TiledAttentionMode.PerHead }).WithKv(q8));
    perHead.SparseGroupAttention = false;
    Console.WriteLine("model      keys  f16 ms   q8 ms  speedup  q8 per-head ms  f16 GB/s  q8 GB/s  max |diff|");
    foreach (string model in models.Concat(models.Contains("35B-A3B") ? ["Qwen4-QSA"] : []))
    {
        (int nHead, int nKv, int hd, bool sparse) = shapes[model];
        int qDim = nHead * hd, kvDim = nKv * hd, q8Row = nKv * q8.K.HeadBytes(hd);
        foreach (int keys in keyCounts.Where(k => !sparse || k <= 4096))
        {
            int slots = sparse ? 131072 : keys;
            ulong f16Bytes = (ulong)slots * (ulong)kvDim * 2;
            int layers = (int)Math.Clamp((512UL << 20) / (2 * (sparse ? (ulong)keys * (ulong)kvDim * 2 : f16Bytes)), 1, 16);
            layers = Math.Min(layers, (int)Math.Max(1, (3UL << 30) / (2 * f16Bytes)));
            (byte[] F16, byte[] Q8) MakeRows(KvFormat format)
            {
                var f16 = new byte[f16Bytes];
                var packed = new byte[(long)slots * q8Row];
                float* x = stackalloc float[hd];
                fixed (byte* pf = f16, pq = packed)
                {
                    for (long head = 0; head < (long)slots * nKv; head++)
                    {
                        for (int d = 0; d < hd; d++)
                        {
                            x[d] = (float)((rng.NextDouble() + rng.NextDouble() + rng.NextDouble() - 1.5) * 2); // roughly normal
                        }
                        byte* at = pq + head * format.HeadBytes(hd);
                        KvRows.PackScalar(x, at, hd, format);
                        KvRows.UnpackScalar(at, x, hd, format);
                        for (int d = 0; d < hd; d++)
                        {
                            ((Half*)pf)[head * hd + d] = (Half)x[d];
                        }
                    }
                }
                return (f16, packed);
            }
            GpuBuffer Upload(byte[] data, string name)
            {
                GpuBuffer b = gpu.CreateBuffer((ulong)data.Length + 16, GpuBufferKind.Device, name);
                gpu.Upload(b, data);
                return b;
            }
            (byte[] kf, byte[] kq) = MakeRows(q8.K);
            (byte[] vf, byte[] vq) = MakeRows(q8.V);
            var f16Cache = new List<(GpuBuffer K, GpuBuffer V)>();
            var q8Cache = new List<(GpuBuffer K, GpuBuffer V)>();
            for (int l = 0; l < layers; l++)
            {
                f16Cache.Add((Upload(kf, "kc"), Upload(vf, "vc")));
                q8Cache.Add((Upload(kq, "kq"), Upload(vq, "vq")));
            }
            float[] query = [.. RandomFloats(qDim).Select(x => x * 0.3f)];
            using GpuBuffer q = gpu.CreateBuffer((ulong)qDim * 4, GpuBufferKind.Device, "q");
            using GpuBuffer o = gpu.CreateBuffer((ulong)qDim * 4, GpuBufferKind.Device, "o");
            using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(65536, hd), GpuBufferKind.Device, "part");
            int selStride = sparse ? keys : 1;
            uint[] sel = sparse ? [.. Enumerable.Range(0, slots).OrderBy(_ => rng.Next()).Take(keys).Order().Select(x => (uint)x)] : [0];
            using GpuBuffer selBuf = gpu.CreateBuffer((ulong)selStride * 4, GpuBufferKind.Device, "sel");
            using GpuBuffer cntBuf = gpu.CreateBuffer(4, GpuBufferKind.Device, "cnt");
            gpu.Upload(selBuf, sel.AsSpan());
            gpu.Upload(cntBuf, new uint[] { (uint)keys }.AsSpan());
            void Attend(GpuKernels k, (GpuBuffer K, GpuBuffer V) kv)
            {
                if (sparse)
                {
                    k.SparseAttention(q, kv.K, kv.V, selBuf, cntBuf, selStride, o, part, 65536, 1, nHead, nKv, hd, slots);
                }
                else
                {
                    k.Attention(q, kv.K, kv.V, o, part, 65536, 1, keys - 1, nHead, nKv, hd);
                }
            }
            double Time(GpuKernels k, List<(GpuBuffer K, GpuBuffer V)> cache)
            {
                void Run() => cache.ForEach(kv => Attend(k, kv)); // the query is rotated back and forth in place
                TimeRegion(Run, 1);
                return TimeRegion(Run, 9) / layers;
            }
            float[] Output(GpuKernels k, (GpuBuffer K, GpuBuffer V) kv)
            {
                gpu.Upload(q, query.AsSpan());
                Attend(k, kv);
                gpu.ExecuteAndWait("output");
                return gpu.Readback<float>(o, qDim);
            }
            double diff = Output(f16Kernels, f16Cache[0]).Zip(Output(q8Kernels, q8Cache[0]), (x, y) => Math.Abs((double)x - y)).Max();
            // Alternate the kernels three times and keep each one's best median.
            double a = double.MaxValue, b = double.MaxValue, h = double.MaxValue;
            for (int rep = 0; rep < 3; rep++)
            {
                a = Math.Min(a, Time(f16Kernels, f16Cache));
                b = Math.Min(b, Time(q8Kernels, q8Cache));
                h = Math.Min(h, Time(perHead, q8Cache));
            }
            double readF16 = (double)keys * kvDim * 2 * 2, readQ8 = (double)keys * 2 * q8Row;
            Console.WriteLine($"{model,-9} {keys,6} {a,7:F3} {b,7:F3} {a / b,7:F2}x {h,15:F3} " +
                              $"{readF16 / (a * 1e-3) / 1e9,9:F0} {readQ8 / (b * 1e-3) / 1e9,8:F0} {diff,11:E1}");
            foreach ((GpuBuffer k, GpuBuffer v) in f16Cache.Concat(q8Cache))
            {
                k.Dispose();
                v.Dispose();
            }
        }
    }
}

// Prefill attention time per call at (rows, keys): the grouped kernel (per-head where it does not cover the shape),
// then each tile shape of attn_tile.hlsl, its TFLOP/s (4 * head dim flops per causal query-key pair and head) and its
// largest relative difference from the grouped kernel's output. The rows of `kv` are random bytes.
void AttentionTile(KvFormats kv, int[] rowsList, int[] keysList, string[] models)
{
    var shapes = new Dictionary<string, (int Heads, int Kv, int Hd)>
    {
        ["0.6B"] = (16, 8, 128), ["8B"] = (32, 8, 128), ["30B-A3B"] = (32, 4, 128), ["Muse"] = (32, 2, 128), ["9B"] = (16, 4, 256),
        ["35B-A3B"] = (16, 2, 256), ["1B"] = (32, 8, 64),
    };
    KernelPaths unbounded = kernels.Paths.WithKv(kv) with { AttentionWorkBudget = long.MaxValue };
    GpuKernels own = kernels.With(unbounded with { TiledAttention = TiledAttentionMode.Off });
    GpuKernels tiled = kernels.With(unbounded with { TiledAttention = TiledAttentionMode.On });
    Console.WriteLine($"KV rows {kv.Id}");
    Console.WriteLine("| model | rows | keys | kernel | ms | TFLOP/s | x own | max rel diff |");
    Console.WriteLine("|---|---|---|---|---|---|---|---|");
    foreach (string model in models)
    {
        (int nHead, int nKv, int hd) = shapes[model];
        int qDim = nHead * hd, kvDim = nKv * hd;
        int maxRows = rowsList.Max(), maxKeys = keysList.Max();
        using GpuBuffer q = gpu.CreateBuffer((ulong)maxRows * (ulong)qDim * 4, GpuBufferKind.Device, "q");
        gpu.Upload(q, RandomFloats(maxRows * qDim).AsSpan());
        using GpuBuffer kc = RandomBuffer((ulong)maxKeys * (ulong)kvDim * 2, "kc");
        using GpuBuffer vc = RandomBuffer((ulong)maxKeys * (ulong)kvDim * 2, "vc");
        using GpuBuffer outOwn = gpu.CreateBuffer((ulong)maxRows * (ulong)qDim * 4, GpuBufferKind.Device, "own");
        using GpuBuffer outTile = gpu.CreateBuffer((ulong)maxRows * (ulong)qDim * 4, GpuBufferKind.Device, "tile");
        int slots = Math.Max(65536, maxRows * nHead);
        using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "p");
        foreach (int n in rowsList)
        {
            foreach (int keys in keysList.Where(k => k >= n))
            {
                int pos0 = keys - n;
                double flops = 4.0 * hd * nHead * ((double)n * pos0 + (double)n * (n + 1) / 2);
                double Time(GpuKernels k, GpuBuffer o)
                {
                    const int iters = 3;
                    void Run()
                    {
                        for (int i = 0; i < iters; i++)
                        {
                            k.Attention(q, kc, vc, o, part, slots, n, pos0, nHead, nKv, hd);
                        }
                    }
                    TimeRegion(Run, 1);
                    return TimeRegion(Run, 3) / iters;
                }
                float[] Out(GpuBuffer o)
                {
                    gpu.Flush();
                    return gpu.Readback<float>(o, n * qDim);
                }
                double ownMs = Time(own, outOwn);
                float[] reference = Out(outOwn);
                string ownName = own.UsesGroupedAttention(nHead, nKv, hd) ? "grouped" : "per-head";
                Console.WriteLine($"| {model} | {n} | {keys} | {ownName} | {ownMs:F3} | {flops / (ownMs * 1e9):F2} | 1.00 | - |");
                IEnumerable<AttnTileConfig> configs = Environment.GetEnvironmentVariable("BENCH_TILE") == "default"
                    ? [tiled.TileConfig(nHead, nKv, hd)]
                    : Environment.GetEnvironmentVariable("BENCH_TILE") is string bt
                    // BENCH_TILE=tq,tk,sk,ds,dot2;... (tq 0: the default's): these shapes instead of the candidates;
                    // BENCH_TILE=default: only the shape the engine picks.
                    ? bt.Split(';').Select(x => x.Split(',').Select(int.Parse).ToArray()).Select(v =>
                        new AttnTileConfig(v[0] == 0 ? AttnTileConfig.Default(hd, nHead / nKv).TQ : v[0], v[1], v[2], v[3], v[4] != 0))
                        .Where(c => c.Invalid(hd, nHead / nKv) is null)
                    : AttnTileConfig.Candidates(hd, nHead / nKv, AttnTileConfig.SupportsDot2(gpu.Caps));
                foreach (AttnTileConfig config in configs)
                {
                    double ms = Time(tiled.With(tiled.Paths with { AttnTileOverride = config }), outTile);
                    float[] got = Out(outTile);
                    double maxErr = 0, maxRef = 1e-30;
                    for (int i = 0; i < got.Length; i++)
                    {
                        maxErr = Math.Max(maxErr, Math.Abs((double)got[i] - reference[i]));
                        maxRef = Math.Max(maxRef, Math.Abs((double)reference[i]));
                    }
                    Console.WriteLine($"| {model} | {n} | {keys} | tile {config} | {ms:F3} | {flops / (ms * 1e9):F2} | " +
                                      $"{ownMs / ms:F2} | {maxErr / maxRef:E1} |");
                }
            }
        }
    }
}

// Per-layer decode attention time at each key count: several layers' KV (over 512 MiB together, so the Infinity Cache
// does not hold them) timed in one region, per query head and per GQA group; plus the largest output difference.
void AttentionDecode(int[] keyCounts, string[] models)
{
    var shapes = new Dictionary<string, (int Heads, int Kv, int Hd)>
    {
        ["0.6B"] = (16, 8, 128), ["8B"] = (32, 8, 128), ["30B-A3B"] = (32, 4, 128), ["Muse"] = (32, 2, 128), ["35B-A3B"] = (16, 2, 256),
    };
    Console.WriteLine("model    keys   per-head ms  grouped ms  speedup  KV GB/s (grouped)  max |diff|");
    foreach (string model in models)
    {
        (int nHead, int nKv, int hd) = shapes[model];
        int qDim = nHead * hd, kvDim = nKv * hd;
        foreach (int keys in keyCounts)
        {
            ulong kvBytes = (ulong)keys * (ulong)kvDim * 2;
            int layers = (int)Math.Clamp((512UL << 20) / (2 * kvBytes), 1, 32);
            var kc = new List<GpuBuffer>();
            var vc = new List<GpuBuffer>();
            for (int l = 0; l < layers; l++)
            {
                kc.Add(RandomBuffer(kvBytes, "kc"));
                vc.Add(RandomBuffer(kvBytes, "vc"));
            }
            using GpuBuffer q = gpu.CreateBuffer((ulong)qDim * 4, GpuBufferKind.Device, "q");
            using GpuBuffer outA = gpu.CreateBuffer((ulong)qDim * 4, GpuBufferKind.Device, "a");
            using GpuBuffer outB = gpu.CreateBuffer((ulong)qDim * 4, GpuBufferKind.Device, "b");
            using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(65536, hd), GpuBufferKind.Device,
                "part");
            gpu.Upload(q, RandomFloats(qDim).Select(x => x * 0.1f).ToArray().AsSpan());
            GpuKernels grouped = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.Off });
            GpuKernels perHead = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.PerHead });
            double Time(GpuKernels k, GpuBuffer o)
            {
                void Run()
                {
                    for (int l = 0; l < layers; l++)
                    {
                        k.Attention(q, kc[l], vc[l], o, part, 65536, 1, keys - 1, nHead, nKv, hd);
                    }
                }
                TimeRegion(Run, 1);
                return TimeRegion(Run, 7) / layers;
            }
            double a = Time(perHead, outA), b = Time(grouped, outB);
            var ra = new byte[qDim * 4];
            var rb = new byte[qDim * 4];
            gpu.Readback(outA, ra);
            gpu.Readback(outB, rb);
            float[] fa = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(ra).ToArray();
            float[] fb = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(rb).ToArray();
            double diff = fa.Zip(fb, (x, y) => Math.Abs((double)x - y)).Max();
            Console.WriteLine($"{model,-8} {keys,6} {a,11:F3} {b,11:F3} {a / b,7:F2}x {2 * kvBytes / (b * 1e-3) / 1e9,10:F0} {diff,18:E1}");
            foreach (GpuBuffer x in kc.Concat(vc))
            {
                x.Dispose();
            }
        }
    }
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

if (sections.Contains("gemmcheck"))
{
    // Sanity check: tiles agree, and wall-clock time matches the timestamp regions.
    int nIn = 4096, nOut = 12288, m = 128;
    using GpuBuffer w = RandomBuffer(GpuKernels.WeightBytes(GgmlType.Q4_K, nIn, nOut), "w");
    using GpuBuffer x = gpu.CreateBuffer((ulong)m * (ulong)nIn * 4, GpuBufferKind.Device, "x");
    using GpuBuffer y = gpu.CreateBuffer((ulong)m * (ulong)nOut * 4, GpuBufferKind.Device, "y");
    gpu.Upload(x, RandomFloats(m * nIn).AsSpan());
    float[]? reference = null;
    foreach (GemmTile t in new GemmTile[] { new(64, 64), new(64, 128), new(128, 128), new(64, 64, 8) })
    {
        kernels.GemmTileOverride = (_, _, _) => t;
        kernels.Gemm(GgmlType.Q4_K, w, nIn, nOut, x, m, y);
        gpu.ExecuteAndWait();
        float[] r = gpu.Readback<float>(y, m * nOut);
        reference ??= r;
        double maxDiff = 0, maxAbs = 0;
        for (int i = 0; i < r.Length; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(r[i] - reference[i]));
            maxAbs = Math.Max(maxAbs, Math.Abs(reference[i]));
        }
        const int n = 50;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using (gpu.Time("bench"))
        {
            for (int i = 0; i < n; i++)
            {
                kernels.Gemm(GgmlType.Q4_K, w, nIn, nOut, x, m, y);
            }
        }
        double ts = gpu.ExecuteAndWait("bench").Single().Milliseconds / n;
        double wall = sw.Elapsed.TotalMilliseconds / n;
        Console.WriteLine($"{t}: max diff {maxDiff:E2} of {maxAbs:E2}, {ts:F3} ms (timestamps), {wall:F3} ms (wall), " +
                          $"{2.0 * m * nIn * nOut / (wall * 1e9):F1} TFLOPS wall");
    }
    kernels.GemmTileOverride = null;
}

if (sections.Contains("gemmtune"))
{
    GemmTune();
}

if (sections.Contains("expertgemm"))
{
    ExpertGemmTune();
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
        if (!skip.Contains("qk")) kernels.QkNormRope(q, k, v, qkn, rope, kc, vc, 1, pos, 32, 8, hd, 1e-6f);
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

// The routed-expert GEMMs over 128 distinct slots (past the last-level cache), 12288 pairs: the cost of a row by tile shape.
void ExpertGemmTune()
{
    const int slots = 128, pairs = 12288;
    Console.WriteLine();
    Console.WriteLine("| type | shape | tile | ms | TOPS | ns/row | ns/tile |");
    Console.WriteLine("|---|---|---|---|---|---|---|");
    foreach (GgmlType type in types.Where(GpuKernels.SupportsInt8Gemm))
    {
        foreach ((int nIn, int nOut) in new[] { (2048, 1024), (512, 2048) })
        {
            ulong stride = (GpuKernels.WeightBytes(type, nIn, nOut) + GpuKernels.WeightTailPadding + 255) & ~255UL;
            using GpuBuffer w = RandomBuffer(stride * slots, "slots");
            using GpuBuffer x = gpu.CreateBuffer((ulong)pairs * (ulong)nIn * 4, GpuBufferKind.Device, "x");
            using GpuBuffer y = gpu.CreateBuffer((ulong)pairs * (ulong)nOut * 4, GpuBufferKind.Device, "y");
            using GpuBuffer quant = gpu.CreateBuffer(GpuKernels.QuantizedActivationBytes(pairs, nIn),
                GpuBufferKind.Device, "gemm-q8");
            GpuBufferRange? shared = kernels.QuantScratch;
            kernels.QuantScratch = quant;
            gpu.Upload(x, RandomFloats(pairs * nIn).AsSpan());
            foreach ((int bm, int bn, int nb) in from b in new[] { 16, 32, 48, 64 } from c in new[] { 64, 128 } from d in new[] { 1, 2, 4 } select (b, c, d))
            {
                int tiles = pairs / bm;
                var table = new uint[tiles * 3 + pairs];
                for (int t = 0; t < tiles; t++)
                {
                    table[t * 3] = (uint)(t * bm * slots / pairs);
                    table[t * 3 + 1] = (uint)(t * bm);
                    table[t * 3 + 2] = (uint)bm;
                }
                for (int p = 0; p < pairs; p++)
                {
                    table[tiles * 3 + p] = (uint)(p * 5 % pairs);
                }
                using GpuBuffer tb = gpu.CreateBuffer((ulong)table.Length * 4, GpuBufferKind.Device, "table");
                gpu.Upload(tb, table.AsSpan());
                void Record()
                {
                    for (int i = 0; i < 4; i++)
                    {
                        kernels.GemmExpert(type, ExpertPages.Single(w, stride), 0, nIn, nOut, x, pairs, 1, tb,
                            (ulong)tiles * 12, pairs, [new ExpertTileRun(bm, bn, nb, 0, tiles)], pairs, y);
                    }
                }
                // The activations are quantized once for the region's GEMMs.
                TimeRegion(Record, 1);
                double ms = Enumerable.Range(0, 3).Min(_ => TimeRegion(Record, 5)) / 4;
                Console.WriteLine($"| {type} | {nOut}x{nIn} | {bm}x{bn} b{nb} | {ms:F3} | " +
                                  $"{2.0 * pairs * nIn * nOut / (ms * 1e9):F1} | {ms * 1e6 / pairs:F0} | {ms * 1e6 / tiles:F0} |");
            }
            kernels.QuantScratch = shared;
            gpu.Flush();
        }
    }
}

void GemmTune()
{
    bool quick = args.Contains("--quick");
    // BENCH_GEMM_PARAMS=groupsPerCu,minSplit: the built-in choice with other parameters.
    int[]? hp = Environment.GetEnvironmentVariable("BENCH_GEMM_PARAMS")?.Split(',').Select(int.Parse).ToArray();
    GemmTile BuiltIn(GgmlType type, int m, int nOut, int nIn) => hp is null
        ? GpuKernels.ChooseGemmTile(m, nOut, nIn, GpuKernels.RowGranularity(type), kernels.ComputeUnits,
            kernels.GemmScratch?.Length ?? 0, maxBm: Int8Rows(type))
        : GpuKernels.ChooseGemmTile(m, nOut, nIn, GpuKernels.RowGranularity(type), kernels.ComputeUnits,
            kernels.GemmScratch?.Length ?? 0, hp[0], hp[1], Int8Rows(type));
    // BENCH_WIDE_TAIL=1: the last tile of at most 64 columns as a full tile.
    kernels.GemmNarrowTail = Environment.GetEnvironmentVariable("BENCH_WIDE_TAIL") != "1";
    int Int8Rows(GgmlType type) => kernels.Int8Gemm && GpuKernels.SupportsInt8Gemm(type) ? 64 : 128;
    GemmTile[] tiles =
        [new(16, 64), new(32, 64), new(64, 64), new(16, 128), new(32, 128), new(64, 128), new(128, 128),
            new(16, 64, 1, 4), new(32, 64, 1, 4), new(64, 64, 1, 4), new(16, 128, 1, 4), new(32, 128, 1, 4), new(64, 128, 1, 4)];
    // BENCH_GEMM_NB: the built-in tile with other blocks per stage.
    string? nbArg = Environment.GetEnvironmentVariable("BENCH_GEMM_NB");
    int[] splitKs = [2, 3, 4, 6, 8, 12, 16];
    Console.WriteLine();
    Console.WriteLine("| type | model | shape | M | old ms | built-in | ms | best | ms | built-in / best |");
    Console.WriteLine("|---|---|---|---|---|---|---|---|---|---|");
    foreach (GgmlType type in types)
    {
        foreach ((string model, (int NIn, int NOut, string What)[] modelShapes) in DmlBench.Models)
        {
            if (!dmlModels.Contains(model))
            {
                continue;
            }
            foreach ((int nIn, int nOut, string what) in modelShapes)
            {
                if (nOut > 100000 || what.StartsWith("expert"))
                {
                    continue;
                }
                ulong bytes = GpuKernels.WeightBytes(type, nIn, nOut);
                using GpuBuffer w = RandomBuffer(bytes, "w");
                int maxM = dmlMs.Max();
                using GpuBuffer x = gpu.CreateBuffer((ulong)maxM * (ulong)nIn * 4, GpuBufferKind.Device, "x");
                using GpuBuffer y = gpu.CreateBuffer((ulong)maxM * (ulong)nOut * 4, GpuBufferKind.Device, "y");
                gpu.Upload(x, RandomFloats(maxM * nIn).AsSpan());
                foreach (int m in dmlMs)
                {
                    double Measure(GemmTile? tile)
                    {
                        kernels.GemmTileOverride = tile is null ? null : (_, _, _) => tile;
                        // ~10 ms per region and at least 4 GEMMs: shorter regions of a few heavy dispatches
                        // read low (timestamps).
                        double flop = 2.0 * m * nIn * nOut;
                        int iters = (int)Math.Clamp(10e-3 * 8e12 / flop, 4, 400);
                        void Record()
                        {
                            for (int i = 0; i < iters; i++)
                            {
                                kernels.Gemm(type, w, nIn, nOut, x, m, y);
                            }
                        }
                        // Min of medians: the GPU may be shared, and other work comes in bursts.
                        TimeRegion(Record, 1);
                        double best = double.MaxValue;
                        for (int r = 0; r < 3; r++)
                        {
                            best = Math.Min(best, TimeRegion(Record, 3));
                        }
                        return best / iters;
                    }
                    GemmTile builtIn = BuiltIn(type, m, nOut, nIn);
                    builtIn = nbArg is null ? builtIn : builtIn with { Nb = int.Parse(nbArg) };
                    var old = new GemmTile(m <= 16 ? 16 : m <= 32 ? 32 : 64, m <= 32 ? 64 : 128);
                    double tOld = Measure(old);
                    double tBuiltIn = Measure(builtIn);
                    (GemmTile Tile, double Ms) best = (old, tOld);
                    if (!quick)
                    {
                        foreach (GemmTile t in tiles)
                        {
                            int bm0 = Math.Clamp((int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)m), 16, 128);
                            if (t.Bm != bm0 && t.Bm != bm0 / 2)
                            {
                                continue;
                            }
                            long groups = (long)((nOut + t.Bn - 1) / t.Bn) * ((m + t.Bm - 1) / t.Bm);
                            double ms = Measure(t);
                            if (ms < best.Ms)
                            {
                                best = (t, ms);
                            }
                            foreach (int s in splitKs)
                            {
                                if (groups * s > 32 * kernels.ComputeUnits || (ulong)s * (ulong)m * (ulong)nOut * 4 >
                                    gemmScratch.Size || nIn / Math.Max(256, GpuKernels.RowGranularity(type)) < s)
                                {
                                    continue;
                                }
                                double mss = Measure(t with { SplitK = s });
                                if (mss < best.Ms)
                                {
                                    best = (t with { SplitK = s }, mss);
                                }
                            }
                        }
                    }
                    kernels.GemmTileOverride = null;
                    static string Fmt(GemmTile t) => $"{t.Bm}x{t.Bn}" + (t.SplitK > 1 ? $" k{t.SplitK}" : "") + (t.Nb != 2 ? $" b{t.Nb}" : "");
                    Console.WriteLine($"| {type} | {model} | {what} | {m} | {tOld:F3} | {Fmt(builtIn)} | {tBuiltIn:F3} | " +
                                      $"{Fmt(best.Tile)} | {best.Ms:F3} | {tBuiltIn / best.Ms:F2} |");
                }
                gpu.Flush();
            }
        }
    }
}
