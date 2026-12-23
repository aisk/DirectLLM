using System.Diagnostics;
using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

// CostCalibration: the measurements (SSD, CPU, GPU) behind Measure.
internal static unsafe partial class CostCalibration
{
    /// <summary>Measures this machine (GPU parts only with a device; the SSD only with <paramref name="modelPath"/>,
    /// read-only, else the SSD rates of the cached calibration are kept) and caches the result. Every rate is stored
    /// as measured, however slow (a software rasterizer or a small integrated GPU is what the planner has to compare
    /// with the CPU); only a measurement that gave no finite positive value keeps its default, and is named in
    /// <see cref="CostModel.Unmeasured"/> and the log. Every timed loop fits the device
    /// (<see cref="AdaptiveTiming"/>), so a slow device calibrates in seconds. <paramref name="directory"/> is the cache it reads
    /// and writes (null: the process's, <see cref="CacheDirectory"/>).
    ///
    /// The measurements that the CPU's load disturbs run first: the CPU rates, the upload (a parallel memcpy timed
    /// by the wall clock) and the submit round trip (wall clock). Then <paramref name="cpuQuiet"/> is called, the
    /// point from which other CPU work may run (the kernel-path calibration compiles its shaders there,
    /// <see cref="Selection.KernelCalibration.PrecompileAsync"/>): the rest is timed on the GPU. On a software adapter
    /// (WARP), whose GPU work runs on the CPU, and on a UMA one, it is called at the end.</summary>
    public static CostModel Measure(GpuDevice? device, int threads, Action<string>? log = null, string? modelPath = null,
        Action? cpuQuiet = null, string? directory = null)
    {
        CostModel d = CostModel.Default;
        CostModel? previous = TryLoad(device, threads, directory);
        double ssdSeq = previous?.SsdSequentialBandwidth ?? d.SsdSequentialBandwidth;
        double ssdRandom = previous?.SsdRandomBandwidth ?? d.SsdRandomBandwidth;
        string ssdVolume = previous?.SsdVolume ?? "", ssdName = previous?.SsdVolumeName ?? "";
        if (modelPath is not null)
        {
            (double seq, double rnd, bool unbuffered) = MeasureSsd(modelPath);
            string root = CostModel.VolumeRoot(modelPath);
            log?.Invoke($"SSD ({root.TrimEnd('\\')}, {(unbuffered ? "unbuffered" : "BUFFERED")}): " +
                        $"sequential {seq / 1e6:F0} MB/s, random 3 MiB reads {rnd / 1e6:F0} MB/s (queue depth 4)");
            if (Sane(seq, 1e6, 1e12) && Sane(rnd, 1e6, 1e12))
            {
                (ssdSeq, ssdRandom, ssdVolume, ssdName) = (seq, rnd, CostModel.VolumeOf(modelPath), root);
                SaveSsd(new SsdCalibration(ssdVolume, root, seq, rnd, unbuffered, DateTime.UtcNow), directory);
            }
        }
        var unmeasured = new List<string>();
        double Take(string name, double measured, double fallback)
        {
            if (Positive(measured))
            {
                return measured;
            }
            unmeasured.Add(name);
            return fallback;
        }
        double cpu = Take(nameof(CostModel.CpuBandwidth), MeasureCpuBandwidth(threads), d.CpuBandwidth);
        double cpuCall = Take(nameof(CostModel.CpuCallSeconds), MeasureCpuCall(threads), 0);
        double cpuFlops = Take(nameof(CostModel.CpuPrefillFlops), MeasureCpuPrefill(threads), 0);
        double expertFlops = Take(nameof(CostModel.CpuExpertFlops), MeasureCpuExperts(threads), 0);
        log?.Invoke($"CPU dot bandwidth ({threads} threads): {cpu / 1e9:F1} GB/s, expert call overhead {cpuCall * 1e6:F0} us, " +
                    $"prefill matmul {cpuFlops / 1e9:F0} GFLOP/s, prefill experts {expertFlops / 1e9:F0} GFLOP/s");
        // Without a device the GPU fields keep their defaults and are not listed: no plan without a GPU reads them.
        double vram = d.VramBandwidth, upload = d.UploadBandwidth, sync = d.SyncSeconds, dispatch = 0, submit = 0,
            copy = d.CopyBandwidth, gemm = 0, timestampError = double.NaN;
        if (device is not null)
        {
            // The device's defaults on the fp32 GEMMs, whatever the kernel-path calibration chose: GpuGemmFlops is the
            // fp32 reference rate the plan scales by the chosen path (KernelChoices.GemmPathScale).
            var kernels = new GpuKernels(device, KernelPaths.Defaults(device.Caps) with { Int8Classes = Int8GemmClass.None });
            double measuredCopy;
            using (var pool = new CpuThreadPool(threads))
            {
                upload = Take(nameof(CostModel.UploadBandwidth), MeasureUpload(device, pool, out measuredCopy),
                    d.UploadBandwidth);
            }
            copy = Take(nameof(CostModel.CopyBandwidth), measuredCopy, d.CopyBandwidth);
            log?.Invoke($"Upload bandwidth (staging): {upload / 1e9:F2} GB/s, GPU copy from staging {copy / 1e9:F2} GB/s");
            sync = Take(nameof(CostModel.SyncSeconds), MeasureRoundTrip(device, kernels, out double measuredSubmit),
                d.SyncSeconds);
            submit = Take(nameof(CostModel.SubmitSeconds), measuredSubmit, 0);
            if (!device.Caps.Software && !device.Caps.Uma)
            {
                // A software adapter runs its "GPU" work on the CPU, and an integrated GPU shares the CPU's memory
                // bandwidth and package power: other CPU work waits until the end there.
                cpuQuiet?.Invoke();
                cpuQuiet = null;
            }
            double matvec = MeasureMatVec(device, kernels);
            if (!device.Caps.Software && Positive(matvec) && matvec < cpu)
            {
                // A hardware GPU reading weights slower than the CPU is more likely a disturbed measurement (another
                // program on the GPU, a clock ramp) than the truth; it would move dense models to the CPU, so measure
                // once more and keep the better one, and say so.
                double again = MeasureMatVec(device, kernels);
                matvec = Positive(again) ? Math.Max(matvec, again) : matvec;
                if (matvec < cpu)
                {
                    log?.Invoke($"warning: {device.AdapterName} measured {matvec / 1e9:F1} GB/s matvec bandwidth, below " +
                                $"the CPU's {cpu / 1e9:F1} GB/s, twice; Auto will prefer the CPU. If the GPU was busy, " +
                                "run `dllm calibrate` again");
                }
            }
            vram = Take(nameof(CostModel.VramBandwidth), matvec, d.VramBandwidth);
            gemm = Take(nameof(CostModel.GpuGemmFlops), MeasureGemm(device, kernels), 0);
            log?.Invoke($"GPU matvec bandwidth: {vram / 1e9:F1} GB/s, prefill GEMM {gemm / 1e12:F2} TFLOP/s");
            dispatch = Take(nameof(CostModel.DispatchSeconds), MeasureDispatch(device, kernels, vram), 0);
            log?.Invoke($"Submit/fence round trip: {sync * 1e6:F0} us (Submit call {submit * 1e6:F0} us), " +
                        $"dependent small kernel: {dispatch * 1e6:F1} us");
            if (!device.Caps.Software)
            {
                timestampError = MeasureTimestampError(device, kernels);
                string trust = timestampError > CostModel.MaxSingleDispatchTimestampError
                    ? " (not trusted: probes time several dispatches per region)" : "";
                log?.Invoke(double.IsFinite(timestampError)
                    ? $"Single-dispatch timestamp regions: {timestampError * 100:F0}% off{trust}"
                    : "Single-dispatch timestamp regions: not measurable");
            }
        }
        cpuQuiet?.Invoke(); // no device, or a software or UMA one
        if (unmeasured.Count > 0)
        {
            log?.Invoke($"Not measured (no positive result; defaults kept): {string.Join(", ", unmeasured)}");
        }
        var m = new CostModel
        {
            CpuBandwidth = cpu,
            CpuCallSeconds = cpuCall,
            CpuPrefillFlops = cpuFlops,
            CpuExpertFlops = expertFlops,
            GpuGemmFlops = gemm,
            TimestampError = double.IsFinite(timestampError) ? timestampError : null,
            VramBandwidth = vram,
            UploadBandwidth = upload,
            CopyBandwidth = copy,
            SyncSeconds = sync,
            DispatchSeconds = dispatch,
            SubmitSeconds = submit,
            SsdSequentialBandwidth = ssdSeq,
            SsdRandomBandwidth = ssdRandom,
            SsdVolume = ssdVolume,
            SsdVolumeName = ssdName,
            Unmeasured = string.Join(", ", unmeasured),
            Calibrated = true,
            Key = KeyFor(device, threads),
            MeasuredUtc = DateTime.UtcNow,
        };
        Save(m, directory);
        return m;
    }

    // ------------------------------------------------------------------ SSD

    /// <summary>Unbuffered read rates from <paramref name="path"/> (read-only; the page cache is bypassed, so a cached
    /// file does not inflate them): sequential 8 MiB reads over up to 1 GiB from the middle of the file, then 3 MiB
    /// reads at random aligned offsets, 4 in flight each (<see cref="Storage.ExpertFileReader"/>).</summary>
    public static (double Sequential, double Random, bool Unbuffered) MeasureSsd(string path, int queueDepth = 4)
    {
        using var reader = new Storage.ExpertFileReader(path, queueDepth, 8 << 20);
        long length = reader.FileLength;
        if (length <= 0)
        {
            return (double.NaN, double.NaN, reader.Unbuffered);
        }
        // Small files (tests) shrink the reads to fit.
        long chunk = Math.Min(8L << 20, length), piece = Math.Min(3L << 20, length);
        nuint scratchBytes = (nuint)(chunk * queueDepth);
        byte* scratch = (byte*)NativeMemory.AlignedAlloc(scratchBytes, (nuint)reader.Alignment);
        try
        {
            // Sequential: [mid - span/2, mid + span/2), destinations rotate over the scratch (contents are discarded).
            long span = Math.Min(1L << 30, length / chunk * chunk);
            long start = Math.Max(0, (length - span) / 2 / chunk * chunk);
            var seq = new List<Storage.FileExtent>();
            for (long o = 0; o + chunk <= span; o += chunk)
            {
                seq.Add(new Storage.FileExtent(start + o, chunk, (nint)(scratch + (seq.Count % queueDepth) * chunk)));
            }
            double seqRate = TimeReads(reader, seq);
            // Random: 3 MiB at 4 KiB-aligned offsets, spread over the file; no two adjacent (nothing merges).
            var rng = new Random(7);
            var offsets = new List<long>();
            int count = (int)Math.Min(128, Math.Max(8, length / piece / 4));
            for (int i = 0; i < count; i++)
            {
                offsets.Add((long)(rng.NextDouble() * (length - piece)) / 4096 * 4096);
            }
            offsets.Sort();
            for (int i = 1; i < offsets.Count; i++)
            {
                if (offsets[i] < offsets[i - 1] + piece + 2 * 4096)
                {
                    offsets.RemoveAt(i--);
                }
            }
            // Destinations after the shuffle: the queueDepth reads in flight (consecutive in this order) never share
            // a scratch buffer.
            List<Storage.FileExtent> rnd = offsets.OrderBy(_ => rng.Next())
                .Select((o, i) => new Storage.FileExtent(o, piece, (nint)(scratch + (i % queueDepth) * chunk))).ToList();
            double rndRate = TimeReads(reader, rnd);
            return (seqRate, rndRate, reader.Unbuffered);
        }
        finally
        {
            NativeMemory.AlignedFree(scratch);
        }
    }

    /// <summary>Bytes per second of reading <paramref name="extents"/> as separate groups kept 4 in flight (so merging
    /// cannot join the sequential chunks into larger reads).</summary>
    private static double TimeReads(Storage.ExpertFileReader reader, List<Storage.FileExtent> extents)
    {
        if (extents.Count == 0)
        {
            return double.NaN;
        }
        long bytes = extents.Sum(e => e.Length);
        long t0 = Stopwatch.GetTimestamp();
        var pending = new Queue<Storage.ReadGroup>();
        foreach (Storage.FileExtent e in extents)
        {
            if (pending.Count >= reader.QueueDepth)
            {
                Storage.ReadGroup g = pending.Dequeue();
                g.Wait();
                g.ThrowIfFailed();
            }
            pending.Enqueue(reader.Submit([e]));
        }
        while (pending.TryDequeue(out Storage.ReadGroup? g))
        {
            g.Wait();
            g.ThrowIfFailed();
        }
        return bytes / Stopwatch.GetElapsedTime(t0).TotalSeconds;
    }

    // ------------------------------------------------------------------ CPU

    /// <summary>Fills <paramref name="bytes"/> bytes at <paramref name="data"/> with pseudo-random bytes from
    /// <paramref name="seed"/> (SplitMix64 per 8 bytes, each 1 MiB block seeded by its index and filled on its own
    /// thread), ANDed with <paramref name="mask"/> per 8 bytes; the same bytes for a seed on every machine. A seeded
    /// <see cref="Random"/> is .NET's compatible generator at about 0.3 GB/s: the calibration's 770 MB of random
    /// weights took about 2.6 s of the cost model that way.</summary>
    internal static void FillRandom(byte* data, long bytes, ulong seed, ulong mask = ulong.MaxValue)
    {
        const long block = 1L << 20;
        long blocks = (bytes + block - 1) / block;
        Parallel.For(0L, blocks, b =>
        {
            ulong state = seed ^ ((ulong)b * 0xD1B54A32D192ED03UL);
            byte* p = data + b * block;
            long n = Math.Min(block, bytes - b * block);
            long words = n / 8;
            for (long i = 0; i < words; i++)
            {
                ((ulong*)p)[i] = SplitMix64(ref state) & mask;
            }
            ulong last = SplitMix64(ref state) & mask;
            for (long i = words * 8; i < n; i++)
            {
                p[i] = (byte)(last >> (int)(8 * (i - words * 8)));
            }
        });
    }

    private static ulong SplitMix64(ref ulong state)
    {
        ulong z = state += 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }

    /// <summary>Q4_K weights with valid scales (d = dmin = 1.0) and random quants.</summary>
    private static byte* Q4KWeights(int rows, int cols, Random rng)
    {
        long rowBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, cols);
        long bytes = rowBytes * rows;
        byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 64);
        FillRandom(w, bytes, (ulong)rng.NextInt64());
        for (long b = 0; b < bytes; b += 144)
        {
            *(ushort*)(w + b) = 0x2C00; // d = 1/16
            *(ushort*)(w + b + 2) = 0x2C00; // dmin
        }
        return w;
    }

    /// <summary>Decode-style matvec (one token) over 256 MiB of Q4_K, larger than any CPU cache.</summary>
    private static double MeasureCpuBandwidth(int threads)
    {
        const int cols = 4096;
        long rowBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, cols);
        int rows = (int)((256L << 20) / rowBytes);
        var rng = new Random(1);
        byte* w = Q4KWeights(rows, cols, rng);
        float* x = (float*)NativeMemory.AlignedAlloc(cols * 4, 64);
        float* y = (float*)NativeMemory.AlignedAlloc((nuint)rows * 4, 64);
        try
        {
            for (int i = 0; i < cols; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2 - 1);
            }
            using var pool = new CpuThreadPool(threads);
            using var mm = new CpuMatMul(pool);
            var weight = new WeightRef("calibration", GgmlType.Q4_K, cols, rows, w);
            // A warm-up pass (pages in), then the best of up to 4 (~8 ms each on the dev machine).
            double seconds = AdaptiveTiming.SecondsPerPass((_, _) => AdaptiveTiming.CpuSeconds(() => mm.Run(weight, x, 1, y)),
                1, 1, 4, AdaptiveTiming.Statistic.Best, settle: false);
            return rowBytes * rows / seconds;
        }
        finally
        {
            NativeMemory.AlignedFree(w);
            NativeMemory.AlignedFree(x);
            NativeMemory.AlignedFree(y);
        }
    }

    /// <summary>Prefill-style matmul (64 tokens) over the q/k/v/o/gate/up/down shapes of a 4096-wide layer in Q4_K:
    /// FLOP/s of the batched CPU path, which a prefill batch of a CPU layer runs (compute-bound, unlike decode).</summary>
    private static double MeasureCpuPrefill(int threads)
    {
        const int tokens = 64;
        (int NIn, int NOut)[] shapes =
            [(4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 12288), (4096, 12288), (12288, 4096)];
        var rng = new Random(5);
        var weights = new List<WeightRef>();
        float* x = (float*)NativeMemory.AlignedAlloc((nuint)tokens * 12288 * 4, 64);
        float* y = (float*)NativeMemory.AlignedAlloc((nuint)tokens * 12288 * 4, 64);
        try
        {
            foreach ((int nIn, int nOut) in shapes)
            {
                weights.Add(new WeightRef("calibration", GgmlType.Q4_K, nIn, nOut, Q4KWeights(nOut, nIn, rng)));
            }
            for (int i = 0; i < tokens * 12288; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2 - 1);
            }
            double flops = shapes.Sum(s => 2.0 * s.NIn * s.NOut * tokens);
            using var pool = new CpuThreadPool(threads);
            using var mm = new CpuMatMul(pool);
            // One unit per shape: the first (4096 x 4096) alone, a warm-up pass, then the best of up to 3 passes
            // (~55 ms each on the dev machine).
            double seconds = AdaptiveTiming.SecondsPerPass((first, count) => AdaptiveTiming.CpuSeconds(() =>
            {
                for (int i = first; i < first + count; i++)
                {
                    mm.Run(weights[i], x, tokens, y);
                }
            }), weights.Count, 2.0 * shapes[0].NIn * shapes[0].NOut * tokens / flops, 3, AdaptiveTiming.Statistic.Best,
                settle: false);
            return flops / seconds;
        }
        finally
        {
            foreach (WeightRef w in weights)
            {
                NativeMemory.AlignedFree(w.Data);
            }
            NativeMemory.AlignedFree(x);
            NativeMemory.AlignedFree(y);
        }
    }

    /// <summary>FLOP/s of a prefill batch's routed experts on the CPU, through <see cref="CpuExpertCompute"/> as a MoE
    /// layer calls it: 64 tokens of 8 experts each over 32 experts of 2048 x 768 in Q4_K, 16 rows an expert (85 MB,
    /// more than the last-level cache of most CPUs, so the weights come from RAM as in a prefill).</summary>
    private static double MeasureCpuExperts(int threads)
    {
        const int tokens = 64, k = 8, experts = 32, nEmbd = 2048, nff = 768;
        var rng = new Random(8);
        var weights = new SyntheticExperts(experts, nEmbd, nff, rng);
        float* x = (float*)NativeMemory.AlignedAlloc((nuint)tokens * nEmbd * 4, 64);
        float* y = (float*)NativeMemory.AlignedAlloc((nuint)tokens * nEmbd * 4, 64);
        try
        {
            for (int i = 0; i < tokens * nEmbd; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2 - 1);
            }
            var plan = new MoePlan();
            plan.Build(Enumerable.Range(0, tokens * k).Select(p => p % experts).ToArray(), tokens, k, experts);
            float[] pairWeights = Enumerable.Repeat(1f / k, tokens * k).ToArray();
            using var backend = new CpuBackend(ExpertConfig(experts, k, nEmbd, nff), threads);
            var compute = new CpuExpertCompute(backend);
            double flops = 2.0 * 3 * nEmbd * nff * tokens * k;
            // One unit: a warm-up call, then the best of up to 3 (4.8 GFLOP each).
            double seconds = AdaptiveTiming.SecondsPerPass((_, _) => AdaptiveTiming.CpuSeconds(() =>
                compute.Run(x, plan, pairWeights, weights, y)), 1, 1, 3, AdaptiveTiming.Statistic.Best, settle: false);
            return flops / seconds;
        }
        finally
        {
            weights.Free();
            NativeMemory.AlignedFree(x);
            NativeMemory.AlignedFree(y);
        }
    }

    /// <summary>The settings <see cref="CpuExpertCompute"/> reads (the expert's shape); the rest is not used.</summary>
    private static ModelConfig ExpertConfig(int experts, int k, int nEmbd, int nff) => new()
    {
        Architecture = "calibration",
        Name = "calibration",
        LayerCount = 1,
        ContextLength = 1,
        EmbeddingLength = nEmbd,
        FeedForwardLength = nff,
        HeadCount = 1,
        HeadCountKv = 1,
        HeadDim = nEmbd,
        ValueDim = nEmbd,
        RmsEps = 1e-6f,
        RopeFreqBase = 1e4f,
        RopeDims = nEmbd,
        VocabSize = 1,
        ExpertCount = experts,
        ExpertUsedCount = k,
        ExpertFeedForwardLength = nff,
    };

    /// <summary>One layer of Q4_K experts with random weights.</summary>
    private sealed class SyntheticExperts(int experts, int nEmbd, int nff, Random rng) : IExpertWeightProvider
    {
        private readonly byte* _gateUp = Q4KWeights(experts * 2 * nff, nEmbd, rng);
        private readonly byte* _down = Q4KWeights(experts * nEmbd, nff, rng);
        private readonly long _inBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, nEmbd) * nff;
        private readonly long _downBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, nff) * nEmbd;

        public int Layer => 0;

        public int ExpertCount => experts;

        public ExpertWeights Get(int expert) => new(
            new WeightRef("calibration gate", GgmlType.Q4_K, nEmbd, nff, _gateUp + 2 * expert * _inBytes),
            new WeightRef("calibration up", GgmlType.Q4_K, nEmbd, nff, _gateUp + (2 * expert + 1) * _inBytes),
            new WeightRef("calibration down", GgmlType.Q4_K, nff, nEmbd, _down + expert * _downBytes));

        public void Free()
        {
            NativeMemory.AlignedFree(_gateUp);
            NativeMemory.AlignedFree(_down);
        }
    }

    /// <summary>Fixed cost of one small CPU expert computation (the CPU miss path of the expert cache): a
    /// 768x2048 gate/up and 2048x768 down of Q4_K, which reads ~2.7 MB, minus its bandwidth share.</summary>
    private static double MeasureCpuCall(int threads)
    {
        const int nEmbd = 2048, nff = 768;
        var rng = new Random(2);
        byte* gu = Q4KWeights(2 * nff, nEmbd, rng);
        byte* down = Q4KWeights(nEmbd, nff, rng);
        float* x = (float*)NativeMemory.AlignedAlloc(nEmbd * 4, 64);
        float* h = (float*)NativeMemory.AlignedAlloc(2 * nff * 4, 64);
        float* y = (float*)NativeMemory.AlignedAlloc(nEmbd * 4, 64);
        try
        {
            for (int i = 0; i < nEmbd; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2 - 1);
            }
            using var pool = new CpuThreadPool(threads);
            using var mm = new CpuMatMul(pool);
            var wGu = new WeightRef("gu", GgmlType.Q4_K, nEmbd, 2 * nff, gu);
            var wDown = new WeightRef("down", GgmlType.Q4_K, nff, nEmbd, down);
            // The best of 3 passes of up to 200 calls (~13 ms a pass on the dev machine; fewer calls where one is slow).
            return AdaptiveTiming.SecondsPerRep(reps => AdaptiveTiming.CpuSeconds(() =>
            {
                for (int r = 0; r < reps; r++)
                {
                    mm.Run(wGu, x, 1, h);
                    mm.Run(wDown, h, 1, y);
                }
            }), 200, 3, AdaptiveTiming.Statistic.Best, settle: false); // mostly overhead: the 2.7 MB stay in L3 across repetitions
        }
        finally
        {
            NativeMemory.AlignedFree(gu);
            NativeMemory.AlignedFree(down);
            NativeMemory.AlignedFree(x);
            NativeMemory.AlignedFree(h);
            NativeMemory.AlignedFree(y);
        }
    }

    // ------------------------------------------------------------------ GPU

    private static GpuBuffer RandomDeviceBuffer(GpuDevice device, ulong bytes, Random rng, string name)
    {
        var data = new byte[bytes];
        // Keep fp16 fields finite: clear the sign and top exponent bits of every 16-bit word.
        fixed (byte* p = data)
        {
            FillRandom(p, (long)bytes, (ulong)rng.NextInt64(), 0x3FFF_3FFF_3FFF_3FFFUL);
        }
        GpuBuffer b = device.CreateBuffer(bytes, GpuBufferKind.Device, name);
        device.Upload(b, data);
        return b;
    }

    /// <summary>Decode matvec bandwidth over the weight shapes of a dense 8B layer (q, k, v, o, gate, up, down in
    /// Q4_K; small k/v matrices run below the peak, as they do in decode), two copies so the working set exceeds
    /// the GPU's last-level cache, timed with timestamps around back-to-back dispatches.</summary>
    private static double MeasureMatVec(GpuDevice device, GpuKernels kernels)
    {
        (int NIn, int NOut)[] shapes =
            [(4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 12288), (4096, 12288), (12288, 4096)];
        var rng = new Random(3);
        var weights = new List<(GpuBuffer W, int NIn, int NOut, ulong Bytes)>();
        GpuBuffer? x = null, y = null;
        try
        {
            for (int copy = 0; copy < 2; copy++)
            {
                foreach ((int nIn, int nOut) in shapes)
                {
                    ulong bytes = GpuKernels.WeightBytes(GgmlType.Q4_K, nIn, nOut);
                    weights.Add((RandomDeviceBuffer(device, bytes + GpuKernels.WeightTailPadding, rng, "calib-w"), nIn,
                        nOut, bytes));
                }
            }
            x = device.CreateBuffer(12288 * 4, GpuBufferKind.Device, "calib-x");
            device.Upload(x, Enumerable.Range(0, 12288).Select(i => (float)Math.Sin(i)).ToArray().AsSpan());
            y = device.CreateBuffer(12288 * 4, GpuBufferKind.Device, "calib-y");
            double total = weights.Sum(w => (double)w.Bytes);
            // One unit per matrix: the first alone, a warm-up pass, then the median of up to 10 passes (~0.6 ms each
            // on the RX 6800; WARP's ~80 ms passes stop at 3).
            double seconds = AdaptiveTiming.SecondsPerPass((first, count) => AdaptiveTiming.GpuSeconds(device,
                "calibration matvec", () =>
                {
                    for (int i = first; i < first + count; i++)
                    {
                        kernels.MatVec(GgmlType.Q4_K, weights[i].W, weights[i].NIn, weights[i].NOut, x!, y!);
                    }
                }), weights.Count, weights[0].Bytes / total, 10, AdaptiveTiming.Statistic.Median);
            return total / seconds;
        }
        finally
        {
            foreach ((GpuBuffer w, _, _, _) in weights)
            {
                w.Dispose();
            }
            x?.Dispose();
            y?.Dispose();
            device.Flush("calibration");
        }
    }

    /// <summary>The GEMM kernels <see cref="MeasureGemm"/> compiles (the fp32 tiles of its shapes on a default
    /// <see cref="GpuKernels"/>: no split-K scratch, the fallback compute units), 128 x 128 tiles among them at 1.5 s
    /// each on one thread: <see cref="Selection.KernelCalibration.PrecompileAsync"/> compiles them first.</summary>
    internal static IEnumerable<KernelSpec> GemmKernelSpecs() =>
        GemmShapes.SelectMany(s => GpuKernels.GemmKernelSpecs(GgmlType.Q4_K, GemmTokens, s.NOut, s.NIn,
            AdapterDefaults.Fallback.ComputeUnits, 0, int8: false)).Distinct();

    private const int GemmTokens = 256;

    private static readonly (int NIn, int NOut)[] GemmShapes =
        [(4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 12288), (4096, 12288), (12288, 4096)];

    /// <summary>Prefill GEMM throughput (256 tokens) over the shapes of a 4096-wide layer in Q4_K, timed on the
    /// GPU (the work of a streamed or resident layer's prefill batch, without the weight copy).</summary>
    private static double MeasureGemm(GpuDevice device, GpuKernels kernels)
    {
        const int tokens = GemmTokens;
        (int NIn, int NOut)[] shapes = GemmShapes;
        var rng = new Random(6);
        var weights = new List<(GpuBuffer W, int NIn, int NOut)>();
        GpuBuffer? x = null, y = null;
        try
        {
            foreach ((int nIn, int nOut) in shapes)
            {
                ulong bytes = GpuKernels.WeightBytes(GgmlType.Q4_K, nIn, nOut);
                weights.Add((RandomDeviceBuffer(device, bytes + GpuKernels.WeightTailPadding, rng, "calib-gemm-w"), nIn, nOut));
            }
            x = device.CreateBuffer((ulong)tokens * 12288 * 4, GpuBufferKind.Device, "calib-gemm-x");
            device.Upload(x, Enumerable.Range(0, tokens * 12288).Select(i => (float)Math.Sin(i)).ToArray().AsSpan());
            y = device.CreateBuffer((ulong)tokens * 12288 * 4, GpuBufferKind.Device, "calib-gemm-y");
            double flops = shapes.Sum(s => 2.0 * s.NIn * s.NOut * tokens);
            // One unit per shape: the first alone, a warm-up pass, then the median of up to 5 passes (~11 ms each on
            // the RX 6800). On WARP (~10 GFLOP/s) the first shape alone takes about a second and is the result.
            double seconds = AdaptiveTiming.SecondsPerPass((first, count) => AdaptiveTiming.GpuSeconds(device,
                "calibration gemm", () =>
                {
                    for (int i = first; i < first + count; i++)
                    {
                        kernels.MatMul(GgmlType.Q4_K, weights[i].W, weights[i].NIn, weights[i].NOut, x!, tokens, y!);
                    }
                }), weights.Count, 2.0 * shapes[0].NIn * shapes[0].NOut * tokens / flops, 5,
                AdaptiveTiming.Statistic.Median);
            return flops / seconds;
        }
        finally
        {
            foreach ((GpuBuffer w, _, _) in weights)
            {
                w.Dispose();
            }
            x?.Dispose();
            y?.Dispose();
            device.Flush("calibration");
        }
    }

    /// <summary>Uploads 128 MiB in 2 MiB pieces the way <see cref="ExpertUploader"/> does: a ring of write-combined
    /// staging buffers filled by a parallel memcpy, copied on the GPU, submitted every two pieces. A repetition is
    /// one such submission (4 MiB); the best of 3 passes of up to 32 (the whole 128 MiB, ~12 ms on the dev machine;
    /// fewer where one repetition is slow).</summary>
    private static double MeasureUpload(GpuDevice device, CpuThreadPool pool, out double copyBandwidth)
    {
        const int piece = 2 << 20, pieces = 64, ring = 8;
        copyBandwidth = double.NaN;
        byte* src = (byte*)NativeMemory.AlignedAlloc(piece * (nuint)pieces, 64);
        var staging = new GpuBuffer[ring];
        GpuBuffer? dst = null;
        try
        {
            FillRandom(src, (long)piece * pieces, 4);
            for (int i = 0; i < ring; i++)
            {
                staging[i] = device.CreateBuffer(piece, GpuBufferKind.HostVisible, $"calib-staging-{i}");
            }
            dst = device.CreateBuffer((ulong)piece * pieces, GpuBufferKind.Device, "calib-dst");
            GpuBuffer target = dst;
            double perRep = AdaptiveTiming.SecondsPerRep(reps =>
            {
                long t0 = Stopwatch.GetTimestamp();
                for (int p = 0; p < 2 * reps; p++)
                {
                    GpuBuffer s = staging[p % ring];
                    if (s.Epoch == device.OpenEpoch)
                    {
                        device.Submit("calibration upload");
                    }
                    if (!device.IsComplete(s.LastUseFence))
                    {
                        device.Wait(s.LastUseFence);
                    }
                    byte* from = src + (long)p * piece;
                    byte* to = s.MappedPointer;
                    const int chunk = 256 << 10;
                    pool.For(piece / chunk, (a, b) =>
                    {
                        for (int c = a; c < b; c++)
                        {
                            Buffer.MemoryCopy(from + (long)c * chunk, to + (long)c * chunk, chunk, chunk);
                        }
                    });
                    device.Copy(target.Slice((ulong)p * piece, piece), s.Slice(0, piece));
                    if (p % 2 == 1)
                    {
                        device.Submit("calibration upload");
                    }
                }
                device.Wait(device.Submit("calibration upload"));
                return Stopwatch.GetElapsedTime(t0).TotalSeconds;
            }, pieces / 2, 3, AdaptiveTiming.Statistic.Best);
            // The GPU side alone: copies from the (filled) staging ring, timed on the GPU (one unit per staging
            // buffer; the median of up to 5 passes). Background uploads occupy the queue for this long, in line with
            // the decode work.
            double copySeconds = AdaptiveTiming.SecondsPerPass((first, count) => AdaptiveTiming.GpuSeconds(device,
                "calibration copy", () =>
                {
                    for (int i = first; i < first + count; i++)
                    {
                        device.Copy(target.Slice((ulong)i * piece, piece), staging[i].Slice(0, piece));
                    }
                }), ring, 1.0 / ring, 5, AdaptiveTiming.Statistic.Median);
            copyBandwidth = (double)piece * ring / copySeconds;
            return 2.0 * piece / perRep;
        }
        finally
        {
            foreach (GpuBuffer? s in staging)
            {
                s?.Dispose();
            }
            dst?.Dispose();
            NativeMemory.AlignedFree(src);
            device.Flush("calibration");
        }
    }

    /// <summary>Record one tiny dispatch, submit, spin until its fence completes (like the MoE route sync): the best
    /// of 3 passes of up to 300 (~18 ms a pass on the dev machine), with the Submit call's share of that pass.</summary>
    private static double MeasureRoundTrip(GpuDevice device, GpuKernels kernels, out double submitSeconds)
    {
        using GpuBuffer a = device.CreateBuffer(1024, GpuBufferKind.Device, "calib-a");
        using GpuBuffer b = device.CreateBuffer(1024, GpuBufferKind.Device, "calib-b");
        // Every call's (seconds per round trip, Submit share), so the Submit share comes from the pass whose time
        // is the result (not from the warm-up or the sizing repetition).
        var calls = new List<(double PerTrip, double Submit)>();
        double seconds = AdaptiveTiming.SecondsPerRep(n =>
        {
            long t0 = Stopwatch.GetTimestamp();
            long ticks = 0;
            for (int i = 0; i < n; i++)
            {
                kernels.SiluMul(a, b, 256);
                long s0 = Stopwatch.GetTimestamp();
                ulong f = device.Submit("calibration sync");
                ticks += Stopwatch.GetTimestamp() - s0;
                long end = Stopwatch.GetTimestamp() + Stopwatch.Frequency / 200;
                while (!device.IsComplete(f) && Stopwatch.GetTimestamp() < end)
                {
                    Thread.SpinWait(20);
                }
                device.Wait(f);
            }
            double t = Stopwatch.GetElapsedTime(t0).TotalSeconds;
            calls.Add((t / n, (double)ticks / Stopwatch.Frequency / n));
            return t;
        }, 300, 3, AdaptiveTiming.Statistic.Best);
        submitSeconds = calls.Count > 0 ? calls.MinBy(c => Math.Abs(c.PerTrip - seconds)).Submit : double.NaN;
        return seconds;
    }

    /// <summary>GPU time per small dependent kernel of decode: a chain of the latency-bound kernels a MoE layer
    /// runs (rmsnorm, a 2048 -> 512 Q4_K matvec, softmax top-k over 128 experts, silu*mul), each reading the
    /// previous one's output, so the time is launch, ramp-up and the barrier drain; the matvec's bandwidth share is
    /// subtracted. A repetition is one layer's chain; the median of up to 4 passes of up to 100 (~2 ms a pass on
    /// the RX 6800).</summary>
    private static double MeasureDispatch(GpuDevice device, GpuKernels kernels, double vramBandwidth)
    {
        const int dim = 2048, rows = 512, nExp = 128, k = 8;
        ulong wBytes = GpuKernels.WeightBytes(GgmlType.Q4_K, dim, rows);
        var rng = new Random(5);
        using GpuBuffer w = RandomDeviceBuffer(device, wBytes + GpuKernels.WeightTailPadding, rng, "calib-w");
        using GpuBuffer norm = device.CreateBuffer(dim * 4, GpuBufferKind.Device, "calib-norm");
        using GpuBuffer x = device.CreateBuffer(dim * 4, GpuBufferKind.Device, "calib-x");
        using GpuBuffer h = device.CreateBuffer(dim * 4, GpuBufferKind.Device, "calib-h");
        using GpuBuffer z = device.CreateBuffer(rows * 4, GpuBufferKind.Device, "calib-z");
        using GpuBuffer ids = device.CreateBuffer(k * 4, GpuBufferKind.Device, "calib-ids");
        using GpuBuffer wts = device.CreateBuffer(k * 4, GpuBufferKind.Device, "calib-wts");
        using GpuBuffer status = device.CreateBuffer(16, GpuBufferKind.Device, "calib-status");
        device.Upload(norm, Enumerable.Repeat(1f, dim).ToArray().AsSpan());
        device.Upload(x, Enumerable.Range(0, dim).Select(i => (float)Math.Cos(i)).ToArray().AsSpan());
        const int perLayer = 4;
        double layer = AdaptiveTiming.SecondsPerRep(layers => AdaptiveTiming.GpuSeconds(device, "calibration dispatch", () =>
        {
            for (int i = 0; i < layers; i++)
            {
                kernels.RmsNorm(x, norm, h, 1, dim, 1e-6f);
                kernels.MatVec(GgmlType.Q4_K, w, dim, rows, h, z);
                kernels.MoeTopK(z, ids, wts, 1, nExp, k, status);
                kernels.SiluMul(z, x, rows); // writes z, read by the next matvec's input chain through x
            }
        }), 100, 4, AdaptiveTiming.Statistic.Median);
        return (layer - wBytes / vramBandwidth) / perLayer;
    }

    /// <summary>How far single-dispatch timestamp regions are off on this driver (docs/decisions.md, "Timing"): Q4_K
    /// matvecs over 64 MiB and over 16 MiB, 16 of each size in one region each, give the time of one of either; then
    /// 32 alternate between the sizes, each in a region of its own, and the median relative deviation of those from
    /// their size's time is the result (the smaller of two rounds). Alternating sizes make a region that reads the
    /// neighbouring dispatch (one dispatch off) show as a 4x error. NaN when the regions read nothing.</summary>
    private static double MeasureTimestampError(GpuDevice device, GpuKernels kernels)
    {
        const int dim = 4096, perSize = 16, singles = 32;
        long rowBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, dim);
        int[] rows = [(int)((64L << 20) / rowBytes), (int)((16L << 20) / rowBytes)];
        var rng = new Random(9);
        GpuBuffer[] w = rows.Select(r => RandomDeviceBuffer(device,
            GpuKernels.WeightBytes(GgmlType.Q4_K, dim, r) + GpuKernels.WeightTailPadding, rng, "calib-ts-w")).ToArray();
        try
        {
            using GpuBuffer x = device.CreateBuffer(dim * 4, GpuBufferKind.Device, "calib-ts-x");
            using GpuBuffer y = device.CreateBuffer((ulong)rows[0] * 4, GpuBufferKind.Device, "calib-ts-y");
            device.Upload(x, Enumerable.Range(0, dim).Select(i => (float)Math.Sin(i)).ToArray().AsSpan());
            void Run(int size) => kernels.MatVec(GgmlType.Q4_K, w[size], dim, rows[size], x, y);
            Run(0); // pipeline and first touch outside the regions
            Run(1);
            device.ExecuteAndWait("calibration timestamps");
            double best = double.NaN;
            for (int round = 0; round < 2; round++)
            {
                var per = new double[2];
                for (int size = 0; size < 2; size++)
                {
                    using (device.Time("ts-all"))
                    {
                        for (int i = 0; i < perSize; i++)
                        {
                            Run(size);
                        }
                    }
                    per[size] = device.ExecuteAndWait("calibration timestamps")
                        .FirstOrDefault(t => t.Name == "ts-all").Milliseconds / perSize;
                }
                for (int i = 0; i < singles; i++)
                {
                    using (device.Time(i % 2 == 0 ? "ts-0" : "ts-1"))
                    {
                        Run(i % 2);
                    }
                }
                IReadOnlyList<GpuTiming> t1 = device.ExecuteAndWait("calibration timestamps");
                if (!(per[0] > 0) || !(per[1] > 0))
                {
                    continue;
                }
                double[] errors = t1.Where(t => t.Name is "ts-0" or "ts-1")
                    .Select(t => Math.Abs(t.Milliseconds - per[t.Name == "ts-0" ? 0 : 1]) / per[t.Name == "ts-0" ? 0 : 1])
                    .Order().ToArray();
                if (errors.Length == 0)
                {
                    continue;
                }
                double error = errors[errors.Length / 2];
                best = double.IsNaN(best) ? error : Math.Min(best, error);
            }
            return best;
        }
        finally
        {
            foreach (GpuBuffer b in w)
            {
                b.Dispose();
            }
            device.Flush("calibration");
        }
    }
}
