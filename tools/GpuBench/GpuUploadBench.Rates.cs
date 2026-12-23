using System.Diagnostics;
using System.Text.Json.Nodes;
using DirectLLM.Gguf;
using DirectLLM.Gpu;

// GpuUploadBench: checks 4 and 5, how fast the CPU writes the heap and how fast the GPU reads it.
internal sealed unsafe partial class GpuUploadBench
{
    /// <summary>Experts per parallel copy and staging buffers: <see cref="ExpertUploader"/>'s in a prefill.</summary>
    private const int Batch = 4, Ring = 32;

    // Experts in a model file start at any multiple of 32 bytes.
    private const int SourceOffset = 32;

    // ------------------------------------------------------------ 4: cpu-write

    /// <summary>One figure: bytes written, and the seconds of the memcpy and of everything up to the last copy.</summary>
    private struct WriteTime
    {
        public ulong Bytes;
        public double Memcpy, Total;

        public readonly double Rate => Bytes / Total / 1e9;

        public readonly double MemcpyRate => Bytes / Memcpy / 1e9;
    }

    /// <summary>Copies the experts of the source's window once, a batch at a time, to where <paramref name="target"/>
    /// says (batch slots 0..3); <paramref name="written"/> follows each batch.</summary>
    private void CopyWindow(UploadSource source, ref WriteTime time, Func<int, nint> target, Action<nint[]>? written = null)
    {
        int experts = (int)((source.Bytes - SourceOffset) / SlotBytes) / Batch * Batch;
        var to = new nint[Batch];
        var from = new nint[Batch];
        long start = Stopwatch.GetTimestamp();
        for (int e = 0; e < experts; e += Batch)
        {
            for (int i = 0; i < Batch; i++)
            {
                to[i] = target(i);
                from[i] = (nint)(source.Base + SourceOffset + (long)(e + i) * SlotBytes);
            }
            long t = Stopwatch.GetTimestamp();
            CopySlots(to, from, Batch);
            time.Memcpy += Stopwatch.GetElapsedTime(t).TotalSeconds;
            written?.Invoke(from);
        }
        time.Total += Stopwatch.GetElapsedTime(start).TotalSeconds;
        time.Bytes += (ulong)experts * SlotBytes;
    }

    /// <summary>The engine's staging path: write-combined buffers in system memory, each batch copied into
    /// <paramref name="destination"/> on the copy queue while the CPU fills the next. Without a destination only the
    /// CPU's half.</summary>
    private sealed class Staging(GpuDevice gpu, GpuBuffer? destination) : IDisposable
    {
        private readonly GpuBuffer[] _ring = Enumerable.Range(0, Ring).Select(i =>
            gpu.CreateBuffer(SlotBytes, GpuBufferKind.HostVisible, $"staging-{i}")).ToArray();

        private readonly ulong[] _fence = new ulong[Ring];
        private readonly int[] _batch = new int[Batch];
        private int _next, _slot;

        public nint Take(int i)
        {
            _batch[i] = _next;
            if (!gpu.CopyComplete(_fence[_next]))
            {
                gpu.WaitCopy(_fence[_next]);
            }
            _next = (_next + 1) % Ring;
            return (nint)_ring[_batch[i]].MappedPointer;
        }

        public void Copy()
        {
            if (destination is null)
            {
                return;
            }
            foreach (int r in _batch)
            {
                _fence[r] = gpu.QueueCopy(SlotOf(destination, _slot), _ring[r]);
                _slot = (_slot + 1) % (int)(destination.Size / SlotBytes);
            }
            gpu.SubmitCopies();
        }

        /// <summary>Waits for every copy.</summary>
        public void Drain() => gpu.WaitCopy(_fence.Max());

        public void Dispose()
        {
            foreach (GpuBuffer b in _ring)
            {
                b.Dispose();
            }
        }
    }

    /// <summary>The sources of cpu-write: the file window with its pages mapped, the same with the pages in the page
    /// cache only, and plain memory. Rates are over at least <see cref="Options.Gib"/> GiB, passes over the window.</summary>
    private List<(string Name, UploadSource Source, bool Remap)> Sources()
    {
        var sources = new List<(string, UploadSource, bool)>();
        ulong ram = 512 * MiB, window = (ulong)_o.WindowMib * MiB;
        NeedRam(ram + (_o.File is null ? 0 : window), "cpu-write");
        if (_o.File is not null)
        {
            // Two views: the warm one keeps the window's pages in RAM while the other is mapped anew.
            UploadSource warm = UploadSource.File(_o.File, window), fresh = UploadSource.File(_o.File, window);
            long t = Stopwatch.GetTimestamp();
            warm.Touch(_pool);
            double first = Stopwatch.GetElapsedTime(t).TotalSeconds;
            Console.WriteLine($"File window: {window / MiB} MiB, read into the page cache at {window / first / 1e9:F1} GB/s.");
            sources.Add(("file, pages mapped", warm, false));
            sources.Add(("file, first touch", fresh, true));
        }
        sources.Add(("plain memory", UploadSource.Ram(ram, _pool), false));
        return sources;
    }

    private void CpuWrite(UploadDevice d)
    {
        GpuDevice gpu = d.Gpu;
        ulong size = 128UL * SlotBytes;
        d.Need(2 * size + 64 * MiB, "cpu-write");
        Console.WriteLine();
        Console.WriteLine($"## cpu-write: {_pool.Threads} threads, {Batch} experts of 3 MiB per call in pieces of 256 KiB, {_o.Gib} GiB per " +
                          $"figure, {_o.Runs} runs");
        List<(string Name, UploadSource Source, bool Remap)> sources = Sources();
        try
        {
            using UploadBuffer page = d.Create(_form, size, "page");
            using GpuBuffer device = gpu.CreateBuffer(size, GpuBufferKind.Device, "device");
            using var alone = new Staging(gpu, null);
            using var staging = new Staging(gpu, device);
            int slots = (int)(size / SlotBytes);
            var lastWritten = new nint[slots];
            int slot = 0, batchStart = 0;
            nint TakePage(int i)
            {
                if (i == 0)
                {
                    batchStart = slot;
                }
                nint to = (nint)(page.Buffer.MappedPointer + (long)slot * SlotBytes);
                slot = (slot + 1) % slots;
                return to;
            }
            void Remember(nint[] from)
            {
                for (int i = 0; i < Batch; i++)
                {
                    lastWritten[(batchStart + i) % slots] = from[i];
                }
            }
            string[] paths = ["GPU upload heap", "staging, no GPU copy", "staging + copy queue (today)"];
            var results = new Dictionary<(string Source, int Path), List<WriteTime>>();
            long wrong = 0;
            using var comparer = new GpuComparer(gpu, 1);
            for (int run = 0; run < _o.Runs; run++)
            {
                foreach ((string name, UploadSource source, bool remap) in sources)
                {
                    for (int k = 0; k < paths.Length; k++)
                    {
                        // Another order each run.
                        int path = (k + run) % paths.Length;
                        var time = new WriteTime();
                        while (time.Bytes < (ulong)_o.Gib * GiB)
                        {
                            if (remap)
                            {
                                source.Remap();
                            }
                            switch (path)
                            {
                                case 0: CopyWindow(source, ref time, TakePage, Remember); break;
                                case 1: CopyWindow(source, ref time, alone.Take); break;
                                default: CopyWindow(source, ref time, staging.Take, _ => staging.Copy()); break;
                            }
                        }
                        if (path == 2)
                        {
                            long t = Stopwatch.GetTimestamp();
                            staging.Drain();
                            time.Total += Stopwatch.GetElapsedTime(t).TotalSeconds;
                        }
                        if (!results.TryGetValue((name, path), out List<WriteTime>? list))
                        {
                            results[(name, path)] = list = [];
                        }
                        list.Add(time);
                        if (path == 0)
                        {
                            // The slots as last written, against the same bytes through the engine's upload.
                            for (int s = 0; s < 16; s++)
                            {
                                gpu.Upload(SlotOf(device, s), (byte*)lastWritten[s], SlotBytes);
                                comparer.Compare(SlotOf(page.Buffer, s), SlotOf(device, s), 0);
                                gpu.Flush("compare");
                            }
                        }
                    }
                }
            }
            wrong = comparer.Read().Words;
            double copyOnly = CopyQueueRate(gpu, device);

            Console.WriteLine("| source | destination | GB/s, median | runs | during the memcpy alone |");
            Console.WriteLine("|---|---|---|---|---|");
            var json = new JsonArray();
            foreach ((string name, _, _) in sources)
            {
                for (int path = 0; path < paths.Length; path++)
                {
                    List<WriteTime> r = results[(name, path)];
                    Console.WriteLine($"| {name} | {paths[path]} | {Median(r.Select(t => t.Rate)):F1} | " +
                                      $"{string.Join(" ", r.Select(t => t.Rate.ToString("F1")))} | {Median(r.Select(t => t.MemcpyRate)):F1} |");
                    json.Add(new JsonObject
                    {
                        ["source"] = name, ["path"] = paths[path], ["gbps"] = Numbers(r.Select(t => t.Rate)),
                        ["memcpyGbps"] = Numbers(r.Select(t => t.MemcpyRate)),
                    });
                }
            }
            Console.WriteLine($"The copy queue alone, staging into the default heap: {copyOnly:F1} GB/s.");
            string gateSource = sources[0].Name;
            double direct = Median(results[(gateSource, 0)].Select(t => t.Rate));
            double today = Median(results[(gateSource, 2)].Select(t => t.Rate));
            Console.WriteLine($"Gate, from {gateSource}: {direct:F1} GB/s against 12, or against today's {today:F1} + 15% = {today * 1.15:F1}" +
                              $"{(_o.File is null ? "; not decided without --file" : "")}. Wrong words after the writes: {wrong}.");
            _json["cpuWrite"] = json;
            (_json["copyQueueGbps"], _json["cpuWriteWrongWords"]) = (copyOnly, wrong);
            if (_o.File is not null && !_o.DebugLayer && !_o.Quick)
            {
                _gate["cpu-write"] = direct >= 12 || direct >= today * 1.15;
            }
            if (wrong > 0)
            {
                _gate["bytes"] = false;
                Fail("cpu-write: wrong data");
            }
        }
        finally
        {
            foreach ((_, UploadSource source, _) in sources)
            {
                source.Dispose();
            }
        }
    }

    /// <summary>GB/s of the copy queue from staging buffers that nobody fills: the PCIe side of today's path.</summary>
    private double CopyQueueRate(GpuDevice gpu, GpuBuffer device)
    {
        using var staging = new Staging(gpu, device);
        ulong bytes = 0;
        long t = Stopwatch.GetTimestamp();
        while (bytes < (ulong)_o.Gib * GiB)
        {
            for (int i = 0; i < Batch; i++)
            {
                staging.Take(i);
            }
            staging.Copy();
            bytes += Batch * (ulong)SlotBytes;
        }
        staging.Drain();
        return bytes / Stopwatch.GetElapsedTime(t).TotalSeconds / 1e9;
    }

    /// <summary>--cpu-only: the sources into plain memory, without a GPU.</summary>
    private int CpuOnly()
    {
        Console.WriteLine($"# sources into plain memory: {_pool.Threads} CPU threads");
        List<(string Name, UploadSource Source, bool Remap)> sources = Sources();
        using UploadSource target = UploadSource.Ram(128UL * SlotBytes, _pool);
        int slot = 0;
        bool right = true;
        foreach ((string name, UploadSource source, bool remap) in sources)
        {
            var time = new WriteTime();
            nint last = 0;
            while (time.Bytes < (ulong)_o.Gib * GiB)
            {
                if (remap)
                {
                    source.Remap();
                }
                CopyWindow(source, ref time, _ => (nint)(target.Base + (long)(slot++ % 128) * SlotBytes), from => last = from[^1]);
            }
            right &= new ReadOnlySpan<byte>((void*)last, SlotBytes).SequenceEqual(
                new ReadOnlySpan<byte>(target.Base + (long)((slot - 1) % 128) * SlotBytes, SlotBytes));
            Console.WriteLine($"{name}: {time.Rate:F1} GB/s");
            source.Dispose();
        }
        Console.WriteLine(right ? "The copies are right." : "FAILED: a copy differs from its source.");
        return right ? 0 : 1;
    }

    // ------------------------------------------------------------- 5: gpu-read

    // The large matvec of the plan: 27 MiB of Q4_K.
    private const int MatIn = 4096, MatOut = 12288;
    private static readonly ulong MatStride = (GpuKernels.WeightBytes(GgmlType.Q4_K, MatIn, MatOut) + GpuKernels.WeightTailPadding +
                                               255) & ~255UL;

    /// <summary>GPU milliseconds of a region.</summary>
    private static double RegionMs(GpuDevice gpu, Action record)
    {
        using (gpu.Time("bench"))
        {
            record();
        }
        return gpu.ExecuteAndWait("bench").Single().Milliseconds;
    }

    /// <summary>Repeats that make <paramref name="record"/> take about <paramref name="targetMs"/>; the first runs warm
    /// the clocks up. A single one is never repeated past a quarter of a second, far from the 2 s TDR limit.</summary>
    private static int Repeats(GpuDevice gpu, Action record, double targetMs)
    {
        double ms = 0;
        for (int i = 0; i < 3; i++)
        {
            ms = RegionMs(gpu, record);
        }
        return (int)Math.Clamp(Math.Min(targetMs, 250) / Math.Max(ms, 0.01), 1, 200);
    }

    private void GpuRead(UploadDevice d)
    {
        // Cold: more than any last-level cache (128 MiB on the RX 6800).
        const int copies = 15, slots = 240, rows = 32, pairs = slots * rows, gemmOut = 1536;
        GpuDevice gpu = d.Gpu;
        GpuKernels kernels = Kernels(gpu);
        ulong slotStride = (GpuKernels.WeightBytes(GgmlType.Q4_K, ExpertIn, gemmOut) + GpuKernels.WeightTailPadding + 255) & ~255UL;
        ulong size = (Math.Max(copies * MatStride, slots * slotStride) + 0xFFFF) & ~0xFFFFUL;
        d.Need(3 * size + 256 * MiB, "gpu-read");
        NeedRam(size, "gpu-read");
        using UploadSource data = UploadSource.Ram((size + MiB - 1) & ~(MiB - 1), _pool);
        using UploadBuffer page = d.Create(_form, size, "page");
        using GpuBuffer device = gpu.CreateBuffer(size, GpuBufferKind.Device, "device");
        foreach (GpuBuffer b in new[] { page.Buffer, device })
        {
            gpu.Upload(b.Slice(0), data.Base, size);
        }
        using (var comparer = new GpuComparer(gpu, 1))
        {
            comparer.Compare(page.Buffer, device, 0);
            if (comparer.Read().Words is var wrong and > 0)
            {
                _gate["bytes"] = false;
                Fail($"gpu-read: the buffers differ in {wrong} words");
                return;
            }
        }
        using GpuBuffer mx = gpu.CreateBuffer(MatIn * 4, GpuBufferKind.Device, "mx"), my = gpu.CreateBuffer(MatOut * 4,
            GpuBufferKind.Device, "my");
        gpu.Upload(mx, RandomFloats(MatIn).AsSpan());
        void MatVecs(GpuBuffer weights)
        {
            for (int i = 0; i < copies; i++)
            {
                kernels.MatVec(GgmlType.Q4_K, weights.Slice((ulong)i * MatStride, MatStride), MatIn, MatOut, mx, my);
            }
        }

        // One tile per slot, so the time is mostly weights.
        using GpuBuffer gx = gpu.CreateBuffer((ulong)pairs * ExpertIn * 4, GpuBufferKind.Device, "gx");
        using GpuBuffer gy = gpu.CreateBuffer((ulong)pairs * gemmOut * 4, GpuBufferKind.Device, "gy");
        using GpuBuffer quant = gpu.CreateBuffer(GpuKernels.QuantizedActivationBytes(pairs, ExpertIn), GpuBufferKind.Device, "quant");
        gpu.Upload(gx, RandomFloats(pairs * ExpertIn).AsSpan());
        var table = new uint[slots * 3 + pairs];
        for (int t = 0; t < slots; t++)
        {
            (table[t * 3], table[t * 3 + 1], table[t * 3 + 2]) = ((uint)t, (uint)(t * rows), rows);
        }
        for (int p = 0; p < pairs; p++)
        {
            table[slots * 3 + p] = (uint)p;
        }
        using GpuBuffer tiles = gpu.CreateBuffer((ulong)table.Length * 4, GpuBufferKind.Device, "tiles");
        gpu.Upload(tiles, table.AsSpan());
        GpuKernels.QuantizedRows? quantized = null;
        if (kernels.Int8Experts(GgmlType.Q4_K, ExpertIn))
        {
            kernels.QuantScratch = quant;
            quantized = kernels.QuantizedPlace(pairs, ExpertIn, GgmlType.Q4_K, 0);
            kernels.Quantize(gx, pairs, ExpertIn, quantized!.Value);
            gpu.Flush("quantize");
        }
        (int bn, int nb) = ExpertTiles.Shape(kernels.Paths.ExpertTiles, GgmlType.Q4_K, rows);
        void Gemm(GpuBuffer weights) => kernels.GemmExpert(GgmlType.Q4_K, ExpertPages.Single(weights, slotStride), 0, ExpertIn, gemmOut,
            gx, pairs, 1, tiles, slots * 12, pairs, [new ExpertTileRun(rows, bn, nb, 0, slots)], pairs, gy, quantized);

        int rounds = _o.Quick ? 5 : 15;
        Console.WriteLine();
        Console.WriteLine($"## gpu-read: weights in the GPU upload heap against the default heap, {rounds} alternated pairs");
        Console.WriteLine("| kernel | MiB per pass | passes | default ms | GB/s | GPU upload ms | GB/s | speed of the GPU upload heap (p10-p90) |");
        Console.WriteLine("|---|---|---|---|---|---|---|---|");
        var json = new JsonArray();
        bool within = true;
        void Compare(string name, ulong bytes, Action<GpuBuffer> pass)
        {
            int repeats = Repeats(gpu, () => pass(device), 40);
            // The heap may be the slower one by far (pages in system memory).
            repeats = Math.Min(repeats, Repeats(gpu, () => pass(page.Buffer), 200));
            double Ms(GpuBuffer b) => RegionMs(gpu, () =>
            {
                for (int i = 0; i < repeats; i++)
                {
                    pass(b);
                }
            }) / repeats;
            var a = new List<double>();
            var u = new List<double>();
            for (int r = 0; r < rounds; r++)
            {
                if (r % 2 == 0)
                {
                    a.Add(Ms(device));
                    u.Add(Ms(page.Buffer));
                }
                else
                {
                    u.Add(Ms(page.Buffer));
                    a.Add(Ms(device));
                }
            }
            double[] speed = a.Zip(u, (x, y) => x / y).Order().ToArray();
            double ma = Median(a), mu = Median(u), ratio = Median(speed);
            within &= ratio >= 0.97;
            Console.WriteLine($"| {name} | {bytes / MiB} | {repeats} | {ma:F3} | {bytes / ma / 1e6:F0} | {mu:F3} | {bytes / mu / 1e6:F0} | " +
                              $"{ratio * 100:F1}% ({speed[rounds / 10] * 100:F1}-{speed[rounds * 9 / 10] * 100:F1}) |");
            json.Add(new JsonObject
            {
                ["kernel"] = name, ["bytes"] = bytes, ["defaultMs"] = Numbers(a), ["gpuUploadMs"] = Numbers(u), ["speed"] = ratio,
            });
        }
        Compare($"matvec Q4_K {MatOut}x{MatIn}", copies * GpuKernels.WeightBytes(GgmlType.Q4_K, MatIn, MatOut), MatVecs);
        Compare($"{(quantized is null ? "fp32" : "int8")} expert GEMM Q4_K {gemmOut}x{ExpertIn}, {rows} rows",
            slots * GpuKernels.WeightBytes(GgmlType.Q4_K, ExpertIn, gemmOut), Gemm);
        Console.WriteLine($"Gate: both at 97% or more: {(within ? "yes" : "no")}.");
        _json["gpuRead"] = json;
        if (!_o.DebugLayer && !_o.Quick)
        {
            _gate["gpu-read"] = within;
        }
        BesideWrites(d, data, device, MatVecs, copies * GpuKernels.WeightBytes(GgmlType.Q4_K, MatIn, MatOut));
    }

    /// <summary>What uploads cost the GPU meanwhile: the matvecs over the default heap alone, beside CPU writes into the
    /// GPU upload heap, and beside the staging path.</summary>
    private void BesideWrites(UploadDevice d, UploadSource source, GpuBuffer weights, Action<GpuBuffer> pass, ulong bytes)
    {
        GpuDevice gpu = d.Gpu;
        const int slots = 32;
        using UploadBuffer target = d.Create(_form, slots * (ulong)SlotBytes, "write-target");
        using GpuBuffer copyTarget = gpu.CreateBuffer(slots * (ulong)SlotBytes, GpuBufferKind.Device, "copy-target");
        using var staging = new Staging(gpu, copyTarget);
        int repeats = Repeats(gpu, () => pass(weights), 100);
        int slot = 0, expert = 0, experts = (int)(source.Bytes / SlotBytes);
        ulong written = 0;
        var from = new nint[Batch];
        var to = new nint[Batch];
        void Write(Func<int, nint> take)
        {
            for (int i = 0; i < Batch; i++)
            {
                from[i] = (nint)(source.Base + (long)(expert++ % experts) * SlotBytes);
                to[i] = take(i);
            }
            CopySlots(to, from, Batch);
            written += Batch * (ulong)SlotBytes;
        }
        (string Name, Action? Side)[] arms =
        [
            ("nothing", null),
            ("CPU writes into the GPU upload heap",
                () => Write(_ => (nint)(target.Buffer.MappedPointer + (long)(slot++ % slots) * SlotBytes))),
            ("staging + copy queue", () => { Write(staging.Take); staging.Copy(); }),
        ];
        var ms = arms.Select(_ => new List<double>()).ToArray();
        var rate = arms.Select(_ => new List<double>()).ToArray();
        for (int round = 0; round < (_o.Quick ? 3 : 7); round++)
        {
            for (int k = 0; k < arms.Length; k++)
            {
                int arm = (k + round) % arms.Length;
                using (gpu.Time("beside"))
                {
                    for (int i = 0; i < repeats; i++)
                    {
                        pass(weights);
                    }
                }
                ulong fence = gpu.Submit("beside");
                written = 0;
                long t = Stopwatch.GetTimestamp();
                while (arms[arm].Side is { } side && !gpu.IsComplete(fence))
                {
                    side();
                }
                rate[arm].Add(written == 0 ? 0 : written / Stopwatch.GetElapsedTime(t).TotalSeconds / 1e9);
                gpu.Wait(fence);
                ms[arm].Add(gpu.TimingsOf(fence).Single().Milliseconds / repeats);
                staging.Drain();
            }
        }
        Console.WriteLine();
        Console.WriteLine("| matvecs over the default heap beside | GB/s read | GB/s written meanwhile |");
        Console.WriteLine("|---|---|---|");
        var json = new JsonArray();
        for (int a = 0; a < arms.Length; a++)
        {
            Console.WriteLine($"| {arms[a].Name} | {bytes / Median(ms[a]) / 1e6:F0} | {Median(rate[a]):F1} |");
            json.Add(new JsonObject { ["beside"] = arms[a].Name, ["ms"] = Numbers(ms[a]), ["writtenGbps"] = Numbers(rate[a]) });
        }
        _json["gpuReadBeside"] = json;
    }
}
