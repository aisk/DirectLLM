using System.Diagnostics;
using System.Text.Json.Nodes;
using DirectLLM.Gguf;
using DirectLLM.Gpu;

// GpuUploadBench: checks 6 and 7, CPU writes beside GPU reads of the same buffer, and where many pages end up.
internal sealed unsafe partial class GpuUploadBench
{
    // ----------------------------------------------------------- 6: concurrent

    /// <summary>The GPU loops over matvecs of the even slots while the pool rewrites the odd ones, then checks what was
    /// written. The order is the one the engine would keep: a slot is rewritten once the last submission that read it
    /// completed, whatever else reads the buffer.</summary>
    private void Concurrent(UploadDevice d)
    {
        const int group = 16; // odd slots per rewrite step, 48 MiB
        GpuDevice gpu = d.Gpu;
        int slots = 256;
        while (slots > 64 && d.Room() < (ulong)slots * SlotBytes + 256 * MiB)
        {
            slots /= 2;
        }
        d.Need((ulong)slots * SlotBytes + 256 * MiB, "concurrent");
        GpuKernels kernels = Kernels(gpu);
        using var refs = new References(d, kernels, _pool);
        int half = slots / 2, groups = half / group;
        using UploadBuffer page = d.Create(_form, (ulong)slots * SlotBytes, "page");
        using GpuBuffer yEven = gpu.CreateBuffer((ulong)half * ExpertY, GpuBufferKind.Device, "y-even");
        using GpuBuffer yOdd = gpu.CreateBuffer((ulong)half * ExpertY, GpuBufferKind.Device, "y-odd");
        // Result slots: even results, odd results, odd bytes, and at the end even bytes.
        using var comparer = new GpuComparer(gpu, 4 * half);
        GpuBuffer b = page.Buffer;
        var content = new int[slots];
        void Write(int first, int count, int step)
        {
            var to = new nint[count];
            var from = new nint[count];
            for (int i = 0; i < count; i++)
            {
                int s = first + i * step;
                to[i] = (nint)(b.MappedPointer + (long)s * SlotBytes);
                from[i] = (nint)(refs.Ram.Base + (long)content[s] * SlotBytes);
            }
            CopySlots(to, from, count);
        }
        for (int s = 0; s < slots; s++)
        {
            content[s] = s / 2 % Patterns;
        }
        Write(0, slots, 1);
        GpuBufferRange Y(GpuBuffer y, int i) => y.Slice((ulong)i * ExpertY, ExpertY);
        void ReadEven()
        {
            for (int i = 0; i < half; i++)
            {
                kernels.MatVec(GgmlType.Q4_K, SlotOf(b, 2 * i), ExpertIn, ExpertOut, refs.X, Y(yEven, i));
            }
            for (int i = 0; i < half; i++)
            {
                comparer.Compare(Y(yEven, i), refs.Result(content[2 * i]), i);
            }
        }
        void ReadOdd(int from, int count)
        {
            for (int i = from; i < from + count; i++)
            {
                int s = 2 * i + 1;
                kernels.MatVec(GgmlType.Q4_K, SlotOf(b, s), ExpertIn, ExpertOut, refs.X, Y(yOdd, i));
                comparer.Compare(SlotOf(b, s), refs.Slot(content[s]), 2 * half + i);
            }
            for (int i = from; i < from + count; i++)
            {
                comparer.Compare(Y(yOdd, i), refs.Result(content[2 * i + 1]), half + i);
            }
        }
        // Three submissions of about 8 ms stay queued, more than one rewrite step takes.
        int repeats = Repeats(gpu, ReadEven, 8);
        comparer.Reset();
        var reads = new Queue<ulong>();
        var checkedBy = new ulong[groups];
        long rewrites = 0, beside = 0, evenPasses = 0;
        var clock = Stopwatch.StartNew();
        for (int step = 0; beside < _o.Rewrites && rewrites < 4L * _o.Rewrites && clock.Elapsed < TimeSpan.FromMinutes(3); step++)
        {
            while (reads.TryPeek(out ulong oldest) && gpu.IsComplete(oldest))
            {
                reads.Dequeue();
            }
            while (reads.Count < 3)
            {
                for (int r = 0; r < repeats; r++)
                {
                    ReadEven();
                }
                evenPasses += repeats;
                reads.Enqueue(gpu.Submit("even slots"));
            }
            int g = step % groups;
            gpu.Wait(checkedBy[g]);
            // The newest queued reads must not be done when the write is: then the queue never ran dry, and the GPU read
            // all the while (the odd slots' checks between the reads take well under a millisecond).
            ulong running = reads.Last();
            for (int i = 0; i < group; i++)
            {
                int s = 2 * (g * group + i) + 1;
                content[s] = (content[s] + 1) % Patterns;
            }
            Write(2 * g * group + 1, group, 2);
            beside += gpu.IsComplete(running) ? 0 : group;
            rewrites += group;
            ReadOdd(g * group, group);
            checkedBy[g] = gpu.Submit("odd slots");
        }
        // Every slot once more, now that nothing writes.
        ReadOdd(0, half);
        for (int i = 0; i < half; i++)
        {
            comparer.Compare(SlotOf(b, 2 * i), refs.Slot(content[2 * i]), 3 * half + i);
        }
        long even = comparer.Read(0, half).Words, odd = comparer.Read(half, half).Words;
        long oddBytes = comparer.Read(2 * half, half).Words, evenBytes = comparer.Read(3 * half, half).Words;
        bool right = even + odd + oddBytes + evenBytes == 0, enough = beside >= _o.Rewrites;
        Console.WriteLine();
        Console.WriteLine($"## concurrent: {slots} slots of 3 MiB in one buffer, {rewrites} rewrites of odd slots in {clock.Elapsed.TotalSeconds:F1} s, " +
                          $"{beside} of them wholly beside GPU reads of the even slots ({evenPasses * half} matvecs)");
        Console.WriteLine($"Words that differ from the default heap's: results of even slots {even}, of odd slots {odd}; bytes of odd slots " +
                          $"{oddBytes}, of even slots {evenBytes}.");
        if (!enough)
        {
            Console.WriteLine($"Fewer than {_o.Rewrites} rewrites ran beside reads: the check does not decide.");
        }
        _json["concurrent"] = new JsonObject
        {
            ["slots"] = slots, ["rewrites"] = rewrites, ["rewritesBesideReads"] = beside, ["evenMatvecs"] = evenPasses * half,
            ["wrongEvenResults"] = even, ["wrongOddResults"] = odd, ["wrongOddBytes"] = oddBytes, ["wrongEvenBytes"] = evenBytes,
        };
        if (!right)
        {
            _gate["concurrent"] = false;
            Fail("concurrent: wrong data");
        }
        else if (enough)
        {
            _gate["concurrent"] = true;
        }
    }

    // ------------------------------------------------------------ 7: residency

    private void Residency(UploadDevice d)
    {
        GpuDevice gpu = d.Gpu;
        d.Need(GiB, "residency");
        GpuKernels kernels = Kernels(gpu);
        using UploadSource data = UploadSource.Ram((MatStride + MiB - 1) & ~(MiB - 1), _pool);
        using GpuBuffer x = gpu.CreateBuffer(MatIn * 4, GpuBufferKind.Device, "x"), y = gpu.CreateBuffer(MatOut * 4,
            GpuBufferKind.Device, "y");
        gpu.Upload(x, RandomFloats(MatIn).AsSpan());
        using var probe = new ResidencyProbe(gpu, ResidencyProbe.UntrustedDispatchesPerRegion);
        double vram;
        using (GpuBuffer reference = gpu.CreateBuffer(256 * MiB, GpuBufferKind.Device, "reference"))
        {
            probe.MeasureReadBandwidth([reference]);
            vram = probe.MeasureReadBandwidth([reference])[0];
        }
        gpu.Flush("reference");
        double slow = ResidencyProbe.DemotedBelow(vram);
        Console.WriteLine();
        Console.WriteLine($"## residency: pages in the GPU upload heap (the default heap reads at {vram / 1e9:F0} GB/s; below {slow / 1e9:F0} a page " +
                          "counts as system memory)");
        Console.WriteLine("| GiB asked | page MiB | GiB made | VRAM MiB | of budget | shared +MiB | matvec GB/s, last pages | slowest page GB/s | " +
                          "pages in system memory | CPU write GB/s, last pages |");
        Console.WriteLine("|---|---|---|---|---|---|---|---|---|---|");
        var json = new JsonArray();
        foreach (int gib in new[] { 1, 4, 12 }.Where(g => g < _o.MaxGib).Append(_o.MaxGib))
        {
            foreach (ulong pageBytes in new[] { 64 * MiB, GiB })
            {
                VideoMemoryInfo before = gpu.QueryVideoMemory();
                var pages = new List<UploadBuffer>();
                string end = "";
                try
                {
                    for (ulong made = 0; made < (ulong)gib * GiB; made += pageBytes)
                    {
                        // Checked before every page: another process may take memory meanwhile.
                        if (d.Room() < pageBytes)
                        {
                            end = $"stopped at {made / MiB} MiB: the margin below the budget is reached";
                            break;
                        }
                        if (d.TryCreate(_form, pageBytes, $"page-{pages.Count}", out string result) is not { } page)
                        {
                            end = $"stopped at {made / MiB} MiB: {result}";
                            break;
                        }
                        pages.Add(page);
                        if (gpu.QueryVideoMemory().NonLocalUsage > before.NonLocalUsage + 256 * MiB)
                        {
                            end = $"stopped at {(made + pageBytes) / MiB} MiB: pages went to shared memory";
                            break;
                        }
                    }
                    if (pages.Count == 0)
                    {
                        Console.WriteLine($"| {gib} | {pageBytes / MiB} | 0 | | | | | | | | {end}");
                        continue;
                    }
                    // At least 400 MiB of matrices in the last pages, so no cache serves them.
                    int perPage = (int)(pageBytes / MatStride);
                    GpuBufferRange[] matrices = pages.AsEnumerable().Reverse()
                        .SelectMany(p => Enumerable.Range(0, perPage).Select(i => p.Buffer.Slice((ulong)i * MatStride, MatStride)))
                        .Take(15).ToArray();
                    long t = Stopwatch.GetTimestamp();
                    foreach (GpuBufferRange m in matrices)
                    {
                        nint to = (nint)(m.Buffer.MappedPointer + m.Offset);
                        const int piece = 256 << 10;
                        _pool.For((int)((MatStride + piece - 1) / piece), (s, e) =>
                        {
                            for (int i = s; i < e; i++)
                            {
                                long at = (long)i * piece, n = Math.Min(piece, (long)MatStride - at);
                                Buffer.MemoryCopy(data.Base + at, (byte*)to + at, n, n);
                            }
                        });
                    }
                    double write = (ulong)matrices.Length * MatStride / Stopwatch.GetElapsedTime(t).TotalSeconds / 1e9;
                    void Pass()
                    {
                        foreach (GpuBufferRange m in matrices)
                        {
                            kernels.MatVec(GgmlType.Q4_K, m, MatIn, MatOut, x, y);
                        }
                    }
                    int repeats = Repeats(gpu, Pass, 20);
                    double ms = Median(Enumerable.Range(0, 5).Select(_ => RegionMs(gpu, () =>
                    {
                        for (int i = 0; i < repeats; i++)
                        {
                            Pass();
                        }
                    }))) / repeats;
                    double read = (ulong)matrices.Length * GpuKernels.WeightBytes(GgmlType.Q4_K, MatIn, MatOut) / ms / 1e6;
                    // Few pages per submission: read over PCIe, each costs 128 MiB.
                    double[] rates = pages.Chunk(8)
                        .SelectMany(c => probe.MeasureReadBandwidth(c.Select(p => (GpuBufferRange)p.Buffer).ToArray())).ToArray();
                    VideoMemoryInfo v = gpu.QueryVideoMemory();
                    ulong madeBytes = (ulong)pages.Count * pageBytes;
                    long shared = (long)(v.NonLocalUsage - before.NonLocalUsage) / (long)MiB;
                    int demoted = rates.Count(r => r < slow);
                    Console.WriteLine($"| {gib} | {pageBytes / MiB} | {(double)madeBytes / GiB:F1} | {v.LocalUsage / MiB} | " +
                                      $"{(v.LocalBudget > 0 ? $"{100.0 * v.LocalUsage / v.LocalBudget:F0}%" : "?")} | {shared} | {read:F0} | " +
                                      $"{rates.Min() / 1e9:F0} | {demoted} of {pages.Count} | {write:F1} | {end}");
                    json.Add(new JsonObject
                    {
                        ["gibAsked"] = gib, ["pageMiB"] = pageBytes / MiB, ["mibMade"] = madeBytes / MiB, ["localMiB"] = v.LocalUsage / MiB,
                        ["budgetMiB"] = v.LocalBudget / MiB, ["sharedMiB"] = shared, ["matvecGbps"] = Finite(read),
                        ["slowestPageGbps"] = Finite(rates.Min() / 1e9), ["demotedPages"] = demoted, ["pages"] = pages.Count,
                        ["cpuWriteGbps"] = write, ["end"] = end,
                    });
                }
                finally
                {
                    foreach (UploadBuffer page in pages)
                    {
                        page.Dispose();
                    }
                    // DXGI's usage follows a release with a delay.
                    var wait = Stopwatch.StartNew();
                    while (gpu.QueryVideoMemory().LocalUsage > before.LocalUsage + 64 * MiB && wait.ElapsedMilliseconds < 2000)
                    {
                        Thread.Sleep(20);
                    }
                }
            }
        }
        (_json["residency"], _json["defaultHeapProbeGbps"]) = (json, Finite(vram / 1e9));
    }
}
