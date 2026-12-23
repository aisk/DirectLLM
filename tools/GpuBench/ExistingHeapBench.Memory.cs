using System.Diagnostics;
using System.Text.Json.Nodes;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using Vortice.Direct3D12;

// ExistingHeapBench: when a heap over existing memory takes RAM, and file pages that are not in RAM.
internal sealed unsafe partial class ExistingHeapBench
{
    /// <summary>By kind (true: file): whether opening the heap already took its RAM.</summary>
    private readonly Dictionary<bool, bool> _takenAtOpen = [];

    /// <summary>By kind: the largest region that was opened and whose memory came back.</summary>
    private readonly Dictionary<bool, ulong> _proven = [];

    private sealed record MemoryMark(string Phase, ulong Available, ulong WorkingSet, ulong Private, ulong Shared, int Valid, int Locked);

    private static MemoryMark Mark(UploadDevice d, HeapMemory memory, string phase)
    {
        ulong available = MemoryGuard.Settled();
        SystemMemory.Info m = SystemMemory.Query();
        (int valid, int locked) = memory.SamplePages();
        return new MemoryMark(phase, available, m.WorkingSet, m.PrivateBytes, d.Gpu.QueryVideoMemory().NonLocalUsage, valid, locked);
    }

    /// <summary>Reads a file region into the page cache and unmaps it, so its pages are in RAM but count as available: a heap
    /// that locks them then shows in the available memory.</summary>
    private void Warm(HeapMemory memory)
    {
        byte* view = memory.MapFresh();
        try
        {
            long sum = 0;
            _pool.For((int)(memory.Bytes / 4096), (s, e) =>
            {
                long local = 0;
                for (int i = s; i < e; i++)
                {
                    local += view[(ulong)i * 4096];
                }
                Interlocked.Add(ref sum, local);
            });
            GC.KeepAlive(sum);
        }
        finally
        {
            HeapMemory.Unmap(view);
        }
    }

    private void Memory()
    {
        if (!_o.Only.Contains("memory"))
        {
            return;
        }
        Console.WriteLine();
        Console.WriteLine("## memory: RAM taken by a heap over existing memory (observed)");
        Console.WriteLine("The memory is untouched before the heap opens (an arena is committed only, a file is in the page cache only), so RAM the " +
                          "heap takes is RAM that stops being available. Other programs move the figures by some tens of MiB: trust the large regions.");
        foreach (bool file in new[] { false, true })
        {
            if (Choose(file) is not { } form)
            {
                Console.WriteLine($"No usable form for {(file ? "a file" : "an arena")}.");
                continue;
            }
            var points = new List<(ulong Bytes, double Open, double Copied, double OpenMs)>();
            var json = new JsonArray();
            foreach (ulong size in Sizes(file ? RegionLimit(form) : ulong.MaxValue))
            {
                if (!Step($"memory ({form.Name}, {size / MiB} MiB)", size, d => points.Add(Timeline(d, form, size, json))))
                {
                    break; // nothing larger after one that failed or did not fit
                }
                _proven[file] = size;
            }
            _json[file ? "memoryFile" : "memoryArena"] = json;
            Conclude(file, form, points);
        }
    }

    private ulong RegionLimit(HeapForm form) => form.Model ? _fileBytes : ScratchBytes;

    private (ulong Bytes, double Open, double Copied, double OpenMs) Timeline(UploadDevice d, HeapForm form, ulong size, JsonArray json)
    {
        GpuDevice gpu = d.Gpu;
        d.Need(ListExtents * (ulong)SlotBytes, "memory");
        using GpuBuffer target = gpu.CreateBuffer(ListExtents * SlotBytes, GpuBufferKind.Device, "target");
        using GpuBuffer other = gpu.CreateBuffer(SlotBytes, GpuBufferKind.Device, "other");
        // The copy queue and its allocators exist before the first mark.
        gpu.WaitCopy(gpu.QueueCopy(SlotOf(target, 0), SlotOf(other, 0)));
        using HeapMemory memory = Allocate(form, size);
        if (form.FileBacked)
        {
            Warm(memory);
        }
        var marks = new List<MemoryMark> { Mark(d, memory, "before") };
        ulong during = ulong.MaxValue;
        double openMs;
        using (ExistingHeap heap = OpenHeap(d, form, memory))
        {
            openMs = heap.OpenMs;
            marks.Add(Mark(d, memory, "opened"));
            using UploadBuffer source = Place(heap);
            d.Native.Evict(heap.Heap);
            marks.Add(Mark(d, memory, "evicted"));
            d.Native.MakeResident(heap.Heap);
            marks.Add(Mark(d, memory, "made resident"));
            gpu.WaitCopy(gpu.QueueCopy(SlotOf(target, 0), ExtentOf(source.Buffer, 0)));
            marks.Add(Mark(d, memory, "one expert copied"));
            int extents = Extents(heap.Usable);
            var clock = Stopwatch.StartNew();
            do
            {
                for (int e = 0; e < extents; e += ListExtents)
                {
                    _guard.Check();
                    for (int i = e; i < Math.Min(e + ListExtents, extents); i++)
                    {
                        gpu.QueueCopy(SlotOf(target, i - e), ExtentOf(source.Buffer, i));
                    }
                    gpu.SubmitCopies();
                    during = Math.Min(during, SystemMemory.Query().Available);
                }
            }
            while (clock.ElapsedMilliseconds < 300);
            gpu.WaitCopy(gpu.SubmitCopies());
            marks.Add(Mark(d, memory, "all copied"));
            if (memory.TrimView())
            {
                marks.Add(Mark(d, memory, "view trimmed"));
            }
            d.Native.Evict(heap.Heap);
            marks.Add(Mark(d, memory, "evicted again"));
        }
        marks.Add(Mark(d, memory, "heap released"));

        double Taken(ulong available) => ((double)marks[0].Available - available) / MiB;
        Console.WriteLine();
        Console.WriteLine($"{form.Name}, {size / MiB} MiB, opened in {openMs:F2} ms; while copying at most {Taken(during):F0} MiB were taken:");
        Console.WriteLine("| after | RAM taken, MiB | working set +MiB | private +MiB | DXGI shared +MiB | sampled pages in the working set / locked |");
        Console.WriteLine("|---|---|---|---|---|---|");
        var phases = new JsonArray();
        foreach (MemoryMark m in marks)
        {
            double Grown(ulong now, ulong before) => ((double)now - before) / MiB;
            (double set, double commit, double shared) = (Grown(m.WorkingSet, marks[0].WorkingSet), Grown(m.Private, marks[0].Private),
                Grown(m.Shared, marks[0].Shared));
            Console.WriteLine($"| {m.Phase} | {Taken(m.Available):F0} | {set:F0} | {commit:F0} | {shared:F0} | " +
                              $"{(m.Valid < 0 ? "no address" : $"{m.Valid}/256, {m.Locked}")} |");
            phases.Add(new JsonObject
            {
                ["phase"] = m.Phase, ["takenMiB"] = Taken(m.Available), ["workingSetMiB"] = set, ["privateMiB"] = commit,
                ["sharedMiB"] = shared, ["validOf256"] = m.Valid, ["lockedOf256"] = m.Locked,
            });
        }
        json.Add(new JsonObject
        {
            ["form"] = form.Name, ["mib"] = size / MiB, ["openMs"] = openMs, ["takenWhileCopyingMiB"] = Taken(during), ["phases"] = phases,
        });
        double Phase(string name) => Taken(marks.First(m => m.Phase == name).Available);
        return (size, Phase("opened"), Math.Max(Phase("all copied"), Taken(during)), openMs);
    }

    /// <summary>When RAM is taken, from the largest region, and what that would mean for a whole file: extrapolated, never
    /// tried.</summary>
    private void Conclude(bool file, HeapForm form, List<(ulong Bytes, double Open, double Copied, double OpenMs)> points)
    {
        // Below 256 MiB the noise of a desktop is as large as the signal.
        if (points.Count == 0 || points[^1].Bytes < 256 * MiB)
        {
            Console.WriteLine($"{form.Name}: no region of 256 MiB or more ran, so nothing is concluded.");
            return;
        }
        var last = points[^1];
        double mib = (double)last.Bytes / MiB;
        bool atOpen = last.Open > mib / 2, copied = last.Copied > mib / 2;
        _takenAtOpen[file] = atOpen;
        // Least squares through all sizes.
        double Slope(Func<(ulong Bytes, double Open, double Copied, double OpenMs), double> y)
        {
            double mx = points.Average(p => (double)p.Bytes / MiB), my = points.Average(y);
            double xx = points.Sum(p => Math.Pow((double)p.Bytes / MiB - mx, 2));
            return points.Sum(p => ((double)p.Bytes / MiB - mx) * (y(p) - my)) / xx;
        }
        double open = Slope(p => p.Open), copy = Slope(p => p.Copied), ms = Slope(p => p.OpenMs);
        string when = atOpen ? "when the heap is opened" : copied ? "later, by MakeResident or a copy (see the phases)" :
            "not measurably, not even by copies";
        Console.WriteLine();
        Console.WriteLine($"{form.Name}: RAM is taken {when}. Per MiB of region: {open:F2} MiB at the open, {copy:F2} by the end of the copies, " +
                          $"{ms * 1024:F1} ms per GiB to open.");
        var json = new JsonObject
        {
            ["form"] = form.Name, ["takenAtOpen"] = atOpen, ["takenAfterCopies"] = copied, ["openMiBPerMiB"] = open, ["copiedMiBPerMiB"] = copy,
            ["openMsPerGiB"] = ms * 1024,
        };
        if (file && _fileBytes > 0)
        {
            double fileMib = (double)_fileBytes / MiB;
            Console.WriteLine($"EXTRAPOLATED to the whole file of {fileMib / 1024:F1} GiB, not tried: {Math.Max(open, 0) * fileMib / 1024:F1} GiB taken at the " +
                              $"open, which takes {Math.Max(ms, 0) * fileMib / 1000:F2} s with the file in the page cache (the plan wants under 1 s).");
            (json["fileOpenGiB"], json["fileOpenSeconds"]) = (Math.Max(open, 0) * fileMib / 1024, Math.Max(ms, 0) * fileMib / 1000);
        }
        _json[file ? "memoryFileConclusion" : "memoryArenaConclusion"] = json;
    }

    /// <summary>Before a check that uses a large region at once: opens and releases regions that double up to it, unless the
    /// memory check did.</summary>
    private bool Prove(bool file, HeapForm form, ulong size)
    {
        for (ulong s = Math.Max(64 * MiB, _proven.GetValueOrDefault(file) * 2); s <= size; s *= 2)
        {
            if (!Step($"open and release ({form.Name}, {s / MiB} MiB)", s, d =>
                {
                    using HeapMemory memory = Allocate(form, s);
                    using ExistingHeap heap = OpenHeap(d, form, memory);
                }))
            {
                return false;
            }
            _proven[file] = s;
        }
        return true;
    }

    // ---------------------------------------------------------------- 4: cold

    private void Cold()
    {
        if (!_o.Only.Contains("cold"))
        {
            return;
        }
        Console.WriteLine();
        Console.WriteLine($"## cold: {ColdBytes / MiB} MiB of a file just written past the page cache (observed)");
        HeapForm? form = Choose(true);
        // The model is never cold here: emptying the machine's page cache is not this program's business.
        form = form?.Twin is { } twin ? HeapForm.All.First(f => f.Name == twin) : form;
        if (form is null && _scratch is not null)
        {
            Console.WriteLine("No usable form for a file.");
            return;
        }
        if (form is null)
        {
            Console.WriteLine("Not run: no scratch file.");
            return;
        }
        if (!Prove(true, form, ColdBytes))
        {
            return;
        }
        var json = new JsonObject { ["form"] = form.Name, ["mib"] = ColdBytes / MiB };
        _json["cold"] = json;
        Step("cold (existing heap)", ColdBytes, d => ColdHeap(d, form, json));
        Step("cold (staging)", ColdBytes, d => ColdStaging(d, json));
    }

    private void ColdHeap(UploadDevice d, HeapForm form, JsonObject json)
    {
        const double slowListMs = 500; // a quarter of the TDR limit
        using var fresh = new ScratchFile(_o.ScratchDir, ColdBytes, 2, _pool);
        using var ring = new TargetRing(d);
        using var memory = new HeapMemory(form.Backing, ColdBytes, fresh.Path);
        long start = Stopwatch.GetTimestamp();
        using ExistingHeap heap = OpenHeap(d, form, memory);
        using UploadBuffer source = Place(heap);
        int extents = Math.Min(Extents(heap.Usable), TargetRing.Slots);
        double longest = 0;
        int copied = 0, perList = 1;
        double Pass()
        {
            long t = Stopwatch.GetTimestamp();
            for (copied = 0, perList = 1; copied < extents;)
            {
                _guard.Check();
                int n = Math.Min(perList, extents - copied);
                long list = Stopwatch.GetTimestamp();
                for (int i = 0; i < n; i++, copied++)
                {
                    ring.Copy(ExtentOf(source.Buffer, copied), copied);
                }
                d.Gpu.WaitCopy(d.Gpu.SubmitCopies());
                double ms = Stopwatch.GetElapsedTime(list).TotalMilliseconds;
                longest = Math.Max(longest, ms);
                if (ms > slowListMs)
                {
                    throw new TimeoutException($"a list of {n} experts took {ms:F0} ms: stopped, far from the TDR limit");
                }
                perList = ms < slowListMs / 8 ? 4 : 1;
            }
            return Stopwatch.GetElapsedTime(t).TotalSeconds;
        }
        double first = Pass(), total = Stopwatch.GetElapsedTime(start).TotalSeconds, longestCold = longest;
        longest = 0;
        double second = Pass();
        double bytes = extents * (double)SlotBytes;
        // The CPU looks at the pages only now.
        long wrong = ring.Wrong(memory.Cpu);
        Console.WriteLine($"{form.Name}: open {heap.OpenMs:F0} ms, then a first pass at {bytes / first / 1e9:F2} GB/s (longest list {longestCold:F1} ms), a " +
                          $"second at {bytes / second / 1e9:F2} (longest {longest:F1}); open and first pass {bytes / total / 1e9:F2} GB/s. " +
                          $"{(total > 3 * second ? "The pages came from the disk " + (heap.OpenMs / 1000 > total / 2 ? "at the open." : "in the copies.") : "The pages may not have been cold.")}" +
                          $" Wrong words: {wrong}.");
        (json["openMs"], json["firstGbps"], json["secondGbps"]) = (heap.OpenMs, bytes / first / 1e9, bytes / second / 1e9);
        (json["firstWithOpenGbps"], json["longestListMs"], json["wrongWords"]) = (bytes / total / 1e9, longestCold, wrong);
        if (wrong > 0)
        {
            Fail("cold: wrong data");
        }
    }

    private void ColdStaging(UploadDevice d, JsonObject json)
    {
        using var fresh = new ScratchFile(_o.ScratchDir, ColdBytes, 3, _pool);
        using var ring = new TargetRing(d);
        using var staging = new Staging(d.Gpu, ring, CopySlots);
        using var memory = new HeapMemory(HeapBacking.ViewReadOnly, ColdBytes, fresh.Path);
        int extents = Math.Min(Extents(ColdBytes), TargetRing.Slots) / Staging.Batch * Staging.Batch;
        long t = Stopwatch.GetTimestamp();
        for (int e = 0; e < extents; e += Staging.Batch)
        {
            _guard.Check();
            staging.Copy(memory.Address, e);
        }
        staging.Drain();
        double gbps = extents * (double)SlotBytes / Stopwatch.GetElapsedTime(t).TotalSeconds / 1e9;
        long wrong = ring.Wrong(memory.Address);
        Console.WriteLine($"Staging and copy queue (today), first pass from a view: {gbps:F2} GB/s. Wrong words: {wrong}.");
        (json["stagingGbps"], json["stagingWrongWords"]) = (gbps, wrong);
        if (wrong > 0)
        {
            Fail("cold (staging): wrong data");
        }
    }
}
