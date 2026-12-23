using System.Diagnostics;
using System.Text.Json.Nodes;
using DirectLLM.Cpu;
using DirectLLM.Gpu;

// ExistingHeapBench: how fast the copy queue reads a heap over existing memory, against today's staging buffers.
internal sealed unsafe partial class ExistingHeapBench
{
    /// <summary>The two buffers of the memcpy that runs beside the copies.</summary>
    private const ulong LoadBytes = 256 * MiB;

    /// <summary>By kind (true: file): the median rate of the resident heap over today's path with mapped pages.</summary>
    private readonly Dictionary<bool, double> _speedup = [];

    private ulong ArenaWindow => Math.Min((ulong)_o.MaxMib * MiB, GiB);

    private ulong FileWindow => WindowOf(_fileBytes >= 64 * MiB ? _fileBytes : ScratchBytes);

    /// <summary>The largest power of two of a file that the options allow.</summary>
    private ulong WindowOf(ulong bytes) => Math.Min(ArenaWindow, System.Numerics.BitOperations.IsPow2(bytes) ? bytes :
        System.Numerics.BitOperations.RoundUpToPowerOf2(bytes) / 2);

    /// <summary>Slots of video memory the copies go round in, with the expert each holds.</summary>
    private sealed class TargetRing : IDisposable
    {
        public const int Slots = 128;
        private const int CheckSlots = 16;

        private readonly GpuDevice _gpu;
        private readonly GpuBuffer _slots, _reference;
        private readonly GpuComparer _comparer;
        private readonly int[] _holds = new int[Slots];
        private int _next;

        public TargetRing(UploadDevice d)
        {
            d.Need((Slots + CheckSlots) * (ulong)SlotBytes, "the target slots");
            _gpu = d.Gpu;
            _slots = _gpu.CreateBuffer(Slots * (ulong)SlotBytes, GpuBufferKind.Device, "slots");
            _reference = _gpu.CreateBuffer(CheckSlots * (ulong)SlotBytes, GpuBufferKind.Device, "reference");
            _comparer = new GpuComparer(_gpu, 1);
            Forget();
        }

        /// <summary>Records a copy of <paramref name="extent"/>, whose bytes are <paramref name="from"/>, into the next slot.</summary>
        public ulong Copy(GpuBufferRange from, int extent)
        {
            ulong fence = _gpu.QueueCopy(SlotOf(_slots, _next), from);
            _holds[_next] = extent;
            _next = (_next + 1) % Slots;
            return fence;
        }

        public void Forget() => Array.Fill(_holds, -1);

        /// <summary>Words in which the slots differ from their experts in <paramref name="source"/>, uploaded through the engine.</summary>
        public long Wrong(byte* source)
        {
            _comparer.Reset();
            for (int first = 0; first < Slots; first += CheckSlots)
            {
                // Uploads first: they may not touch a buffer the open list uses.
                int[] held = Enumerable.Range(0, CheckSlots).Where(i => _holds[first + i] >= 0).ToArray();
                foreach (int i in held)
                {
                    _gpu.Upload(SlotOf(_reference, i), source + SourceOffset + (long)_holds[first + i] * SlotBytes, SlotBytes);
                }
                foreach (int i in held)
                {
                    _comparer.Compare(SlotOf(_slots, first + i), SlotOf(_reference, i), 0);
                }
                _gpu.Flush("compare");
            }
            return _comparer.Read().Words;
        }

        public void Dispose()
        {
            _comparer.Dispose();
            _reference.Dispose();
            _slots.Dispose();
        }
    }

    /// <summary>Today's path, as <see cref="ExpertUploader"/> does it in a prefill: four experts per parallel memcpy into
    /// write-combined buffers, a copy list for each four.</summary>
    private sealed class Staging(GpuDevice gpu, TargetRing ring, Action<nint[], nint[]> memcpy) : IDisposable
    {
        public const int Batch = 4;
        private const int Buffers = 32;

        private readonly GpuBuffer[] _buffers = Enumerable.Range(0, Buffers).Select(i =>
            gpu.CreateBuffer(SlotBytes, GpuBufferKind.HostVisible, $"staging-{i}")).ToArray();

        private readonly ulong[] _fence = new ulong[Buffers];
        private readonly nint[] _to = new nint[Batch], _from = new nint[Batch];
        private int _next;

        /// <summary>Copies the experts [first, first + 4) of <paramref name="source"/>; null: whatever the buffers hold.</summary>
        public void Copy(byte* source, int first)
        {
            for (int i = 0; i < Batch; i++)
            {
                gpu.WaitCopy(_fence[_next + i]);
                _to[i] = (nint)_buffers[_next + i].MappedPointer;
                _from[i] = (nint)(source + SourceOffset + (long)(first + i) * SlotBytes);
            }
            if (source is not null)
            {
                memcpy(_to, _from);
            }
            for (int i = 0; i < Batch; i++)
            {
                _fence[_next + i] = ring.Copy(_buffers[_next + i].Slice(0, SlotBytes), first + i);
            }
            gpu.SubmitCopies();
            _next = (_next + Batch) % Buffers;
        }

        public void Drain() => gpu.WaitCopy(_fence.Max());

        public void Dispose()
        {
            foreach (GpuBuffer b in _buffers)
            {
                b.Dispose();
            }
        }
    }

    /// <summary>A memcpy between two buffers of plain memory on a pool of its own, until disposed.</summary>
    private sealed class MemcpyLoad : IDisposable
    {
        private readonly CpuThreadPool _pool;
        private readonly HeapMemory _memory = new(HeapBacking.Private, LoadBytes);
        private readonly Thread _thread;
        private readonly Stopwatch _clock = new();
        private volatile bool _stop;
        private long _bytes;

        public MemcpyLoad(int threads)
        {
            _pool = new CpuThreadPool(threads);
            _memory.Fill(_pool, LoadBytes, 5);
            _clock.Start();
            _thread = new Thread(() =>
            {
                const long half = (long)(LoadBytes / 2), piece = 256 << 10;
                while (!_stop)
                {
                    _pool.For((int)(half / piece), (s, e) =>
                    {
                        for (long i = s; i < e; i++)
                        {
                            Buffer.MemoryCopy(_memory.Address + i * piece, _memory.Address + half + i * piece, piece, piece);
                        }
                    });
                    Interlocked.Add(ref _bytes, half);
                }
            }) { IsBackground = true };
            _thread.Start();
        }

        /// <summary>GB/s copied so far.</summary>
        public double Rate => Interlocked.Read(ref _bytes) / _clock.Elapsed.TotalSeconds / 1e9;

        public void Dispose()
        {
            _stop = true;
            _thread.Join();
            _pool.Dispose();
            _memory.Dispose();
        }
    }

    /// <summary>Copies experts as <see cref="ExpertUploader"/> does: pieces of 256 KiB split evenly over the pool.</summary>
    private void CopySlots(nint[] to, nint[] from)
    {
        const int piece = 256 << 10, pieces = SlotBytes / piece;
        _pool.For(to.Length * pieces, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                long at = (long)(i % pieces) * piece;
                Buffer.MemoryCopy((byte*)from[i / pieces] + at, (byte*)to[i / pieces] + at, piece, piece);
            }
        });
    }

    /// <summary>One pass over the first <paramref name="extents"/> experts of the heap, 16 to a list; returns after recording, the
    /// caller waits.</summary>
    private void HeapPass(GpuDevice gpu, TargetRing ring, UploadBuffer source, int first, int extents)
    {
        for (int e = first; e < first + extents; e += ListExtents)
        {
            _guard.Check();
            for (int i = e; i < Math.Min(e + ListExtents, first + extents); i++)
            {
                ring.Copy(ExtentOf(source.Buffer, i), i);
            }
            gpu.SubmitCopies();
        }
    }

    private void Rate()
    {
        if (!_o.Only.Contains("rate"))
        {
            return;
        }
        Console.WriteLine();
        Console.WriteLine($"## rate: experts of 3 MiB into video memory, {_o.Gib} GiB per figure, {_o.Runs} runs (observed)");
        foreach (bool file in new[] { false, true })
        {
            if (Choose(file) is not { } form)
            {
                Console.WriteLine($"No usable form for {(file ? "a file" : "an arena")}.");
                continue;
            }
            ulong window = file ? WindowOf(RegionLimit(form)) : ArenaWindow;
            if (_proven.TryGetValue(file, out ulong proven) && _o.Only.Contains("memory"))
            {
                window = Math.Min(window, proven); // the memory check stopped there
            }
            if (Prove(file, form, window))
            {
                Step($"rate ({form.Name}, {window / MiB} MiB)", window + LoadBytes, d => Rates(d, form, window, file));
            }
        }
    }

    private void Rates(UploadDevice d, HeapForm form, ulong window, bool file)
    {
        GpuDevice gpu = d.Gpu;
        using HeapMemory memory = Allocate(form, window);
        if (file)
        {
            Warm(memory);
        }
        else
        {
            memory.Fill(_pool, memory.Bytes, 1);
        }
        using var ring = new TargetRing(d);
        using var staging = new Staging(gpu, ring, CopySlots);
        int extents = Extents(window) / Staging.Batch * Staging.Batch;
        ulong pass = (ulong)extents * SlotBytes, wanted = (ulong)_o.Gib * GiB;
        long wrong = 0;
        void Verify(byte* source, string what)
        {
            if (ring.Wrong(source) is var words and > 0)
            {
                wrong += words;
                Fail($"rate ({form.Name}), {what}: {words} wrong words");
            }
            ring.Forget();
        }

        // First use: the heap is opened anew each time, over pages that are in RAM. The CPU's side of a file is not mapped yet.
        var first = new List<double>();
        var firstWithOpen = new List<double>();
        var open = new List<double>();
        var release = new List<double>();
        for (int run = 0; run < _o.Runs; run++)
        {
            long start = Stopwatch.GetTimestamp();
            ExistingHeap heap = OpenHeap(d, form, memory);
            long opened = Stopwatch.GetTimestamp();
            try
            {
                using UploadBuffer source = Place(heap);
                HeapPass(gpu, ring, source, 0, Math.Min(extents, Extents(heap.Usable)));
                gpu.WaitCopy(gpu.SubmitCopies());
                long end = Stopwatch.GetTimestamp();
                first.Add(pass / Stopwatch.GetElapsedTime(opened, end).TotalSeconds / 1e9);
                firstWithOpen.Add(pass / Stopwatch.GetElapsedTime(start, end).TotalSeconds / 1e9);
                open.Add(Stopwatch.GetElapsedTime(start, opened).TotalMilliseconds);
            }
            finally
            {
                long t = Stopwatch.GetTimestamp();
                heap.Dispose();
                release.Add(Stopwatch.GetElapsedTime(t).TotalMilliseconds);
            }
        }
        byte* cpu = memory.Cpu;
        Verify(cpu, "first use");

        using ExistingHeap kept = OpenHeap(d, form, memory);
        using UploadBuffer resident = Place(kept);
        // The whole window once, checked in parts the ring holds.
        for (int e = 0; e < extents; e += TargetRing.Slots)
        {
            HeapPass(gpu, ring, resident, e, Math.Min(TargetRing.Slots, extents - e));
            Verify(cpu, $"experts from {e}");
        }

        double Timed(Action<int> body)
        {
            ulong bytes = 0;
            long t = Stopwatch.GetTimestamp();
            for (; bytes < wanted; bytes += pass)
            {
                body(extents);
            }
            gpu.WaitCopy(gpu.SubmitCopies());
            return bytes / Stopwatch.GetElapsedTime(t).TotalSeconds / 1e9;
        }
        void StagingPass(byte* source, int n)
        {
            for (int e = 0; e < n; e += Staging.Batch)
            {
                _guard.Check();
                staging.Copy(source, e);
            }
        }
        double load = 0;
        var arms = new List<(string Name, Func<double> Run, bool Check)>
        {
            ("staging + copy queue, pages mapped (today)", () => Timed(n => StagingPass(cpu, n)), true),
            ("existing heap, resident", () => Timed(n => HeapPass(gpu, ring, resident, 0, n)), true),
            ("existing heap, resident, beside a memcpy", () =>
            {
                using var beside = new MemcpyLoad(_o.Threads);
                double rate = Timed(n => HeapPass(gpu, ring, resident, 0, n));
                load = beside.Rate;
                return rate;
            }, true),
            // What the ring holds then is not the window's bytes.
            ("copy queue alone, staging buffers nobody fills", () => Timed(n => StagingPass(null, n)), false),
        };
        if (file)
        {
            arms.Insert(1, ("staging + copy queue, first touch of each page", () => Timed(n =>
            {
                byte* view = memory.MapFresh();
                try
                {
                    StagingPass(view, n);
                }
                finally
                {
                    HeapMemory.Unmap(view); // the memcpy is over; the copies read the staging buffers
                }
            }), true));
        }
        // Every page of the CPU's view is mapped before the first figure.
        StagingPass(cpu, extents);
        staging.Drain();
        var rates = arms.Select(_ => new List<double>()).ToArray();
        for (int run = 0; run < _o.Runs; run++)
        {
            for (int k = 0; k < arms.Count; k++)
            {
                int arm = (k + run) % arms.Count; // another order each run
                rates[arm].Add(arms[arm].Run());
                if (arms[arm].Check)
                {
                    Verify(cpu, arms[arm].Name);
                }
                ring.Forget();
            }
        }

        Console.WriteLine();
        Console.WriteLine($"| {form.Name}, {window / MiB} MiB | GB/s, median | runs |");
        Console.WriteLine("|---|---|---|");
        var json = new JsonArray();
        void Row(string name, List<double> values)
        {
            Console.WriteLine($"| {name} | {Median(values):F1} | {string.Join(" ", values.Select(v => v.ToString("F1")))} |");
            json.Add(new JsonObject { ["path"] = name, ["gbps"] = Numbers(values) });
        }
        for (int a = 0; a < arms.Count; a++)
        {
            Row(arms[a].Name, rates[a]);
        }
        Row("existing heap, first pass after the open", first);
        Row("existing heap, open and first pass", firstWithOpen);
        double today = Median(rates[0]), direct = Median(rates[arms.FindIndex(a => a.Name == "existing heap, resident")]);
        Console.WriteLine($"Open {Median(open):F1} ms, release {Median(release):F1} ms. The memcpy beside the copies moved {load:F1} GB/s. Wrong words: {wrong}.");
        Console.WriteLine($"Gate: {direct:F1} GB/s is {direct / today:F2}x today's {today:F1} (go from {GoRatio}, stop under {StopRatio})" +
                          $"{(_o.Quick || _o.DebugLayer ? "; not decided by a quick or debug run" : "")}.");
        _json[file ? "rateFile" : "rateArena"] = new JsonObject
        {
            ["form"] = form.Name, ["windowMiB"] = window / MiB, ["paths"] = json, ["openMs"] = Numbers(open), ["releaseMs"] = Numbers(release),
            ["memcpyBesideGbps"] = load, ["ratio"] = direct / today, ["wrongWords"] = wrong,
        };
        if (!_o.Quick && !_o.DebugLayer && wrong == 0)
        {
            _speedup[file] = direct / today;
        }
    }
}
