using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json.Nodes;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using Vortice.Direct3D12;

internal sealed unsafe partial class DiskUploadBench
{
    private const long TargetBytes = 512 * MiB;

    /// <summary>Ways to hold a DirectStorage queue over many rounds of 128 MiB.</summary>
    private static readonly (string Name, string What)[] Lifetimes =
    [
        ("one-queue", "one queue for all rounds, as the other checks do"),
        ("size-once", "a new queue per round, the staging size set once"),
        ("resize", "a new queue per round and SetStagingBufferSize, with the same size, before each: gave zeros on a busy machine"),
    ];

    /// <summary>The checks on one volume. The arms that do not use the page cache come first: the mapping of the others
    /// would suspend BypassIO, and leaves pages behind.</summary>
    private sealed class VolumeRun(DiskUploadBench bench, UploadDevice device, CpuThreadPool pool, DiskScratch scratch, bool storage) : IDisposable
    {
        private readonly Options _o = bench._o;
        private readonly CancellationToken _ct = bench._ct;
        private readonly GpuDevice _gpu = device.Gpu;
        private readonly DiskShape _experts = DiskShape.Experts(0, scratch.Bytes, bench._expert);
        private readonly DiskShape _load = DiskShape.Chunks("load", 0, scratch.Bytes, LoadChunk, LoadRing);
        private readonly StorageSession _session = new(scratch.Path, device.Native, bench._o.StagingMib);
        private long _bytes;

        public void All()
        {
            // A device that failed the first check would fail them all.
            if (!bench.Step("direct reads into staging", device, First))
            {
                return;
            }
            void Check(string name, Action body)
            {
                if (_o.Only.Contains(name))
                {
                    bench.Step(name, device, body);
                    _ct.ThrowIfCancellationRequested();
                }
            }
            Check("rates", Rates);
            Check("sweep", Sweep);
            Check("requests", Requests);
            Check("latency", Latency);
            Check("ram", Ram);
            Check("order", Order);
            Check("repeat", Repeat);
            if (storage)
            {
                Check("rates", DecompressionVram);
            }
            if (_o.ProbeVram)
            {
                ProbeVram();
            }
        }

        public void Dispose() => _session.Dispose();

        /// <summary>Whether an unbuffered read takes a mapped staging buffer at all, and the drive's rate.</summary>
        private void First()
        {
            using var target = new DiskTarget(_gpu, TargetBytes);
            using var reader = new DirectReader(scratch.Path, 4);
            using var path = new StagedPath(_gpu, reader, _load.UnitBytes, LoadRing);
            DiskUnit[] units = _load.Take(128 * MiB, 0);
            target.Clear();
            long start = Stopwatch.GetTimestamp();
            path.Run(units, target, _ct);
            double rate = units.Sum(u => (long)u.Bytes) / 1e9 / Stopwatch.GetElapsedTime(start).TotalSeconds;
            _bytes = bench.FigureBytes(rate);
            if (target.Wrong(units) is > 0 and long wrong)
            {
                bench.Fail($"direct reads into staging: {wrong} wrong words");
            }
            Console.WriteLine($"Unbuffered reads straight into a mapped staging buffer work; about {rate:F2} GB/s, so {_bytes / MiB} MiB per figure.");
        }

        // --------------------------------------------------------- measuring

        private static void Header(string title)
        {
            Console.WriteLine();
            Console.WriteLine($"### {title}");
            Console.WriteLine("| arm | shape | GB/s, median (range) | CPU s per GiB | RAM taken, MiB | page faults | wrong words |");
            Console.WriteLine("|---|---|---|---|---|---|---|");
        }

        private static void Print(Figure f) => Console.WriteLine($"| {f.Arm} | {f.Shape} | {f.Rate:F2} ({f.Rates.Min():F2}-{f.Rates.Max():F2}) | " +
            $"{f.CpuPerGiB:F3} | {f.RamTaken / MiB} | {f.Faults} | {f.Wrong} |");

        private Figure New(string arm, string shape)
        {
            var f = new Figure(arm, shape);
            bench._figures.Add(f);
            return f;
        }

        /// <summary>One run: <paramref name="body"/> returns once the last byte is where it belongs, and
        /// <paramref name="wrong"/> then counts the bytes that are not.</summary>
        /// <returns>Whether every byte was right.</returns>
        private bool Measure(Figure f, DiskUnit[] units, Action body, Func<long> wrong)
        {
            _ct.ThrowIfCancellationRequested();
            long bytes = units.Sum(u => (long)u.Bytes);
            ulong ram = MemoryGuard.Settled();
            uint faults = SystemMemory.PageFaults();
            TimeSpan cpu = Environment.CpuUsage.TotalTime;
            long start = Stopwatch.GetTimestamp();
            body();
            double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
            f.CpuSeconds += (Environment.CpuUsage.TotalTime - cpu).TotalSeconds;
            f.Faults += unchecked(SystemMemory.PageFaults() - faults);
            f.RamTaken += (long)ram - (long)MemoryGuard.Settled();
            f.Rates.Add(bytes / 1e9 / seconds);
            f.Bytes += bytes;
            if (wrong() is > 0 and long n)
            {
                f.Wrong += n;
                bench.Fail($"{f.Arm}, {f.Shape}: {n} wrong words");
                return false;
            }
            return true;
        }

        /// <summary>The next units of a shape; every run starts somewhere else in the file.</summary>
        private DiskUnit[] Next(DiskShape shape, long bytes) => shape.Take(bytes, 37 * bench._turn++);

        private void Staged(string arm, DiskShape shape, IDiskReader reader, DiskTarget target, int runs, long bytes, string? label = null, int ring = 0)
        {
            Figure f = New(arm, label ?? shape.Name);
            using var path = new StagedPath(_gpu, reader, shape.UnitBytes, ring > 0 ? ring : shape.Ring);
            for (int r = 0; r < runs; r++)
            {
                DiskUnit[] units = Next(shape, bytes);
                target.Clear();
                Measure(f, units, () => path.Run(units, target, _ct), () => target.Wrong(units));
            }
            Print(f);
        }

        private void Storage(string arm, DiskShape shape, StoragePath path, DiskTarget target, int runs, long bytes, string? label = null, int depth = 0)
        {
            Figure f = New(arm, label ?? shape.Name);
            for (int r = 0; r < runs; r++)
            {
                DiskUnit[] units = Next(shape, bytes);
                target.Clear();
                long At(int i) => target.SlotOffset(i, shape.UnitBytes);
                bool right = Measure(f, units, () =>
                {
                    if (depth > 0)
                    {
                        path.RunAtDepth(units, target.Buffer.Resource, depth, At, _ct);
                    }
                    else
                    {
                        path.Run(units, target.Buffer.Resource, target.Slots(shape.UnitBytes), At, _ct);
                    }
                }, () => target.Wrong(units));
                if (!right)
                {
                    Diagnose($"{arm}, {f.Shape}, run {r + 1}", path, units, target, null);
                }
            }
            Print(f);
        }

        // --------------------------------------------------------- rates

        private void Rates()
        {
            using var target = new DiskTarget(_gpu, TargetBytes);
            Header($"rates: {_o.Runs} runs per arm");
            foreach (DiskShape shape in new[] { _experts, _load })
            {
                using (var reader = new BounceReader(scratch.Path, 4))
                {
                    Staged("bounce", shape, reader, target, _o.Runs, _bytes);
                    if (!reader.Unbuffered)
                    {
                        bench.Fail("bounce: the volume refused unbuffered reads, so this arm filled the page cache");
                    }
                }
                using (var reader = new DirectReader(scratch.Path, 4))
                {
                    Staged("direct", shape, reader, target, _o.Runs, _bytes);
                }
            }
            if (storage)
            {
                StorageRates(target);
            }
            Mapped(target);
            if (_o is { Quick: false, DebugLayer: false } && bench._figures.Where(f => f.Arm == "direct" && f.Shape is "experts" or "load").ToArray() is { Length: > 0 } direct)
            {
                long taken = direct.Sum(f => f.RamTaken) / MiB, read = direct.Sum(f => f.Bytes) / MiB;
                bench.Answer("direct reads leave the page cache alone (under 64 MiB)", taken < 64, $"{taken} MiB of RAM gone after {read} MiB read (other programs move this too)");
            }
        }

        private void StorageRates(DiskTarget target)
        {
            using StoragePath path = OpenForVram(target, false, out long vram);
            foreach (DiskShape shape in new[] { _experts, _load })
            {
                Storage("dstorage", shape, path, target, _o.Runs, _bytes);
            }
            bench._volumeJson["dstorageVramMiB"] = vram;
            bench.Answer("DirectStorage takes at most 16 MiB of VRAM", vram <= 16, $"{vram} MiB, CreateQueue1 (uncompressed only), staging {_o.StagingMib} MiB");
        }

        /// <summary>What CreateQueue takes, which sets decompression up. Last of all: the queues of a device share those
        /// buffers.</summary>
        private void DecompressionVram()
        {
            using var target = new DiskTarget(_gpu, TargetBytes);
            using StoragePath path = OpenForVram(target, true, out long vram);
            bench._volumeJson["dstorageVramMiBWithDecompression"] = vram;
            bench.Answer("VRAM of CreateQueue (with decompression)", null, $"{vram} MiB");
        }

        private StoragePath OpenForVram(DiskTarget target, bool decompression, out long vramMib)
        {
            long before = (long)_gpu.QueryVideoMemory().LocalUsage;
            StoragePath path = _session.Open(decompression: decompression);
            // One request first: buffers may be created with it.
            path.Run([_experts.Units[0]], target.Buffer.Resource, 1, _ => 0, _ct);
            vramMib = ((long)_gpu.QueryVideoMemory().LocalUsage - before) / MiB;
            return path;
        }

        /// <summary>The arms through the page cache: cold ones on ranges that were never read through it, each used once, then
        /// warm ones on what they left behind, then DirectStorage beside the mapping.</summary>
        private void Mapped(DiskTarget target)
        {
            using var path = new MappedPath(_gpu, pool, scratch.Path, _experts.UnitBytes, _experts.Ring);
            var random = new Random(7);
            long range = 0;
            DiskUnit[] warmExperts = [], warmLoad = [];
            foreach (bool experts in (bool[])[true, false])
            {
                foreach (bool prefetch in (bool[])[false, true])
                {
                    Figure f = New(prefetch ? "cold-prefetch" : "cold", experts ? "experts" : "load");
                    for (int r = 0; r < _o.Runs; r++, range += bench.ColdBytes)
                    {
                        double cached = path.CachedShare(range, bench.ColdBytes, 64, random);
                        if (cached > 0.05)
                        {
                            Console.WriteLine($"({f.Arm}, {f.Shape}, run {r + 1}: {cached:P0} of the pages were in memory already; not counted)");
                            continue;
                        }
                        DiskUnit[] units = (experts
                            ? DiskShape.Experts(range, bench.ColdBytes, bench._expert)
                            : DiskShape.Chunks("load", range, bench.ColdBytes, LoadChunk, LoadRing)).Units;
                        target.Clear();
                        Measure(f, units, () =>
                        {
                            if (prefetch)
                            {
                                path.Prefetch(units);
                            }
                            if (experts)
                            {
                                path.Experts(units, target, mapped: false, _ct);
                            }
                            else
                            {
                                path.Load(units, target, _ct);
                            }
                        }, () => target.Wrong(units));
                        if (experts)
                        {
                            warmExperts = [.. warmExperts, .. units];
                        }
                        else
                        {
                            warmLoad = [.. warmLoad, .. units];
                        }
                    }
                    if (f.Rates.Count > 0)
                    {
                        Print(f);
                    }
                }
            }
            foreach ((string shape, DiskUnit[] units) in new[] { ("experts", warmExperts), ("load", warmLoad) })
            {
                if (units.Length == 0)
                {
                    continue;
                }
                Figure f = New("warm", shape);
                for (int r = 0; r < _o.Runs; r++)
                {
                    path.Touch(units);
                    target.Clear();
                    Measure(f, units, () =>
                    {
                        if (shape == "experts")
                        {
                            path.Experts(units, target, mapped: true, _ct);
                        }
                        else
                        {
                            path.Load(units, target, _ct);
                        }
                    }, () => target.Wrong(units));
                }
                Print(f);
            }
            if (storage)
            {
                using var ds = _session.Open();
                foreach (DiskShape shape in new[] { _experts, _load })
                {
                    Storage("dstorage-mapped", shape, ds, target, _o.Runs, _bytes);
                }
            }
        }

        // --------------------------------------------------------- sweep, requests, latency

        private void Sweep()
        {
            using var target = new DiskTarget(_gpu, TargetBytes);
            Header("sweep: one run each");
            foreach (int depth in (int[])[1, 2, 8, 16, 32])
            {
                using var reader = new DirectReader(scratch.Path, depth, 1 << 20);
                Staged("direct", _load, reader, target, 1, _bytes, $"1 MiB reads, {depth} at once");
            }
            foreach (int kib in (int[])[64, 1024, 3072, 32768])
            {
                using var reader = new DirectReader(scratch.Path, 4, kib << 10);
                Staged("direct", _load, reader, target, 1, _bytes, $"{kib} KiB reads, 4 at once");
            }
            if (!storage)
            {
                return;
            }
            foreach (int kib in (int[])[64, 1024, 32768])
            {
                using var path = _session.Open(kib << 10);
                Storage("dstorage", _load, path, target, 1, _bytes, $"{kib} KiB requests, staging {_o.StagingMib} MiB");
            }
        }

        private void Requests()
        {
            const int size = 64 << 10;
            long bytes = (_o.Quick ? 256L : 4096L) * size;
            DiskShape small = DiskShape.Chunks("64 KiB", 0, scratch.Bytes, size, 1);
            using var target = new DiskTarget(_gpu, TargetBytes);
            Header($"requests: {bytes / size} reads of 64 KiB");
            foreach (int depth in (int[])[1, 8])
            {
                string label = $"64 KiB, {depth} at once";
                using (var reader = new DirectReader(scratch.Path, depth))
                {
                    Staged("direct", small, reader, target, 1, bytes, label, depth);
                }
                if (storage)
                {
                    using var path = _session.Open();
                    Storage("dstorage", small, path, target, 1, bytes, label, depth);
                }
                if (bench.Find("direct", label) is { } direct)
                {
                    static string Cost(Figure f) => $"{size / f.Rate / 1000:F0} us and {f.CpuPerGiB * size / GiB * 1e6:F0} us of CPU";
                    Figure? ds = bench.Find("dstorage", label);
                    bench.Answer($"cost of a request, {depth} at once", null, $"direct {Cost(direct)}{(ds is null ? "" : $", DirectStorage {Cost(ds)}")}");
                    if (ds is not null && depth == 1 && _o is { Quick: false, DebugLayer: false })
                    {
                        bench.Answer("a DirectStorage request takes at most twice a direct one", direct.Rate / ds.Rate <= 2, $"{direct.Rate / ds.Rate:F2}x");
                    }
                }
            }
        }

        private void Latency()
        {
            int count = _o.Quick ? 20 : 200;
            using var target = new DiskTarget(_gpu, TargetBytes);
            Console.WriteLine();
            Console.WriteLine($"### latency: one expert ({_experts.UnitBytes} bytes in three matrices) from the request to VRAM, {count} times");
            Console.WriteLine("| arm | p50 ms | p99 ms |");
            Console.WriteLine("|---|---|---|");
            var random = new Random(11);
            var json = new JsonObject();
            bench._volumeJson["latencyMs"] = json;
            void Time(string arm, Action<DiskUnit> one)
            {
                var ms = new List<double>();
                target.Clear();
                for (int i = 0; i < count; i++)
                {
                    _ct.ThrowIfCancellationRequested();
                    DiskUnit unit = _experts.Units[random.Next(_experts.Units.Length)];
                    long start = Stopwatch.GetTimestamp();
                    one(unit);
                    ms.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                    if (i % 20 == 0 && target.Wrong([unit]) > 0)
                    {
                        bench.Fail($"latency, {arm}: wrong bytes");
                    }
                }
                ms.Sort();
                Console.WriteLine($"| {arm} | {ms[count / 2]:F2} | {ms[count * 99 / 100]:F2} |");
                json[arm] = new JsonArray(ms[count / 2], ms[count * 99 / 100]);
            }
            void Reader(string arm, IDiskReader reader)
            {
                using var path = new StagedPath(_gpu, reader, _experts.UnitBytes, 1);
                Time(arm, unit =>
                {
                    path.ReadNow(unit, 0);
                    ulong fence = path.Copy(unit, 0, target.Buffer, 0);
                    _gpu.SubmitCopies();
                    _gpu.SpinUntilCopied(fence);
                });
            }
            using (var reader = new BounceReader(scratch.Path, 4))
            {
                Reader("bounce", reader);
            }
            using (var reader = new DirectReader(scratch.Path, 4))
            {
                Reader("direct", reader);
            }
            if (storage)
            {
                using var path = _session.Open();
                Time("dstorage", unit => path.Run([unit], target.Buffer.Resource, 1, _ => 0, _ct));
            }
        }

        // --------------------------------------------------------- system memory

        private void Ram()
        {
            Header("ram: experts into slots of system memory");
            const int slots = 64;
            void Reader(string arm, IDiskReader reader)
            {
                Figure f = New(arm, "ram");
                using var memory = new RamSlots(reader.SlotBytes(_experts.UnitBytes), slots);
                for (int r = 0; r < _o.Runs; r++)
                {
                    DiskUnit[] units = Next(_experts, _bytes);
                    memory.Clear();
                    Measure(f, units, () => memory.Run(reader, units, _experts.Ring, _ct), () => memory.Wrong(reader, units));
                }
                Print(f);
            }
            using (var reader = new BounceReader(scratch.Path, 4))
            {
                Reader("bounce", reader);
            }
            using (var reader = new DirectReader(scratch.Path, 4))
            {
                Reader("direct", reader);
            }
            if (storage)
            {
                Figure f = New("dstorage", "ram");
                using var memory = new RamSlots(_experts.UnitBytes, slots);
                using var path = _session.Open();
                for (int r = 0; r < _o.Runs; r++)
                {
                    DiskUnit[] units = Next(_experts, _bytes);
                    memory.Clear();
                    Measure(f, units, () => path.Run(units, null, slots, i => memory[i], _ct), () => memory.Wrong(null, units));
                }
                Print(f);
            }
            if (bench.Find("bounce", "ram") is { } today && bench.Find("direct", "ram") is { } direct && _o is { Quick: false, DebugLayer: false })
            {
                bench.Answer("ram: direct as fast as today's reader (97%) with less CPU", direct.Rate >= 0.97 * today.Rate && direct.CpuPerGiB < today.CpuPerGiB,
                    $"{direct.Rate / today.Rate:P0}, CPU {direct.CpuPerGiB / Math.Max(1e-6, today.CpuPerGiB):P0}");
            }
        }

        // --------------------------------------------------------- order

        private const int SlotBytes = 1 << 20;

        private void Order()
        {
            Console.WriteLine();
            Console.WriteLine($"### order: {_o.Rounds} rewrites of a slot right after its readers, rewrites beside readers, cancelled and failing reads");
            DiskShape mib = DiskShape.Chunks("1 MiB", 0, scratch.Bytes, SlotBytes, 1);
            using (var reader = new DirectReader(scratch.Path, 4))
            using (var path = new StagedPath(_gpu, reader, SlotBytes, 2))
            {
                After("direct", mib, (unit, round, slot, fence) =>
                {
                    // Read first, so that the copy is ready while the readers of the old bytes still run.
                    path.ReadNow(unit, round % 2);
                    ulong readers = fence();
                    _gpu.CopyAfter(readers);
                    path.Copy(unit, round % 2, slot, 0); // the next compute submission waits for it
                });
                Beside("direct", mib, (units, target) => path.Run(units, target, _ct));
                ReaderFaults(reader, mib);
            }
            if (!storage)
            {
                return;
            }
            using (var path = _session.Open())
            using (ID3D12Fence gate = device.Native.CreateFence())
            using (ID3D12Fence done = device.Native.CreateFence())
            using (var landed = new AutoResetEvent(false))
            {
                ulong value = 0;
                After("dstorage", mib, (unit, round, slot, fence) =>
                {
                    value++;
                    path.Queue.EnqueueAfter(path.Reads(unit, slot.Resource, 0).ToArray(), gate, value);
                    path.Queue.Signal(done, value);
                    path.Queue.Submit();
                    if (round % 8 == 0)
                    {
                        Thread.Sleep(5); // time for a write that does not wait
                    }
                    _gpu.Wait(fence());
                    gate.Signal(value);
                    if (done.CompletedValue < value)
                    {
                        done.SetEventOnCompletion(value, landed).CheckError();
                        if (!landed.WaitOne(TimeSpan.FromSeconds(10)))
                        {
                            throw new TimeoutException("dstorage: a read behind a fence did not land within 10 s");
                        }
                    }
                });
                Beside("dstorage", mib, (units, target) =>
                    path.Run(units, target.Buffer.Resource, target.Slots(SlotBytes), i => target.SlotOffset(i, SlotBytes), _ct));
                StorageFaults(path.Queue, path.File, mib.Units[5], "dstorage");
            }
        }

        /// <summary>A slot holds X; kernels read it; then Y goes in, after them; a kernel after that must see Y, and the first
        /// ones X. <paramref name="write"/> gets the call that submits the readers and returns their fence.</summary>
        private void After(string arm, DiskShape shape, Action<DiskUnit, int, GpuBuffer, Func<ulong>> write)
        {
            using GpuBuffer slot = _gpu.CreateBuffer(SlotBytes, GpuBufferKind.Device, "slot");
            using GpuBuffer x = Reference(shape.Units[1]), y = Reference(shape.Units[^1]);
            using var comparer = new GpuComparer(_gpu, 2);
            _gpu.Copy(slot, x);
            _gpu.Flush("slot");
            for (int round = 0; round < _o.Rounds; round++)
            {
                _ct.ThrowIfCancellationRequested();
                bool toY = round % 2 == 0;
                write(toY ? shape.Units[^1] : shape.Units[1], round, slot, () =>
                {
                    for (int i = 0; i < 32; i++)
                    {
                        comparer.Compare(slot, toY ? x : y, 0);
                    }
                    return _gpu.Submit("readers of the old bytes");
                });
                comparer.Compare(slot, toY ? y : x, 1);
                _gpu.Submit("reader of the new bytes");
            }
            (long early, _) = comparer.Read(0, 1);
            (long late, _) = comparer.Read(1, 1);
            Console.WriteLine($"- {arm}: {_o.Rounds} rewrites after the slot's readers: {early} words too early, {late} too late");
            if (early + late > 0)
            {
                bench.Fail($"order, {arm}: {early} words were written too early, {late} read too early");
            }
        }

        private GpuBuffer Reference(DiskUnit unit)
        {
            GpuBuffer b = _gpu.CreateBuffer(SlotBytes, GpuBufferKind.Device, "reference");
            var bytes = new byte[SlotBytes];
            fixed (byte* p = bytes)
            {
                DiskPattern.Fill(p, unit.Extents[0].Offset, SlotBytes);
            }
            _gpu.Upload(b, bytes);
            return b;
        }

        /// <summary>Sixteen slots of a buffer are rewritten over and over while kernels read its other sixteen.</summary>
        private void Beside(string arm, DiskShape shape, Action<DiskUnit[], DiskTarget> write)
        {
            const int half = 16;
            int batches = Math.Max(2, _o.Rounds / half);
            // The path sees a target of the first half only; the second half is read.
            using var target = new DiskTarget(_gpu, 2 * half * SlotBytes);
            using GpuBuffer quiet = _gpu.CreateBuffer(half * SlotBytes, GpuBufferKind.Device, "quiet");
            using var comparer = new GpuComparer(_gpu, 1);
            target.Clear();
            write(shape.Take(2 * half * SlotBytes, 0), target);
            _gpu.Copy(quiet, target.Buffer.Slice(half * SlotBytes, half * SlotBytes));
            _gpu.Flush("quiet half");
            DiskUnit[] last = [];
            for (int b = 0; b < batches; b++)
            {
                _ct.ThrowIfCancellationRequested();
                for (int i = 0; i < 16; i++)
                {
                    comparer.Compare(target.Buffer.Slice(half * SlotBytes, half * SlotBytes), quiet, 0);
                }
                _gpu.Submit("readers of the other slots");
                last = shape.Take(half * SlotBytes, 40 + b * half);
                write(last, target);
            }
            (long disturbed, _) = comparer.Read();
            long wrong = target.Wrong(last);
            Console.WriteLine($"- {arm}: {batches * half} slots rewritten beside readers of other slots: {disturbed} words of the others changed, {wrong} of the last ones wrong");
            if (disturbed + wrong > 0)
            {
                bench.Fail($"beside, {arm}: {disturbed} words of slots nobody wrote changed, {wrong} written ones wrong");
            }
        }

        private void ReaderFaults(DirectReader reader, DiskShape shape)
        {
            using var memory = new RamSlots(reader.SlotBytes(SlotBytes), 64);
            string said = DiskUploadBench.ReaderFaults(reader, shape, memory, scratch.Bytes);
            Console.WriteLine($"- direct: {said}");
        }

        private void StorageFaults(DirectStorage.Queue queue, DirectStorage.StorageFile file, DiskUnit good, string arm)
        {
            using var memory = new RamSlots(SlotBytes, 2);
            string said = DiskUploadBench.StorageFaults(queue, file, scratch.Path, good, memory, _o.StagingMib);
            Console.WriteLine($"- {arm}: {said}");
        }

        // --------------------------------------------------------- repeat, diagnosis

        /// <summary>The two sweep arms whose bytes were wrong on a busy machine, over and over, by every lifetime of the queue,
        /// checked right after the completion. Wrong bytes of "resize" are the known fault and do not fail the run. It comes
        /// last, because nothing in the process can be trusted after it.</summary>
        private void Repeat()
        {
            Console.WriteLine();
            Console.WriteLine($"### repeat: {_o.Repeat} times 128 MiB by requests of 1 and of 32 MiB per variant, staging {_o.StagingMib} MiB{(_o.CpuLoad > 0 ? $", CPU load of {_o.CpuLoad} threads" : "")}");
            if (!storage)
            {
                Console.WriteLine("Left out: DirectStorage is not loaded.");
                return;
            }
            using var target = new DiskTarget(_gpu, TargetBytes);
            var json = new JsonObject();
            bench._volumeJson["repeat"] = json;
            var rows = new List<string>();
            foreach ((string name, string what) in Lifetimes)
            {
                if (_o.Variants.Contains(name))
                {
                    Console.WriteLine($"{name}: {what}");
                    rows.Add(Variant(name, target, json));
                }
            }
            Console.WriteLine();
            Console.WriteLine("| variant | runs | queues made | wrong | runs with over 8192 page faults | of them wrong |");
            Console.WriteLine("|---|---|---|---|---|---|");
            rows.ForEach(Console.WriteLine);
        }

        private string Variant(string name, DiskTarget target, JsonObject json)
        {
            int runs = 0, bad = 0, faulted = 0, badFaulted = 0;
            if (name == "resize")
            {
                _session.Dispose(); // the size cannot be set while a queue lives
            }
            for (int i = 0; i < 2 * _o.Repeat && bad < 3; i++)
            {
                _ct.ThrowIfCancellationRequested();
                if (name == "resize" && DirectStorage.SetStagingBufferSize((uint)_o.StagingMib << 20) is < 0 and int hr)
                {
                    throw new DirectStorageException("SetStagingBufferSize", hr);
                }
                int mib = i % 2 == 0 ? 1 : 32;
                using StoragePath path = _session.Open(mib << 20, ownQueue: name != "one-queue");
                DiskUnit[] units = Next(_load, 128 * MiB);
                target.Clear();
                uint before = SystemMemory.PageFaults();
                long start = Stopwatch.GetTimestamp();
                path.Run(units, target.Buffer.Resource, target.Slots(_load.UnitBytes), n => target.SlotOffset(n, _load.UnitBytes), _ct);
                double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                uint faults = unchecked(SystemMemory.PageFaults() - before);
                DiskMismatch found = target.Inspect(units, scratch.Bytes);
                bool many = faults > 8192;
                (runs, faulted) = (runs + 1, faulted + (many ? 1 : 0));
                if (many || found.Wrong > 0)
                {
                    Console.WriteLine($"- {name}, run {i + 1}, {mib} MiB requests: {ms:F0} ms, {faults} page faults, {found}");
                }
                if (found.Wrong > 0)
                {
                    (bad, badFaulted) = (bad + 1, badFaulted + (many ? 1 : 0));
                    if (name != "resize")
                    {
                        bench.Fail($"repeat, {name}, run {i + 1}, {mib} MiB requests: {found.Wrong} wrong words");
                    }
                    if (bad == 1)
                    {
                        Diagnose($"{name}, run {i + 1}, {mib} MiB requests", path, units, target, found);
                    }
                }
            }
            int queues = name == "one-queue" ? 1 : runs;
            json[name] = new JsonObject
            {
                ["runs"] = runs, ["queues"] = queues, ["wrong"] = bad, ["manyFaults"] = faulted, ["wrongWithManyFaults"] = badFaulted,
            };
            return $"| {name} | {runs} | {queues} | {bad} | {faulted} | {badFaulted} |";
        }

        /// <summary>After a mismatch: were the bytes late, was a failure not reported, is the check wrong, or did other bytes
        /// arrive? Leaves the queue as it is and the destination overwritten.</summary>
        private void Diagnose(string what, StoragePath path, DiskUnit[] units, DiskTarget target, DiskMismatch? first)
        {
            var said = new List<string>();
            void Say(string line)
            {
                said.Add(line);
                Console.WriteLine($"  {line}");
            }
            long since = Stopwatch.GetTimestamp();
            first ??= target.Inspect(units, scratch.Bytes);
            Say($"looked at again: {first}");
            foreach (string word in first.First(scratch.Bytes))
            {
                Say(word);
            }
            // The run has already thrown for a failed status and for a record with failures, so this is about later ones.
            string Record()
            {
                (uint failures, int hr, int command) = path.Queue.TakeErrors();
                return failures == 0 ? "empty" : $"{failures} failures, first 0x{(uint)hr:X8}, command type {command}";
            }
            Say($"{path.Batched} batches complete with S_OK or another success; error record now: {Record()}");
            Say($"device removed reason: 0x{(uint)device.Native.DeviceRemovedReason.Code:X8}");
            DiskMismatch later = first;
            foreach (int wait in (int[])[100, 1000, 4000])
            {
                if (later.Wrong == 0)
                {
                    break;
                }
                Thread.Sleep(wait);
                later = target.Inspect(units, scratch.Bytes);
                Say($"{Stopwatch.GetElapsedTime(since).TotalSeconds:F1} s later: {later}");
            }

            // The check itself: the file by a direct read into RAM, those bytes by the engine's upload into the same slot.
            int index = first.FirstUnit < units.Length ? first.FirstUnit : units.Length - 1;
            DiskUnit unit = units[index];
            using var reader = new DirectReader(scratch.Path, 4);
            using var memory = new RamSlots(reader.SlotBytes(unit.Bytes), 1);
            reader.Wait(reader.Start(unit, memory[0]));
            long file = RamSlots.WrongIn(reader, memory[0], unit);
            foreach ((int from, int to, int bytes) in reader.Parts(unit))
            {
                _gpu.Upload(target.Buffer, new ReadOnlySpan<byte>((byte*)memory[0] + from, bytes), (ulong)(target.SlotOffset(index, unit.Bytes) + to));
            }
            _gpu.Flush("diagnosis");
            long check = target.WrongAt(unit, target.SlotOffset(index, unit.Bytes));
            Say($"control, unit {index}: {file} wrong words in the file read directly, {check} after the engine uploaded them to the same slot");

            // Again through the same queue: is the state permanent?
            string again;
            try
            {
                target.Clear();
                path.Run(units, target.Buffer.Resource, target.Slots(units[0].Bytes), i => target.SlotOffset(i, units[0].Bytes), _ct);
                again = target.Inspect(units, scratch.Bytes).ToString();
            }
            catch (Exception e) when (IsExpected(e))
            {
                again = $"{e.GetType().Name}: {e.Message}";
            }
            Say($"the same reads again on the same queue: {again}");

            string cause = file > 0 ? "the scratch file itself is wrong"
                : check > 0 ? "the check is at fault: bytes known to be right read back wrong"
                : first.Wrong == 0 ? "right at the second look: completion was reported early, or the first readback was stale"
                : later.Wrong < first.Wrong ? "the bytes arrived after completion was reported"
                : first.Untouched == first.Wrong ? "nothing was ever written, yet completion was reported without an error"
                : first.Zero == first.Wrong ? "zeros were copied: the staging buffer the GPU read is not the one the file went to"
                : first.Elsewhere == first.Wrong ? "bytes of another place in the file were copied: a staging buffer reused too early, or a wrong offset"
                : "mixed: see the words above";
            Say($"=> {cause}");
            if (bench._volumeJson["diagnoses"] is not JsonArray all)
            {
                bench._volumeJson["diagnoses"] = all = [];
            }
            all.Add(new JsonObject { ["run"] = what, ["cause"] = cause, ["said"] = new JsonArray(said.Select(s => (JsonNode)s).ToArray()) });
        }

        // --------------------------------------------------------- opt-in

        /// <summary>One read whose buffer is VRAM behind resizable BAR. Expected to be refused: the pages are a device's.</summary>
        private void ProbeVram()
        {
            string result;
            if (!_gpu.Caps.GpuUploadHeap)
            {
                result = "the adapter has no GPU upload heap";
            }
            else
            {
                try
                {
                    using UploadBuffer vram = device.Create(UploadForm.All[0], 1 << 20, "vram-read");
                    using var reader = new DirectReader(scratch.Path, 1);
                    var unit = new DiskUnit([new DiskExtent(4096, 64 << 10, 0)]);
                    object read = reader.Start(unit, (nint)vram.Buffer.MappedPointer);
                    result = reader.Finished(read) is { } e ? $"refused: {e.Message} (0x{(uint)e.HResult:X8})"
                        : $"accepted, {DiskTarget.WrongIn(vram.Buffer.MappedPointer, unit)} wrong words";
                }
                catch (Exception e) when (IsExpected(e))
                {
                    result = $"{e.GetType().Name}: {e.Message}";
                }
            }
            Console.WriteLine($"Probe, a disk read straight into VRAM: {result}.");
            bench._volumeJson["vramReadProbe"] = result;
        }
    }

    /// <summary>Slots of system memory that readers fill in turn.</summary>
    private sealed class RamSlots : IDisposable
    {
        private readonly byte* _memory;
        private readonly int _slots;
        private readonly long _stride;

        public RamSlots(int slotBytes, int slots)
        {
            (_slots, _stride) = (slots, (slotBytes + 4095L) & ~4095L);
            _memory = (byte*)NativeMemory.AlignedAlloc((nuint)(_stride * slots), 4096);
            Clear();
        }

        /// <summary>The slot of unit <paramref name="i"/>.</summary>
        public nint this[int i] => (nint)(_memory + i % _slots * _stride);

        public void Clear() => NativeMemory.Fill(_memory, (nuint)(_stride * _slots), 0xA5);

        public void Run(IDiskReader reader, DiskUnit[] units, int outstanding, CancellationToken ct)
        {
            var reads = new Queue<object>();
            outstanding = Math.Min(outstanding, _slots);
            try
            {
                for (int i = 0; i < units.Length; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    if (reads.Count == outstanding)
                    {
                        reader.Wait(reads.Dequeue());
                    }
                    reads.Enqueue(reader.Start(units[i], this[i]));
                }
                while (reads.TryDequeue(out object? read))
                {
                    reader.Wait(read);
                }
            }
            finally
            {
                while (reads.TryDequeue(out object? read))
                {
                    try
                    {
                        reader.Wait(read);
                    }
                    catch (IOException)
                    {
                        // The first failure is already on its way.
                    }
                }
            }
        }

        /// <summary>Wrong 64-bit words in the units written last. <paramref name="reader"/> null: a unit lies in its slot in
        /// one piece.</summary>
        public long Wrong(IDiskReader? reader, DiskUnit[] units)
        {
            long wrong = 0;
            for (int i = Math.Max(0, units.Length - _slots); i < units.Length; i++)
            {
                wrong += WrongIn(reader, this[i], units[i]);
            }
            return wrong;
        }

        public static long WrongIn(IDiskReader? reader, nint slot, DiskUnit unit)
        {
            long wrong = 0;
            foreach ((int from, int to, int bytes) in reader?.Parts(unit) ?? [(0, 0, unit.Bytes)])
            {
                foreach (DiskExtent e in unit.Extents.Where(e => e.To >= to && e.To < to + bytes))
                {
                    wrong += DiskPattern.Wrong((byte*)slot + from + (e.To - to), e.Offset, e.Bytes);
                }
            }
            return wrong;
        }

        public void Dispose() => NativeMemory.AlignedFree(_memory);
    }

    /// <summary>Prefetch reads that are cancelled and a read past the end of the file, each followed by a good read. Throws when
    /// the reader is not usable afterwards.</summary>
    private static string ReaderFaults(DirectReader reader, DiskShape shape, RamSlots memory, long fileBytes)
    {
        object[] prefetch = Enumerable.Range(0, 64).Select(i => reader.Start(shape.Units[i % shape.Units.Length], memory[i])).ToArray();
        reader.Cancel();
        int cancelled = prefetch.Count(p => reader.Finished(p) is not null);
        void Good(string after)
        {
            DiskUnit unit = shape.Units[5 % shape.Units.Length];
            reader.Wait(reader.Start(unit, memory[0]));
            if (RamSlots.WrongIn(reader, memory[0], unit) > 0)
            {
                throw new InvalidDataException($"direct: wrong bytes after {after}");
            }
        }
        Good("a cancellation");
        Exception end = reader.Finished(reader.Start(new DiskUnit([new DiskExtent(fileBytes - 4096, 8192, 0)]), memory[1])) ??
            throw new InvalidDataException("direct: a read past the end of the file did not fail");
        Good("a failed read");
        return $"{cancelled} of 64 reads cancelled; past the end: {end.GetType().Name}; the reader works after both";
    }

    private static string StorageFaults(DirectStorage.Queue queue, DirectStorage.StorageFile file, string path, DiskUnit good, RamSlots memory, int stagingMib)
    {
        DiskExtent e = good.Extents[0];
        var read = new DirectStorage.Read(file, e.Offset, (uint)e.Bytes, null, memory[0]);
        void Good(string after)
        {
            NativeMemory.Fill((void*)memory[0], (nuint)e.Bytes, 0xA5);
            queue.Enqueue(read);
            queue.Wait(queue.EndBatch(), StoragePath.Timeout);
            if (DiskPattern.Wrong((byte*)memory[0], e.Offset, e.Bytes) > 0)
            {
                throw new InvalidDataException($"dstorage: wrong bytes after {after}");
            }
        }
        string Bad(string what, in DirectStorage.Read r)
        {
            queue.Enqueue(r);
            int hr = queue.Result(queue.EndBatch(), StoragePath.Timeout);
            queue.TakeErrors();
            if (hr >= 0)
            {
                throw new InvalidDataException($"dstorage: {what} did not fail");
            }
            Good(what);
            return $"{what}: 0x{(uint)hr:X8}";
        }
        for (int i = 0; i < 64; i++)
        {
            queue.Enqueue(read with { To = memory[1], Tag = 1 });
        }
        uint prefetch = queue.EndBatch();
        queue.Cancel(1);
        int cancelled = queue.Result(prefetch, StoragePath.Timeout);
        queue.TakeErrors();
        Good("a cancellation");
        long length = new FileInfo(path).Length;
        var said = new List<string>
        {
            $"64 reads cancelled (batch 0x{(uint)cancelled:X8})",
            Bad("past the end", read with { Offset = length - 4096, Bytes = 8192 }),
        };
        // Larger than the staging buffer. It must fail before it writes; the destination is VRAM only in the real use.
        if ((long)stagingMib << 20 < length)
        {
            uint bytes = ((uint)stagingMib << 20) + 4096;
            byte* large = (byte*)NativeMemory.AlignedAlloc(bytes, 4096);
            try
            {
                queue.Enqueue(read with { Offset = 0, Bytes = bytes, To = (nint)large });
                int hr = queue.Result(queue.EndBatch(), StoragePath.Timeout);
                queue.TakeErrors();
                Good("a request larger than the staging buffer");
                said.Add($"larger than the staging buffer: {(hr < 0 ? $"0x{(uint)hr:X8}" : "accepted (memory destination)")}");
            }
            finally
            {
                NativeMemory.AlignedFree(large);
            }
        }
        using (var closed = new DirectStorage.StorageFile(path))
        {
            closed.Close();
            said.Add(Bad("closed file", read with { File = closed }));
        }
        return string.Join("; ", said) + "; the queue works after each";
    }
}
