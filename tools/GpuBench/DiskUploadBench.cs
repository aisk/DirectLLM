using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using SharpGen.Runtime;

/// <summary>Spike: from the disk to VRAM, is there a faster or cheaper way than today's? Arms:
///   warm      the page cache holds the file: memcpy into staging, copy queue (the bound the others compete with)
///   cold      the same mapping when the file is not cached; cold-prefetch asks for the pages first
///   bounce    today's unbuffered reader: bounce buffer, memcpy into staging, copy queue
///   direct    unbuffered reads straight into the mapped staging buffer, copy queue: no memcpy
///   dstorage  DirectStorage 1.4, uncompressed, file to buffer; dstorage-mapped: while the process maps the file
/// in two shapes, experts (three matrices, 32 staging buffers) and load (32 MiB chunks). Checks, in order:
///   rates     GB/s, CPU time, RAM and page faults of every arm, every byte that arrives compared
///   sweep     direct and dstorage by request size, direct by outstanding reads, dstorage by staging size
///   requests  4096 reads of 64 KiB, one and eight at a time: what a request costs
///   latency   one expert, from the request to its last byte in VRAM
///   ram       the same reads into system memory (the RAM arena's case)
///   repeat    only when named: 128 MiB through DirectStorage over and over, by several lifetimes of its queue, to find what
///             gave zeros instead of data on a busy machine
///   order     slots rewritten while the GPU reads them or their neighbours; cancelled and failing reads
/// A scratch file is written per volume (at most 2 GiB, unbuffered; 20 GiB stay free) and deleted at the end, also after
/// Ctrl+C; what a killed run left is deleted by the next one. Model files are only read, and only for their sizes.
/// Options: --file MODEL.gguf (its experts' sizes, and its folder is the default for the scratch file)  --scratch DIR
///   (once per volume to test, only folders on a drive letter; default the model's folder or the temp folder)  --quick
///   --debug-layer (checks states; its times mean nothing)  --json PATH  --only rates,...  --runs 3  --rounds 1000 (of
///   order)  --scratch-mib 2048 (or less)  --no-dstorage  --adapter N  --clean: delete leftovers and stop
///   --cpu-load N: a second process keeps N threads and the memory manager busy meanwhile  --repeat 45 (of
///   repeat, two reads each per variant)  --variants one-queue,size-once,resize (of repeat; default
///   all)  --staging-mib 128 (DirectStorage's, one size per process: compare sizes by several runs)
///   --probe-vram-read: also try one read straight into VRAM behind resizable BAR (never needed for a report)
///   --dry-run: what would be read and written; touches neither the GPU nor the disk's data
///   --self-test: files and readers with a scratch file of 16 MiB, without a GPU.
/// Exit code: 0 the checks ran and every byte was right (the verdict may still be no), 1 a check failed, 2 stopped early or
/// refused to start.</summary>
internal sealed unsafe partial class DiskUploadBench
{
    private const long MiB = 1L << 20, GiB = 1L << 30;
    private const int LoadChunk = 32 << 20, LoadRing = 4;
    private static readonly string[] Checks = ["rates", "sweep", "requests", "latency", "ram", "order"];

    /// <summary>One expert of Qwen3-30B-A3B at Q4_K: gate, up, down.</summary>
    private static readonly int[] DefaultExpert = [884_736, 884_736, 884_736];

    private sealed record Options
    {
        public HashSet<string> Only = [.. Checks];
        public string? File, Json;
        public List<string> Scratch = [];
        public int Runs = 3, Rounds = 1000, ScratchMib = 2048, Adapter = -1, Repeat = 45, CpuLoad, LoadChild, StagingMib = 128;
        public HashSet<string> Variants = [.. Lifetimes.Select(l => l.Name)];
        public bool Quick, DebugLayer, DryRun, SelfTest, Clean, NoStorage, ProbeVram;
    }

    /// <summary>What an arm did in one shape, over its runs.</summary>
    private sealed class Figure(string arm, string shape)
    {
        public readonly string Arm = arm, Shape = shape;
        public readonly List<double> Rates = [];
        public double CpuSeconds;
        public long Bytes, RamTaken, Faults, Wrong;

        public double Rate => Rates.Order().ElementAt(Rates.Count / 2);

        public double CpuPerGiB => CpuSeconds / ((double)Bytes / GiB);
    }

    private readonly Options _o;
    private readonly CancellationToken _ct;
    private readonly DebugLog _log = new();
    private readonly JsonObject _json = [];
    private readonly List<string> _failures = [];

    // The volume under test.
    private readonly List<Figure> _figures = [];
    private readonly List<(string Question, string Answer, bool? Passed)> _answers = [];
    private JsonObject _volumeJson = [];
    private int[] _expert = DefaultExpert;
    private int _turn;

    private DiskUploadBench(Options o, CancellationToken ct) => (_o, _ct) = (o, ct);

    public static int Run(string[] args)
    {
        Options o;
        try
        {
            o = Parse(args);
        }
        catch (Exception e) when (e is ArgumentException or FormatException or OverflowException)
        {
            Console.Error.WriteLine(e.Message);
            return 2;
        }
        if (o.LoadChild > 0)
        {
            return CpuLoad.RunChild(o.LoadChild);
        }
        using var stop = new CancellationTokenSource();
        using var finished = new ManualResetEventSlim();
        void Signal(PosixSignalContext context)
        {
            context.Cancel = true;
            Console.Error.WriteLine("Stopping: the scratch file is deleted first.");
            stop.Cancel();
            if (context.Signal is PosixSignal.SIGHUP or PosixSignal.SIGTERM)
            {
                finished.Wait(4500); // Windows ends the process when this returns
            }
        }
        PosixSignalRegistration[] signals = new[] { PosixSignal.SIGINT, PosixSignal.SIGQUIT, PosixSignal.SIGTERM, PosixSignal.SIGHUP }
            .Select(s => PosixSignalRegistration.Create(s, Signal)).ToArray();
        try
        {
            return new DiskUploadBench(o, stop.Token).RunAll();
        }
        finally
        {
            finished.Set();
            foreach (PosixSignalRegistration s in signals)
            {
                s.Dispose();
            }
        }
    }

    private static Options Parse(string[] args)
    {
        var o = new Options();
        bool runs = false, rounds = false, mib = false;
        for (int i = 0; i < args.Length; i++)
        {
            string option = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{option} needs a value");
            int Number(int min, int max) => int.Parse(Next(), CultureInfo.InvariantCulture) is int n && n >= min && n <= max
                ? n : throw new ArgumentException($"{option}: {min} to {max}");
            switch (option)
            {
                case "disk-upload": break;
                case "--only":
                    o.Only = Next().Split(',').ToHashSet();
                    if (o.Only.FirstOrDefault(s => s != "repeat" && !Checks.Contains(s)) is string bad)
                    {
                        throw new ArgumentException($"--only {bad}: expected {string.Join(", ", Checks)}, repeat");
                    }
                    break;
                case "--file": o.File = DiskVolume.CheckPath(Next()); break;
                case "--scratch": o.Scratch.Add(Next()); break;
                case "--json": o.Json = Next(); break;
                case "--runs": (o.Runs, runs) = (Number(1, 9), true); break;
                case "--rounds": (o.Rounds, rounds) = (Number(1, 100_000), true); break;
                case "--scratch-mib": (o.ScratchMib, mib) = (Number(256, (int)(DiskScratch.MaxBytes / MiB)), true); break;
                case "--repeat": o.Repeat = Number(1, 100_000); break;
                case "--staging-mib": o.StagingMib = Number(32, 1024); break;
                case "--variants":
                    o.Variants = Next().Split(',').ToHashSet();
                    if (o.Variants.FirstOrDefault(v => !Lifetimes.Any(l => l.Name == v)) is string unknown)
                    {
                        throw new ArgumentException($"--variants {unknown}: expected {string.Join(", ", Lifetimes.Select(l => l.Name))}");
                    }
                    break;
                case "--cpu-load": o.CpuLoad = Number(1, 256); break;
                case CpuLoad.ChildOption: o.LoadChild = Number(1, 256); break;
                case "--adapter": o.Adapter = Number(-1, 64); break;
                case "--quick": o.Quick = true; break;
                case "--debug-layer": o.DebugLayer = true; break;
                case "--no-dstorage": o.NoStorage = true; break;
                case "--probe-vram-read": o.ProbeVram = true; break;
                case "--dry-run": o.DryRun = true; break;
                case "--self-test": o.SelfTest = true; break;
                case "--clean": o.Clean = true; break;
                default: throw new ArgumentException($"disk-upload: unknown argument {option}");
            }
        }
        if (o.File is not null && !File.Exists(o.File))
        {
            throw new ArgumentException($"--file {o.File}: no such file");
        }
        if (o.Scratch.Count == 0)
        {
            o.Scratch.Add(o.File is not null ? Path.GetDirectoryName(o.File)! : Path.GetTempPath());
        }
        if (o.Scratch.Count > 1 && o.Only.Contains("repeat") && o.Variants.Contains("resize"))
        {
            throw new ArgumentException("--only repeat: \"resize\" spoils the process for a second volume; name one, or leave it out by --variants");
        }
        if (o.Quick)
        {
            (o.Runs, o.Rounds, o.ScratchMib) = (runs ? o.Runs : 1, rounds ? o.Rounds : 100, mib ? o.ScratchMib : 512);
        }
        // Every cold run needs a part of the file of its own, with at least one load chunk in it.
        if (o.ScratchMib / (4 * o.Runs) < 40)
        {
            throw new ArgumentException($"--scratch-mib: at least {160 * o.Runs} for {o.Runs} runs");
        }
        return o;
    }

    private long FigureBytes(double gbPerSecond) =>
        _o.Quick ? 128 * MiB : Math.Clamp((long)(gbPerSecond * 2e9), 512 * MiB, 4 * GiB);

    /// <summary>Bytes of a range of the scratch file that one cold run uses up: each range is read through the page cache
    /// once.</summary>
    private long ColdBytes => (long)_o.ScratchMib / (4 * _o.Runs) * MiB;

    private int RunAll()
    {
        List<DiskVolume> volumes = [];
        try
        {
            foreach (string folder in _o.Scratch)
            {
                DiskVolume v = DiskVolume.Of(folder);
                if (volumes.Any(o => o.Letter == v.Letter))
                {
                    throw new ArgumentException($"--scratch: {v.Letter} is named twice; one folder per volume");
                }
                volumes.Add(v);
            }
            if (_o.Clean)
            {
                foreach (DiskVolume v in volumes)
                {
                    Console.WriteLine($"{v.Folder}: {(DiskScratch.Clean(v.Folder) ? "leftovers deleted" : "nothing to delete")}");
                }
                return 0;
            }
            if (_o.File is not null)
            {
                _expert = ExpertOf(_o.File);
            }
        }
        catch (Exception e) when (IsExpected(e))
        {
            Console.Error.WriteLine(e.Message);
            return 2;
        }
        if (_o.DryRun)
        {
            return DryRun(volumes);
        }
        if (volumes.FirstOrDefault(v => v.Refused is not null) is { } external)
        {
            Console.Error.WriteLine($"{external.Refused}: name a folder on an internal disk.");
            return 2;
        }
        foreach (DiskVolume v in volumes.Where(v => v.Warning is not null))
        {
            Console.WriteLine($"Note: {v.Warning}.");
        }
        if (_o.SelfTest)
        {
            return SelfTest(volumes[0]);
        }
        bool stopped = false;
        var perVolume = new JsonArray();
        (_json["spike"], _json["date"], _json["quick"], _json["debugLayer"]) = ("disk-upload", DateTime.UtcNow.ToString("O"), _o.Quick, _o.DebugLayer);
        _json["expertBytes"] = new JsonArray(_expert.Select(b => (JsonNode)b).ToArray());
        _json["volumes"] = perVolume;
        try
        {
            using CpuLoad? load = _o.CpuLoad > 0 ? new CpuLoad(_o.CpuLoad) : null;
            using var pool = new CpuThreadPool(CpuThreadPool.DefaultThreads);
            using UploadDevice device = new(_o.Adapter, _o.DebugLayer, _log);
            GpuDevice gpu = device.Gpu;
            SystemMemory.Info ram = SystemMemory.Query();
            Console.WriteLine($"# disk to VRAM spike: {gpu.AdapterName}, driver {gpu.DriverVersion}, {Environment.OSVersion.VersionString}, " +
                              $"{pool.Threads} CPU threads{(gpu.DebugLayerActive ? ", DEBUG LAYER (times mean nothing)" : "")}{(_o.Quick ? ", quick" : "")}");
            Console.WriteLine($"RAM {(long)ram.Available / MiB} MiB available of {(long)ram.Total / MiB}; experts of {string.Join(" + ", _expert)} bytes");
            (_json["adapter"], _json["driver"], _json["os"]) = (gpu.AdapterName, gpu.DriverVersion, Environment.OSVersion.VersionString);
            (_json["threads"], _json["ramMiB"], _json["uma"]) = (pool.Threads, (long)ram.Total / MiB, gpu.Caps.Uma);
            string why = "switched off by --no-dstorage";
            bool storage = !_o.NoStorage && DirectStorage.TryLoad(out why);
            Console.WriteLine(storage ? "DirectStorage 1.4: loaded, telemetry off." : $"DirectStorage: left out, {why}.");
            _json["directStorage"] = storage ? "loaded" : why;
            if (_o.DebugLayer && !gpu.DebugLayerActive)
            {
                Console.Error.WriteLine("The D3D12 debug layer is not installed (Windows optional feature \"Graphics Tools\").");
                return 2;
            }
            if ((long)ram.Available < 2 * GiB)
            {
                Console.Error.WriteLine("Less than 2 GiB of RAM available: close something first.");
                return 2;
            }
            device.Need((ulong)(TargetBytes + 512 * MiB), "disk-upload");
            foreach (DiskVolume v in volumes)
            {
                _figures.Clear();
                _answers.Clear();
                _volumeJson = [];
                perVolume.Add(_volumeJson);
                stopped |= !Volume(v, device, pool, storage);
                _ct.ThrowIfCancellationRequested();
            }
        }
        catch (OperationCanceledException)
        {
            Console.WriteLine("STOPPED by the user.");
            stopped = true;
        }
        catch (Exception e) when (IsExpected(e))
        {
            Console.Error.WriteLine($"cannot run: {e.Message}");
            _json["error"] = e.Message;
            stopped = true;
        }
        Console.WriteLine();
        Console.WriteLine(_failures.Count > 0 ? $"{_failures.Count} FAILURES." : stopped ? "Not complete." : "Every check that ran passed.");
        _json["failures"] = new JsonArray(_failures.Select(f => (JsonNode)f).ToArray());
        _json["complete"] = !stopped;
        if (_o.Json is not null)
        {
            File.WriteAllText(_o.Json, _json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
            Console.WriteLine($"JSON: {Path.GetFullPath(_o.Json)}");
        }
        return _failures.Count > 0 ? 1 : stopped ? 2 : 0;
    }

    private static bool IsExpected(Exception e) => e is IOException or UnauthorizedAccessException or ArgumentException or
        InvalidOperationException or NotSupportedException or TimeoutException or SharpGenException or DirectStorageException or
        NotEnoughMemoryException or OutOfVideoMemoryException or OutOfMemoryException or InvalidDataException or AggregateException;

    /// <summary>The sizes of the model's expert matrices; the default ones for a model without experts.</summary>
    private static int[] ExpertOf(string path)
    {
        using var file = GgufFile.Open(path);
        int[] sizes = new[] { "gate", "up", "down" }.Select(n => file.Tensors.FirstOrDefault(t => t.Name.EndsWith($".ffn_{n}_exps.weight")))
            .Where(t => t is not null).Select(t => (int)(t!.ByteSize / t.Ne(2) / 8 * 8)).ToArray();
        return sizes.Length == 3 && sizes.All(s => s is > 4096 and < (16 << 20)) ? sizes : DefaultExpert;
    }

    // ------------------------------------------------------------- the plan, without doing it

    private int DryRun(List<DiskVolume> volumes)
    {
        int code = 0;
        Console.WriteLine($"experts of {string.Join(" + ", _expert)} bytes; one scratch file per volume, deleted at the end");
        Console.WriteLine("| volume | bus | file system | folder | writes MiB | reads, about GiB | free GiB | |");
        Console.WriteLine("|---|---|---|---|---|---|---|---|");
        foreach (DiskVolume v in volumes)
        {
            string? refused = v.Refused ?? (v.FreeBytes - _o.ScratchMib * MiB >= DiskScratch.KeepFree ? null : "20 GiB must stay free");
            code = refused is null ? code : 2;
            double rate = v.Nvme ? 5 : 0.55;
            Console.WriteLine($"| {v.Letter} {v.Model} | {v.Bus} | {v.FileSystem} | {v.Folder} | {_o.ScratchMib} | {PlannedReads(rate):F0} at {rate} GB/s | " +
                              $"{(double)v.FreeBytes / GiB:F1} | {(refused is null ? "would run" : $"would refuse: {refused}")} |");
        }
        Console.WriteLine($"DirectStorage: {(File.Exists(Path.Combine(AppContext.BaseDirectory, "dstorage.dll")) ? "its DLLs are beside the program" : "its DLLs are missing, its arms would be left out")}.");
        Console.WriteLine($"VRAM: about {(TargetBytes + 512 * MiB) / MiB} MiB. Checks: {string.Join(", ", Checks.Append("repeat").Where(_o.Only.Contains))}.");
        return code;
    }

    /// <summary>GiB read at a drive of this rate, from the figures below.</summary>
    private double PlannedReads(double rate)
    {
        // A figure is two seconds of the drive, at least 512 MiB.
        double figure = (double)FigureBytes(rate) / GiB, expert = (double)_expert.Sum(b => (long)b) / GiB, sum = 0;
        sum += _o.Only.Contains("rates") ? 2 * 4 * _o.Runs * figure + (double)_o.ScratchMib / 1024 : 0;
        sum += _o.Only.Contains("sweep") ? 12 * figure : 0;
        sum += _o.Only.Contains("requests") ? (_o.Quick ? 0.0625 : 1) : 0;
        sum += _o.Only.Contains("latency") ? (_o.Quick ? 60 : 600) * expert : 0;
        sum += _o.Only.Contains("ram") ? 3 * _o.Runs * figure : 0;
        sum += _o.Only.Contains("repeat") ? 0.25 * _o.Repeat * _o.Variants.Count : 0;
        return sum + (_o.Only.Contains("order") ? 4.0 * _o.Rounds / 1000 : 0);
    }

    // ------------------------------------------------------------- one volume

    /// <summary>False when the volume was refused.</summary>
    private bool Volume(DiskVolume v, UploadDevice device, CpuThreadPool pool, bool storage)
    {
        Console.WriteLine();
        Console.WriteLine($"## {v.Letter} {v.Model}, {v.Bus}, {v.FileSystem}, {v.FreeBytes / GiB} GiB free");
        (_volumeJson["letter"], _volumeJson["bus"], _volumeJson["model"], _volumeJson["fileSystem"]) = (v.Letter, v.Bus, v.Model, v.FileSystem);
        DiskScratch scratch;
        try
        {
            scratch = new DiskScratch(v, _o.ScratchMib * MiB, _ct);
        }
        catch (Exception e) when (IsExpected(e))
        {
            Console.WriteLine($"Not tested: {e.Message}");
            _volumeJson["refused"] = e.Message;
            return false;
        }
        using (scratch)
        {
            Console.WriteLine($"Scratch file: {_o.ScratchMib} MiB written in {scratch.WriteSeconds:F1} s ({scratch.Bytes / 1e9 / scratch.WriteSeconds:F2} GB/s).");
            string bypass = Try(() => BypassIo.Query(scratch.Path));
            Console.WriteLine($"BypassIO: {bypass}.");
            _volumeJson["bypassIo"] = bypass;
            using var run = new VolumeRun(this, device, pool, scratch, storage);
            run.All();
        }
        Report(v, storage);
        return true;
    }

    private static string Try(Func<string> what)
    {
        try
        {
            return what();
        }
        catch (Exception e) when (IsExpected(e))
        {
            return e.Message;
        }
    }

    private void Fail(string what)
    {
        _failures.Add(what);
        Console.WriteLine($"FAILED: {what}");
    }

    /// <summary>Runs one step: an exception fails it, and so does what the debug layer says during it.</summary>
    private bool Step(string name, UploadDevice device, Action body)
    {
        int mark = _log.Mark, failures = _failures.Count;
        try
        {
            body();
            device.DrainMessages();
        }
        catch (Exception e) when (IsExpected(e))
        {
            Fail($"{name}: {e.GetType().Name}: {e.Message}");
        }
        foreach ((string text, int count) in _log.Since(mark))
        {
            Fail($"{name}: debug layer, {count}x {text}");
        }
        return failures == _failures.Count;
    }

    private Figure? Find(string arm, string shape) => _figures.FirstOrDefault(f => f.Arm == arm && f.Shape == shape && f.Wrong == 0 && f.Rates.Count > 0);

    private void Answer(string question, bool? passed, string answer)
    {
        _answers.Add((question, answer, passed));
        Console.WriteLine($"- {question}: {(passed is null ? "" : passed.Value ? "yes, " : "NO, ")}{answer}");
    }

    /// <summary>The verdict: does it work, is it as fast and cheaper here, and what an NVMe drive decides.</summary>
    private void Report(DiskVolume v, bool storage)
    {
        Console.WriteLine();
        Console.WriteLine($"### verdict for {v.Letter} ({v.Bus})");
        bool timed = !_o.Quick && !_o.DebugLayer;
        if (!timed)
        {
            Console.WriteLine("Function only: a quick or debug layer run decides no rate.");
        }
        foreach (string shape in timed ? new[] { "experts", "load" } : [])
        {
            Figure? bounce = Find("bounce", shape), direct = Find("direct", shape), warm = Find("warm", shape);
            Figure? cold = new[] { Find("cold", shape), Find("cold-prefetch", shape) }.Where(f => f is not null).MaxBy(f => f!.Rate);
            Figure? ds = new[] { Find("dstorage", shape), Find("dstorage-mapped", shape) }.Where(f => f is not null).MaxBy(f => f!.Rate);
            if (direct is null)
            {
                continue;
            }
            if (bounce is not null)
            {
                double rate = direct.Rate / bounce.Rate, cpu = direct.CpuPerGiB / Math.Max(1e-6, bounce.CpuPerGiB);
                Answer($"{shape}: direct as fast as today's reader (97%)", rate >= 0.97, $"{rate:P0}");
                Answer($"{shape}: direct takes at most 60% of its CPU time", cpu <= 0.6, $"{cpu:P0}{(cpu > 0.9 ? ": nothing saved" : "")}");
            }
            if (cold is not null)
            {
                Answer($"{shape}: direct beats the cold page cache by 15% (build vram-read=auto)", direct.Rate >= 1.15 * cold.Rate, $"{direct.Rate / cold.Rate:F2}x {cold.Arm}");
            }
            if (warm is not null)
            {
                Answer($"{shape}: direct beats the warm page cache by 5% (default even when cached)", direct.Rate >= 1.05 * warm.Rate, $"{direct.Rate / warm.Rate:F2}x");
            }
            if (ds is not null)
            {
                double rate = ds.Rate / direct.Rate, cpu = ds.CpuPerGiB / Math.Max(1e-6, direct.CpuPerGiB);
                Answer($"{shape}: DirectStorage beats direct by 10%, or by 20% of CPU time at the same rate", rate >= 1.10 || (rate >= 0.97 && cpu <= 0.8),
                    $"{rate:F2}x, CPU {cpu:P0} ({ds.Arm})");
            }
        }
        bool works = _failures.Count == 0;
        string verdict = !works ? "a check failed: nothing here may be built on before that is understood"
            : !timed ? "the paths that ran work"
            : !v.Nvme ? $"the paths that ran work; {v.Bus} is not NVMe, so its rates decide nothing about the gain"
            : _answers.Any(a => a.Question.Contains("cold page cache") && a.Passed == true) ? "GO for direct reads on this class of drive: send this report"
            : "no gain from direct reads here: send this report too";
        Console.WriteLine($"Verdict: {verdict}.");
        if (!storage)
        {
            Console.WriteLine("DirectStorage was not measured.");
        }
        _volumeJson["verdict"] = verdict;
        _volumeJson["answers"] = new JsonArray(_answers.Select(a => (JsonNode)new JsonObject
        {
            ["question"] = a.Question, ["passed"] = a.Passed, ["answer"] = a.Answer,
        }).ToArray());
        _volumeJson["figures"] = new JsonArray(_figures.Select(f => (JsonNode)new JsonObject
        {
            ["arm"] = f.Arm, ["shape"] = f.Shape, ["gbPerSecond"] = new JsonArray(f.Rates.Select(r => (JsonNode)Math.Round(r, 4)).ToArray()),
            ["cpuSecondsPerGiB"] = f.Bytes > 0 ? Math.Round(f.CpuPerGiB, 4) : null, ["bytes"] = f.Bytes, ["ramTakenMiB"] = f.RamTaken / MiB,
            ["pageFaults"] = f.Faults, ["wrongWords"] = f.Wrong,
        }).ToArray());
    }
}
