using System.ComponentModel;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using SharpGen.Runtime;
using Vortice.Direct3D12;

/// <summary>Spike: can the copy queue read expert weights straight from the memory that already holds them (an arena from
/// VirtualAlloc, the mapped model file), through a D3D12 heap opened over that memory, and faster than through staging
/// buffers? Checks, in order:
///   forms   which entry points, kinds of memory and buffer flags work, with 64 MiB each; bytes on both queues, and after
///           the CPU changed them
///   memory  when RAM is taken (open, MakeResident, copy) and given back, with regions that double from 64 MiB
///   rate    GB/s of experts of 3 MiB against today's staging buffers and copy queue, first touch apart from mapped pages
///   cold    the same for file pages that must come from the disk (scratch files of 256 MiB)
///   free    only with --only free: may VirtualFree take memory from under an open heap
/// Every check compares its copies on the GPU with the same bytes uploaded through the engine.
/// Options: --only forms,memory,...  --file PATH (a model, opened read-only; without it file forms use a scratch file only)
///   --max-mib 1024 (largest region, a power of two from 64; more than 1024 needs --allow-large, never more than 8192 or
///   a quarter of the RAM)  --floor-gib 8 (RAM that stays available, not less than 8)  --arena NAME  --filemap NAME (forms
///   for memory, rate and cold; default the first that passed)  --threads N (default the engine's)  --gib 4 (per figure)
///   --runs 3  --quick (decides no rate)  --debug-layer (its times mean nothing)  --scratch-dir PATH  --adapter N
///   --json PATH  --dry-run: print the documentation notes and the steps with their memory, and touch neither GPU nor memory.
///   --self-test: the memory and scratch file code on regions of 2 MiB, without a GPU.
/// Exit code: 0 the checks ran and their bytes were right (the verdict may still be no), or the adapter does not support
/// existing heaps; 1 a check failed; 2 the run stopped to protect the machine's memory.</summary>
internal sealed unsafe partial class ExistingHeapBench
{
    private const ulong MiB = MemoryGuard.MiB, GiB = MemoryGuard.GiB, FormBytes = 64 * MiB, ScratchBytes = 512 * MiB, ColdBytes = 256 * MiB;

    /// <summary>Largest region with --allow-large.</summary>
    private const int HardCapMib = 8192;

    private const int SlotBytes = 3 << 20;

    /// <summary>Extents per copy list: 48 MiB, some milliseconds, far from the 2 s of a TDR even on a slow link.</summary>
    private const int ListExtents = 16;

    // Experts in a model file start at any multiple of 32 bytes.
    private const int SourceOffset = 32;

    private static readonly string[] Checks = ["forms", "memory", "rate", "cold", "free"];

    /// <summary>What Microsoft's pages say (read 2026-12-23). Everything else this program prints is an observation on one
    /// machine and driver.</summary>
    private static readonly (string Text, string Source)[] Documented =
    [
        ("Existing heaps are meant for diagnostics: \"applications should not make use of this feature except for diagnostic purposes\". " +
         "They are system-memory heaps with cross-adapter properties. The Supported field says whether the adapter has them.",
            "learn.microsoft.com, D3D12_FEATURE_DATA_EXISTING_HEAPS"),
        ("OpenExistingHeapFromAddress: \"It wraps the entire VirtualAlloc region\"; the heap can hold placed and reserved resources; " +
         "E_OUTOFMEMORY when memory is short.", "learn.microsoft.com, ID3D12Device3::OpenExistingHeapFromAddress"),
        ("OpenExistingHeapFromFileMapping takes a file mapping handle, from build 20348 on.",
            "learn.microsoft.com, ID3D12Device3::OpenExistingHeapFromFileMapping"),
        ("OpenExistingHeapFromAddress1 (an address and a size) is in d3d12.h without a page of its own. Mesa's Vulkan driver over D3D12 " +
         "uses it to import host pointers aligned to 64 KiB, with buffers flagged ALLOW_CROSS_ADAPTER.",
            "Windows SDK 10.0.28000 d3d12.idl; Mesa src/microsoft/vulkan/dzn_device.c"),
        ("ALLOW_CROSS_ADAPTER needs a heap with SHARED_CROSS_ADAPTER.", "learn.microsoft.com, D3D12_RESOURCE_FLAGS"),
        ("The kernel wants existing memory page-aligned and a multiple of the page size, and secures it until the allocation is freed " +
         "(\"to prevent memory from being changed behind kernel's back\"), so freeing it under an open heap should fail.",
            "learn.microsoft.com, D3DKMT_CREATEALLOCATIONFLAGS::ExistingSysMem"),
        ("CreateHeap makes a new heap resident as its last step, unless told not to. Nothing says it for existing heaps.",
            "learn.microsoft.com, D3D12_HEAP_FLAGS"),
        ("NOT documented: when the pages are locked in RAM, whether read-only or file-backed memory is accepted, a size limit, the " +
         "speed. The checks below observe these.", "absence checked on the pages above"),
    ];

    private sealed record Options
    {
        public HashSet<string> Only = [.. Checks[..4]];
        public int Adapter = -1, Threads = CpuThreadPool.DefaultThreads, Gib = 4, Runs = 3, MaxMib = 1024, FloorGib = 8;
        public bool DebugLayer, Quick, AllowLarge, DryRun, SelfTest;
        public string? Json, File, Arena, FileMap;
        public string ScratchDir = Path.GetTempPath();
    }

    private readonly Options _o;
    private readonly DebugLog _log = new();
    private readonly JsonObject _json = new();
    private readonly CpuThreadPool _pool;
    private readonly List<string> _failures = [];
    private readonly List<HeapForm> _usable = [], _bounded = [];
    private readonly ulong _fileBytes;
    private MemoryGuard _guard = null!;
    private string? _scratch, _stopped;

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
            return 1;
        }
        using var pool = new CpuThreadPool(o.Threads);
        var bench = new ExistingHeapBench(o, pool);
        return o.DryRun ? bench.DryRun() : o.SelfTest ? bench.SelfTest() : bench.RunAll();
    }

    private static Options Parse(string[] args)
    {
        var o = new Options();
        bool gib = false, runs = false, max = false;
        for (int i = 0; i < args.Length; i++)
        {
            string option = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{option} needs a value");
            int Number(int min, int most) => Math.Clamp(int.Parse(Next(), CultureInfo.InvariantCulture), min, most);
            string Form(Func<HeapForm, bool> fits)
            {
                string name = Next();
                return HeapForm.All.Any(f => f.Name == name && fits(f)) ? name
                    : throw new ArgumentException($"{option} {name}: expected {string.Join(", ", HeapForm.All.Where(fits).Select(f => f.Name))}");
            }
            switch (option)
            {
                case "existing-heap": break;
                case "--only":
                    o.Only = Next().Split(',').ToHashSet();
                    if (o.Only.FirstOrDefault(s => !Checks.Contains(s)) is string bad)
                    {
                        throw new ArgumentException($"--only {bad}: expected {string.Join(", ", Checks)}");
                    }
                    break;
                case "--arena": o.Arena = Form(f => f.Arena); break;
                case "--filemap": o.FileMap = Form(f => f.FileBacked && !f.Model && f.Backing != HeapBacking.FileReadWrite); break;
                case "--file": o.File = Next(); break;
                case "--json": o.Json = Next(); break;
                case "--scratch-dir": o.ScratchDir = Next(); break;
                case "--adapter": o.Adapter = Number(-1, 64); break;
                case "--threads": o.Threads = Number(1, Environment.ProcessorCount); break;
                case "--gib": (o.Gib, gib) = (Number(1, 64), true); break;
                case "--runs": (o.Runs, runs) = (Number(1, 100), true); break;
                case "--max-mib": (o.MaxMib, max) = (int.Parse(Next(), CultureInfo.InvariantCulture), true); break;
                case "--floor-gib": o.FloorGib = Number(8, 1024); break;
                case "--allow-large": o.AllowLarge = true; break;
                case "--debug-layer": o.DebugLayer = true; break;
                case "--quick": o.Quick = true; break;
                case "--self-test": o.SelfTest = true; break;
                case "--dry-run": o.DryRun = true; break;
                default: throw new ArgumentException($"existing-heap: unknown argument {option}");
            }
        }
        if (o.File is not null && !File.Exists(o.File))
        {
            throw new ArgumentException($"--file {o.File}: no such file");
        }
        if (!Directory.Exists(o.ScratchDir))
        {
            throw new ArgumentException($"--scratch-dir {o.ScratchDir}: no such directory");
        }
        if (o.Quick)
        {
            (o.Gib, o.Runs, o.MaxMib) = (gib ? o.Gib : 1, runs ? o.Runs : 1, max ? o.MaxMib : 256);
        }
        ulong ram = SystemMemory.Query().Total;
        int cap = o.AllowLarge ? (int)Math.Min(HardCapMib, ram / 4 / MiB) : 1024;
        if (o.MaxMib < 64 || o.MaxMib > cap || !int.IsPow2(o.MaxMib))
        {
            throw new ArgumentException($"--max-mib {o.MaxMib}: expected a power of two from 64 to {cap}" +
                                        (o.AllowLarge ? " (the hard cap)" : "; more needs --allow-large"));
        }
        return o;
    }

    private ExistingHeapBench(Options o, CpuThreadPool pool)
    {
        (_o, _pool) = (o, pool);
        _fileBytes = o.File is null ? 0 : (ulong)new FileInfo(o.File).Length;
    }

    /// <summary>The regions of the memory check.</summary>
    private IEnumerable<ulong> Sizes(ulong most)
    {
        for (ulong size = 64 * MiB; size <= Math.Min(most, (ulong)_o.MaxMib * MiB); size *= 2)
        {
            yield return size;
        }
    }

    private void PrintDocumented()
    {
        Console.WriteLine();
        Console.WriteLine("## documented (everything after this section is observed, on this machine and driver only)");
        foreach ((string text, string source) in Documented)
        {
            Console.WriteLine($"- {text} [{source}]");
        }
        _json["documented"] = new JsonArray(Documented.Select(d => (JsonNode)new JsonObject { ["text"] = d.Text, ["source"] = d.Source }).ToArray());
    }

    private int DryRun()
    {
        PrintDocumented();
        SystemMemory.Info m = SystemMemory.Query();
        ulong floor = Math.Max((ulong)_o.FloorGib * GiB, MemoryGuard.MinFloor);
        Console.WriteLine();
        Console.WriteLine($"## steps (dry run): {m.Available / MiB} MiB of RAM available, {floor / MiB} stay free; {m.CommitAvailable / MiB} MiB of " +
                          $"commit available, {MemoryGuard.CommitFloor / MiB} stay free");
        Console.WriteLine("| step | region MiB | free RAM it asks for, MiB | now |");
        Console.WriteLine("|---|---|---|---|");
        void Row(string name, ulong bytes)
        {
            ulong demand = MemoryGuard.Demand(bytes);
            bool fits = m.Available >= floor + demand && m.CommitAvailable >= MemoryGuard.CommitFloor + demand;
            Console.WriteLine($"| {name} | {bytes / MiB} | {(floor + demand) / MiB} | {(fits ? "would run" : "would be left out")} |");
        }
        Row("device", 0);
        if (_o.Only.Contains("forms"))
        {
            Row($"forms, each of {HeapForm.All.Count(f => !f.Model || _o.File is not null)}", FormBytes);
        }
        if (_o.Only.Contains("memory"))
        {
            foreach (ulong size in Sizes(ulong.MaxValue))
            {
                Row("memory, arena" + (FileRegion(size) ? " and file" : ""), size);
            }
        }
        if (_o.Only.Contains("rate"))
        {
            Row("rate, arena", ArenaWindow + LoadBytes);
            Row("rate, file", FileWindow + LoadBytes);
        }
        if (_o.Only.Contains("cold"))
        {
            Row("cold", ColdBytes);
        }
        if (_o.Only.Contains("free"))
        {
            Row("free", FormBytes);
        }
        return 0;
    }

    /// <summary>Every kind of memory at 2 MiB: made, read, written where that is allowed, and freed. Opens no heap.</summary>
    private int SelfTest()
    {
        const ulong bytes = 2 * MiB;
        bool right = true;
        string path;
        using (var scratch = new ScratchFile(_o.ScratchDir, 2 * bytes, 9, _pool))
        {
            path = scratch.Path;
            byte[] file = new byte[scratch.Bytes];
            using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            {
                stream.ReadExactly(file);
            }
            foreach (HeapBacking backing in Enum.GetValues<HeapBacking>())
            {
                using var memory = new HeapMemory(backing, bytes, path);
                ulong used = backing == HeapBacking.PrivateHalfCommitted ? bytes / 2 : bytes;
                bool ok = true;
                if (backing < HeapBacking.FileReadOnly)
                {
                    memory.Fill(_pool, used, 3);
                }
                else
                {
                    // Views are windows from the middle of the file, sections its start.
                    int offset = backing >= HeapBacking.ViewReadOnly ? (int)MiB : 0;
                    ok = new ReadOnlySpan<byte>(memory.Cpu, (int)used).SequenceEqual(file.AsSpan(offset, (int)used));
                    byte* fresh = memory.MapFresh();
                    ok &= new ReadOnlySpan<byte>(fresh, (int)used).SequenceEqual(file.AsSpan(offset, (int)used));
                    HeapMemory.Unmap(fresh);
                }
                if (backing == HeapBacking.PrivateReadOnly)
                {
                    memory.MakeReadOnly();
                }
                (int valid, int locked) = memory.SamplePages();
                bool trimmed = memory.TrimView();
                int after = memory.SamplePages().Valid;
                ok &= !trimmed || after == 0;
                right &= ok;
                Console.WriteLine($"{backing}: {(ok ? "right" : "WRONG")}, sampled pages {valid} in the working set, {locked} locked" +
                                  $"{(trimmed ? $", {after} after trimming" : "")}");
            }
        }
        bool deleted = !File.Exists(path);
        Console.WriteLine($"Scratch file {(deleted ? "deleted" : "LEFT BEHIND: " + path)}.");
        return right && deleted ? 0 : 1;
    }

    private bool FileRegion(ulong size) => size <= (_o.File is null ? ScratchBytes : _fileBytes);

    private int RunAll()
    {
        Console.WriteLine("# existing heap spike: copies straight from system memory");
        PrintDocumented();
        using var guard = new MemoryGuard((ulong)_o.FloorGib * GiB);
        _guard = guard;
        ScratchFile? scratch = null;
        try
        {
            if (!OpenDevice(out int code))
            {
                WriteJson();
                return code;
            }
            if (_o.Only.Overlaps(["forms", "memory", "rate", "cold"]))
            {
                try
                {
                    scratch = new ScratchFile(_o.ScratchDir, ScratchBytes, 1, _pool);
                    _scratch = scratch.Path;
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
                {
                    Console.WriteLine($"No scratch file, so no file forms: {e.Message}");
                    _json["scratchSkipped"] = e.Message;
                }
            }
            guard.Rebase();
            Forms();
            Memory();
            Rate();
            Cold();
            Free();
        }
        catch (UnsafeMemoryException e)
        {
            _stopped = e.Message;
            Console.WriteLine();
            Console.WriteLine($"STOPPED to protect the machine: {e.Message}.");
        }
        finally
        {
            scratch?.Dispose();
        }
        return Finish();
    }

    /// <summary>Opens the adapter once, so the driver's own memory is taken before the first baseline, and checks the
    /// comparison every other check relies on.</summary>
    private bool OpenDevice(out int code)
    {
        code = 0;
        bool supported = false;
        try
        {
            // The first device's libraries stay loaded: not a step of the guard, which wants its memory back.
            _guard.Need(0, "the device");
            using UploadDevice d = Open();
            GpuDevice gpu = d.Gpu;
            SystemMemory.Info ram = SystemMemory.Query();
            FeatureDataExistingHeaps feature = default;
            supported = d.Native.CheckFeatureSupport(Feature.ExistingHeaps, ref feature) && feature.Supported;
            using ID3D12Device13? d13 = d.Native.QueryInterfaceOrNull<ID3D12Device13>();
            Console.WriteLine();
            Console.WriteLine($"{gpu.AdapterName}, driver {gpu.DriverVersion}, {Environment.OSVersion.VersionString}, {_pool.Threads} CPU threads" +
                              $"{(gpu.DebugLayerActive ? ", DEBUG LAYER (times mean nothing)" : "")}{(_o.Quick ? ", quick" : "")}");
            Console.WriteLine($"RAM {ram.Available / MiB} MiB available of {ram.Total / MiB}, {_guard.Floor / MiB} stay free; commit " +
                              $"{ram.CommitAvailable / MiB} MiB available of {ram.CommitLimit / MiB}; regions up to {_o.MaxMib} MiB");
            Console.WriteLine($"Existing heaps supported: {supported}. ID3D12Device13 (OpenExistingHeapFromAddress1): {(d13 is null ? "no" : "yes")}.");
            (_json["adapter"], _json["driver"], _json["uma"]) = (gpu.AdapterName, gpu.DriverVersion, gpu.Caps.Uma);
            (_json["os"], _json["date"], _json["threads"]) = (Environment.OSVersion.VersionString, DateTime.UtcNow.ToString("O"), _pool.Threads);
            (_json["debugLayer"], _json["quick"], _json["file"]) = (gpu.DebugLayerActive, _o.Quick, _o.File);
            (_json["ramMiB"], _json["ramAvailableMiB"], _json["floorMiB"]) = (ram.Total / MiB, ram.Available / MiB, _guard.Floor / MiB);
            (_json["maxMiB"], _json["existingHeapsSupported"], _json["device13"]) = (_o.MaxMib, supported, d13 is not null);
            if (_o.DebugLayer && !gpu.DebugLayerActive)
            {
                Console.Error.WriteLine("The D3D12 debug layer is not installed (Windows optional feature \"Graphics Tools\").");
                code = 1;
                return false;
            }
            if (gpu.Caps.Uma)
            {
                Console.WriteLine("This adapter shares system memory (UMA): the engine reads its weights in place there (weight-buffers=direct), " +
                                  "so the rates below matter little.");
            }
            using GpuBuffer a = gpu.CreateBuffer(MiB, GpuBufferKind.Device, "a"), b = gpu.CreateBuffer(MiB, GpuBufferKind.Device, "b");
            using var comparer = new GpuComparer(gpu, 1);
            var data = new uint[MiB / 4];
            data.AsSpan().Fill(0x12345678);
            gpu.Upload(a, data.AsSpan());
            data[12345] ^= 1;
            gpu.Upload(b, data.AsSpan());
            comparer.Compare(a, b, 0);
            if (comparer.Read() != (1, 12345))
            {
                Fail("the GPU comparison does not find a single changed word");
                code = 1;
                return false;
            }
        }
        catch (NotEnoughMemoryException e)
        {
            Console.WriteLine($"Not run: {e.Message}.");
            _json["stopped"] = e.Message;
            code = 2;
            return false;
        }
        catch (Exception e) when (e is InvalidOperationException or ArgumentException or SharpGenException or TimeoutException)
        {
            Console.Error.WriteLine($"cannot use the adapter: {e.Message}");
            code = 1;
            return false;
        }
        if (!supported)
        {
            Console.WriteLine("The adapter does not support existing heaps: nothing to test.");
        }
        return supported;
    }

    private UploadDevice Open() => new(_o.Adapter, _o.DebugLayer, _log);

    private void Fail(string what)
    {
        _failures.Add(what);
        Console.WriteLine($"FAILED: {what}");
    }

    /// <summary>One guarded step over <paramref name="bytes"/> of memory, on a device of its own, so that a removed one ends only
    /// this step. Returns false when it was left out or failed.</summary>
    private bool Step(string title, ulong bytes, Action<UploadDevice> body, bool reportMessages = true)
    {
        int mark = _log.Mark;
        bool done = false;
        try
        {
            _guard.Step(title, bytes, () =>
            {
                using UploadDevice device = Open();
                body(device);
                done = true;
            });
        }
        catch (NotEnoughMemoryException e)
        {
            Console.WriteLine($"{title}: not run: {e.Message}.");
            if (_json["skipped"] is not JsonArray skipped)
            {
                _json["skipped"] = skipped = [];
            }
            skipped.Add((JsonNode)$"{title}: {e.Message}");
            return false;
        }
        catch (Exception e) when (e is SharpGenException or InvalidOperationException or TimeoutException or IOException or Win32Exception or
                                      UnauthorizedAccessException or ArgumentException or NotSupportedException or OutOfMemoryException)
        {
            Fail($"{title}: {e.GetType().Name}: {e.Message}");
            done = false;
        }
        if (reportMessages && _log.Since(mark) is { Length: > 0 } problems)
        {
            Fail($"{title}: debug layer messages");
            PrintMessages(problems);
        }
        return done;
    }

    private static void PrintMessages(IEnumerable<(string Text, int Count)> messages)
    {
        foreach ((string text, int count) in messages)
        {
            Console.WriteLine($"  {count}x {text}");
        }
    }

    private static JsonArray MessagesJson(IEnumerable<(string Text, int Count)> messages) =>
        new(messages.Select(m => (JsonNode)new JsonObject { ["text"] = m.Text, ["count"] = m.Count }).ToArray());

    private HeapMemory Allocate(HeapForm form, ulong region) =>
        new(form.Backing, form.Allocation(region), form.Model ? _o.File : _scratch);

    private static int Extents(ulong bytes) => bytes <= SourceOffset ? 0 : (int)((bytes - SourceOffset) / SlotBytes);

    private static GpuBufferRange SlotOf(GpuBuffer buffer, int slot) => buffer.Slice((ulong)slot * SlotBytes, SlotBytes);

    private static GpuBufferRange ExtentOf(GpuBuffer buffer, int extent) =>
        buffer.Slice(SourceOffset + (ulong)extent * SlotBytes, SlotBytes);

    // --------------------------------------------------------------- 1: forms

    private static readonly (string Name, ResourceFlags Flags, ResourceStates State)[] Placements =
    [
        ("cross-adapter, COMMON", ResourceFlags.AllowCrossAdapter, ResourceStates.Common),
        ("no flags, COMMON", ResourceFlags.None, ResourceStates.Common),
        ("cross-adapter, COPY_SOURCE", ResourceFlags.AllowCrossAdapter, ResourceStates.CopySource),
        ("no flags, COPY_SOURCE", ResourceFlags.None, ResourceStates.CopySource),
    ];

    private void Forms()
    {
        if (!_o.Only.Contains("forms"))
        {
            return;
        }
        Console.WriteLine();
        Console.WriteLine($"## forms: heaps over {FormBytes / MiB} MiB of existing memory (observed)");
        var json = new JsonArray();
        _json["forms"] = json;
        foreach (HeapForm form in HeapForm.All)
        {
            if (form.Model && _o.File is null || form.FileBacked && _scratch is null)
            {
                continue;
            }
            if (form.Twin is not null && _bounded.All(f => f.Name != form.Twin))
            {
                // Without this a heap that takes the whole file would lock all of a model.
                Console.WriteLine($"- {form.Name}: not tried on the model, because {form.Twin} did not open just what it was given on the scratch file.");
                json.Add(new JsonObject { ["form"] = form.Name, ["result"] = "not tried" });
                continue;
            }
            var entry = new JsonObject { ["form"] = form.Name };
            json.Add(entry);
            int mark = _log.Mark;
            Step($"forms ({form.Name})", form.Allocation(FormBytes), d => Probe(d, form, entry), reportMessages: false);
            entry["messages"] = MessagesJson(_log.Since(mark));
        }
        _json["usable"] = new JsonArray(_usable.Select(f => (JsonNode)f.Name).ToArray());
        Console.WriteLine($"Usable: {(_usable.Count == 0 ? "none" : string.Join(", ", _usable.Select(f => f.Name)))}.");
    }

    private void Probe(UploadDevice d, HeapForm form, JsonObject json)
    {
        GpuDevice gpu = d.Gpu;
        d.Need(3 * ListExtents * (ulong)SlotBytes, "forms");
        using var comparer = new GpuComparer(gpu, 1);
        using GpuBuffer copied = gpu.CreateBuffer(ListExtents * SlotBytes, GpuBufferKind.Device, "copied");
        using GpuBuffer reference = gpu.CreateBuffer(ListExtents * SlotBytes, GpuBufferKind.Device, "reference");
        using HeapMemory memory = Allocate(form, FormBytes);
        if (!form.FileBacked)
        {
            memory.Fill(_pool, form.Backing == HeapBacking.PrivateHalfCommitted ? memory.Bytes / 2 : memory.Bytes, 1);
        }
        if (form.Backing == HeapBacking.PrivateReadOnly)
        {
            memory.MakeReadOnly();
        }
        d.DrainMessages();
        int mark = _log.Mark;
        ulong before = MemoryGuard.Settled();
        using ExistingHeap? heap = ExistingHeap.TryOpen(d, form, memory, out string result);
        long taken = (long)(before - MemoryGuard.Settled()) / (long)MiB;
        d.DrainMessages();
        json["result"] = result;
        if (heap is null)
        {
            Console.WriteLine($"- {form.Name}: open failed: {result}");
            PrintMessages(_log.Since(mark));
            return;
        }
        HeapDescription desc = heap.Description;
        Console.WriteLine($"- {form.Name}: opened in {heap.OpenMs:F2} ms: {desc.SizeInBytes / 1024} KiB, {desc.Properties.Type}, " +
                          $"{desc.Properties.CPUPageProperty}, {desc.Properties.MemoryPoolPreference}, alignment {desc.Alignment / 1024} KiB, flags " +
                          $"{desc.Flags}; {taken} MiB of RAM taken");
        (json["openMs"], json["bytes"], json["takenMiB"]) = (heap.OpenMs, desc.SizeInBytes, taken);
        (json["heap"], json["flags"], json["alignment"]) =
            ($"{desc.Properties.Type}, {desc.Properties.CPUPageProperty}, {desc.Properties.MemoryPoolPreference}", $"{desc.Flags}", desc.Alignment);
        // Placement units round up; anything more means that the heap covers what it was not given.
        bool bounded = desc.SizeInBytes <= memory.Bytes + (64 << 10) && taken < (long)(2 * FormBytes / MiB);
        json["bounded"] = bounded;
        if (!bounded)
        {
            Console.WriteLine("  It covers more than it was given: not used any further.");
            return;
        }
        _bounded.Add(form);

        (string Name, ResourceFlags Flags, ResourceStates State)? chosen = null;
        var placements = new JsonArray();
        json["placements"] = placements;
        foreach (var p in Placements)
        {
            mark = _log.Mark;
            string placed;
            using (heap.TryPlace(p.Flags, p.State, out placed))
            {
            }
            d.DrainMessages();
            (string Text, int Count)[] messages = _log.Since(mark);
            Console.WriteLine($"  buffer, {p.Name}: {placed}{(messages.Length > 0 ? ", debug layer:" : "")}");
            PrintMessages(messages);
            placements.Add(new JsonObject { ["placement"] = p.Name, ["result"] = placed, ["messages"] = MessagesJson(messages) });
            if (placed == "ok" && messages.Length == 0)
            {
                chosen ??= p;
            }
        }
        if (chosen is not { } use)
        {
            Console.WriteLine("  No buffer can be placed.");
            return;
        }

        mark = _log.Mark;
        using UploadBuffer source = heap.TryPlace(use.Flags, use.State, out _)!;
        int extents = Math.Min(ListExtents, Extents(heap.Usable));
        byte* cpu = memory.Cpu + form.Offset;
        bool valid = true;
        var bytes = new JsonObject();
        json["data"] = bytes;
        long Wrong(byte* expected, bool copyQueue)
        {
            for (int i = 0; i < extents; i++)
            {
                gpu.Upload(SlotOf(reference, i), expected + SourceOffset + (long)i * SlotBytes, SlotBytes);
                if (copyQueue)
                {
                    gpu.QueueCopy(SlotOf(copied, i), ExtentOf(source.Buffer, i));
                }
                else
                {
                    gpu.Copy(SlotOf(copied, i), ExtentOf(source.Buffer, i));
                }
            }
            gpu.SubmitCopies();
            comparer.Reset();
            comparer.Compare(copied.Slice(0, (ulong)extents * SlotBytes), reference.Slice(0, (ulong)extents * SlotBytes), 0);
            long words = comparer.Read().Words;
            // So that a copy that does nothing cannot pass on the last one's bytes.
            Clear();
            return words;
        }
        void Clear()
        {
            var zero = new byte[MiB];
            for (ulong at = 0; at < copied.Size; at += MiB)
            {
                gpu.Upload(copied, zero.AsSpan(), at);
            }
        }
        void Case(string name, Func<long> wrong)
        {
            long words = wrong();
            valid &= words == 0;
            bytes[name] = words;
            Console.WriteLine($"  {name}: {(words == 0 ? "right" : $"WRONG ({words} words)")}");
        }
        Clear();
        Case("copy queue", () =>
        {
            long words = Wrong(cpu, true);
            if (words > 0 && form.Offset > 0 && Wrong(memory.Cpu, true) == 0)
            {
                Console.WriteLine("  The heap starts at the region's start, not at the address given.");
                json["startsAtRegion"] = true;
            }
            return words;
        });
        Case("compute queue", () => Wrong(cpu, false));
        if (memory.Writable)
        {
            HeapMemory.Fill(_pool, cpu, (ulong)extents * SlotBytes + SourceOffset, 777);
            Case("copy queue, after the CPU changed the bytes", () => Wrong(cpu, true));
        }
        d.DrainMessages();
        (string Text, int Count)[] problems = _log.Since(mark);
        PrintMessages(problems);
        valid &= problems.Length == 0;
        (json["placement"], json["usable"]) = (use.Name, valid);
        if (valid)
        {
            _usable.Add(form);
        }
        else if (problems.Length > 0 || !form.Name.EndsWith("inner-address", StringComparison.Ordinal))
        {
            Fail($"forms ({form.Name}): opened, but {(problems.Length > 0 ? "the debug layer objects" : "copied wrong bytes")}");
        }
    }

    /// <summary>The form of the later checks for the arena or the file: the option's, else the first usable one; without the
    /// forms check the plain one. A model needs its scratch twin proven in the same run.</summary>
    private HeapForm? Choose(bool file)
    {
        string? asked = file ? _o.FileMap : _o.Arena;
        if (!_o.Only.Contains("forms"))
        {
            return file && _scratch is null ? null : HeapForm.All.First(f => f.Name == (asked ?? (file ? "file" : "va")));
        }
        HeapForm[] fits = _usable.Where(f => file ? f.FileBacked && f.Backing != HeapBacking.FileReadWrite : f.Arena).ToArray();
        return fits.FirstOrDefault(f => f.Model && (asked is null || f.Twin == asked)) ??
               fits.FirstOrDefault(f => asked is null || f.Name == asked);
    }

    // The buffer flags every form gets after the forms check; the feature is documented as cross-adapter only.
    private UploadBuffer Place(ExistingHeap heap) =>
        heap.TryPlace(ResourceFlags.AllowCrossAdapter, ResourceStates.Common, out string result) ??
        heap.TryPlace(ResourceFlags.None, ResourceStates.Common, out result) ??
        throw new InvalidOperationException($"no buffer can be placed in the heap: {result}");

    private static ExistingHeap OpenHeap(UploadDevice d, HeapForm form, HeapMemory memory) =>
        ExistingHeap.TryOpen(d, form, memory, out string result) ?? throw new InvalidOperationException($"{form.Name} does not open: {result}");

    // ---------------------------------------------------------------- 5: free

    private void Free()
    {
        if (!_o.Only.Contains("free"))
        {
            return;
        }
        Console.WriteLine();
        Console.WriteLine("## free: VirtualFree under an open heap (observed; documented to be prevented)");
        HeapForm form = HeapForm.All.First(f => f.Name == (_o.Arena ?? "va"));
        Step("free", FormBytes, d =>
        {
            using HeapMemory memory = Allocate(form, FormBytes);
            using ExistingHeap heap = OpenHeap(d, form, memory);
            // No GPU work: nothing may read the memory if it does go away.
            (string decommit, string release) = memory.TryFree();
            Console.WriteLine($"Decommit of the last 64 KiB: {decommit}. Release of the region: {release}.");
            _json["free"] = new JsonObject { ["decommit"] = decommit, ["release"] = release };
        });
    }

    // --------------------------------------------------------------- verdict

    private void WriteJson()
    {
        if (_o.Json is not null)
        {
            File.WriteAllText(_o.Json, _json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
            Console.WriteLine($"JSON: {Path.GetFullPath(_o.Json)}");
        }
    }

    /// <summary>The plan's gate, as ratios to today's path in the same run: 12.5 and 11.5 GB/s against 11.0 on the RX 6800.</summary>
    private const double GoRatio = 1.135, StopRatio = 1.045;

    private int Finish()
    {
        Console.WriteLine();
        Console.WriteLine("## verdict");
        bool formsRan = _o.Only.Contains("forms") && _stopped is null;
        string Judge(string name, bool file)
        {
            if (formsRan && Choose(file) is null)
            {
                return "not usable: no form passed";
            }
            if (!_speedup.TryGetValue(file, out double ratio))
            {
                return "open: the rate was not decided by this run";
            }
            string rate = $"{ratio:F2}x today's path";
            if (ratio < StopRatio)
            {
                return $"stop here, keep the bench for other hardware: {rate}, under {StopRatio}";
            }
            if (file && _takenAtOpen.TryGetValue(true, out bool atOpen) is var known && (!known || atOpen))
            {
                return known ? $"stop for the mapped file: {rate}, but opening the heap takes its RAM, so only windows of a model could be open at a time"
                    : $"open: {rate}, but the memory check has not decided when RAM is taken";
            }
            return ratio >= GoRatio ? $"go: {rate}" : $"selectable path at most: {rate}, under {GoRatio}";
        }
        string arena = Judge("arena", false), mapped = Judge("file", true);
        Console.WriteLine($"- arena (VirtualAlloc): {arena}");
        Console.WriteLine($"- mapped file: {mapped}");
        if (_o.DebugLayer)
        {
            Console.WriteLine($"Debug layer: {_log.Mark} warnings or errors in all, {_log.Notes} informational messages:");
            PrintMessages(_log.DistinctNotes.OrderByDescending(n => n.Count).Take(20));
        }
        else
        {
            Console.WriteLine("Without the debug layer nothing here says that the use is valid: that takes a run with --debug-layer.");
        }
        Console.WriteLine($"Least RAM available during the run: {_guard.Lowest / MiB} MiB (floor {_guard.Floor / MiB}).");
        Console.WriteLine(_stopped is not null ? "The run was STOPPED early." :
            _failures.Count == 0 ? "Every check that ran passed." : $"{_failures.Count} FAILURES.");
        _json["verdict"] = new JsonObject { ["arena"] = arena, ["file"] = mapped };
        _json["lowestAvailableMiB"] = _guard.Lowest / MiB;
        _json["stopped"] = _stopped;
        _json["failures"] = new JsonArray(_failures.Select(f => (JsonNode)f).ToArray());
        _json["debugProblems"] = MessagesJson(_log.Since(0));
        _json["debugNotes"] = MessagesJson(_log.DistinctNotes);
        WriteJson();
        return _stopped is not null ? 2 : _failures.Count == 0 ? 0 : 1;
    }

    private static double Median(IEnumerable<double> values)
    {
        double[] v = values.Order().ToArray();
        return v[v.Length / 2];
    }

    private static JsonArray Numbers(IEnumerable<double> values) =>
        new(values.Select(v => double.IsFinite(v) ? (JsonNode?)v : null).ToArray());
}
