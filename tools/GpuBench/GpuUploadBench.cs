using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using SharpGen.Runtime;
using Vortice.Direct3D12;

/// <summary>Spike: can MoE expert cache pages live in a D3D12 GPU upload heap (VRAM the CPU writes through resizable
/// BAR), written faster than through staging buffers and read by the GPU as fast as the default heap? Synthetic
/// weights, no model. Checks, in order:
///   create      which heap, flag and state forms of a buffer the device accepts, at 64 MiB and 1 GiB
///   use         per form: shader reads, copies from and to it on both queues, UAV writes, the expert kernel
///   bytes       CPU writes read back through a GPU copy
///   cpu-write   GB/s of the CPU into the heap, into staging buffers, and through staging buffers with the GPU copy
///   gpu-read    a cold Q4_K matvec and the expert GEMM over the heap and over the default heap
///   concurrent  the CPU rewrites slots while the GPU reads other slots of the same buffer
///   residency   DXGI usage and the read rate as pages of 64 MiB and 1 GiB add up to 1, 4 and 12 GiB
/// Options: --only create,use,...  --quick (decides no rate)  --debug-layer (checks states; its times mean nothing)  --file PATH (a model,
///   opened read-only: the source of cpu-write; without it only plain memory)  --form NAME (create's names; default the
///   first one that passed)  --threads N (default the engine's)  --gib 4 (written per figure)  --window-mib 1024 (of
///   the file, at least 512)  --runs 3  --rewrites 1000  --max-gib 12  --adapter N  --json PATH
///   --compile: compile the comparison shader and stop; --cpu-only: only the rates of the sources into plain memory.
///   Neither touches a GPU.
/// Exit code: 0 the checks ran and their data was right (the verdict may still be no), or the adapter has no such heap;
/// 1 a check failed.</summary>
internal sealed unsafe partial class GpuUploadBench
{
    private const ulong MiB = 1UL << 20, GiB = 1UL << 30;

    /// <summary>One synthetic expert: a slot of 3 MiB holding a Q4_K matrix that fills it but for 12 KiB.</summary>
    private const int SlotBytes = 3 << 20, ExpertIn = 2048, ExpertOut = 2720, ExpertY = ExpertOut * 4;

    /// <summary>Different slot contents. A prime, so a slot's next content always differs from its last.</summary>
    private const int Patterns = 7;

    private static readonly string[] Checks = ["create", "use", "bytes", "cpu-write", "gpu-read", "concurrent", "residency"];

    private sealed record Options
    {
        public HashSet<string> Only = [.. Checks];
        public int Adapter = -1, Threads = CpuThreadPool.DefaultThreads, Gib = 4, Runs = 3, Rewrites = 1000, MaxGib = 12;
        public int WindowMib = 1024;
        public bool DebugLayer, Compile, CpuOnly, Quick;
        public string? Json, File, Form;
    }

    private readonly Options _o;
    private readonly DebugLog _log = new();
    private readonly JsonObject _json = new();
    private readonly CpuThreadPool _pool;
    private readonly List<string> _failures = [];
    private readonly Dictionary<string, bool> _gate = [];
    private readonly List<UploadForm> _created = [], _usable = [];
    private UploadForm _form = UploadForm.All[0];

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
        if (o.Compile)
        {
            CompiledShader s = new ShaderCompiler("", Path.Combine(AppContext.BaseDirectory, "Shaders"))
                .CompileShader("upload_compare.hlsl");
            Console.WriteLine($"{s.File}: {s.Bytecode.Length} bytes, {s.ConstantCount} constants, {s.SrvCount} SRVs, {s.UavCount} UAVs");
            return 0;
        }
        using var pool = new CpuThreadPool(o.Threads);
        var bench = new GpuUploadBench(o, pool);
        return o.CpuOnly ? bench.CpuOnly() : bench.RunAll();
    }

    private static Options Parse(string[] args)
    {
        var o = new Options();
        bool gib = false, runs = false, rewrites = false, maxGib = false;
        for (int i = 0; i < args.Length; i++)
        {
            string option = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{option} needs a value");
            int Number(int min, int max) => Math.Clamp(int.Parse(Next(), CultureInfo.InvariantCulture), min, max);
            switch (option)
            {
                case "gpu-upload": break;
                case "--only":
                    o.Only = Next().Split(',').ToHashSet();
                    if (o.Only.FirstOrDefault(s => !Checks.Contains(s)) is string bad)
                    {
                        throw new ArgumentException($"--only {bad}: expected {string.Join(", ", Checks)}");
                    }
                    break;
                case "--form":
                    o.Form = Next();
                    if (UploadForm.All.All(f => f.Name != o.Form))
                    {
                        throw new ArgumentException($"--form {o.Form}: expected {string.Join(", ", UploadForm.All.Select(f => f.Name))}");
                    }
                    break;
                case "--file": o.File = Next(); break;
                case "--json": o.Json = Next(); break;
                case "--adapter": o.Adapter = Number(-1, 64); break;
                case "--threads": o.Threads = Number(1, Environment.ProcessorCount); break;
                case "--gib": (o.Gib, gib) = (Number(1, 64), true); break;
                case "--window-mib": o.WindowMib = Number(512, 16384); break;
                case "--runs": (o.Runs, runs) = (Number(1, 100), true); break;
                case "--rewrites": (o.Rewrites, rewrites) = (Number(1, 1_000_000), true); break;
                case "--max-gib": (o.MaxGib, maxGib) = (Number(1, 256), true); break;
                case "--debug-layer": o.DebugLayer = true; break;
                case "--compile": o.Compile = true; break;
                case "--cpu-only": o.CpuOnly = true; break;
                case "--quick": o.Quick = true; break;
                default: throw new ArgumentException($"gpu-upload: unknown argument {option}");
            }
        }
        if (o.File is not null && !File.Exists(o.File))
        {
            throw new ArgumentException($"--file {o.File}: no such file");
        }
        if (o.Quick)
        {
            (o.Gib, o.Runs) = (gib ? o.Gib : 1, runs ? o.Runs : 1);
            (o.Rewrites, o.MaxGib) = (rewrites ? o.Rewrites : 200, maxGib ? o.MaxGib : 1);
        }
        return o;
    }

    private GpuUploadBench(Options o, CpuThreadPool pool) => (_o, _pool) = (o, pool);

    private int RunAll()
    {
        try
        {
            using UploadDevice d = Open();
            DeviceCaps caps = d.Gpu.Caps;
            VideoMemoryInfo v = d.Gpu.QueryVideoMemory();
            SystemMemory.Info ram = SystemMemory.Query();
            Console.WriteLine($"# GPU upload heap spike: {d.Gpu.AdapterName}, driver {d.Gpu.DriverVersion}, {_pool.Threads} CPU threads" +
                              $"{(d.Gpu.DebugLayerActive ? ", DEBUG LAYER (times mean nothing)" : "")}{(_o.Quick ? ", quick" : "")}");
            Console.WriteLine($"VRAM budget {v.LocalBudget / MiB} MiB, used {v.LocalUsage / MiB}, this run may take {d.Room() / MiB}; " +
                              $"RAM {ram.Available / MiB} MiB available of {ram.Total / MiB}, commit {ram.CommitAvailable / MiB} MiB available");
            (_json["adapter"], _json["driver"], _json["uma"]) = (d.Gpu.AdapterName, d.Gpu.DriverVersion, caps.Uma);
            (_json["debugLayer"], _json["quick"], _json["threads"]) = (d.Gpu.DebugLayerActive, _o.Quick, _pool.Threads);
            (_json["file"], _json["date"]) = (_o.File, DateTime.UtcNow.ToString("O"));
            (_json["budgetMiB"], _json["gpuUploadHeapSupported"]) = (v.LocalBudget / MiB, caps.GpuUploadHeap);
            if (_o.DebugLayer && !d.Gpu.DebugLayerActive)
            {
                Console.Error.WriteLine("The D3D12 debug layer is not installed (Windows optional feature \"Graphics Tools\").");
                return 1;
            }
            if (!caps.GpuUploadHeap)
            {
                Console.WriteLine($"{d.Gpu.AdapterName} has no GPU upload heap (Options16.GPUUploadHeapSupported is false): nothing to " +
                                  "test. It needs resizable BAR switched on in the firmware, and a driver and a Windows that support it.");
                WriteJson();
                return 0;
            }
            if (caps.Uma)
            {
                Console.WriteLine("This adapter shares system memory (UMA): the heap is then an ordinary upload heap, so the rates below " +
                                  "say nothing about resizable BAR.");
            }
            HeapProperties p = d.Native.GetCustomHeapProperties(0, HeapType.GpuUpload);
            Console.WriteLine($"GetCustomHeapProperties(GpuUpload): {p.Type}, {p.CPUPageProperty}, {p.MemoryPoolPreference}");
            _json["customHeapProperties"] = $"{p.Type}, {p.CPUPageProperty}, {p.MemoryPoolPreference}";
        }
        catch (Exception e) when (e is InvalidOperationException or ArgumentException or SharpGenException)
        {
            Console.Error.WriteLine($"cannot open the adapter: {e.Message}");
            return 1;
        }

        Check("create", Create);
        if (_o.Only.Contains("use"))
        {
            Console.WriteLine();
            Console.WriteLine("## use: each form as the kernels and uploads use a cache page (a list starts from COMMON)");
            foreach (UploadForm form in _o.Only.Contains("create") ? _created.ToArray() : UploadForm.All)
            {
                Check("use", d => Use(d, form), form.Name);
            }
            if (_json.ContainsKey("use"))
            {
                _gate["use"] = _usable.Count > 0;
                if (_usable.Count == 0)
                {
                    Fail("use: no form passed");
                }
            }
        }
        UploadForm? found = _usable.FirstOrDefault() ?? _created.FirstOrDefault();
        _form = UploadForm.All.FirstOrDefault(f => f.Name == _o.Form) ?? found ?? UploadForm.All[0];
        _json["form"] = _form.Name;
        if (_o.Only.Overlaps(Checks[2..]))
        {
            Console.WriteLine();
            Console.WriteLine($"The checks below use the form {_form.Name}.");
        }
        Check("bytes", Bytes);
        Check("cpu-write", CpuWrite);
        Check("gpu-read", GpuRead);
        Check("concurrent", Concurrent);
        Check("residency", Residency);
        return Finish();
    }

    private UploadDevice Open() => new(_o.Adapter, _o.DebugLayer, _log);

    private void Fail(string what)
    {
        _failures.Add(what);
        Console.WriteLine($"FAILED: {what}");
    }

    /// <summary>Runs one check on a device of its own and reports the debug layer's problems during it. A check that
    /// throws fails; one that lacks memory is left out.</summary>
    private void Check(string name, Action<UploadDevice> body, string? part = null)
    {
        if (!_o.Only.Contains(name))
        {
            return;
        }
        int mark = _log.Mark;
        string title = part is null ? name : $"{name} ({part})";
        try
        {
            using UploadDevice device = Open();
            body(device);
        }
        catch (NotEnoughMemoryException e)
        {
            Console.WriteLine($"{title}: not run: {e.Message}");
            _json[$"{name}Skipped"] = e.Message;
        }
        catch (Exception e) when (e is SharpGenException or InvalidOperationException or OutOfVideoMemoryException or
                                      TimeoutException or IOException or UnauthorizedAccessException or ArgumentException or
                                      NotSupportedException or OutOfMemoryException)
        {
            // An unusable form is a result of "use", not a failure of the run.
            if (name == "use")
            {
                Console.WriteLine($"{title}: ended by {e.GetType().Name}: {e.Message}");
            }
            else
            {
                Fail($"{title}: {e.GetType().Name}: {e.Message}");
            }
        }
        // Creation and use report theirs per case.
        if (name is not ("create" or "use") && _log.Since(mark) is { Length: > 0 } problems)
        {
            Fail($"{title}: debug layer messages");
            PrintMessages(problems);
        }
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

    private void WriteJson()
    {
        if (_o.Json is not null)
        {
            File.WriteAllText(_o.Json, _json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
            Console.WriteLine($"JSON: {Path.GetFullPath(_o.Json)}");
        }
    }

    /// <summary>The verdict by the plan's rule: every correctness check and both rates, correctness only, or neither.</summary>
    private int Finish()
    {
        Console.WriteLine();
        Console.WriteLine("## verdict");
        string[] correctness = ["create", "use", "bytes", "concurrent"], rates = ["cpu-write", "gpu-read"];
        foreach (string g in correctness.Concat(rates))
        {
            Console.WriteLine($"- {g}: {(_gate.TryGetValue(g, out bool ok) ? ok ? "passed" : "NOT PASSED" : "not decided by this run")}");
        }
        // Not decided is not passed, but it is no reason to stop either.
        bool wrong = correctness.Any(g => _gate.TryGetValue(g, out bool ok) && !ok);
        string verdict = wrong ? "stop: no form is correct, drop the GPU upload heap path"
            : _o.DebugLayer ? "states only: run again without the debug layer for the rates"
            : !correctness.Concat(rates).All(_gate.ContainsKey) ? "open: some checks were not decided by this run"
            : rates.All(g => _gate[g]) ? "go: build the path in the engine"
            : "build it as a selectable path with staging the default: correct, but a rate misses the gate here";
        Console.WriteLine($"{verdict}.");
        if (!_o.DebugLayer)
        {
            Console.WriteLine("Without the debug layer nothing here says that the states are valid: that takes a run with --debug-layer.");
        }
        else
        {
            Console.WriteLine($"Debug layer: {_log.Mark} warnings or errors in all, {_log.Notes} informational messages:");
            PrintMessages(_log.DistinctNotes.OrderByDescending(n => n.Count).Take(20));
        }
        Console.WriteLine(_failures.Count == 0 ? "Every check that ran passed." : $"{_failures.Count} FAILURES.");
        _json["gate"] = new JsonObject(_gate.Select(g => KeyValuePair.Create(g.Key, (JsonNode?)g.Value)));
        _json["verdict"] = verdict;
        _json["failures"] = new JsonArray(_failures.Select(f => (JsonNode)f).ToArray());
        _json["debugProblems"] = MessagesJson(_log.Since(0));
        _json["debugNotes"] = MessagesJson(_log.DistinctNotes);
        WriteJson();
        return _failures.Count == 0 ? 0 : 1;
    }

    // --------------------------------------------------------------- 1: create

    private void Create(UploadDevice d)
    {
        Console.WriteLine();
        Console.WriteLine("## create: committed buffers in the GPU upload heap");
        Console.WriteLine("| form | MiB | result | heap reported | VRAM +MiB | shared +MiB | debug layer |");
        Console.WriteLine("|---|---|---|---|---|---|---|");
        var json = new JsonArray();
        bool tried = false;
        foreach (UploadForm form in UploadForm.All)
        {
            bool valid = true, made = false;
            foreach (ulong size in new[] { 64 * MiB, GiB })
            {
                if (d.Room() < size)
                {
                    Console.WriteLine($"| {form.Name} | {size / MiB} | not tried: {d.Room() / MiB} MiB may be used | | | | |");
                    continue;
                }
                int mark = _log.Mark;
                VideoMemoryInfo before = d.Gpu.QueryVideoMemory(), after = before;
                string heap = "";
                using (UploadBuffer? b = d.TryCreate(form, size, form.Name, out string result))
                {
                    tried = true;
                    if (b is not null)
                    {
                        made = true;
                        after = d.Gpu.QueryVideoMemory();
                        HeapProperties p = b.Buffer.Resource.HeapProperties;
                        heap = $"{p.Type}, {p.CPUPageProperty}, {p.MemoryPoolPreference}";
                    }
                    d.DrainMessages();
                    (string Text, int Count)[] messages = _log.Since(mark);
                    valid &= b is not null && messages.Length == 0;
                    long local = (long)(after.LocalUsage - before.LocalUsage) / (long)MiB;
                    long shared = (long)(after.NonLocalUsage - before.NonLocalUsage) / (long)MiB;
                    Console.WriteLine($"| {form.Name} | {size / MiB} | {result} | {heap} | {local} | {shared} | " +
                                      $"{(!_o.DebugLayer ? "off" : messages.Length == 0 ? "silent" : $"{messages.Sum(m => m.Count)} messages")} |");
                    PrintMessages(messages);
                    json.Add(new JsonObject
                    {
                        ["form"] = form.Name, ["mib"] = size / MiB, ["result"] = result, ["heap"] = heap, ["localMiB"] = local,
                        ["sharedMiB"] = shared, ["messages"] = MessagesJson(messages),
                    });
                }
            }
            if (valid && made)
            {
                _created.Add(form);
            }
        }
        _json["create"] = json;
        if (!tried)
        {
            return;
        }
        _gate["create"] = _created.Count > 0;
        if (_created.Count == 0)
        {
            Fail("create: no form was accepted");
        }
    }

    // ------------------------------------------------------------------ 2: use

    /// <summary>The slot contents and what the matvec makes of them, computed from the default heap: what every later
    /// result is compared with.</summary>
    private sealed class References : IDisposable
    {
        public readonly UploadSource Ram;
        public readonly GpuBuffer Slots, X, Y;

        public References(UploadDevice d, GpuKernels kernels, CpuThreadPool pool)
        {
            GpuDevice gpu = d.Gpu;
            Ram = UploadSource.Ram(Patterns * (ulong)SlotBytes, pool);
            Slots = gpu.CreateBuffer(Ram.Bytes, GpuBufferKind.Device, "ref-slots");
            gpu.Upload(Slots.Slice(0), Ram.Base, Ram.Bytes);
            X = gpu.CreateBuffer(ExpertIn * 4, GpuBufferKind.Device, "ref-x");
            gpu.Upload(X, RandomFloats(ExpertIn).AsSpan());
            Y = gpu.CreateBuffer(Patterns * ExpertY, GpuBufferKind.Device, "ref-y");
            for (int p = 0; p < Patterns; p++)
            {
                kernels.MatVec(GgmlType.Q4_K, Slot(p), ExpertIn, ExpertOut, X, Result(p));
            }
            gpu.Flush("references");
        }

        public GpuBufferRange Slot(int pattern) => SlotOf(Slots, pattern);

        public GpuBufferRange Result(int pattern) => Y.Slice((ulong)pattern * ExpertY, ExpertY);

        public void Dispose()
        {
            Slots.Dispose();
            X.Dispose();
            Y.Dispose();
            Ram.Dispose();
        }
    }

    private static GpuBufferRange SlotOf(GpuBuffer buffer, int slot) => buffer.Slice((ulong)slot * SlotBytes, SlotBytes);

    private static GpuKernels Kernels(GpuDevice gpu) => new(gpu, KernelPaths.Defaults(gpu.Caps));

    private static float[] RandomFloats(int n)
    {
        var rng = new Random(1);
        return Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
    }

    private void Use(UploadDevice d, UploadForm form)
    {
        d.Need(128 * MiB, "use");
        GpuDevice gpu = d.Gpu;
        GpuKernels kernels = Kernels(gpu);
        using var refs = new References(d, kernels, _pool);
        using GpuBuffer y = gpu.CreateBuffer(4 * ExpertY, GpuBufferKind.Device, "y"), yRef = gpu.CreateBuffer(4 * ExpertY,
            GpuBufferKind.Device, "y-ref");
        using GpuBuffer copy = gpu.CreateBuffer(SlotBytes, GpuBufferKind.Device, "copy");
        using GpuBuffer table = gpu.CreateBuffer(16, GpuBufferKind.Device, "table"), tableRef = gpu.CreateBuffer(16,
            GpuBufferKind.Device, "table-ref");
        using var comparer = new GpuComparer(gpu, 1);
        d.DrainMessages();
        int mark = _log.Mark;
        using UploadBuffer page = d.Create(form, 64 * MiB, form.Name);
        GpuBuffer b = page.Buffer;
        d.DrainMessages();
        bool valid = _log.Since(mark).Length == 0;

        void Write(int slot, int pattern) => CopySlots([(nint)(b.MappedPointer + (long)slot * SlotBytes)],
            [(nint)(refs.Ram.Base + (long)pattern * SlotBytes)], 1);
        void Expect(int slot, int pattern)
        {
            kernels.MatVec(GgmlType.Q4_K, SlotOf(b, slot), ExpertIn, ExpertOut, refs.X, y.Slice(0, ExpertY));
            comparer.Compare(y.Slice(0, ExpertY), refs.Result(pattern), 0);
            comparer.Compare(SlotOf(b, slot), refs.Slot(pattern), 0);
        }
        // Commands on a list of their own, past the engine's state tracking.
        void Raw(Action<ID3D12GraphicsCommandList> record) => gpu.Wait(gpu.ExecuteIsolated(record, form.Name));

        var cases = new List<(string Name, Action Body)>
        {
            ("CPU write, root SRV read (COMMON promoted)", () =>
            {
                Write(0, 0);
                Expect(0, 0);
            }),
            ("SRV read, copy source, SRV read in one list (transitions)", () =>
            {
                Expect(0, 0);
                gpu.Copy(copy, 0, b, 0, SlotBytes);
                Expect(0, 0);
                comparer.Compare(copy, refs.Slot(0), 0);
            }),
            ("copy destination, compute queue, no barrier", () =>
            {
                Raw(list => list.CopyBufferRegion(b.Resource, SlotBytes, refs.Slots.Resource, SlotBytes, SlotBytes));
                Expect(1, 1);
            }),
            ($"copy destination, compute queue, transition from {form.State}", () =>
            {
                Raw(list =>
                {
                    // A buffer created in COMMON is back in it by now; one created in GENERIC_READ is, if it decays.
                    list.ResourceBarrier(ResourceBarrier.BarrierTransition(b.Resource, form.State, ResourceStates.CopyDest));
                    list.CopyBufferRegion(b.Resource, 2 * SlotBytes, refs.Slots.Resource, 2 * SlotBytes, SlotBytes);
                    list.ResourceBarrier(ResourceBarrier.BarrierTransition(b.Resource, ResourceStates.CopyDest, form.State));
                });
                Expect(2, 2);
            }),
            ("copy destination, then SRV read in one list (engine tracking)", () =>
            {
                gpu.Copy(SlotOf(b, 3), refs.Slot(3));
                Expect(3, 3);
            }),
            ("copy destination, copy queue, then compute reads", () =>
            {
                gpu.QueueCopy(SlotOf(b, 4), refs.Slot(4));
                gpu.SubmitCopies();
                Expect(4, 4);
            }),
            ("copy source, copy queue", () =>
            {
                gpu.QueueCopy(copy, SlotOf(b, 4));
                gpu.SubmitCopies();
                comparer.Compare(copy, refs.Slot(4), 0);
            }),
            ("CPU write after GPU use", () =>
            {
                Write(0, 5);
                Expect(0, 5);
            }),
            ("expert matvec over slots (expert page binding)", () =>
            {
                gpu.Upload(table, new uint[] { 0, 1, 2, 3 }.AsSpan());
                gpu.Upload(tableRef, new uint[] { 5, 1, 2, 3 }.AsSpan());
                kernels.MatVecExpert(GgmlType.Q4_K, ExpertPages.Single(b, SlotBytes), 0, ExpertIn, ExpertOut, refs.X, 4, table, 4, y);
                kernels.MatVecExpert(GgmlType.Q4_K, ExpertPages.Single(refs.Slots, SlotBytes), 0, ExpertIn, ExpertOut, refs.X, 4,
                    tableRef, 4, yRef);
                comparer.Compare(y, yRef, 0);
            }),
        };
        if (form.Uav)
        {
            cases.Add(("UAV write, then SRV read in one list", () =>
            {
                kernels.MatVec(GgmlType.Q4_K, refs.Slot(6), ExpertIn, ExpertOut, refs.X, SlotOf(b, 6).Slice(0, ExpertY));
                comparer.Compare(SlotOf(b, 6).Slice(0, ExpertY), refs.Result(6), 0);
            }));
        }

        Console.WriteLine();
        Console.WriteLine($"| {form.Name} | data | debug layer |");
        Console.WriteLine("|---|---|---|");
        var json = new JsonArray();
        foreach ((string name, Action body) in cases)
        {
            mark = _log.Mark;
            string data;
            try
            {
                comparer.Reset();
                body();
                (long words, uint first) = comparer.Read();
                data = words == 0 ? "right" : $"WRONG ({words} words, the first at {first})";
            }
            catch (Exception e) when (e is SharpGenException or InvalidOperationException or TimeoutException)
            {
                data = $"FAILED: {e.Message}";
                if (!gpu.IsLost)
                {
                    gpu.DiscardPendingWork(); // the next case starts with an empty list
                }
            }
            if (!gpu.IsLost)
            {
                d.DrainMessages();
            }
            (string Text, int Count)[] messages = _log.Since(mark);
            // The two raw copies ask how a transition must look: one of them may be the wrong way.
            bool probe = form.State != ResourceStates.Common && name.StartsWith("copy destination, compute queue", StringComparison.Ordinal);
            valid &= data == "right" && (messages.Length == 0 || probe);
            Console.WriteLine($"| {name} | {data} | {(!_o.DebugLayer ? "off" : messages.Length == 0 ? "silent" : "messages")} |");
            PrintMessages(messages);
            json.Add(new JsonObject { ["case"] = name, ["data"] = data, ["messages"] = MessagesJson(messages) });
            if (gpu.IsLost)
            {
                Console.WriteLine("The device is lost: the other cases of this form were not run.");
                valid = false;
                break;
            }
        }
        if (!form.Uav)
        {
            Console.WriteLine("| UAV write | not tried: created without the flag | |");
        }
        if (_json["use"] is not JsonObject forms)
        {
            _json["use"] = forms = new JsonObject();
        }
        forms[form.Name] = new JsonObject { ["valid"] = valid, ["cases"] = json };
        Console.WriteLine($"{form.Name}: {(valid ? "usable" : "NOT usable")}");
        if (valid)
        {
            _usable.Add(form);
        }
    }

    // ---------------------------------------------------------------- 3: bytes

    /// <summary>Copies experts as <see cref="ExpertUploader"/> does: pieces of 256 KiB split evenly over the pool. The
    /// interlocked end of a worker's job also drains its write-combining buffers.</summary>
    private void CopySlots(nint[] to, nint[] from, int count, int piece = 256 << 10)
    {
        int pieces = (SlotBytes + piece - 1) / piece;
        _pool.For(count * pieces, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                long at = (long)(i % pieces) * piece, n = Math.Min(piece, SlotBytes - at);
                Buffer.MemoryCopy((byte*)from[i / pieces] + at, (byte*)to[i / pieces] + at, n, n);
            }
        });
    }

    private void Bytes(UploadDevice d)
    {
        const int slots = 64;
        const ulong bytes = slots * (ulong)SlotBytes, chunk = 32 * MiB;
        d.Need(bytes, "bytes");
        NeedRam(bytes, "bytes");
        GpuDevice gpu = d.Gpu;
        using UploadSource source = UploadSource.Ram(bytes, _pool);
        using UploadBuffer page = d.Create(_form, bytes, "page");
        using GpuBuffer readback = gpu.CreateBuffer(chunk, GpuBufferKind.Readback, "readback");
        long wrong = 0;
        // The second round's pieces end inside cache lines, so threads share write-combined lines at their seams.
        int[] pieces = [256 << 10, (256 << 10) - 13, 256 << 10];
        for (int round = 0; round < pieces.Length; round++)
        {
            for (int s = 0; s < slots; s++)
            {
                // Another slot's bytes each round.
                CopySlots([(nint)(page.Buffer.MappedPointer + (long)s * SlotBytes)],
                    [(nint)(source.Base + (long)((s + round) % slots) * SlotBytes)], 1, pieces[round]);
            }
            for (ulong at = 0; at < bytes; at += chunk)
            {
                gpu.Copy(readback, 0, page.Buffer, at, chunk);
                gpu.Flush("bytes");
                for (ulong o = 0; o < chunk; o += MiB)
                {
                    ulong from = (at + o + (ulong)round * SlotBytes) % bytes;
                    if (!readback.AsSpan(o, (int)MiB).SequenceEqual(new ReadOnlySpan<byte>(source.Base + from, (int)MiB)))
                    {
                        wrong++;
                    }
                }
            }
        }
        // The GPU comparison the other checks rely on: equal is 0, one changed word is found.
        using var comparer = new GpuComparer(gpu, 2);
        using GpuBuffer a = gpu.CreateBuffer(SlotBytes, GpuBufferKind.Device, "a"), b = gpu.CreateBuffer(SlotBytes,
            GpuBufferKind.Device, "b");
        var data = new ReadOnlySpan<byte>(source.Base, SlotBytes);
        gpu.Upload(a, data);
        gpu.Upload(b, data);
        comparer.Compare(a, b, 0);
        gpu.Flush("compare");
        gpu.Upload(b, new uint[] { ~*(uint*)(source.Base + 4 * 12345) }.AsSpan(), 4 * 12345);
        comparer.Compare(a, b, 1);
        bool sound = comparer.Read(0, 1).Words == 0 && comparer.Read(1, 1) == (1, 12345);
        Console.WriteLine();
        Console.WriteLine($"## bytes: {pieces.Length} x {bytes / MiB} MiB written through the mapping and read back: {wrong} MiB differ; " +
                          $"the GPU comparison {(sound ? "finds a single changed word" : "DOES NOT WORK")}");
        _json["bytes"] = new JsonObject { ["wrongMiB"] = wrong, ["comparisonWorks"] = sound };
        _gate["bytes"] = wrong == 0 && sound;
        if (!_gate["bytes"])
        {
            Fail("bytes");
        }
    }

    /// <summary>Throws unless <paramref name="bytes"/> of RAM leave 3 GiB available.</summary>
    private static void NeedRam(ulong bytes, string what)
    {
        ulong available = SystemMemory.Query().Available;
        if (available < bytes + 3 * GiB)
        {
            throw new NotEnoughMemoryException($"{what} needs {bytes / MiB} MiB of RAM; {available / MiB} MiB are available and 3 GiB stay free");
        }
    }

    private static double Median(IEnumerable<double> values)
    {
        double[] v = values.Order().ToArray();
        return v[v.Length / 2];
    }

    private static JsonArray Numbers(IEnumerable<double> values) => new(values.Select(Finite).ToArray());

    /// <summary>JSON has no infinities (a timestamp region of zero length).</summary>
    private static JsonNode? Finite(double value) => double.IsFinite(value) ? value : null;
}
