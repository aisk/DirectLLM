using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Gpu;
using SharpGen.Runtime;
using Vortice.Direct3D12;

/// <summary>Spike for "Fewer readback copies in decode" (docs/roadmap.md): what a MoE decode step gains when a layer's
/// routing reaches the CPU in fewer copies, or without one. Synthetic buffers, no model; the engine's device, top-k and
/// slot map kernels (ReadbackChain.cs).
///   forms  which CPU-visible buffers a shader may write: HRESULT, debug layer messages, the bytes the CPU sees
///   read   CPU ns to read a layer's results from a readback heap, a write-back and a write-combined buffer
///   tail   GPU us of one layer's top-k, slot map and readback, by timestamps (support only)
///   chain  wall ms of a decode step per arm, in interleaved rounds: the result
/// Options: --only forms,read,tail,chain  --models qwen3,qwen4 (sizes of Qwen3-30B-A3B and Qwen4-35B-A3B)
///   --arms six,one,... (default all; "none" and "six" always run)  --misses 0,6 (% of the layers the CPU answers)
///   --quick  --rounds 20  --steps 30 (per round and arm)  --layers N  --residual N (floats; 0: no warmer, no lookahead)
///   --route-us X  --expert-us X (GPU time of a layer before and after the routing)  --cpu-us 300 (CPU time of a layer
///   with misses)  --engine-ms X (the engine's step, for the projection)  --adapter N  --json PATH
///   --debug-layer (checks states; its times mean nothing)  --compile: compile the shaders and stop, without a GPU.
/// Exit code: 0 the checks ran and every value was right (the verdict may still be no); 1 a check failed.</summary>
internal sealed unsafe class ReadbackBench
{
    private static readonly string[] Checks = ["forms", "read", "tail", "chain"];

    /// <summary>The engine-shaped sizes. Layers, experts and widths are the GGUFs'; the GPU times split the measured
    /// decode steps (11.7 ms; about 15 ms) roughly, and only set how much work surrounds the readback.</summary>
    private static readonly ReadbackModel[] Models =
    [
        new("qwen3", 48, 128, 2048, 2048, 100, 65, 11.7),
        new("qwen4", 40, 256, 2048, 8192, 220, 90, 15),
    ];

    private static readonly ReadbackArm[] Arms =
    [
        new("no-map", ReadbackWay.NoMap),
        new("none", ReadbackWay.None),
        new("six", ReadbackWay.Six),
        new("batched", ReadbackWay.Batched),
        new("four", ReadbackWay.Four),
        new("three", ReadbackWay.Three),
        new("one", ReadbackWay.One),
        new("direct-wc", ReadbackWay.Direct),
        new("direct-wc-stream", ReadbackWay.Direct, Stream: true),
        new("direct-wb", ReadbackWay.Direct, WriteBack: true),
    ];

    /// <summary>us a layer an arm must save against today's copies: the plan's gates (section 14), and for the change
    /// that only moves barriers a smaller one, because it costs a few lines.</summary>
    private static double Gate(ReadbackWay way) => way switch
    {
        ReadbackWay.One or ReadbackWay.Direct => 8,
        ReadbackWay.Batched => 2,
        _ => 4,
    };

    private sealed record Options
    {
        public HashSet<string> Only = [.. Checks];
        public string[] Models = ["qwen3", "qwen4"];
        public HashSet<string>? Arms;
        public double[] Misses = [0, 6];
        public int Rounds = 20, Steps = 30, Adapter = -1;
        public int? Layers, Residual;
        public double? RouteUs, ExpertUs, EngineMs;
        public double CpuUs = 300;
        public bool DebugLayer, Compile, Quick;
        public string? Json;
    }

    private readonly record struct Stats(double Median, double P10, double P90)
    {
        public static Stats Of(IEnumerable<double> values)
        {
            double[] v = values.Order().ToArray();
            double median = v.Length % 2 == 1 ? v[v.Length / 2] : (v[v.Length / 2 - 1] + v[v.Length / 2]) / 2;
            return new Stats(median, v[v.Length / 10], v[v.Length - 1 - v.Length / 10]);
        }

        public JsonObject Json() => new() { ["median"] = Median, ["p10"] = P10, ["p90"] = P90 };

        public string Text(int digits) => string.Create(CultureInfo.InvariantCulture,
            $"{Math.Round(Median, digits)} ({Math.Round(P10, digits)} to {Math.Round(P90, digits)})");
    }

    private readonly Options _o;
    private readonly DebugLog _log = new();
    private readonly JsonObject _json = new();
    private readonly List<string> _failures = [], _verdicts = [];

    private ReadbackBench(Options o) => _o = o;

    public static int Run(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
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
            var compiler = new ShaderCompiler("", Path.Combine(AppContext.BaseDirectory, "Shaders"));
            for (int mode = 0; mode <= 8; mode++)
            {
                CompiledShader s = compiler.CompileShader(ReadbackChain.ShaderFile, defines: ReadbackChain.Mode(mode));
                Console.WriteLine($"{s.File} MODE={mode}: {s.Bytecode.Length} bytes, {s.ConstantCount} constants, {s.SrvCount} SRVs, {s.UavCount} UAVs");
            }
            return 0;
        }
        return new ReadbackBench(o).RunAll();
    }

    private static Options Parse(string[] args)
    {
        var o = new Options();
        bool rounds = false, steps = false;
        for (int i = 0; i < args.Length; i++)
        {
            string option = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{option} needs a value");
            int Number(int min, int max) => Math.Clamp(int.Parse(Next()), min, max);
            double Us(double max) => Math.Clamp(double.Parse(Next()), 0, max);
            string[] Names(IEnumerable<string> known)
            {
                string[] names = Next().Split(',');
                string? bad = names.FirstOrDefault(n => !known.Contains(n));
                return bad is null ? names : throw new ArgumentException($"{option} {bad}: expected {string.Join(", ", known)}");
            }
            switch (option)
            {
                case "readback": break;
                case "--only": o.Only = [.. Names(Checks)]; break;
                case "--models": o.Models = Names(Models.Select(m => m.Name)); break;
                case "--arms": o.Arms = [.. Names(Arms.Select(a => a.Name)), "none", "six"]; break;
                case "--misses": o.Misses = Next().Split(',').Select(s => Math.Clamp(double.Parse(s), 0, 100)).ToArray(); break;
                case "--rounds": (o.Rounds, rounds) = (Number(1, 1000), true); break;
                case "--steps": (o.Steps, steps) = (Number(1, 1000), true); break;
                case "--layers": o.Layers = Number(2, 200); break;
                case "--residual": o.Residual = Number(0, 65536) & ~63; break;
                case "--route-us": o.RouteUs = Us(5000); break;
                case "--expert-us": o.ExpertUs = Us(5000); break;
                case "--cpu-us": o.CpuUs = Us(100_000); break;
                case "--engine-ms": o.EngineMs = double.Parse(Next()); break;
                case "--adapter": o.Adapter = Number(-1, 64); break;
                case "--json": o.Json = Next(); break;
                case "--debug-layer": o.DebugLayer = true; break;
                case "--compile": o.Compile = true; break;
                case "--quick": o.Quick = true; break;
                default: throw new ArgumentException($"readback: unknown argument {option}");
            }
        }
        if (o.Quick)
        {
            (o.Rounds, o.Steps) = (rounds ? o.Rounds : 3, steps ? o.Steps : 5);
        }
        return o;
    }

    private int RunAll()
    {
        try
        {
            using UploadDevice d = Open();
            Console.WriteLine($"# readback spike: {d.Gpu.AdapterName}, driver {d.Gpu.DriverVersion}{(d.Gpu.Caps.Uma ? ", UMA" : "")}" +
                              $"{(d.Gpu.DebugLayerActive ? ", DEBUG LAYER (times mean nothing)" : "")}{(_o.Quick ? ", quick" : "")}");
            (_json["adapter"], _json["driver"], _json["uma"]) = (d.Gpu.AdapterName, d.Gpu.DriverVersion, d.Gpu.Caps.Uma);
            (_json["debugLayer"], _json["quick"], _json["date"]) = (d.Gpu.DebugLayerActive, _o.Quick, DateTime.UtcNow.ToString("O"));
            if (_o.DebugLayer && !d.Gpu.DebugLayerActive)
            {
                Console.Error.WriteLine("The D3D12 debug layer is not installed (Windows optional feature \"Graphics Tools\").");
                return 1;
            }
            HeapProperties p = d.Native.GetCustomHeapProperties(0, HeapType.Readback);
            Console.WriteLine($"GetCustomHeapProperties(Readback): {p.CPUPageProperty}, {p.MemoryPoolPreference}");
        }
        catch (Exception e) when (e is InvalidOperationException or ArgumentException or SharpGenException)
        {
            Console.Error.WriteLine($"cannot open the adapter: {e.Message}");
            return 1;
        }

        if (_o.Only.Contains("forms"))
        {
            Forms();
        }
        foreach (ReadbackModel preset in Models.Where(m => _o.Models.Contains(m.Name)))
        {
            ReadbackModel m = preset with
            {
                Layers = _o.Layers ?? preset.Layers, Residual = _o.Residual ?? preset.Residual,
                RouteUs = _o.RouteUs ?? preset.RouteUs, ExpertUs = _o.ExpertUs ?? preset.ExpertUs,
                StepMs = _o.EngineMs ?? preset.StepMs,
            };
            Check("read", m, d => ReadRates(d, m));
            if (_o.Only.Contains("tail") || _o.Only.Contains("chain"))
            {
                Check(_o.Only.Contains("chain") ? "chain" : "tail", m, d => Chain(d, m));
            }
        }

        Console.WriteLine();
        if (_verdicts.Count > 0)
        {
            Console.WriteLine("## verdict");
            Console.WriteLine(_o.DebugLayer || _o.Quick ? "None: a quick or debug layer run times nothing reliably."
                : string.Join("\n", _verdicts.Select(v => "- " + v)));
        }
        if (_o.DebugLayer)
        {
            Console.WriteLine($"Debug layer: {_log.Mark} warnings or errors in all.");
            _json["debugProblems"] = Messages(_log.Since(0));
        }
        Console.WriteLine(_failures.Count == 0 ? "Correctness: every check passed." : $"Correctness: {_failures.Count} CHECKS FAILED.");
        _json["failures"] = new JsonArray(_failures.Select(f => (JsonNode)f).ToArray());
        _json["verdicts"] = new JsonArray(_verdicts.Select(f => (JsonNode)f).ToArray());
        if (_o.Json is not null)
        {
            File.WriteAllText(_o.Json, _json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
            Console.WriteLine($"JSON: {Path.GetFullPath(_o.Json)}");
        }
        return _failures.Count == 0 ? 0 : 1;
    }

    private UploadDevice Open() => new(_o.Adapter, _o.DebugLayer, _log);

    private void Fail(string what)
    {
        _failures.Add(what);
        Console.WriteLine($"FAILED: {what}");
    }

    private static bool Expected(Exception e) => e is SharpGenException or InvalidOperationException or OutOfVideoMemoryException
        or DeviceRemovedException or TimeoutException or ArgumentException or NotSupportedException;

    private static JsonArray Messages((string Text, int Count)[] messages) =>
        new(messages.Select(m => (JsonNode)new JsonObject { ["text"] = m.Text, ["count"] = m.Count }).ToArray());

    /// <summary>Runs a check on a device of its own; one that throws, or that the debug layer objects to, fails.</summary>
    private void Check(string name, ReadbackModel m, Action<UploadDevice> body)
    {
        if (!_o.Only.Contains(name))
        {
            return;
        }
        int mark = _log.Mark;
        try
        {
            using UploadDevice device = Open();
            body(device);
        }
        catch (Exception e) when (Expected(e))
        {
            Fail($"{name} ({m.Name}): {e.GetType().Name}: {e.Message}");
        }
        if (_log.Since(mark) is { Length: > 0 } problems)
        {
            Fail($"{name} ({m.Name}): debug layer messages");
            foreach ((string text, int count) in problems)
            {
                Console.WriteLine($"  {count}x {text}");
            }
        }
    }

    // ------------------------------------------------------------------ forms

    /// <summary>Which CPU-visible buffers take shader writes. The documentation: resources in a readback heap "must be
    /// created with COPY_DEST, and cannot be changed away from this", so a shader cannot write one; a custom heap with
    /// the same properties (GetCustomHeapProperties: write-back, L0) has no such rule. A form of the first kind that
    /// works here all the same is not to be used.</summary>
    private void Forms()
    {
        const int words = 4096;
        (UploadForm Form, bool Documented)[] forms =
        [
            (ReadbackChain.WriteBackForm, true),
            (new("custom-writecombine-uav (engine: HostVisible)", new HeapProperties(CpuPageProperty.WriteCombine, MemoryPool.L0),
                ResourceFlags.AllowUnorderedAccess, ResourceStates.Common), true),
            (new("readback-heap-uav, COPY_DEST", new HeapProperties(HeapType.Readback), ResourceFlags.AllowUnorderedAccess,
                ResourceStates.CopyDest), false),
            (new("readback-heap-uav, COMMON", new HeapProperties(HeapType.Readback), ResourceFlags.AllowUnorderedAccess,
                ResourceStates.Common), false),
            (new("readback-heap-uav, UNORDERED_ACCESS", new HeapProperties(HeapType.Readback), ResourceFlags.AllowUnorderedAccess,
                ResourceStates.UnorderedAccess), false),
        ];
        int reps = _o.Quick ? 10 : 200;
        Console.WriteLine();
        Console.WriteLine($"## forms: a shader writes {words * 4} bytes the CPU reads after the fence, {reps} times with new values");
        Console.WriteLine("| buffer | documented | created | wrong words | debug layer |");
        Console.WriteLine("|---|---|---|---|---|");
        var rows = new JsonArray();
        foreach ((UploadForm form, bool documented) in forms)
        {
            int mark = _log.Mark;
            string created = "-", ended = "";
            long wrong = -1;
            try
            {
                using UploadDevice d = Open();
                using UploadBuffer? b = d.TryCreate(form, words * 4, "readback-form", out created);
                d.DrainMessages();
                if (b is not null)
                {
                    wrong = 0;
                    ComputeKernel fill = d.Gpu.GetKernel(ReadbackChain.ShaderFile, ReadbackChain.Mode(2));
                    var data = new Span<uint>(b.Buffer.MappedPointer, words);
                    for (uint r = 1; r <= reps; r++)
                    {
                        d.Gpu.Dispatch(fill, words / 64, 1, 1, [r, words], [], [b.Buffer]);
                        d.Gpu.Flush("readback form");
                        for (int i = 0; i < words; i++)
                        {
                            wrong += data[i] == ReadbackPattern.Hash(r, (uint)i) ? 0 : 1;
                        }
                    }
                }
            }
            catch (Exception e) when (Expected(e))
            {
                ended = $"{e.GetType().Name}: {e.Message}";
            }
            (string Text, int Count)[] problems = _log.Since(mark);
            Console.WriteLine($"| {form.Name} | {(documented ? "yes" : "no")} | {created} | {(ended != "" ? ended : wrong < 0 ? "-" : wrong)} | " +
                              $"{(!_o.DebugLayer ? "off" : problems.Length == 0 ? "silent" : $"{problems.Sum(p => p.Count)} messages")} |");
            foreach ((string text, int count) in problems)
            {
                Console.WriteLine($"  {count}x {text}");
            }
            // A failing undocumented form is an answer; a failing documented one is a failure of the run only when it was
            // created and then gave wrong bytes or an objection.
            if (documented && created == "ok" && (wrong != 0 || ended != "" || problems.Length > 0))
            {
                Fail($"forms: {form.Name}");
            }
            rows.Add(new JsonObject
            {
                ["form"] = form.Name, ["documented"] = documented, ["created"] = created, ["wrongWords"] = wrong,
                ["ended"] = ended, ["debug"] = Messages(problems),
            });
        }
        _json["forms"] = rows;
    }

    // ------------------------------------------------------------------- read

    /// <summary>CPU time to copy a layer's results to plain memory, right after the GPU wrote them. Every layer has a slot
    /// of its own and one sample reads them all once, so nothing is read from the CPU's caches and a sample is long
    /// enough for the clock.</summary>
    private void ReadRates(UploadDevice d, ReadbackModel m)
    {
        const int header = 128; // ids, weights, table and the status word's 16 bytes, rounded up
        int slot = (header + (m.Embedding + m.Residual) * 4 + 4095) & ~4095, slots = 48, words = slot / 4 * slots;
        int reps = _o.Quick ? 10 : 100;
        (string Name, int Bytes)[] sizes =
        [
            ("routing", header),
            ("+ residual (a hit layer)", header + m.Residual * 4),
            ("+ residual + norm (a missing layer)", header + (m.Residual + m.Embedding) * 4),
        ];
        GpuDevice gpu = d.Gpu;
        ComputeKernel fill = gpu.GetKernel(ReadbackChain.ShaderFile, ReadbackChain.Mode(2));
        using GpuBuffer vram = gpu.CreateBuffer((ulong)words * 4, GpuBufferKind.Device, "read-source");
        using GpuBuffer readback = gpu.CreateBuffer((ulong)words * 4, GpuBufferKind.Readback, "read-readback");
        using GpuBuffer combined = gpu.CreateBuffer((ulong)words * 4, GpuBufferKind.HostVisible, "read-write-combined");
        using UploadBuffer? back = d.TryCreate(ReadbackChain.WriteBackForm, (ulong)words * 4, "read-write-back", out string created);
        var memories = new List<(string Name, GpuBuffer Buffer, bool Stream)> { ("readback heap, copied to", readback, false) };
        if (back is not null)
        {
            memories.Add(("write-back, shader-written", back.Buffer, false));
        }
        else
        {
            Console.WriteLine($"No write-back buffer for shaders: {created}");
        }
        memories.Add(("write-combined, shader-written", combined, false));
        if (Sse41.IsSupported)
        {
            memories.Add(("write-combined, streaming loads", combined, true));
        }

        Console.WriteLine();
        Console.WriteLine($"## read, {m.Name}: CPU ns per layer to copy the results to plain memory, median (p10 to p90) of {reps}");
        Console.WriteLine("| memory | " + string.Join(" | ", sizes.Select(s => $"{s.Name}, {s.Bytes} B")) + " |");
        Console.WriteLine("|---|" + string.Concat(Enumerable.Repeat("---|", sizes.Length)));
        var json = new JsonArray();
        var target = (byte*)NativeMemory.AlignedAlloc((nuint)slot, 64);
        try
        {
            uint tag = 0;
            foreach ((string name, GpuBuffer buffer, bool stream) in memories)
            {
                var cells = new List<string>();
                foreach ((string size, int bytes) in sizes)
                {
                    var ns = new List<double>();
                    long wrong = 0;
                    for (int r = -3; r < reps; r++)
                    {
                        tag++;
                        // 65535 groups at most: far more than the 2 MiB written here.
                        gpu.Dispatch(fill, (uint)((words + 63) / 64), 1, 1, [tag, (uint)words], [],
                            [buffer.Kind == GpuBufferKind.Readback ? vram : buffer]);
                        if (buffer.Kind == GpuBufferKind.Readback)
                        {
                            gpu.Copy(buffer, 0, vram, 0, (ulong)words * 4);
                        }
                        gpu.Flush("readback read");
                        if (stream)
                        {
                            Sse2.MemoryFence();
                        }
                        long start = Stopwatch.GetTimestamp();
                        for (int s = 0; s < slots; s++)
                        {
                            ReadbackChain.Load(target, buffer.MappedPointer + (long)s * slot, bytes, stream);
                        }
                        double elapsed = Stopwatch.GetElapsedTime(start).TotalNanoseconds / slots;
                        // The last slot read is still in the target.
                        for (int i = 0; i < bytes / 4; i++)
                        {
                            wrong += ((uint*)target)[i] == ReadbackPattern.Hash(tag, (uint)((slots - 1) * (slot / 4) + i)) ? 0 : 1;
                        }
                        if (r >= 0)
                        {
                            ns.Add(elapsed);
                        }
                    }
                    if (wrong > 0)
                    {
                        Fail($"read ({m.Name}): {name}: {wrong} wrong words");
                    }
                    Stats stats = Stats.Of(ns);
                    cells.Add(stats.Text(0));
                    json.Add(new JsonObject
                    {
                        ["memory"] = name, ["what"] = size, ["bytes"] = bytes, ["ns"] = stats.Json(), ["wrongWords"] = wrong,
                    });
                }
                Console.WriteLine($"| {name} | {string.Join(" | ", cells)} |");
            }
        }
        finally
        {
            NativeMemory.AlignedFree(target);
        }
        _json[$"read-{m.Name}"] = json;
    }

    // ------------------------------------------------------------ tail, chain

    private sealed class ArmResult
    {
        public readonly List<double> Ms = [], RoundMs = [], RecordUs = [], WaitUs = [], ReadUs = [];
        public int Copies, ChecksumErrors;
        public long WrongWords;

        public bool Right => ChecksumErrors == 0 && WrongWords == 0;
    }

    private void Chain(UploadDevice d, ReadbackModel m)
    {
        using var chain = new ReadbackChain(d, m) { CpuMicroseconds = _o.CpuUs };
        List<ReadbackArm> arms = Arms.Where(a => _o.Arms?.Contains(a.Name) ?? true).ToList();
        if (chain.WriteBackError is string error)
        {
            Console.WriteLine($"{m.Name}: no write-back buffer for shaders ({error}): direct-wb is left out");
            arms.RemoveAll(a => a.WriteBack);
        }
        if (!Sse41.IsSupported)
        {
            arms.RemoveAll(a => a.Stream);
        }
        // The clocks settle during the first calibration; the second one counts.
        chain.Calibrate(m.RouteUs / chain.Route.Dispatches);
        chain.Route = (chain.Calibrate(m.RouteUs / chain.Route.Dispatches), chain.Route.Dispatches);
        chain.Expert = (chain.Calibrate(m.ExpertUs / chain.Expert.Dispatches), chain.Expert.Dispatches);

        // Correctness first: the status word of a non-finite logit, the reset, and every byte of a step.
        foreach (ReadbackArm arm in arms)
        {
            long before = chain.WrongWords;
            chain.Poison(arm);
            chain.Step(arm, new bool[m.Layers], everything: true);
            if (chain.WrongWords != before || !chain.ChecksumIsRight())
            {
                Fail($"chain ({m.Name}): {arm.Name}: status word, reset or full read wrong ({chain.FirstWrong ?? "checksum"})");
            }
        }
        if (_o.Only.Contains("tail"))
        {
            Tail(chain, m, arms);
        }
        if (!_o.Only.Contains("chain"))
        {
            return;
        }
        foreach (double misses in _o.Misses)
        {
            Steps(chain, m, arms, misses);
        }
    }

    private void Tail(ReadbackChain chain, ReadbackModel m, List<ReadbackArm> arms)
    {
        const int repeats = 64;
        int reps = _o.Quick ? 5 : 31;
        var samples = arms.ToDictionary(a => a.Name, _ => new List<double>());
        for (int r = -2; r < reps; r++)
        {
            foreach (ReadbackArm arm in arms)
            {
                double us = chain.TailUs(arm, repeats);
                if (r >= 0)
                {
                    samples[arm.Name].Add(us);
                }
            }
        }
        double none = Stats.Of(samples["none"]).Median;
        Console.WriteLine();
        Console.WriteLine($"## tail, {m.Name}: GPU us of a layer's top-k, slot map and readback, {repeats} in one list, median (p10 to p90) of {reps}");
        Console.WriteLine("Support only: in one list every buffer also goes back to the UAV state, which the end of the engine's list does.");
        Console.WriteLine("| arm | us | beyond none |");
        Console.WriteLine("|---|---|---|");
        var json = new JsonArray();
        foreach (ReadbackArm arm in arms)
        {
            Stats s = Stats.Of(samples[arm.Name]);
            Console.WriteLine($"| {arm.Name} | {s.Text(2)} | {s.Median - none:F2} |");
            json.Add(new JsonObject { ["arm"] = arm.Name, ["us"] = s.Json(), ["beyondNoneUs"] = s.Median - none });
        }
        _json[$"tail-{m.Name}"] = json;
    }

    /// <summary>The arms in rounds of rotating order over the same miss patterns. What counts is the difference to
    /// "six" within a round, so slow drift of clocks cancels.</summary>
    private void Steps(ReadbackChain chain, ReadbackModel m, List<ReadbackArm> arms, double missPercent)
    {
        const int warm = 3;
        int misses = (int)Math.Round(m.Layers * missPercent / 100);
        var results = arms.ToDictionary(a => a.Name, _ => new ArmResult());
        for (int round = 0; round < _o.Rounds; round++)
        {
            for (int a = 0; a < arms.Count; a++)
            {
                ReadbackArm arm = arms[(a + round) % arms.Count];
                ArmResult result = results[arm.Name];
                long wrong = chain.WrongWords;
                var ms = new List<double>();
                for (int s = -warm; s < _o.Steps; s++)
                {
                    // The first step reads and checks every byte of every layer.
                    double step = chain.Step(arm, Pattern(m.Layers, misses, round * 1009 + s), everything: s == -warm);
                    if (s < 0)
                    {
                        continue;
                    }
                    ms.Add(step);
                    result.RecordUs.Add(chain.RecordUs);
                    result.WaitUs.Add(chain.WaitUs);
                    result.ReadUs.Add(chain.ReadUs);
                    result.Copies = chain.Copies;
                }
                result.Ms.AddRange(ms);
                result.RoundMs.Add(Stats.Of(ms).Median);
                result.ChecksumErrors += chain.ChecksumIsRight() ? 0 : 1;
                result.WrongWords += chain.WrongWords - wrong;
            }
        }

        string title = $"{m.Name}, {misses} of {m.Layers} layers with misses";
        Console.WriteLine();
        Console.WriteLine($"## chain, {title}: {_o.Rounds} rounds x {_o.Steps} steps per arm, median (p10 to p90)");
        Console.WriteLine($"Layer: {chain.Route.Dispatches} x {chain.Route.Iterations} iterations ({m.RouteUs} us), then {chain.Expert.Dispatches} x " +
                          $"{chain.Expert.Iterations} ({m.ExpertUs} us); residual {m.Residual * 4} B; {_o.CpuUs} us of CPU per layer with misses. " +
                          $"\"engine\": the saving on a step of {m.StepMs} ms.");
        Console.WriteLine("| arm | copies a step | step ms | record + submit us a layer | wait us | read us | saved us a layer, by round | saved ms a step | engine |");
        Console.WriteLine("|---|---|---|---|---|---|---|---|---|");
        ArmResult six = results["six"];
        var saved = new Dictionary<string, Stats>();
        var json = new JsonArray();
        foreach (ReadbackArm arm in arms)
        {
            ArmResult r = results[arm.Name];
            Stats s = Stats.Of(r.RoundMs.Zip(six.RoundMs, (mine, today) => (today - mine) * 1000 / m.Layers));
            saved[arm.Name] = s;
            double ms = s.Median * m.Layers / 1000, gain = (m.StepMs / (m.StepMs - ms) - 1) * 100;
            double PerLayer(List<double> us) => Stats.Of(us).Median / m.Layers;
            Stats step = Stats.Of(r.Ms);
            Console.WriteLine($"| {arm.Name} | {r.Copies} | {step.Text(3)} | {PerLayer(r.RecordUs):F1} | {PerLayer(r.WaitUs):F1} | " +
                              $"{PerLayer(r.ReadUs):F2} | {s.Text(1)} | {ms:F2} | {gain:+0.0;-0.0}% |");
            if (!r.Right)
            {
                Fail($"chain, {title}: {arm.Name}: {r.WrongWords} wrong words, {r.ChecksumErrors} rounds with a wrong checksum" +
                     $"{(chain.FirstWrong is string first ? $" (first of the run: {first})" : "")}");
            }
            json.Add(new JsonObject
            {
                ["arm"] = arm.Name, ["copies"] = r.Copies, ["ms"] = step.Json(), ["recordUsPerLayer"] = PerLayer(r.RecordUs),
                ["waitUsPerLayer"] = PerLayer(r.WaitUs), ["readUsPerLayer"] = PerLayer(r.ReadUs), ["savedUsPerLayer"] = s.Json(),
                ["savedMs"] = ms, ["engineGainPercent"] = gain, ["wrongWords"] = r.WrongWords, ["checksumErrors"] = r.ChecksumErrors,
            });
        }
        string split = $"the readback costs {saved["none"].Median:F1} us a layer ({saved["none"].Median * m.Layers / 1000:F2} ms a step)";
        if (saved.TryGetValue("no-map", out Stats bare))
        {
            split += $", the slot map dispatch {bare.Median - saved["none"].Median:F1} more";
        }
        Console.WriteLine($"Split: {split}.");
        _json[$"chain-{m.Name}-{misses}"] = new JsonObject
        {
            ["layers"] = m.Layers, ["misses"] = misses, ["engineMs"] = m.StepMs, ["rounds"] = _o.Rounds, ["steps"] = _o.Steps,
            ["arms"] = json,
        };
        _verdicts.Add($"{title}: {split}");
        foreach (ReadbackArm arm in arms.Where(a => a.Way is not (ReadbackWay.NoMap or ReadbackWay.None or ReadbackWay.Six)))
        {
            _verdicts.Add($"{title}: {arm.Name}: {Verdict(arm, results, saved)}");
        }
    }

    private static string Verdict(ReadbackArm arm, Dictionary<string, ArmResult> results, Dictionary<string, Stats> saved)
    {
        if (!results[arm.Name].Right || !results["six"].Right)
        {
            return "NO: wrong values";
        }
        Stats s = saved[arm.Name];
        double gate = Gate(arm.Way);
        string what = $"saves {s.Text(1)} us a layer, gate {gate}: ";
        if (s.Median < gate)
        {
            // Under half the gate the copies are not worth a change; between, the engine decides (plan, section 14).
            return what + (s.Median < gate / 2 ? "NO" : "below the gate");
        }
        // Writing to host memory costs a second write path and a heap kind, so it has to beat the one copy.
        if (arm.Way == ReadbackWay.Direct && saved.TryGetValue("one", out Stats one) && s.Median < one.Median + 2)
        {
            return what + "passes, but NO: less than 2 us better than \"one\"";
        }
        return what + (s.P10 >= gate ? "GO" : "at the gate, within noise: run again with more rounds");
    }

    /// <summary>Which layers miss: exactly <paramref name="misses"/> of them, the same for every arm.</summary>
    private static bool[] Pattern(int layers, int misses, int seed)
    {
        var pattern = new bool[layers];
        var rng = new Random(seed);
        for (int left = misses; left > 0;)
        {
            int l = rng.Next(layers);
            if (!pattern[l])
            {
                pattern[l] = true;
                left--;
            }
        }
        return pattern;
    }
}
