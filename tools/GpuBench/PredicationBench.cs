using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Gpu;
using Vortice.Direct3D12;

/// <summary>Spike for "The decode route wait" (docs/roadmap.md): can several MoE layers go in one submission, with D3D12
/// predication skipping the rest after a layer whose experts are not all in VRAM? Synthetic buffers, no model.
///   skip      predicated Dispatch and ExecuteIndirect: do they skip, and what do a skipped and a taken one cost
///   boundary  what a submission boundary costs, with and without a wait for it
///   poll      is a status word in a mapped readback buffer visible before its submission completes, and is it right
///   chain     ms per step of a 48-layer decode: the engine's scheme against the predicated ones
/// Options: --only skip,boundary,poll,chain  --quick  --rates 100,98,94,89,50 (% of layers without a miss)
///   --groups 4,8,16,48 (layers per submission)  --ahead 2  --layers 48  --route-us 100  --expert-us 65 (GPU time per
///   layer before and after the routing)  --route-n 13  --expert-n 7 (dispatches)  --cpu-us 300 (CPU time of a layer
///   with misses)  --rounds 5  --steps 20  --frames 8  --engine-ms 11.7 (the engine's step, for the projection)
///   --adapter N  --debug-layer (checks states; do not time with it)  --json PATH
///   --compile: compile the shaders and stop, without touching a GPU.</summary>
internal sealed unsafe class PredicationBench
{
    private const string ShaderFile = "predication_spike.hlsl";

    /// <summary>The roadmap's gate: decode +8%.</summary>
    private const double GateGain = 0.08;

    private sealed record Options
    {
        public HashSet<string> Only = ["skip", "boundary", "poll", "chain"];
        public double[] Rates = [100, 98, 94, 89, 50];
        public int[] Groups = [4, 8, 16, 48];
        public int Ahead = 2, Layers = 48, RouteN = 13, ExpertN = 7, Rounds = 5, Steps = 20, Frames = 8, Adapter = -1;
        public double RouteUs = 100, ExpertUs = 65, CpuUs = 300, EngineMs = 11.7;
        public bool DebugLayer, Compile, Quick;
        public string? Json;
    }

    private readonly record struct Stats(double Median, double P10, double P90)
    {
        public static Stats Of(IEnumerable<double> values)
        {
            double[] v = values.Order().ToArray();
            return new Stats(v[v.Length / 2], v[v.Length / 10], v[Math.Min(v.Length - 1, v.Length * 9 / 10)]);
        }

        public JsonObject Json() => new() { ["median"] = Median, ["p10"] = P10, ["p90"] = P90 };
    }

    private readonly Options _o;
    private readonly SpikeDevice _device;
    private readonly SpikeKernel _work, _map, _countKernel, _set, _payload;
    private readonly JsonObject _json = new();
    private int _failures;

    public static int Run(string[] args)
    {
        Options o = Parse(args);
        var compiler = new ShaderCompiler(cacheDirectory: "", Path.Combine(AppContext.BaseDirectory, "Shaders"));
        CompiledShader[] shaders = Enumerable.Range(0, 5).Select(mode => compiler.CompileShader(ShaderFile,
            defines: new Dictionary<string, string> { ["MODE"] = mode.ToString() })).ToArray();
        if (o.Compile)
        {
            foreach (CompiledShader s in shaders)
            {
                Console.WriteLine($"{s.File}: {s.Bytecode.Length} bytes, {s.ConstantCount} constants, {s.SrvCount} SRVs, {s.UavCount} UAVs");
            }
            return 0;
        }
        using var device = new SpikeDevice(o.Adapter, o.Frames, o.DebugLayer);
        return new PredicationBench(o, device, shaders).RunAll();
    }

    private static Options Parse(string[] args)
    {
        var o = new Options();
        for (int i = 0; i < args.Length; i++)
        {
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value");
            switch (args[i])
            {
                case "--only":
                    o.Only = Next().Split(',').ToHashSet();
                    if (o.Only.FirstOrDefault(s => s is not ("skip" or "boundary" or "poll" or "chain")) is string bad)
                    {
                        throw new ArgumentException($"--only {bad}: expected skip, boundary, poll or chain");
                    }
                    break;
                case "--rates": o.Rates = Next().Split(',').Select(double.Parse).ToArray(); break;
                case "--groups": o.Groups = Next().Split(',').Select(int.Parse).ToArray(); break;
                case "--ahead": o.Ahead = Math.Max(1, int.Parse(Next())); break;
                case "--layers": o.Layers = Math.Clamp(int.Parse(Next()), 2, 255); break;
                case "--route-n": o.RouteN = Math.Clamp(int.Parse(Next()), 1, 100); break;
                case "--expert-n": o.ExpertN = Math.Clamp(int.Parse(Next()), 1, 60); break;
                case "--route-us": o.RouteUs = double.Parse(Next()); break;
                case "--expert-us": o.ExpertUs = double.Parse(Next()); break;
                case "--cpu-us": o.CpuUs = double.Parse(Next()); break;
                case "--engine-ms": o.EngineMs = double.Parse(Next()); break;
                case "--rounds": o.Rounds = Math.Max(1, int.Parse(Next())); break;
                case "--steps": o.Steps = Math.Max(1, int.Parse(Next())); break;
                case "--frames": o.Frames = Math.Max(2, int.Parse(Next())); break;
                case "--adapter": o.Adapter = int.Parse(Next()); break;
                case "--json": o.Json = Next(); break;
                case "--debug-layer": o.DebugLayer = true; break;
                case "--compile": o.Compile = true; break;
                case "--quick": o.Quick = true; break;
                case "predication": break;
                default: throw new ArgumentException($"predication: unknown argument {args[i]}");
            }
        }
        // A step is one submission at most: keep it far below the 2 s TDR limit.
        if (o.Layers * (o.RouteUs + o.ExpertUs) > 100_000 || o.Groups.Any(g => g < 1))
        {
            throw new ArgumentException("a step may take at most 100 ms of GPU time, and a group needs a layer");
        }
        if (o.Quick)
        {
            (o.Rounds, o.Steps) = (2, 5);
        }
        return o;
    }

    private PredicationBench(Options o, SpikeDevice device, CompiledShader[] shaders)
    {
        (_o, _device) = (o, device);
        (_work, _map, _countKernel, _set, _payload) = (device.Kernel(shaders[0]), device.Kernel(shaders[1]),
            device.Kernel(shaders[2]), device.Kernel(shaders[3]), device.Kernel(shaders[4]));
    }

    private int RunAll()
    {
        Console.WriteLine($"# predication spike: {_device.AdapterName}, driver {_device.Driver}" +
                          $"{(_o.DebugLayer ? ", DEBUG LAYER (times mean nothing)" : "")}{(_o.Quick ? ", quick" : "")}");
        _json["adapter"] = _device.AdapterName;
        _json["driver"] = _device.Driver;
        _json["debugLayer"] = _o.DebugLayer;
        _json["quick"] = _o.Quick;
        _json["date"] = DateTime.UtcNow.ToString("O");
        if (_o.Only.Contains("skip"))
        {
            Skip();
        }
        if (_o.Only.Contains("poll"))
        {
            Poll();
        }
        if (_o.Only.Contains("boundary") || _o.Only.Contains("chain"))
        {
            var chain = new PredicationChain(_device, _work, _map, _o.Layers, _o.Ahead);
            // The clocks settle during the first calibration; the second one counts.
            chain.Calibrate(_o.RouteUs / (_o.RouteN + 2));
            var load = new ChainLoad("engine-shaped", _o.RouteN, chain.Calibrate(_o.RouteUs / (_o.RouteN + 2)), _o.ExpertN,
                chain.Calibrate(_o.ExpertUs / _o.ExpertN), _o.CpuUs);
            Console.WriteLine();
            Console.WriteLine($"Layer: {load.RouteDispatches} + 2 dispatches of {load.RouteIterations} iterations " +
                              $"({_o.RouteUs} us), then {load.ExpertDispatches} of {load.ExpertIterations} ({_o.ExpertUs} us).");
            if (_o.Only.Contains("boundary"))
            {
                Boundary(chain, load);
            }
            if (_o.Only.Contains("chain"))
            {
                Chain(chain, load);
            }
        }
        Console.WriteLine();
        if (_device.DebugMessages > 0)
        {
            Fail($"{_device.DebugMessages} debug layer messages");
        }
        Console.WriteLine(_failures == 0 ? "Correctness: every check passed." : $"Correctness: {_failures} CHECKS FAILED.");
        _json["failures"] = _failures;
        if (_o.Json is not null)
        {
            File.WriteAllText(_o.Json, _json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
            Console.WriteLine($"JSON: {Path.GetFullPath(_o.Json)}");
        }
        return _failures == 0 ? 0 : 1;
    }

    private void Fail(string what)
    {
        _failures++;
        Console.WriteLine($"FAILED: {what}");
    }

    // ------------------------------------------------------------------- skip

    /// <summary>M commands under each kind of condition: whether each of them ran, and GPU ns per command.</summary>
    private void Skip()
    {
        const int m = 256;
        int reps = _o.Quick ? 9 : 51;
        SpikeBuffer acc = _device.Buffer(m * 4, HeapType.Default), readback = _device.Buffer(m * 4, HeapType.Readback);
        SpikeBuffer zero = _device.Buffer(m * 4, HeapType.Upload), ones = _device.Buffer(m * 4, HeapType.Upload);
        SpikeBuffer gpuWord = _device.Buffer(64, HeapType.Default), cpuWord = _device.Buffer(64, HeapType.Default);
        SpikeBuffer cpuWords = _device.Buffer(64, HeapType.Upload), args = _device.Buffer(64, HeapType.Default);
        SpikeBuffer state = _device.Buffer(240 * 64 * 4, HeapType.Default);
        zero.Words(m).Clear();
        ones.Words(m).Fill(1);
        // 0: zero; 8: low dword; 16: high dword; 32: dispatch arguments (1, 1, 1).
        cpuWords.Words(16).Clear();
        cpuWords.Words(16)[2] = 1;
        cpuWords.Words(16)[5] = 1;
        cpuWords.Words(16)[8..11].Fill(1);
        _device.Copy(cpuWord, 0, cpuWords, 0, 64);
        _device.WaitSpin(_device.Submit());

        void Count(int i, SpikeBuffer? a = null, uint offset = 0, SpikeBuffer? count = null) =>
            _device.Dispatch(_countKernel, 1, [(uint)i], null, acc, args: a, argsOffset: offset, count: count);
        void All(Action<int> one)
        {
            for (int i = 0; i < m; i++)
            {
                one(i);
            }
        }
        void Set(SpikeBuffer buffer, uint x, uint y, uint z) => _device.Dispatch(_set, 1, [0, x, y, z], null, buffer);
        void Dispatches() => All(i => Count(i));

        // Name, whether the commands must run, set-up outside the timed region, the timed commands.
        var cases = new List<(string Name, bool Runs, Action? Before, Action Body)>
        {
            ("dispatch", true, null, Dispatches),
            ("predicate from the CPU, taken", true, () => _device.Predicate(cpuWord, 0), Dispatches),
            ("predicate from the CPU, skipped", false, () => _device.Predicate(cpuWord, 8), Dispatches),
            ("  only the high dword set, skipped", false, () => _device.Predicate(cpuWord, 16), Dispatches),
            ("  skip-if-zero, taken", true, () => _device.Predicate(cpuWord, 8, skipIfZero: true), Dispatches),
            ("  skip-if-zero, skipped", false, () => _device.Predicate(cpuWord, 0, skipIfZero: true), Dispatches),
            ("predicate from this list, taken", true, () => { Set(gpuWord, 0, 0, 0); _device.Predicate(gpuWord, 0); },
                Dispatches),
            ("predicate from this list, skipped", false, () => { Set(gpuWord, 1, 0, 0); _device.Predicate(gpuWord, 0); },
                Dispatches),
            // The chain's map writes the word its own predicate was read from: the value read first must hold.
            ("  word set after SetPredication, taken", true,
                () => { Set(gpuWord, 0, 0, 0); _device.Predicate(gpuWord, 0); Set(gpuWord, 1, 0, 0); }, Dispatches),
            ("  SetPredication per dispatch, taken", true, () => Set(gpuWord, 0, 0, 0),
                () => All(i => { _device.Predicate(gpuWord, 0); Count(i); })),
            ("  SetPredication per dispatch, skipped", false, () => Set(gpuWord, 1, 0, 0),
                () => All(i => { _device.Predicate(gpuWord, 0); Count(i); })),
            ("indirect, arguments from this list, taken", true, () => Set(args, 1, 1, 1), () => All(i => Count(i, args))),
            ("indirect, arguments from this list, zero", false, () => Set(args, 0, 1, 1), () => All(i => Count(i, args))),
            ("indirect, count from this list, taken", true, () => Set(gpuWord, 1, 0, 0),
                () => All(i => Count(i, cpuWord, 32, gpuWord))),
            ("indirect, count from this list, zero", false, () => Set(gpuWord, 0, 0, 0),
                () => All(i => Count(i, cpuWord, 32, gpuWord))),
            ("copy, predicated, taken", true, () => _device.Predicate(cpuWord, 0),
                () => All(i => _device.Copy(acc, i * 4, ones, i * 4, 4))),
            ("copy, predicated, skipped", false, () => _device.Predicate(cpuWord, 8),
                () => All(i => _device.Copy(acc, i * 4, ones, i * 4, 4))),
        };

        Console.WriteLine();
        Console.WriteLine($"## skip: {m} commands per list, GPU ns per command, median (p10-p90) of {reps}");
        Console.WriteLine("| command | must run | ran | UAV barrier between | no barrier |");
        Console.WriteLine("|---|---|---|---|---|");
        var rows = new JsonArray();
        foreach ((string name, bool runs, Action? before, Action body) in cases)
        {
            int ran = 0, wrong = 0;
            Stats Measure(bool barriers)
            {
                _device.UavBarriers = barriers;
                var ns = new List<double>();
                for (int r = -3; r < reps; r++)
                {
                    double ms = _device.Time(() =>
                    {
                        _device.Copy(acc, 0, zero, 0, m * 4);
                        before?.Invoke();
                    }, body, () =>
                    {
                        _device.EndPredicate();
                        _device.Copy(readback, 0, acc, 0, m * 4);
                    });
                    ran = 0;
                    foreach (uint word in readback.Words(m))
                    {
                        ran += word == 0 ? 0 : 1;
                        wrong += word == (runs ? 1u : 0u) ? 0 : 1;
                    }
                    if (r >= 0)
                    {
                        ns.Add(ms * 1e6 / m);
                    }
                }
                _device.UavBarriers = true;
                return Stats.Of(ns);
            }
            Stats with = Measure(true), without = Measure(false);
            Console.WriteLine($"| {name.Trim()} | {(runs ? "yes" : "no")} | {ran}/{m} | {Text(with, 0)} | {Text(without, 0)} |");
            if (wrong > 0)
            {
                Fail($"skip: {name.Trim()}: {wrong} commands ran when they should not have, or did not run");
            }
            rows.Add(new JsonObject
            {
                ["case"] = name.Trim(), ["mustRun"] = runs, ["ran"] = ran, ["of"] = m, ["wrong"] = wrong,
                ["nsWithBarrier"] = with.Json(), ["nsWithoutBarrier"] = without.Json(),
            });
        }

        // The cost of a skip must not depend on the work skipped.
        double heavy = Median(reps, () => _device.Time(() => _device.Predicate(cpuWord, 8), () =>
        {
            for (int i = 0; i < 64; i++)
            {
                _device.Dispatch(_work, 240, [0, 4096, 0, 0], ones, state);
            }
        }, _device.EndPredicate)) * 1e6 / 64;
        Console.WriteLine($"A skipped dispatch of a large kernel: {heavy:F0} ns.");

        // What the predicate word costs a layer: UAV -> PREDICATION, SetPredication, PREDICATION -> UAV.
        double plain = Median(reps, () => _device.Time(null, () => All(_ => Set(gpuWord, 0, 0, 0))));
        double predicated = Median(reps, () => _device.Time(null, () => All(_ =>
        {
            Set(gpuWord, 0, 0, 0);
            _device.Predicate(gpuWord, 0);
        }), _device.EndPredicate));
        double word = (predicated - plain) * 1e6 / m;
        Console.WriteLine($"Predicate word written, transitioned, read and transitioned back, beyond the write and its " +
                          $"UAV barrier: {word:F0} ns per layer.");
        string immediate = "not supported on compute lists";
        if (_device.HasImmediateWrites)
        {
            readback.Words(1)[0] = 0;
            _device.Predicate(cpuWord, 8);
            _device.WriteImmediate(readback, 0, 7, WriteBufferImmediateMode.MarkerOut);
            _device.EndPredicate();
            _device.WaitSpin(_device.Submit());
            immediate = readback.Words(1)[0] == 7 ? "runs under a skipping predicate (as documented: not in the list)"
                : "is skipped by a predicate (the poll arms of chain then rely on the fence)";
        }
        Console.WriteLine($"WriteBufferImmediate: {immediate}.");
        _json["skip"] = new JsonObject
        {
            ["cases"] = rows, ["skippedLargeDispatchNs"] = heavy, ["predicateWordNsPerLayer"] = word,
            ["writeBufferImmediate"] = immediate,
        };
    }

    private static double Median(int reps, Func<double> sample)
    {
        for (int i = 0; i < 3; i++)
        {
            sample();
        }
        return Stats.Of(Enumerable.Range(0, reps).Select(_ => sample())).Median;
    }

    private static string Text(Stats s, int digits) =>
        $"{s.Median.ToString("F" + digits)} ({s.P10.ToString("F" + digits)}-{s.P90.ToString("F" + digits)})";

    // ------------------------------------------------------------------- poll

    /// <summary>One submission writes a payload and a status word into a mapped readback buffer, then keeps the GPU busy
    /// (the tail). The CPU polls the word: is it seen before the fence, by how much, and is the payload whole then? The
    /// last arm is the documented way, a submission boundary and its fence.</summary>
    private void Poll()
    {
        const int words = 2048;
        const uint timeoutMs = 100;
        int reps = _o.Quick ? 50 : 500;
        SpikeBuffer rows = _device.Buffer(words * 4, HeapType.Default), readback = _device.Buffer((words + 16) * 4, HeapType.Readback);
        SpikeBuffer status = _device.Buffer(16, HeapType.Default);
        SpikeBuffer state = _device.Buffer(240 * 64 * 4, HeapType.Default), unused = _device.Buffer(8192, HeapType.Upload);
        void Burn(int dispatches)
        {
            for (int i = 0; i < dispatches; i++)
            {
                _device.Dispatch(_work, 240, [0, 1024, 0, 0], unused, state);
            }
        }
        double one = Median(9, () => _device.Time(null, () => Burn(16))) / 16;
        Console.WriteLine();
        Console.WriteLine($"## poll: {words * 4} bytes and a status word, {reps} submissions per row, times in us, median (p10-p90)");
        Console.WriteLine("| status written by | tail | seen before the fence | seen ahead of the fence by | after its expected time | payload incomplete when seen |");
        Console.WriteLine("|---|---|---|---|---|---|");
        var result = new JsonArray();
        uint tag = 0;
        string[] arms = _device.HasImmediateWrites
            ? ["copy", "immediate, marker out", "own submission"] : ["copy", "own submission"];
        foreach (double tailUs in new[] { 200.0, 1000.0 })
        {
            int tail = Math.Clamp((int)Math.Round(tailUs / 1000 / one), 1, 512);
            double tailMs = tail * one;
            foreach (string arm in arms)
            {
                int early = 0, torn = 0, late = 0, wrong = 0;
                var lead = new List<double>();
                for (int r = -10; r < reps; r++)
                {
                    tag++;
                    Burn(4);
                    _device.Dispatch(_payload, words / 64, [tag, words], null, rows);
                    _device.Dispatch(_set, 1, [0, tag, 0, 0], null, status);
                    _device.Copy(readback, 0, rows, 0, words * 4);
                    ulong own = 0;
                    if (arm == "immediate, marker out")
                    {
                        _device.WriteImmediate(readback, words * 4, tag, WriteBufferImmediateMode.MarkerOut);
                    }
                    else
                    {
                        _device.Copy(readback, words * 4, status, 0, 4);
                    }
                    if (arm == "own submission")
                    {
                        own = _device.Submit();
                    }
                    Burn(tail);
                    ulong fence = _device.Submit();
                    var mapped = (uint*)readback.Mapped;
                    long limit = Stopwatch.GetTimestamp() + timeoutMs * Stopwatch.Frequency / 1000;
                    bool seen = false, done = false;
                    while (!seen && !done && Stopwatch.GetTimestamp() < limit)
                    {
                        // The fence first: a word seen after it completed is no early sight.
                        done = _device.IsComplete(fence);
                        seen = own != 0 ? _device.IsComplete(own) : Volatile.Read(ref mapped[words]) == tag;
                        if (!seen)
                        {
                            Thread.SpinWait(20);
                        }
                    }
                    long at = Stopwatch.GetTimestamp();
                    int bad = seen ? Mismatches(mapped, words, tag) : 0;
                    _device.WaitSpin(fence);
                    double ahead = Stopwatch.GetElapsedTime(at).TotalMicroseconds;
                    int after = Mismatches(mapped, words, tag) + (mapped[words] == tag ? 0 : 1);
                    if (r < 0)
                    {
                        continue;
                    }
                    wrong += after == 0 ? 0 : 1;
                    if (seen && !done)
                    {
                        early++;
                        lead.Add(ahead);
                    }
                    else
                    {
                        late++;
                    }
                    torn += bad == 0 ? 0 : 1;
                }
                Stats? s = lead.Count > 0 ? Stats.Of(lead) : null;
                double? lag = s is Stats x ? tailMs * 1000 - x.Median : null;
                Console.WriteLine($"| {arm} | {tailMs * 1000:F0} | {early}/{reps} | {(s is Stats t ? Text(t, 0) : "-")} | " +
                                  $"{(lag is double d ? d.ToString("F0") : "-")} | {torn}/{early + late} |");
                if (wrong > 0)
                {
                    Fail($"poll: {arm}: {wrong} payloads wrong after the fence");
                }
                if (arm == "own submission" && torn > 0)
                {
                    Fail($"poll: {arm}: {torn} payloads incomplete after their own fence");
                }
                result.Add(new JsonObject
                {
                    ["arm"] = arm, ["tailUs"] = tailMs * 1000, ["submissions"] = reps, ["early"] = early,
                    ["incompleteWhenSeen"] = torn, ["wrongAfterFence"] = wrong, ["leadUs"] = s?.Json(), ["lagUs"] = lag,
                });
            }
        }
        Console.WriteLine("The documentation promises neither: D3D12 says to use a fence before the CPU reads, and the " +
                          "marker-out specification says the word may land before other caches are flushed. A clean run " +
                          "describes this driver only.");
        _json["poll"] = result;
    }

    private static int Mismatches(uint* data, int words, uint tag)
    {
        uint value = tag * 0x9E3779B1u;
        int bad = 0;
        for (uint i = 0; i < words; i++)
        {
            bad += data[i] == (value ^ i) ? 0 : 1;
        }
        return bad;
    }

    // --------------------------------------------------------- boundary, chain

    private sealed class ArmResult
    {
        public readonly List<double> Ms = [], RecordMs = [], RoundMedians = [];
        public int StateErrors, RowErrors, LateRows;
        public double Submissions;

        public Stats Stats => Stats.Of(Ms);

        /// <summary>Spread of the rounds' medians: what an A/B difference has to beat.</summary>
        public double RoundSpread => RoundMedians.Max() - RoundMedians.Min();
    }

    /// <summary>Runs the arms in alternating rounds over the same miss patterns.</summary>
    private Dictionary<string, ArmResult> RunArms(PredicationChain chain, ChainLoad load, IReadOnlyList<ChainArm> arms,
        double residentPercent)
    {
        const int warm = 3;
        int misses = (int)Math.Round(_o.Layers * (100 - residentPercent) / 100);
        var results = arms.ToDictionary(a => a.Name, _ => new ArmResult());
        for (int round = 0; round < _o.Rounds; round++)
        {
            for (int a = 0; a < arms.Count; a++)
            {
                // Rotate the order, so no arm always follows the same one.
                ChainArm arm = arms[(a + round) % arms.Count];
                ArmResult result = results[arm.Name];
                int rowErrors = chain.RowErrors, lateRows = chain.LateRows;
                var ms = new List<double>();
                ulong submissions = 0;
                for (int s = -warm; s < _o.Steps; s++)
                {
                    bool[] pattern = Pattern(misses, round * 1000 + s);
                    ulong before = _device.Submissions;
                    double step = chain.Step(arm, load, pattern);
                    if (s >= 0)
                    {
                        ms.Add(step);
                        result.RecordMs.Add(chain.RecordMs);
                        submissions += _device.Submissions - before;
                    }
                }
                result.Submissions += (double)submissions / _o.Steps / _o.Rounds;
                result.Ms.AddRange(ms);
                result.RoundMedians.Add(Stats.Of(ms).Median);
                result.StateErrors += chain.Verify() ? 0 : 1;
                result.RowErrors += chain.RowErrors - rowErrors;
                result.LateRows += chain.LateRows - lateRows;
            }
        }
        foreach ((string name, ArmResult r) in results)
        {
            if (r.StateErrors > 0 || r.RowErrors > 0)
            {
                Fail($"{name} at {residentPercent}%: {r.StateErrors} rounds with a wrong final state, {r.RowErrors} wrong rows");
            }
        }
        return results;
    }

    /// <summary>Which layers miss: exactly <paramref name="misses"/> of them, the same for every arm.</summary>
    private bool[] Pattern(int misses, int seed)
    {
        var pattern = new bool[_o.Layers];
        var rng = new Random(seed + 7919 * misses);
        for (int left = misses; left > 0;)
        {
            int l = rng.Next(_o.Layers);
            if (!pattern[l])
            {
                pattern[l] = true;
                left--;
            }
        }
        return pattern;
    }

    private static JsonObject ArmJson(ArmResult r) => new()
    {
        ["ms"] = r.Stats.Json(), ["roundSpreadMs"] = r.RoundSpread, ["recordMs"] = Stats.Of(r.RecordMs).Median,
        ["submissions"] = r.Submissions, ["stateErrors"] = r.StateErrors, ["rowErrors"] = r.RowErrors,
        ["lateRows"] = r.LateRows,
    };

    private void Boundary(PredicationChain chain, ChainLoad shaped)
    {
        ChainArm[] arms =
        [
            new("one submission, no readback", Group: _o.Layers, Copies: false),
            new("one submission", Group: _o.Layers),
            new("one per layer", Group: 1),
            new("two per layer, no wait", Wait: false),
            new("two per layer, spin on the route fence", Wait: true),
            new("two per layer, block on the route fence", Wait: true, Event: true),
        ];
        var json = new JsonArray();
        foreach (ChainLoad load in new[] { shaped with { Name = "small", RouteIterations = 1, ExpertIterations = 1 }, shaped })
        {
            Dictionary<string, ArmResult> results = RunArms(chain, load, arms, 100);
            Stats one = results[arms[1].Name].Stats;
            Console.WriteLine();
            Console.WriteLine($"## boundary, {load.Name} dispatches: {_o.Layers} layers, ms per step, median (p10-p90) of " +
                              $"{_o.Rounds} x {_o.Steps}");
            Console.WriteLine("| submissions | count | ms | round spread | record + submit ms | us per extra submission | us per layer |");
            Console.WriteLine("|---|---|---|---|---|---|---|");
            foreach (ChainArm arm in arms)
            {
                ArmResult r = results[arm.Name];
                double extra = r.Stats.Median - one.Median;
                double count = r.Submissions - results[arms[1].Name].Submissions;
                string per = count > 0.5 ? (extra * 1000 / count).ToString("F1") : "-";
                Console.WriteLine($"| {arm.Name} | {r.Submissions:F0} | {Text(r.Stats, 3)} | {r.RoundSpread:F3} | " +
                                  $"{Stats.Of(r.RecordMs).Median:F3} | {per} | {extra * 1000 / _o.Layers:F1} |");
                JsonObject row = ArmJson(r);
                (row["load"], row["arm"]) = (load.Name, arm.Name);
                json.Add(row);
            }
        }
        _json["boundary"] = json;
    }

    private void Chain(PredicationChain chain, ChainLoad load)
    {
        const string today = "today (two per layer, wait)";
        var arms = new List<ChainArm> { new(today) };
        arms.AddRange(_o.Groups.Select(g => new ChainArm($"predicated, {g} per submission", ChainSkip.Predication, g)));
        int middle = _o.Groups.Contains(8) ? 8 : _o.Groups[_o.Groups.Length / 2];
        arms.Add(new ChainArm($"indirect count, {middle} per submission", ChainSkip.IndirectCount, middle));
        if (_device.HasImmediateWrites)
        {
            arms.Add(new ChainArm($"predicated, {_o.Layers} per submission, polled (not guaranteed)",
                ChainSkip.Predication, _o.Layers, Poll: true));
        }
        double needed = _o.EngineMs * (1 - 1 / (1 + GateGain));
        Console.WriteLine();
        Console.WriteLine($"## chain: {_o.Layers} layers, {load.CpuMicroseconds:F0} us of CPU per layer with misses, ms per " +
                          $"step, median (p10-p90) of {_o.Rounds} x {_o.Steps}");
        Console.WriteLine($"\"engine\": the saving applied to a step of {_o.EngineMs} ms; +{GateGain * 100:F0}% needs {needed:F2} ms.");
        var json = new JsonArray();
        var verdicts = new List<string>();
        foreach (double rate in _o.Rates)
        {
            List<ChainArm> here = rate >= 100
                ? [.. arms, new ChainArm("no readback, no wait (bound)", Group: middle, Copies: false)] : arms;
            Dictionary<string, ArmResult> results = RunArms(chain, load, here, rate);
            ArmResult reference = results[today];
            Console.WriteLine();
            Console.WriteLine($"{rate}% of the layers fully resident ({Math.Round(_o.Layers * (100 - rate) / 100)} with misses)");
            Console.WriteLine("| scheme | ms | round spread | submissions | record + submit ms | saved ms | engine | late rows |");
            Console.WriteLine("|---|---|---|---|---|---|---|---|");
            (string Name, double Saved, double Noise) best = ("none", double.MinValue, 0);
            foreach (ChainArm arm in here)
            {
                ArmResult r = results[arm.Name];
                double saved = reference.Stats.Median - r.Stats.Median;
                Console.WriteLine($"| {arm.Name} | {Text(r.Stats, 2)} | {r.RoundSpread:F2} | {r.Submissions:F0} | " +
                                  $"{Stats.Of(r.RecordMs).Median:F2} | {saved:F2} | {Gain(saved):+0.0;-0.0}% | {r.LateRows} |");
                // Only what the documentation allows, and what gave the right state here, can carry the decision.
                if (arm.Skip != ChainSkip.None && !arm.Poll && r.StateErrors + r.RowErrors == 0 && saved > best.Saved)
                {
                    best = (arm.Name, saved, Math.Max(r.RoundSpread, reference.RoundSpread));
                }
                JsonObject row = ArmJson(r);
                (row["residentPercent"], row["arm"], row["savedMs"], row["engineGainPercent"]) =
                    (rate, arm.Name, saved, Gain(saved));
                json.Add(row);
            }
            verdicts.Add($"{rate}%: {best.Name}, saves {best.Saved:F2} ms (engine {Gain(best.Saved):+0.0;-0.0}%, round spread " +
                         $"{best.Noise:F2}): {(best.Saved - best.Noise >= needed ? "reaches the gate" : best.Saved >= needed ? "at the gate, within noise" : "below the gate")}");
        }
        Console.WriteLine();
        Console.WriteLine("Best scheme that waits on fences only:");
        foreach (string verdict in verdicts)
        {
            Console.WriteLine("- " + verdict);
        }
        _json["chain"] = json;
        _json["neededMs"] = needed;
    }

    private double Gain(double savedMs) => (_o.EngineMs / (_o.EngineMs - savedMs) - 1) * 100;
}
