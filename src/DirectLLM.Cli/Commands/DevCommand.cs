using System.CommandLine;
using System.Diagnostics;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.Selection;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev</c>: developer tools, hidden from the root help.</summary>
internal static class DevCommand
{
    public static Command Create()
    {
        var cmd = new Command("dev", "Developer tools (keys, kernels, tokenize, parity, memory, hog, catalog, ctxbench, prefix-swap, kvq, expert-sim, env)") { Hidden = true };
        cmd.Subcommands.Add(Keys());
        cmd.Subcommands.Add(Kernels());
        cmd.Subcommands.Add(Tokenize());
        cmd.Subcommands.Add(Parity());
        cmd.Subcommands.Add(Memory());
        cmd.Subcommands.Add(Hog());
        cmd.Subcommands.Add(CatalogCommand.Create());
        cmd.Subcommands.Add(CtxBenchCommand.Create());
        cmd.Subcommands.Add(PrefixSwapCommand.Create());
        cmd.Subcommands.Add(KvqCommand.Create());
        cmd.Subcommands.Add(ExpertSimCommand.Create());
        cmd.Subcommands.Add(EnvCommand.Create());
        // The help of a hidden command prints nothing, so `dllm dev` lists the tools itself.
        cmd.SetAction(_ =>
        {
            Console.WriteLine("Developer tools: dllm dev <tool> --help");
            foreach (Command c in cmd.Subcommands)
            {
                Console.WriteLine($"  {c.Name,-10} {c.Description}");
            }
        });
        return cmd;
    }

    private static Command Keys()
    {
        var markdown = new Option<bool>("--markdown") { Description = "Print the table as Markdown (docs/reference.md)" };
        var cmd = new Command("keys", "List the debug keys of --debug key=value and DLLM_DEBUG") { markdown };
        cmd.SetAction(r =>
        {
            if (r.GetValue(markdown))
            {
                Console.WriteLine("| Key | Values | Default | Effect |");
                Console.WriteLine("|---|---|---|---|");
                foreach (DebugKeys.Key k in DebugKeys.All)
                {
                    Console.WriteLine($"| `{k.Name}` | {k.Values} | {k.Default} | {k.Effect} |");
                }
                return;
            }
            Console.WriteLine("Debug keys: --debug key=value (repeatable) or DLLM_DEBUG=key=value,key=value (the flag wins)");
            foreach (DebugKeys.Key k in DebugKeys.All)
            {
                Console.WriteLine($"  {k.Name,-26} {k.Values,-30} default {k.Default}");
                Console.WriteLine($"  {"",-26} {k.Effect}");
            }
            Console.WriteLine();
            Console.WriteLine("Kernel-path selectors (kernel=<selector>:<candidate>):");
            foreach (IKernelSelector s in KernelSelectors.All)
            {
                Console.WriteLine($"  {s.Id,-26} {string.Join(" / ", s.Candidates),-30} safe {s.Safe}");
                Console.WriteLine($"  {"",-26} {s.Description}");
            }
        });
        return cmd;
    }

    /// <summary><c>dllm dev kernels</c>: every kernel-path candidate's known-answer check on a device, pass or fail,
    /// without reading or writing the calibration cache (for WARP and for hardware nobody here has).</summary>
    private static Command Kernels()
    {
        var cmd = new Command("kernels", "Run every kernel-path candidate's known-answer check on the device and print pass / fail (--device gpu:N, warp)")
            { CliOptions.Device };
        cmd.SetAction(r =>
        {
            (ComputeDevice where, int? adapter) = CliOptions.ParseDevice(r.GetValue(CliOptions.Device));
            if (where == ComputeDevice.Cpu || (adapter is null && !GpuDevice.IsHardwareAvailable()))
            {
                Console.Error.WriteLine("error: no GPU to check (--device gpu:N or warp)");
                return 1;
            }
            using var device = new GpuDevice(KernelCalibration.DeviceOptions(adapter ?? -1));
            Console.WriteLine($"{device.AdapterName}: {device.Caps.Describe()}");
            int failed = 0;
            foreach ((IKernelSelector s, string c, CheckResult? result, string? gated) in
                     KernelCalibration.CheckAll(new CalibrationContext(device), device.Caps))
            {
                string verdict = gated is not null ? $"gated   {gated}"
                    : result!.Value.Passed ? $"pass    error {result.Value.Error:E1}"
                    : $"FAIL    {result.Value.Reason}";
                if (result is { Passed: false })
                {
                    failed++;
                }
                Console.WriteLine($"  {s.Id,-16} {c,-10} {verdict}");
            }
            Console.WriteLine(failed == 0 ? "All runnable candidates pass." : $"{failed} candidate(s) failed.");
            return failed == 0 ? 0 : 2;
        });
        return cmd;
    }

    private static Command Tokenize()
    {
        var prompt = new Option<string>("--prompt", "-p") { Required = true };
        var noSpecial = new Option<bool>("--no-parse-special");
        var ids = new Option<bool>("--ids") { Description = "Print only the id list" };
        var cmd = new Command("tokenize", "Tokenize a prompt") { CliOptions.Model, prompt, noSpecial, ids };
        cmd.SetAction(r =>
        {
            using GgufFile f = GgufFile.Open(r.GetValue(CliOptions.Model)!);
            BpeTokenizer tok = BpeTokenizer.FromGguf(f);
            List<int> t = tok.Encode(r.GetValue(prompt)!, !r.GetValue(noSpecial));
            if (r.GetValue(ids))
            {
                Console.WriteLine($"[{string.Join(", ", t)}]");
                return;
            }
            foreach (int id in t)
            {
                Console.WriteLine($"{id,6} -> '{Encoding.UTF8.GetString(tok.TokenBytes(id))}'");
            }
            Console.WriteLine($"Total number of tokens: {t.Count}");
        });
        return cmd;
    }

    private static Command Parity()
    {
        var file = new Option<string>("--kl-base") { Description = "Logits file from llama-perplexity --kl-divergence-base", Required = true };
        var chunks = new Option<int>("--chunks") { DefaultValueFactory = _ => int.MaxValue };
        var save = new Option<string>("--save") { Description = "Also write our log-probs in the same layout, as a reference for another build" };
        var cmd = CliOptions.WithLoadOptions(new Command("parity", "Teacher-forced logits comparison against llama.cpp")
            { CliOptions.Model, file, chunks, save, CliOptions.Threads });
        cmd.SetAction(r =>
        {
            var reference = new LlamaLogitsFile(r.GetValue(file)!);
            using Engine engine = Engine.Load(r.GetValue(CliOptions.Model)!,
                CliOptions.ToEngineOptions(r, contextSize: Math.Max(reference.NCtx, 16), measurement: true) with { Log = Console.Error.WriteLine });
            Console.Error.WriteLine(engine.DeviceSummary);
            var sw = Stopwatch.StartNew();
            ParityReport report = LogitsParity.Compare(engine, reference, r.GetValue(chunks), r.GetValue(save));
            Console.WriteLine($"{report} ({sw.Elapsed.TotalSeconds:F1}s)");
        });
        return cmd;
    }

    private static Command Memory()
    {
        var probe = new Option<int>("--probe-gib") { Description = "Also allocate this many GiB in buffers of --buffer-mib and time a GPU read of each (VRAM or system memory)" };
        var bufferMib = new Option<int>("--buffer-mib") { Description = "Size of a probe buffer (default 1024)", DefaultValueFactory = _ => 1024 };
        var sizes = new Option<string>("--sizes-mib") { Description = "Probe buffers of these sizes in this order instead (comma-separated MiB, e.g. 1024,256,64,4)" };
        var step = new Option<bool>("--step") { Description = "Allocate the probe buffers one at a time, sampling and probing after each (where the card starts to demote)" };
        var segments = new Option<bool>("--segments") { Description = "Also print the adapter's D3DKMT segments (all processes: commit limit, committed, resident) at each sample" };
        var hold = new Option<double>("--hold-gib") { Description = "Hold this many GiB in this process first, as hog-vram does, before the probe buffers" };
        var watch = new Option<int>("--watch") { Description = "Sample every second for this many seconds" };
        var elastic = new Option<int>("--elastic") { Description = "Give the last N probe buffers the expert-cache pages' residency priority (below normal) instead of the default (high)" };
        var cmd = new Command("memory", "Print the memory signals (DXGI, PDH, D3DKMT, RAM) and optionally probe buffers")
        {
            CliOptions.Device, probe, bufferMib, sizes, step, segments, hold, watch, elastic,
        };
        cmd.SetAction(r =>
        {
            using var device = new GpuDevice(new GpuDeviceOptions { AdapterIndex = CliOptions.ParseDevice(r.GetValue(CliOptions.Device)).Adapter ?? -1 });
            using var p = new WindowsMemoryProbe(device);
            Console.WriteLine($"{device.AdapterName}: sources {p.Sources}");
            ulong size = (ulong)Math.Max(64, r.GetValue(bufferMib)) << 20;
            List<ulong> plan = r.GetValue(sizes) is { Length: > 0 } list
                ? list.Split(',').Select(x => ulong.Parse(x.Trim()) << 20).ToList()
                : Enumerable.Repeat(size, (int)(((ulong)r.GetValue(probe) << 30) / size)).ToList();
            int count = plan.Count;
            var buffers = new List<GpuBuffer>();
            using GpuDevice.HeldVideoMemory? held = r.GetValue(hold) > 0
                ? device.HoldVideoMemory((ulong)(r.GetValue(hold) * (1UL << 30))) : null;
            using var rp = new ResidencyProbe(device);
            void Report(double sampleMs)
            {
                MemorySnapshot s = p.Sample();
                Console.WriteLine($"{s.Describe()} (sample {sampleMs:F2} ms, PDH collect {p.PdhCollectMilliseconds:F1} ms)");
                if (r.GetValue(segments))
                {
                    PrintSegments(device);
                }
                if (buffers.Count > 0)
                {
                    var sw = Stopwatch.StartNew();
                    double[] bw = rp.MeasureReadBandwidth(buffers.Select(b => (GpuBufferRange)b).ToList());
                    Console.WriteLine($"  read probe ({sw.Elapsed.TotalMilliseconds:F1} ms): " +
                        string.Join(" ", bw.Select(b => $"{b / 1e9:F0}")) + " GB/s");
                }
            }
            try
            {
                for (int i = 0; i < count; i++)
                {
                    buffers.Add(device.CreateBuffer(plan[i], GpuBufferKind.Device, $"probe-{i}"));
                    if (i >= count - r.GetValue(elastic))
                    {
                        device.SetResidencyPriority(buffers[i], GpuDevice.ElasticPriority(i));
                    }
                    if (r.GetValue(step))
                    {
                        Thread.Sleep(1100); // PDH collects once a second
                        Console.WriteLine($"[{buffers.Count}: {plan[i] >> 20} MiB]");
                        Report(0);
                    }
                }
                for (int t = 0; t <= r.GetValue(watch); t++)
                {
                    if (t > 0)
                    {
                        Thread.Sleep(1000);
                    }
                    var sw = Stopwatch.StartNew();
                    p.Sample();
                    Report(sw.Elapsed.TotalMilliseconds);
                }
            }
            finally
            {
                foreach (GpuBuffer b in buffers)
                {
                    b.Dispose();
                }
            }
        });
        return cmd;
    }

    private static void PrintSegments(GpuDevice device)
    {
        static string M(ulong b) => $"{b >> 20}";
        if (KmtStatistics.QuerySegments(device.AdapterLuid) is not { } segs)
        {
            Console.WriteLine("  segments: query failed");
            return;
        }
        foreach (KmtStatistics.Segment g in segs)
        {
            Console.WriteLine($"  segment {g.Id}{(g.Aperture ? " (aperture)" : "")}: limit {M(g.CommitLimit)} MiB, committed " +
                              $"{M(g.Committed)}, resident {M(g.Resident)}, evicted by class " +
                              string.Join("/", g.EvictedByClass.Select(M)) + " MiB");
        }
        foreach (bool local in new[] { true, false })
        {
            if (KmtStatistics.QueryGroupUsage(device.AdapterLuid, local) is { } u)
            {
                Console.WriteLine($"  {(local ? "local" : "non-local")} group: allocated {M(u[0])}, free {M(u[1])}, zero " +
                                  $"{M(u[2])}, modified {M(u[3])}, standby {M(u[4])} MiB");
            }
        }
    }

    /// <summary>RAM a RAM hog always leaves available, whatever it is asked for: the machine must not run out.</summary>
    private const ulong RamHogLeaves = 4UL << 30;

    private static Command Hog()
    {
        var gib = new Option<double>("--gib") { Description = "GiB of VRAM to hold" };
        var ramGib = new Option<double>("--ram-gib") { Description = "GiB of RAM to commit and touch (capped so 4 GiB stay available)" };
        var seconds = new Option<int>("--seconds") { Description = "Release after this many seconds (0 = until killed or Enter)" };
        var cmd = new Command("hog", "Hold VRAM (at maximum residency priority, used every 0.5 s so it stays resident) and/or RAM in this process (the other-process pressure test)")
        {
            CliOptions.Device, gib, ramGib, seconds,
        };
        cmd.SetAction(r =>
        {
            GpuDevice? device = null;
            GpuDevice.HeldVideoMemory? held = null;
            var ram = new List<IntPtr>();
            try
            {
                if (r.GetValue(gib) > 0)
                {
                    device = new GpuDevice(new GpuDeviceOptions { AdapterIndex = CliOptions.ParseDevice(r.GetValue(CliOptions.Device)).Adapter ?? -1 });
                    held = device.HoldVideoMemory((ulong)(r.GetValue(gib) * (1UL << 30)));
                    VideoMemoryInfo v = device.QueryVideoMemory();
                    Console.WriteLine($"holding {r.GetValue(gib):F1} GiB of VRAM (pid {Environment.ProcessId}; DXGI usage " +
                                      $"{v.LocalUsage >> 20}/{v.LocalBudget >> 20} MiB)");
                }
                if (r.GetValue(ramGib) > 0)
                {
                    SystemMemory.Info before = SystemMemory.Query();
                    ulong want = (ulong)(r.GetValue(ramGib) * (1UL << 30));
                    ulong cap = before.Available > RamHogLeaves ? before.Available - RamHogLeaves : 0;
                    ulong bytes = Math.Min(want, cap);
                    const ulong chunk = 256UL << 20;
                    for (ulong done = 0; done < bytes; done += chunk)
                    {
                        // Committed private memory, every page touched: it is really taken from the free list.
                        ulong n = Math.Min(chunk, bytes - done);
                        IntPtr p = System.Runtime.InteropServices.Marshal.AllocHGlobal((nint)n);
                        ram.Add(p);
                        for (ulong o = 0; o < n; o += 4096)
                        {
                            System.Runtime.InteropServices.Marshal.WriteByte(p, (int)o, 1);
                        }
                    }
                    SystemMemory.Info after = SystemMemory.Query();
                    Console.WriteLine($"holding {bytes / (double)(1UL << 30):F1} GiB of RAM (pid {Environment.ProcessId}" +
                                      (bytes < want ? $"; capped to leave {RamHogLeaves >> 30} GiB available" : "") +
                                      $"; {after.Available / (double)(1UL << 30):F1} GiB available)");
                }
                // Until the time is up or a line (or the end) arrives on stdin. The VRAM is used every half second,
                // as a running game uses its memory, so Windows keeps it resident instead of paging it out.
                using var stop = new ManualResetEventSlim();
                if (r.GetValue(seconds) <= 0)
                {
                    new Thread(() =>
                    {
                        Console.ReadLine();
                        stop.Set();
                    }) { IsBackground = true }.Start();
                }
                DateTime end = r.GetValue(seconds) > 0 ? DateTime.UtcNow.AddSeconds(r.GetValue(seconds)) : DateTime.MaxValue;
                while (!stop.Wait(500) && DateTime.UtcNow < end)
                {
                    held?.Touch();
                }
            }
            finally
            {
                foreach (IntPtr p in ram)
                {
                    System.Runtime.InteropServices.Marshal.FreeHGlobal(p);
                }
                held?.Dispose();
                device?.Dispose();
            }
        });
        return cmd;
    }
}
