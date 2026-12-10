using System.CommandLine;
using System.Diagnostics;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev</c>: developer tools, hidden from the root help.</summary>
internal static class DevCommand
{
    public static Command Create()
    {
        var cmd = new Command("dev", "Developer tools (keys, tokenize, parity, memory, hog, catalog, ctxbench)") { Hidden = true };
        cmd.Subcommands.Add(Keys());
        cmd.Subcommands.Add(Tokenize());
        cmd.Subcommands.Add(Parity());
        cmd.Subcommands.Add(Memory());
        cmd.Subcommands.Add(Hog());
        cmd.Subcommands.Add(CatalogCommand.Create());
        cmd.Subcommands.Add(CtxBenchCommand.Create());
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
                CliOptions.ToEngineOptions(r, contextSize: Math.Max(reference.NCtx, 16)));
            Console.Error.WriteLine(engine.DeviceSummary);
            var sw = Stopwatch.StartNew();
            ParityReport report = LogitsParity.Compare(engine, reference, r.GetValue(chunks), r.GetValue(save));
            Console.WriteLine($"{report} ({sw.Elapsed.TotalSeconds:F1}s)");
        });
        return cmd;
    }

    private static Command Memory()
    {
        var probe = new Option<int>("--probe-gib") { Description = "Also allocate this many 1 GiB buffers and time a GPU read of each (VRAM or system memory)" };
        var watch = new Option<int>("--watch") { Description = "Sample every second for this many seconds" };
        var elastic = new Option<int>("--elastic") { Description = "Give the last N probe buffers the expert-cache pages' residency priority (below normal) instead of the default (high)" };
        var cmd = new Command("memory", "Print the memory signals (DXGI, PDH, D3DKMT, RAM) and optionally probe buffers")
        {
            CliOptions.Device, probe, watch, elastic,
        };
        cmd.SetAction(r =>
        {
            using var device = new GpuDevice(new GpuDeviceOptions { AdapterIndex = CliOptions.ParseDevice(r.GetValue(CliOptions.Device)).Adapter ?? -1 });
            using var p = new WindowsMemoryProbe(device);
            Console.WriteLine($"{device.AdapterName}: sources {p.Sources}");
            var buffers = new List<GpuBuffer>();
            try
            {
                for (int i = 0; i < r.GetValue(probe); i++)
                {
                    buffers.Add(device.CreateBuffer(1UL << 30, GpuBufferKind.Device, $"probe-{i}"));
                    if (i >= r.GetValue(probe) - r.GetValue(elastic))
                    {
                        device.SetResidencyPriority(buffers[i], GpuDevice.ElasticPriority(i));
                    }
                }
                using var rp = new ResidencyProbe(device);
                for (int t = 0; t <= r.GetValue(watch); t++)
                {
                    if (t > 0)
                    {
                        Thread.Sleep(1000);
                    }
                    var sw = Stopwatch.StartNew();
                    MemorySnapshot s = p.Sample();
                    double sampleMs = sw.Elapsed.TotalMilliseconds;
                    Console.WriteLine($"{s.Describe()} (sample {sampleMs:F2} ms, PDH collect {p.PdhCollectMilliseconds:F1} ms)");
                    if (buffers.Count > 0)
                    {
                        sw.Restart();
                        double[] bw = rp.MeasureReadBandwidth(buffers.Select(b => (GpuBufferRange)b).ToList());
                        Console.WriteLine($"  read probe ({sw.Elapsed.TotalMilliseconds:F1} ms): " +
                            string.Join(" ", bw.Select(b => $"{b / 1e9:F0}")) + " GB/s");
                    }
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

    private static Command Hog()
    {
        var gib = new Option<double>("--gib") { Description = "GiB of VRAM to hold", Required = true };
        var seconds = new Option<int>("--seconds") { Description = "Release after this many seconds (0 = until killed or Enter)" };
        var cmd = new Command("hog", "Hold VRAM in this process at maximum residency priority (the other-process pressure test)")
        {
            CliOptions.Device, gib, seconds,
        };
        cmd.SetAction(r =>
        {
            using var device = new GpuDevice(new GpuDeviceOptions { AdapterIndex = CliOptions.ParseDevice(r.GetValue(CliOptions.Device)).Adapter ?? -1 });
            using IDisposable held = device.HoldVideoMemory((ulong)(r.GetValue(gib) * (1UL << 30)));
            VideoMemoryInfo v = device.QueryVideoMemory();
            Console.WriteLine($"holding {r.GetValue(gib):F1} GiB of VRAM (pid {Environment.ProcessId}; DXGI usage " +
                              $"{v.LocalUsage >> 20}/{v.LocalBudget >> 20} MiB)");
            if (r.GetValue(seconds) > 0)
            {
                Thread.Sleep(TimeSpan.FromSeconds(r.GetValue(seconds)));
            }
            else
            {
                Console.ReadLine();
            }
        });
        return cmd;
    }
}
