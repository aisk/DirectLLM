using System.CommandLine;
using System.Diagnostics;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli;

public static class Program
{
    public static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        Console.InputEncoding = new UTF8Encoding(false);
        var root = new RootCommand("dllm - DirectLLM local inference");
        root.Subcommands.Add(InspectCommand());
        root.Subcommands.Add(TokenizeCommand());
        root.Subcommands.Add(RunCommand());
        root.Subcommands.Add(ChatCommand());
        root.Subcommands.Add(ParityCommand());
        root.Subcommands.Add(ServeCommand());
        root.Subcommands.Add(PlanCommand());
        root.Subcommands.Add(CalibrateCommand());
        return root.Parse(args).Invoke();
    }

    private static Command InspectCommand()
    {
        var all = new Option<bool>("--all") { Description = "List every tensor" };
        var cmd = new Command("inspect", "Print GGUF metadata and tensors") { CliOptions.Model, all };
        cmd.SetAction(r =>
        {
            using GgufFile f = GgufFile.Open(r.GetValue(CliOptions.Model)!);
            Console.WriteLine($"GGUF v{f.Version}, {f.Tensors.Count} tensors, {f.Metadata.Count} metadata keys, alignment {f.Alignment}, data at {f.DataOffset}");
            foreach (string k in f.MetadataKeys)
            {
                GgufValue v = f.Metadata[k];
                string s = v.Value is Array a ? $"[{v.ElementType} x {a.Length}]" : v.Value.ToString() ?? "";
                s = s.ReplaceLineEndings("\\n");
                if (s.Length > 120)
                {
                    s = s[..120] + "...";
                }
                Console.WriteLine($"  {k} = {s}");
            }
            try
            {
                ModelConfig c = ModelArchitectures.ReadConfig(f);
                Console.WriteLine($"Config: {c}");
            }
            catch (Exception e)
            {
                Console.WriteLine($"Config: not supported ({e.Message})");
            }
            long total = f.Tensors.Sum(t => t.ByteSize);
            Console.WriteLine($"Tensors: {f.Tensors.Count}, {total / (1024.0 * 1024 * 1024):F2} GiB");
            foreach (var g in f.Tensors.GroupBy(t => r.GetValue(all) || !t.Name.StartsWith("blk.") ? t.Name : "blk.*." + string.Join('.', t.Name.Split('.').Skip(2))))
            {
                var types = g.GroupBy(t => t.Type).Select(x => $"{x.Key}x{x.Count()}");
                Console.WriteLine($"  {g.Key,-36} [{string.Join(", ", g.First().Dims),-20}] {string.Join(" ", types),-16} {g.Sum(t => t.ByteSize) / (1024.0 * 1024):F1} MiB");
            }
        });
        return cmd;
    }

    private static Command TokenizeCommand()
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

    private static Engine LoadEngine(ParseResult r)
    {
        var sw = Stopwatch.StartNew();
        var engine = Engine.Load(r.GetValue(CliOptions.Model)!, CliOptions.ToEngineOptions(r));
        ModelConfig c = engine.Config;
        Console.Error.WriteLine($"Loaded {c.Name} ({c.Architecture}, {c.LayerCount} layers, n_embd {c.EmbeddingLength}" +
            (c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "") +
            $") in {sw.Elapsed.TotalSeconds:F2}s, ctx {engine.ContextSize}, {engine.DeviceSummary}");
        return engine;
    }

    private static Command RunCommand()
    {
        var prompt = new Option<string>("--prompt", "-p") { Required = true };
        var n = new Option<int>("-n", "--n-predict") { Description = "Tokens to generate", DefaultValueFactory = _ => 256 };
        var raw = new Option<bool>("--raw") { Description = "Do not apply the chat template" };
        var system = new Option<string?>("--system") { Description = "System prompt (chat mode)" };
        var showTop = new Option<int>("--show-top") { Description = "Print the top N candidates after the prompt (debug)" };
        var cmd = CliOptions.WithDeviceOptions(CliOptions.With(new Command("run", "Generate from one prompt")
            { CliOptions.Model, prompt, n, raw, system, showTop, CliOptions.Threads, CliOptions.Ctx, CliOptions.Batch }, CliOptions.Sampling));
        cmd.SetAction((r, ct) =>
        {
            using Engine engine = LoadEngine(r);
            using Session session = engine.CreateSession();
            if (EnvKnobs.Trace)
            {
                engine.Model.Trace = (name, h) =>
                {
                    Console.Error.WriteLine($"{name} sum = {h.Span.ToArray().Sum(x => (double)x):F6}");
                    foreach (int t in new[] { 0, 1, 2, h.NTokens - 2, h.NTokens - 1 }.Where(t => t >= 0 && t < h.NTokens).Distinct())
                    {
                        Span<float> row = h.Row(t);
                        Console.Error.WriteLine($"   [{t}] {row[0]:F4} {row[1]:F4} {row[2]:F4} ... {row[^3]:F4} {row[^2]:F4} {row[^1]:F4}");
                    }
                };
            }
            bool isRaw = r.GetValue(raw);
            (bool think, string? effort) = CliOptions.Thinking(r);
            List<int> tokens;
            if (isRaw)
            {
                tokens = engine.Tokenizer.Encode(r.GetValue(prompt)!, parseSpecial: true, addBos: engine.Tokenizer.AddBos);
            }
            else
            {
                var messages = new List<ChatMessage>();
                if (r.GetValue(system) is string sys)
                {
                    messages.Add(ChatMessage.System(sys));
                }
                messages.Add(ChatMessage.User(r.GetValue(prompt)!));
                tokens = session.BuildChatPrompt(messages, think, effort);
            }
            SamplingOptions sampling = isRaw ? CliOptions.ToSampling(r, new SamplingOptions()) : CliOptions.ChatSampling(r, engine.Architecture, think);
            var gen = new GenerationOptions { MaxTokens = r.GetValue(n), RenderSpecial = isRaw };
            if (isRaw)
            {
                Console.Write(r.GetValue(prompt));
            }
            if (r.GetValue(showTop) is int top and > 0)
            {
                float[] logits = session.Sync(tokens, out _, ct);
                double[] lp = LogitsParity.LogSoftmax(logits);
                foreach (int id in Enumerable.Range(0, lp.Length).OrderByDescending(i => lp[i]).Take(top))
                {
                    Console.Error.WriteLine($"  {id,6} {logits[id],9:F4} logp {lp[id],8:F4} '{Encoding.UTF8.GetString(engine.Tokenizer.TokenBytes(id))}'");
                }
            }
            string? prefillProfile = null;
            foreach (TokenPiece piece in session.Generate(tokens, sampling, gen, ct))
            {
                if (prefillProfile is null && DirectLLM.Cpu.CpuProfiler.Enabled)
                {
                    // The first piece comes right after the prompt: report prefill and decode separately.
                    prefillProfile = DirectLLM.Cpu.CpuProfiler.Report();
                    DirectLLM.Cpu.CpuProfiler.Reset();
                }
                Console.Write(piece.Text);
            }
            Console.WriteLine();
            PrintStats(session.LastStats);
            if (engine.ExpertStats is { } total)
            {
                Console.Error.WriteLine($"expert cache total: {total}, {total.Syncs} route syncs");
            }
            if (DirectLLM.Cpu.CpuProfiler.Enabled)
            {
                if (prefillProfile is not null)
                {
                    Console.Error.WriteLine("profile, prompt and first token:");
                    Console.Error.WriteLine(prefillProfile);
                    Console.Error.WriteLine("profile, decode:");
                }
                Console.Error.WriteLine(DirectLLM.Cpu.CpuProfiler.Report());
            }
            return Task.FromResult(0);
        });
        return cmd;
    }

    private static Command ParityCommand()
    {
        var file = new Option<string>("--kl-base") { Description = "Logits file from llama-perplexity --kl-divergence-base", Required = true };
        var chunks = new Option<int>("--chunks") { DefaultValueFactory = _ => int.MaxValue };
        var cmd = CliOptions.WithDeviceOptions(new Command("parity", "Teacher-forced logits comparison against llama.cpp") { CliOptions.Model, file, chunks, CliOptions.Threads, CliOptions.Batch });
        cmd.SetAction(r =>
        {
            var reference = new LlamaLogitsFile(r.GetValue(file)!);
            using Engine engine = Engine.Load(r.GetValue(CliOptions.Model)!,
                CliOptions.ToEngineOptions(r, contextSize: Math.Max(reference.NCtx, 16)));
            Console.Error.WriteLine(engine.DeviceSummary);
            var sw = Stopwatch.StartNew();
            ParityReport report = LogitsParity.Compare(engine, reference, r.GetValue(chunks));
            Console.WriteLine($"{report} ({sw.Elapsed.TotalSeconds:F1}s)");
        });
        return cmd;
    }

    private static Command ServeCommand()
    {
        var host = new Option<string>("--host") { Description = "Address to bind", DefaultValueFactory = _ => "127.0.0.1" };
        var port = new Option<int>("--port") { Description = "Port", DefaultValueFactory = _ => 8080 };
        var alias = new Option<string?>("--alias", "-a") { Description = "Model id reported by the API (default: file name)" };
        var apiKey = new Option<string?>("--api-key") { Description = "Require this bearer token on every endpoint except /health" };
        var allowedHost = new Option<string[]>("--allowed-host")
        {
            Description = "Also accept this Host header (repeatable; '*' disables the check). Loopback binds accept only localhost, 127.0.0.1 and [::1] by default",
            AllowMultipleArgumentsPerToken = false,
        };
        var maxQueue = new Option<int>("--max-queue") { Description = "Requests that may wait before 503", DefaultValueFactory = _ => 16 };
        var cors = new Option<bool>("--cors") { Description = "Allow cross-origin requests from any origin" };
        var cmd = new Command("serve", "OpenAI-compatible HTTP server")
        {
            CliOptions.Model, host, port, alias, apiKey, allowedHost, maxQueue, cors, CliOptions.Threads, CliOptions.Ctx, CliOptions.Batch,
        };
        CliOptions.WithDeviceOptions(cmd);
        CliOptions.With(cmd, CliOptions.Sampling);
        cmd.SetAction(async (r, ct) =>
        {
            (bool think, string? effort) = CliOptions.Thinking(r);
            using Engine engine = LoadEngine(r);
            // Sampling flags given on the command line become the server defaults; otherwise the server picks per request.
            var options = new DirectLLM.Server.DirectLlmServerOptions
            {
                Host = r.GetValue(host)!,
                Port = r.GetValue(port),
                ModelAlias = r.GetValue(alias),
                ApiKey = r.GetValue(apiKey) ?? EnvKnobs.ApiKey,
                AllowedHosts = r.GetValue(allowedHost) ?? [],
                MaxQueue = r.GetValue(maxQueue),
                Cors = r.GetValue(cors),
                EnableThinking = think,
                ReasoningEffort = effort,
                Sampling = CliOptions.HasCustomSampling(r) ? CliOptions.ChatSampling(r, engine.Architecture, think) : null,
            };
            await using var server = new DirectLLM.Server.DirectLlmServer(engine, options);
            await server.RunAsync(ct);
            return 0;
        });
        return cmd;
    }

    private static void PrintStats(GenerationStats s)
    {
        Console.Error.WriteLine(
            $"prompt: {s.PromptTokens} tokens ({s.ReusedTokens} reused) in {s.PrefillSeconds:F2}s = {s.PrefillTokensPerSecond:F1} tok/s | " +
            $"decode: {s.GeneratedTokens} tokens, {s.DecodeTokensPerSecond:F2} tok/s | finish: {s.FinishReason?.ToString().ToLowerInvariant()}");
        if (s.PrefillExperts is { } p)
        {
            Console.Error.WriteLine($"prefill {p}");
        }
        if (s.DecodeExperts is { } d)
        {
            Console.Error.WriteLine($"decode {d}");
        }
    }

    private static Command PlanCommand()
    {
        // The same option mapping and Engine.Plan as loading, so the printed plan is the one `run` would use.
        var cmd = CliOptions.With(new Command("plan", "Print the placement plan (VRAM / RAM / SSD tiers) without loading weights")
            { CliOptions.Model, CliOptions.Ctx, CliOptions.Batch }, CliOptions.Plan);
        cmd.SetAction(r =>
        {
            string path = r.GetValue(CliOptions.Model)!;
            EngineOptions options = CliOptions.ToEngineOptions(r);
            bool gpuRequested = options.Backend == ComputeBackend.Gpu && options.GpuLayers != 0;
            if (gpuRequested && !GpuDevice.IsHardwareAvailable())
            {
                Console.Error.WriteLine("error: --backend gpu: no hardware D3D12 adapter found (use --backend auto or cpu)");
                return 1;
            }
            PlanReport report;
            PlacementPlan plan;
            try
            {
                report = Engine.Plan(path, options);
                plan = report.Plan;
            }
            catch (Exception e) when (gpuRequested && e is not ArgumentException and not FileNotFoundException)
            {
                Console.Error.WriteLine($"error: --backend gpu: the GPU could not be probed ({e.Message})");
                return 1;
            }
            ModelInventory inventory = report.Inventory;
            ModelConfig c = inventory.Config;
            HardwareInfo hw = report.Hardware;
            static string G(ulong b) => $"{b / (1024.0 * 1024 * 1024):F2} GiB";
            Console.WriteLine($"Model: {c.Name} ({c.Architecture}), {c.LayerCount} layers" +
                (c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "") + $", file {G(inventory.FileBytes)}");
            ulong attn = inventory.AttentionBytes.Aggregate(0UL, (a, b) => a + b);
            ulong ffn = inventory.FfnBytes.Aggregate(0UL, (a, b) => a + b);
            ulong moe = inventory.MoeSharedBytes.Aggregate(0UL, (a, b) => a + b);
            Console.WriteLine($"Inventory: attention {G(attn)}, dense ffn {G(ffn)}, router+norms {G(moe)}, experts {G(inventory.TotalExpertBytes)}" +
                (c.IsMoe ? $" ({inventory.ExpertBytes.Max() / 1024} KiB each)" : "") +
                $", embeddings {G(inventory.EmbeddingBytes)}, head {G(inventory.HeadTensorBytes)}");
            Console.WriteLine($"Hardware: {hw.Adapter}, VRAM budget {G(hw.VramBudget)} (used {G(hw.VramUsage)}), RAM {G(hw.RamAvailable)} free of {G(hw.RamTotal)}");
            // The calibration is keyed by CPU and thread count (and adapter and driver for GPU plans; a CPU-only plan
            // uses any calibration of this CPU), the SSD rates by volume: the command below finds both.
            string calibrate = "dllm calibrate" + (r.GetValue(CliOptions.Threads) is int t and > 0 ? $" -t {t}" : "") +
                               (r.GetValue(CliOptions.Adapter) is int a and >= 0 ? $" --adapter {a}" : "") +
                               $" -m \"{path}\"";
            if (!hw.Cost.Calibrated)
            {
                Console.WriteLine($"Note: the cost model is not calibrated for this machine (fitted defaults); run `{calibrate}`");
            }
            else if (!hw.Cost.SsdCalibrated)
            {
                Console.WriteLine($"Note: the SSD holding the model is not calibrated (default rates); run `{calibrate}`");
            }
            if (inventory.FileBytes > hw.RamAvailable)
            {
                Console.WriteLine($"Note: the file is larger than free RAM: cold parts are read from the SSD on demand");
            }
            Console.WriteLine(plan.Describe());
            return 0;
        });
        return cmd;
    }

    private static Command CalibrateCommand()
    {
        var model = new Option<string?>("--model", "-m") { Description = "Also measure unbuffered SSD reads from this file (read-only)" };
        var cmd = new Command("calibrate", "Measure GPU/CPU/PCIe/SSD bandwidths and sync cost for the planner's cost model (cached per adapter, driver, CPU and thread count)") { CliOptions.Adapter, CliOptions.Threads, model };
        cmd.SetAction(r =>
        {
            int threads = r.GetValue(CliOptions.Threads) is int t and > 0 ? t : DirectLLM.Cpu.CpuThreadPool.DefaultThreads;
            using DirectLLM.Gpu.GpuDevice? device = DirectLLM.Gpu.GpuDevice.IsHardwareAvailable()
                ? new DirectLLM.Gpu.GpuDevice(new DirectLLM.Gpu.GpuDeviceOptions { AdapterIndex = r.GetValue(CliOptions.Adapter) })
                : null;
            Console.WriteLine($"Calibrating {HardwareCalibration.KeyFor(device, threads)}");
            var sw = Stopwatch.StartNew();
            CostModel m = HardwareCalibration.Measure(device, threads, s => Console.WriteLine("  " + s), r.GetValue(model));
            Console.WriteLine($"Cost model: {m} ({sw.Elapsed.TotalSeconds:F1} s)");
            return 0;
        });
        return cmd;
    }

    private static Command ChatCommand()
    {
        var system = new Option<string?>("--system") { Description = "System prompt" };
        var n = new Option<int>("-n", "--n-predict") { Description = "Max tokens per reply", DefaultValueFactory = _ => 2048 };
        var cmd = CliOptions.WithDeviceOptions(CliOptions.With(new Command("chat", "Interactive chat (/clear, /stats, /quit)")
            { CliOptions.Model, system, n, CliOptions.Threads, CliOptions.Ctx, CliOptions.Batch }, CliOptions.Sampling));
        cmd.SetAction(async (r, ct) =>
        {
            using Engine engine = LoadEngine(r);
            using Session session = engine.CreateSession();
            (bool think, string? effort) = CliOptions.Thinking(r);
            SamplingOptions sampling = CliOptions.ChatSampling(r, engine.Architecture, think);
            var history = new List<ChatMessage>();
            if (r.GetValue(system) is string sys)
            {
                history.Add(ChatMessage.System(sys));
            }
            Console.Error.WriteLine("Type a message. Commands: /clear /stats /quit");
            while (!ct.IsCancellationRequested)
            {
                Console.Write("\n> ");
                string? line = Console.ReadLine();
                if (line == null || line.Trim() == "/quit")
                {
                    break;
                }
                if (line.Trim() == "/clear")
                {
                    history.RemoveAll(m => m.Role != "system");
                    session.Clear();
                    continue;
                }
                if (line.Trim() == "/stats")
                {
                    PrintStats(session.LastStats);
                    Console.Error.WriteLine($"KV: {session.Kv.Length}/{session.Kv.Capacity} tokens, {session.Kv.Bytes / (1024.0 * 1024):F0} MiB");
                    continue;
                }
                if (line.Length == 0)
                {
                    continue;
                }
                history.Add(ChatMessage.User(line));
                var reply = new StringBuilder();
                var replyReasoning = new StringBuilder();
                bool inReasoning = false;
                using var turnCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                ConsoleCancelEventHandler onCancel = (_, e) => { e.Cancel = true; turnCts.Cancel(); };
                Console.CancelKeyPress += onCancel;
                try
                {
                    var options = new ChatOptions
                    {
                        EnableThinking = think, ReasoningEffort = effort,
                        Generation = new GenerationOptions { MaxTokens = r.GetValue(n), RenderSpecial = false },
                    };
                    await foreach (TokenPiece piece in session.ChatAsync(history, sampling, options, turnCts.Token))
                    {
                        if (piece.IsReasoning != inReasoning)
                        {
                            Console.ForegroundColor = piece.IsReasoning ? ConsoleColor.DarkGray : ConsoleColor.Gray;
                            inReasoning = piece.IsReasoning;
                        }
                        Console.Write(piece.Text);
                        (piece.IsReasoning ? replyReasoning : reply).Append(piece.Text);
                    }
                }
                catch (OperationCanceledException)
                {
                    Console.Error.Write(" [interrupted]");
                }
                finally
                {
                    Console.CancelKeyPress -= onCancel;
                    Console.ResetColor();
                }
                Console.WriteLine();
                // The reasoning goes separately (the think tags are control tokens in some vocabularies and do not
                // render), so every template sees the reply as it was generated.
                string thought = replyReasoning.ToString().Replace("<think>", "").Replace("</think>", "").Trim();
                history.Add(new ChatMessage("assistant", reply.ToString().Trim(), thought));
                PrintStats(session.LastStats);
            }
            return 0;
        });
        return cmd;
    }
}
