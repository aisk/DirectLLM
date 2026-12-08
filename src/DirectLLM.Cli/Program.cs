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
    private static readonly Option<string> Model = new("--model", "-m") { Description = "Path to a GGUF model", Required = true };
    private static readonly Option<int> Threads = new("--threads", "-t") { Description = "CPU threads (default: physical cores)" };
    private static readonly Option<int> Ctx = new("--ctx", "-c") { Description = "Context size in tokens", DefaultValueFactory = _ => 4096 };
    private static readonly Option<int> Batch = new("--batch", "-b") { Description = "Prefill batch size", DefaultValueFactory = _ => 256 };
    private static readonly Option<float?> Temp = new("--temp") { Description = "Temperature (0 = greedy)" };
    private static readonly Option<int?> TopK = new("--top-k") { Description = "Top-k (0 = off)" };
    private static readonly Option<float?> TopP = new("--top-p") { Description = "Top-p (1 = off)" };
    private static readonly Option<float?> MinP = new("--min-p") { Description = "Min-p (0 = off)" };
    private static readonly Option<float> RepeatPenalty = new("--repeat-penalty") { DefaultValueFactory = _ => 1.0f };
    private static readonly Option<float> FreqPenalty = new("--frequency-penalty") { DefaultValueFactory = _ => 0f };
    private static readonly Option<float> PresencePenalty = new("--presence-penalty") { DefaultValueFactory = _ => 0f };
    private static readonly Option<int?> Seed = new("--seed", "-s") { Description = "RNG seed" };
    private static readonly Option<bool> NoThink = new("--no-think") { Description = "Disable Qwen3 thinking (empty think block)" };
    private static readonly Option<ComputeBackend> BackendOpt = new("--backend") { Description = "auto, cpu or gpu", DefaultValueFactory = _ => ComputeBackend.Auto };
    private static readonly Option<int> GpuLayersOpt = new("--gpu-layers", "-ngl") { Description = "Layers on the GPU, from the first (-1 = all that fit)", DefaultValueFactory = _ => -1 };
    private static readonly Option<int> AdapterOpt = new("--adapter") { Description = "DXGI adapter index (-1 = first hardware GPU)", DefaultValueFactory = _ => -1 };
    private static readonly Option<double> HogOpt = new("--hog") { Description = "Occupy this many GiB of VRAM first (simulate a smaller card)" };
    private static readonly Option<string> ExpertsOpt = new("--experts") { Description = "MoE experts of GPU layers: auto, resident, cache or cpu", DefaultValueFactory = _ => "auto" };
    private static readonly Option<int> ExpertSlotsOpt = new("--expert-slots") { Description = "Cap on VRAM expert cache slots (0 = as many as fit)" };
    private static readonly Option<ExpertMissPolicy> MissOpt = new("--miss") { Description = "Expert cache misses in decode: upload or cpu", DefaultValueFactory = _ => ExpertMissPolicy.Cpu };
    private static readonly Option<ExpertMissPolicy> PrefillMissOpt = new("--prefill-miss") { Description = "Expert cache misses in prefill: upload or cpu", DefaultValueFactory = _ => ExpertMissPolicy.Upload };
    private static readonly Option<string?> RamBudgetOpt = new("--ram-budget") { Description = "Host RAM for the MoE expert arena, e.g. 4G or 512M (selects the arena; simulates a smaller machine)" };
    private static readonly Option<ExpertSource> ExpertSourceOpt = new("--expert-source") { Description = "Host copy of MoE experts: auto, mmap (page cache) or arena (RAM budget + unbuffered SSD reads)", DefaultValueFactory = _ => ExpertSource.Auto };
    private static readonly Option<PrefetchMode> PrefetchOpt = new("--prefetch") { Description = "Read the next layer's predicted experts ahead into the arena: auto, on or off", DefaultValueFactory = _ => PrefetchMode.Auto };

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
        var cmd = new Command("inspect", "Print GGUF metadata and tensors") { Model, all };
        cmd.SetAction(r =>
        {
            using GgufFile f = GgufFile.Open(r.GetValue(Model)!);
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
                ModelConfig c = ModelConfig.FromGguf(f);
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
        var cmd = new Command("tokenize", "Tokenize a prompt") { Model, prompt, noSpecial, ids };
        cmd.SetAction(r =>
        {
            using GgufFile f = GgufFile.Open(r.GetValue(Model)!);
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

    /// <summary>The device options shared by every command that loads a model.</summary>
    private static readonly Option[] DeviceOptions = [BackendOpt, GpuLayersOpt, AdapterOpt, HogOpt, ExpertsOpt, ExpertSlotsOpt, MissOpt, PrefillMissOpt, RamBudgetOpt, ExpertSourceOpt, PrefetchOpt];

    private static long ParseSize(string? s) => ByteSize.Parse(s);

    private static ExpertMode? ParseExperts(string? s) => s?.ToLowerInvariant() switch
    {
        null or "" or "auto" => null,
        "resident" => ExpertMode.Resident,
        "cache" => ExpertMode.Cache,
        "cpu" => ExpertMode.Cpu,
        _ => throw new ArgumentException($"--experts: expected auto, resident, cache or cpu, got '{s}'"),
    };

    private static EngineOptions DeviceEngineOptions(ParseResult r, EngineOptions options) => options with
    {
        Backend = r.GetValue(BackendOpt),
        GpuLayers = r.GetValue(GpuLayersOpt),
        AdapterIndex = r.GetValue(AdapterOpt),
        VramHog = (long)(r.GetValue(HogOpt) * (1L << 30)),
        ExpertMode = ParseExperts(r.GetValue(ExpertsOpt)),
        MaxExpertSlots = r.GetValue(ExpertSlotsOpt),
        DecodeMissPolicy = r.GetValue(MissOpt),
        PrefillMissPolicy = r.GetValue(PrefillMissOpt),
        RamBudget = ParseSize(r.GetValue(RamBudgetOpt)),
        ExpertSource = r.GetValue(ExpertSourceOpt),
        Prefetch = r.GetValue(PrefetchOpt),
    };

    private static Command WithDeviceOptions(Command cmd)
    {
        foreach (Option o in DeviceOptions)
        {
            cmd.Options.Add(o);
        }
        return cmd;
    }

    private static Engine LoadEngine(ParseResult r)
    {
        var sw = Stopwatch.StartNew();
        var engine = Engine.Load(r.GetValue(Model)!, DeviceEngineOptions(r, new EngineOptions
        {
            ContextSize = r.GetValue(Ctx),
            Threads = r.GetValue(Threads),
            BatchSize = r.GetValue(Batch),
        }));
        ModelConfig c = engine.Config;
        Console.Error.WriteLine($"Loaded {c.Name} ({c.Architecture}, {c.LayerCount} layers, n_embd {c.EmbeddingLength}" +
            (c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "") +
            $") in {sw.Elapsed.TotalSeconds:F2}s, ctx {engine.ContextSize}, {engine.DeviceSummary}");
        return engine;
    }

    private static SamplingOptions Sampling(ParseResult r, SamplingOptions defaults) => defaults with
    {
        Temperature = r.GetValue(Temp) ?? defaults.Temperature,
        TopK = r.GetValue(TopK) ?? defaults.TopK,
        TopP = r.GetValue(TopP) ?? defaults.TopP,
        MinP = r.GetValue(MinP) ?? defaults.MinP,
        RepeatPenalty = r.GetValue(RepeatPenalty),
        FrequencyPenalty = r.GetValue(FreqPenalty),
        PresencePenalty = r.GetValue(PresencePenalty),
        Seed = r.GetValue(Seed) ?? defaults.Seed,
    };

    private static Command RunCommand()
    {
        var prompt = new Option<string>("--prompt", "-p") { Required = true };
        var n = new Option<int>("-n", "--n-predict") { Description = "Tokens to generate", DefaultValueFactory = _ => 256 };
        var raw = new Option<bool>("--raw") { Description = "Do not apply the chat template" };
        var system = new Option<string?>("--system") { Description = "System prompt (chat mode)" };
        var showTop = new Option<int>("--show-top") { Description = "Print the top N candidates after the prompt (debug)" };
        var cmd = WithDeviceOptions(new Command("run", "Generate from one prompt") { Model, prompt, n, raw, system, showTop, Threads, Ctx, Batch, Temp, TopK, TopP, MinP, RepeatPenalty, FreqPenalty, PresencePenalty, Seed, NoThink });
        cmd.SetAction((r, ct) =>
        {
            using Engine engine = LoadEngine(r);
            using Session session = engine.CreateSession();
            if (Environment.GetEnvironmentVariable("DLLM_TRACE") == "1")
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
            bool think = !r.GetValue(NoThink);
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
                tokens = session.BuildChatPrompt(messages, think);
            }
            SamplingOptions sampling = Sampling(r, isRaw ? new SamplingOptions() : think ? SamplingOptions.Qwen3Thinking : SamplingOptions.Qwen3NoThinking);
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
            foreach (TokenPiece piece in session.Generate(tokens, sampling, gen, ct))
            {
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
        var cmd = WithDeviceOptions(new Command("parity", "Teacher-forced logits comparison against llama.cpp") { Model, file, chunks, Threads, Batch });
        cmd.SetAction(r =>
        {
            var reference = new LlamaLogitsFile(r.GetValue(file)!);
            using Engine engine = Engine.Load(r.GetValue(Model)!, DeviceEngineOptions(r, new EngineOptions
            {
                ContextSize = Math.Max(reference.NCtx, 16),
                Threads = r.GetValue(Threads),
                BatchSize = r.GetValue(Batch),
            }));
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
            Model, host, port, alias, apiKey, allowedHost, maxQueue, cors, Threads, Ctx, Batch, Temp, TopK, TopP, MinP, RepeatPenalty, FreqPenalty, PresencePenalty, Seed, NoThink,
        };
        cmd.SetAction(async (r, ct) =>
        {
            using Engine engine = LoadEngine(r);
            bool think = !r.GetValue(NoThink);
            // Sampling flags given on the command line become the server defaults; otherwise the server picks per request.
            bool customSampling = r.GetValue(Temp) != null || r.GetValue(TopK) != null || r.GetValue(TopP) != null || r.GetValue(MinP) != null ||
                r.GetValue(Seed) != null || r.GetValue(RepeatPenalty) != 1.0f || r.GetValue(FreqPenalty) != 0 || r.GetValue(PresencePenalty) != 0;
            var options = new DirectLLM.Server.DirectLlmServerOptions
            {
                Host = r.GetValue(host)!,
                Port = r.GetValue(port),
                ModelAlias = r.GetValue(alias),
                ApiKey = r.GetValue(apiKey) ?? Environment.GetEnvironmentVariable("DLLM_API_KEY"),
                AllowedHosts = r.GetValue(allowedHost) ?? [],
                MaxQueue = r.GetValue(maxQueue),
                Cors = r.GetValue(cors),
                EnableThinking = think,
                Sampling = customSampling ? Sampling(r, think ? SamplingOptions.Qwen3Thinking : SamplingOptions.Qwen3NoThinking) : null,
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
        var cmd = new Command("plan", "Print the placement plan (VRAM / RAM / SSD tiers) without loading weights") { Model, Ctx, Batch, GpuLayersOpt, AdapterOpt, HogOpt, ExpertsOpt, ExpertSlotsOpt, MissOpt, Threads, RamBudgetOpt, ExpertSourceOpt };
        cmd.SetAction(r =>
        {
            using GgufFile f = GgufFile.Open(r.GetValue(Model)!);
            var inventory = ModelInventory.FromGguf(f);
            ModelConfig c = inventory.Config;
            HardwareInfo hw;
            DirectLLM.Gpu.GpuDevice? device = null;
            IDisposable? hog = null;
            try
            {
                if (DirectLLM.Gpu.GpuDevice.IsHardwareAvailable())
                {
                    device = new DirectLLM.Gpu.GpuDevice(new DirectLLM.Gpu.GpuDeviceOptions { AdapterIndex = r.GetValue(AdapterOpt) });
                    double hogGiB = r.GetValue(HogOpt);
                    if (hogGiB > 0)
                    {
                        hog = device.HoldVideoMemory((ulong)(hogGiB * (1L << 30)));
                    }
                }
                hw = HardwareInfo.Probe(device, r.GetValue(Threads), r.GetValue(Model));
            }
            finally
            {
                hog?.Dispose();
                device?.Dispose();
            }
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
            if (!hw.Cost.Calibrated)
            {
                Console.WriteLine("Note: the cost model is not calibrated for this machine (fitted defaults); run `dllm calibrate`");
            }
            if (inventory.FileBytes > hw.RamAvailable)
            {
                Console.WriteLine($"Note: the file is larger than free RAM: cold parts are read from the SSD on demand");
            }
            PlacementPlan plan = PlacementSolver.Solve(inventory, hw, new PlanOptions
            {
                GpuLayers = r.GetValue(GpuLayersOpt),
                ContextSize = Math.Clamp(r.GetValue(Ctx), 16, c.ContextLength),
                MaxBatch = r.GetValue(Batch),
                ExpertMode = ParseExperts(r.GetValue(ExpertsOpt)),
                MaxExpertSlots = r.GetValue(ExpertSlotsOpt),
                DecodeMissPolicy = r.GetValue(MissOpt),
                RamBudget = ParseSize(r.GetValue(RamBudgetOpt)),
                ExpertSource = r.GetValue(ExpertSourceOpt),
            });
            Console.WriteLine(plan.Describe());
        });
        return cmd;
    }

    private static Command CalibrateCommand()
    {
        var model = new Option<string?>("--model", "-m") { Description = "Also measure unbuffered SSD reads from this file (read-only)" };
        var cmd = new Command("calibrate", "Measure GPU/CPU/PCIe/SSD bandwidths and sync cost for the planner's cost model (cached per adapter, driver, CPU and thread count)") { AdapterOpt, Threads, model };
        cmd.SetAction(r =>
        {
            int threads = r.GetValue(Threads) is int t and > 0 ? t : DirectLLM.Cpu.CpuThreadPool.DefaultThreads;
            using DirectLLM.Gpu.GpuDevice? device = DirectLLM.Gpu.GpuDevice.IsHardwareAvailable()
                ? new DirectLLM.Gpu.GpuDevice(new DirectLLM.Gpu.GpuDeviceOptions { AdapterIndex = r.GetValue(AdapterOpt) })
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
        var cmd = WithDeviceOptions(new Command("chat", "Interactive chat (/clear, /stats, /quit)") { Model, system, n, Threads, Ctx, Batch, Temp, TopK, TopP, MinP, RepeatPenalty, FreqPenalty, PresencePenalty, Seed, NoThink });
        cmd.SetAction(async (r, ct) =>
        {
            using Engine engine = LoadEngine(r);
            using Session session = engine.CreateSession();
            bool think = !r.GetValue(NoThink);
            SamplingOptions sampling = Sampling(r, think ? SamplingOptions.Qwen3Thinking : SamplingOptions.Qwen3NoThinking);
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
                bool inReasoning = false;
                using var turnCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                ConsoleCancelEventHandler onCancel = (_, e) => { e.Cancel = true; turnCts.Cancel(); };
                Console.CancelKeyPress += onCancel;
                try
                {
                    var options = new ChatOptions { EnableThinking = think, Generation = new GenerationOptions { MaxTokens = r.GetValue(n), RenderSpecial = false } };
                    await foreach (TokenPiece piece in session.ChatAsync(history, sampling, options, turnCts.Token))
                    {
                        if (piece.IsReasoning != inReasoning)
                        {
                            Console.ForegroundColor = piece.IsReasoning ? ConsoleColor.DarkGray : ConsoleColor.Gray;
                            inReasoning = piece.IsReasoning;
                        }
                        Console.Write(piece.Text);
                        reply.Append(piece.Text);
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
                history.Add(ChatMessage.Assistant(reply.ToString()));
                PrintStats(session.LastStats);
            }
            return 0;
        });
        return cmd;
    }
}
