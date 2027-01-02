using System.CommandLine;
using System.CommandLine.Parsing;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.Cli;

/// <summary>The command-line options shared by the commands. They map to <see cref="LoadSettings"/>
/// (<see cref="ToLoadSettings"/>), which holds the one mapping to <see cref="EngineOptions"/> (run, serve, plan, dev
/// parity), <see cref="SamplingOverrides"/> and the reasoning effort (run, serve) that the app shares; the validators
/// here use its parsers. An option a command does not declare reads as default(T) (not its declared default).</summary>
internal static class CliOptions
{
    /// <summary>The download folder (<see cref="ModelLocations"/>): on the root command, so every command has it.</summary>
    public static readonly Option<string?> ModelsDir = new("--models-dir")
    {
        Description = $"The download folder (default: the one in {ModelLocations.DefaultConfigFile}, else {ModelLocations.DefaultRoot}); " +
                      "pull downloads to <dir>\\<owner>\\<repo>, -m and list look there and in the other model folders (dllm folders)",
        Recursive = true,
    };

    public static readonly Option<string> Model = new("--model", "-m")
    {
        Description = "A GGUF file (any shard of a split model), a file or model name in the model folders, a catalog id or a downloaded repository (owner/repo[:QUANT]; dllm pull fetches them)",
        Required = true,
        CustomParser = r =>
        {
            string text = r.Tokens.Count > 0 ? r.Tokens[0].Value : "";
            (string path, string? error) = ModelResolver.Resolve(text, Catalog.Load(), Locations(r));
            if (error is not null)
            {
                r.AddError(error);
            }
            return path;
        },
    };
    public static readonly Option<int> Threads = new("--threads", "-t") { Description = "CPU threads (default: physical cores)" };
    private const string ContextHelp =
        "auto (the largest from 4096 up to the trained length, at most 131072, that costs no GPU layer and with the " +
        "context full keeps 75% of the decode estimate at 4096, or adds at most 7.5 ms a token, and a short turn the same), auto:agents (for code agents: up to 256K " +
        "where a full context is read from nothing within 10 minutes, with --kv-first off 64K), auto:N (aims at N tokens, e.g. " +
        "auto:64K, at most 256K, with --kv-first off 128K; both pay speed from the first token only to reach 32K and never go below 5 tok/s decode or 50 tok/s " +
        "prefill), max (the model's trained length) or a token count such as 8192 or 32K";

    public static readonly Option<ContextSize> Ctx = ContextOption(ContextSize.Auto, "Context per session: " + ContextHelp);

    /// <summary><c>serve</c>'s --context: its clients are agents and editors, so the default is the goal for agents.</summary>
    public static readonly Option<ContextSize> ServeCtx = ContextOption(ContextSize.Agents,
        "Context per session (default auto:agents): " + ContextHelp);

    private static Option<ContextSize> ContextOption(ContextSize fallback, string description) => new("--context", "-c")
    {
        Description = description,
        DefaultValueFactory = _ => fallback,
        CustomParser = r =>
        {
            try
            {
                return r.Tokens.Count > 0 ? LoadSettings.ParseContext(r.Tokens[0].Value) : fallback;
            }
            catch (ArgumentException e)
            {
                r.AddError($"--context: {e.Message}");
                return fallback;
            }
        },
    };
    public static readonly Option<int?> MaxTokens = new("--max-tokens", "-n") { Description = "Most tokens to generate per reply (default: until the end of the turn or a full context)" };
    public static readonly Option<float?> Temperature = new("--temperature") { Description = "Temperature (0 = greedy; default: the model's)" };
    public static readonly Option<int?> TopK = new("--top-k") { Description = "Top-k (0 = off; default: the model's)" };
    public static readonly Option<float?> TopP = new("--top-p") { Description = "Top-p (1 = off; default: the model's)" };
    public static readonly Option<float?> PresencePenalty = new("--presence-penalty") { Description = "Presence penalty (0 = off; default: the model's)" };
    public static readonly Option<int?> Seed = new("--seed") { Description = "RNG seed (default: random)" };
    public static readonly Option<string?> ReasoningEffort = new("--reasoning-effort") { Description = "Thinking: off, low, medium, high or xhigh (default: the model's; Muse Glimmer takes every level, Qwen4 medium as high, other models only think or not)" };
    public static readonly Option<string> Device = new("--device") { Description = "Where to run: auto, cpu, gpu, gpu:N for DXGI adapter N, or warp (the software adapter, for correctness checks)", DefaultValueFactory = _ => "auto" };
    public static readonly Option<string?> VramLimit = new("--vram-limit") { Description = "VRAM to use at most, e.g. 6G (default: what is free)" };
    public static readonly Option<string?> RamLimit = new("--ram-limit") { Description = "RAM to count on for weights read on the host, e.g. 16G (default: what is free)" };

    public static readonly Option<string?> PrefixCache = new("--prefix-cache") { Description = "RAM for conversations a request replaces in the KV cache, restored when a request continues them: auto (a quarter of the RAM the plan leaves free, at most 8G), off (parks nothing in RAM; --prefix-cache-disk is separate), or a size such as 4G" };

    public static readonly Option<string[]> Debug = new("--debug")
    {
        Description = "Force a mechanism the planner chooses: key=value, repeatable (dllm dev keys lists the keys; DLLM_DEBUG=key=value,... sets them too, the flag wins)",
        Arity = ArgumentArity.OneOrMore,
    };

    public static readonly Option<SpeculativeMode> Speculative = new("--speculative") { Description = "Draft tokens with the model's multi-token-prediction layer and verify them in one pass: auto (for the families that have one, speculating while it measures faster than plain decoding, and not where the whole model is on the GPU without room for that layer), on or off", DefaultValueFactory = _ => SpeculativeMode.Auto };
    public static readonly Option<int> SpeculativeDepth = new("--speculative-depth") { Description = $"Drafts per decode step, 1 to {SpeculativeOptions.MaxDepth} (0 = the model's default)" };

    public static readonly Option<string?> Mmproj = new("--mmproj") { Description = "Vision encoder (mmproj GGUF) for image input; default: the one mmproj*.gguf next to the model that fits it, 'none' for no images" };
    public static readonly Option<int?> ImageMinTokens = new("--image-min-tokens") { Description = $"Fewest tokens an image takes; smaller images are scaled up (default: {new Vision.ImageTokenLimits().MinTokens})" };
    public static readonly Option<int?> ImageMaxTokens = new("--image-max-tokens") { Description = $"Most tokens an image takes; larger images are scaled down (default: {new Vision.ImageTokenLimits().MaxTokens})" };

    public static readonly Option<string[]> Lora = new("--lora")
    {
        Description = "LoRA adapter (llama.cpp's GGUF adapter format) to apply at scale 1; repeatable or comma-separated",
        Arity = ArgumentArity.OneOrMore,
    };

    public static readonly Option<string[]> LoraScaled = new("--lora-scaled")
    {
        Description = "LoRA adapter with a scale, FILE:SCALE (such as adapter.gguf:0.5); repeatable or comma-separated",
        Arity = ArgumentArity.OneOrMore,
    };

    /// <summary>The load options of every command that loads a model (besides the model, context and threads).</summary>
    public static readonly Option<string?> PrefixCacheDisk = new("--prefix-cache-disk") { Description = "Disk for long prompt prefixes (an agent's system prompt and tools, conversations returned to or that neither VRAM nor RAM can keep), kept across restarts: auto (min(16G, 10% of the free space), off on a hard disk), off, or a size such as 16G" };
    public static readonly Option<string?> PrefixCacheDiskWrites = new("--prefix-cache-disk-writes") { Description = "The most the disk prefix cache writes in a day (UTC), to spare the SSD: auto (twice its size) or a size such as 32G. Counted in its folder, across restarts and for every process; past it only system prompts and tools are written" };
    public static readonly Option<string?> PrefixCacheDir = new("--prefix-cache-dir") { Description = "The disk prefix cache's folder (default: %LOCALAPPDATA%\\DirectLLM\\prefix-cache); put it on your fastest drive" };
    public static readonly Option<string?> KvType = new("--kv-type") { Description = "How the KV cache stores a conversation: f16 (the default) or q8 (int8), which takes about half the memory per token, so a longer context or more experts fit. With q8 the most likely token differed from f16's at fewer than 1 to about 7 of 100 positions in our measurements, depending on the model. It runs on the CPU and the GPU; the speed can change either way, and DirectML attention is not used with it. Applies from the next load" };
    public static readonly Option<string?> HotExperts = new("--hot-experts") { Description = "on or off (default: on for run and serve, off for the dev measurement commands): after a load, upload the experts a MoE model's VRAM cache held last time while the engine is idle, so the first reply decodes at the warm speed (the lists are kept in %LOCALAPPDATA%\\DirectLLM\\hot-experts)" };
    public static readonly Option<string?> KvFirst = new("--kv-first") { Description = "on or off (default: on, off for the dev measurement commands): keep conversations before expert speed. A long conversation stays in VRAM beside a short request, the automatic context for agents goes to 256K (64K with off), and parked conversations take RAM from a MoE model's experts where the plan estimates an agent's turn at most 10% slower (often nowhere, when the experts fill the RAM; dllm plan says). Recommended for agents" };
    public static readonly Option[] Load = [Device, VramLimit, RamLimit, PrefixCache, KvFirst, KvType, PrefixCacheDisk, PrefixCacheDiskWrites, PrefixCacheDir, HotExperts, Speculative, SpeculativeDepth, Mmproj, ImageMinTokens, ImageMaxTokens, Lora, LoraScaled, Debug];

    /// <summary>The options <c>dllm plan</c> takes besides the model and context: every option
    /// <see cref="ToEngineOptions"/> reads, so the plan sees the values <c>run</c> would (the backend decides between
    /// the GPU and the CPU-only plan).</summary>
    public static readonly Option[] Plan = [.. Load, Threads];

    /// <summary>The sampling and thinking options of run and serve (serve: per-request defaults).</summary>
    public static readonly Option[] Sampling = [Temperature, TopK, TopP, PresencePenalty, Seed, ReasoningEffort];

    static CliOptions()
    {
        ReasoningEffort.HelpName = string.Join("|", ReasoningEfforts.Names);
        ReasoningEffort.CompletionSources.Add([.. ReasoningEfforts.Names]);
        Check(ReasoningEffort, v => LoadSettings.Default with { ReasoningEffort = v }, nameof(LoadSettings.ReasoningEffort));
        HotExperts.AcceptOnlyFromAmong("on", "off");
        KvFirst.AcceptOnlyFromAmong("on", "off");
        KvType.AcceptOnlyFromAmong("f16", "q8");
        KvType.Validators.Add(r =>
        {
            if (r.GetValueOrDefault<string?>() != "q8")
            {
                return;
            }
            DebugOptions debug;
            try
            {
                debug = DebugOptionsOf(r.GetValue(Debug) ?? []);
            }
            catch (ArgumentException)
            {
                return; // --debug reports it
            }
            try
            {
                Engine.CheckKvType(Runtime.KvType.Q8, debug);
            }
            catch (ArgumentException e)
            {
                r.AddError($"{KvType.Name}: {e.Message}");
            }
        });
        Check(Threads, v => LoadSettings.Default with { Threads = v }, nameof(LoadSettings.Threads));
        Check(SpeculativeDepth,v => LoadSettings.Default with { SpeculativeDepth = v }, nameof(LoadSettings.SpeculativeDepth));
        Check(Device, v => LoadSettings.Default with { Device = v }, nameof(LoadSettings.Device));
        Check(VramLimit, v => LoadSettings.Default with { VramLimit = v }, nameof(LoadSettings.VramLimit));
        Check(RamLimit, v => LoadSettings.Default with { RamLimit = v }, nameof(LoadSettings.RamLimit));
        Check(PrefixCache, v => LoadSettings.Default with { PrefixCache = v }, nameof(LoadSettings.PrefixCache));
        Check(PrefixCacheDisk, v => LoadSettings.Default with { PrefixCacheDisk = v }, nameof(LoadSettings.PrefixCacheDisk));
        Check(PrefixCacheDiskWrites, v => LoadSettings.Default with { PrefixCacheDiskWrites = v }, nameof(LoadSettings.PrefixCacheDiskWrites));
        Check(Debug, v => LoadSettings.Default with { Debug = v ?? [] }, nameof(LoadSettings.Debug));
        Check(ImageMinTokens, v => LoadSettings.Default with { ImageMinTokens = v }, nameof(LoadSettings.ImageMinTokens));
        Check(ImageMaxTokens, v => LoadSettings.Default with { ImageMaxTokens = v }, nameof(LoadSettings.ImageMaxTokens));
        LoraScaled.Validators.Add(r =>
        {
            try
            {
                LoadSettings.ParseLoraFlags(null, r.GetValueOrDefault<string[]?>());
            }
            catch (ArgumentException e)
            {
                r.AddError($"{LoraScaled.Name}: {e.Message}");
            }
        });
        MaxTokens.Validators.Add(r =>
        {
            if (r.GetValueOrDefault<int?>() is < 1)
            {
                r.AddError("--max-tokens must be at least 1");
            }
        });
    }

    /// <summary>Validates <paramref name="option"/> as the <see cref="LoadSettings"/> field it sets.</summary>
    private static void Check<T>(Option<T> option, Func<T, LoadSettings> settings, string field) =>
        option.Validators.Add(r =>
        {
            foreach (LoadSettingsError e in settings(r.GetValueOrDefault<T>()).Validate().Where(e => e.Field == field))
            {
                r.AddError($"{option.Name}: {e.Message}");
            }
        });

    public static Command WithLoadOptions(Command cmd) => With(cmd, Load);

    public static Command With(Command cmd, IEnumerable<Option> options)
    {
        foreach (Option o in options)
        {
            cmd.Options.Add(o);
        }
        return cmd;
    }

    /// <summary>The model folders: <c>--models-dir</c> over the shared file, and <see cref="ModelLocations.PathVariable"/>.</summary>
    public static ModelLocations Locations(ParseResult r) => ModelLocations.Load(r.GetValue(ModelsDir));

    private static ModelLocations Locations(SymbolResult r) => ModelLocations.Load(r.GetValue(ModelsDir));

    /// <summary>--device: auto, cpu, gpu (the first hardware adapter), gpu:N (DXGI adapter N) or warp.</summary>
    public static (ComputeDevice Device, int? Adapter) ParseDevice(string? s) => LoadSettings.ParseDevice(s);

    /// <summary>The debug keys of <c>DLLM_DEBUG</c>, then <paramref name="flags"/> (the flags win).</summary>
    public static DebugOptions DebugOptionsOf(IEnumerable<string> flags) => LoadSettings.ParseDebugOptions(DebugEntries(flags));

    private static string[] DebugEntries(IEnumerable<string> flags) =>
        [.. DebugKeys.Split(Environment.GetEnvironmentVariable("DLLM_DEBUG")), .. flags];

    /// <summary>The mechanism overrides: <c>DLLM_DEBUG</c> and <c>--debug</c>.</summary>
    public static DebugOptions ToDebugOptions(ParseResult r) => DebugOptionsOf(r.GetValue(Debug) ?? []);

    /// <summary>The flags as <see cref="LoadSettings"/>; <paramref name="contextSize"/> overrides --context (parity
    /// sizes the context from the reference file). <paramref name="measurement"/>: a dev measurement command, whose
    /// numbers must not depend on what an earlier run left behind, so the hot-expert preload is off unless
    /// --hot-experts on asks for it, nor on an earlier prompt held in VRAM, so prefix-hold is off unless a --debug key
    /// turns it on.</summary>
    public static LoadSettings ToLoadSettings(ParseResult r, ContextSize? contextSize = null, bool measurement = false) => new()
    {
        Context = (contextSize ?? ContextOf(r)).ToString(),
        Threads = r.GetValue(Threads),
        Device = r.GetValue(Device),
        VramLimit = r.GetValue(VramLimit),
        RamLimit = r.GetValue(RamLimit),
        PrefixCache = r.GetValue(PrefixCache),
        KvFirst = r.GetValue(KvFirst) is { } kv ? LoadSettings.ParseSwitch(kv) : measurement ? false : null,
        KvType = r.GetValue(KvType),
        PrefixCacheDisk = r.GetValue(PrefixCacheDisk),
        PrefixCacheDiskWrites = r.GetValue(PrefixCacheDiskWrites),
        PrefixCacheDir = r.GetValue(PrefixCacheDir),
        HotExperts = r.GetValue(HotExperts) is { } hot ? LoadSettings.ParseSwitch(hot) : measurement ? false : null,
        Debug = [.. measurement ? ["prefix-hold=off"] : Array.Empty<string>(), .. DebugEntries(r.GetValue(Debug) ?? [])],
        Speculative = r.GetValue(Speculative).ToString(),
        SpeculativeDepth = r.GetValue(SpeculativeDepth),
        Mmproj = r.GetValue(Mmproj),
        ImageMinTokens = r.GetValue(ImageMinTokens),
        ImageMaxTokens = r.GetValue(ImageMaxTokens),
        Lora = LoadSettings.ParseLoraFlags(r.GetValue(Lora), r.GetValue(LoraScaled)),
        ReasoningEffort = r.GetValue(ReasoningEffort),
        Temperature = r.GetValue(Temperature),
        TopK = r.GetValue(TopK),
        TopP = r.GetValue(TopP),
        PresencePenalty = r.GetValue(PresencePenalty),
        Seed = r.GetValue(Seed),
    };

    /// <summary>The command's --context: <c>serve</c>'s own option (default <c>auto:agents</c>) or the shared one.</summary>
    private static ContextSize ContextOf(ParseResult r) =>
        r.CommandResult.Command.Options.Contains(ServeCtx) ? r.GetValue(ServeCtx) : r.GetValue(Ctx);

    /// <summary>The engine options of a command; <paramref name="contextSize"/> overrides --context.</summary>
    public static EngineOptions ToEngineOptions(ParseResult r, ContextSize? contextSize = null, bool measurement = false) =>
        ToLoadSettings(r, contextSize, measurement).ToEngineOptions();

    /// <summary>--image-min-tokens and --image-max-tokens over the defaults.</summary>
    public static Vision.ImageTokenLimits ImageTokens(ParseResult r) => ToLoadSettings(r).ImageTokens();

    /// <summary>The sampling flags given on the command line; the others stay null and keep the preset's values.</summary>
    public static SamplingOverrides ToSampling(ParseResult r) => ToLoadSettings(r).ToSampling();

    /// <summary>--reasoning-effort (Default when not given).</summary>
    public static ReasoningEffort Effort(ParseResult r) => ToLoadSettings(r).Effort();
}
