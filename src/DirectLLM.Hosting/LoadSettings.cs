using System.Globalization;
using System.Text.Json.Serialization;
using DirectLLM.Runtime;

namespace DirectLLM.Hosting;

/// <summary>One problem with a <see cref="LoadSettings"/> field: the field's property name and what is wrong.</summary>
public sealed record LoadSettingsError(string Field, string Message);

/// <summary>A LoRA adapter of <see cref="LoadSettings.Lora"/>: its GGUF file and the user's scale (1: as trained).</summary>
public sealed record LoraSetting
{
    [JsonPropertyName("path")] public string Path { get; init; } = "";
    [JsonPropertyName("scale")] public float Scale { get; init; } = 1f;
}

/// <summary>The user's options for loading and running a model, as the user writes them (the CLI's flags, the app's
/// settings), and the one mapping from them to <see cref="EngineOptions"/>, <see cref="SamplingOverrides"/> and
/// <see cref="ReasoningEffort"/>. Null or blank fields keep the engine's default. <see cref="Validate"/> checks every
/// field with the parsers the mapping uses, so a value that validates also maps.</summary>
public sealed record LoadSettings
{
    /// <summary>Every field at the engine's default.</summary>
    public static LoadSettings Default { get; } = new();

    /// <summary>"auto", "max" or a token count ("8192", "32K"); see <see cref="ContextSize.Parse"/>.</summary>
    [JsonPropertyName("context")] public string? Context { get; init; }

    /// <summary>CPU threads; null or 0: the physical cores.</summary>
    [JsonPropertyName("threads")] public int? Threads { get; init; }

    /// <summary>"auto", "cpu", "gpu" (the first hardware adapter) or "gpu:N" (DXGI adapter N).</summary>
    [JsonPropertyName("device")] public string? Device { get; init; }

    /// <summary>The most video memory a load may plan for ("8G"); null: what is free.</summary>
    [JsonPropertyName("vramLimit")] public string? VramLimit { get; init; }

    /// <summary>The most RAM a load may count on ("16G"); null: what is free.</summary>
    [JsonPropertyName("ramLimit")] public string? RamLimit { get; init; }

    /// <summary>The prefix cache's RAM: "auto", "off" or a size ("4G"); null: auto
    /// (<see cref="EngineOptions.PrefixCacheBytes"/>).</summary>
    [JsonPropertyName("prefixCache")] public string? PrefixCache { get; init; }

    /// <summary>Conversations before expert speed (<see cref="EngineOptions.KvFirst"/>, <c>--kv-first</c>); null: on.</summary>
    [JsonPropertyName("kvFirst")] public bool? KvFirst { get; init; }

    /// <summary>How the KV cache stores its values: "f16" or "q8", about half the memory
    /// (<see cref="EngineOptions.KvType"/>, <c>--kv-type</c>); null: f16.</summary>
    [JsonPropertyName("kvType")] public string? KvType { get; init; }

    /// <summary>The prefix cache's disk tier: "auto", "off" or a size ("16G"); null: auto
    /// (<see cref="EngineOptions.PrefixCacheDiskBytes"/>).</summary>
    [JsonPropertyName("prefixCacheDisk")] public string? PrefixCacheDisk { get; init; }

    /// <summary>The most the disk tier writes in a day (UTC): "auto" or a size ("32G"); null: auto, twice its budget
    /// (<see cref="EngineOptions.PrefixCacheDiskWriteBytes"/>).</summary>
    [JsonPropertyName("prefixCacheDiskWrites")] public string? PrefixCacheDiskWrites { get; init; }

    /// <summary>The disk tier's folder; null: <c>%LOCALAPPDATA%\DirectLLM\prefix-cache</c> (<see cref="Runtime.PrefixCache.PrefixDiskCache.Choose"/>; the
    /// engine itself opens no disk tier without a folder).</summary>
    [JsonPropertyName("prefixCacheDir")] public string? PrefixCacheDir { get; init; }

    /// <summary>What the disk tier keeps: "conversations" (null, the default) or "heads" (system prompts and tools
    /// only, <see cref="EngineOptions.PrefixCacheDiskScope"/>).</summary>
    [JsonPropertyName("prefixCacheDiskScope")] public string? PrefixCacheDiskScope { get; init; }

    /// <summary>Whether a load uploads the experts the VRAM expert cache held last time while the engine is idle
    /// (<see cref="EngineOptions.PreloadHotExperts"/>; the lists are kept in <c>%LOCALAPPDATA%\DirectLLM\hot-experts</c>);
    /// null: on.</summary>
    [JsonPropertyName("hotExperts")] public bool? HotExperts { get; init; }

    /// <summary>"auto", "on" or "off" (<see cref="SpeculativeMode"/>).</summary>
    [JsonPropertyName("speculative")] public string? Speculative { get; init; }

    /// <summary>Drafts per decode step, 1 to <see cref="SpeculativeOptions.MaxDepth"/>; null or 0: the model's.</summary>
    [JsonPropertyName("speculativeDepth")] public int? SpeculativeDepth { get; init; }

    /// <summary>Mechanism overrides, <c>key=value</c>, each entry possibly a comma-separated list; later entries
    /// win (<see cref="DebugKeys"/>).</summary>
    [JsonPropertyName("debug")] public IReadOnlyList<string> Debug { get; init; } = [];

    /// <summary>The vision encoder (mmproj GGUF), <see cref="EngineOptions.NoMmproj"/>, or null to look next to the
    /// model.</summary>
    [JsonPropertyName("mmproj")] public string? Mmproj { get; init; }

    /// <summary>LoRA adapters applied at run time (<see cref="EngineOptions.Adapters"/>), in order.</summary>
    [JsonPropertyName("lora")] public IReadOnlyList<LoraSetting> Lora { get; init; } = [];

    [JsonPropertyName("imageMinTokens")] public int? ImageMinTokens { get; init; }
    [JsonPropertyName("imageMaxTokens")] public int? ImageMaxTokens { get; init; }

    /// <summary>"off", "low", "medium", "high" or "xhigh"; null: the model's (<see cref="ReasoningEfforts"/>).</summary>
    [JsonPropertyName("reasoningEffort")] public string? ReasoningEffort { get; init; }

    [JsonPropertyName("temperature")] public float? Temperature { get; init; }
    [JsonPropertyName("topK")] public int? TopK { get; init; }
    [JsonPropertyName("topP")] public float? TopP { get; init; }
    [JsonPropertyName("presencePenalty")] public float? PresencePenalty { get; init; }
    [JsonPropertyName("seed")] public int? Seed { get; init; }

    /// <summary>Every field that does not parse or is out of range; empty when the settings map.</summary>
    public IReadOnlyList<LoadSettingsError> Validate()
    {
        var errors = new List<LoadSettingsError>();
        void Check(string field, Action parse)
        {
            try
            {
                parse();
            }
            catch (ArgumentException e)
            {
                errors.Add(new LoadSettingsError(field, e.Message));
            }
        }
        Check(nameof(Context), () => ParseContext(Context));
        Check(nameof(Threads), () => Positive(Threads, "threads", 0));
        Check(nameof(Device), () => ParseDevice(Device));
        Check(nameof(VramLimit), () => ParseSize(VramLimit));
        Check(nameof(RamLimit), () => ParseSize(RamLimit));
        Check(nameof(PrefixCache), () => ParsePrefixCache(PrefixCache));
        Check(nameof(PrefixCacheDisk), () => ParsePrefixCache(PrefixCacheDisk));
        Check(nameof(PrefixCacheDiskWrites), () => ParseDiskWrites(PrefixCacheDiskWrites));
        Check(nameof(PrefixCacheDiskScope), () => ParseDiskScope(PrefixCacheDiskScope));
        Check(nameof(Speculative), () => ParseSpeculative(Speculative));
        Check(nameof(SpeculativeDepth), () => ParseDepth(SpeculativeDepth));
        Check(nameof(Debug), () => ParseDebugOptions(Debug));
        Check(nameof(KvType), () =>
        {
            KvType type = ParseKvType(KvType);
            if (errors.All(e => e.Field != nameof(Debug)))
            {
                Engine.CheckKvType(type, ParseDebugOptions(Debug));
            }
        });
        Check(nameof(ImageMinTokens), () => Positive(ImageMinTokens, "image tokens", 1));
        Check(nameof(ImageMaxTokens), () => Positive(ImageMaxTokens, "image tokens", 1));
        Check(nameof(ReasoningEffort), () => ParseEffort(ReasoningEffort));
        Check(nameof(Lora), () => ParseLora(Lora));
        return errors;
    }

    /// <summary>The engine's load options. Throws <see cref="ArgumentException"/> for a field that does not parse
    /// (<see cref="Validate"/> lists them all).</summary>
    public EngineOptions ToEngineOptions()
    {
        (ComputeDevice device, int? adapter) = ParseDevice(Device);
        DebugOptions debug = ParseDebugOptions(Debug);
        KvType kvType = ParseKvType(KvType);
        Engine.CheckKvType(kvType, debug);
        string prefixFolder = Runtime.PrefixCache.PrefixDiskCache.Choose(PrefixCacheDir, out bool defaultFolder);
        return new EngineOptions
        {
            Context = ParseContext(Context),
            Threads = Positive(Threads, "threads", 0) ?? 0,
            Device = device,
            AdapterIndex = adapter,
            VramLimit = ParseSize(VramLimit),
            RamLimit = ParseSize(RamLimit),
            PrefixCacheBytes = ParsePrefixCache(PrefixCache),
            KvFirst = KvFirst ?? true,
            KvType = kvType,
            PrefixCacheDiskBytes = ParsePrefixCache(PrefixCacheDisk),
            PrefixCacheDiskWriteBytes = ParseDiskWrites(PrefixCacheDiskWrites),
            PrefixCacheDirectory = prefixFolder,
            PrefixCacheDefaultFolder = defaultFolder,
            PrefixCacheDiskScope = ParseDiskScope(PrefixCacheDiskScope),
            PreloadHotExperts = HotExperts ?? true,
            Debug = debug,
            Speculative = new SpeculativeOptions { Mode = ParseSpeculative(Speculative), Depth = ParseDepth(SpeculativeDepth) },
            Mmproj = string.IsNullOrWhiteSpace(Mmproj) ? null : Mmproj,
            ImageTokens = ImageTokens(),
            Adapters = ParseLora(Lora),
        };
    }

    /// <summary>"on" (or blank) or "off": a switch as the CLI writes it.</summary>
    public static bool ParseSwitch(string? s) =>
        (string.IsNullOrWhiteSpace(s) ? "on" : s.Trim().ToLowerInvariant()) switch
        {
            "on" => true,
            "off" => false,
            _ => throw new ArgumentException($"expected on or off, got '{s}'"),
        };

    /// <summary>The adapters of <paramref name="lora"/>: a path each, and a finite scale.</summary>
    public static IReadOnlyList<Adapters.LoraSpec> ParseLora(IEnumerable<LoraSetting>? lora)
    {
        Adapters.LoraSpec[] specs = (lora ?? []).Select(l => string.IsNullOrWhiteSpace(l.Path)
                ? throw new ArgumentException("a LoRA adapter needs a file")
                : !float.IsFinite(l.Scale)
                    ? throw new ArgumentException($"LoRA scale must be a finite number, got {l.Scale}")
                    : new Adapters.LoraSpec(l.Path.Trim(), l.Scale))
            .ToArray();
        return specs.Length == 0 ? [] : specs; // the shared empty list: options without adapters compare equal
    }

    /// <summary>LoRA adapters as llama.cpp's flags give them: <c>--lora FILE</c> (scale 1) and
    /// <c>--lora-scaled FILE:SCALE</c>, each possibly a comma-separated list (<see cref="Adapters.LoraSpec.Parse"/>).</summary>
    public static IReadOnlyList<LoraSetting> ParseLoraFlags(IEnumerable<string>? lora, IEnumerable<string>? scaled)
    {
        static IEnumerable<string> Split(IEnumerable<string>? v) =>
            (v ?? []).SelectMany(s => s.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
        return Split(lora).Select(s => new LoraSetting { Path = s })
            .Concat(Split(scaled).Select(s => Adapters.LoraSpec.Parse(s, scaled: true))
                .Select(l => new LoraSetting { Path = l.Path, Scale = l.Scale }))
            .ToArray();
    }

    /// <summary>The sampling fields given; the others stay null and keep the preset's values.</summary>
    internal SamplingOverrides ToSampling() => new()
    {
        Temperature = Temperature,
        TopK = TopK,
        TopP = TopP,
        PresencePenalty = PresencePenalty,
        Seed = Seed,
    };

    /// <summary>The reasoning effort (<see cref="Runtime.ReasoningEffort.Default"/> when not given).</summary>
    public ReasoningEffort Effort() => ParseEffort(ReasoningEffort);

    /// <summary>The image token limits over the defaults (a minimum above the default maximum raises the maximum
    /// with it).</summary>
    public Vision.ImageTokenLimits ImageTokens()
    {
        var limits = new Vision.ImageTokenLimits();
        int min = Positive(ImageMinTokens, "image tokens", 1) ?? limits.MinTokens;
        int max = Positive(ImageMaxTokens, "image tokens", 1) ?? Math.Max(limits.MaxTokens, min);
        return new Vision.ImageTokenLimits { MinTokens = Math.Min(min, max), MaxTokens = max };
    }

    public static ContextSize ParseContext(string? s) =>
        string.IsNullOrWhiteSpace(s) ? ContextSize.Auto : ContextSize.Parse(s);

    /// <summary>auto, cpu, gpu (the first hardware adapter), gpu:N (DXGI adapter N) or warp (the software adapter,
    /// for correctness checks: every kernel runs on the CPU with 4-lane waves); blank is auto.</summary>
    public static (ComputeDevice Device, int? Adapter) ParseDevice(string? s)
    {
        string v = string.IsNullOrWhiteSpace(s) ? "auto" : s.Trim().ToLowerInvariant();
        switch (v)
        {
            case "auto":
                return (ComputeDevice.Auto, null);
            case "cpu":
                return (ComputeDevice.Cpu, null);
            case "gpu":
                return (ComputeDevice.Gpu, null);
            case "warp":
                return (ComputeDevice.Gpu, Gpu.GpuDevice.WarpAdapterIndex()
                    ?? throw new ArgumentException("--device warp: DXGI lists no software adapter"));
        }
        if (v.StartsWith("gpu:", StringComparison.Ordinal) &&
            int.TryParse(v[4..], NumberStyles.None, CultureInfo.InvariantCulture, out int n))
        {
            return (ComputeDevice.Gpu, n);
        }
        throw new ArgumentException($"expected auto, cpu, gpu, gpu:N or warp, got '{s}'");
    }

    /// <summary>A size limit ("8G"): null when blank, else more than 0.</summary>
    public static long? ParseSize(string? s)
    {
        if (string.IsNullOrWhiteSpace(s))
        {
            return null;
        }
        long v = ByteSize.Parse(s);
        return v > 0 ? v : throw new ArgumentException($"expected a size above 0 such as 8G, got '{s}'");
    }

    /// <summary>The prefix cache's budget: null for auto (or blank), 0 for off, else a size above 0 ("4G").</summary>
    public static long? ParsePrefixCache(string? s)
    {
        string v = string.IsNullOrWhiteSpace(s) ? "auto" : s.Trim().ToLowerInvariant();
        if (v == "auto")
        {
            return null;
        }
        if (v is "off" or "0")
        {
            return 0;
        }
        try
        {
            return ParseSize(v);
        }
        catch (ArgumentException)
        {
            throw new ArgumentException($"expected auto, off or a size such as 4G, got '{s}'");
        }
    }

    /// <summary>The disk tier's daily write cap: null for auto (or blank), else a size above 0 ("32G").</summary>
    public static long? ParseDiskWrites(string? s)
    {
        if (string.IsNullOrWhiteSpace(s) || s.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }
        try
        {
            return ParseSize(s);
        }
        catch (ArgumentException)
        {
            throw new ArgumentException($"expected auto or a size above 0 such as 32G, got '{s}'");
        }
    }

    /// <summary>The KV cache's type: "f16" (or blank) or "q8".</summary>
    public static KvType ParseKvType(string? s) =>
        (string.IsNullOrWhiteSpace(s) ? "f16" : s.Trim().ToLowerInvariant()) switch
        {
            "f16" => Runtime.KvType.F16,
            "q8" => Runtime.KvType.Q8,
            _ => throw new ArgumentException($"expected f16 or q8, got '{s}'"),
        };

    /// <summary>The disk tier's scope: "conversations" (or blank) or "heads".</summary>
    public static Runtime.PrefixCache.PrefixDiskScope ParseDiskScope(string? s) =>
        (string.IsNullOrWhiteSpace(s) ? "conversations" : s.Trim().ToLowerInvariant()) switch
        {
            "conversations" => Runtime.PrefixCache.PrefixDiskScope.Conversations,
            "heads" => Runtime.PrefixCache.PrefixDiskScope.Heads,
            _ => throw new ArgumentException($"expected conversations or heads, got '{s}'"),
        };

    /// <summary>The prefix cache setting as it is stored: "auto", "off" or an upper-case size; throws when it does not
    /// parse.</summary>
    public static string NormalizePrefixCache(string? s) => ParsePrefixCache(s) switch
    {
        null => "auto",
        0 => "off",
        _ => s!.Trim().ToUpperInvariant(),
    };

    /// <summary>A size limit as it is stored: trimmed and upper case ("8g" is "8G"), null when blank. Throws when it
    /// does not parse.</summary>
    public static string? NormalizeSize(string? s) =>
        ParseSize(s) is null ? null : s!.Trim().ToUpperInvariant();

    public static SpeculativeMode ParseSpeculative(string? s) =>
        (string.IsNullOrWhiteSpace(s) ? "auto" : s.Trim().ToLowerInvariant()) switch
        {
            "auto" => SpeculativeMode.Auto,
            "on" => SpeculativeMode.On,
            "off" => SpeculativeMode.Off,
            _ => throw new ArgumentException($"expected auto, on or off, got '{s}'"),
        };

    private static int ParseDepth(int? depth) => depth is null or 0 ? 0
        : depth is >= 1 and <= SpeculativeOptions.MaxDepth ? depth.Value
        : throw new ArgumentException($"speculative depth must be 0 to {SpeculativeOptions.MaxDepth}");

    /// <summary>The mechanism overrides of <paramref name="entries"/> (each <c>key=value</c> or a comma-separated
    /// list of them), applied in order.</summary>
    internal static DebugOptions ParseDebugOptions(IEnumerable<string>? entries) =>
        DebugKeys.Apply((entries ?? []).SelectMany(DebugKeys.Split));

    public static ReasoningEffort ParseEffort(string? s) =>
        string.IsNullOrWhiteSpace(s) ? Runtime.ReasoningEffort.Default
        : ReasoningEfforts.TryParse(s, out ReasoningEffort effort) ? effort
        : throw new ArgumentException($"expected {string.Join(", ", ReasoningEfforts.Names)}, got '{s}'");

    private static int? Positive(int? v, string what, int min) =>
        v is null || v >= min ? v : throw new ArgumentException($"{what} must be at least {min}");
}
