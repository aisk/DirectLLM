using System.CommandLine;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Cli;

/// <summary>The command-line options shared by the commands, and the one mapping from them to
/// <see cref="EngineOptions"/> (run, serve, plan, dev parity) and <see cref="SamplingOverrides"/> (run, serve).
/// An option a command does not declare reads as default(T) (not its declared default).</summary>
internal static class CliOptions
{
    public static readonly Option<string> Model = new("--model", "-m") { Description = "Path to a GGUF model", Required = true };
    public static readonly Option<int> Threads = new("--threads", "-t") { Description = "CPU threads (default: physical cores)" };
    public static readonly Option<int> Ctx = new("--ctx", "-c") { Description = "Context size in tokens", DefaultValueFactory = _ => 4096 };
    public static readonly Option<int> Batch = new("--batch", "-b") { Description = "Prefill batch size", DefaultValueFactory = _ => 256 };
    public static readonly Option<int?> MaxTokens = new("--max-tokens", "-n") { Description = "Most tokens to generate per reply (default: until the end of the turn or a full context)" };
    public static readonly Option<float?> Temperature = new("--temperature") { Description = "Temperature (0 = greedy; default: the model's)" };
    public static readonly Option<int?> TopK = new("--top-k") { Description = "Top-k (0 = off; default: the model's)" };
    public static readonly Option<float?> TopP = new("--top-p") { Description = "Top-p (1 = off; default: the model's)" };
    public static readonly Option<float?> PresencePenalty = new("--presence-penalty") { Description = "Presence penalty (0 = off; default: the model's)" };
    public static readonly Option<int?> Seed = new("--seed") { Description = "RNG seed (default: random)" };
    public static readonly Option<string?> ReasoningEffort = new("--reasoning-effort") { Description = "Thinking: off, low, high or xhigh (default: the model's; levels are Qwen4's, other models only think or not)" };
    public static readonly Option<ComputeBackend> Backend = new("--backend") { Description = "auto, cpu or gpu", DefaultValueFactory = _ => ComputeBackend.Auto };
    public static readonly Option<int> GpuLayers = new("--gpu-layers", "-ngl") { Description = "Layers on the GPU, from the first (-1 = all that fit)", DefaultValueFactory = _ => -1 };
    public static readonly Option<int> Adapter = new("--adapter") { Description = "DXGI adapter index (-1 = first hardware GPU)", DefaultValueFactory = _ => -1 };
    public static readonly Option<double> Hog = new("--hog") { Description = "Occupy this many GiB of VRAM first (simulate a smaller card)" };
    public static readonly Option<string> Experts = new("--experts") { Description = "MoE experts of GPU layers: auto, resident, cache or cpu", DefaultValueFactory = _ => "auto" };
    public static readonly Option<int> ExpertSlots = new("--expert-slots") { Description = "Cap on VRAM expert cache slots (0 = as many as fit)" };
    public static readonly Option<ExpertMissPolicy> Miss = new("--miss") { Description = "Expert cache misses in decode: upload or cpu", DefaultValueFactory = _ => ExpertMissPolicy.Cpu };
    public static readonly Option<ExpertMissPolicy> PrefillMiss = new("--prefill-miss") { Description = "Expert cache misses in prefill: upload or cpu", DefaultValueFactory = _ => ExpertMissPolicy.Upload };
    public static readonly Option<string?> RamBudget = new("--ram-budget") { Description = "Host RAM for the MoE expert arena, e.g. 4G or 512M (selects the arena; simulates a smaller machine)" };
    public static readonly Option<ExpertSource> Source = new("--expert-source") { Description = "Host copy of MoE experts: auto, mmap (page cache) or arena (RAM budget + unbuffered SSD reads)", DefaultValueFactory = _ => ExpertSource.Auto };
    public static readonly Option<DmlAttentionMode> DmlAttention = new("--dml-attention") { Description = "Prefill attention over long contexts through DirectML: auto (when VRAM is to spare), on or off; DLLM_DML_ATTENTION applies when this is auto", DefaultValueFactory = _ => DmlAttentionMode.Auto };
    public static readonly Option<PrefetchMode> Prefetch = new("--prefetch") { Description = "Read the next layer's predicted experts ahead into the arena: auto, on or off", DefaultValueFactory = _ => PrefetchMode.Auto };
    public static readonly Option<PrefillStreamMode> PrefillStream = new("--prefill-stream") { Description = "Prefill of a partial offload's CPU layers on the GPU, streaming their weights: auto (reserves VRAM for the largest quarter of a layer when it fits or pays for the GPU layers it costs; each batch streams when the cost model says it is faster), on (always reserve, stream every prefill batch) or off", DefaultValueFactory = _ => PrefillStreamMode.Auto };

    public static readonly Option<SpeculativeMode> Speculative = new("--speculative") { Description = "Draft tokens with the model's multi-token-prediction layer and verify them in one pass: auto (on where it is faster), on or off", DefaultValueFactory = _ => SpeculativeMode.Auto };
    public static readonly Option<int> SpeculativeDepth = new("--speculative-depth") { Description = $"Drafts per decode step, 1 to {SpeculativeOptions.MaxDepth} (0 = the model's default)" };

    /// <summary>The device options of every command that loads a model.</summary>
    public static readonly Option[] Device = [Backend, GpuLayers, Adapter, Hog, Experts, ExpertSlots, Miss, PrefillMiss, RamBudget, Source, Prefetch, DmlAttention, PrefillStream, Speculative, SpeculativeDepth];

    /// <summary>The options <c>dllm plan</c> takes besides the model, context and batch: every option
    /// <see cref="ToEngineOptions"/> reads, so the plan sees the values <c>run</c> would (the backend decides between
    /// the GPU and the CPU-only plan; prefill misses and prefetch do not change the plan).</summary>
    public static readonly Option[] Plan = [.. Device, Threads];

    /// <summary>The sampling and thinking options of run and serve (serve: per-request defaults).</summary>
    public static readonly Option[] Sampling = [Temperature, TopK, TopP, PresencePenalty, Seed, ReasoningEffort];

    static CliOptions()
    {
        ReasoningEffort.AcceptOnlyFromAmong([.. ReasoningEfforts.Names]);
        SpeculativeDepth.Validators.Add(r =>
        {
            if (r.GetValueOrDefault<int>() is < 0 or > SpeculativeOptions.MaxDepth)
            {
                r.AddError($"--speculative-depth must be 0 to {SpeculativeOptions.MaxDepth}");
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

    public static Command WithDeviceOptions(Command cmd) => With(cmd, Device);

    public static Command With(Command cmd, IEnumerable<Option> options)
    {
        foreach (Option o in options)
        {
            cmd.Options.Add(o);
        }
        return cmd;
    }

    public static ExpertMode? ParseExperts(string? s) => s?.ToLowerInvariant() switch
    {
        null or "" or "auto" => null,
        "resident" => ExpertMode.Resident,
        "cache" => ExpertMode.Cache,
        "cpu" => ExpertMode.Cpu,
        _ => throw new ArgumentException($"--experts: expected auto, resident, cache or cpu, got '{s}'"),
    };

    /// <summary>The mechanism overrides (GPU layers, experts, host tiers).</summary>
    public static TuningOptions ToTuning(ParseResult r) => new()
    {
        GpuLayers = r.GetValue(GpuLayers) is int n and >= 0 ? n : null,
        VramHog = (long)(r.GetValue(Hog) * (1L << 30)),
        ExpertMode = ParseExperts(r.GetValue(Experts)),
        MaxExpertSlots = r.GetValue(ExpertSlots),
        DecodeMissPolicy = r.GetValue(Miss),
        PrefillMissPolicy = r.GetValue(PrefillMiss),
        ExpertArena = ByteSize.Parse(r.GetValue(RamBudget)),
        ExpertSource = r.GetValue(Source),
        Prefetch = r.GetValue(Prefetch),
        DmlAttention = r.GetValue(DmlAttention),
        PrefillStream = r.GetValue(PrefillStream),
    };

    /// <summary>The engine options of a command; <paramref name="contextSize"/> overrides --ctx (parity sizes the
    /// context from the reference file).</summary>
    public static EngineOptions ToEngineOptions(ParseResult r, int? contextSize = null) => new()
    {
        ContextSize = contextSize ?? r.GetValue(Ctx),
        Threads = r.GetValue(Threads),
        BatchSize = r.GetValue(Batch),
        Backend = r.GetValue(Backend),
        AdapterIndex = r.GetValue(Adapter),
        Tuning = ToTuning(r),
        Speculative = new SpeculativeOptions { Mode = r.GetValue(Speculative), Depth = r.GetValue(SpeculativeDepth) },
    };

    /// <summary>The sampling flags given on the command line; the others stay null and keep the preset's values.</summary>
    public static SamplingOverrides ToSampling(ParseResult r) => new()
    {
        Temperature = r.GetValue(Temperature),
        TopK = r.GetValue(TopK),
        TopP = r.GetValue(TopP),
        PresencePenalty = r.GetValue(PresencePenalty),
        Seed = r.GetValue(Seed),
    };

    /// <summary>--reasoning-effort (Default when not given).</summary>
    public static ReasoningEffort Effort(ParseResult r) =>
        r.GetValue(ReasoningEffort) is string s ? ReasoningEfforts.Parse(s) : DirectLLM.Runtime.ReasoningEffort.Default;
}
