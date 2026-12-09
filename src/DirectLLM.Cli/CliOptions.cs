using System.CommandLine;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Cli;

/// <summary>The command-line options shared by the commands, and the one mapping from them to
/// <see cref="EngineOptions"/> (run, chat, serve, parity, plan) and <see cref="SamplingOptions"/> (run, chat, serve).
/// An option a command does not declare reads as default(T) (not its declared default).</summary>
internal static class CliOptions
{
    public static readonly Option<string> Model = new("--model", "-m") { Description = "Path to a GGUF model", Required = true };
    public static readonly Option<int> Threads = new("--threads", "-t") { Description = "CPU threads (default: physical cores)" };
    public static readonly Option<int> Ctx = new("--ctx", "-c") { Description = "Context size in tokens", DefaultValueFactory = _ => 4096 };
    public static readonly Option<int> Batch = new("--batch", "-b") { Description = "Prefill batch size", DefaultValueFactory = _ => 256 };
    public static readonly Option<float?> Temp = new("--temp") { Description = "Temperature (0 = greedy)" };
    public static readonly Option<int?> TopK = new("--top-k") { Description = "Top-k (0 = off)" };
    public static readonly Option<float?> TopP = new("--top-p") { Description = "Top-p (1 = off)" };
    public static readonly Option<float?> MinP = new("--min-p") { Description = "Min-p (0 = off)" };
    public static readonly Option<float?> RepeatPenalty = new("--repeat-penalty") { Description = "Repeat penalty (1 = off)" };
    public static readonly Option<float?> FreqPenalty = new("--frequency-penalty") { Description = "Frequency penalty (0 = off)" };
    public static readonly Option<float?> PresencePenalty = new("--presence-penalty") { Description = "Presence penalty (0 = off; the model's default otherwise)" };
    public static readonly Option<int?> Seed = new("--seed", "-s") { Description = "RNG seed" };
    public static readonly Option<bool> NoThink = new("--no-think") { Description = "Disable thinking (empty think block; Qwen4: reasoning effort off)" };
    public static readonly Option<string?> ReasoningEffort = new("--reasoning-effort") { Description = "Qwen4 reasoning effort: xhigh, high (default), low or off (off = --no-think)" };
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
    public static readonly Option<DmlAttentionMode> DmlAttention = new("--dml-attention") { Description = "Prefill attention over long contexts through DirectML: auto (when VRAM is to spare), on or off; DLLM_DML_ATTENTION overrides", DefaultValueFactory = _ => DmlAttentionMode.Auto };
    public static readonly Option<PrefetchMode> Prefetch = new("--prefetch") { Description = "Read the next layer's predicted experts ahead into the arena: auto, on or off", DefaultValueFactory = _ => PrefetchMode.Auto };
    public static readonly Option<PrefillStreamMode> PrefillStream = new("--prefill-stream") { Description = "Prefill of a partial offload's CPU layers on the GPU, streaming their weights: auto (reserves VRAM for the largest quarter of a layer when it fits or pays for the GPU layers it costs; each batch streams when the cost model says it is faster), on (always reserve, stream every prefill batch) or off", DefaultValueFactory = _ => PrefillStreamMode.Auto };

    /// <summary>The device options of every command that loads a model.</summary>
    public static readonly Option[] Device = [Backend, GpuLayers, Adapter, Hog, Experts, ExpertSlots, Miss, PrefillMiss, RamBudget, Source, Prefetch, DmlAttention, PrefillStream];

    /// <summary>The options <c>dllm plan</c> takes besides the model, context and batch: every option
    /// <see cref="ToEngineOptions"/> reads, so the plan sees the values <c>run</c> would (the backend decides between
    /// the GPU and the CPU-only plan; prefill misses and prefetch do not change the plan).</summary>
    public static readonly Option[] Plan = [.. Device, Threads];

    /// <summary>The sampling options (and --no-think) of run, chat and serve.</summary>
    public static readonly Option[] Sampling = [Temp, TopK, TopP, MinP, RepeatPenalty, FreqPenalty, PresencePenalty, Seed, NoThink, ReasoningEffort];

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

    /// <summary>The placement options (GPU layers, experts, host tiers, device).</summary>
    public static PlacementOptions ToPlacement(ParseResult r) => new()
    {
        GpuLayers = r.GetValue(GpuLayers),
        AdapterIndex = r.GetValue(Adapter),
        VramHog = (long)(r.GetValue(Hog) * (1L << 30)),
        ExpertMode = ParseExperts(r.GetValue(Experts)),
        MaxExpertSlots = r.GetValue(ExpertSlots),
        DecodeMissPolicy = r.GetValue(Miss),
        PrefillMissPolicy = r.GetValue(PrefillMiss),
        RamBudget = ByteSize.Parse(r.GetValue(RamBudget)),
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
        Placement = ToPlacement(r),
    };

    /// <summary>The sampling flags over <paramref name="defaults"/> (unset flags keep the defaults).</summary>
    public static SamplingOptions ToSampling(ParseResult r, SamplingOptions defaults) => defaults with
    {
        Temperature = r.GetValue(Temp) ?? defaults.Temperature,
        TopK = r.GetValue(TopK) ?? defaults.TopK,
        TopP = r.GetValue(TopP) ?? defaults.TopP,
        MinP = r.GetValue(MinP) ?? defaults.MinP,
        RepeatPenalty = r.GetValue(RepeatPenalty) ?? defaults.RepeatPenalty,
        FrequencyPenalty = r.GetValue(FreqPenalty) ?? defaults.FrequencyPenalty,
        PresencePenalty = r.GetValue(PresencePenalty) ?? defaults.PresencePenalty,
        Seed = r.GetValue(Seed) ?? defaults.Seed,
    };

    /// <summary>The model architecture's sampling defaults for thinking on or off, under the sampling flags.</summary>
    public static SamplingOptions ChatSampling(ParseResult r, IModelArchitecture architecture, bool think) =>
        ToSampling(r, architecture.DefaultSampling(think));

    /// <summary>Whether any sampling flag differs from its default (serve: they then become the server defaults).</summary>
    public static bool HasCustomSampling(ParseResult r) =>
        r.GetValue(Temp) != null || r.GetValue(TopK) != null || r.GetValue(TopP) != null || r.GetValue(MinP) != null ||
        r.GetValue(Seed) != null || r.GetValue(RepeatPenalty) != null || r.GetValue(FreqPenalty) != null || r.GetValue(PresencePenalty) != null;

    /// <summary>Thinking and the Qwen4 reasoning effort of run, chat and serve: --reasoning-effort off turns thinking
    /// off; --no-think with another effort is a conflict (the template raises). The effort is null when not given.</summary>
    public static (bool Think, string? Effort) Thinking(ParseResult r)
    {
        string? effort = r.GetValue(ReasoningEffort)?.ToLowerInvariant();
        bool think = !r.GetValue(NoThink) && effort != "off";
        if (effort != null)
        {
            // Validates the effort and the combination as the Qwen4 template does.
            DirectLLM.Tokenizer.ChatTemplate.Qwen4Effort(think, effort);
        }
        return (think, effort);
    }
}
