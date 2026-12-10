using System.CommandLine;
using DirectLLM.Gpu;
using DirectLLM.Models;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Cli;

/// <summary>The command-line options shared by the commands, and the one mapping from them to
/// <see cref="EngineOptions"/> (run, serve, plan, dev parity) and <see cref="SamplingOverrides"/> (run, serve).
/// An option a command does not declare reads as default(T) (not its declared default).</summary>
internal static class CliOptions
{
    public static readonly Option<string> Model = new("--model", "-m")
    {
        Description = "A GGUF file (any shard of a split model), a catalog id or a downloaded repository (owner/repo[:QUANT]; dllm pull fetches them)",
        Required = true,
        CustomParser = r =>
        {
            string text = r.Tokens.Count > 0 ? r.Tokens[0].Value : "";
            (string path, string? error) = ModelResolver.Resolve(text, Catalog.Load(), new ModelLibrary());
            if (error is not null)
            {
                r.AddError(error);
            }
            return path;
        },
    };
    public static readonly Option<int> Threads = new("--threads", "-t") { Description = "CPU threads (default: physical cores)" };
    public static readonly Option<ContextSize> Ctx = new("--context", "-c")
    {
        Description = "Context per session: auto (the largest that costs no GPU layer and at most 10% of decode speed with the context half full, 4096..32768), max (the model's trained length) or a token count such as 8192 or 32K",
        DefaultValueFactory = _ => ContextSize.Auto,
        CustomParser = r =>
        {
            try
            {
                return ContextSize.Parse(r.Tokens.Count > 0 ? r.Tokens[0].Value : "auto");
            }
            catch (ArgumentException e)
            {
                r.AddError($"--context: {e.Message}");
                return ContextSize.Auto;
            }
        },
    };
    public static readonly Option<int?> MaxTokens = new("--max-tokens", "-n") { Description = "Most tokens to generate per reply (default: until the end of the turn or a full context)" };
    public static readonly Option<float?> Temperature = new("--temperature") { Description = "Temperature (0 = greedy; default: the model's)" };
    public static readonly Option<int?> TopK = new("--top-k") { Description = "Top-k (0 = off; default: the model's)" };
    public static readonly Option<float?> TopP = new("--top-p") { Description = "Top-p (1 = off; default: the model's)" };
    public static readonly Option<float?> PresencePenalty = new("--presence-penalty") { Description = "Presence penalty (0 = off; default: the model's)" };
    public static readonly Option<int?> Seed = new("--seed") { Description = "RNG seed (default: random)" };
    public static readonly Option<string?> ReasoningEffort = new("--reasoning-effort") { Description = "Thinking: off, low, high or xhigh (default: the model's; levels are Qwen4's, other models only think or not)" };
    public static readonly Option<string> Device = new("--device") { Description = "Where to run: auto, cpu, gpu, or gpu:N for DXGI adapter N", DefaultValueFactory = _ => "auto" };
    public static readonly Option<string?> VramLimit = new("--vram-limit") { Description = "VRAM to use at most, e.g. 6G (default: what is free)" };
    public static readonly Option<string?> RamLimit = new("--ram-limit") { Description = "RAM to count on for weights read on the host, e.g. 16G (default: what is free)" };

    public static readonly Option<string[]> Debug = new("--debug")
    {
        Description = "Force a mechanism the planner chooses: key=value, repeatable (dllm dev keys lists the keys; DLLM_DEBUG=key=value,... sets them too, the flag wins)",
        Arity = ArgumentArity.OneOrMore,
    };

    public static readonly Option<SpeculativeMode> Speculative = new("--speculative") { Description = "Draft tokens with the model's multi-token-prediction layer and verify them in one pass: auto (for the families that have one, speculating while it measures faster than plain decoding), on or off", DefaultValueFactory = _ => SpeculativeMode.Auto };
    public static readonly Option<int> SpeculativeDepth = new("--speculative-depth") { Description = $"Drafts per decode step, 1 to {SpeculativeOptions.MaxDepth} (0 = the model's default)" };

    public static readonly Option<string?> Mmproj = new("--mmproj") { Description = "Vision encoder (mmproj GGUF) for image input; default: the one mmproj*.gguf next to the model that fits it, 'none' for no images" };
    public static readonly Option<int?> ImageMinTokens = new("--image-min-tokens") { Description = $"Fewest tokens an image takes; smaller images are scaled up (default: {new Vision.ImageTokenLimits().MinTokens})" };
    public static readonly Option<int?> ImageMaxTokens = new("--image-max-tokens") { Description = $"Most tokens an image takes; larger images are scaled down (default: {new Vision.ImageTokenLimits().MaxTokens})" };

    /// <summary>The load options of every command that loads a model (besides the model, context and threads).</summary>
    public static readonly Option[] Load = [Device, VramLimit, RamLimit, Speculative, SpeculativeDepth, Mmproj, ImageMinTokens, ImageMaxTokens, Debug];

    /// <summary>The options <c>dllm plan</c> takes besides the model and context: every option
    /// <see cref="ToEngineOptions"/> reads, so the plan sees the values <c>run</c> would (the backend decides between
    /// the GPU and the CPU-only plan).</summary>
    public static readonly Option[] Plan = [.. Load, Threads];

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
        Device.Validators.Add(r =>
        {
            try
            {
                ParseDevice(r.GetValueOrDefault<string>());
            }
            catch (ArgumentException e)
            {
                r.AddError(e.Message);
            }
        });
        foreach (Option<string?> limit in new[] { VramLimit, RamLimit })
        {
            limit.Validators.Add(r =>
            {
                try
                {
                    if (ByteSize.Parse(r.GetValueOrDefault<string?>()) <= 0 && r.GetValueOrDefault<string?>() is not null)
                    {
                        r.AddError($"{limit.Name} must be more than 0");
                    }
                }
                catch (ArgumentException e)
                {
                    r.AddError($"{limit.Name}: {e.Message}");
                }
            });
        }
        Debug.Validators.Add(r =>
        {
            try
            {
                Tuning(r.GetValueOrDefault<string[]>() ?? []);
            }
            catch (ArgumentException e)
            {
                r.AddError(e.Message);
            }
        });
        foreach (Option<int?> o in new[] { ImageMinTokens, ImageMaxTokens })
        {
            o.Validators.Add(r =>
            {
                if (r.GetValueOrDefault<int?>() is < 1)
                {
                    r.AddError($"{o.Name} must be at least 1");
                }
            });
        }
        MaxTokens.Validators.Add(r =>
        {
            if (r.GetValueOrDefault<int?>() is < 1)
            {
                r.AddError("--max-tokens must be at least 1");
            }
        });
    }

    public static Command WithLoadOptions(Command cmd) => With(cmd, Load);

    public static Command With(Command cmd, IEnumerable<Option> options)
    {
        foreach (Option o in options)
        {
            cmd.Options.Add(o);
        }
        return cmd;
    }

    /// <summary>--device: auto, cpu, gpu (the first hardware adapter) or gpu:N (DXGI adapter N).</summary>
    public static (ComputeDevice Device, int? Adapter) ParseDevice(string? s)
    {
        string v = (s ?? "auto").Trim().ToLowerInvariant();
        switch (v)
        {
            case "auto":
                return (ComputeDevice.Auto, null);
            case "cpu":
                return (ComputeDevice.Cpu, null);
            case "gpu":
                return (ComputeDevice.Gpu, null);
        }
        if (v.StartsWith("gpu:", StringComparison.Ordinal) && int.TryParse(v[4..], out int n) && n >= 0)
        {
            return (ComputeDevice.Gpu, n);
        }
        throw new ArgumentException($"--device: expected auto, cpu, gpu or gpu:N, got '{s}'");
    }

    /// <summary>A size option: null when not given.</summary>
    private static long? Size(ParseResult r, Option<string?> option) =>
        r.GetValue(option) is string s ? ByteSize.Parse(s) : null;

    /// <summary>The debug keys of <c>DLLM_DEBUG</c>, then <paramref name="flags"/> (the flags win).</summary>
    public static TuningOptions Tuning(IEnumerable<string> flags) =>
        DebugKeys.Apply(flags.SelectMany(DebugKeys.Split), DebugKeys.Apply(DebugKeys.Split(Environment.GetEnvironmentVariable("DLLM_DEBUG"))));

    /// <summary>The mechanism overrides: <c>DLLM_DEBUG</c> and <c>--debug</c>.</summary>
    public static TuningOptions ToTuning(ParseResult r) => Tuning(r.GetValue(Debug) ?? []);

    /// <summary>The engine options of a command; <paramref name="contextSize"/> overrides --context (parity sizes the
    /// context from the reference file).</summary>
    public static EngineOptions ToEngineOptions(ParseResult r, ContextSize? contextSize = null) => new()
    {
        Context = contextSize ?? r.GetValue(Ctx),
        Threads = r.GetValue(Threads),
        Device = ParseDevice(r.GetValue(Device)).Device,
        AdapterIndex = ParseDevice(r.GetValue(Device)).Adapter,
        VramLimit = Size(r, VramLimit),
        RamLimit = Size(r, RamLimit),
        Tuning = ToTuning(r),
        Speculative = new SpeculativeOptions { Mode = r.GetValue(Speculative), Depth = r.GetValue(SpeculativeDepth) },
        Mmproj = r.GetValue(Mmproj),
        ImageTokens = ImageTokens(r),
    };

    /// <summary>--image-min-tokens and --image-max-tokens over the defaults (a minimum above the default maximum
    /// raises the maximum with it).</summary>
    public static Vision.ImageTokenLimits ImageTokens(ParseResult r)
    {
        var limits = new Vision.ImageTokenLimits();
        int min = r.GetValue(ImageMinTokens) ?? limits.MinTokens;
        int max = r.GetValue(ImageMaxTokens) ?? Math.Max(limits.MaxTokens, min);
        return new Vision.ImageTokenLimits { MinTokens = Math.Min(min, max), MaxTokens = max };
    }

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
