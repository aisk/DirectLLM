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
    public static readonly Option<int?> MaxTokens = new("--max-tokens", "-n") { Description = "Most tokens to generate per reply (default: until the end of the turn or a full context)" };
    public static readonly Option<float?> Temperature = new("--temperature") { Description = "Temperature (0 = greedy; default: the model's)" };
    public static readonly Option<int?> TopK = new("--top-k") { Description = "Top-k (0 = off; default: the model's)" };
    public static readonly Option<float?> TopP = new("--top-p") { Description = "Top-p (1 = off; default: the model's)" };
    public static readonly Option<float?> PresencePenalty = new("--presence-penalty") { Description = "Presence penalty (0 = off; default: the model's)" };
    public static readonly Option<int?> Seed = new("--seed") { Description = "RNG seed (default: random)" };
    public static readonly Option<string?> ReasoningEffort = new("--reasoning-effort") { Description = "Thinking: off, low, high or xhigh (default: the model's; levels are Qwen4's, other models only think or not)" };
    public static readonly Option<ComputeBackend> Backend = new("--backend") { Description = "auto, cpu or gpu", DefaultValueFactory = _ => ComputeBackend.Auto };
    public static readonly Option<int> Adapter = new("--adapter") { Description = "DXGI adapter index (-1 = first hardware GPU)", DefaultValueFactory = _ => -1 };

    public static readonly Option<string[]> Debug = new("--debug")
    {
        Description = "Force a mechanism the planner chooses: key=value, repeatable (dllm dev keys lists the keys; DLLM_DEBUG=key=value,... sets them too, the flag wins)",
        Arity = ArgumentArity.OneOrMore,
    };

    public static readonly Option<SpeculativeMode> Speculative = new("--speculative") { Description = "Draft tokens with the model's multi-token-prediction layer and verify them in one pass: auto (on where it is faster), on or off", DefaultValueFactory = _ => SpeculativeMode.Auto };
    public static readonly Option<int> SpeculativeDepth = new("--speculative-depth") { Description = $"Drafts per decode step, 1 to {SpeculativeOptions.MaxDepth} (0 = the model's default)" };

    /// <summary>The device options of every command that loads a model.</summary>
    public static readonly Option[] Device = [Backend, Adapter, Speculative, SpeculativeDepth, Debug];

    /// <summary>The options <c>dllm plan</c> takes besides the model and context: every option
    /// <see cref="ToEngineOptions"/> reads, so the plan sees the values <c>run</c> would (the backend decides between
    /// the GPU and the CPU-only plan).</summary>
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

    /// <summary>The debug keys of <c>DLLM_DEBUG</c>, then <paramref name="flags"/> (the flags win).</summary>
    public static TuningOptions Tuning(IEnumerable<string> flags) =>
        DebugKeys.Apply(flags, DebugKeys.Apply(DebugKeys.Split(Environment.GetEnvironmentVariable("DLLM_DEBUG"))));

    /// <summary>The mechanism overrides: <c>DLLM_DEBUG</c> and <c>--debug</c>.</summary>
    public static TuningOptions ToTuning(ParseResult r) => Tuning(r.GetValue(Debug) ?? []);

    /// <summary>The engine options of a command; <paramref name="contextSize"/> overrides --ctx (parity sizes the
    /// context from the reference file).</summary>
    public static EngineOptions ToEngineOptions(ParseResult r, int? contextSize = null) => new()
    {
        ContextSize = contextSize ?? r.GetValue(Ctx),
        Threads = r.GetValue(Threads),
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
