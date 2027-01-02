using DirectLLM.Model;
using DirectLLM.Models;
using DirectLLM.Runtime;
using ContextSize_ = DirectLLM.Runtime.ContextSize;

namespace DirectLLM.Hosting;

/// <summary>The facts of <c>dllm plan</c> as data: the model, the hardware and the placement plan, read from one
/// <see cref="PlanReport"/>. <c>dllm plan</c> prints <see cref="Lines"/>; the app's plan dialog builds its
/// rows from the values in its own language. Both come from here so they cannot drift (docs/design-app.md, "Model menu
/// and plan dialog").</summary>
public sealed record PlanSummary
{
    /// <summary>The file name without its extension (the model id).</summary>
    public required string ModelId { get; init; }

    /// <summary>The model's own name, architecture and file size, and its experts (0 without).</summary>
    public string ModelName { get; init; } = "";
    public string Architecture { get; init; } = "";
    public ulong FileBytes { get; init; }
    public int ExpertCount { get; init; }
    public int ExpertUsedCount { get; init; }

    /// <summary>"Qwen3 0.6B (qwen3), 28 layers, file 0.60 GiB" and the MoE expert counts.</summary>
    public required string ModelLine { get; init; }

    /// <summary>Attention, FFN, experts, embeddings and head bytes.</summary>
    public required string InventoryLine { get; init; }

    /// <summary>The adapter with its VRAM budget, and RAM.</summary>
    public required string HardwareLine { get; init; }

    /// <summary>What the adapter reports about itself (class, shader model, lanes, UMA, DirectML); null without a GPU.</summary>
    public string? GpuCapsLine { get; init; }

    /// <summary>The kernel paths of a GPU plan, one line per selector: the choice and where it came from (measured,
    /// prior, forced, only candidate); empty without a GPU.</summary>
    public IReadOnlyList<string> KernelLines { get; init; } = [];

    /// <summary>The KV cache's type ("f16" or "q8"), its bytes at the plan's context, and what those would be as
    /// fp16. <see cref="KvBytesPerToken"/>: what a token adds once the sliding windows are full
    /// (<see cref="KvWindowed"/>), index keys included.</summary>
    public string KvName { get; init; } = "f16";
    public long KvBytesPerToken { get; init; }
    public bool KvWindowed { get; init; }
    public ulong KvBytes { get; init; }
    public ulong KvF16Bytes { get; init; }

    /// <summary>Why the KV cache is fp16 although q8 was asked for; else null.</summary>
    public string? KvRefusal { get; init; }

    /// <summary>"q8 (int8 rows, a scale per head, rotated): 33 KiB a token, 1.03 GiB at 32768 (f16: 2.00 GiB)".</summary>
    public string KvLine =>
        (KvName == "q8" ? "q8 (int8 rows, a scale per head, rotated)" : KvRefusal is { } why ? $"f16 ({why})" : "f16") +
        $": {KvBytesPerToken / 1024.0:0.#} KiB a token{(KvWindowed ? " once the sliding windows are full" : "")}, {Format.GiB(KvBytes, 2)} at {ContextSize}" +
        (KvName == "q8" ? $" (f16: {Format.GiB(KvF16Bytes, 2)})" : "");

    /// <summary>The adapter's name; null when the plan runs on the CPU alone.</summary>
    public string? Adapter { get; init; }

    /// <summary>The layers on the GPU, and all of them.</summary>
    public int GpuLayers { get; init; }
    public int LayerCount { get; init; }

    /// <summary>Where the experts are; null for a dense model.</summary>
    internal ExpertPlacement? Experts { get; init; }

    /// <summary>The VRAM the plan takes and what it could use, and the RAM it takes and what is free, in bytes.</summary>
    public ulong VramBytes { get; init; }
    public ulong VramUsableBytes { get; init; }
    public ulong RamBytes { get; init; }
    public ulong RamFreeBytes { get; init; }

    public required int ContextSize { get; init; }

    /// <summary>The decode estimates, tok/s: the plan's choice, and the CPU alone.</summary>
    public required double EstimatedTokensPerSecond { get; init; }
    public required double EstimatedCpuTokensPerSecond { get; init; }

    /// <summary>The estimate of the chosen side with speculative decoding (<see cref="PlacementPlan.Speculation"/>);
    /// 0 when it decodes plainly.</summary>
    public double EstimatedSpeculativeTokensPerSecond { get; init; }

    /// <summary>The model is loaded without its draft head, which does not belong beside it on the GPU
    /// (<see cref="PlacementPlan.NoMtp"/>); <see cref="PlanText"/> has the reason.</summary>
    public bool NoDraftHead { get; init; }

    /// <summary>The cost model was measured on this machine (else the estimate is rough).</summary>
    public required bool Calibrated { get; init; }

    /// <summary>The cost model is calibrated, but not the SSD holding the model.</summary>
    public bool SsdUncalibrated { get; init; }

    public FitKind Fit { get; init; }

    /// <summary>The file is larger than free RAM: cold parts are read from the SSD on demand.</summary>
    public bool LargerThanFreeRam { get; init; }

    /// <summary>The planner's notes (memory pressure, context caps and the like).</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];

    /// <summary>The full plan text (<see cref="PlacementPlan.Describe"/>, with <see cref="AgentLines"/> after its
    /// context line).</summary>
    public required string PlanText { get; init; }

    /// <summary>The goal the context was chosen by: "auto", "auto:agents", "auto:64K", "max" or null when a count was given.</summary>
    public string? Goal { get; init; }

    /// <summary>What agents are told at this context (<see cref="AgentWindow.For"/>).</summary>
    public AgentWindow Window => AgentWindow.For(Math.Max(1, ContextSize));

    /// <summary>How well the plan serves code agents (<c>auto:N</c> plans; null otherwise).</summary>
    internal AgentFit? AgentFit { get; init; }

    /// <summary>What an <c>auto:N</c> plan paid from the first token.</summary>
    internal AgentCost? AgentCost { get; init; }

    /// <summary>The decode estimates of the plan's side with the context empty and full, tok/s.</summary>
    public double EmptyTokensPerSecond { get; init; }
    public double FullTokensPerSecond { get; init; }

    /// <summary>The prefill estimate of a cold first request (20,000 tokens from 0), tok/s.</summary>
    public double ColdPrefillTokensPerSecond { get; init; }

    /// <summary>The cold first request (20,000 tokens from 0) and a steady turn (2,000 in, 400 out), seconds.</summary>
    public double ColdTurnSeconds { get; init; }
    public double SteadyTurnSeconds { get; init; }

    /// <summary>The speed warnings of an agent plan (<see cref="PlacementPlan.AgentSpeedWarnings"/>).</summary>
    public IReadOnlyList<string> AgentWarnings { get; init; } = [];

    /// <summary>Which of the warnings <see cref="AgentWarnings"/> has.</summary>
    public bool SlowAgentDecode { get; init; }
    public bool SlowAgentPrefill { get; init; }

    /// <summary>For a plain-auto plan under the agent minimum: the context <c>auto:agents</c> would give and its decode
    /// estimate with the context half full; null otherwise.</summary>
    public (int Context, double TokensPerSecond)? AgentAlternative { get; init; }

    /// <summary>Models that serve agents on this PC, for an agent plan that is <c>Slow</c>, <c>Short</c> or
    /// <c>Unfit</c>: "Qwen3.5-9B Q4_K_M (est. 51 tok/s full)".</summary>
    public IReadOnlyList<string> AgentModels { get; init; } = [];

    /// <summary>The agent lines of <c>dllm plan</c> (docs/design.md, "Agent turns, speed lines and fit").</summary>
    public IReadOnlyList<string> AgentLines
    {
        get
        {
            var lines = new List<string>();
            string speeds = $"decode {Recommender.Speed(EmptyTokensPerSecond)} tok/s empty, {Recommender.Speed(FullTokensPerSecond)} full";
            string turn = ColdPrefillTokensPerSecond > 0
                ? $"; prefill est. {Recommender.Speed(ColdPrefillTokensPerSecond)} tok/s: a {AgentTurn.ColdPromptTokens / 1000}K first request about {Seconds(ColdTurnSeconds)}, " +
                  $"a turn ({AgentTurn.SteadyPromptTokens / 1000}K in, {AgentTurn.SteadyDecodeTokens} out) about {Seconds(SteadyTurnSeconds)}"
                : "";
            string window = $"window {Window.Advertised}, output {Window.Output}";
            string models = AgentModels.Count > 0 ? $" Models that give agents more here: {string.Join("; ", AgentModels)}" : "";
            switch (AgentFit)
            {
                case Runtime.AgentFit.Short:
                    lines.Add($"  For agents: short. {ShortText(ContextSize)}{models}");
                    break;
                case Runtime.AgentFit.Unfit:
                    lines.Add($"  For agents: this model cannot serve code agents on this PC ({ContextSize} tokens).{models}");
                    break;
                case { } fit:
                    lines.Add($"  For agents: {window}; {speeds}{turn}");
                    if (AgentCost is { } paid)
                    {
                        lines.Add($"  Gave up: {paid}");
                    }
                    if (AgentWarnings.Count > 0)
                    {
                        lines.Add($"  Slow for agents: {string.Join("; ", AgentWarnings)}");
                    }
                    if (fit == Runtime.AgentFit.Slow && models.Length > 0)
                    {
                        lines.Add($" {models}");
                    }
                    break;
                default:
                    if (AgentAlternative is { } alt)
                    {
                        lines.Add($"  For agents: --context {ContextSize_.AgentsText} would give {alt.Context} tokens " +
                                  $"(est. {Recommender.Speed(alt.TokensPerSecond)} tok/s half full)");
                    }
                    else if (Goal is null && AgentWarnings.Count > 0)
                    {
                        lines.Add($"  Slow for agents: {string.Join("; ", AgentWarnings)}");
                    }
                    break;
            }
            return lines;
        }
    }

    /// <summary>The sentence of a <c>Short</c> agent plan: which agents' first requests fit the window.</summary>
    public static string ShortText(int context)
    {
        AgentWindow w = AgentWindow.For(context);
        (string Name, int Tokens)[] agents = [("Claude Code", 20_500), ("Crush", 17_200), ("Codex", 9_100), ("opencode", 6_800)];
        string[] fit = agents.Where(a => a.Tokens < w.Input).Select(a => a.Name).ToArray();
        (string Name, int Tokens)[] over = agents.Where(a => a.Tokens >= w.Input).ToArray();
        string fits = fit.Length == 0 ? "No agent's own prompt fits" : $"{string.Join(" and ", fit)} fit";
        return over.Length == 0 ? $"This model gives agents {context / 1024}K on this PC. {fits}."
            : $"This model gives agents {context / 1024}K on this PC. {fits}; {over[0].Name}'s own prompt is {over[0].Tokens / 1000.0:0.#}K.";
    }

    private static string Seconds(double s) => s >= 120 ? $"{s / 60:F0} min" : $"{s:F0} s";

    /// <summary>The summary of <paramref name="report"/>. <paramref name="goal"/>: the context goal the plan was made
    /// with (<see cref="ContextSize.ToString"/>). <paramref name="agent"/>: for a plain-auto plan, the plan the agent
    /// goal (<c>auto:agents</c>) would make, named when it gives more than plain auto under the agent minimum.
    /// <paramref name="kvType"/>: the KV type that was asked for.</summary>
    internal static PlanSummary From(PlanReport report, string path, string? goal = null, PlanReport? agent = null,
        KvType kvType = KvType.F16)
    {
        goal ??= GoalOf(report);
        PlacementPlan plan = report.Plan, shown = plan.Shown; // choices read the plan, figures are the shown ones
        ModelInventory inventory = report.Inventory;
        ModelConfig c = inventory.Config;
        HardwareInfo hw = report.Hardware;
        static string G(ulong b) => Format.GiB(b, 2);
        ulong attn = inventory.AttentionBytes.Aggregate(0UL, (a, b) => a + b);
        ulong ffn = inventory.FfnBytes.Aggregate(0UL, (a, b) => a + b);
        ulong moe = inventory.MoeSharedBytes.Aggregate(0UL, (a, b) => a + b);
        bool gpu = plan.AutoUsesGpu;
        // Every layer but the recurrent ones has KV rows; a sliding window keeps the last ones.
        ulong kvBytes = inventory.SessionBytes(c.LayerCount, plan.ContextSize, 1);
        int[] kvLayers = [.. Enumerable.Range(0, c.LayerCount).Where(l => c.Linear?.IsRecurrent(l) != true)];
        long kvRows = kvLayers.Sum(l => (long)KvWindow.RowsFor(plan.ContextSize, c.WindowOf(l), inventory.WindowReserve));
        bool warn = plan.AgentFit is not null || goal is null;
        return new PlanSummary
        {
            ModelId = Gguf.GgufFile.ModelName(path),
            ModelName = c.Name,
            Architecture = c.Architecture,
            FileBytes = inventory.FileBytes,
            ExpertCount = c.IsMoe ? c.ExpertCount : 0,
            ExpertUsedCount = c.IsMoe ? c.ExpertUsedCount : 0,
            ModelLine = $"{c.Name} ({c.Architecture}), {c.LayerCount} layers" +
                        (c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "") + $", file {G(inventory.FileBytes)}",
            InventoryLine = $"attention {G(attn)}, dense ffn {G(ffn)}, router+norms {G(moe)}, experts {G(inventory.TotalExpertBytes)}" +
                            (c.IsMoe ? $" ({inventory.ExpertBytes.Max() / 1024} KiB each)" : "") +
                            $", embeddings {G(inventory.EmbeddingBytes)}, head {G(inventory.HeadTensorBytes)}",
            HardwareLine = hw.GpuAvailable ? $"{hw.Adapter}, {hw.DescribeVram()}; {hw.DescribeRam()}" : $"no GPU, {hw.DescribeRam()}",
            GpuCapsLine = hw.Caps?.Describe(),
            KernelLines = hw.Kernels.Lines().ToArray(),
            KvName = c.Kv.Name,
            // Far past every window, over a whole number of index pools.
            KvBytesPerToken = (long)(inventory.SessionBytes(c.LayerCount, (1 << 20) + 1024, 1) - inventory.SessionBytes(c.LayerCount, 1 << 20, 1)) / 1024,
            KvWindowed = kvLayers.Any(l => c.WindowOf(l) > 0),
            KvBytes = kvBytes,
            KvF16Bytes = kvBytes + (ulong)(kvRows * (c.KvDim * 2L * sizeof(ushort) - c.KvRowBytes)),
            KvRefusal = KvFormats.Refusal(kvType, c.HeadDim),
            Adapter = gpu ? hw.Adapter : null,
            GpuLayers = gpu ? plan.GpuLayers : 0,
            LayerCount = plan.LayerCount,
            Experts = plan.IsMoe ? plan.Experts : null,
            VramBytes = gpu ? plan.TotalBytes : 0,
            VramUsableBytes = gpu ? plan.AvailableBytes : 0,
            RamBytes = plan.RamBytes,
            RamFreeBytes = hw.RamAvailable,
            ContextSize = plan.ContextSize,
            EstimatedTokensPerSecond = gpu ? shown.EstimatedTokensPerSecond : shown.EstimatedCpuTokensPerSecond,
            EstimatedCpuTokensPerSecond = shown.EstimatedCpuTokensPerSecond,
            // The speculative estimate is of the plan's side: none when a GPU plan loses to the CPU.
            EstimatedSpeculativeTokensPerSecond = gpu || plan.GpuLayers == 0 ? shown.Speculation?.TokensPerSecond ?? 0 : 0,
            NoDraftHead = gpu && plan.NoMtp,
            Calibrated = hw.Cost.Calibrated,
            SsdUncalibrated = hw.Cost.Calibrated && !hw.Cost.SsdCalibrated,
            Fit = Recommender.FitOf(plan),
            LargerThanFreeRam = inventory.FileBytes > hw.RamAvailable,
            Notes = plan.Notes,
            PlanText = plan.Describe(),
            Goal = goal,
            AgentFit = plan.AgentFit,
            AgentCost = plan.AgentCost,
            EmptyTokensPerSecond = gpu || plan.GpuLayers == 0 ? shown.EstimatedEmptyTokensPerSecond : shown.EstimatedCpuTokensPerSecond,
            FullTokensPerSecond = gpu || plan.GpuLayers == 0 ? shown.EstimatedFullTokensPerSecond : shown.EstimatedCpuTokensPerSecond,
            ColdPrefillTokensPerSecond = shown.EstimatedColdPrefillTokensPerSecond,
            ColdTurnSeconds = shown.ColdTurnSeconds,
            SteadyTurnSeconds = shown.SteadyTurnSeconds,
            AgentWarnings = warn ? shown.AgentWarningsOf(plan) : [],
            SlowAgentDecode = warn && plan.SlowAgentDecode,
            SlowAgentPrefill = warn && plan.SlowAgentPrefill,
            AgentAlternative = plan.AgentFit is null && goal == "auto" && plan.ContextSize < ContextSize_.AgentMinimum &&
                               agent?.Plan is { } a && a.ContextSize > plan.ContextSize
                ? (a.ContextSize, a.Shown.EstimatedTokensPerSecond)
                : null,
        };
    }

    /// <summary>The goal of a plan whose options are not at hand: "auto:agents" or "auto:N" for an agent
    /// plan, else null.</summary>
    private static string? GoalOf(PlanReport report) =>
        report.Plan.AgentsGoal ? ContextSize_.AgentsText : report.Plan.AgentTarget is { } t ? ContextSize_.AutoTarget(t).ToString() : null;

    /// <summary>Plans <paramref name="path"/> with <paramref name="options"/> and, for plain auto under the agent
    /// minimum, the agent goal beside it (<see cref="AgentAlternative"/>).</summary>
    public static PlanSummary Plan(string path, EngineOptions options)
    {
        PlanReport report = Engine.Plan(path, options);
        PlanReport? agent = null;
        if (options.Context.IsPlainAuto && report.Plan.ContextSize < ContextSize_.AgentMinimum)
        {
            try
            {
                agent = Engine.Plan(path, options with { Context = ContextSize_.Agents });
                _ = agent.Plan;
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                agent = null;
            }
        }
        string? goal = options.Context.IsAuto || options.Context.IsMax ? options.Context.ToString() : null;
        return From(report, path, goal, agent, options.KvType);
    }

    /// <summary>The plan text with the agent lines after its context line.</summary>
    public string Text
    {
        get
        {
            IReadOnlyList<string> agent = AgentLines;
            if (agent.Count == 0)
            {
                return PlanText;
            }
            var lines = PlanText.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n').ToList();
            int at = lines.FindIndex(l => l.StartsWith("Context:", StringComparison.Ordinal));
            int after = at + 1;
            while (after < lines.Count && lines[after].StartsWith("  ", StringComparison.Ordinal))
            {
                after++;
            }
            lines.InsertRange(at < 0 ? lines.Count : after, agent);
            return string.Join(Environment.NewLine, lines);
        }
    }

    /// <summary>What <c>dllm plan</c> prints: the model, inventory and hardware lines, the calibration notes
    /// (<paramref name="calibrateCommand"/> is the command that would calibrate) and the plan.</summary>
    public IEnumerable<string> Lines(string calibrateCommand)
    {
        yield return "Model: " + ModelLine;
        yield return "Inventory: " + InventoryLine;
        yield return "Hardware: " + HardwareLine;
        if (GpuCapsLine is not null)
        {
            yield return "GPU features: " + GpuCapsLine;
        }
        if (KernelLines.Count > 0)
        {
            yield return "Kernel paths:";
            foreach (string line in KernelLines)
            {
                yield return line;
            }
        }
        yield return "KV cache: " + KvLine;
        if (!Calibrated)
        {
            yield return $"Note: the cost model is not calibrated for this machine (fitted defaults); run `{calibrateCommand}`";
        }
        else if (SsdUncalibrated)
        {
            yield return $"Note: the SSD holding the model is not calibrated (default rates); run `{calibrateCommand}`";
        }
        if (LargerThanFreeRam)
        {
            yield return "Note: the file is larger than free RAM: cold parts are read from the SSD on demand";
        }
        yield return Text;
    }
}
