using System.Globalization;

namespace DirectLLM.Runtime;

/// <summary>The context a load asks for: <see cref="Auto"/> (the planner picks), <see cref="AutoTarget"/> (the planner
/// picks, aiming at a context for code agents), <see cref="Max"/> (the model's trained length) or a token count (a
/// requirement the plan must hold). An <c>int</c> converts to a token count.</summary>
public readonly record struct ContextSize
{
    private readonly int _tokens; // 0 = auto, -1 = max, > 0 = tokens
    private readonly int _target; // with auto: the agent target, 0 = plain auto, -1 = the default goal for agents

    private ContextSize(int tokens, int target = 0)
    {
        _tokens = tokens;
        _target = target;
    }

    /// <summary>The largest context, from <see cref="AutoFloor"/> up to the model's trained length and at most
    /// <see cref="AutoCeiling"/>, whose plan keeps the GPU layers, the output head and the expert mode of the plan
    /// at <see cref="AutoFloor"/> (DirectML attention takes only spare VRAM and gives way) and whose estimated time per decoded token with the context full is
    /// within <see cref="AutoFullLimit"/> of the one at <see cref="AutoFloor"/>. The estimate holds what the
    /// architecture's attention reads per cached key and the expert slots the larger KV cache takes, so dense models
    /// stop early and models with little KV per token (hybrid, sparse attention) grow toward their trained length
    /// (docs/design.md, Context). With the prefill batch also left to the plan, a short turn on the context's plan at
    /// its batch must be within the same limit of the turn at <see cref="AutoFloor"/>
    /// (<see cref="PlacementSolver.ChooseContextAndBatch"/>).</summary>
    public static ContextSize Auto => default;

    /// <summary>The planner picks, aiming at <paramref name="tokens"/> for code agents (<c>auto:N</c>;
    /// docs/design.md, "The agent context goal"): every cost paid only as the context fills is taken up to the target
    /// (the decode speed of a full context, expert slots), costs paid from the first token (GPU layers, the output
    /// head, the expert mode) only to reach <see cref="AgentMinimum"/>, and none below the speed floors
    /// (<see cref="AgentDecodeRefuse"/>, <see cref="AgentPrefillRefuse"/>). Never less than <see cref="Auto"/>
    /// picks, except for <see cref="AgentReadSeconds"/>.</summary>
    internal static ContextSize AutoTarget(int tokens) => tokens >= AutoFloor
        ? new(0, tokens)
        : throw new ArgumentOutOfRangeException(nameof(tokens), tokens, $"an auto target needs at least {AutoFloor} tokens");

    /// <summary>The default goal for code agents (<c>auto:agents</c>), of <c>dllm serve</c> and of the app's Automatic
    /// choice with the server on. With conversations first (<see cref="EngineOptions.KvFirst"/>) it aims at
    /// <see cref="AgentCeiling"/>, and past <see cref="AgentTarget"/> takes only what is read again from nothing within
    /// <see cref="AgentReadSeconds"/>; otherwise it aims at
    /// <see cref="AgentTarget"/>. <see cref="IsAuto"/> is true and <see cref="Target"/> null, since what it aims at depends on
    /// that option.</summary>
    public static ContextSize Agents => new(0, -1);

    /// <summary>The model's trained context length.</summary>
    public static ContextSize Max => new(-1);

    /// <summary>Exactly <paramref name="tokens"/> tokens (clamped to the model's trained length, with a warning).</summary>
    public static ContextSize Tokens(int tokens) =>
        tokens > 0 ? new(tokens) : throw new ArgumentOutOfRangeException(nameof(tokens), tokens, "a context needs at least 1 token");

    public static implicit operator ContextSize(int tokens) => Tokens(tokens);

    /// <summary>Smallest context <see cref="Auto"/> picks (unless the model is trained for less).</summary>
    internal const int AutoFloor = 4096;

    /// <summary>Largest context <see cref="Auto"/> picks, and <see cref="AutoTarget"/> without conversations first;
    /// <see cref="Max"/> or a token count go beyond it.</summary>
    internal const int AutoCeiling = 131072;

    /// <summary>Largest context <see cref="AutoTarget"/> and <see cref="Agents"/> pick with conversations first
    /// (<see cref="EngineOptions.KvFirst"/>): the longest one the decode estimate and the needle test were checked at,
    /// on Qwen4-35B-A3B and Qwen3.5-35B-A3B.</summary>
    internal const int AgentCeiling = 262144;

    /// <summary>The longest <see cref="Agents"/> lets a full context past <see cref="AgentTarget"/> take to be read
    /// from nothing, by the plan's prefill estimate: what a lost KV cache costs.</summary>
    internal const double AgentReadSeconds = 600;

    /// <summary>Share of the estimated decode speed at <see cref="AutoFloor"/> that <see cref="Auto"/>'s context may
    /// always fall to with the cache full: a quarter slower than a short chat, about an eighth on average over a
    /// conversation that fills it.</summary>
    internal const double AutoFullDecodeShare = 0.75;

    /// <summary>Seconds a full context may add to a decoded token where <see cref="AutoFullDecodeShare"/> allows less,
    /// which is above 44 tok/s: too little to notice at such a speed, since the full context still decodes at 33 tok/s or
    /// more. Unlike a share of the token's time it does not shrink when a better estimate takes a constant off every
    /// token.</summary>
    internal const double AutoFullExtraSeconds = 0.0075;

    /// <summary>The longest time <see cref="Auto"/> accepts for <paramref name="tokens"/> decoded tokens (and what is
    /// timed with them) that take <paramref name="floorSeconds"/> at <see cref="AutoFloor"/>.</summary>
    internal static double AutoFullLimit(double floorSeconds, int tokens = 1) =>
        Math.Max(floorSeconds / AutoFullDecodeShare, floorSeconds + tokens * AutoFullExtraSeconds);


    /// <summary>The goal of <see cref="Agents"/> without conversations first, and what it takes with them whatever
    /// reading it again costs: 64K for code agents.</summary>
    internal const int AgentTarget = 65536;

    /// <summary>The context <see cref="AutoTarget"/> takes costs paid from the first token to reach (or the target
    /// when smaller): Codex and opencode fit with room; Claude Code's own first request is 20.5K.</summary>
    internal const int AgentMinimum = 32768;

    /// <summary>Below this an agent plan is unfit: no agent's first request fits with room for work.</summary>
    internal const int AgentShortFloor = 16384;

    /// <summary>Share of the empty-context decode estimate of the plan at <see cref="AutoFloor"/> a context of
    /// <see cref="AutoTarget"/> must keep without paying up front (catches scratch and reservations that grow with
    /// the context).</summary>
    internal const double AgentEmptyShare = 0.95;

    /// <summary>Counted decode tok/s with the context full under which an agent plan warns (and stage A of
    /// <see cref="AutoTarget"/> stops).</summary>
    internal const double AgentDecodeWarn = 10;

    /// <summary>Counted decode tok/s with the context full under which <see cref="AutoTarget"/> refuses a plan.</summary>
    internal const double AgentDecodeRefuse = 5;

    /// <summary>Counted prefill tok/s of a cold first request (20,000 tokens from position 0) under which an agent
    /// plan warns: it takes over 100 s.</summary>
    internal const double AgentPrefillWarn = 200;

    /// <summary>Counted prefill tok/s under which <see cref="AutoTarget"/> refuses a plan: a cold first request near
    /// 7 minutes, in the range of agents' request timeouts.</summary>
    internal const double AgentPrefillRefuse = 50;

    /// <summary>Applied to the planner's estimates before the speed floors, as the recommendation does
    /// (<c>Recommender.SafetyFactor</c>).</summary>
    internal const double AgentSafetyFactor = 0.8;

    /// <summary>The planner picks the context (<see cref="Auto"/>, <see cref="Agents"/> or <see cref="AutoTarget"/>).</summary>
    public bool IsAuto => _tokens == 0;

    /// <summary>The default goal for code agents (<see cref="Agents"/>).</summary>
    internal bool IsAgents => _tokens == 0 && _target < 0;

    /// <summary>The planner picks for a chat (<see cref="Auto"/>), not for agents.</summary>
    internal bool IsPlainAuto => _tokens == 0 && _target == 0;

    /// <summary>The agent target of <see cref="AutoTarget"/>; null otherwise (<see cref="Agents"/> has none of its
    /// own).</summary>
    public int? Target => _tokens == 0 && _target > 0 ? _target : null;

    public bool IsMax => _tokens < 0;

    /// <summary>The token count, or null for <see cref="Auto"/>, <see cref="Agents"/> and <see cref="Max"/>.</summary>
    public int? Value => _tokens > 0 ? _tokens : null;

    /// <summary>"auto", "auto:agents", "auto:N" (N a count, e.g. auto:64K or auto:65536), "max", a token count, or a count with a K
    /// suffix (32K = 32768).</summary>
    public static ContextSize Parse(string s)
    {
        string v = s.Trim().ToLowerInvariant();
        if (v == "auto")
        {
            return Auto;
        }
        if (v == "max")
        {
            return Max;
        }
        if (v == AgentsText)
        {
            return Agents;
        }
        if (v.StartsWith("auto:", StringComparison.Ordinal))
        {
            int target = Count(v[5..]) ?? throw new ArgumentException(
                $"expected auto:agents or auto:N with N a token count (e.g. auto:64K or auto:65536), got '{s}'");
            return target >= AutoFloor
                ? AutoTarget(target)
                : throw new ArgumentException($"the target of auto:N must be at least {AutoFloor} tokens, got '{s}'");
        }
        return Count(v) is { } n
            ? Tokens(n)
            : throw new ArgumentException($"expected auto, auto:agents, auto:N, max or a token count (e.g. 8192 or 32K), got '{s}'");
    }

    /// <summary>A token count, or a count with a K suffix; null when it is neither.</summary>
    private static int? Count(string v)
    {
        int scale = v.EndsWith('k') ? 1024 : 1;
        if (scale > 1)
        {
            v = v[..^1];
        }
        return int.TryParse(v, NumberStyles.None, CultureInfo.InvariantCulture, out int n) && n > 0 && n <= int.MaxValue / scale
            ? n * scale
            : null;
    }

    /// <summary><see cref="Agents"/> as written in options.</summary>
    internal const string AgentsText = "auto:agents";

    /// <summary>A count as written in options: "64K" when a multiple of 1024, else the number.</summary>
    internal static string Short(int tokens) => tokens % 1024 == 0
        ? (tokens / 1024).ToString(CultureInfo.InvariantCulture) + "K"
        : tokens.ToString(CultureInfo.InvariantCulture);

    public override string ToString() => IsAgents ? AgentsText : Target is { } t ? "auto:" + Short(t) : IsAuto ? "auto" : IsMax ? "max"
        : _tokens.ToString(CultureInfo.InvariantCulture);
}
