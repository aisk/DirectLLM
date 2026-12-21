namespace DirectLLM.Runtime;

/// <summary>How well a plan serves code agents (docs/design-agent-context.md 3.6).</summary>
internal enum AgentFit
{
    /// <summary>The context reaches the agent minimum with costs paid only as it fills, and no speed warning.</summary>
    Ok,

    /// <summary>The context reaches the minimum, but a cost paid from the first token was taken or a speed warning
    /// applies (<see cref="ContextSize.AgentDecodeWarn"/>, <see cref="ContextSize.AgentPrefillWarn"/>).</summary>
    Slow,

    /// <summary>Below the minimum, at least <see cref="ContextSize.AgentShortFloor"/>: some agents fit.</summary>
    Short,

    /// <summary>Below <see cref="ContextSize.AgentShortFloor"/>: no agent fits with room to work.</summary>
    Unfit,
}

/// <summary>The reference turns of an agent (docs/design-agent-context.md 3.4): the cold first request and a
/// steady turn (a tool result in, a reply out).</summary>
internal static class AgentTurn
{
    /// <summary>A cold first request: Claude Code's own prompt, from position 0.</summary>
    public const int ColdPromptTokens = 20_000;

    /// <summary>A steady turn: new prompt tokens (a tool result) with the context half full ...</summary>
    public const int SteadyPromptTokens = 2_000;

    /// <summary>... and the tokens decoded after them.</summary>
    public const int SteadyDecodeTokens = 400;
}

/// <summary>The prefill estimate of a plan's side (seconds for <c>tokens</c> new prompt tokens from
/// <c>position</c>, by term), built by the solver with the same placement. <c>cold</c>: the expert cache starts empty,
/// as in the first request after a load. Not part of the plan's identity, like <see cref="DecodeEstimator"/>.</summary>
internal sealed class PrefillEstimator(Func<int, int, bool, PrefillTerms> terms)
{
    public PrefillTerms Terms(int tokens, int position, bool cold = false) =>
        tokens <= 0 ? default : terms(tokens, position, cold);

    public double Seconds(int tokens, int position, bool cold = false) => Terms(tokens, position, cold).Total;

    public double TokensPerSecond(int tokens, int position, bool cold = false) =>
        Seconds(tokens, position, cold) is > 0 and var s ? tokens / s : 0;

    public override bool Equals(object? obj) => obj is PrefillEstimator;

    public override int GetHashCode() => 0;
}
