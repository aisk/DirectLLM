namespace DirectLLM.Hosting;

/// <summary>What a code agent is told about the server's context (docs/design-agent-context.md 5.1), computed in one
/// place so every launch, configuration and snippet says the same. <see cref="Advertised"/> is the context less a
/// <see cref="Headroom"/> for the agent's own extra requests: Claude Code compacts below the window it was told, and
/// its compaction request (the conversation, an instruction and room for the summary) must still fit the real
/// context. <see cref="Output"/> is the reply limit agents ask for, <see cref="Input"/> what is left of the window for
/// the prompt.</summary>
public sealed record AgentWindow
{
    /// <summary>The smallest and largest <see cref="Headroom"/>.</summary>
    public const int MinHeadroom = 1024, MaxHeadroom = 4096;

    /// <summary>The largest and smallest <see cref="Output"/>.</summary>
    public const int MaxOutput = 8192, MinOutput = 256;

    private AgentWindow(int context) => Context = context;

    /// <summary>The window of a server whose context is <paramref name="context"/> tokens.</summary>
    public static AgentWindow For(int context) =>
        context > 0 ? new(context) : throw new ArgumentOutOfRangeException(nameof(context), context, "a context needs at least 1 token");

    /// <summary>The server's context: the loaded model's, or the plan's for a model that loads on the first
    /// request.</summary>
    public int Context { get; }

    /// <summary>A sixteenth of the context, between <see cref="MinHeadroom"/> and <see cref="MaxHeadroom"/> (at most a
    /// quarter of a context below 4096, so a tiny context keeps a window).</summary>
    public int Headroom => Math.Min(Math.Clamp(Context / 16, MinHeadroom, MaxHeadroom), Context / 4);

    /// <summary>The window an agent is told: <see cref="Context"/> - <see cref="Headroom"/>. Written into every field
    /// that means the whole window (<c>CLAUDE_CODE_MAX_CONTEXT_TOKENS</c>, Codex's <c>model_context_window</c>, Crush's
    /// <c>context_window</c> and the like).</summary>
    public int Advertised => Context - Headroom;

    /// <summary>The output limit agents ask for: 8,192, or a quarter of the context when smaller.</summary>
    public int Output => Math.Min(MaxOutput, Math.Max(MinOutput, Context / 4));

    /// <summary>The prompt an agent may send within the window: <see cref="Advertised"/> - <see cref="Output"/>.
    /// Written into fields that mean the input alone (GitHub Copilot Chat's <c>maxInputTokens</c>).</summary>
    public int Input => Advertised - Output;

    public override string ToString() => $"window {Advertised} of {Context}, output {Output}";
}
