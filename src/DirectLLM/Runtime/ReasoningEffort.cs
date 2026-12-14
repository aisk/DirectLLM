namespace DirectLLM.Runtime;

/// <summary>How much the model thinks before it answers. Qwen4 has effort levels; Qwen3 and Qwen3.5 only think or
/// not, so every level but <see cref="Off"/> means thinking on for them. The chat template maps it to its options
/// (<see cref="Tokenizer.IChatTemplate.Reasoning"/>).</summary>
public enum ReasoningEffort
{
    /// <summary>The model's default: thinking on (Qwen4: high).</summary>
    Default,
    Off,
    Low,
    High,
    XHigh,
}

internal static class ReasoningEfforts
{
    /// <summary>The names <see cref="Parse"/> accepts (the OpenAI and Qwen4 spellings).</summary>
    public static IReadOnlyList<string> Names { get; } = ["off", "low", "high", "xhigh"];

    /// <summary>Parses off, low, high or xhigh (case-insensitive); throws <see cref="ArgumentException"/> otherwise.</summary>
    public static ReasoningEffort Parse(string name) => name.Trim().ToLowerInvariant() switch
    {
        "off" => ReasoningEffort.Off,
        "low" => ReasoningEffort.Low,
        "high" => ReasoningEffort.High,
        "xhigh" => ReasoningEffort.XHigh,
        _ => throw new ArgumentException($"Unexpected reasoning effort '{name}'. Supported efforts are off, low, high and xhigh.", nameof(name)),
    };

    /// <summary>The template's name for the effort (<c>reasoning_effort</c>), null for <see cref="ReasoningEffort.Default"/>.</summary>
    public static string? Name(this ReasoningEffort effort) => effort switch
    {
        ReasoningEffort.Off => "off",
        ReasoningEffort.Low => "low",
        ReasoningEffort.High => "high",
        ReasoningEffort.XHigh => "xhigh",
        _ => null,
    };

    /// <summary>Whether the model thinks at this effort.</summary>
    public static bool Thinks(this ReasoningEffort effort) => effort != ReasoningEffort.Off;
}
