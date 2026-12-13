namespace DirectLLM.App.Agents;

/// <summary>What every launch, configuration and snippet reads (docs/design-app.md 11.2): the server's base URLs
/// on the loopback address, the key (the literal <c>directllm</c> when none is set, because most agents refuse an
/// empty key), the model alias, the context and output limit, and the model's capabilities.</summary>
public sealed record AgentEndpoint
{
    public required int Port { get; init; }

    /// <summary>The API key the server requires, or null.</summary>
    public string? ApiKey { get; init; }

    /// <summary>The context of the loaded model, else the plan's for the model in use, else the suggestion.</summary>
    public int Context { get; init; } = AgentCatalog.SuggestedContext;

    /// <summary>The model calls tools (null: not known).</summary>
    public bool? Tools { get; init; }

    public bool Images { get; init; }

    /// <summary>The key agents send.</summary>
    public string Key => ApiKey ?? AgentCatalog.NoKey;

    public bool HasKey => ApiKey is not null;

    /// <summary>"http://127.0.0.1:3556": the Anthropic base URL (no /v1).</summary>
    public string Origin => $"http://127.0.0.1:{Port}";

    /// <summary>"http://127.0.0.1:3556/v1": the OpenAI base URL.</summary>
    public string OpenAiBase => Origin + "/v1";

    public string AnthropicBase => Origin;

    public string Model => AgentCatalog.ModelAlias;

    public int OutputLimit => AgentCatalog.OutputLimitFor(Context);

    /// <summary><paramref name="text"/> with the key masked (previews, Details).</summary>
    public string Mask(string text) => ApiKey is { Length: > 0 } k ? text.Replace(k, MaskedKey, StringComparison.Ordinal) : text;

    public string MaskedKey => ApiKey is { } k ? "••••••••" + k[^Math.Min(4, k.Length)..] : AgentCatalog.NoKey;
}
