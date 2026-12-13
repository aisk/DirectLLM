using System.Text.Json;
using DirectLLM.Hosting;

namespace DirectLLM.App.Agents;

/// <summary>A context handed to agents (docs/design-agent-context.md 5.3): the model and load settings it was planned
/// with, and the context. While the model in use and its load settings are the same, its next load asks for that
/// context as a requirement, so a change in free video memory between a launch and the load changes the placement,
/// not the number agents were told. A load that fails with it breaks it: the model then loads by its own goal.</summary>
public sealed record ContextPromise(string Model, string Settings, int Context)
{
    /// <summary>A load with the promised context failed; it no longer applies.</summary>
    public bool Broken { get; init; }

    /// <summary>The promise holds for <paramref name="model"/> loaded with <paramref name="load"/>.</summary>
    public bool Holds(string? model, LoadSettings load) =>
        !Broken && string.Equals(model, Model, StringComparison.OrdinalIgnoreCase) && Fingerprint(load) == Settings;

    /// <summary>The fields of <paramref name="load"/> that decide a load (sampling and reasoning left out), as one
    /// string.</summary>
    public static string Fingerprint(LoadSettings load) => JsonSerializer.Serialize(load with
    {
        ReasoningEffort = null, Temperature = null, TopK = null, TopP = null, PresencePenalty = null, Seed = null,
    });
}
