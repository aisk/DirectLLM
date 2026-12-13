using DirectLLM.App.Agents.Config;
using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents;

/// <summary>The API an agent speaks to the server.</summary>
public enum AgentApi
{
    AnthropicMessages,
    OpenAiResponses,
    OpenAiChat,

    /// <summary>Several (GitHub Copilot Chat's custom endpoint).</summary>
    Several,

    /// <summary>One the server does not offer (Gemini).</summary>
    Other,
}

/// <summary>Whether the app can connect an agent at all.</summary>
public enum AgentSupport
{
    Supported,

    /// <summary>Listed with the reason and no snippet (Gemini CLI, Cursor).</summary>
    NotSupported,

    /// <summary>The project ended (Roo Code).</summary>
    Discontinued,
}

/// <summary>What the builders of an agent read: the endpoint, the machine (paths), what detection found, and the
/// app's folder for the files a launch passes to an agent.</summary>
public sealed record AgentContext(AgentEndpoint Endpoint, IAgentEnvironment Environment, AgentDetection Detection, string AppAgentsDir);

/// <summary>Text to paste: the file it belongs in, the text, and how to select the entry in the agent.</summary>
public sealed record AgentSnippet(string File, string Text, string HowToSelect);

/// <summary>One agent of the catalog (docs/design-app.md 11.1): how to detect it, launch it, configure it and
/// name its requests in the log. Adding an agent is adding a definition and its tests.</summary>
public sealed record AgentDefinition
{
    public required string Id { get; init; }
    public required string Name { get; init; }
    public required AgentApi Api { get; init; }
    public AgentSupport Support { get; init; } = AgentSupport.Supported;

    /// <summary>Why it is not supported or discontinued.</summary>
    public string? SupportNote { get; init; }

    /// <summary>Executable names to find on the PATH (with PATHEXT) and in <see cref="KnownFolders"/>.</summary>
    public IReadOnlyList<string> Executables { get; init; } = [];

    /// <summary>More folders to look for <see cref="Executables"/> in, after the PATH.</summary>
    public Func<IAgentEnvironment, IEnumerable<string>> KnownFolders { get; init; } = _ => [];

    /// <summary>A VS Code extension id: a folder <c>&lt;id&gt;-&lt;version&gt;</c> under <c>.vscode\extensions</c>
    /// means installed.</summary>
    public string? VsCodeExtension { get; init; }

    /// <summary>A desktop program's executable at a fixed path (Zed, VS Code).</summary>
    public Func<IAgentEnvironment, IEnumerable<string>> ProgramFiles { get; init; } = _ => [];

    /// <summary>Prefixes of the <c>User-Agent</c> its requests carry (the request log's client column).</summary>
    public IReadOnlyList<string> UserAgents { get; init; } = [];

    /// <summary>The tokens of the agent's own first request (system prompt and tool definitions, Qwen3.5 tokenizer,
    /// recorded by tools/agent-probe.ps1: docs/design-app.md 12), or null when not recorded. The card shows the
    /// conversation room the window leaves after it.</summary>
    public int? BasePromptTokens { get; init; }

    /// <summary>The agent needs a model that calls tools.</summary>
    public bool NeedsTools { get; init; } = true;

    /// <summary>Compatibility notes shown on the card.</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];

    /// <summary>The vendor's page (How to install, documentation).</summary>
    public string? Url { get; init; }

    /// <summary>The launch for this context, or null when the agent has none (or not in this version, or not until
    /// its configuration is applied: <see cref="LaunchNeedsConfig"/>).</summary>
    public Func<AgentContext, LaunchPlan?>? Launch { get; init; }

    /// <summary>Launch works only once Apply config wrote the configuration (Crush, opencode 2).</summary>
    public Func<AgentContext, bool> LaunchNeedsConfig { get; init; } = _ => false;

    /// <summary>The persistent configuration, or null when the app cannot write it safely (Snippet only).</summary>
    public Func<AgentContext, ConfigPatch?>? Patch { get; init; }

    /// <summary>The snippet (every supported agent has one).</summary>
    public Func<AgentContext, AgentSnippet>? Snippet { get; init; }

    /// <summary>A warning before a launch: the user's own configuration overrides what the launch sets.</summary>
    public Func<AgentContext, string?> LaunchWarning { get; init; } = _ => null;

    public string ApiText => Api switch
    {
        AgentApi.AnthropicMessages => "Anthropic Messages API",
        AgentApi.OpenAiResponses => "OpenAI Responses API",
        AgentApi.OpenAiChat => "OpenAI Chat Completions API",
        AgentApi.Several => Loc.Get("Agents_Api_Several"),
        _ => Loc.Get("Agents_Api_Other"),
    };
}
