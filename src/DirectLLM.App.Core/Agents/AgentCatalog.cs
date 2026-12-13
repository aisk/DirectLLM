using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.App.Agents.Config;

namespace DirectLLM.App.Agents;

/// <summary>The agents the app knows (docs/design-app.md 11.1), as code: a remote list that says which programs to
/// start and which files to write would be a way to run code on every user's PC. Tier 1 (Launch, tested each release):
/// Claude Code, Codex, opencode, Crush and Grok Build. The others get Apply config or a snippet, or are listed as not
/// supported.</summary>
public static class AgentCatalog
{
    /// <summary>The model name every launch and configuration uses (11.3): the server answers any name with the
    /// loaded model, so a configuration survives a model change.</summary>
    public const string ModelAlias = "directllm";

    /// <summary>The key agents send when the server has none (most agents refuse an empty key).</summary>
    public const string NoKey = "directllm";

    /// <summary>Below this context the Server and Agents pages warn.</summary>
    public const int WarnContext = 32_768;

    /// <summary>The context the warning's fix sets.</summary>
    public const int SuggestedContext = 65_536;

    /// <summary>The output limit written into configurations: 8,192, or a quarter of the context when smaller.</summary>
    public static int OutputLimitFor(int context) => Math.Min(8_192, Math.Max(256, context / 4));

    private static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };

    private static string Json(JsonNode node) => node.ToJsonString(Indented).Replace("\r\n", "\n");

    private static string N(int n) => n.ToString(CultureInfo.InvariantCulture);

    private static string Home(IAgentEnvironment env, string variable, params string[] fallback) =>
        env.Variable(variable) is { Length: > 0 } v ? v : Path.Combine([env.UserProfile, .. fallback]);

    private static string XdgConfig(IAgentEnvironment env) => Home(env, "XDG_CONFIG_HOME", ".config");

    private static IEnumerable<string> NpmFolders(IAgentEnvironment env) =>
    [
        Path.Combine(env.RoamingAppData, "npm"),
        Path.Combine(env.UserProfile, ".local", "bin"),
        Path.Combine(env.LocalAppData, "Microsoft", "WinGet", "Links"),
    ];

    // ---- Claude Code ----

    /// <summary>The variables a Claude Code launch sets (11.2). The base URL and the token are always set together:
    /// the base URL alone would send the saved claude.ai sign-in's token to the local server.</summary>
    public static IReadOnlyDictionary<string, string> ClaudeVariables(AgentEndpoint e) => new Dictionary<string, string>
    {
        ["ANTHROPIC_BASE_URL"] = e.AnthropicBase,
        ["ANTHROPIC_AUTH_TOKEN"] = e.Key,
        ["ANTHROPIC_MODEL"] = e.Model,
        ["ANTHROPIC_DEFAULT_OPUS_MODEL"] = e.Model,
        ["ANTHROPIC_DEFAULT_SONNET_MODEL"] = e.Model,
        ["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = e.Model,
        ["CLAUDE_CODE_SUBAGENT_MODEL"] = e.Model,
        ["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = N(e.Context),
        ["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = N(e.OutputLimit),
        ["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1",
        ["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1",
        ["CLAUDE_CODE_DISABLE_TERMINAL_TITLE"] = "1",
        ["CLAUDE_CODE_ATTRIBUTION_HEADER"] = "0",
    };

    /// <summary>The app-owned settings file a Claude Code launch passes with <c>--settings</c>: the same variables in
    /// an <c>env</c> block, which ranks above the user's <c>settings.json</c> (phase 0), so the user's own
    /// <c>ANTHROPIC_*</c> settings cannot send the launch elsewhere.</summary>
    public static string ClaudeLaunchSettings(AgentEndpoint e) =>
        Json(new JsonObject { ["env"] = new JsonObject(ClaudeVariables(e).Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)kv.Value))) });

    public static string ClaudeSettingsFile(IAgentEnvironment env) => Path.Combine(Home(env, "CLAUDE_CONFIG_DIR", ".claude"), "settings.json");

    private static AgentDefinition ClaudeCode => new()
    {
        Id = "claude-code",
        Name = "Claude Code",
        Api = AgentApi.AnthropicMessages,
        Executables = ["claude"],
        KnownFolders = NpmFolders,
        UserAgents = ["claude-cli", "claude-code"],
        Url = "https://docs.claude.com/en/docs/claude-code/setup",
        Notes =
        [
            "Unofficial: Anthropic does not support other models in Claude Code.",
            "Its background requests share the one model; expect a pause when they overlap.",
        ],
        Launch = c =>
        {
            string settings = Path.Combine(c.AppAgentsDir, "claude-settings.json");
            return new LaunchPlan
            {
                Command = "claude", Arguments = ["--settings", settings], Variables = ClaudeVariables(c.Endpoint),
                Files = [new LaunchFile(settings, ClaudeLaunchSettings(c.Endpoint))],
            };
        },
        // Decision D2: the env block of settings.json redirects every Claude Code session on the PC, so it is a
        // snippet, never written.
        Snippet = c => new AgentSnippet(ClaudeSettingsFile(c.Environment),
            Json(new JsonObject { ["env"] = new JsonObject(ClaudeVariables(c.Endpoint).Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)kv.Value))) }),
            "Merge the env block into the file: every Claude Code session then uses DirectLLM until you remove it. Launch does the same for one terminal."),
    };

    // ---- Codex ----

    /// <summary>Codex 0.134 is the first with profile files.</summary>
    public static readonly Version CodexProfiles = new(0, 134);

    public static string CodexProfileFile(IAgentEnvironment env) => Path.Combine(Home(env, "CODEX_HOME", ".codex"), "directllm.config.toml");

    /// <summary>The Codex profile file: the provider, the model and its context. The key is in the file, because a
    /// Codex started outside the app's terminal has no variable of ours.</summary>
    public static string CodexProfile(AgentEndpoint e) => string.Join("\n",
        "# Written by DirectLLM; Revert config in DirectLLM deletes it. Start Codex with: codex --profile directllm",
        $"model = \"{e.Model}\"",
        "model_provider = \"directllm\"",
        $"model_context_window = {N(e.Context)}",
        $"model_max_output_tokens = {N(e.OutputLimit)}",
        "",
        "[model_providers.directllm]",
        "name = \"DirectLLM\"",
        $"base_url = \"{e.OpenAiBase}\"",
        "wire_api = \"responses\"",
        $"experimental_bearer_token = \"{e.Key}\"",
        "stream_idle_timeout_ms = 600000",
        "");

    private static AgentDefinition Codex => new()
    {
        Id = "codex",
        Name = "Codex",
        Api = AgentApi.OpenAiResponses,
        Executables = ["codex"],
        KnownFolders = env => [.. NpmFolders(env), Path.Combine(env.LocalAppData, "Programs", "OpenAI", "Codex", "bin")],
        UserAgents = ["codex"],
        Url = "https://developers.openai.com/codex/cli",
        // Phase 0 (0.174): -c overrides alone configure the provider, with no file. TOML literal strings ('...') keep
        // double quotes out of the command line.
        Launch = c => new LaunchPlan
        {
            Command = "codex",
            Arguments =
            [
                "-m", c.Endpoint.Model,
                "-c", "model_provider='directllm'",
                "-c", $"model_providers.directllm={{name='DirectLLM',base_url='{c.Endpoint.OpenAiBase}',wire_api='responses',env_key='DIRECTLLM_API_KEY'}}",
                "-c", $"model_context_window={N(c.Endpoint.Context)}",
            ],
            Variables = new Dictionary<string, string> { ["DIRECTLLM_API_KEY"] = c.Endpoint.Key },
        },
        Patch = c => c.Detection.AtLeast(CodexProfiles) ? new OwnedFilePatch(CodexProfileFile(c.Environment), CodexProfile(c.Endpoint)) : null,
        Snippet = c => new AgentSnippet(CodexProfileFile(c.Environment), CodexProfile(c.Endpoint),
            "Save it as that file, then start Codex with: codex --profile directllm"),
    };

    // ---- opencode (and Kilo Code, its fork) ----

    /// <summary>The provider entry of opencode and Kilo Code (the AI SDK's OpenAI-compatible provider).</summary>
    public static JsonObject OpencodeProvider(AgentEndpoint e) => new()
    {
        ["npm"] = "@ai-sdk/openai-compatible",
        ["name"] = "DirectLLM",
        ["options"] = new JsonObject { ["baseURL"] = e.OpenAiBase, ["apiKey"] = e.Key },
        ["models"] = new JsonObject
        {
            [e.Model] = new JsonObject
            {
                ["name"] = "DirectLLM (local model)",
                ["tool_call"] = e.Tools ?? true,
                ["limit"] = new JsonObject { ["context"] = e.Context, ["output"] = e.OutputLimit },
            },
        },
    };

    /// <summary>opencode's global file: <c>opencode.jsonc</c> when that exists, else <c>opencode.json</c>.</summary>
    public static string OpencodeFile(IAgentEnvironment env)
    {
        string dir = Path.Combine(XdgConfig(env), "opencode");
        string jsonc = Path.Combine(dir, "opencode.jsonc");
        return env.FileExists(jsonc) ? jsonc : Path.Combine(dir, "opencode.json");
    }

    /// <summary>opencode 1 keeps providers under <c>provider</c>, opencode 2 under <c>providers</c>.</summary>
    private static string OpencodeProviders(AgentDetection d) => d.Major is >= 2 ? "providers" : "provider";

    private static AgentDefinition Opencode => new()
    {
        Id = "opencode",
        Name = "opencode",
        Api = AgentApi.OpenAiChat,
        Executables = ["opencode"],
        KnownFolders = NpmFolders,
        UserAgents = ["opencode"],
        Url = "https://opencode.ai/docs/",
        Notes = ["Its background requests share the one model; expect a pause when they overlap."],
        // OPENCODE_CONFIG_CONTENT is merged over the user's configuration for that process (phase 0: 2.4.3 takes the
        // v1 provider schema there). --standalone keeps opencode 2 from handing the run to its background service,
        // which does not see the variable. Session titles are off: each is a background model call.
        Launch = c => new LaunchPlan
        {
            Command = "opencode",
            Arguments = c.Detection.Major is >= 2 ? ["--standalone"] : [],
            Variables = new Dictionary<string, string>
            {
                ["OPENCODE_CONFIG_CONTENT"] = new JsonObject
                {
                    ["provider"] = new JsonObject { ["directllm"] = OpencodeProvider(c.Endpoint) },
                    ["model"] = $"directllm/{c.Endpoint.Model}",
                    ["agent"] = new JsonObject { ["title"] = new JsonObject { ["disable"] = true } },
                }.ToJsonString(),
            },
        },
        Patch = c => new JsonEntryPatch(OpencodeFile(c.Environment), [OpencodeProviders(c.Detection)], "directllm", OpencodeProvider(c.Endpoint)),
        Snippet = c => new AgentSnippet(OpencodeFile(c.Environment),
            Json(new JsonObject { [OpencodeProviders(c.Detection)] = new JsonObject { ["directllm"] = OpencodeProvider(c.Endpoint) } }),
            $"Merge it into the file, then choose the model directllm/{c.Endpoint.Model} in opencode (/models)."),
    };

    public static string KiloFile(IAgentEnvironment env) => Path.Combine(XdgConfig(env), "kilo", "kilo.jsonc");

    private static AgentDefinition KiloCode => new()
    {
        Id = "kilo-code",
        Name = "Kilo Code",
        Api = AgentApi.OpenAiChat,
        Executables = ["kilo"],
        KnownFolders = NpmFolders,
        VsCodeExtension = "kilocode.kilo-code",
        UserAgents = ["kilo"],
        Url = "https://kilo.ai/docs",
        Patch = c => new JsonEntryPatch(KiloFile(c.Environment), ["provider"], "directllm", OpencodeProvider(c.Endpoint)),
        Snippet = c => new AgentSnippet(KiloFile(c.Environment),
            Json(new JsonObject { ["provider"] = new JsonObject { ["directllm"] = OpencodeProvider(c.Endpoint) } }),
            $"Merge it into the file, then choose the model directllm/{c.Endpoint.Model} in Kilo Code."),
    };

    // ---- Crush ----

    public static string CrushFile(IAgentEnvironment env) => Path.Combine(XdgConfig(env), "crush", "crush.json");

    public static JsonObject CrushProvider(AgentEndpoint e) => new()
    {
        ["name"] = "DirectLLM",
        ["type"] = "openai-compat",
        ["base_url"] = e.OpenAiBase,
        ["api_key"] = e.Key,
        ["models"] = new JsonArray(new JsonObject
        {
            ["id"] = e.Model,
            ["name"] = "DirectLLM (local model)",
            ["context_window"] = e.Context,
            ["default_max_tokens"] = e.OutputLimit,
        }),
    };

    /// <summary>The app-owned <c>crush.json</c> of a launch: the provider and both model slots.</summary>
    public static string CrushLaunchConfig(AgentEndpoint e)
    {
        JsonObject Slot() => new() { ["model"] = e.Model, ["provider"] = "directllm" };
        return Json(new JsonObject
        {
            ["providers"] = new JsonObject { ["directllm"] = CrushProvider(e) },
            ["models"] = new JsonObject { ["large"] = Slot(), ["small"] = Slot() },
        });
    }

    private static AgentDefinition Crush => new()
    {
        Id = "crush",
        Name = "Crush",
        Api = AgentApi.OpenAiChat,
        Executables = ["crush"],
        KnownFolders = NpmFolders,
        UserAgents = ["crush", "charm"],
        Url = "https://github.com/charmbracelet/crush",
        Notes = ["Its background requests share the one model; expect a pause when they overlap."],
        // Phase 0 (0.105): an app-owned global configuration and data folder for the launch, so the user's own
        // crush.json is neither read for the provider nor changed.
        Launch = c => new LaunchPlan
        {
            Command = "crush",
            Arguments = ["-m", $"directllm/{c.Endpoint.Model}"],
            Variables = new Dictionary<string, string>
            {
                ["CRUSH_GLOBAL_CONFIG"] = Path.Combine(c.AppAgentsDir, "crush"),
                ["CRUSH_GLOBAL_DATA"] = Path.Combine(c.AppAgentsDir, "crush-data"),
                ["CRUSH_DISABLE_METRICS"] = "1",
                ["CRUSH_DISABLE_PROVIDER_AUTO_UPDATE"] = "1",
            },
            Files = [new LaunchFile(Path.Combine(c.AppAgentsDir, "crush", "crush.json"), CrushLaunchConfig(c.Endpoint))],
        },
        Patch = c => new JsonEntryPatch(CrushFile(c.Environment), ["providers"], "directllm", CrushProvider(c.Endpoint)),
        Snippet = c => new AgentSnippet(CrushFile(c.Environment),
            Json(new JsonObject { ["providers"] = new JsonObject { ["directllm"] = CrushProvider(c.Endpoint) } }),
            "Merge it into the file, then choose DirectLLM (local model) in Crush's model list."),
    };

    // ---- Grok Build (xAI) ----

    public static string GrokConfigFile(IAgentEnvironment env) => Path.Combine(Home(env, "GROK_HOME", ".grok"), "config.toml");

    /// <summary>Grok Build's custom model table (<c>[model.directllm]</c> in its <c>config.toml</c>), with the key
    /// literal.</summary>
    public static string GrokModel(AgentEndpoint e) => string.Join("\n",
        "[model.directllm]",
        $"model = \"{e.Model}\"",
        "name = \"DirectLLM (local model)\"",
        $"base_url = \"{e.OpenAiBase}\"",
        "api_backend = \"chat_completions\"",
        $"api_key = \"{e.Key}\"",
        $"context_window = {N(e.Context)}",
        $"max_completion_tokens = {N(e.OutputLimit)}");

    private static AgentDefinition Grok => new()
    {
        Id = "grok",
        Name = "Grok Build",
        Api = AgentApi.OpenAiChat,
        Executables = ["grok"],
        KnownFolders = env => [Path.Combine(Home(env, "GROK_BIN_DIR", ".grok", "bin")), .. NpmFolders(env)],
        UserAgents = ["grok"],
        Url = "https://docs.grok.com/build/overview",
        Notes = ["Unofficial: xAI's CLI is in alpha; its web search and subagents may still ask for xAI models."],
        // The custom inference base and the default model by variable; the key as XAI_API_KEY, its last fallback,
        // which also keeps it from starting the browser sign-in.
        Launch = c => new LaunchPlan
        {
            Command = "grok",
            Arguments = ["--model", c.Endpoint.Model],
            Variables = new Dictionary<string, string>
            {
                ["GROK_MODELS_BASE_URL"] = c.Endpoint.OpenAiBase,
                ["GROK_DEFAULT_MODEL"] = c.Endpoint.Model,
                ["XAI_API_KEY"] = c.Endpoint.Key,
            },
        },
        Patch = c => new MarkedBlockPatch(GrokConfigFile(c.Environment), GrokModel(c.Endpoint)),
        Snippet = c => new AgentSnippet(GrokConfigFile(c.Environment), GrokModel(c.Endpoint),
            "Add the table at the end of the file, then start Grok with: grok -m directllm"),
    };

    // ---- Editors and extensions: snippets ----

    private static AgentDefinition ClaudeCodeVsCode => new()
    {
        Id = "claude-code-vscode",
        Name = "Claude Code for VS Code",
        Api = AgentApi.AnthropicMessages,
        VsCodeExtension = "anthropic.claude-code",
        Url = "https://docs.claude.com/en/docs/claude-code/ide-integrations",
        Notes = ["Unofficial: Anthropic does not support other models in Claude Code."],
        Snippet = c => new AgentSnippet("VS Code user settings (settings.json)",
            Json(new JsonObject
            {
                ["claudeCode.environmentVariables"] = new JsonArray([.. ClaudeVariables(c.Endpoint)
                    .Select(kv => (JsonNode)new JsonObject { ["name"] = kv.Key, ["value"] = kv.Value })]),
            }),
            "Add it to VS Code's user settings and reload the window."),
    };

    private static AgentDefinition Zed => new()
    {
        Id = "zed",
        Name = "Zed",
        Api = AgentApi.OpenAiChat,
        ProgramFiles = env => [Path.Combine(env.LocalAppData, "Programs", "Zed", "Zed.exe")],
        Url = "https://zed.dev/docs/ai/llm-providers",
        Notes = ["Zed asks for the API key itself (or reads DIRECTLLM_API_KEY)."],
        Patch = c => new JsonEntryPatch(ZedFile(c.Environment), ["language_models", "openai_compatible"], "directllm", ZedProvider(c.Endpoint)),
        Snippet = c => new AgentSnippet(ZedFile(c.Environment),
            Json(new JsonObject { ["language_models"] = new JsonObject { ["openai_compatible"] = new JsonObject { ["directllm"] = ZedProvider(c.Endpoint) } } }),
            "Merge it into Zed's settings, then choose directllm in the agent panel's model menu."),
    };

    public static string ZedFile(IAgentEnvironment env) => Path.Combine(env.RoamingAppData, "Zed", "settings.json");

    public static JsonObject ZedProvider(AgentEndpoint e) => new()
    {
        ["api_url"] = e.OpenAiBase,
        ["available_models"] = new JsonArray(new JsonObject
        {
            ["name"] = e.Model,
            ["display_name"] = "DirectLLM (local model)",
            ["max_tokens"] = e.Context,
            ["max_output_tokens"] = e.OutputLimit,
            ["capabilities"] = new JsonObject { ["tools"] = e.Tools ?? true, ["images"] = e.Images, ["parallel_tool_calls"] = false },
        }),
    };

    private static AgentDefinition Continue => new()
    {
        Id = "continue",
        Name = "Continue",
        Api = AgentApi.OpenAiChat,
        Executables = ["cn"],
        KnownFolders = NpmFolders,
        VsCodeExtension = "continue.continue",
        Url = "https://docs.continue.dev/",
        Snippet = c => new AgentSnippet(Path.Combine(c.Environment.UserProfile, ".continue", "config.yaml"), string.Join("\n",
            "models:",
            "  - name: DirectLLM (local model)",
            "    provider: openai",
            $"    model: {c.Endpoint.Model}",
            $"    apiBase: {c.Endpoint.OpenAiBase}",
            $"    apiKey: {c.Endpoint.Key}",
            $"    contextLength: {N(c.Endpoint.Context)}",
            "    capabilities: [tool_use]"),
            "Add the item to the models list, then choose DirectLLM (local model) in Continue."),
    };

    private static AgentDefinition Cline => new()
    {
        Id = "cline",
        Name = "Cline",
        Api = AgentApi.OpenAiChat,
        Executables = ["cline"],
        KnownFolders = NpmFolders,
        VsCodeExtension = "saoudrizwan.claude-dev",
        Url = "https://docs.cline.bot/",
        Snippet = c => new AgentSnippet("Cline settings: API Provider \"OpenAI Compatible\"", string.Join("\n",
            $"Base URL:        {c.Endpoint.OpenAiBase}",
            $"API Key:         {c.Endpoint.Key}",
            $"Model ID:        {c.Endpoint.Model}",
            $"Context Window:  {N(c.Endpoint.Context)}",
            $"Max Output:      {N(c.Endpoint.OutputLimit)}"),
            "Enter these fields in Cline's settings."),
    };

    private static AgentDefinition Copilot => new()
    {
        Id = "copilot",
        Name = "GitHub Copilot Chat",
        Api = AgentApi.Several,
        Executables = ["code"],
        KnownFolders = env => [Path.Combine(env.LocalAppData, "Programs", "Microsoft VS Code", "bin")],
        UserAgents = ["GitHubCopilotChat"],
        Url = "https://code.visualstudio.com/docs/copilot/customization/language-models",
        Notes = ["VS Code keeps the API key in its own secret storage; it asks for it."],
        Snippet = c => new AgentSnippet("VS Code: chatLanguageModels.json (Manage Models, Custom Endpoint)",
            Json(new JsonArray(new JsonObject
            {
                ["name"] = "DirectLLM",
                ["vendor"] = "customoai",
                ["models"] = new JsonArray(new JsonObject
                {
                    ["id"] = c.Endpoint.Model,
                    ["name"] = "DirectLLM (local model)",
                    ["url"] = c.Endpoint.OpenAiBase + "/chat/completions",
                    ["toolCalling"] = c.Endpoint.Tools ?? true,
                    ["vision"] = c.Endpoint.Images,
                    ["maxInputTokens"] = c.Endpoint.Context - c.Endpoint.OutputLimit,
                    ["maxOutputTokens"] = c.Endpoint.OutputLimit,
                }),
            })),
            "Add it through Manage Models in the chat's model picker, then pick DirectLLM (local model)."),
    };

    // ---- Not supported ----

    private static AgentDefinition GeminiCli => new()
    {
        Id = "gemini-cli", Name = "Gemini CLI", Api = AgentApi.Other, Support = AgentSupport.NotSupported,
        SupportNote = "It speaks only the Gemini API, which DirectLLM does not serve.",
        Url = "https://github.com/google-gemini/gemini-cli",
    };

    private static AgentDefinition Cursor => new()
    {
        Id = "cursor", Name = "Cursor", Api = AgentApi.Other, Support = AgentSupport.NotSupported,
        SupportNote = "Its requests go through the vendor's servers, which cannot reach 127.0.0.1.",
        Url = "https://cursor.com",
    };

    private static AgentDefinition RooCode => new()
    {
        Id = "roo-code", Name = "Roo Code", Api = AgentApi.Other, Support = AgentSupport.Discontinued,
        SupportNote = "The project was archived in May 2026.",
    };

    /// <summary>Every agent, tier 1 first.</summary>
    public static IReadOnlyList<AgentDefinition> All { get; } =
    [
        ClaudeCode, Codex, Opencode, Crush, Grok,
        ClaudeCodeVsCode, Zed, KiloCode, Continue, Cline, Copilot,
        GeminiCli, Cursor, RooCode,
    ];

    public static AgentDefinition? Find(string id) => All.FirstOrDefault(a => a.Id == id);

    /// <summary>The request log's client column: the agent whose prefix the <c>User-Agent</c> starts with, else the
    /// header's first token, else "unknown".</summary>
    public static string ClientName(string? userAgent)
    {
        if (string.IsNullOrWhiteSpace(userAgent))
        {
            return "unknown";
        }
        foreach (AgentDefinition a in All)
        {
            if (a.UserAgents.Any(p => userAgent.StartsWith(p, StringComparison.OrdinalIgnoreCase)))
            {
                return a.Name;
            }
        }
        string first = userAgent.Split(' ', 2)[0];
        return first.Length <= 40 ? first : first[..40];
    }
}
