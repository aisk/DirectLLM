using DirectLLM.App.Agents;

namespace DirectLLM.App.Tests;

/// <summary>The agent catalog, detection and launch plans (docs/design-app.md 11, section 10). Everything runs
/// against <see cref="FakeAgentEnvironment"/>: no process is started and no real profile is read.</summary>
public class AgentsTests
{
    private static readonly AgentEndpoint Endpoint = new() { Port = 3556, Context = 65_536, Tools = true };

    [Fact]
    public void TheCatalogHasUniqueIdsAndEverySupportedAgentHasASnippet()
    {
        Assert.Equal(AgentCatalog.All.Count, AgentCatalog.All.Select(a => a.Id).Distinct().Count());
        using var env = new FakeAgentEnvironment();
        foreach (AgentDefinition a in AgentCatalog.All)
        {
            if (a.Support == AgentSupport.Supported)
            {
                AgentSnippet s = a.Snippet!(new AgentContext(Endpoint, env, new AgentDetection(true, "x", "9.9.9"), env.Root));
                Assert.False(string.IsNullOrWhiteSpace(s.Text), a.Id);
                Assert.Contains("directllm", s.Text, StringComparison.OrdinalIgnoreCase);
            }
            else
            {
                Assert.NotNull(a.SupportNote);
                Assert.Null(a.Snippet);
            }
        }
        Assert.Equal(["claude-code", "codex", "opencode", "crush", "grok"],
            AgentCatalog.All.Where(a => a.Launch is not null).Select(a => a.Id).ToArray());
    }

    [Theory]
    [InlineData("claude-cli/2.1.346 (external, cli)", "Claude Code")]
    [InlineData("codex_cli_rs/0.174.0 (Windows 10.0.26320; x86_64)", "Codex")]
    [InlineData("opencode/2.4.3 ai-sdk/5", "opencode")]
    [InlineData("curl/8.9.1", "curl/8.9.1")]
    [InlineData(null, "unknown")]
    public void ClientNamesComeFromTheUserAgent(string? userAgent, string expected) =>
        Assert.Equal(expected, AgentCatalog.ClientName(userAgent));

    [Theory]
    [InlineData(65_536, 8_192)]
    [InlineData(16_384, 4_096)]
    public void TheOutputLimitIsAQuarterOfTheContextAtMost8K(int context, int limit) =>
        Assert.Equal(limit, AgentCatalog.OutputLimitFor(context));

    // ---- Detection ----

    [Fact]
    public async Task AnExecutableOnThePathIsFoundWithItsVersion()
    {
        using var env = new FakeAgentEnvironment();
        env.Touch(Path.Combine(env.Bin, "claude.exe"));
        env.Versions["claude.exe"] = "2.1.346 (Claude Code)\n";
        var detector = new AgentDetector(env);
        AgentDetection d = await detector.DetectAsync(AgentCatalog.Find("claude-code")!);
        Assert.True(d.Installed);
        Assert.Equal("2.1.346", d.Version);
        Assert.Equal(Path.Combine(env.Bin, "claude.exe"), d.Executable);
        // The version is asked once per session.
        await detector.DetectAsync(AgentCatalog.Find("claude-code")!);
        Assert.Single(env.Runs);
    }

    [Fact]
    public async Task KnownFoldersAndCmdShimsAreFound()
    {
        using var env = new FakeAgentEnvironment();
        env.Touch(Path.Combine(env.RoamingAppData, "npm", "opencode.cmd"));
        env.Touch(Path.Combine(env.LocalAppData, "Microsoft", "WinGet", "Links", "grok.exe"));
        env.Versions["opencode.cmd"] = "2.4.3";
        env.Versions["grok.exe"] = "grok 1.0.106 (f5c6f2a85b5a) [alpha]";
        var detector = new AgentDetector(env);
        AgentDetection opencode = await detector.DetectAsync(AgentCatalog.Find("opencode")!);
        Assert.Equal(2, opencode.Major);
        Assert.Equal("1.0.106", (await detector.DetectAsync(AgentCatalog.Find("grok")!)).Version);
        Assert.False((await detector.DetectAsync(AgentCatalog.Find("codex")!)).Installed);
    }

    [Fact]
    public async Task AVersionThatHangsOrPrintsGarbageStillMeansInstalled()
    {
        using var env = new FakeAgentEnvironment();
        env.Touch(Path.Combine(env.Bin, "codex.exe"));
        env.Touch(Path.Combine(env.Bin, "crush.exe"));
        env.Versions["codex.exe"] = null; // hangs until the timeout
        env.Versions["crush.exe"] = "\u0001garbage";
        var detector = new AgentDetector(env);
        AgentDetection codex = await detector.DetectAsync(AgentCatalog.Find("codex")!);
        Assert.True(codex.Installed);
        Assert.Null(codex.Version);
        AgentDetection crush = await detector.DetectAsync(AgentCatalog.Find("crush")!);
        Assert.True(crush.Installed);
        Assert.Null(crush.Version);
    }

    [Fact]
    public async Task ExtensionsAndProgramsAreFoundButNotConfigurationFolders()
    {
        using var env = new FakeAgentEnvironment();
        Directory.CreateDirectory(Path.Combine(env.UserProfile, ".vscode", "extensions", "anthropic.claude-code-2.1.300-win32-x64"));
        Directory.CreateDirectory(Path.Combine(env.UserProfile, ".vscode", "extensions", "anthropic.claude-code-2.1.346-win32-x64"));
        env.Touch(Path.Combine(env.LocalAppData, "Programs", "Zed", "Zed.exe"));
        Directory.CreateDirectory(Path.Combine(env.UserProfile, ".config", "crush")); // a folder that outlived an uninstall
        var detector = new AgentDetector(env);
        AgentDetection ext = await detector.DetectAsync(AgentCatalog.Find("claude-code-vscode")!);
        Assert.True(ext.Installed);
        Assert.Equal("2.1.346", ext.Version);
        Assert.True((await detector.DetectAsync(AgentCatalog.Find("zed")!)).Installed);
        Assert.False((await detector.DetectAsync(AgentCatalog.Find("crush")!)).Installed);
        Assert.False((await detector.DetectAsync(AgentCatalog.Find("cursor")!)).Installed);
    }

    // ---- Launch plans ----

    private static LaunchPlan Plan(string agent, AgentEndpoint e, string version = "9.9.9")
    {
        using var env = new FakeAgentEnvironment();
        var c = new AgentContext(e, env, new AgentDetection(true, "x", version), Path.Combine(env.Root, "agents"));
        return AgentCatalog.Find(agent)!.Launch!(c)!;
    }

    [Theory]
    [InlineData(null, 65_536)]
    [InlineData("k3y-abcdef", 16_384)]
    public void ClaudeCodeGetsItsVariables(string? key, int context)
    {
        AgentEndpoint e = Endpoint with { ApiKey = key, Context = context };
        LaunchPlan p = Plan("claude-code", e);
        Assert.Equal("claude", p.CommandLine);
        Assert.Equal("http://127.0.0.1:3556", p.Variables["ANTHROPIC_BASE_URL"]);
        Assert.Equal(key ?? "directllm", p.Variables["ANTHROPIC_AUTH_TOKEN"]);
        Assert.False(p.Variables.ContainsKey("ANTHROPIC_API_KEY"));
        Assert.Equal(context.ToString(), p.Variables["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]);
        Assert.Equal(AgentCatalog.OutputLimitFor(context).ToString(), p.Variables["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]);
        Assert.Equal("0", p.Variables["CLAUDE_CODE_ATTRIBUTION_HEADER"]);
        Assert.All(new[] { "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL" },
            v => Assert.Equal("directllm", p.Variables[v]));
        if (key is not null)
        {
            Assert.DoesNotContain(key, p.Describe(e));
        }
    }

    [Fact]
    public void ClaudeCodeWarnsWhenTheUsersSettingsOverrideTheLaunch()
    {
        using var env = new FakeAgentEnvironment();
        AgentDefinition claude = AgentCatalog.Find("claude-code")!;
        var c = new AgentContext(Endpoint, env, new AgentDetection(true), env.Root);
        Assert.Null(claude.LaunchWarning(c));
        env.Touch(Path.Combine(env.UserProfile, ".claude", "settings.json"),
            "{ // mine\n \"env\": { \"ANTHROPIC_BASE_URL\": \"https://proxy\", \"FOO\": \"1\" } }");
        Assert.Equal("Your Claude Code settings set ANTHROPIC_BASE_URL; this launch will use that instead.", claude.LaunchWarning(c));
        env.Variables["CLAUDE_CONFIG_DIR"] = Path.Combine(env.Root, "elsewhere");
        Assert.Null(claude.LaunchWarning(c));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("k3y-abcdef")]
    public void CodexRunsItsProfileFile(string? key)
    {
        AgentEndpoint e = Endpoint with { ApiKey = key };
        LaunchPlan p = Plan("codex", e, "0.174.0");
        Assert.Equal("codex --profile directllm", p.CommandLine);
        LaunchFile f = Assert.Single(p.Files);
        Assert.EndsWith(Path.Combine(".codex", "directllm.config.toml"), f.Path);
        Assert.Contains("base_url = \"http://127.0.0.1:3556/v1\"", f.Content);
        Assert.Contains("wire_api = \"responses\"", f.Content);
        Assert.Contains($"experimental_bearer_token = \"{key ?? "directllm"}\"", f.Content);
        if (key is not null)
        {
            Assert.DoesNotContain(key, p.CommandLine);
        }
        // Before profile files, Codex gets the snippet only.
        using var env = new FakeAgentEnvironment();
        var old = new AgentContext(e, env, new AgentDetection(true, "x", "0.120.0"), env.Root);
        Assert.Null(AgentCatalog.Find("codex")!.Launch!(old));
        Assert.Null(AgentCatalog.Find("codex")!.Patch!(old));
    }

    [Fact]
    public void CodexHonoursCodexHome()
    {
        using var env = new FakeAgentEnvironment();
        env.Variables["CODEX_HOME"] = Path.Combine(env.Root, "codex-home");
        Assert.Equal(Path.Combine(env.Root, "codex-home", "directllm.config.toml"), AgentCatalog.CodexProfileFile(env));
    }

    [Fact]
    public void OpencodeOneGetsItsConfigurationInAVariableAndTwoNeedsTheAppliedOne()
    {
        LaunchPlan v1 = Plan("opencode", Endpoint, "1.14.0");
        Assert.Equal("opencode", v1.CommandLine);
        Assert.Contains("\"baseURL\":\"http://127.0.0.1:3556/v1\"", v1.Variables["OPENCODE_CONFIG_CONTENT"]);
        Assert.Contains("\"model\":\"directllm/directllm\"", v1.Variables["OPENCODE_CONFIG_CONTENT"]);
        LaunchPlan v2 = Plan("opencode", Endpoint, "2.4.3");
        Assert.Equal("opencode --model directllm/directllm", v2.CommandLine);
        Assert.Empty(v2.Variables);
        using var env = new FakeAgentEnvironment();
        AgentDefinition opencode = AgentCatalog.Find("opencode")!;
        Assert.True(opencode.LaunchNeedsConfig(new AgentContext(Endpoint, env, new AgentDetection(true, "x", "2.4.3"), env.Root)));
        Assert.False(opencode.LaunchNeedsConfig(new AgentContext(Endpoint, env, new AgentDetection(true, "x", "1.14.0"), env.Root)));
    }

    [Fact]
    public void CrushAndGrok()
    {
        Assert.Equal("crush", Plan("crush", Endpoint).CommandLine);
        LaunchPlan grok = Plan("grok", Endpoint with { ApiKey = "k3y" });
        Assert.Equal("grok --model directllm", grok.CommandLine);
        Assert.Equal("http://127.0.0.1:3556/v1", grok.Variables["GROK_MODELS_BASE_URL"]);
        Assert.Equal("directllm", grok.Variables["GROK_DEFAULT_MODEL"]);
        Assert.Equal("k3y", grok.Variables["XAI_API_KEY"]);
    }

    [Fact]
    public void ArgumentsWithSpacesAreQuoted() =>
        Assert.Equal("\"C:\\Program Files\\x\"", LaunchPlan.Quote(@"C:\Program Files\x"));
}
