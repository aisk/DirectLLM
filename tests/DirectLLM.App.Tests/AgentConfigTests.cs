using System.Text;
using System.Text.Json.Nodes;
using DirectLLM.App.Agents;
using DirectLLM.Hosting;
using DirectLLM.App.Agents.Config;

namespace DirectLLM.App.Tests;

/// <summary>The configuration patches (docs/design-app.md 11.4, section 10): golden files per agent under
/// <c>AgentConfigs/&lt;agent&gt;/</c> (<c>&lt;case&gt;.before.*</c> and <c>&lt;case&gt;.after.*</c>; a missing file is the
/// case <c>missing</c>). Each case checks apply(before) = after byte for byte, revert(apply(before)) = before,
/// apply twice = apply once, and that the entry is found again. Set <c>DLLM_UPDATE_GOLDEN=1</c> to rewrite the
/// after files (then read the diff).</summary>
public class AgentConfigTests
{
    private static readonly AgentEndpoint Endpoint = new() { Port = 3556, Window = AgentWindow.For(65_536), Tools = true };

    private static string GoldenDir()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir is not null && !File.Exists(Path.Combine(dir, "DirectLLM.slnx")))
        {
            dir = Path.GetDirectoryName(dir);
        }
        return Path.Combine(dir!, "tests", "DirectLLM.App.Tests", "AgentConfigs");
    }

    /// <summary>The agent's patch built by the catalog, with a detection of <paramref name="version"/>.</summary>
    private static ConfigPatch PatchFor(string agent, string version = "1.0.0", AgentEndpoint? endpoint = null)
    {
        using var env = new FakeAgentEnvironment();
        AgentDefinition def = AgentCatalog.Find(agent)!;
        var context = new AgentContext(endpoint ?? Endpoint, env, new AgentDetection(true, "x", version), Path.Combine(env.Root, "agents"));
        return def.Patch!(context)!;
    }

    public static TheoryData<string, string, string> Cases()
    {
        var data = new TheoryData<string, string, string>();
        foreach ((string agent, string folder, string version, string ext) in new[]
        {
            ("opencode", "opencode", "1.14.0", ".jsonc"), ("opencode", "opencode2", "2.4.3", ".jsonc"), ("crush", "crush", "0.105.0", ".json"),
            ("kilo-code", "kilo-code", "1.0.0", ".jsonc"), ("zed", "zed", "1.0.0", ".json"), ("grok", "grok", "1.0.106", ".toml"),
            ("codex", "codex", "0.174.0", ".toml"),
        })
        {
            string dir = Path.Combine(GoldenDir(), folder);
            data.Add(agent + "@" + version, folder, "missing" + ext);
            foreach (string before in Directory.Exists(dir) ? Directory.GetFiles(dir, "*.before.*") : [])
            {
                data.Add(agent + "@" + version, folder, Path.GetFileName(before));
            }
        }
        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void GoldenFiles(string agentAtVersion, string folder, string beforeFile)
    {
        string[] parts = agentAtVersion.Split('@');
        ConfigPatch patch = PatchFor(parts[0], parts[1]);
        string dir = Path.Combine(GoldenDir(), folder);
        string? before = beforeFile.StartsWith("missing", StringComparison.Ordinal) ? null : File.ReadAllText(Path.Combine(dir, beforeFile));
        string afterFile = Path.Combine(dir, beforeFile.Replace(".before.", ".after.").Replace("missing.", "missing.after."));

        string after = patch.Apply(before);
        if (Environment.GetEnvironmentVariable("DLLM_UPDATE_GOLDEN") == "1")
        {
            File.WriteAllText(afterFile, after);
        }
        Assert.Equal(File.ReadAllText(afterFile), after);
        Assert.Equal(after, patch.Apply(after));
        Assert.NotNull(patch.Entry(after));
        Assert.Null(patch.Entry(before));
        string? reverted = patch.Revert(after, createdFile: before is null, patch.CreatedParents(before));
        if (before is null)
        {
            Assert.Null(reverted);
        }
        else
        {
            Assert.Equal(before, reverted); // byte for byte, a file without a final line break too
        }
    }

    [Theory]
    [InlineData("empty-object.before.json")]
    [InlineData("crlf.before.json")]
    [InlineData("tabs-trailing-comma.before.json")]
    [InlineData("comments.before.json")]
    public void JsonEditsKeepEverythingOutsideTheEntry(string file)
    {
        string before = File.ReadAllText(Path.Combine(GoldenDir(), "json", file));
        var value = new JsonObject { ["options"] = new JsonObject { ["baseURL"] = "http://127.0.0.1:3556/v1" } };
        string after = JsoncEditor.Set(before, ["provider"], "directllm", value, out int created);
        string again = JsoncEditor.Set(after, ["provider"], "directllm", value, out _);
        Assert.Equal(after, again);
        Assert.Equal(before, JsoncEditor.Remove(after, ["provider"], "directllm", created));
        Assert.Equal(value.ToJsonString(), JsonNode.Parse(JsoncEditor.Get(after, ["provider"], "directllm")!)!.ToJsonString());
        // The file's line endings and indentation are used.
        Assert.Equal(before.Contains("\r\n"), after.Contains("\r\n"));
        Assert.Equal(before.Contains('\t'), after.Contains('\t'));
        if (before.Contains("\r\n"))
        {
            Assert.DoesNotContain("\n", after.Replace("\r\n", ""));
        }
    }

    [Fact]
    public void AnEntryWrittenForAnotherPortIsReplacedInPlace()
    {
        string before = File.ReadAllText(Path.Combine(GoldenDir(), "json", "other-port.before.json"));
        string after = JsoncEditor.Set(before, ["provider"], "directllm", new JsonObject { ["port"] = 3556 }, out int created);
        Assert.Equal(0, created);
        Assert.Equal(before.Replace("{ \"options\": { \"baseURL\": \"http://127.0.0.1:8080/v1\" } }", "{\n      \"port\": 3556\n    }"), after);
        Assert.Contains("\"zzz\": {}", after);
    }

    [Theory]
    [InlineData("{ \"a\": ")]
    [InlineData("[1, 2]")]
    [InlineData("{ \"provider\": 3 }")]
    [InlineData("{ \"a\": 1 } { }")]
    public void AFileThatDoesNotParseIsRefused(string text) =>
        Assert.Throws<FormatException>(() => JsoncEditor.Set(text, ["provider"], "directllm", new JsonObject(), out _));

    [Fact]
    public void MarkedBlocksAreAppendedReplacedAndRemoved()
    {
        string before = "a = 1\n";
        string after = MarkedBlock.Set(before, "x = 2");
        Assert.Equal("a = 1\n\n# >>> DirectLLM >>>\nx = 2\n# <<< DirectLLM <<<\n", after);
        Assert.Equal("x = 2", MarkedBlock.Get(after));
        string replaced = MarkedBlock.Set(after, "x = 3\ny = 4");
        Assert.Equal("a = 1\n\n# >>> DirectLLM >>>\nx = 3\ny = 4\n# <<< DirectLLM <<<\n", replaced);
        Assert.Equal(before, MarkedBlock.Remove(replaced));
        Assert.Equal("# >>> DirectLLM >>>\r\nx\r\n# <<< DirectLLM <<<\r\n", MarkedBlock.Set("", "x").Replace("\n", "\r\n"));
        Assert.Equal("", MarkedBlock.Remove(MarkedBlock.Set(null, "x")));
        // Text after the block (the user added more) stays.
        string later = after + "b = 5\n";
        Assert.Equal("a = 1\nb = 5\n", MarkedBlock.Remove(later));
    }

    [Theory]
    [InlineData("\n")]
    [InlineData("\r\n")]
    public void AMarkedBlockInAFileWithoutAFinalLineBreakRevertsByteForByte(string nl)
    {
        string before = $"a = 1{nl}b = 2";
        string after = MarkedBlock.Set(before, "x = 2");
        Assert.Equal($"a = 1{nl}b = 2{nl}# >>> DirectLLM >>>{nl}x = 2{nl}# <<< DirectLLM <<<{nl}", after);
        Assert.Equal(before, MarkedBlock.Remove(after));
        Assert.Equal(before, MarkedBlock.Remove(MarkedBlock.Set(after, "x = 3\ny = 4")));
        // A blank line the file had before the block stays.
        Assert.Equal($"a = 1{nl}{nl}", MarkedBlock.Remove(MarkedBlock.Set($"a = 1{nl}{nl}", "x")));
    }

    [Fact]
    public void TheDiffShowsTheChangedLinesWithContext()
    {
        string before = string.Join("\n", Enumerable.Range(1, 20).Select(i => $"line {i}")) + "\n";
        string after = before.Replace("line 10\n", "line 10\nnew line\n");
        IReadOnlyList<DiffLine> diff = LineDiff.Compute(before, after);
        Assert.Equal(["  …", "  line 8", "  line 9", "  line 10", "+ new line", "  line 11", "  line 12", "  line 13", "  …"],
            diff.Select(d => d.ToString()).ToArray());
        Assert.All(LineDiff.Compute(null, "a\nb\n"), d => Assert.Equal('+', d.Kind));
    }

    // ---- The store: backups, the manifest, states, refusals ----

    private static (AppliedConfigStore Store, ManualClock Clock, string File) Store(TempDir dir)
    {
        var clock = new ManualClock(new DateTimeOffset(2026, 12, 13, 10, 0, 0, TimeSpan.Zero));
        return (new AppliedConfigStore(Path.Combine(dir.Path, "agents"), clock), clock, Path.Combine(dir.Path, "home", "opencode.json"));
    }

    private static JsonEntryPatch Opencode(string file, AgentEndpoint? e = null) =>
        new(file, ["provider"], "directllm", AgentCatalog.OpencodeProvider(e ?? Endpoint));

    [Fact]
    public void ApplyBacksUpWritesAndRecordsThenRevertRestoresTheFile()
    {
        using var dir = new TempDir();
        var (store, clock, file) = Store(dir);
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        string original = "{\n  // mine\n  \"model\": \"x\"\n}\n";
        File.WriteAllBytes(file, [0xEF, 0xBB, 0xBF, .. Encoding.UTF8.GetBytes(original)]);
        JsonEntryPatch patch = Opencode(file);

        ConfigPreview preview = store.PreviewApply("opencode", "opencode", patch, s => s, hasKey: false);
        Assert.True(preview.CanApply);
        Assert.Null(preview.Warning);
        Assert.Contains(preview.Diff, d => d.Kind == '+' && d.Text.Contains("\"directllm\""));
        Assert.Equal(original, File.ReadAllText(file)); // nothing is written before Apply
        store.Apply(preview, Endpoint);

        AppliedConfig record = Assert.Single(store.Records);
        Assert.True(File.Exists(record.Backup));
        Assert.Equal([0xEF, 0xBB, 0xBF, .. Encoding.UTF8.GetBytes(original)], File.ReadAllBytes(record.Backup!));
        Assert.Equal(new byte[] { 0xEF, 0xBB, 0xBF }, File.ReadAllBytes(file)[..3]); // the BOM stays
        Assert.Equal(ConfigState.Applied, store.State("opencode", patch));
        Assert.Equal(3556, record.Port);

        // The port changes: out of date; Update writes it again, keeping the first backup.
        JsonEntryPatch moved = Opencode(file, Endpoint with { Port = 4000 });
        Assert.Equal(ConfigState.OutOfDate, store.State("opencode", moved));
        clock.Advance(TimeSpan.FromSeconds(5));
        store.Apply(store.PreviewApply("opencode", "opencode", moved, s => s, false), Endpoint with { Port = 4000 });
        Assert.Equal(record.Backup, store.Find("opencode")!.Backup);
        Assert.Equal(ConfigState.Applied, store.State("opencode", moved));

        // Revert removes the entry; the file is back to the original bytes.
        ConfigPreview revert = store.PreviewRevert("opencode", "opencode", moved, s => s)!;
        Assert.True(revert.CanRestoreBackup);
        store.Revert(revert);
        Assert.Equal([0xEF, 0xBB, 0xBF, .. Encoding.UTF8.GetBytes(original)], File.ReadAllBytes(file));
        Assert.Empty(store.Records);
    }

    [Fact]
    public void AFileTheAppCreatedIsDeletedOnRevert()
    {
        using var dir = new TempDir();
        var (store, _, file) = Store(dir);
        JsonEntryPatch patch = Opencode(file);
        ConfigPreview preview = store.PreviewApply("opencode", "opencode", patch, s => s, hasKey: true);
        Assert.Contains("no backup", preview.Sentence);
        Assert.Contains("in clear", preview.Warning);
        store.Apply(preview, Endpoint);
        Assert.Null(store.Find("opencode")!.Backup);
        ConfigPreview revert = store.PreviewRevert("opencode", "opencode", patch, s => s)!;
        Assert.Null(revert.After);
        store.Revert(revert);
        Assert.False(File.Exists(file));
    }

    [Fact]
    public void EditsAreDetectedAndRemovalDropsTheRecord()
    {
        using var dir = new TempDir();
        var (store, _, file) = Store(dir);
        JsonEntryPatch patch = Opencode(file);
        store.Apply(store.PreviewApply("opencode", "opencode", patch, s => s, false), Endpoint);
        File.WriteAllText(file, File.ReadAllText(file).Replace("DirectLLM (local model)", "My local model"));
        Assert.Equal(ConfigState.Modified, store.State("opencode", patch));
        Assert.Contains("edited", store.PreviewRevert("opencode", "opencode", patch, s => s)!.Warning);
        Assert.Contains("edited", store.PreviewApply("opencode", "opencode", patch, s => s, false).Warning);
        File.WriteAllText(file, "{}\n");
        Assert.Equal(ConfigState.None, store.State("opencode", patch));
        Assert.Empty(store.Records);
    }

    [Fact]
    public void RefusalsWriteNothing()
    {
        using var dir = new TempDir();
        var (store, _, file) = Store(dir);
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        File.WriteAllText(file, "{ not json");
        ConfigPreview broken = store.PreviewApply("opencode", "opencode", Opencode(file), s => s, false);
        Assert.False(broken.CanApply);
        Assert.Contains("snippet", broken.Refusal);

        // An entry the app has no record of: shown, and Apply replaces it after the warning.
        File.WriteAllText(file, "{ \"provider\": { \"directllm\": {} } }");
        Assert.Contains("did not write", store.PreviewApply("opencode", "opencode", Opencode(file), s => s, false).Warning);

        // Read-only.
        File.SetAttributes(file, FileAttributes.ReadOnly);
        try
        {
            Assert.Contains("read-only", store.PreviewApply("opencode", "opencode", Opencode(file), s => s, false).Refusal);
        }
        finally
        {
            File.SetAttributes(file, FileAttributes.Normal);
        }

        // Changed on disk while the preview was open.
        ConfigPreview preview = store.PreviewApply("opencode", "opencode", Opencode(file), s => s, false);
        File.WriteAllText(file, "{ \"other\": 1 }");
        Assert.Throws<ConfigChangedException>(() => store.Apply(preview, Endpoint));
        Assert.Equal("{ \"other\": 1 }", File.ReadAllText(file));
        Assert.Empty(store.Records);
    }

    [Fact]
    public void FiveBackupsAreKeptPerFile()
    {
        using var dir = new TempDir();
        var (store, clock, file) = Store(dir);
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        File.WriteAllText(file, "{}");
        for (int i = 0; i < 8; i++)
        {
            clock.Advance(TimeSpan.FromMinutes(1));
            store.Apply(store.PreviewApply("opencode", "opencode", Opencode(file, Endpoint with { Port = 4000 + i }), s => s, false),
                Endpoint with { Port = 4000 + i });
        }
        string[] backups = Directory.GetFiles(Path.Combine(store.BackupsDir, "opencode"));
        // The last five, plus the first one (the file before DirectLLM), which Restore needs.
        Assert.Equal(6, backups.Length);
        Assert.Contains(store.Find("opencode")!.Backup, backups);
        Assert.Equal("{}", File.ReadAllText(store.Find("opencode")!.Backup!));
    }

    [Fact]
    public void RestoreTheBackupGivesBackTheOriginalBytes()
    {
        using var dir = new TempDir();
        var (store, _, file) = Store(dir);
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        File.WriteAllText(file, "{ }"); // the inverse patch would give {} back; the backup gives "{ }"
        JsonEntryPatch patch = Opencode(file);
        store.Apply(store.PreviewApply("opencode", "opencode", patch, s => s, false), Endpoint);
        ConfigPreview revert = store.PreviewRevert("opencode", "opencode", patch, s => s)!;
        Assert.True(revert.CanRestoreBackup);
        store.Revert(revert, restoreBackup: true);
        Assert.Equal("{ }", File.ReadAllText(file));
    }

    [Fact]
    public void TheKeyIsMaskedInThePreview()
    {
        using var dir = new TempDir();
        var (store, _, file) = Store(dir);
        AgentEndpoint keyed = Endpoint with { ApiKey = "secret-key-1234" };
        ConfigPreview preview = store.PreviewApply("opencode", "opencode", Opencode(file, keyed), keyed.Mask, hasKey: true);
        Assert.DoesNotContain("secret-key", preview.DiffText);
        Assert.Contains("••••••••1234", preview.DiffText);
        Assert.Contains("secret-key-1234", preview.After); // the file gets the key in clear
    }
}
