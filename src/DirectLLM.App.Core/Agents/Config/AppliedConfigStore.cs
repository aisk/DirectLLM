using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents.Config;

/// <summary>One configuration the app wrote (<c>agents\applied.json</c>, docs/design-app.md 11.5): the file, the
/// entry as written, the file's hashes before and after, the backup, and the endpoint values it was written for.</summary>
public sealed record AppliedConfig
{
    [JsonPropertyName("agent")] public required string Agent { get; init; }
    [JsonPropertyName("file")] public required string File { get; init; }
    [JsonPropertyName("kind")] public PatchKind Kind { get; init; }
    [JsonPropertyName("entry")] public required string Entry { get; init; }
    [JsonPropertyName("hashBefore")] public string? HashBefore { get; init; }
    [JsonPropertyName("hashAfter")] public required string HashAfter { get; init; }

    /// <summary>The backup of the file before the first write; null: the file did not exist.</summary>
    [JsonPropertyName("backup")] public string? Backup { get; init; }

    [JsonPropertyName("createdParents")] public int CreatedParents { get; init; }
    [JsonPropertyName("port")] public int Port { get; init; }
    [JsonPropertyName("hasKey")] public bool HasKey { get; init; }
    /// <summary>The server's context the entry was written for.</summary>
    [JsonPropertyName("context")] public int Context { get; init; }

    /// <summary>The window and output limit the entry tells the agent (<see cref="Hosting.AgentWindow"/>); 0 in
    /// records written before they were kept.</summary>
    [JsonPropertyName("window")] public int Window { get; init; }

    [JsonPropertyName("output")] public int Output { get; init; }

    [JsonPropertyName("time")] public DateTimeOffset Time { get; init; }
}

/// <summary>Where an agent's configuration stands.</summary>
public enum ConfigState
{
    /// <summary>Nothing applied.</summary>
    None,

    /// <summary>The entry is in the file as written and the values are current.</summary>
    Applied,

    /// <summary>The port, the key or the context changed since: Update writes it again.</summary>
    OutOfDate,

    /// <summary>The entry is there but differs from what the app wrote: the user edited it.</summary>
    Modified,
}

/// <summary>The preview dialog's content (docs/design-app.md 11.4, rule 3): the file, a diff of before and after
/// (the key masked), the backup, what Revert will do, or why nothing can be written.</summary>
public sealed record ConfigPreview
{
    public required string Agent { get; init; }
    public required string AgentName { get; init; }
    public required string File { get; init; }
    public required ConfigPatch Patch { get; init; }

    /// <summary>The file's text now (null: missing) and after (null: deleted).</summary>
    public string? Before { get; init; }

    public string? After { get; init; }
    public IReadOnlyList<DiffLine> Diff { get; init; } = [];

    /// <summary>The hash of the file when the preview was built: a file changed since is not written.</summary>
    public string? BeforeHash { get; init; }

    public bool IsRevert { get; init; }

    /// <summary>The sentence under the diff: where the backup goes and what Revert will do.</summary>
    public string Sentence { get; init; } = "";

    /// <summary>Something to read before confirming (the key in clear in the file, an unrecorded entry), or null.</summary>
    public string? Warning { get; init; }

    /// <summary>Why nothing can be written (the file does not parse, is read-only), or null.</summary>
    public string? Refusal { get; init; }

    /// <summary>Revert can give back the backup's bytes instead (the file still has the exact bytes the app wrote).</summary>
    public bool CanRestoreBackup { get; init; }

    public bool CanApply => Refusal is null;

    public string DiffText => string.Join("\n", Diff.Select(d => d.ToString()));
}

/// <summary>The file changed on disk while its preview was open: nothing was written.</summary>
public sealed class ConfigChangedException(string file)
    : IOException(Loc.Format("Agents_Config_ChangedMeanwhile", file));

/// <summary>Writes and reverts agents' configurations (docs/design-app.md 11.4, 11.5): previews first, a backup
/// before each write (the last five per file), the write through <see cref="AtomicFile"/>, and the manifest that the
/// cards' states and Revert come from. A file's encoding and its UTF-8 byte-order mark are kept.</summary>
public sealed class AppliedConfigStore(string agentsDir, IClock clock)
{
    public const int BackupsPerFile = 5;

    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true, Converters = { new JsonStringEnumConverter() } };

    private static readonly byte[] Bom = [0xEF, 0xBB, 0xBF];

    public string AgentsDir { get; } = agentsDir;
    public string ManifestFile => Path.Combine(AgentsDir, "applied.json");
    public string BackupsDir => Path.Combine(AgentsDir, "backups");

    public IReadOnlyList<AppliedConfig> Records => Load();

    public AppliedConfig? Find(string agent) => Load().FirstOrDefault(r => r.Agent == agent);

    /// <summary>The state of <paramref name="agent"/>'s configuration against what <paramref name="current"/> (built
    /// from today's endpoint) would write. A record whose entry the user removed is dropped.</summary>
    public ConfigState State(string agent, ConfigPatch current)
    {
        if (Find(agent) is not { } record)
        {
            return ConfigState.None;
        }
        string? text = ReadText(record.File, out _);
        string? entry = current.Entry(text);
        if (entry is null)
        {
            Save([.. Load().Where(r => r.Agent != agent)]);
            return ConfigState.None;
        }
        if (entry != record.Entry)
        {
            return ConfigState.Modified;
        }
        string? wouldBe;
        try
        {
            wouldBe = current.Entry(current.Apply(text));
        }
        catch (FormatException)
        {
            return ConfigState.Applied;
        }
        return wouldBe == record.Entry ? ConfigState.Applied : ConfigState.OutOfDate;
    }

    /// <summary>The preview of writing <paramref name="patch"/>. <paramref name="mask"/> hides the key in the diff;
    /// <paramref name="hasKey"/> adds the note that the key is written in clear.</summary>
    public ConfigPreview PreviewApply(string agent, string agentName, ConfigPatch patch, Func<string, string> mask, bool hasKey)
    {
        string? before = ReadText(patch.File, out bool readOnly);
        var preview = new ConfigPreview
        {
            Agent = agent, AgentName = agentName, File = patch.File, Patch = patch, Before = before, BeforeHash = Hash(patch.File),
        };
        if (readOnly)
        {
            return preview with { Refusal = Loc.Format("Agents_Config_ApplyReadOnly", patch.File) };
        }
        string after;
        try
        {
            after = patch.Apply(before);
        }
        catch (FormatException e)
        {
            return preview with { Refusal = patch.Kind == PatchKind.JsonEntry
                ? Loc.Format("Agents_Config_ApplyUnreadableJson", patch.File, e.Message)
                : Loc.Format("Agents_Config_ApplyUnreadableText", patch.File, e.Message) };
        }
        AppliedConfig? record = Find(agent);
        string? warning = null;
        if (patch.Entry(before) is { } existing && (record is null || (existing != record.Entry && record.File == patch.File)))
        {
            warning = record is null
                ? Loc.Format("Agents_Config_ApplyForeignEntry", patch.What)
                : Loc.Format("Agents_Config_ApplyEditedEntry", patch.What);
        }
        if (hasKey)
        {
            string clear = Loc.Get("Agents_Config_KeyInClear");
            warning = warning is null ? clear : Loc.Format("Agents_TwoSentences", warning, clear);
        }
                return preview with
        {
            After = after,
            Diff = LineDiff.Compute(mask(before ?? ""), mask(after)),
            Warning = warning,
            Sentence = before is null
                ? Loc.Format("Agents_Config_ApplySentenceNewFile", patch.What)
                : Loc.Format("Agents_Config_ApplySentence", BackupsDir, patch.What),
        };
    }

    /// <summary>Writes <paramref name="preview"/>: refuses a file changed since the preview, backs it up, writes it
    /// atomically and records it with <paramref name="endpoint"/>'s values.</summary>
    public void Apply(ConfigPreview preview, AgentEndpoint endpoint)
    {
        if (!preview.CanApply || preview.After is null)
        {
            throw new InvalidOperationException(preview.Refusal ?? Loc.Get("Agents_Config_NothingToWrite"));
        }
        if (Hash(preview.File) != preview.BeforeHash)
        {
            throw new ConfigChangedException(preview.File);
        }
        AppliedConfig? old = Find(preview.Agent);
        bool continuing = old is not null && string.Equals(old.File, preview.File, StringComparison.OrdinalIgnoreCase);
        string? backup = preview.Before is null ? null : BackUp(preview.Agent, preview.File);
        Write(preview.File, preview.After, HasBom(preview.File));
        var record = new AppliedConfig
        {
            Agent = preview.Agent,
            File = preview.File,
            Kind = preview.Patch.Kind,
            Entry = preview.Patch.Entry(preview.After) ?? "",
            // The first write's backup and hash stay: Revert and Restore go back to the file before DirectLLM.
            HashBefore = continuing ? old!.HashBefore : preview.BeforeHash,
            Backup = continuing ? old!.Backup : backup,
            CreatedParents = continuing ? old!.CreatedParents : preview.Patch.CreatedParents(preview.Before),
            HashAfter = Hash(preview.File)!,
            Port = endpoint.Port,
            HasKey = endpoint.HasKey,
            Context = endpoint.Window.Context,
            Window = endpoint.Window.Advertised,
            Output = endpoint.Window.Output,
            Time = clock.Now,
        };
        Save([.. Load().Where(r => r.Agent != preview.Agent), record]);
    }

    /// <summary>The preview of removing <paramref name="agent"/>'s entry (with <paramref name="patch"/>'s path and
    /// name), or null when nothing is recorded.</summary>
    public ConfigPreview? PreviewRevert(string agent, string agentName, ConfigPatch patch, Func<string, string> mask)
    {
        if (Find(agent) is not { } record)
        {
            return null;
        }
        string? before = ReadText(record.File, out bool readOnly);
        var preview = new ConfigPreview
        {
            Agent = agent, AgentName = agentName, File = record.File, Patch = patch, Before = before, BeforeHash = Hash(record.File), IsRevert = true,
        };
        if (before is null)
        {
            return preview with { Refusal = Loc.Get("Agents_Config_RevertGone") };
        }
        if (readOnly)
        {
            return preview with { Refusal = Loc.Format("Agents_Config_RevertReadOnly", record.File) };
        }
        string? after;
        try
        {
            after = patch.Revert(before, record.Backup is null, record.CreatedParents);
        }
        catch (FormatException e)
        {
            return preview with { Refusal = Loc.Format("Agents_Config_RevertUnreadable", record.File, e.Message) };
        }
        bool untouched = preview.BeforeHash == record.HashAfter;
        bool edited = patch.Entry(before) is { } entry && entry != record.Entry;
        return preview with
        {
            After = after,
            Diff = LineDiff.Compute(mask(before), mask(after ?? "")),
            Warning = edited ? Loc.Get("Agents_Config_RevertEdited") : null,
            CanRestoreBackup = untouched && record.Backup is not null && File.Exists(record.Backup),
            Sentence = after is null
                ? Loc.Get("Agents_Config_RevertSentenceDelete")
                : Loc.Format("Agents_Config_RevertSentence", patch.What, BackupsDir),
        };
    }

    /// <summary>Writes a revert preview (or, with <paramref name="restoreBackup"/>, puts the backup's bytes back) and
    /// drops the record.</summary>
    public void Revert(ConfigPreview preview, bool restoreBackup = false)
    {
        AppliedConfig record = Find(preview.Agent) ?? throw new InvalidOperationException("Nothing is recorded for " + preview.AgentName);
        if (Hash(preview.File) != preview.BeforeHash)
        {
            throw new ConfigChangedException(preview.File);
        }
        if (restoreBackup && record.Backup is { } saved)
        {
            AtomicFile.WriteAllBytes(record.File, File.ReadAllBytes(saved));
        }
        else if (preview.After is null)
        {
            File.Delete(record.File);
        }
        else
        {
            BackUp(preview.Agent, record.File);
            Write(record.File, preview.After, HasBom(record.File));
        }
        Save([.. Load().Where(r => r.Agent != preview.Agent)]);
    }

    /// <summary>Copies <paramref name="file"/> to <c>backups\&lt;agent&gt;\&lt;yyyyMMdd-HHmmss&gt;-&lt;name&gt;</c> and keeps
    /// the last <see cref="BackupsPerFile"/> of that file.</summary>
    private string BackUp(string agent, string file)
    {
        string dir = Path.Combine(BackupsDir, agent);
        Directory.CreateDirectory(dir);
        string name = Path.GetFileName(file);
        string stamp = clock.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture);
        string path = Path.Combine(dir, $"{stamp}-{name}");
        for (int n = 2; File.Exists(path); n++)
        {
            path = Path.Combine(dir, $"{stamp}-{n}-{name}");
        }
        File.Copy(file, path);
        AppliedConfig? record = Find(agent);
        foreach (string old in Directory.GetFiles(dir, "*-" + name).Order(StringComparer.Ordinal).Reverse().Skip(BackupsPerFile))
        {
            if (!string.Equals(old, record?.Backup, StringComparison.OrdinalIgnoreCase))
            {
                File.Delete(old);
            }
        }
        return path;
    }

    /// <summary>The file's text (a UTF-8 byte-order mark dropped), or null when it does not exist.</summary>
    private static string? ReadText(string file, out bool readOnly)
    {
        readOnly = false;
        if (!File.Exists(file))
        {
            return null;
        }
        readOnly = new FileInfo(file).IsReadOnly;
        byte[] bytes = File.ReadAllBytes(file);
        return bytes.AsSpan().StartsWith(Bom) ? Encoding.UTF8.GetString(bytes, 3, bytes.Length - 3) : Encoding.UTF8.GetString(bytes);
    }

    private static bool HasBom(string file)
    {
        if (!File.Exists(file))
        {
            return false;
        }
        using FileStream s = File.OpenRead(file);
        Span<byte> head = stackalloc byte[3];
        return s.Read(head) == 3 && head.SequenceEqual(Bom);
    }

    private static void Write(string file, string text, bool bom)
    {
        byte[] body = Encoding.UTF8.GetBytes(text);
        AtomicFile.WriteAllBytes(file, bom ? [.. Bom, .. body] : body);
    }

    /// <summary>The SHA-256 of the file's bytes, or null when it does not exist.</summary>
    public static string? Hash(string file) => File.Exists(file) ? Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(file))) : null;

    private List<AppliedConfig> Load()
    {
        try
        {
            return File.Exists(ManifestFile) ? JsonSerializer.Deserialize<List<AppliedConfig>>(File.ReadAllText(ManifestFile), Json) ?? [] : [];
        }
        catch (Exception e) when (e is JsonException or IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    private void Save(List<AppliedConfig> records) => AtomicFile.WriteAllText(ManifestFile, JsonSerializer.Serialize(records, Json));
}
