using System.Text.Json.Nodes;
using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents.Config;

/// <summary>The three kinds of persistent configuration (docs/design-app.md 11.4).</summary>
public enum PatchKind
{
    /// <summary>A file that is ours alone, named <c>directllm.*</c>.</summary>
    OwnedFile,

    /// <summary>One property named <c>directllm</c> at a fixed path of a JSON or JSONC file.</summary>
    JsonEntry,

    /// <summary>A block between DirectLLM markers in a <c>#</c>-comment text file.</summary>
    MarkedBlock,
}

/// <summary>An agent's persistent configuration: one named entry in one file. <see cref="Apply"/> and
/// <see cref="Revert"/> are pure text functions, so the golden tests check them without touching a disk;
/// <see cref="AppliedConfigStore"/> does the reading, the backups and the writes.</summary>
public abstract class ConfigPatch(string file)
{
    public string File { get; } = file;

    public abstract PatchKind Kind { get; }

    /// <summary>The file with the entry (<paramref name="before"/> null: the file does not exist). Throws
    /// <see cref="FormatException"/> when the file does not parse.</summary>
    public abstract string Apply(string? before);

    /// <summary>The file without the entry; null deletes the file (it was created by <see cref="Apply"/> and holds
    /// nothing else). <paramref name="createdFile"/>: the file did not exist before the first apply.</summary>
    public abstract string? Revert(string current, bool createdFile, int createdParents = 0);

    /// <summary>The entry as it is in <paramref name="text"/>, or null when it is not there.</summary>
    public abstract string? Entry(string? text);

    /// <summary>How many objects on the path <see cref="Apply"/> created for <paramref name="before"/>.</summary>
    public virtual int CreatedParents(string? before) => 0;

    /// <summary>What the entry is, for the dialog: "the directllm entry in providers".</summary>
    public abstract string What { get; }
}

/// <summary>A file of ours (Codex's profile file): written whole, deleted on revert.</summary>
public sealed class OwnedFilePatch(string file, string content) : ConfigPatch(file)
{
    public string Content { get; } = content;

    public override PatchKind Kind => PatchKind.OwnedFile;

    public override string Apply(string? before) => Content;

    public override string? Revert(string current, bool createdFile, int createdParents = 0) => null;

    public override string? Entry(string? text) => text;

    public override string What => Loc.Format("Agents_What_File", Path.GetFileName(File));
}

/// <summary>A <c>directllm</c> property at <paramref name="path"/> of a JSON or JSONC file (<see cref="JsoncEditor"/>).</summary>
public sealed class JsonEntryPatch(string file, IReadOnlyList<string> path, string name, JsonNode value) : ConfigPatch(file)
{
    public IReadOnlyList<string> Path { get; } = path;
    public string Name { get; } = name;
    public JsonNode Value { get; } = value;

    public override PatchKind Kind => PatchKind.JsonEntry;

    public override string Apply(string? before) => JsoncEditor.Set(before ?? "", Path, Name, Value, out _);

    public override int CreatedParents(string? before)
    {
        JsoncEditor.Set(before ?? "", Path, Name, Value, out int created);
        return created;
    }

    public override string? Revert(string current, bool createdFile, int createdParents = 0)
    {
        string text = JsoncEditor.Remove(current, Path, Name, createdParents);
        return createdFile && JsoncEditor.IsEmptyObject(text) ? null : text;
    }

    public override string? Entry(string? text) => JsoncEditor.Get(text, Path, Name);

    public override string What => Loc.Format("Agents_What_Entry", Name, string.Join(".", Path));
}

/// <summary>A DirectLLM block in a <c>#</c>-comment text file (<see cref="MarkedBlock"/>): Grok Build's
/// <c>config.toml</c>.</summary>
public sealed class MarkedBlockPatch(string file, string body) : ConfigPatch(file)
{
    public string Body { get; } = body;

    public override PatchKind Kind => PatchKind.MarkedBlock;

    public override string Apply(string? before) => MarkedBlock.Set(before, Body);

    public override string? Revert(string current, bool createdFile, int createdParents = 0)
    {
        string text = MarkedBlock.Remove(current);
        return createdFile && text.Trim().Length == 0 ? null : text;
    }

    public override string? Entry(string? text) => MarkedBlock.Get(text);

    public override string What => Loc.Get("Agents_What_Block");
}
