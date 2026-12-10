using System.Text.Json;

namespace DirectLLM.App.Storage;

/// <summary>The conversations, one JSON file each in <c>conversations\</c> under the data folder, written whole
/// (<see cref="AtomicFile"/>). A file that does not parse is skipped and left in place.</summary>
public sealed class ConversationStore(string directory)
{
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    public string Directory { get; } = directory;

    /// <summary>Files that could not be read at the last <see cref="LoadAll"/>.</summary>
    public IReadOnlyList<string> Skipped { get; private set; } = [];

    private string PathOf(string id) => Path.Combine(Directory, id + ".json");

    /// <summary>Every conversation, the most recently updated first.</summary>
    public IReadOnlyList<Conversation> LoadAll()
    {
        var list = new List<Conversation>();
        var skipped = new List<string>();
        if (System.IO.Directory.Exists(Directory))
        {
            foreach (string file in System.IO.Directory.EnumerateFiles(Directory, "*.json"))
            {
                try
                {
                    if (JsonSerializer.Deserialize<Conversation>(File.ReadAllText(file), Json) is { } c &&
                        c.Schema <= Conversation.CurrentSchema &&
                        string.Equals(c.Id, Path.GetFileNameWithoutExtension(file), StringComparison.OrdinalIgnoreCase))
                    {
                        c.Messages ??= [];
                        list.Add(c);
                        continue;
                    }
                }
                catch (Exception e) when (e is JsonException or IOException or UnauthorizedAccessException)
                {
                }
                skipped.Add(file);
            }
        }
        Skipped = skipped;
        return list.OrderByDescending(c => c.Updated).ToArray();
    }

    public void Save(Conversation conversation) =>
        AtomicFile.WriteAllText(PathOf(conversation.Id), JsonSerializer.Serialize(conversation, Json));

    public void Delete(string id)
    {
        string path = PathOf(id);
        if (File.Exists(path))
        {
            File.Delete(path);
        }
    }
}
