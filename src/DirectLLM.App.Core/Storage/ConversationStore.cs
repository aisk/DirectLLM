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

    /// <summary>The folder of the conversations' images.</summary>
    public string ImagesDirectory => Path.Combine(Directory, "images");

    /// <summary>The full path of an image of <see cref="StoredMessage.Images"/>.</summary>
    public string ImagePath(string name) => Path.Combine(ImagesDirectory, Path.GetFileName(name));

    /// <summary>Stores an image file's bytes under a name made from their hash (the same image is stored once) and
    /// returns the name. <paramref name="extension"/>: ".png", ".jpg" and the like.</summary>
    public string SaveImage(byte[] bytes, string extension)
    {
        string ext = extension.StartsWith('.') ? extension.ToLowerInvariant() : "." + extension.ToLowerInvariant();
        string name = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes))[..32] + ext;
        string path = ImagePath(name);
        if (!File.Exists(path))
        {
            System.IO.Directory.CreateDirectory(ImagesDirectory);
            AtomicFile.WriteAllBytes(path, bytes);
        }
        return name;
    }

    /// <summary>Deletes the images not named in <paramref name="used"/>.</summary>
    public void PruneImages(IEnumerable<string> used)
    {
        if (!System.IO.Directory.Exists(ImagesDirectory))
        {
            return;
        }
        var keep = new HashSet<string>(used, StringComparer.OrdinalIgnoreCase);
        foreach (string file in System.IO.Directory.EnumerateFiles(ImagesDirectory))
        {
            if (!keep.Contains(Path.GetFileName(file)))
            {
                try
                {
                    File.Delete(file);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                }
            }
        }
    }
}
