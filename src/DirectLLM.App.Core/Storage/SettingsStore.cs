using System.Text.Json;
using System.Text.Json.Serialization;

namespace DirectLLM.App.Storage;

/// <summary>The app's settings (<c>settings.json</c>). Unknown fields are ignored and missing ones keep their
/// defaults, so an older or newer file still loads.</summary>
public sealed class AppSettings
{
    /// <summary>The GGUF in use (loaded on first use), or null.</summary>
    [JsonPropertyName("modelInUse")] public string? ModelInUse { get; set; }

    /// <summary>The download folder; null: <c>%USERPROFILE%\DirectLLM\models</c>.</summary>
    [JsonPropertyName("modelsFolder")] public string? ModelsFolder { get; set; }

    /// <summary>GGUF files opened from elsewhere ("Open a GGUF"), most recent first.</summary>
    [JsonPropertyName("openedModels")] public List<string> OpenedModels { get; set; } = [];

    /// <summary>The decode speed of the last turn per model file (tok/s), shown beside the estimate.</summary>
    [JsonPropertyName("measuredSpeed")] public Dictionary<string, double> MeasuredSpeed { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>A Hugging Face mirror; null: <c>HF_ENDPOINT</c> or huggingface.co.</summary>
    [JsonPropertyName("huggingFaceEndpoint")] public string? HuggingFaceEndpoint { get; set; }
}

/// <summary>Loads and saves <see cref="AppSettings"/>. A file that cannot be read gives the defaults; the next save
/// replaces it.</summary>
public sealed class SettingsStore(string path)
{
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    public string Path { get; } = path;

    public AppSettings Load()
    {
        try
        {
            if (File.Exists(Path) && JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(Path), Json) is { } s)
            {
                s.OpenedModels ??= [];
                s.MeasuredSpeed = new Dictionary<string, double>(s.MeasuredSpeed ?? [], StringComparer.OrdinalIgnoreCase);
                return s;
            }
        }
        catch (Exception e) when (e is JsonException or IOException or UnauthorizedAccessException)
        {
        }
        return new AppSettings();
    }

    public void Save(AppSettings settings) => AtomicFile.WriteAllText(Path, JsonSerializer.Serialize(settings, Json));
}
