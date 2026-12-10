using System.Text.Json;
using System.Text.Json.Serialization;
using DirectLLM.Runtime;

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

    /// <summary>A Hugging Face token for gated repositories, encrypted for the current user (DPAPI), base64.</summary>
    [JsonPropertyName("huggingFaceToken")] public string? HuggingFaceToken { get; set; }

    /// <summary>More folders with models the user already has (scanned like the download folder).</summary>
    [JsonPropertyName("modelFolders")] public List<string> ModelFolders { get; set; } = [];

    /// <summary>The landing screen's "Add a folder with models you already have" was answered or dismissed.</summary>
    [JsonPropertyName("modelFoldersOffered")] public bool ModelFoldersOffered { get; set; }

    /// <summary>"auto", "max" or a number of tokens (<see cref="ContextSize.Parse"/>).</summary>
    [JsonPropertyName("context")] public string Context { get; set; } = "auto";

    /// <summary>The most video memory a load may plan for ("8G"), or null for none.</summary>
    [JsonPropertyName("vramLimit")] public string? VramLimit { get; set; }

    /// <summary>The most RAM a load may count on ("16G"), or null for none.</summary>
    [JsonPropertyName("ramLimit")] public string? RamLimit { get; set; }

    /// <summary>The vision tower (mmproj GGUF) chosen for a model file.</summary>
    [JsonPropertyName("mmproj")] public Dictionary<string, string> Mmproj { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The server's port on 127.0.0.1.</summary>
    [JsonPropertyName("port")] public int Port { get; set; } = DefaultPort;

    public const int DefaultPort = 8080;

    /// <summary>The server's API key, encrypted for the current user (DPAPI), base64; null: no key.</summary>
    [JsonPropertyName("apiKey")] public string? ApiKey { get; set; }

    /// <summary>The server was listening when the app last ran (it starts again).</summary>
    [JsonPropertyName("serverOn")] public bool ServerOn { get; set; }

    /// <summary>Closing the window keeps the app in the tray while the server is on or a download runs.</summary>
    [JsonPropertyName("keepInTray")] public bool KeepInTray { get; set; } = true;

    /// <summary>"Still running in the tray" was shown once.</summary>
    [JsonPropertyName("trayNoticeShown")] public bool TrayNoticeShown { get; set; }

    /// <summary>The folders scanned for models besides the download folder, without duplicates.</summary>
    public IReadOnlyList<string> ScanFolders(string downloadFolder) =>
        ModelFolders.Where(f => !string.Equals(Path.GetFullPath(f).TrimEnd('\\'), Path.GetFullPath(downloadFolder).TrimEnd('\\'),
            StringComparison.OrdinalIgnoreCase)).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();

    /// <summary>The load options for <paramref name="modelPath"/>: context, limits and its mmproj. A value that does
    /// not parse (an edited file) is left at the engine's default.</summary>
    public EngineOptions EngineOptionsFor(string modelPath)
    {
        static long? Size(string? s)
        {
            try
            {
                return string.IsNullOrWhiteSpace(s) ? null : ByteSize.Parse(s) is > 0 and var v ? v : null;
            }
            catch (ArgumentException)
            {
                return null;
            }
        }
        ContextSize context;
        try
        {
            context = ContextSize.Parse(Context ?? "auto");
        }
        catch (ArgumentException)
        {
            context = ContextSize.Auto;
        }
        return new EngineOptions
        {
            Context = context,
            VramLimit = Size(VramLimit),
            RamLimit = Size(RamLimit),
            Mmproj = Mmproj.GetValueOrDefault(modelPath),
        };
    }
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
                s.ModelFolders ??= [];
                s.Context ??= "auto";
                s.Mmproj = new Dictionary<string, string>(s.Mmproj ?? [], StringComparer.OrdinalIgnoreCase);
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
