using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.App.Storage;

/// <summary>The app's settings (<c>settings.json</c>). Unknown fields are ignored and missing ones keep their
/// defaults, so an older or newer file still loads. The download folder and the model folders are
/// <see cref="ModelLocations"/>'s, which <see cref="SettingsStore"/> keeps in the file <c>dllm</c> shares.</summary>
public sealed class AppSettings
{
    /// <summary>The GGUF in use (loaded on first use), or null.</summary>
    [JsonPropertyName("modelInUse")] public string? ModelInUse { get; set; }

    /// <summary>The download folder; null: <see cref="ModelLocations.DefaultRoot"/>.</summary>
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

    /// <summary>The model options (context, device, threads, limits, speculation, debug keys), applied at the next
    /// load; the same fields and mapping as <c>dllm</c>'s flags.</summary>
    [JsonPropertyName("load")] public LoadSettings Load { get; set; } = new();

    /// <summary>The vision tower (mmproj GGUF) chosen for a model file.</summary>
    [JsonPropertyName("mmproj")] public Dictionary<string, string> Mmproj { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The server's port on 127.0.0.1.</summary>
    [JsonPropertyName("port")] public int Port { get; set; } = DefaultPort;

    public const int DefaultPort = 3556;

    /// <summary>The server's API key, encrypted for the current user (DPAPI), base64; null: no key.</summary>
    [JsonPropertyName("apiKey")] public string? ApiKey { get; set; }

    /// <summary>The server was listening when the app last ran (it starts again).</summary>
    [JsonPropertyName("serverOn")] public bool ServerOn { get; set; }

    /// <summary>Closing the window keeps the app in the tray while the server is on or a download runs.</summary>
    [JsonPropertyName("keepInTray")] public bool KeepInTray { get; set; } = true;

    /// <summary>Chat answers may use the built-in tools (the clock, the calculator), with models whose template takes
    /// tool calls.</summary>
    [JsonPropertyName("toolsEnabled")] public bool ToolsEnabled { get; set; } = true;

    /// <summary>With <see cref="ToolsEnabled"/>, the model may also fetch web pages (<c>fetch_url</c>).</summary>
    [JsonPropertyName("webFetchEnabled")] public bool WebFetchEnabled { get; set; } = true;

    /// <summary>Starting the server also loads the model in use (off: the first request loads it).</summary>
    [JsonPropertyName("loadOnServerStart")] public bool LoadOnServerStart { get; set; }

    /// <summary>Unload the model after this many idle minutes; 0: never.</summary>
    [JsonPropertyName("idleUnloadMinutes")] public int IdleUnloadMinutes { get; set; }

    /// <summary>The server listens on every interface (::) instead of 127.0.0.1, with an API key required.</summary>
    [JsonPropertyName("networkAccess")] public bool NetworkAccess { get; set; }

    /// <summary>The folders agents were launched in, most recent first (at most ten).</summary>
    [JsonPropertyName("agentFolders")] public List<string> AgentFolders { get; set; } = [];

    /// <summary>The agents launched from the window and the folder of their last launch, most recent first (the
    /// tray's Launch entries).</summary>
    [JsonPropertyName("launchedAgents")] public List<LaunchedAgent> LaunchedAgents { get; set; } = [];

    /// <summary>The UI language's tag (<see cref="Localization.AppLanguages"/>), or null for the Windows display
    /// language; applies at the next start.</summary>
    [JsonPropertyName("language")] public string? Language { get; set; }

    /// <summary>"Still running in the tray" was shown once.</summary>
    [JsonPropertyName("trayNoticeShown")] public bool TrayNoticeShown { get; set; }

    /// <summary>The model folders: <paramref name="root"/> (the app's <c>--models-dir</c>) or the download folder, the
    /// model folders and, when <paramref name="environment"/>, <see cref="ModelLocations.PathVariable"/>'s.</summary>
    public ModelLocations Locations(string? root = null, bool environment = false) =>
        new(root ?? ModelsFolder, [.. ModelFolders, .. environment ? ModelLocations.FoldersFromEnvironment() : []]);

    /// <summary>The load options for <paramref name="modelPath"/>: <see cref="Load"/> with its mmproj. A field that
    /// does not parse (an edited file) fails the load with its message.</summary>
    public EngineOptions EngineOptionsFor(string modelPath) =>
        (Load with { Mmproj = Mmproj.GetValueOrDefault(modelPath) }).ToEngineOptions();
}

/// <summary>An agent launched from the window, and where.</summary>
public sealed record LaunchedAgent
{
    [JsonPropertyName("id")] public required string Id { get; init; }
    [JsonPropertyName("folder")] public required string Folder { get; init; }
}

/// <summary>Loads and saves <see cref="AppSettings"/>. A file that cannot be read gives the defaults; the next save
/// replaces it. With <paramref name="foldersFile"/> (the app: <see cref="ModelLocations.DefaultConfigFile"/>), the
/// download folder and the model folders live in that shared file instead of <c>settings.json</c>; until it exists,
/// the ones in <c>settings.json</c> are read and the next save moves them there.</summary>
public sealed class SettingsStore(string path, string? foldersFile = null)
{
    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    public string Path { get; } = path;

    /// <summary>The shared folders file, or null to keep the folders in <c>settings.json</c>.</summary>
    public string? FoldersFile { get; } = foldersFile;

    /// <summary>The shared file as last read or written: a save rewrites it only when the folders changed, so a
    /// <c>dllm folders</c> edit made while the app runs is not undone by an unrelated save.</summary>
    private ModelFoldersFile? _shared;

    public AppSettings Load()
    {
        AppSettings s = Read();
        if (FoldersFile is not null && ModelFoldersFile.Read(FoldersFile) is { } shared)
        {
            _shared = shared;
            s.ModelsFolder = shared.DownloadFolder;
            s.ModelFolders = [.. shared.Folders];
        }
        return s;
    }

    private AppSettings Read()
    {
        try
        {
            if (File.Exists(Path) && JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(Path), Json) is { } s)
            {
                s.OpenedModels ??= [];
                s.ModelFolders ??= [];
                s.AgentFolders ??= [];
                s.LaunchedAgents ??= [];
                s.Load ??= new LoadSettings();
                s.Load = s.Load with { Debug = s.Load.Debug ?? [] };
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

    public void Save(AppSettings settings)
    {
        JsonObject json = JsonSerializer.SerializeToNode(settings, Json)!.AsObject();
        if (FoldersFile is not null)
        {
            var shared = new ModelFoldersFile { DownloadFolder = settings.ModelsFolder, Folders = [.. settings.ModelFolders] };
            if (!shared.Equals(_shared))
            {
                shared.Write(FoldersFile);
                _shared = shared;
            }
            json.Remove("modelsFolder");
            json.Remove("modelFolders");
        }
        AtomicFile.WriteAllText(Path, json.ToJsonString(Json));
    }
}
