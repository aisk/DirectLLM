namespace DirectLLM.App.Storage;

/// <summary>Where the app keeps its data (docs/research/gui-design.md 7.6): <c>%LOCALAPPDATA%\DirectLLM</c> by
/// default, which a packaged app's redirection turns into package storage. Models are elsewhere (the download
/// folder).</summary>
public sealed class AppPaths(string dataDir)
{
    public static string DefaultDataDir =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM");

    public string DataDir { get; } = Path.GetFullPath(dataDir);
    public string SettingsFile => Path.Combine(DataDir, "settings.json");
    public string ConversationsDir => Path.Combine(DataDir, "conversations");
    public string CalibrationDir => Path.Combine(DataDir, "calibration");
    public string CatalogOverride => Path.Combine(DataDir, "catalog.json");
}

/// <summary>Writes a file whole or not at all: to a temporary file next to it, then a rename over the old one, so a
/// crash in the middle leaves the previous version.</summary>
public static class AtomicFile
{
    public static void WriteAllText(string path, string text)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        string temp = path + ".tmp";
        File.WriteAllText(temp, text);
        File.Move(temp, path, overwrite: true);
    }

    public static void WriteAllBytes(string path, byte[] bytes)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        string temp = path + ".tmp";
        File.WriteAllBytes(temp, bytes);
        File.Move(temp, path, overwrite: true);
    }
}
