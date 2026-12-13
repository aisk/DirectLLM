using DirectLLM.App.Localization;
using DirectLLM.App.ViewModels;

namespace DirectLLM.App.Services;

/// <summary>The time (tests use a manual clock).</summary>
public interface IClock
{
    DateTimeOffset Now { get; }
}

public sealed class SystemClock : IClock
{
    public static SystemClock Instance { get; } = new();

    public DateTimeOffset Now => DateTimeOffset.Now;
}

/// <summary>Encrypts secrets (the API key, the Hugging Face token) for the current user before they are written to
/// the settings file: DPAPI in the app, a reversible stand-in in tests.</summary>
public interface ISecrets
{
    /// <summary>The protected form of <paramref name="secret"/>, as text for a JSON file.</summary>
    string Protect(string secret);

    /// <summary>The secret, or null when <paramref name="protectedText"/> cannot be read (another user's or another
    /// machine's file).</summary>
    string? Unprotect(string protectedText);
}

/// <summary>Turning "start at sign-in" on and off: the packaged app's startup task; not available unpackaged.</summary>
public interface IStartupRegistration
{
    /// <summary>The toggle can be used (the packaged app).</summary>
    bool IsAvailable { get; }

    /// <summary>Why it cannot be used or changed ("available in the installed app", "turned off in Task Manager").</summary>
    string? Note { get; }

    Task<bool> IsEnabledAsync();

    /// <summary>Turns it on or off; returns the state afterwards (the user may have disabled it in Windows).</summary>
    Task<bool> SetEnabledAsync(bool enabled);
}

/// <summary>Start at sign-in where there is no startup task (development, tests).</summary>
public sealed class NoStartupRegistration : IStartupRegistration
{
    public bool IsAvailable => false;
    public string? Note => Loc.Get("Startup_InstalledOnly");
    public Task<bool> IsEnabledAsync() => Task.FromResult(false);
    public Task<bool> SetEnabledAsync(bool enabled) => Task.FromResult(false);
}

/// <summary>The clipboard (text). Tests record what was copied.</summary>
public interface IClipboard
{
    void SetText(string text);
}

/// <summary>What the user chose in the plan dialog.</summary>
public enum PlanChoice
{
    Cancel,
    Use,
    LoadNow,
}

/// <summary>What the user chose in the configuration preview.</summary>
public enum ConfigChoice
{
    Cancel,

    /// <summary>Apply (or, for a revert preview, Revert).</summary>
    Apply,

    /// <summary>Revert by putting the backup's bytes back.</summary>
    RestoreBackup,

    /// <summary>Show the snippet instead (a refused write).</summary>
    Snippet,
}

/// <summary>The dialogs and pickers the view models ask for; the app shows WinUI dialogs, tests answer at once.</summary>
public interface IDialogs
{
    /// <summary>A GGUF file chosen by the user, or null.</summary>
    Task<string?> PickModelFileAsync();

    /// <summary>The plan dialog for <paramref name="plan"/> (it may still be computing).</summary>
    Task<PlanChoice> ShowPlanAsync(PlanViewModel plan);

    /// <summary>A yes/no question; true when the user chose <paramref name="primary"/>.</summary>
    Task<bool> ConfirmAsync(string title, string message, string primary);

    /// <summary>A new name for something, or null when cancelled.</summary>
    Task<string?> PromptAsync(string title, string initial);

    /// <summary>A folder chosen by the user, or null.</summary>
    Task<string?> PickFolderAsync();

    /// <summary>A file of one of <paramref name="extensions"/> (".gguf", ".png") chosen by the user, or null.</summary>
    Task<string?> PickFileAsync(params string[] extensions);

    /// <summary>Opens a folder in File Explorer.</summary>
    void OpenFolder(string path);

    /// <summary>Opens a file in the program Windows associates with it (or asks which one), or a URL in the browser.</summary>
    void OpenFile(string path);

    /// <summary>The catalog browser (All models) until the user closes it or <see cref="CatalogBrowserViewModel"/>
    /// asks to close.</summary>
    Task ShowCatalogAsync(CatalogBrowserViewModel catalog);

    /// <summary>The "Add from Hugging Face" dialog until the user closes it or the view model asks to close.</summary>
    Task ShowAddModelAsync(AddModelViewModel add);

    /// <summary>Text to read and copy (a snippet, a launch's details), with <paramref name="caption"/> above it.</summary>
    Task ShowTextAsync(string title, string caption, string text);

    /// <summary>The configuration preview (docs/design-app.md 11.4): the file, the diff, the backup and Revert's
    /// sentence; Apply (or Revert, or Restore the backup) only when the preview allows it.</summary>
    Task<ConfigChoice> ShowConfigPreviewAsync(Agents.Config.ConfigPreview preview);
}

/// <summary>Windows notifications (docs/design-app.md 6.3): app notifications where the system supports
/// them, else the tray icon's balloons. Tests record them.</summary>
public interface INotifier
{
    void Show(string title, string message);
}
