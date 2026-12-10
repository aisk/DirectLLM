using Windows.ApplicationModel.DataTransfer;

namespace DirectLLM.App.Platform;

/// <summary>The Windows clipboard (text).</summary>
public sealed class ClipboardService : Services.IClipboard
{
    public static ClipboardService Instance { get; } = new();

    public static void SetText(string text)
    {
        var package = new DataPackage { RequestedOperation = DataPackageOperation.Copy };
        package.SetText(text);
        Clipboard.SetContent(package);
        Clipboard.Flush();
    }

    void Services.IClipboard.SetText(string text) => SetText(text);
}
