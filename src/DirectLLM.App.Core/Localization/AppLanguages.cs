namespace DirectLLM.App.Localization;

/// <summary>A UI language the app has strings for: its tag (the folder under <c>Strings</c>) and its name in that
/// language.</summary>
public sealed record AppLanguage(string Tag, string Name);

/// <summary>The UI languages (docs/design-app.md 7.8). The app follows the Windows display language unless the
/// settings (Settings &gt; Language) or <c>--lang</c> name one of these.</summary>
public static class AppLanguages
{
    public static IReadOnlyList<AppLanguage> Supported { get; } =
    [
        new("en-US", "English"),
        new("zh-Hans", "简体中文"),
        new("zh-Hant", "繁體中文"),
        new("ja", "日本語"),
    ];

    /// <summary>The tag of a supported language for <paramref name="value"/> (a tag in any case, or a common region
    /// form such as <c>en</c>, <c>zh-CN</c>, <c>zh-TW</c>, <c>ja-JP</c>), or null for empty, <c>system</c> or an
    /// unknown value: the Windows display language.</summary>
    public static string? Normalize(string? value)
    {
        string v = (value ?? "").Trim().ToLowerInvariant();
        return v switch
        {
            "en" or "en-us" or "en-gb" => "en-US",
            "zh-hans" or "zh-cn" or "zh-sg" or "zh" => "zh-Hans",
            "zh-hant" or "zh-tw" or "zh-hk" or "zh-mo" => "zh-Hant",
            "ja" or "ja-jp" => "ja",
            _ => null,
        };
    }
}
