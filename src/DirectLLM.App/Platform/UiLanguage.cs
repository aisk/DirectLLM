using System.Globalization;
using DirectLLM.App.Localization;
using Microsoft.Windows.ApplicationModel.Resources;

namespace DirectLLM.App.Platform;

/// <summary>The UI language (docs/design-app.md 7.8): the Windows display language, or the one the settings or
/// <c>--lang</c> name. Applied once at start, before the first window: x:Uid and <see cref="Loc"/> then read the
/// same strings from the app's resources.pri.</summary>
internal static class UiLanguage
{
    /// <summary>Selects <paramref name="tag"/> (one of <see cref="AppLanguages.Supported"/>), or the Windows display
    /// language for null, and points <see cref="Loc"/> at the app's resources.</summary>
    public static void Apply(string? tag)
    {
        try
        {
            // Empty clears an override an earlier run of the packaged app set.
            Microsoft.Windows.Globalization.ApplicationLanguages.PrimaryLanguageOverride = tag ?? "";
        }
        catch (Exception e)
        {
            App.Log($"language: the override {tag} did not apply: {e.Message}");
        }
        if (tag is not null)
        {
            CultureInfo culture = CultureInfo.GetCultureInfo(tag);
            CultureInfo.DefaultThreadCurrentUICulture = culture;
            CultureInfo.CurrentUICulture = culture;
        }
        Loc.Provider = new ResourceLoaderStrings();
    }

    /// <summary>The strings of the app's resources.pri, through the Windows App SDK's <see cref="ResourceLoader"/>
    /// (the language x:Uid uses).</summary>
    private sealed class ResourceLoaderStrings : IStringProvider
    {
        private readonly ResourceLoader _loader = new();

        public string? Get(string key)
        {
            try
            {
                return _loader.GetString(key);
            }
            catch (Exception)
            {
                return null; // not in the resources: Loc falls back to English
            }
        }
    }
}
