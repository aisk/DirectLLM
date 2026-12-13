namespace DirectLLM.App.ViewModels;

/// <summary>The tray icon file for a <see cref="TrayIconState"/> (assets/app-icon/README.md): the monochrome bottle
/// glyph, black on a light taskbar ("tray-light") and white on a dark one ("tray-dark"). The taskbar follows the
/// system theme (Settings, Personalization, Colors, "Choose your default Windows mode"), not the app's theme.</summary>
public static class TrayGlyph
{
    /// <summary>The key under HKEY_CURRENT_USER with <see cref="LightThemeValue"/>.</summary>
    public const string PersonalizeKey = @"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize";

    /// <summary>1 when the taskbar and the rest of the shell are light, 0 when they are dark.</summary>
    public const string LightThemeValue = "SystemUsesLightTheme";

    /// <summary>The area WM_SETTINGCHANGE names when the system or app theme changed.</summary>
    public const string ThemeChangeArea = "ImmersiveColorSet";

    public static string FileName(TrayIconState state, bool lightTaskbar) =>
        (lightTaskbar ? "tray-light" : "tray-dark") + state switch
        {
            TrayIconState.Off => "-off",
            TrayIconState.Working => "-busy",
            TrayIconState.Error => "-error",
            _ => "",
        } + ".ico";

    /// <summary>Whether the taskbar is light, from <see cref="LightThemeValue"/> as read from the registry. Without
    /// the value (Windows 10 before 1903, where the taskbar is always dark) or with any other type it is dark.</summary>
    public static bool IsLightTaskbar(object? lightThemeValue) => lightThemeValue is int value && value != 0;

    /// <summary>Whether a WM_SETTINGCHANGE with this area (its lParam string) can have changed the taskbar's theme.</summary>
    public static bool IsThemeChange(string? area) => string.Equals(area, ThemeChangeArea, StringComparison.Ordinal);
}
