using DirectLLM.App.ViewModels;

namespace DirectLLM.App.Tests;

public class TrayGlyphTests
{
    [Theory]
    [InlineData(TrayIconState.Serving, false, "tray-dark.ico")]
    [InlineData(TrayIconState.Off, false, "tray-dark-off.ico")]
    [InlineData(TrayIconState.Working, false, "tray-dark-busy.ico")]
    [InlineData(TrayIconState.Error, false, "tray-dark-error.ico")]
    [InlineData(TrayIconState.Serving, true, "tray-light.ico")]
    [InlineData(TrayIconState.Off, true, "tray-light-off.ico")]
    [InlineData(TrayIconState.Working, true, "tray-light-busy.ico")]
    [InlineData(TrayIconState.Error, true, "tray-light-error.ico")]
    public void EachStateHasAMonochromeFile(TrayIconState state, bool lightTaskbar, string file) =>
        Assert.Equal(file, TrayGlyph.FileName(state, lightTaskbar));

    [Fact]
    public void EveryFileShipsWithTheApp()
    {
        string assets = Path.Combine(TestModels.RepoRoot(), "src", "DirectLLM.App", "Assets");
        foreach (TrayIconState state in Enum.GetValues<TrayIconState>())
        {
            foreach (bool light in new[] { false, true })
            {
                Assert.True(File.Exists(Path.Combine(assets, TrayGlyph.FileName(state, light))), TrayGlyph.FileName(state, light));
            }
        }
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(0, false)]
    [InlineData(null, false)] // no value before Windows 10 1903: the taskbar is dark
    [InlineData("1", false)]  // not a DWORD
    public void TheTaskbarThemeComesFromSystemUsesLightTheme(object? value, bool light) =>
        Assert.Equal(light, TrayGlyph.IsLightTaskbar(value));

    [Theory]
    [InlineData("ImmersiveColorSet", true)]
    [InlineData("WindowsThemeElement", false)]
    [InlineData("Policy", false)]
    [InlineData(null, false)]
    public void OnlyAColorSetChangeReloadsTheIcon(string? area, bool reload) =>
        Assert.Equal(reload, TrayGlyph.IsThemeChange(area));
}
