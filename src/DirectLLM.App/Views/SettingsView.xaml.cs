using System.ComponentModel;
using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App.Views;

public sealed partial class SettingsView : UserControl, INotifyPropertyChanged
{
    public SettingsView(SettingsViewModel settings)
    {
        Settings = settings;
        InitializeComponent();
        Settings.Server.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName is nameof(ServerViewModel.HasApiKey) or nameof(ServerViewModel.ApiKey))
            {
                PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(nameof(ApiKeyText)));
            }
        };
    }

    public SettingsViewModel Settings { get; }

    public event PropertyChangedEventHandler? PropertyChanged;

    /// <summary>The key, masked but for its last four characters.</summary>
    public string ApiKeyText => Settings.Server.ApiKey is { } k ? "••••••••" + k[^Math.Min(4, k.Length)..] : "None";

    private void RemoveFolder_Click(object sender, RoutedEventArgs e)
    {
        if (((FrameworkElement)sender).Tag is string folder)
        {
            Settings.RemoveModelFolderCommand.Execute(folder);
        }
    }

    private void Cancel_Click(object sender, RoutedEventArgs e) => Settings.Reset();

    /// <summary>Scrolls the About section to the top of the page (now, or once the page is laid out).</summary>
    public void ScrollToAbout()
    {
        if (AboutGroup.ActualHeight > 0)
        {
            AboutGroup.StartBringIntoView(new BringIntoViewOptions { VerticalAlignmentRatio = 0, AnimationDesired = false });
            return;
        }
        void OnLoaded(object sender, RoutedEventArgs e)
        {
            AboutGroup.Loaded -= OnLoaded;
            ScrollToAbout();
        }
        AboutGroup.Loaded += OnLoaded;
    }
}
