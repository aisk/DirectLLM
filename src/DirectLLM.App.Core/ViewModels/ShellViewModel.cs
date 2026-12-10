using CommunityToolkit.Mvvm.ComponentModel;

namespace DirectLLM.App.ViewModels;

/// <summary>The main window: its title and the pane on the right.</summary>
public sealed partial class ShellViewModel : ObservableObject
{
    public string Title => "DirectLLM";
}
