using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App.Views;

public sealed partial class LandingView : UserControl
{
    public LandingView(LandingViewModel landing)
    {
        Landing = landing;
        InitializeComponent();
    }

    public LandingViewModel Landing { get; }

    private void Starter_Click(object sender, RoutedEventArgs e) => Landing.Starter?.GoCommand.Execute(null);
}
