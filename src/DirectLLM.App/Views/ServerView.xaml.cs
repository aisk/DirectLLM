using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;

namespace DirectLLM.App.Views;

/// <summary>The Server page (docs/design-app.md 3.8). Two columns of cards in a wide window, one in a narrow one.</summary>
public sealed partial class ServerView : UserControl
{
    /// <summary>Below this width the cards stack in one column.</summary>
    private const double TwoColumnWidth = 860;

    public ServerView(ServerDashboardViewModel dashboard)
    {
        Dashboard = dashboard;
        InitializeComponent();
    }

    public ServerDashboardViewModel Dashboard { get; }

    public Brush DotBrush(ServerDot dot) => DotBrushOf(dot);

    /// <summary>Grey off, blue listening, green serving, red failed (the side pane's dot too).</summary>
    public static Brush DotBrushOf(ServerDot dot) => dot switch
    {
        ServerDot.Listening => (Brush)Application.Current.Resources["AccentFillColorDefaultBrush"],
        ServerDot.Serving => (Brush)Application.Current.Resources["SystemFillColorSuccessBrush"],
        ServerDot.Failed => (Brush)Application.Current.Resources["SystemFillColorCriticalBrush"],
        _ => (Brush)Application.Current.Resources["ControlStrongFillColorDisabledBrush"],
    };

    public static Brush StatusBrush(bool failed) =>
        (Brush)Application.Current.Resources[failed ? "SystemFillColorCriticalBrush" : "TextFillColorPrimaryBrush"];

    public Visibility NoRows(bool hasRows) => hasRows ? Visibility.Collapsed : Visibility.Visible;

    private bool? _wide;

    private void View_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        bool wide = e.NewSize.Width >= TwoColumnWidth;
        if (wide == _wide)
        {
            return;
        }
        _wide = wide;
        RightColumn.Width = wide ? new GridLength(1, GridUnitType.Star) : new GridLength(0);
        Cards.ColumnSpacing = wide ? 12 : 0;
        Place(ConnectCard, wide ? 0 : 1, wide ? 1 : 0, wide ? 2 : 1);
        Place(ModelCard, wide ? 1 : 2, 0, 1);
        Place(NowCard, wide ? 2 : 3, 0, 1);
        Grid.SetColumnSpan(NowCard, wide ? 2 : 1);
    }

    private static void Place(FrameworkElement card, int row, int column, int rowSpan)
    {
        Grid.SetRow(card, row);
        Grid.SetColumn(card, column);
        Grid.SetRowSpan(card, rowSpan);
    }

    private void PortBox_KeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key == Windows.System.VirtualKey.Enter)
        {
            Dashboard.Port = PortBox.Text;
            Dashboard.ApplyPortCommand.Execute(null);
            e.Handled = true;
        }
    }

    private void PortBox_LostFocus(object sender, RoutedEventArgs e)
    {
        Dashboard.Port = PortBox.Text;
        Dashboard.ApplyPortCommand.Execute(null);
    }
}
