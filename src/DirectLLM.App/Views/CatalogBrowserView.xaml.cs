using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App.Views;

/// <summary>The catalog browser's content (shown in a ContentDialog by <see cref="Platform.Dialogs"/>).</summary>
public sealed partial class CatalogBrowserView : UserControl
{
    public CatalogBrowserView(CatalogBrowserViewModel catalog)
    {
        Catalog = catalog;
        InitializeComponent();
        FamilyBox.SelectedIndex = 0;
        SizeBox.SelectedIndex = 0;
    }

    public CatalogBrowserViewModel Catalog { get; }

    // The table fills the dialog's width, but no less than its MinWidth: below that the scroller scrolls sideways.
    private void TableScroller_SizeChanged(object sender, Microsoft.UI.Xaml.SizeChangedEventArgs e) =>
        Table.Width = Math.Max(Table.MinWidth, e.NewSize.Width);

    // The filters are set from the selection events, so no binding has to convert the selected object.
    private void FamilyBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (FamilyBox.SelectedItem is string family)
        {
            Catalog.Family = family;
        }
    }

    private void SizeBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (SizeBox.SelectedItem is SizeFilter size)
        {
            Catalog.Size = size;
        }
    }
}
