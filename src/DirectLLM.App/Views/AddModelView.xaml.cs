using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;

namespace DirectLLM.App.Views;

/// <summary>The "Add from Hugging Face" dialog's content (shown in a ContentDialog by <see cref="Platform.Dialogs"/>).</summary>
public sealed partial class AddModelView : UserControl
{
    public AddModelView(AddModelViewModel add)
    {
        Add = add;
        InitializeComponent();
    }

    public AddModelViewModel Add { get; }

    private void Files_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        var list = (ListView)sender;
        if (list.SelectedItem is not HubFileViewModel selected)
        {
            return;
        }
        // A quantization asked for in the reference is selected by the view model, maybe below the visible rows; the
        // list is laid out only after the selection, so scroll once it is.
        DispatcherQueue.TryEnqueue(Microsoft.UI.Dispatching.DispatcherQueuePriority.Low, () => list.ScrollIntoView(selected));
        if (!ReferenceEquals(selected, Add.Selected))
        {
            Add.Selected = selected;
        }
    }

    private void InputBox_KeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key == Windows.System.VirtualKey.Enter && Add.ListCommand.CanExecute(null))
        {
            e.Handled = true;
            Add.ListCommand.Execute(null);
        }
    }
}
