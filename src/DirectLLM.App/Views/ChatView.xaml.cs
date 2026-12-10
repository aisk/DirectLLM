using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Windows.System;

namespace DirectLLM.App.Views;

public sealed partial class ChatView : UserControl
{
    // Follow the end of the transcript while the user has not scrolled up.
    private bool _follow = true;

    public ChatView(ChatViewModel chat)
    {
        Chat = chat;
        InitializeComponent();
        Loaded += (_, _) =>
        {
            ScrollToEnd();
            InputBox.Focus(FocusState.Programmatic);
        };
    }

    public ChatViewModel Chat { get; }

    /// <summary>Enter sends; Shift+Enter is a new line.</summary>
    private void InputBox_PreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key != VirtualKey.Enter)
        {
            return;
        }
        bool shift = Microsoft.UI.Input.InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Shift)
            .HasFlag(Windows.UI.Core.CoreVirtualKeyStates.Down);
        if (shift)
        {
            return;
        }
        e.Handled = true;
        if (Chat.SendCommand.CanExecute(null))
        {
            _follow = true;
            Chat.SendCommand.Execute(null);
        }
    }

    private void Transcript_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (_follow)
        {
            ScrollToEnd();
        }
    }

    private void Scroller_ViewChanged(object? sender, ScrollViewerViewChangedEventArgs e)
    {
        if (!e.IsIntermediate)
        {
            _follow = Scroller.VerticalOffset >= Scroller.ScrollableHeight - 24;
        }
    }

    private void CopyAnswer_Click(object sender, RoutedEventArgs e)
    {
        if (((FrameworkElement)sender).Tag is MessageViewModel m)
        {
            Platform.ClipboardService.SetText(m.Text);
        }
    }

    private void ScrollToEnd() => Scroller.ChangeView(null, Scroller.ScrollableHeight, null, disableAnimation: true);
}
