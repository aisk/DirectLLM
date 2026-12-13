using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using DirectLLM.App.Platform;
using Windows.ApplicationModel.DataTransfer;
using Windows.Storage.Streams;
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

    /// <summary>Gives the transcript the column's width outright: sized to its content, a short chat without a
    /// thinking block came out wider than the column and off-centre, the user's bubble past its right edge.</summary>
    private void Scroller_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        Thickness m = Transcript.Margin;
        Transcript.Width = Math.Max(0, Math.Min(Transcript.MaxWidth, e.NewSize.Width - m.Left - m.Right));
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

    private void ChooseMmproj_Click(object sender, RoutedEventArgs e)
    {
        if (((FrameworkElement)sender).Tag is MessageViewModel m)
        {
            Chat.ChooseMmprojCommand.Execute(m);
        }
    }

    private void DownloadMmproj_Click(object sender, RoutedEventArgs e)
    {
        if (((FrameworkElement)sender).Tag is MessageViewModel m)
        {
            Chat.DownloadMmprojCommand.Execute(m);
        }
    }

    /// <summary>A pasted bitmap or image file is attached; text pastes as usual.</summary>
    private async void InputBox_Paste(object sender, TextControlPasteEventArgs e)
    {
        DataPackageView content = Clipboard.GetContent();
        if (!Chat.CanAttach)
        {
            return;
        }
        if (content.Contains(StandardDataFormats.Bitmap))
        {
            e.Handled = true;
            try
            {
                RandomAccessStreamReference reference = await content.GetBitmapAsync();
                using IRandomAccessStreamWithContentType stream = await reference.OpenReadAsync();
                Chat.AddImage(await ImageClipboard.ToPngAsync(stream), ".png");
            }
            catch (Exception ex) when (ex is System.Runtime.InteropServices.COMException or IOException)
            {
                Chat.AttachError = Localization.Loc.Format("Chat_CannotReadPasted", ex.Message);
            }
        }
        else if (content.Contains(StandardDataFormats.StorageItems))
        {
            e.Handled = true;
            foreach (Windows.Storage.IStorageItem item in await content.GetStorageItemsAsync())
            {
                if (item is Windows.Storage.StorageFile file &&
                    ChatViewModel.ImageExtensions.Contains(file.FileType.ToLowerInvariant()))
                {
                    try
                    {
                        Chat.AddImage(await File.ReadAllBytesAsync(file.Path), file.FileType);
                    }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                        Chat.AttachError = Localization.Loc.Format("Chat_CannotRead", file.Name, ex.Message);
                    }
                }
            }
        }
    }

    private void ScrollToEnd() => Scroller.ChangeView(null, Scroller.ScrollableHeight, null, disableAnimation: true);
}
