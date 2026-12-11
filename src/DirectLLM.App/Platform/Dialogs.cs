using System.ComponentModel;
using DirectLLM.App.Services;
using DirectLLM.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Storage.Pickers;

namespace DirectLLM.App.Platform;

/// <summary>WinUI dialogs and pickers. Only one ContentDialog may be open at a time, so each waits for the one before
/// it.</summary>
public sealed class Dialogs(Func<Window> windowOf) : IDialogs
{
    private readonly SemaphoreSlim _one = new(1, 1);

    /// <summary>The main window (created when the app started in the tray).</summary>
    private Window window => windowOf();

    private XamlRoot Root => window.Content.XamlRoot;

    public async Task<string?> PickModelFileAsync()
    {
        var picker = new FileOpenPicker { SuggestedStartLocation = PickerLocationId.Downloads };
        picker.FileTypeFilter.Add(".gguf");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(window));
        Windows.Storage.StorageFile? file = await picker.PickSingleFileAsync();
        return file?.Path;
    }

    public async Task<string?> PickFolderAsync()
    {
        var picker = new FolderPicker { SuggestedStartLocation = PickerLocationId.ComputerFolder };
        picker.FileTypeFilter.Add("*");
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(window));
        Windows.Storage.StorageFolder? folder = await picker.PickSingleFolderAsync();
        return folder?.Path;
    }

    public async Task<string?> PickFileAsync(params string[] extensions)
    {
        var picker = new FileOpenPicker { SuggestedStartLocation = PickerLocationId.ComputerFolder };
        foreach (string e in extensions)
        {
            picker.FileTypeFilter.Add(e);
        }
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(window));
        Windows.Storage.StorageFile? file = await picker.PickSingleFileAsync();
        return file?.Path;
    }

    public void OpenFolder(string path) =>
        System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("explorer.exe", $"\"{path}\"") { UseShellExecute = false })?.Dispose();

    // Through Explorer too: it asks for a program when none is associated with the extension instead of failing.
    public void OpenFile(string path) => OpenFolder(path);

    private async Task<ContentDialogResult> ShowAsync(ContentDialog dialog)
    {
        await _one.WaitAsync();
        try
        {
            dialog.XamlRoot = Root;
            dialog.Style = (Style)Application.Current.Resources["DefaultContentDialogStyle"];
            return await dialog.ShowAsync();
        }
        finally
        {
            _one.Release();
        }
    }

    // A dialog's border, padding and the space kept around it in the window.
    private const double DialogChrome = 72;

    /// <summary>Makes <paramref name="content"/> <paramref name="preferred"/> wide where the window allows, and as wide
    /// as fits in a smaller window, so the dialog never runs past the window's edges.</summary>
    private void FitWidth(ContentDialog dialog, FrameworkElement content, double preferred)
    {
        XamlRoot root = Root;
        void Fit() => content.Width = Math.Max(240, Math.Min(preferred, root.Size.Width - DialogChrome));
        void Changed(XamlRoot sender, XamlRootChangedEventArgs e) => Fit();
        Fit();
        root.Changed += Changed;
        dialog.Closed += (_, _) => root.Changed -= Changed;
    }

    public async Task<bool> ConfirmAsync(string title, string message, string primary)
    {
        var dialog = new ContentDialog
        {
            Title = title,
            Content = new TextBlock { Text = message, TextWrapping = TextWrapping.Wrap },
            PrimaryButtonText = primary,
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
        };
        return await ShowAsync(dialog) == ContentDialogResult.Primary;
    }

    public async Task<string?> PromptAsync(string title, string initial)
    {
        var box = new TextBox { Text = initial, SelectionStart = 0, SelectionLength = initial.Length, MinWidth = 320 };
        var dialog = new ContentDialog
        {
            Title = title,
            Content = box,
            PrimaryButtonText = "OK",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
        };
        return await ShowAsync(dialog) == ContentDialogResult.Primary ? box.Text : null;
    }

    public async Task ShowCatalogAsync(CatalogBrowserViewModel catalog)
    {
        var view = new Views.CatalogBrowserView(catalog);
        var dialog = new ContentDialog
        {
            Title = "All models",
            Content = view,
            CloseButtonText = "Close",
            DefaultButton = ContentDialogButton.Close,
        };
        dialog.Resources["ContentDialogMaxWidth"] = 960.0;
        FitWidth(dialog, view, 900);
        void Close() => dialog.DispatcherQueue.TryEnqueue(dialog.Hide);
        catalog.CloseRequested += Close;
        try
        {
            await ShowAsync(dialog);
        }
        finally
        {
            catalog.CloseRequested -= Close;
        }
    }

    public async Task ShowAddModelAsync(AddModelViewModel add)
    {
        var view = new Views.AddModelView(add);
        var dialog = new ContentDialog
        {
            Title = "Add from Hugging Face",
            Content = view,
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.None,
        };
        dialog.Resources["ContentDialogMaxWidth"] = 720.0;
        FitWidth(dialog, view, 620);
        void Close() => dialog.DispatcherQueue.TryEnqueue(dialog.Hide);
        add.CloseRequested += Close;
        try
        {
            await ShowAsync(dialog);
        }
        finally
        {
            add.CloseRequested -= Close;
        }
    }

    public async Task<PlanChoice> ShowPlanAsync(PlanViewModel plan)
    {
        var rows = new Grid { ColumnSpacing = 16, RowSpacing = 6, MinWidth = 460 };
        rows.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        rows.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        var notes = new StackPanel { Spacing = 6 };
        var busy = new ProgressRing { IsActive = true, Width = 32, Height = 32, HorizontalAlignment = HorizontalAlignment.Left };
        var error = new InfoBar { Severity = InfoBarSeverity.Error, IsClosable = false };
        var content = new StackPanel { Spacing = 12, Children = { busy, error, rows, notes } };
        var dialog = new ContentDialog
        {
            Title = plan.Title,
            Content = content,
            PrimaryButtonText = "Load now",
            SecondaryButtonText = "Use",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
        };

        void Fill()
        {
            busy.Visibility = plan.IsBusy ? Visibility.Visible : Visibility.Collapsed;
            error.IsOpen = plan.Error is not null;
            error.Message = plan.Error ?? "";
            error.Visibility = plan.Error is null ? Visibility.Collapsed : Visibility.Visible;
            dialog.IsPrimaryButtonEnabled = dialog.IsSecondaryButtonEnabled = plan.CanUse;
            rows.Children.Clear();
            rows.RowDefinitions.Clear();
            notes.Children.Clear();
            if (!plan.CanUse)
            {
                return;
            }
            (string Label, string Value)[] items =
            [
                ("Model", plan.Model), ("Device", plan.Device), ("Placement", plan.Placement), ("VRAM", plan.Vram),
                ("RAM", plan.Ram), ("Context", plan.Context), ("Speed", plan.Speed),
            ];
            for (int i = 0; i < items.Length; i++)
            {
                rows.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
                var label = new TextBlock
                {
                    Text = items[i].Label,
                    Foreground = (Microsoft.UI.Xaml.Media.Brush)Application.Current.Resources["TextFillColorSecondaryBrush"],
                };
                var value = new TextBlock { Text = items[i].Value, TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true };
                Grid.SetRow(label, i);
                Grid.SetRow(value, i);
                Grid.SetColumn(value, 1);
                rows.Children.Add(label);
                rows.Children.Add(value);
            }
            foreach (string note in plan.Notes)
            {
                notes.Children.Add(new InfoBar { Severity = InfoBarSeverity.Informational, IsOpen = true, IsClosable = false, Message = note });
            }
        }

        void Changed(object? s, PropertyChangedEventArgs e) => dialog.DispatcherQueue.TryEnqueue(Fill);
        plan.PropertyChanged += Changed;
        Fill();
        try
        {
            return await ShowAsync(dialog) switch
            {
                ContentDialogResult.Primary => PlanChoice.LoadNow,
                ContentDialogResult.Secondary => PlanChoice.Use,
                _ => PlanChoice.Cancel,
            };
        }
        finally
        {
            plan.PropertyChanged -= Changed;
        }
    }
}
