using System.ComponentModel;
using DirectLLM.App.Localization;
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
            CloseButtonText = Loc.Get("Dialog_Cancel"),
            DefaultButton = ContentDialogButton.Primary,
        };
        return await ShowAsync(dialog) == ContentDialogResult.Primary;
    }

    public async Task<DialogAnswer> ChooseAsync(string title, string message, string primary, string secondary)
    {
        var dialog = new ContentDialog
        {
            Title = title,
            Content = new TextBlock { Text = message, TextWrapping = TextWrapping.Wrap },
            PrimaryButtonText = primary,
            SecondaryButtonText = secondary,
            CloseButtonText = Loc.Get("Dialog_Cancel"),
            DefaultButton = ContentDialogButton.Primary,
        };
        return await ShowAsync(dialog) switch
        {
            ContentDialogResult.Primary => DialogAnswer.Primary,
            ContentDialogResult.Secondary => DialogAnswer.Secondary,
            _ => DialogAnswer.Cancel,
        };
    }

    public async Task<string?> PickSaveFileAsync(string suggestedName)
    {
        string extension = Path.GetExtension(suggestedName);
        var picker = new FileSavePicker { SuggestedStartLocation = PickerLocationId.DocumentsLibrary, SuggestedFileName = Path.GetFileNameWithoutExtension(suggestedName) };
        picker.FileTypeChoices.Add(extension.TrimStart('.').ToUpperInvariant(), [extension]);
        WinRT.Interop.InitializeWithWindow.Initialize(picker, WinRT.Interop.WindowNative.GetWindowHandle(window));
        Windows.Storage.StorageFile? file = await picker.PickSaveFileAsync();
        return file?.Path;
    }

    public async Task<string?> PromptAsync(string title, string initial)
    {
        var box = new TextBox { Text = initial, SelectionStart = 0, SelectionLength = initial.Length, MinWidth = 320 };
        var dialog = new ContentDialog
        {
            Title = title,
            Content = box,
            PrimaryButtonText = Loc.Get("Dialog_OK"),
            CloseButtonText = Loc.Get("Dialog_Cancel"),
            DefaultButton = ContentDialogButton.Primary,
        };
        return await ShowAsync(dialog) == ContentDialogResult.Primary ? box.Text : null;
    }

    public async Task ShowCatalogAsync(CatalogBrowserViewModel catalog)
    {
        var view = new Views.CatalogBrowserView(catalog);
        var dialog = new ContentDialog
        {
            Title = Loc.Get("Dialog_AllModelsTitle"),
            Content = view,
            CloseButtonText = Loc.Get("Dialog_Close"),
            DefaultButton = ContentDialogButton.Close,
        };
        dialog.Resources["ContentDialogMaxWidth"] = 1040.0;
        FitWidth(dialog, view, 980);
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
            Title = Loc.Get("Dialog_AddModelTitle"),
            Content = view,
            CloseButtonText = Loc.Get("Dialog_Cancel"),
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
            PrimaryButtonText = Loc.Get("Plan_LoadNow"),
            SecondaryButtonText = Loc.Get("Plan_Use"),
            CloseButtonText = Loc.Get("Dialog_Cancel"),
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
                (Loc.Get("Plan_LabelModel"), plan.Model),
                .. plan.Quant.Length > 0 ? [(Loc.Get("Plan_LabelQuant"), plan.Quant)] : Array.Empty<(string, string)>(),
                (Loc.Get("Plan_LabelDevice"), plan.Device),
                (Loc.Get("Plan_LabelPlacement"), plan.Placement), (Loc.Get("Plan_LabelVram"), plan.Vram), (Loc.Get("Plan_LabelRam"), plan.Ram),
                (Loc.Get("Plan_LabelContext"), plan.Context), (Loc.Get("Plan_LabelKv"), plan.Kv),
                (Loc.Get("Plan_LabelSpeed"), plan.Speed),
                (Loc.Get("Plan_LabelAgents"), plan.Agents),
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
                if (i == 0)
                {
                    ToolTipService.SetToolTip(value, plan.Path);
                }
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

    private static Microsoft.UI.Xaml.Media.Brush Brush(string key) => (Microsoft.UI.Xaml.Media.Brush)Application.Current.Resources[key];

    private static readonly Microsoft.UI.Xaml.Media.FontFamily Mono = new("Cascadia Mono, Consolas");

    public async Task ShowTextAsync(string title, string caption, string text)
    {
        var box = new TextBlock { Text = text, FontFamily = Mono, FontSize = 12, IsTextSelectionEnabled = true, TextWrapping = TextWrapping.NoWrap };
        var scroll = new ScrollViewer
        {
            Content = box, MaxHeight = 420, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto, VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Padding = new Thickness(10), Background = Brush("CardBackgroundFillColorSecondaryBrush"), CornerRadius = new CornerRadius(4),
        };
        var content = new StackPanel
        {
            Spacing = 10,
            Children = { new TextBlock { Text = caption, TextWrapping = TextWrapping.Wrap, Foreground = Brush("TextFillColorSecondaryBrush") }, scroll },
        };
        var dialog = new ContentDialog
        {
            Title = title,
            Content = content,
            PrimaryButtonText = Loc.Get("Dialog_Copy"),
            CloseButtonText = Loc.Get("Dialog_Close"),
            DefaultButton = ContentDialogButton.Primary,
        };
        dialog.Resources["ContentDialogMaxWidth"] = 860.0;
        FitWidth(dialog, content, 760);
        dialog.PrimaryButtonClick += (_, e) =>
        {
            ClipboardService.SetText(text);
            e.Cancel = true; // stay open: Copy is not Close
            dialog.PrimaryButtonText = Loc.Get("Dialog_Copied");
        };
        await ShowAsync(dialog);
    }

    public async Task<ConfigChoice> ShowConfigPreviewAsync(Agents.Config.ConfigPreview preview)
    {
        var content = new StackPanel { Spacing = 10 };
        content.Children.Add(new TextBlock { Text = preview.File, FontFamily = Mono, FontSize = 12, TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true });
        if (preview.Refusal is { } refusal)
        {
            content.Children.Add(new InfoBar { Severity = InfoBarSeverity.Error, IsOpen = true, IsClosable = false, Message = refusal });
        }
        if (preview.Warning is { } warning)
        {
            content.Children.Add(new InfoBar { Severity = InfoBarSeverity.Warning, IsOpen = true, IsClosable = false, Message = warning });
        }
        if (preview.Diff.Count > 0)
        {
            var lines = new StackPanel();
            foreach (Agents.Config.DiffLine line in preview.Diff)
            {
                lines.Children.Add(new Border
                {
                    Background = line.Kind switch
                    {
                        '+' => new Microsoft.UI.Xaml.Media.SolidColorBrush(Windows.UI.Color.FromArgb(0x40, 0x2E, 0xA0, 0x43)),
                        '-' => new Microsoft.UI.Xaml.Media.SolidColorBrush(Windows.UI.Color.FromArgb(0x40, 0xD1, 0x34, 0x38)),
                        _ => null,
                    },
                    Padding = new Thickness(6, 0, 6, 0),
                    Child = new TextBlock { Text = $"{line.Kind} {line.Text}", FontFamily = Mono, FontSize = 12, IsTextSelectionEnabled = true },
                });
            }
            content.Children.Add(new ScrollViewer
            {
                Content = lines, MaxHeight = 380, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto, VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                Padding = new Thickness(4, 8, 4, 8), Background = Brush("CardBackgroundFillColorSecondaryBrush"), CornerRadius = new CornerRadius(4),
            });
        }
        if (preview.Sentence.Length > 0)
        {
            content.Children.Add(new TextBlock { Text = preview.Sentence, TextWrapping = TextWrapping.Wrap, Foreground = Brush("TextFillColorSecondaryBrush") });
        }
        var dialog = new ContentDialog
        {
            Title = preview.IsRevert
                ? Loc.Format("Dialog_ConfigRevertTitle", preview.AgentName) : Loc.Format("Dialog_ConfigApplyTitle", preview.AgentName),
            Content = content,
            PrimaryButtonText = preview.CanApply ? (preview.IsRevert ? Loc.Get("Dialog_ConfigRevert") : Loc.Get("Dialog_ConfigApply")) : "",
            SecondaryButtonText = preview.IsRevert
                ? (preview.CanRestoreBackup ? Loc.Get("Dialog_ConfigRestoreBackup") : "") : Loc.Get("Dialog_ConfigShowSnippet"),
            CloseButtonText = Loc.Get("Dialog_Cancel"),
            DefaultButton = preview.CanApply ? ContentDialogButton.Primary : ContentDialogButton.Close,
        };
        dialog.Resources["ContentDialogMaxWidth"] = 900.0;
        FitWidth(dialog, content, 780);
        return await ShowAsync(dialog) switch
        {
            ContentDialogResult.Primary => ConfigChoice.Apply,
            ContentDialogResult.Secondary => preview.IsRevert ? ConfigChoice.RestoreBackup : ConfigChoice.Snippet,
            _ => ConfigChoice.Cancel,
        };
    }
}
