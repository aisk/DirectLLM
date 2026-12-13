using DirectLLM.App.Markdown;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Documents;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;

namespace DirectLLM.App.Controls;

/// <summary>Shows markdown (<see cref="MarkdownBlocks"/>) as WinUI controls: a RichTextBlock per paragraph and heading,
/// <see cref="CodeBlockView"/> for code, grids for tables. When <see cref="Markdown"/> changes, the controls of the
/// leading blocks whose source is unchanged are kept and only the rest is rebuilt: while an answer streams, that is
/// the last block.</summary>
public sealed partial class MarkdownView : UserControl
{
    public static readonly DependencyProperty MarkdownProperty = DependencyProperty.Register(
        nameof(Markdown), typeof(string), typeof(MarkdownView), new PropertyMetadata("", (d, _) => ((MarkdownView)d).Update()));

    /// <summary>Opens a link the user clicked (the app asks before opening it); null opens nothing.</summary>
    public static Func<Uri, Task>? OpenLink { get; set; }

    internal static readonly FontFamily Mono = new("Cascadia Mono, Consolas, Courier New");

    private readonly StackPanel _panel = new() { Spacing = 10 };
    private readonly List<(string Key, UIElement Element)> _rendered = [];

    public MarkdownView()
    {
        Content = _panel;
        IsTabStop = false;
    }

    public string Markdown
    {
        get => (string)GetValue(MarkdownProperty);
        set => SetValue(MarkdownProperty, value);
    }

    /// <summary>Blocks rebuilt by the last update (tests and diagnostics).</summary>
    public int LastRebuilt { get; private set; }

    private void Update()
    {
        IReadOnlyList<MdBlock> blocks = MarkdownBlocks.Parse(Markdown ?? "");
        int keep = 0;
        while (keep < blocks.Count && keep < _rendered.Count && _rendered[keep].Key == Key(blocks[keep]))
        {
            keep++;
        }
        while (_rendered.Count > keep)
        {
            _rendered.RemoveAt(_rendered.Count - 1);
            _panel.Children.RemoveAt(_panel.Children.Count - 1);
        }
        for (int i = keep; i < blocks.Count; i++)
        {
            UIElement e = Render(blocks[i]);
            _rendered.Add((Key(blocks[i]), e));
            _panel.Children.Add(e);
        }
        LastRebuilt = blocks.Count - keep;
    }

    private static string Key(MdBlock b) => (int)b.Kind + ":" + b.Source;

    private static Brush Res(string key) => (Brush)Application.Current.Resources[key];

    internal static UIElement Render(MdBlock b) => b.Kind switch
    {
        MdBlockKind.Heading => Rich(b.Inlines, b.Level switch { 1 => 22, 2 => 19, 3 => 17, _ => 15 }, FontWeights.SemiBold),
        MdBlockKind.Code => new CodeBlockView(b.Code, b.Language),
        MdBlockKind.List => List(b),
        MdBlockKind.Quote => Quote(b),
        MdBlockKind.Table => Table(b),
        MdBlockKind.Rule => new Rectangle { Height = 1, Fill = Res("DividerStrokeColorDefaultBrush"), Margin = new Thickness(0, 4, 0, 4) },
        _ => Rich(b.Inlines),
    };

    private static RichTextBlock Rich(IReadOnlyList<MdInline> inlines, double? size = null, Windows.UI.Text.FontWeight? weight = null)
    {
        var rich = new RichTextBlock { TextWrapping = TextWrapping.Wrap, IsTextSelectionEnabled = true, LineHeight = 22 };
        if (size is { } s)
        {
            rich.FontSize = s;
            rich.LineHeight = s * 1.35;
            rich.Margin = new Thickness(0, 6, 0, 0);
        }
        if (weight is { } w)
        {
            rich.FontWeight = w;
        }
        var p = new Paragraph();
        foreach (MdInline i in inlines)
        {
            p.Inlines.Add(InlineOf(i));
        }
        rich.Blocks.Add(p);
        return rich;
    }

    private static Inline InlineOf(MdInline i)
    {
        switch (i.Kind)
        {
            case MdInlineKind.LineBreak:
                return new LineBreak();
            case MdInlineKind.Code:
                return Styled(new Run { Text = i.Text, FontFamily = Mono, Foreground = Res("AccentTextFillColorPrimaryBrush") }, i.Style);
            case MdInlineKind.Link when Uri.TryCreate(i.Url, UriKind.Absolute, out Uri? uri) && uri.Scheme is "http" or "https" or "mailto":
            {
                var link = new Hyperlink();
                link.Inlines.Add(Styled(new Run { Text = i.Text }, i.Style));
                ToolTipService.SetToolTip(link, uri.ToString());
                link.Click += async (_, _) =>
                {
                    if (OpenLink is { } open)
                    {
                        await open(uri);
                    }
                };
                return link;
            }
            default:
                return Styled(new Run { Text = i.Text }, i.Style);
        }
    }

    private static Inline Styled(Inline run, MdStyle style)
    {
        if (style.HasFlag(MdStyle.Bold))
        {
            run.FontWeight = FontWeights.SemiBold;
        }
        if (style.HasFlag(MdStyle.Italic))
        {
            run.FontStyle = Windows.UI.Text.FontStyle.Italic;
        }
        if (style.HasFlag(MdStyle.Strike))
        {
            run.TextDecorations = Windows.UI.Text.TextDecorations.Strikethrough;
        }
        return run;
    }

    private static StackPanel Blocks(IReadOnlyList<MdBlock> blocks)
    {
        var panel = new StackPanel { Spacing = 6 };
        foreach (MdBlock b in blocks)
        {
            panel.Children.Add(Render(b));
        }
        return panel;
    }

    private static StackPanel List(MdBlock b)
    {
        var panel = new StackPanel { Spacing = 4 };
        for (int n = 0; n < b.Items.Count; n++)
        {
            var row = new Grid { ColumnSpacing = 6 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(b.Ordered ? 26 : 16) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            var marker = new TextBlock
            {
                Text = b.Ordered ? $"{b.Start + n}." : "•",
                HorizontalAlignment = b.Ordered ? HorizontalAlignment.Right : HorizontalAlignment.Center,
                LineHeight = 22,
                Foreground = Res("TextFillColorSecondaryBrush"),
            };
            StackPanel content = Blocks(b.Items[n]);
            Grid.SetColumn(content, 1);
            row.Children.Add(marker);
            row.Children.Add(content);
            panel.Children.Add(row);
        }
        return panel;
    }

    private static Border Quote(MdBlock b) => new()
    {
        BorderBrush = Res("ControlStrongStrokeColorDefaultBrush"),
        BorderThickness = new Thickness(3, 0, 0, 0),
        Padding = new Thickness(12, 2, 0, 2),
        Child = Blocks(b.Children),
    };

    private static UIElement Table(MdBlock b)
    {
        var grid = new Grid();
        int columns = b.Columns.Count;
        for (int c = 0; c < columns; c++)
        {
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        }
        Brush line = Res("CardStrokeColorDefaultBrush");
        for (int r = 0; r < b.Rows.Count; r++)
        {
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            bool header = r < b.HeaderRows;
            for (int c = 0; c < columns; c++)
            {
                IReadOnlyList<MdInline> inlines = c < b.Rows[r].Count ? b.Rows[r][c].Inlines : [];
                RichTextBlock text = Rich(inlines, weight: header ? FontWeights.SemiBold : null);
                text.TextAlignment = b.Columns[c] switch
                {
                    MdAlign.Center => TextAlignment.Center,
                    MdAlign.Right => TextAlignment.Right,
                    _ => TextAlignment.Left,
                };
                var cell = new Border
                {
                    BorderBrush = line,
                    BorderThickness = new Thickness(0, 0, c < columns - 1 ? 1 : 0, r < b.Rows.Count - 1 ? 1 : 0),
                    Padding = new Thickness(10, 5, 10, 5),
                    Background = header ? Res("SubtleFillColorSecondaryBrush") : null,
                    Child = text,
                };
                Grid.SetRow(cell, r);
                Grid.SetColumn(cell, c);
                grid.Children.Add(cell);
            }
        }
        return new ScrollViewer
        {
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollMode = ScrollMode.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled,
            VerticalScrollMode = ScrollMode.Disabled,
            Content = new Border
            {
                BorderBrush = line, BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(6),
                HorizontalAlignment = HorizontalAlignment.Left, Child = grid,
            },
        };
    }
}

/// <summary>A code block: a header with the language and a Copy button, the code in a monospace font, scrolled
/// horizontally rather than wrapped. No syntax highlighting in v1.</summary>
public sealed partial class CodeBlockView : UserControl
{
    public CodeBlockView(string code, string? language)
    {
        Code = code;
        var copyText = new TextBlock { Text = Localization.Loc.Get("Chat_CodeCopy") };
        var copy = new Button
        {
            Padding = new Thickness(8, 2, 8, 2),
            Background = new SolidColorBrush(Microsoft.UI.Colors.Transparent),
            BorderThickness = new Thickness(0),
            Content = new StackPanel
            {
                Orientation = Orientation.Horizontal, Spacing = 6,
                Children = { new FontIcon { Glyph = "", FontSize = 12 }, copyText },
            },
        };
        Microsoft.UI.Xaml.Automation.AutomationProperties.SetName(copy, Localization.Loc.Get("Chat_CodeCopyName"));
        copy.Click += async (_, _) =>
        {
            Platform.ClipboardService.SetText(Code);
            copyText.Text = Localization.Loc.Get("Chat_CodeCopied");
            await Task.Delay(1500);
            copyText.Text = Localization.Loc.Get("Chat_CodeCopy");
        };
        var header = new Grid { Padding = new Thickness(12, 2, 4, 2) };
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        header.Children.Add(new TextBlock
        {
            Text = language ?? Localization.Loc.Get("Chat_CodeLanguageNone"), VerticalAlignment = VerticalAlignment.Center,
            Style = (Style)Application.Current.Resources["CaptionTextBlockStyle"],
            Foreground = (Brush)Application.Current.Resources["TextFillColorSecondaryBrush"],
        });
        Grid.SetColumn(copy, 1);
        header.Children.Add(copy);
        var body = new ScrollViewer
        {
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollMode = ScrollMode.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled,
            VerticalScrollMode = ScrollMode.Disabled,
            Padding = new Thickness(12, 8, 12, 10),
            Content = new TextBlock
            {
                Text = code, FontFamily = MarkdownView.Mono, FontSize = 13, TextWrapping = TextWrapping.NoWrap,
                IsTextSelectionEnabled = true,
            },
        };
        var rows = new Grid();
        rows.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        rows.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        Grid.SetRow(body, 1);
        rows.Children.Add(header);
        rows.Children.Add(body);
        Content = new Border
        {
            Background = (Brush)Application.Current.Resources["CardBackgroundFillColorSecondaryBrush"],
            BorderBrush = (Brush)Application.Current.Resources["CardStrokeColorDefaultBrush"],
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Child = rows,
        };
    }

    public string Code { get; }
}
