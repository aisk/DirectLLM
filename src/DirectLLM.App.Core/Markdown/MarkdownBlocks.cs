using System.Text;
using Markdig;
using Markdig.Extensions.Tables;
using Markdig.Syntax;
using Markdig.Syntax.Inlines;

namespace DirectLLM.App.Markdown;

public enum MdBlockKind
{
    Paragraph,
    Heading,
    Code,
    List,
    Quote,
    Table,
    Rule,
}

public enum MdInlineKind
{
    Text,
    Code,
    LineBreak,
    Link,
}

[Flags]
public enum MdStyle
{
    None = 0,
    Bold = 1,
    Italic = 2,
    Strike = 4,
}

public enum MdAlign
{
    Left,
    Center,
    Right,
}

/// <summary>A run of inline text with one style. A <see cref="MdInlineKind.Link"/> carries its target in
/// <see cref="Url"/> and its text (flattened) in <see cref="Text"/>.</summary>
public sealed record MdInline(MdInlineKind Kind, string Text, MdStyle Style = MdStyle.None, string? Url = null);

/// <summary>A table cell: its inlines.</summary>
public sealed record MdCell(IReadOnlyList<MdInline> Inlines);

/// <summary>One block of a chat answer, as plain data the WinUI side turns into controls
/// (docs/design-app.md 7.5). <see cref="Source"/> is the block's markdown: a renderer keeps the controls of
/// a block whose source did not change, so while an answer streams only the last block is rebuilt.</summary>
public sealed record MdBlock
{
    public required MdBlockKind Kind { get; init; }

    /// <summary>The block's markdown source (its span in the text).</summary>
    public required string Source { get; init; }

    /// <summary>Paragraph and heading text.</summary>
    public IReadOnlyList<MdInline> Inlines { get; init; } = [];

    /// <summary>Heading level, 1 to 6.</summary>
    public int Level { get; init; }

    /// <summary>A code block's language (the fence's info string), or null.</summary>
    public string? Language { get; init; }

    /// <summary>A code block's text, without the fences.</summary>
    public string Code { get; init; } = "";

    /// <summary>A list is numbered (from <see cref="Start"/>).</summary>
    public bool Ordered { get; init; }

    public int Start { get; init; } = 1;

    /// <summary>A list's items, each a list of blocks.</summary>
    public IReadOnlyList<IReadOnlyList<MdBlock>> Items { get; init; } = [];

    /// <summary>A block quote's blocks.</summary>
    public IReadOnlyList<MdBlock> Children { get; init; } = [];

    /// <summary>A table's rows; the first <see cref="HeaderRows"/> are the header.</summary>
    public IReadOnlyList<IReadOnlyList<MdCell>> Rows { get; init; } = [];

    public int HeaderRows { get; init; }

    /// <summary>A table's column alignments.</summary>
    public IReadOnlyList<MdAlign> Columns { get; init; } = [];

    /// <summary>The text of the block without markup (headings, paragraphs; code blocks give their code).</summary>
    public string PlainText => Kind == MdBlockKind.Code ? Code : string.Concat(Inlines.Select(i => i.Kind == MdInlineKind.LineBreak ? "\n" : i.Text));
}

/// <summary>Parses chat answers with Markdig into <see cref="MdBlock"/>s: paragraphs, headings, emphasis, inline code,
/// fenced and indented code, lists, block quotes, links, thematic breaks and pipe tables. Raw HTML is kept as text.
/// Partial input (an answer still streaming) parses as far as it goes: an unclosed fence is one open code block.</summary>
public static class MarkdownBlocks
{
    private static readonly MarkdownPipeline Pipeline = new MarkdownPipelineBuilder()
        .UsePipeTables()
        .UseEmphasisExtras(Markdig.Extensions.EmphasisExtras.EmphasisExtraOptions.Strikethrough)
        .UseAutoLinks()
        .DisableHtml()
        .Build();

    public static IReadOnlyList<MdBlock> Parse(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return [];
        }
        // Code blocks keep their lines as written: one line ending, whatever the text came with.
        text = text.ReplaceLineEndings("\n");
        MarkdownDocument doc = Markdig.Markdown.Parse(text, Pipeline);
        return Blocks(doc, text);
    }

    private static List<MdBlock> Blocks(ContainerBlock container, string text)
    {
        var list = new List<MdBlock>();
        foreach (Block b in container)
        {
            if (Convert(b, text) is { } block)
            {
                list.Add(block);
            }
        }
        return list;
    }

    private static string SourceOf(Block b, string text)
    {
        int start = Math.Clamp(b.Span.Start, 0, text.Length);
        int end = Math.Clamp(b.Span.End + 1, start, text.Length);
        return text[start..end];
    }

    private static MdBlock? Convert(Block b, string text)
    {
        string source = SourceOf(b, text);
        switch (b)
        {
            case HeadingBlock h:
                return new MdBlock { Kind = MdBlockKind.Heading, Source = source, Level = h.Level, Inlines = Inlines(h.Inline) };
            case FencedCodeBlock f:
                return new MdBlock
                {
                    Kind = MdBlockKind.Code, Source = source, Code = f.Lines.ToString(),
                    Language = string.IsNullOrWhiteSpace(f.Info) ? null : f.Info.Trim(),
                };
            case CodeBlock c:
                return new MdBlock { Kind = MdBlockKind.Code, Source = source, Code = c.Lines.ToString() };
            case ParagraphBlock p:
                return new MdBlock { Kind = MdBlockKind.Paragraph, Source = source, Inlines = Inlines(p.Inline) };
            case ThematicBreakBlock:
                return new MdBlock { Kind = MdBlockKind.Rule, Source = source };
            case ListBlock l:
                return new MdBlock
                {
                    Kind = MdBlockKind.List, Source = source, Ordered = l.IsOrdered,
                    Start = l.IsOrdered && int.TryParse(l.OrderedStart, out int start) ? start : 1,
                    Items = l.OfType<ListItemBlock>().Select(i => (IReadOnlyList<MdBlock>)Blocks(i, text)).ToArray(),
                };
            case QuoteBlock q:
                return new MdBlock { Kind = MdBlockKind.Quote, Source = source, Children = Blocks(q, text) };
            case Table t:
                return TableOf(t, source, text);
            case HtmlBlock html:
                // DisableHtml keeps HTML out of the parse; anything left is shown as written.
                return new MdBlock { Kind = MdBlockKind.Paragraph, Source = source, Inlines = [new MdInline(MdInlineKind.Text, html.Lines.ToString())] };
            case LinkReferenceDefinitionGroup or BlankLineBlock:
                return null;
            case ContainerBlock other:
                // Anything else that holds blocks (an extension's container): its blocks as a quote-less group.
                return new MdBlock { Kind = MdBlockKind.Quote, Source = source, Children = Blocks(other, text) };
            case LeafBlock leaf:
                return new MdBlock { Kind = MdBlockKind.Paragraph, Source = source, Inlines = [new MdInline(MdInlineKind.Text, leaf.Lines.ToString())] };
            default:
                return null;
        }
    }

    private static MdBlock TableOf(Table t, string source, string text)
    {
        var rows = new List<IReadOnlyList<MdCell>>();
        int header = 0;
        foreach (TableRow row in t.OfType<TableRow>())
        {
            if (row.IsHeader && rows.Count == header)
            {
                header++;
            }
            rows.Add(row.OfType<TableCell>().Select(c => new MdCell(c.OfType<LeafBlock>().SelectMany(l => Inlines(l.Inline)).ToArray())).ToArray());
        }
        int columns = rows.Count == 0 ? 0 : rows.Max(r => r.Count);
        MdAlign[] align = Enumerable.Range(0, columns).Select(i => i < t.ColumnDefinitions.Count
            ? t.ColumnDefinitions[i].Alignment switch
            {
                TableColumnAlign.Center => MdAlign.Center,
                TableColumnAlign.Right => MdAlign.Right,
                _ => MdAlign.Left,
            }
            : MdAlign.Left).ToArray();
        return new MdBlock { Kind = MdBlockKind.Table, Source = source, Rows = rows, HeaderRows = header, Columns = align };
    }

    private static IReadOnlyList<MdInline> Inlines(ContainerInline? container)
    {
        var list = new List<MdInline>();
        if (container is not null)
        {
            Walk(container, MdStyle.None, list);
        }
        return Merge(list);
    }

    private static void Walk(ContainerInline container, MdStyle style, List<MdInline> list)
    {
        for (Inline? i = container.FirstChild; i is not null; i = i.NextSibling)
        {
            switch (i)
            {
                case LiteralInline lit:
                    list.Add(new MdInline(MdInlineKind.Text, lit.Content.ToString(), style));
                    break;
                case CodeInline code:
                    list.Add(new MdInline(MdInlineKind.Code, code.Content, style));
                    break;
                case LineBreakInline br:
                    list.Add(br.IsHard ? new MdInline(MdInlineKind.LineBreak, "") : new MdInline(MdInlineKind.Text, " ", style));
                    break;
                case HtmlEntityInline entity:
                    list.Add(new MdInline(MdInlineKind.Text, entity.Transcoded.ToString(), style));
                    break;
                case HtmlInline html:
                    list.Add(new MdInline(MdInlineKind.Text, html.Tag, style));
                    break;
                case AutolinkInline auto:
                    list.Add(new MdInline(MdInlineKind.Link, auto.Url, style, auto.IsEmail ? "mailto:" + auto.Url : auto.Url));
                    break;
                case LinkInline link:
                {
                    string label = PlainText(link);
                    if (link.IsImage)
                    {
                        // No images in v1: the alt text, linked to the image.
                        label = label.Length > 0 ? label : Localization.Loc.Get("Chat_MarkdownImage");
                    }
                    list.Add(new MdInline(MdInlineKind.Link, label.Length > 0 ? label : link.Url ?? "", style, link.Url));
                    break;
                }
                case EmphasisInline em:
                {
                    MdStyle add = em.DelimiterChar == '~' ? MdStyle.Strike
                        : em.DelimiterCount >= 3 ? MdStyle.Bold | MdStyle.Italic
                        : em.DelimiterCount == 2 ? MdStyle.Bold : MdStyle.Italic;
                    Walk(em, style | add, list);
                    break;
                }
                case ContainerInline other:
                    Walk(other, style, list);
                    break;
            }
        }
    }

    private static string PlainText(ContainerInline container)
    {
        var sb = new StringBuilder();
        for (Inline? i = container.FirstChild; i is not null; i = i.NextSibling)
        {
            switch (i)
            {
                case LiteralInline lit:
                    sb.Append(lit.Content.ToString());
                    break;
                case CodeInline code:
                    sb.Append(code.Content);
                    break;
                case ContainerInline c:
                    sb.Append(PlainText(c));
                    break;
            }
        }
        return sb.ToString();
    }

    /// <summary>Joins neighbouring text runs of the same style (the parser splits text at every delimiter it
    /// considered).</summary>
    private static List<MdInline> Merge(List<MdInline> list)
    {
        var merged = new List<MdInline>(list.Count);
        foreach (MdInline i in list)
        {
            if (merged.Count > 0 && i.Kind == MdInlineKind.Text && merged[^1] is { Kind: MdInlineKind.Text } last && last.Style == i.Style)
            {
                merged[^1] = last with { Text = last.Text + i.Text };
            }
            else
            {
                merged.Add(i);
            }
        }
        return merged;
    }
}
