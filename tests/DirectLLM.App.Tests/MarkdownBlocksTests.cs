using DirectLLM.App.Markdown;

namespace DirectLLM.App.Tests;

public class MarkdownBlocksTests
{
    [Fact]
    public void ParagraphWithEmphasisCodeAndLink()
    {
        IReadOnlyList<MdBlock> blocks = MarkdownBlocks.Parse("Use **bold**, *it*, ~~old~~ and `List<T>.Sort()`; see [docs](https://example.com).");
        MdBlock p = Assert.Single(blocks);
        Assert.Equal(MdBlockKind.Paragraph, p.Kind);
        Assert.Contains(p.Inlines, i => i is { Kind: MdInlineKind.Text, Text: "bold", Style: MdStyle.Bold });
        Assert.Contains(p.Inlines, i => i is { Kind: MdInlineKind.Text, Text: "it", Style: MdStyle.Italic });
        Assert.Contains(p.Inlines, i => i is { Kind: MdInlineKind.Text, Text: "old", Style: MdStyle.Strike });
        Assert.Contains(p.Inlines, i => i is { Kind: MdInlineKind.Code, Text: "List<T>.Sort()" });
        Assert.Contains(p.Inlines, i => i is { Kind: MdInlineKind.Link, Text: "docs", Url: "https://example.com" });
        Assert.Equal("Use bold, it, old and List<T>.Sort(); see docs.", p.PlainText);
    }

    [Fact]
    public void HeadingsCodeListsQuotesRulesAndTables()
    {
        const string text = """
            # Title
            ## Sub

            ```csharp
            var xs = new List<int> { 3, 1, 2 };
            xs.Sort();
            ```

            - one
            - two
              1. nested

            3. three
            4. four

            > quoted

            ---

            | Name | Size |
            |:-----|-----:|
            | a    | 1    |
            | b    | 2    |
            """;
        IReadOnlyList<MdBlock> blocks = MarkdownBlocks.Parse(text);
        Assert.Equal(
            [MdBlockKind.Heading, MdBlockKind.Heading, MdBlockKind.Code, MdBlockKind.List, MdBlockKind.List, MdBlockKind.Quote,
             MdBlockKind.Rule, MdBlockKind.Table],
            blocks.Select(b => b.Kind));
        Assert.Equal(1, blocks[0].Level);
        Assert.Equal(2, blocks[1].Level);
        Assert.Equal("csharp", blocks[2].Language);
        Assert.Equal("var xs = new List<int> { 3, 1, 2 };\nxs.Sort();", blocks[2].Code);
        Assert.False(blocks[3].Ordered);
        Assert.Equal(2, blocks[3].Items.Count);
        Assert.Equal(MdBlockKind.List, blocks[3].Items[1][1].Kind);
        Assert.True(blocks[3].Items[1][1].Ordered);
        Assert.True(blocks[4].Ordered);
        Assert.Equal(3, blocks[4].Start);
        Assert.Equal("quoted", Assert.Single(blocks[5].Children).PlainText);
        MdBlock table = blocks[7];
        Assert.Equal(1, table.HeaderRows);
        Assert.Equal(3, table.Rows.Count);
        Assert.Equal([MdAlign.Left, MdAlign.Right], table.Columns);
        Assert.Equal("Size", table.Rows[0][1].Inlines[0].Text);
        Assert.Equal("2", table.Rows[2][1].Inlines[0].Text);
    }

    [Fact]
    public void AnUnclosedFenceIsOneOpenCodeBlock()
    {
        IReadOnlyList<MdBlock> blocks = MarkdownBlocks.Parse("Here:\n\n```python\nprint(1)\nprint(");
        Assert.Equal([MdBlockKind.Paragraph, MdBlockKind.Code], blocks.Select(b => b.Kind));
        Assert.Equal("python", blocks[1].Language);
        Assert.Equal("print(1)\nprint(", blocks[1].Code);
    }

    [Fact]
    public void WhileStreamingOnlyTheLastBlockChanges()
    {
        const string full = "First paragraph.\n\n```js\nlet a = 1;\n```\n\nSecond **paragraph** with more text.";
        IReadOnlyList<MdBlock>? previous = null;
        for (int n = 1; n <= full.Length; n++)
        {
            IReadOnlyList<MdBlock> blocks = MarkdownBlocks.Parse(full[..n]);
            if (previous is not null && blocks.Count > 0)
            {
                // Every block but the previous last one is unchanged (same source), so a renderer keeps it.
                for (int i = 0; i < previous.Count - 1 && i < blocks.Count; i++)
                {
                    Assert.Equal(previous[i].Source, blocks[i].Source);
                }
            }
            previous = blocks;
        }
        Assert.Equal(3, previous!.Count);
    }

    [Fact]
    public void RawHtmlIsText()
    {
        MdBlock p = Assert.Single(MarkdownBlocks.Parse("a <b>bold</b> <script>x</script>"));
        Assert.Equal("a <b>bold</b> <script>x</script>", p.PlainText);
        Assert.All(p.Inlines, i => Assert.Equal(MdStyle.None, i.Style));
    }

    [Fact]
    public void EmptyTextHasNoBlocks() => Assert.Empty(MarkdownBlocks.Parse(""));
}
