using DirectLLM.Cli.Chat;

namespace DirectLLM.Cli.Tests;

/// <summary>Reading messages (multi-line input) and measuring terminal text.</summary>
public class ChatInputTests
{
    private static (List<string?> Messages, string Output) ReadAll(string input, bool echo = false)
    {
        var output = new StringWriter();
        var reader = new InputReader(new StringReader(input), output, colour: false, echo);
        var messages = new List<string?>();
        string? m;
        do
        {
            m = reader.Read();
            messages.Add(m);
        }
        while (m is not null);
        return (messages, output.ToString());
    }

    [Fact]
    public void OneLinePerMessageAfterAPrompt()
    {
        (List<string?> messages, string output) = ReadAll("hello\nworld\n");
        Assert.Equal(["hello", "world", null], messages);
        Assert.Equal("> > > ", output);
    }

    [Fact]
    public void TrailingBackslashContinuesTheLine()
    {
        (List<string?> messages, string output) = ReadAll("first \\\nsecond\\\nthird\nnext\n");
        Assert.Equal(["first \nsecond\nthird", "next", null], messages);
        Assert.StartsWith("> . . > ", output);
    }

    [Fact]
    public void FencedBlockKeepsItsLinesAndBlankLines()
    {
        (List<string?> messages, _) = ReadAll("\"\"\"\nline 1\n\n  line 3\\\n\"\"\"\nafter\n");
        Assert.Equal(["line 1\n\n  line 3\\", "after", null], messages);
    }

    [Fact]
    public void FenceMayShareLinesWithText()
    {
        (List<string?> messages, _) = ReadAll("\"\"\"one\ntwo\"\"\"\n\"\"\"single\"\"\"\n");
        Assert.Equal(["one\ntwo", "single", null], messages);
    }

    [Fact]
    public void EndOfInputInsideABlockEndsTheMessage()
    {
        (List<string?> messages, _) = ReadAll("\"\"\"\nunfinished");
        Assert.Equal(["unfinished", null], messages);
        (messages, _) = ReadAll("dangling\\");
        Assert.Equal(["dangling", null], messages);
    }

    [Fact]
    public void EchoRepeatsScriptedInput()
    {
        (_, string output) = ReadAll("hi\n", echo: true);
        Assert.Equal("> hi\n> ", output);
    }

    [Fact]
    public void ColouredPromptIsWrappedInEscapes()
    {
        var output = new StringWriter();
        new InputReader(new StringReader("x\n"), output, colour: true).Read();
        Assert.Contains(Terminal.Reset, output.ToString());
        Assert.Contains("> ", output.ToString());
    }

    [Theory]
    [InlineData("abc", 3)]
    [InlineData("中文", 4)]
    [InlineData("日本語ab", 8)]
    [InlineData("한국어", 6)]
    [InlineData("ＡＢ", 4)] // fullwidth Latin
    [InlineData("é", 1)] // e + combining acute
    [InlineData("😀", 2)]
    [InlineData("a\tb", 2)] // control characters take no columns
    public void DisplayWidthCountsWideCharactersTwice(string text, int width) => Assert.Equal(width, Terminal.DisplayWidth(text));

    [Fact]
    public void TruncateNeverSplitsAWideCharacter()
    {
        Assert.Equal("Loading 模型.gguf", Terminal.Truncate("Loading 模型.gguf", 40));
        string cut = Terminal.Truncate("Loading 很长的模型名称.gguf", 13);
        Assert.Equal("Loading 很长…", cut);
        Assert.True(Terminal.DisplayWidth(cut) <= 13);
        // One column left before a wide character: it does not fit.
        Assert.Equal("ab…", Terminal.Truncate("ab中文字", 4));
        Assert.Equal("", Terminal.Truncate("abc", 0));
    }

    [Fact]
    public void StatusLineWritesNothingWhenNotATerminal()
    {
        var w = new StringWriter();
        var status = new StatusLine(w, terminal: false);
        status.Show("Loading x…");
        status.Line("warning: something");
        status.Clear();
        Assert.Equal("warning: something" + Environment.NewLine, w.ToString());
    }

    [Fact]
    public void StatusLineRewritesItselfOnATerminal()
    {
        var w = new StringWriter();
        var status = new StatusLine(w, terminal: true);
        status.Show("Loading x…");
        status.Line("warning: w");
        status.Clear();
        string s = w.ToString();
        Assert.StartsWith(Terminal.ClearLine, s);
        Assert.Contains(Terminal.ClearLine + "warning: w", s);
        Assert.EndsWith(Terminal.ClearLine, s);
        Assert.Equal(2, s.Split("Loading x…").Length - 1);
    }
}
