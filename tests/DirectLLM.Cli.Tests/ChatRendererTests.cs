using System.Text.RegularExpressions;
using DirectLLM.Cli.Chat;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Tests;

/// <summary>The chat renderer on fake piece streams, with colour on and off.</summary>
public partial class ChatRendererTests
{
    [GeneratedRegex("\e\\[[0-9;]*[A-Za-z]|\r")]
    private static partial Regex Escapes();

    private static string Plain(string s) => Escapes().Replace(s, "");

    /// <summary>A clock that advances one step per reading.</summary>
    private static Func<double> Clock(params double[] readings)
    {
        int i = 0;
        return () => readings[Math.Min(i++, readings.Length - 1)];
    }

    private static TextDelta R(string text) => new(true, text);
    private static TextDelta C(string text) => new(false, text);
    private static TextDelta Call(ToolCallDelta call) => new(false, "", call);

    /// <summary>Renders the deltas as the chat pipeline gives them, each reasoning delta one token.</summary>
    private static string Render(IEnumerable<TextDelta> pieces, bool colour, ThinkingDisplay display, bool interrupted = false,
        Func<double>? clock = null)
    {
        var w = new StringWriter();
        var r = new ChatRenderer(w, colour, display, clock);
        r.BeginReply();
        foreach (TextDelta p in pieces)
        {
            r.Write(p);
            if (p.IsReasoning)
            {
                r.ReasoningToken();
            }
        }
        r.EndReply(interrupted);
        return w.ToString();
    }

    /// <summary>Qwen3's shape: whitespace after &lt;think&gt; and before &lt;/think&gt;, two newlines before the answer.</summary>
    private static readonly TextDelta[] ThinkThenAnswer =
    [
        R("\n"), R("Let me"), R(" think."), R("\n"),
                C("\n\n"), C("The answer"), C(" is 5."),
    ];

    [Fact]
    public void ReasoningThenContentWithoutColourIsPlainText()
    {
        string s = Render(ThinkThenAnswer, colour: false, ThinkingDisplay.Full);
        Assert.Equal("Thinking…\nLet me think.\n\nThe answer is 5.\n", s);
        Assert.False(s.Contains('\e'));
    }

    [Fact]
    public void ReasoningIsGreyAndTheAnswerIsNot()
    {
        string s = Render(ThinkThenAnswer, colour: true, ThinkingDisplay.Full);
        Assert.Equal("Thinking…\nLet me think.\n\nThe answer is 5.\n", Plain(s));
        int think = s.IndexOf("Let me", StringComparison.Ordinal);
        Assert.True(s.LastIndexOf(Terminal.Grey, think, StringComparison.Ordinal) >= 0);
        // The last colour code before the answer is a reset.
        int answer = s.IndexOf("The answer", StringComparison.Ordinal);
        Assert.True(s.LastIndexOf(Terminal.Reset, answer, StringComparison.Ordinal) > s.LastIndexOf(Terminal.Grey, answer, StringComparison.Ordinal));
        Assert.EndsWith(Terminal.Reset + "\n", s);
    }

    [Fact]
    public void SummaryReplacesTheReasoningWithOneLine()
    {
        string plain = Render(ThinkThenAnswer, colour: false, ThinkingDisplay.Summary, clock: Clock(10, 12.5));
        Assert.Equal("thought for 4 tokens / 2.5s\nThe answer is 5.\n", plain);

        // On a terminal a "Thinking…" status shows while it thinks, then is cleared for the summary.
        string tty = Render(ThinkThenAnswer, colour: true, ThinkingDisplay.Summary, clock: Clock(10, 12.5));
        int status = tty.IndexOf("Thinking…", StringComparison.Ordinal);
        int clear = tty.IndexOf(Terminal.ClearLine, StringComparison.Ordinal);
        Assert.True(status >= 0 && clear > status);
        Assert.True(tty.IndexOf("thought for 4 tokens / 2.5s", StringComparison.Ordinal) > clear);
        Assert.DoesNotContain("Let me", tty);
    }

    [Fact]
    public void NoneShowsOnlyTheAnswer()
    {
        Assert.Equal("The answer is 5.\n", Render(ThinkThenAnswer, colour: false, ThinkingDisplay.None));
        Assert.Equal("The answer is 5.\n", Plain(Render(ThinkThenAnswer, colour: true, ThinkingDisplay.None)));
    }

    [Fact]
    public void WhitespaceOnlyReasoningShowsNothing()
    {
        TextDelta[] pieces = [R("\n\n"), C("Hi")];
        Assert.Equal("Hi\n", Render(pieces, colour: false, ThinkingDisplay.Full));
        Assert.Equal("Hi\n", Render(pieces, colour: false, ThinkingDisplay.Summary));
    }

    [Fact]
    public void ToolCallsGoOnLinesOfTheirOwn()
    {
        TextDelta[] pieces =
        [
            C("Let me check."),
            Call(new ToolCallDelta(0, "call_1", "get_weather", "")),
            Call(new ToolCallDelta(0, null, null, "{\"city\": \"Paris\"}")),
            Call(new ToolCallDelta(1, "call_2", "get_time", "")),
            Call(new ToolCallDelta(1, null, null, "{\"tz\": \"CET\"}")),
        ];
        const string expected = "Let me check.\ntool call: get_weather {\"city\": \"Paris\"}\ntool call: get_time {\"tz\": \"CET\"}\n";
        Assert.Equal(expected, Render(pieces, colour: false, ThinkingDisplay.Full));
        string tty = Render(pieces, colour: true, ThinkingDisplay.Full);
        Assert.Equal(expected, Plain(tty));
        Assert.Contains(Terminal.Cyan + "tool call: ", tty);
    }

    [Fact]
    public void ContentAfterAToolCallStartsANewLine()
    {
        TextDelta[] pieces =
        [
            Call(new ToolCallDelta(0, "c", "f", "{}")),
            C("\nDone."),
        ];
        Assert.Equal("tool call: f {}\nDone.\n", Render(pieces, colour: false, ThinkingDisplay.Full));
    }

    [Fact]
    public void CancelMidReasoningClosesTheLineAndResetsTheColour()
    {
        TextDelta[] pieces = [R("Hmm,"), R(" let")];
        Assert.Equal("Thinking…\nHmm, let\n[interrupted]\n", Render(pieces, colour: false, ThinkingDisplay.Full, interrupted: true));

        string tty = Render(pieces, colour: true, ThinkingDisplay.Full, interrupted: true);
        Assert.Equal("Thinking…\nHmm, let\n[interrupted]\n", Plain(tty));
        int note = tty.IndexOf("[interrupted]", StringComparison.Ordinal);
        Assert.True(tty.LastIndexOf(Terminal.Reset, note, StringComparison.Ordinal) > tty.LastIndexOf(" let", StringComparison.Ordinal));
        Assert.EndsWith(Terminal.Reset + "\n", tty);

        Assert.Equal("thought for 2 tokens / 1.0s\n[interrupted]\n",
            Render(pieces, colour: false, ThinkingDisplay.Summary, interrupted: true, clock: Clock(3, 4)));
    }

    [Fact]
    public void CancelMidAnswerKeepsTheText()
    {
        TextDelta[] pieces = [C("The ans")];
        Assert.Equal("The ans\n[interrupted]\n", Render(pieces, colour: false, ThinkingDisplay.Full, interrupted: true));
    }

    [Fact]
    public void CjkTextPassesThroughUnchanged()
    {
        TextDelta[] pieces = [R("用户问"), R("早上好"), C("早安。")];
        Assert.Equal("Thinking…\n用户问早上好\n\n早安。\n", Plain(Render(pieces, colour: true, ThinkingDisplay.Full)));
    }

    [Fact]
    public void StatsLineIsCompact()
    {
        var w = new StringWriter();
        var r = new ChatRenderer(w, colour: false, ThinkingDisplay.Full);
        r.WriteStats(new GenerationStats { PromptTokens = 18, ReusedTokens = 4, GeneratedTokens = 78, DecodeEvals = 77, DecodeSeconds = 0.5 });
        Assert.Equal("18 prompt tokens (4 cached) · 78 generated · 154.0 tok/s\n", w.ToString());

        w = new StringWriter();
        r = new ChatRenderer(w, colour: true, ThinkingDisplay.Full);
        r.WriteStats(new GenerationStats { PromptTokens = 5, GeneratedTokens = 3, FinishReason = FinishReason.Length });
        Assert.StartsWith(Terminal.Grey, w.ToString());
        Assert.Equal("5 prompt tokens · 3 generated · 0.0 tok/s · stopped at the token limit\n", Plain(w.ToString()));
    }

    [Fact]
    public void ThePipelinesFilterAndTheRendererKeepTagsOffTheScreen()
    {
        // The chat pipeline renders the think tags as text (Qwen3's added tokens and Qwen4's control tokens alike) and
        // its filter drops them: neither shows.
        var filter = new OutputFilter([], parseThinking: true);
        var w = new StringWriter();
        var r = new ChatRenderer(w, colour: false, ThinkingDisplay.Full);
        r.BeginReply();
        var reasoning = new System.Text.StringBuilder();
        var content = new System.Text.StringBuilder();
        foreach (string token in new[] { "<think>", "\nPlan", " it.\n", "</think>", "\n\n", "Done", "." })
        {
            foreach (TextDelta d in filter.Push(token))
            {
                r.Write(d);
                (d.IsReasoning ? reasoning : content).Append(d.Text);
            }
        }
        foreach (TextDelta d in filter.Flush())
        {
            r.Write(d);
            content.Append(d.Text);
        }
        r.EndReply();
        Assert.Equal("Thinking…\nPlan it.\n\nDone.\n", w.ToString());
        Assert.Equal("Plan it.", reasoning.ToString());
        Assert.Equal("Done.", content.ToString());
    }
}
