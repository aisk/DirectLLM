using System.Globalization;
using DirectLLM.Hosting.Chat;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Chat;

/// <summary>How a reply's reasoning is shown.</summary>
internal enum ThinkingDisplay
{
    /// <summary>Streamed, grey, under a "Thinking…" header.</summary>
    Full,

    /// <summary>Only "thought for N tokens / Xs" (with a "Thinking…" status while it runs, on a terminal).</summary>
    Summary,

    /// <summary>Not at all: only the answer.</summary>
    None,
}

/// <summary>Writes replies to a <see cref="TextWriter"/> from the chat pipeline's deltas (<see cref="ChatRunner"/>): the
/// reasoning grey (or summarised, or not at all), the answer in the normal colour, tool calls on their own lines, and
/// the stats line. The reasoning ends where the answer or a call starts. Leading whitespace of each section and
/// trailing whitespace of the reasoning are dropped. Without <c>colour</c> nothing but plain text is written (no
/// escape codes, no line rewrites).</summary>
internal sealed class ChatRenderer(TextWriter output, bool colour, ThinkingDisplay thinking, Func<double>? clock = null)
{
    private enum Section
    {
        None,
        Reasoning,
        Content,
        ToolCall,
    }

    private readonly Func<double> _clock = clock ?? (() => Environment.TickCount64 / 1000.0);
    private Section _section;
    private bool _atLineStart = true;
    private bool _sectionStarted; // the section wrote something visible
    private string _heldSpace = ""; // trailing whitespace of the reasoning, written only if more text follows
    private int _reasoningTokens;
    private double _reasoningStart;
    private bool _reasoningHasText;
    private bool _statusShown;

    public ThinkingDisplay Thinking { get; set; } = thinking;
    public bool Colour => colour;

    /// <summary>Starts a reply.</summary>
    public void BeginReply()
    {
        _section = Section.None;
        _atLineStart = true;
        _sectionStarted = false;
        _heldSpace = "";
        _reasoningTokens = 0;
        _reasoningHasText = false;
        _statusShown = false;
    }

    public void Write(TextDelta delta)
    {
        if (delta.ToolCall is { } call)
        {
            WriteToolCall(call);
        }
        else if (delta.IsReasoning)
        {
            WriteReasoning(delta.Text);
        }
        else
        {
            WriteContent(delta.Text);
        }
    }

    /// <summary>Counts a generated token of the reasoning, for the summary ("thought for N tokens").</summary>
    public void ReasoningToken() => _reasoningTokens++;

    /// <summary>Ends a reply: closes an open section and the line; <paramref name="interrupted"/> adds a note.</summary>
    public void EndReply(bool interrupted = false)
    {
        EndReasoning(beforeAnswer: false);
        EndToolCall();
        Paint(Terminal.Reset);
        if (!_atLineStart)
        {
            Text("\n");
        }
        if (interrupted)
        {
            Note("[interrupted]");
        }
        _section = Section.None;
        output.Flush();
    }

    /// <summary>The line after a reply: prompt and generated tokens, decode speed, and why it stopped early.</summary>
    public void WriteStats(GenerationStats s)
    {
        var parts = new List<string>
        {
            s.ReusedTokens > 0 ? $"{s.PromptTokens} prompt tokens ({s.ReusedTokens} cached)" : $"{s.PromptTokens} prompt tokens",
            $"{s.GeneratedTokens} generated",
            string.Create(CultureInfo.InvariantCulture, $"{s.DecodeTokensPerSecond:F1} tok/s"),
        };
        if (s.FinishReason == FinishReason.Length)
        {
            parts.Add("stopped at the token limit");
        }
        Note(string.Join(" · ", parts));
    }

    /// <summary>A grey line (command output, hints).</summary>
    public void Note(string text)
    {
        Paint(Terminal.Grey);
        Text(text);
        Paint(Terminal.Reset);
        Text("\n");
        output.Flush();
    }

    /// <summary>A red line.</summary>
    public void Error(string text)
    {
        Paint(Terminal.Red);
        Text(text);
        Paint(Terminal.Reset);
        Text("\n");
        output.Flush();
    }

    private void WriteReasoning(string text)
    {
        if (_section != Section.Reasoning)
        {
            EndToolCall();
            _section = Section.Reasoning;
            _sectionStarted = false;
            _heldSpace = "";
            _reasoningHasText = false;
            _reasoningStart = _clock();
        }
        if (Thinking == ThinkingDisplay.Summary && colour && !_statusShown)
        {
            // A status while it thinks, replaced by the summary when it is done.
            BreakLine();
            Paint(Terminal.Grey);
            Text("Thinking…");
            Paint(Terminal.Reset);
            _statusShown = true;
            output.Flush();
        }
        if (!_sectionStarted)
        {
            text = text.TrimStart();
        }
        if (text.Length == 0)
        {
            return;
        }
        _reasoningHasText = true;
        if (Thinking != ThinkingDisplay.Full)
        {
            return;
        }
        if (!_sectionStarted)
        {
            BreakLine();
            Paint(Terminal.Grey);
            Text("Thinking…\n");
            _sectionStarted = true;
        }
        string body = text.TrimEnd();
        if (body.Length == 0)
        {
            _heldSpace += text;
            return;
        }
        Paint(Terminal.Grey);
        Text(_heldSpace + body);
        Paint(Terminal.Reset);
        _heldSpace = text[body.Length..];
        output.Flush();
    }

    /// <summary>Closes the reasoning: a blank line before the answer (<paramref name="beforeAnswer"/>), else only the
    /// end of the line.</summary>
    private void EndReasoning(bool beforeAnswer = true)
    {
        if (_section != Section.Reasoning)
        {
            return;
        }
        _section = Section.None;
        double seconds = Math.Max(0, _clock() - _reasoningStart);
        if (_statusShown)
        {
            Text(Terminal.ClearLine);
            _atLineStart = true;
            _statusShown = false;
        }
        if (Thinking == ThinkingDisplay.Full && _sectionStarted)
        {
            Paint(Terminal.Reset);
            Text(beforeAnswer ? "\n\n" : "\n");
        }
        else if (Thinking == ThinkingDisplay.Summary && _reasoningHasText)
        {
            Note(string.Create(CultureInfo.InvariantCulture, $"thought for {_reasoningTokens} token{(_reasoningTokens == 1 ? "" : "s")} / {seconds:F1}s"));
        }
        _heldSpace = "";
        output.Flush();
    }

    private void WriteContent(string text)
    {
        EndReasoning();
        EndToolCall();
        if (_section != Section.Content)
        {
            _section = Section.Content;
            _sectionStarted = false;
        }
        if (!_sectionStarted)
        {
            text = text.TrimStart();
            if (text.Length == 0)
            {
                return;
            }
            _sectionStarted = true;
        }
        Text(text);
        output.Flush();
    }

    private void WriteToolCall(ToolCallDelta call)
    {
        EndReasoning();
        if (call.Name is not null)
        {
            // A new call: on a line of its own.
            EndToolCall();
            BreakLine();
            Paint(Terminal.Cyan);
            Text("tool call: ");
            Paint(Terminal.Bold);
            Text(call.Name);
            Paint(Terminal.Reset);
            Text(" ");
            _section = Section.ToolCall;
        }
        if (call.Arguments.Length > 0)
        {
            Text(call.Arguments);
        }
        output.Flush();
    }

    private void EndToolCall()
    {
        if (_section == Section.ToolCall)
        {
            _section = Section.None;
            BreakLine();
        }
    }

    /// <summary>Ends the current line unless at the start of one.</summary>
    private void BreakLine()
    {
        if (!_atLineStart)
        {
            Text("\n");
        }
    }

    private void Text(string text)
    {
        if (text.Length == 0)
        {
            return;
        }
        output.Write(text);
        _atLineStart = text[^1] == '\n';
    }

    private void Paint(string code)
    {
        if (colour)
        {
            output.Write(code);
        }
    }
}
