namespace DirectLLM.Hosting.Chat;

/// <summary>Turns raw generated text into reasoning, content and tool call deltas: first the think-block split (when
/// enabled), then the tool calls (when the request has tools), then stop strings on the content only, so reasoning,
/// the think tags and tool calls never trigger a stop.</summary>
public sealed class OutputFilter
{
    private readonly ThinkParser? _think;
    private readonly ToolCallParser? _tools;
    private readonly StopStringFilter _stop;

    public OutputFilter(IEnumerable<string> stops, bool parseThinking, bool startInReasoning = false, ToolCallParser? tools = null)
    {
        _tools = tools;
        _think = parseThinking ? new ThinkParser(startInReasoning, tools is null ? null : ToolCallParser.OpenTag) : null;
        _stop = new StopStringFilter(stops);
    }

    /// <summary>True once a stop string ended the content or a single tool call finished; further input is ignored.</summary>
    public bool Stopped => _stop.Stopped || _tools?.Done == true;

    /// <summary>True while the output is inside the think block.</summary>
    public bool InReasoning => _think?.InReasoning == true;

    /// <summary>The stop string that ended the content, if one did.</summary>
    public string? MatchedStop => _stop.MatchedStop;

    /// <summary>The tool call parser, if the request has tools.</summary>
    public ToolCallParser? Tools => _tools;

    /// <summary>Adds generated text and returns what can be emitted now.</summary>
    public List<TextDelta> Push(string text)
    {
        var output = new List<TextDelta>();
        if (Stopped || text.Length == 0)
        {
            return output;
        }
        if (_think == null)
        {
            Content(output, text, flush: false);
            return output;
        }
        foreach (TextDelta d in _think.Push(text))
        {
            Route(output, d, flush: false);
        }
        return output;
    }

    /// <summary>Releases held-back text at the end of the stream.</summary>
    public List<TextDelta> Flush()
    {
        var output = new List<TextDelta>();
        if (Stopped)
        {
            return output;
        }
        if (_think != null)
        {
            foreach (TextDelta d in _think.Flush())
            {
                Route(output, d, flush: false);
            }
        }
        Content(output, "", flush: true);
        return output;
    }

    private void Route(List<TextDelta> output, TextDelta d, bool flush)
    {
        if (Stopped)
        {
            return;
        }
        if (d.IsReasoning)
        {
            Add(output, d);
        }
        else
        {
            Content(output, d.Text, flush);
        }
    }

    /// <summary>Content text through the tool call parser (if any), then the stop strings.</summary>
    private void Content(List<TextDelta> output, string text, bool flush)
    {
        if (_tools == null)
        {
            Add(output, new TextDelta(false, _stop.Push(text)));
            if (flush)
            {
                Add(output, new TextDelta(false, _stop.Flush()));
            }
            return;
        }
        var parsed = _tools.Push(text);
        if (flush)
        {
            parsed.AddRange(_tools.Flush());
        }
        foreach (TextDelta d in parsed)
        {
            if (_stop.Stopped)
            {
                return;
            }
            Add(output, d.ToolCall is null ? new TextDelta(false, _stop.Push(d.Text)) : d);
        }
        if (flush)
        {
            Add(output, new TextDelta(false, _stop.Flush()));
        }
    }

    private static void Add(List<TextDelta> output, TextDelta d)
    {
        if (d.ToolCall is null && d.Text.Length == 0)
        {
            return;
        }
        if (d.ToolCall is null && output.Count > 0 && output[^1].ToolCall is null && output[^1].IsReasoning == d.IsReasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + d.Text };
        }
        else
        {
            output.Add(d);
        }
    }
}
