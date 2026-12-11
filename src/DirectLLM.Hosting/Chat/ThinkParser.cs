using System.Text;

namespace DirectLLM.Hosting.Chat;

/// <summary>A piece of parsed output: answer text, reasoning text, or (<paramref name="ToolCall"/> set) a tool call
/// event, whose <paramref name="Text"/> is empty.</summary>
public readonly record struct TextDelta(bool IsReasoning, string Text, ToolCallDelta? ToolCall = null);

/// <summary>Splits a generated text stream into reasoning and content, incrementally. Only a single leading think
/// block is reasoning (llama.cpp's behaviour): &lt;think&gt; must come first in the generation (after optional
/// whitespace), or the prompt already opened it (<c>startInReasoning</c>). Everything after &lt;/think&gt;, or the whole
/// output when it does not start with &lt;think&gt;, is content, including any later literal tags.
/// Whitespace around the block is trimmed (leading whitespace of each section, trailing whitespace before
/// &lt;/think&gt;), the way llama.cpp's reasoning parser presents Qwen3 output. With an <c>endTag</c> (&lt;tool_call&gt;
/// when tools are on) the block also ends where the model starts a tool call without closing it; the tag and what
/// follows are content.</summary>
public sealed class ThinkParser
{
    public const string OpenTag = "<think>";
    public const string CloseTag = "</think>";

    private enum State
    {
        /// <summary>Nothing but whitespace seen yet: the output may still open a think block.</summary>
        Start,
        Reasoning,
        Content,
    }

    // Only text that is not yet resolved: a possible tag prefix and the whitespace before it.
    private readonly StringBuilder _held = new();
    private readonly string? _endTag;
    private State _state;
    private bool _sectionStart = true;

    public ThinkParser(bool startInReasoning = false, string? endTag = null)
    {
        _state = startInReasoning ? State.Reasoning : State.Start;
        _endTag = endTag;
    }

    /// <summary>True while inside the think block.</summary>
    public bool InReasoning => _state == State.Reasoning;

    /// <summary>Adds text and returns the deltas that can be emitted now.</summary>
    public List<TextDelta> Push(string text)
    {
        var output = new List<TextDelta>();
        if (text.Length == 0)
        {
            return output;
        }
        switch (_state)
        {
            case State.Content:
                Emit(output, text);
                break;
            case State.Start:
                PushStart(output, text);
                break;
            case State.Reasoning:
                PushReasoning(output, text);
                break;
        }
        return output;
    }

    private void PushStart(List<TextDelta> output, string text)
    {
        _held.Append(text);
        string all = _held.ToString();
        string rest = all.TrimStart();
        if (rest.Length == 0)
        {
            return; // only whitespace so far
        }
        if (rest.StartsWith(OpenTag, StringComparison.Ordinal))
        {
            _held.Clear();
            _state = State.Reasoning;
            _sectionStart = true;
            PushReasoning(output, rest[OpenTag.Length..]);
            return;
        }
        if (OpenTag.StartsWith(rest, StringComparison.Ordinal))
        {
            return; // could still become <think>
        }
        _held.Clear();
        _state = State.Content;
        _sectionStart = true;
        Emit(output, all);
    }

    private void PushReasoning(List<TextDelta> output, string text)
    {
        if (text.Length == 0)
        {
            return;
        }
        _held.Append(text);
        string all = _held.ToString();
        int at = all.IndexOf(CloseTag, StringComparison.Ordinal);
        int end = _endTag is null ? -1 : all.IndexOf(_endTag, StringComparison.Ordinal);
        if (at >= 0 || end >= 0)
        {
            // The block ends here: trailing whitespace before the tag is dropped. An end tag (not </think>) starts
            // the content.
            bool closed = at >= 0 && (end < 0 || at < end);
            int cut = closed ? at : end;
            Emit(output, all[..cut].TrimEnd());
            _held.Clear();
            _state = State.Content;
            _sectionStart = true;
            Emit(output, all[(closed ? at + CloseTag.Length : end)..]);
            return;
        }
        int hold = PartialSuffix(all, CloseTag);
        if (_endTag is not null)
        {
            hold = Math.Max(hold, PartialSuffix(all, _endTag));
        }
        // Trailing whitespace may turn out to precede the tag: hold it too.
        string ready = all[..^hold].TrimEnd();
        Emit(output, ready);
        _held.Remove(0, ready.Length);
    }

    /// <summary>Emits whatever is held back at the end of the stream.</summary>
    public List<TextDelta> Flush()
    {
        var output = new List<TextDelta>();
        string rest = _held.ToString();
        _held.Clear();
        if (_state == State.Start)
        {
            _state = State.Content;
        }
        Emit(output, _state == State.Reasoning ? rest.TrimEnd() : rest);
        return output;
    }

    private void Emit(List<TextDelta> output, string text)
    {
        if (_sectionStart)
        {
            text = text.TrimStart();
        }
        if (text.Length == 0)
        {
            return;
        }
        _sectionStart = false;
        bool reasoning = _state == State.Reasoning;
        if (output.Count > 0 && output[^1].IsReasoning == reasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + text };
        }
        else
        {
            output.Add(new TextDelta(reasoning, text));
        }
    }

    internal static int PartialSuffix(string text, string tag)
    {
        for (int k = Math.Min(tag.Length - 1, text.Length); k > 0; k--)
        {
            if (text.AsSpan(text.Length - k).SequenceEqual(tag.AsSpan(0, k)))
            {
                return k;
            }
        }
        return 0;
    }
}
