using System.Text;

namespace DirectLLM.Server;

/// <summary>A piece of parsed output: answer text or reasoning text.</summary>
public readonly record struct TextDelta(bool IsReasoning, string Text);

/// <summary>Splits a generated text stream into reasoning (inside &lt;think&gt;...&lt;/think&gt;) and content, incrementally.
/// Tags may arrive split across pieces: a suffix that could be the start of the next tag is held back until resolved.
/// Whitespace around the tags is trimmed (leading whitespace of each section, trailing whitespace before a tag), the way
/// llama.cpp's reasoning parser presents Qwen3 output.</summary>
public sealed class ThinkParser
{
    public const string OpenTag = "<think>";
    public const string CloseTag = "</think>";

    private readonly StringBuilder _buf = new();
    private bool _sectionStart = true;

    public ThinkParser(bool startInReasoning = false)
    {
        InReasoning = startInReasoning;
    }

    /// <summary>True while inside a think block.</summary>
    public bool InReasoning { get; private set; }

    /// <summary>Adds text and returns the deltas that can be emitted now.</summary>
    public List<TextDelta> Push(string text)
    {
        var output = new List<TextDelta>();
        if (text.Length == 0)
        {
            return output;
        }
        _buf.Append(text);
        while (true)
        {
            string all = _buf.ToString();
            string tag = InReasoning ? CloseTag : OpenTag;
            int at = all.IndexOf(tag, StringComparison.Ordinal);
            if (at >= 0)
            {
                // The section ends here: trailing whitespace before the tag is dropped.
                Emit(output, all[..at].TrimEnd());
                InReasoning = !InReasoning;
                _sectionStart = true;
                _buf.Clear().Append(all, at + tag.Length, all.Length - at - tag.Length);
                continue;
            }
            int hold = PartialSuffix(all, tag);
            string ready = all[..^hold];
            // Trailing whitespace may turn out to precede a tag: hold it too.
            string trimmed = ready.TrimEnd();
            Emit(output, trimmed);
            _buf.Remove(0, trimmed.Length);
            return output;
        }
    }

    /// <summary>Emits whatever is held back at the end of the stream.</summary>
    public List<TextDelta> Flush()
    {
        var output = new List<TextDelta>();
        string rest = _buf.ToString();
        _buf.Clear();
        Emit(output, InReasoning ? rest.TrimEnd() : rest);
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
        if (output.Count > 0 && output[^1].IsReasoning == InReasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + text };
        }
        else
        {
            output.Add(new TextDelta(InReasoning, text));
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
