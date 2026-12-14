using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>Collects a rendered prompt: template text is split at <see cref="ChatTemplate.Tags"/>, data is kept whole;
/// adjacent text merges into one segment.</summary>
internal sealed class ChatTemplateWriter
{
    private readonly List<ChatSegment> _segments = [];
    private readonly StringBuilder _text = new();

    /// <summary>Message data (contents, names, arguments): never read as tags.</summary>
    public void Data(string s) => _text.Append(s);

    /// <summary>The template's own text: its tags become tag segments.</summary>
    public void Template(string s)
    {
        int pos = 0;
        while (pos < s.Length)
        {
            int at = -1;
            string? tag = null;
            foreach (string t in ChatTemplate.Tags)
            {
                int i = s.IndexOf(t, pos, StringComparison.Ordinal);
                if (i >= 0 && (at < 0 || i < at))
                {
                    at = i;
                    tag = t;
                }
            }
            if (tag is null)
            {
                _text.Append(s, pos, s.Length - pos);
                return;
            }
            _text.Append(s, pos, at - pos);
            FlushText();
            _segments.Add(new ChatSegment(tag, true));
            pos = at + tag.Length;
        }
    }

    private void FlushText()
    {
        if (_text.Length > 0)
        {
            _segments.Add(new ChatSegment(_text.ToString(), false));
            _text.Clear();
        }
    }

    public List<ChatSegment> Finish()
    {
        FlushText();
        return _segments;
    }
}
