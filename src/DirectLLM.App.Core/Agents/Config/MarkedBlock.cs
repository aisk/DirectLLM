namespace DirectLLM.App.Agents.Config;

/// <summary>A block of lines between <see cref="Begin"/> and <see cref="End"/> at the end of a text file whose
/// comments start with <c>#</c> (TOML, shell-style rc files): appended after a blank line, replaced in place, removed
/// with the blank line before it (docs/design-app.md 11.4). Text outside the markers is untouched, and removing an
/// appended block gives the file back byte for byte. A file without a final line break gets one line break before the
/// block instead of a blank line, which is how removing it knows to take that line break away too.</summary>
public static class MarkedBlock
{
    public const string Begin = "# >>> DirectLLM >>>";
    public const string End = "# <<< DirectLLM <<<";

    /// <summary><paramref name="text"/> (null or empty: a new file) with the block holding <paramref name="body"/>.</summary>
    public static string Set(string? text, string body)
    {
        text ??= "";
        string nl = text.Contains("\r\n") ? "\r\n" : "\n";
        string block = Begin + nl + body.Replace("\r\n", "\n").Replace("\n", nl).TrimEnd('\r', '\n') + nl + End;
        if (Find(text) is (int start, int end))
        {
            return text[..start] + block + text[end..];
        }
        if (text.Length == 0)
        {
            return block + nl;
        }
        return text + nl + block + nl; // after a blank line, or after the missing final line break
    }

    /// <summary><paramref name="text"/> without the block and the blank line before it (or the line break before it,
    /// when no blank line separates it: <see cref="Set"/> found no final line break); unchanged without a block.</summary>
    public static string Remove(string text)
    {
        if (Find(text) is not (int start, int end))
        {
            return text;
        }
        string nl = text.Contains("\r\n") ? "\r\n" : "\n";
        if (text.AsSpan(end).StartsWith(nl))
        {
            end += nl.Length;
        }
        string before = text[..start];
        if (before.EndsWith(nl, StringComparison.Ordinal))
        {
            before = before[..^nl.Length];
        }
        return before + text[end..];
    }

    /// <summary>The body between the markers as in the file (line breaks as <c>\n</c>), or null.</summary>
    public static string? Get(string? text)
    {
        if (text is null || Find(text) is not (int start, int end))
        {
            return null;
        }
        string block = text[start..end].Replace("\r\n", "\n");
        return block[(Begin.Length + 1)..^(End.Length + 1)];
    }

    /// <summary>The block's range, from the start of its <see cref="Begin"/> line to the end of its <see cref="End"/>
    /// (its line break not included).</summary>
    private static (int Start, int End)? Find(string text)
    {
        int start = text.IndexOf(Begin, StringComparison.Ordinal);
        if (start < 0 || (start > 0 && text[start - 1] != '\n'))
        {
            return null;
        }
        int end = text.IndexOf(End, start, StringComparison.Ordinal);
        return end < 0 ? null : (start, end + End.Length);
    }
}
