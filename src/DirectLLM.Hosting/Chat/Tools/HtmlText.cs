using System.Net;
using System.Text;
using System.Text.RegularExpressions;

namespace DirectLLM.Hosting.Chat.Tools;

/// <summary>Reduces an HTML page to plain text for a model: the title, then the text with scripts, styles, comments and
/// other non-content elements dropped, block elements as line breaks, list items as "- " lines, entities decoded and
/// spaces collapsed. Not a parser: good enough to read a page, and linear on any input (the patterns are
/// non-backtracking).</summary>
public static partial class HtmlText
{
    private const RegexOptions Options = RegexOptions.IgnoreCase | RegexOptions.Singleline | RegexOptions.NonBacktracking;

    [GeneratedRegex(@"<title\b[^>]*>(.*?)</title\s*>", Options)]
    private static partial Regex Title();

    [GeneratedRegex(@"<li\b[^>]*>", Options)]
    private static partial Regex ListItem();

    [GeneratedRegex(@"<(br|hr)\b[^>]*>|</?(p|div|section|article|header|footer|nav|aside|main|h[1-6]|ul|ol|li|tr|table|blockquote|pre|dl|dt|dd|form|figure|figcaption)\b[^>]*>", Options)]
    private static partial Regex Block();

    [GeneratedRegex(@"<[^>]*>", Options)]
    private static partial Regex Tag();

    [GeneratedRegex(@"[ \t\f\v\u00a0]+", Options)]
    private static partial Regex Spaces();

    [GeneratedRegex(@"\s+", Options)]
    private static partial Regex Whitespace();

    [GeneratedRegex(@"\n{3,}", Options)]
    private static partial Regex BlankLines();

    public static string ToText(string html)
    {
        string? title = Title().Match(html) is { Success: true } m ? Clean(m.Groups[1].Value) : null;
        // Whitespace in HTML is one space; the block elements make the line breaks.
        string s = Whitespace().Replace(DropElements(html), " ");
        s = ListItem().Replace(s, "\n- ");
        s = Block().Replace(s, "\n");
        s = Tag().Replace(s, "");
        s = Clean(s);
        return title is { Length: > 0 } && !s.StartsWith(title, StringComparison.Ordinal) ? $"{title}\n\n{s}" : s;
    }

    /// <summary>Removes comments and non-content elements. Done by scanning (a backreference needs the backtracking
    /// engine): find an opening, then its closing tag; an element that is not closed runs to the end.</summary>
    private static string DropElements(string html)
    {
        string[] names = ["script", "style", "noscript", "template", "svg", "head", "iframe", "object", "canvas"];
        var sb = new StringBuilder(html.Length);
        int i = 0;
        while (i < html.Length)
        {
            int lt = html.IndexOf('<', i);
            if (lt < 0)
            {
                sb.Append(html, i, html.Length - i);
                break;
            }
            sb.Append(html, i, lt - i);
            if (string.CompareOrdinal(html, lt, "<!--", 0, 4) == 0)
            {
                int end = html.IndexOf("-->", lt + 4, StringComparison.Ordinal);
                i = end < 0 ? html.Length : end + 3;
                continue;
            }
            string? name = names.FirstOrDefault(n => lt + 1 + n.Length <= html.Length &&
                                                     string.Compare(html, lt + 1, n, 0, n.Length, StringComparison.OrdinalIgnoreCase) == 0 &&
                                                     (lt + 1 + n.Length == html.Length || !char.IsAsciiLetterOrDigit(html[lt + 1 + n.Length])));
            if (name is null)
            {
                sb.Append('<');
                i = lt + 1;
                continue;
            }
            int close = html.IndexOf("</" + name, lt + 1, StringComparison.OrdinalIgnoreCase);
            if (close < 0)
            {
                i = html.Length;
                break;
            }
            int gt = html.IndexOf('>', close);
            i = gt < 0 ? html.Length : gt + 1;
            sb.Append(' ');
        }
        return sb.ToString();
    }

    private static string Clean(string s)
    {
        s = WebUtility.HtmlDecode(s).Replace("\r\n", "\n").Replace('\r', '\n');
        s = Spaces().Replace(s, " ");
        s = string.Join('\n', s.Split('\n').Select(line => line.Trim()));
        return BlankLines().Replace(s, "\n\n").Trim();
    }
}
