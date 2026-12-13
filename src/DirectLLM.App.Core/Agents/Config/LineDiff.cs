namespace DirectLLM.App.Agents.Config;

/// <summary>A line of a diff: kept (' '), removed ('-') or added ('+').</summary>
public sealed record DiffLine(char Kind, string Text)
{
    public override string ToString() => $"{Kind} {Text}";
}

/// <summary>A line diff for the configuration preview (docs/design-app.md 11.4, rule 3): the longest common
/// subsequence of the lines, with unchanged runs shortened to <paramref name="context"/> lines around each change.</summary>
public static class LineDiff
{
    public static IReadOnlyList<DiffLine> Compute(string? before, string? after, int context = 3)
    {
        string[] a = Lines(before), b = Lines(after);
        // The common prefix and suffix first: files are long, entries short.
        int prefix = 0;
        while (prefix < a.Length && prefix < b.Length && a[prefix] == b[prefix])
        {
            prefix++;
        }
        int suffix = 0;
        while (suffix < a.Length - prefix && suffix < b.Length - prefix && a[^(suffix + 1)] == b[^(suffix + 1)])
        {
            suffix++;
        }
        int n = a.Length - prefix - suffix, m = b.Length - prefix - suffix;
        var lcs = new int[n + 1, m + 1];
        for (int i = n - 1; i >= 0; i--)
        {
            for (int j = m - 1; j >= 0; j--)
            {
                lcs[i, j] = a[prefix + i] == b[prefix + j] ? lcs[i + 1, j + 1] + 1 : Math.Max(lcs[i + 1, j], lcs[i, j + 1]);
            }
        }
        var all = new List<DiffLine>();
        all.AddRange(a.Take(prefix).Select(l => new DiffLine(' ', l)));
        int x = 0, y = 0;
        while (x < n || y < m)
        {
            if (x < n && y < m && a[prefix + x] == b[prefix + y])
            {
                all.Add(new DiffLine(' ', a[prefix + x]));
                x++;
                y++;
            }
            else if (y < m && (x == n || lcs[x, y + 1] >= lcs[x + 1, y]))
            {
                all.Add(new DiffLine('+', b[prefix + y++]));
            }
            else
            {
                all.Add(new DiffLine('-', a[prefix + x++]));
            }
        }
        all.AddRange(a.Skip(a.Length - suffix).Select(l => new DiffLine(' ', l)));
        return Shorten(all, context);
    }

    private static string[] Lines(string? text) =>
        string.IsNullOrEmpty(text) ? [] : text.Replace("\r\n", "\n").TrimEnd('\n').Split('\n');

    private static List<DiffLine> Shorten(List<DiffLine> lines, int context)
    {
        var keep = new bool[lines.Count];
        for (int i = 0; i < lines.Count; i++)
        {
            if (lines[i].Kind != ' ')
            {
                for (int k = Math.Max(0, i - context); k <= Math.Min(lines.Count - 1, i + context); k++)
                {
                    keep[k] = true;
                }
            }
        }
        var result = new List<DiffLine>();
        for (int i = 0; i < lines.Count; i++)
        {
            if (keep[i])
            {
                result.Add(lines[i]);
            }
            else if (result.Count == 0 || result[^1].Text != "…" || result[^1].Kind != ' ')
            {
                result.Add(new DiffLine(' ', "…"));
            }
        }
        return result;
    }
}
