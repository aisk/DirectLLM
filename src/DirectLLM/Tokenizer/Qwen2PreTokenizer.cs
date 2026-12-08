using System.Globalization;
using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>The qwen2 pre-tokenizer: splits text into words for BPE. A port of llama.cpp's hand-written matcher
/// (unicode_regex_split_custom_qwen2) for the pattern
/// <c>(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+</c>,
/// which matches llama.cpp exactly (including the lookahead at fragment ends) where a .NET Regex might not.</summary>
public static class Qwen2PreTokenizer
{
    [Flags]
    private enum CpFlags : byte
    {
        None = 0,
        Valid = 1,
        Letter = 2,
        Number = 4,
        Whitespace = 8,
    }

    private static CpFlags Classify(int cpt)
    {
        CpFlags f = CpFlags.Valid;
        if (IsWhitespace(cpt))
        {
            f |= CpFlags.Whitespace;
        }
        switch (CharUnicodeInfo.GetUnicodeCategory(cpt))
        {
            case UnicodeCategory.UppercaseLetter:
            case UnicodeCategory.LowercaseLetter:
            case UnicodeCategory.TitlecaseLetter:
            case UnicodeCategory.ModifierLetter:
            case UnicodeCategory.OtherLetter:
                f |= CpFlags.Letter;
                break;
            case UnicodeCategory.DecimalDigitNumber:
            case UnicodeCategory.LetterNumber:
            case UnicodeCategory.OtherNumber:
                f |= CpFlags.Number;
                break;
        }
        return f;
    }

    /// <summary>llama.cpp's whitespace set (unicode_set_whitespace).</summary>
    private static bool IsWhitespace(int c) => c switch
    {
        >= 0x09 and <= 0x0D => true,
        0x20 or 0x85 or 0xA0 or 0x1680 => true,
        >= 0x2000 and <= 0x200A => true,
        0x2028 or 0x2029 or 0x202F or 0x205F or 0x3000 => true,
        _ => false,
    };

    private static int ToLowerAscii(int c) => c is >= 'A' and <= 'Z' ? c + 32 : c;

    /// <summary>Splits <paramref name="text"/> into words.</summary>
    public static List<string> Split(string text)
    {
        var cpts = new List<int>(text.Length);
        foreach (Rune r in text.EnumerateRunes())
        {
            cpts.Add(r.Value);
        }
        int n = cpts.Count;
        var flags = new CpFlags[n];
        for (int i = 0; i < n; i++)
        {
            flags[i] = Classify(cpts[i]);
        }
        const int OutOfRange = -1;
        int Get(int p) => p >= 0 && p < n ? cpts[p] : OutOfRange;
        CpFlags F(int p) => p >= 0 && p < n ? flags[p] : CpFlags.None;

        var words = new List<string>();
        var sb = new StringBuilder();
        int prevEnd = 0;
        int Add(int end)
        {
            int len = end - prevEnd;
            if (len > 0)
            {
                sb.Clear();
                for (int i = prevEnd; i < end; i++)
                {
                    sb.Append(char.ConvertFromUtf32(cpts[i]));
                }
                words.Add(sb.ToString());
            }
            prevEnd = end;
            return len;
        }

        for (int pos = 0; pos < n;)
        {
            int cpt = Get(pos);
            CpFlags fl = F(pos);

            // (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (cpt == '\'' && pos + 1 < n)
            {
                int next = ToLowerAscii(Get(pos + 1));
                if (next is 's' or 't' or 'm' or 'd')
                {
                    pos += Add(pos + 2);
                    continue;
                }
                if (pos + 2 < n)
                {
                    int nn = ToLowerAscii(Get(pos + 2));
                    if ((next == 'r' && nn == 'e') || (next == 'v' && nn == 'e') || (next == 'l' && nn == 'l'))
                    {
                        pos += Add(pos + 3);
                        continue;
                    }
                }
            }

            // [^\r\n\p{L}\p{N}]?\p{L}+
            if (!(cpt == '\r' || cpt == '\n' || (fl & CpFlags.Number) != 0))
            {
                if ((fl & CpFlags.Letter) != 0 || (F(pos + 1) & CpFlags.Letter) != 0)
                {
                    pos++;
                    while ((F(pos) & CpFlags.Letter) != 0)
                    {
                        pos++;
                    }
                    Add(pos);
                    continue;
                }
            }

            // \p{N}
            if ((fl & CpFlags.Number) != 0)
            {
                pos++;
                Add(pos);
                continue;
            }

            // <space>?[^\s\p{L}\p{N}]+[\r\n]*
            const CpFlags wln = CpFlags.Whitespace | CpFlags.Letter | CpFlags.Number;
            CpFlags fl2 = cpt == ' ' ? F(pos + 1) : fl;
            if ((fl2 & wln) == 0 && fl != CpFlags.None)
            {
                pos += cpt == ' ' ? 1 : 0;
                while ((fl2 & wln) == 0 && fl2 != CpFlags.None)
                {
                    fl2 = F(++pos);
                }
                int c2 = Get(pos);
                while (c2 == '\r' || c2 == '\n')
                {
                    c2 = Get(++pos);
                }
                Add(pos);
                continue;
            }

            int numWs = 0;
            int lastEndRn = 0;
            while ((F(pos + numWs) & CpFlags.Whitespace) != 0)
            {
                int c2 = Get(pos + numWs);
                if (c2 == '\r' || c2 == '\n')
                {
                    lastEndRn = pos + numWs + 1;
                }
                numWs++;
            }

            // \s*[\r\n]+
            if (lastEndRn > 0)
            {
                pos = lastEndRn;
                Add(pos);
                continue;
            }

            // \s+(?!\S)
            if (numWs > 1 && Get(pos + numWs) != OutOfRange)
            {
                pos += numWs - 1;
                Add(pos);
                continue;
            }

            // \s+
            if (numWs > 0)
            {
                pos += numWs;
                Add(pos);
                continue;
            }

            // no match
            Add(++pos);
        }
        return words;
    }
}
