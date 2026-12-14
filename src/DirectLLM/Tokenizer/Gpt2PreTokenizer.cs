using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>The GPT-2 pre-tokenizer: a port of llama.cpp's hand-written matcher (unicode_regex_split_custom_gpt2) for
/// <c>'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)</c>, which llama.cpp uses for the
/// <c>granite-docling</c> pre-tokenizer (Granite 4). Unlike qwen2's, the contractions are case-sensitive and a run of
/// digits is one word. Code point classes come from llama.cpp's tables (<see cref="UnicodeFlags"/>).</summary>
internal static class Gpt2PreTokenizer
{
    private const byte Letter = UnicodeFlags.Letter, Number = UnicodeFlags.Number, Whitespace = UnicodeFlags.Whitespace;

    /// <summary>Splits <paramref name="text"/> into words.</summary>
    public static List<string> Split(string text)
    {
        var cpts = new List<int>(text.Length);
        var offsets = new List<int>(text.Length + 1);
        int charPos = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            cpts.Add(r.Value);
            offsets.Add(charPos);
            charPos += r.Utf16SequenceLength;
        }
        offsets.Add(charPos);
        int n = cpts.Count;
        var flags = new byte[n];
        for (int i = 0; i < n; i++)
        {
            flags[i] = UnicodeFlags.Get(cpts[i]);
        }
        const int OutOfRange = -1;
        int Get(int p) => p >= 0 && p < n ? cpts[p] : OutOfRange;
        byte F(int p) => p >= 0 && p < n ? flags[p] : (byte)0;

        var words = new List<string>();
        int prevEnd = 0;
        int Add(int end)
        {
            int len = end - prevEnd;
            if (len > 0)
            {
                words.Add(text.Substring(offsets[prevEnd], offsets[end] - offsets[prevEnd]));
            }
            prevEnd = end;
            return len;
        }

        for (int pos = 0; pos < n;)
        {
            int cpt = Get(pos);

            // 's|'t|'re|'ve|'m|'ll|'d
            if (cpt == '\'' && pos + 1 < n)
            {
                int next = Get(pos + 1);
                if (next is 's' or 't' or 'm' or 'd')
                {
                    pos += Add(pos + 2);
                    continue;
                }
                if (pos + 2 < n)
                {
                    int nn = Get(pos + 2);
                    if ((next == 'r' && nn == 'e') || (next == 'v' && nn == 'e') || (next == 'l' && nn == 'l'))
                    {
                        pos += Add(pos + 3);
                        continue;
                    }
                }
            }

            byte fl2 = cpt == ' ' ? F(pos + 1) : F(pos);
            // <space>?\p{L}+, <space>?\p{N}+
            byte run = (fl2 & Letter) != 0 ? Letter : (fl2 & Number) != 0 ? Number : (byte)0;
            if (run != 0)
            {
                pos += cpt == ' ' ? 1 : 0;
                while ((fl2 & run) != 0)
                {
                    fl2 = F(++pos);
                }
                Add(pos);
                continue;
            }
            // <space>?[^\s\p{L}\p{N}]+
            const byte Wln = Whitespace | Letter | Number;
            if ((fl2 & Wln) == 0 && fl2 != 0)
            {
                pos += cpt == ' ' ? 1 : 0;
                while ((fl2 & Wln) == 0 && fl2 != 0)
                {
                    fl2 = F(++pos);
                }
                Add(pos);
                continue;
            }

            int numWs = 0;
            while ((F(pos + numWs) & Whitespace) != 0)
            {
                numWs++;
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
