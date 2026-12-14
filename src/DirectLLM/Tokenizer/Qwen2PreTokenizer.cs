using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>The qwen2 pre-tokenizer: splits text into words for BPE. A port of llama.cpp's hand-written matcher
/// (unicode_regex_split_custom_qwen2) for the pattern
/// <c>(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+</c>
/// (and llama3's, which takes digits in runs of up to three),
/// which matches llama.cpp exactly (including the lookahead at fragment ends) where a .NET Regex might not.
/// Code point classes come from llama.cpp's tables (<see cref="UnicodeFlags"/>), not from .NET.
///
/// With <c>marks</c> it is the qwen35 matcher (unicode_regex_split_custom_qwen35): letter runs also take combining
/// marks, <c>[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+</c>, and the punctuation run excludes them,
/// <c> ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*</c>.</summary>
internal static class Qwen2PreTokenizer
{
    [Flags]
    private enum CpFlags : byte
    {
        None = 0,
        Valid = UnicodeFlags.Valid,
        Letter = UnicodeFlags.Letter,
        Number = UnicodeFlags.Number,
        Whitespace = UnicodeFlags.Whitespace,
        Mark = UnicodeFlags.Mark,
    }

    private static int ToLowerAscii(int c) => c is >= 'A' and <= 'Z' ? c + 32 : c;

    /// <summary>Splits <paramref name="text"/> into words; <paramref name="marks"/> selects the qwen35 rules,
    /// <paramref name="digits"/> = 3 the llama3 rules (unicode_regex_split_custom_llama3: the qwen2 pattern with
    /// <c>\p{N}{1,3}</c>).</summary>
    public static List<string> Split(string text, bool marks = false, int digits = 1)
    {
        // Letter runs: \p{L} (qwen2) or [\p{L}\p{M}] (qwen35).
        CpFlags letter = marks ? CpFlags.Letter | CpFlags.Mark : CpFlags.Letter;
        // Code points, their llama.cpp flags and their UTF-16 offsets (words are substrings of the input).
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
        var flags = new CpFlags[n];
        for (int i = 0; i < n; i++)
        {
            flags[i] = (CpFlags)UnicodeFlags.Get(cpts[i]);
        }
        const int OutOfRange = -1;
        int Get(int p) => p >= 0 && p < n ? cpts[p] : OutOfRange;
        CpFlags F(int p) => p >= 0 && p < n ? flags[p] : CpFlags.None;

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

            // [^\r\n\p{L}\p{N}]?\p{L}+ (qwen35: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+)
            if (!(cpt == '\r' || cpt == '\n' || (fl & CpFlags.Number) != 0))
            {
                if ((fl & letter) != 0 || (F(pos + 1) & letter) != 0)
                {
                    pos++;
                    while ((F(pos) & letter) != 0)
                    {
                        pos++;
                    }
                    Add(pos);
                    continue;
                }
            }

            // \p{N} (llama3: \p{N}{1,3})
            if ((fl & CpFlags.Number) != 0)
            {
                if (digits == 1)
                {
                    pos++;
                }
                else
                {
                    int ini = pos;
                    while ((F(pos) & CpFlags.Number) != 0)
                    {
                        if (++pos - ini >= digits)
                        {
                            Add(pos);
                            ini = pos;
                        }
                    }
                }
                Add(pos);
                continue;
            }

            // <space>?[^\s\p{L}\p{N}]+[\r\n]* (qwen35: <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*)
            CpFlags wln = CpFlags.Whitespace | CpFlags.Number | letter;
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
