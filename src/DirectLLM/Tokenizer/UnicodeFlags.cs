namespace DirectLLM.Tokenizer;

/// <summary>Code point classes as llama.cpp sees them (src/unicode-data.cpp), which differ from the .NET Unicode
/// tables for thousands of code points (different Unicode versions). Data in UnicodeFlags.Data.cs.</summary>
internal static partial class UnicodeFlags
{
    /// <summary>Any code point (llama.cpp's flags are non-zero for every code point, UNDEFINED included).</summary>
    public const byte Valid = 1;

    /// <summary>\p{L}</summary>
    public const byte Letter = 2;

    /// <summary>\p{N}</summary>
    public const byte Number = 4;

    /// <summary>llama.cpp's \s set (unicode_set_whitespace).</summary>
    public const byte Whitespace = 8;

    /// <summary>\p{M} (combining marks; used by the qwen35 pre-tokenizer).</summary>
    public const byte Mark = 16;

    private static readonly byte[] Bmp = BuildBmp();

    public static byte Get(int cpt)
    {
        if ((uint)cpt < 0x10000)
        {
            return Bmp[cpt];
        }
        return (uint)cpt < 0x110000 ? Search(cpt) : Valid;
    }

    private static byte Search(int cpt)
    {
        ReadOnlySpan<int> starts = RangeStarts;
        int i = starts.BinarySearch(cpt);
        if (i < 0)
        {
            i = ~i - 1;
        }
        return RangeFlags[i];
    }

    private static byte[] BuildBmp()
    {
        ReadOnlySpan<int> starts = RangeStarts;
        ReadOnlySpan<byte> flags = RangeFlags;
        var table = new byte[0x10000];
        for (int i = 0; i < starts.Length && starts[i] < 0x10000; i++)
        {
            int end = i + 1 < starts.Length ? Math.Min(starts[i + 1], 0x10000) : 0x10000;
            table.AsSpan(starts[i], end - starts[i]).Fill(flags[i]);
        }
        return table;
    }
}
