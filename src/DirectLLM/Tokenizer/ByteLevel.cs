using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>GPT-2 byte-level mapping: each byte to a printable code point and back.
/// Bytes 0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF map to themselves; the rest map to 256 + n in ascending order.</summary>
internal static class ByteLevel
{
    private static readonly char[] ByteToChar = new char[256];
    private static readonly Dictionary<char, byte> CharToByte = new(256);

    static ByteLevel()
    {
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            bool keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            char c = keep ? (char)b : (char)(256 + n++);
            ByteToChar[b] = c;
            CharToByte[c] = (byte)b;
        }
    }

    public static char Encode(byte b) => ByteToChar[b];

    /// <summary>Maps raw UTF-8 bytes to their byte-level string.</summary>
    public static string Encode(ReadOnlySpan<byte> bytes)
    {
        var sb = new StringBuilder(bytes.Length);
        foreach (byte b in bytes)
        {
            sb.Append(ByteToChar[b]);
        }
        return sb.ToString();
    }

    /// <summary>Maps a byte-level token text back to raw bytes. Characters outside the map are kept as their UTF-8.</summary>
    public static byte[] Decode(string text)
    {
        var bytes = new List<byte>(text.Length);
        Span<byte> buf = stackalloc byte[4];
        foreach (Rune r in text.EnumerateRunes())
        {
            if (r.IsBmp && CharToByte.TryGetValue((char)r.Value, out byte b))
            {
                bytes.Add(b);
            }
            else
            {
                int len = r.EncodeToUtf8(buf);
                for (int i = 0; i < len; i++)
                {
                    bytes.Add(buf[i]);
                }
            }
        }
        return bytes.ToArray();
    }
}
