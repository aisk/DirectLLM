using System.Globalization;

namespace DirectLLM.Runtime;

internal static class ByteSize
{
    /// <summary>Parses a byte size: a number with a K/M/G/T suffix (powers of 1024, "B"/"iB" allowed), or 0. Null or
    /// blank is 0.</summary>
    public static long Parse(string? s)
    {
        if (string.IsNullOrWhiteSpace(s))
        {
            return 0;
        }
        string t = s.Trim().ToUpperInvariant();
        if (t.EndsWith('B'))
        {
            t = t[..^1];
        }
        if (t.EndsWith('I'))
        {
            t = t[..^1];
        }
        int shift = t.Length > 0 ? t[^1] switch { 'K' => 10, 'M' => 20, 'G' => 30, 'T' => 40, _ => -1 } : -1;
        string number = shift >= 0 ? t[..^1] : t;
        if (!double.TryParse(number, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) || v < 0 ||
            !double.IsFinite(v) || (shift < 0 && v != 0))
        {
            throw new ArgumentException($"expected a size like 4G or 512M, got '{s}'");
        }
        return (long)(v * (1L << Math.Max(shift, 0)));
    }
}
