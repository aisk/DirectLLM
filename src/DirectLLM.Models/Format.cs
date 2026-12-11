using System.Globalization;

namespace DirectLLM.Models;

/// <summary>Human-readable sizes and durations for the CLI, the app and the server, in binary units (GiB, MiB) and
/// the invariant culture whatever the user's.</summary>
public static class Format
{
    private const double KiB = 1L << 10, MiB = 1L << 20, GiBBytes = 1L << 30;

    /// <summary>"4.7 GiB", "600 MiB", "12 KiB" or "512 B": the largest unit the size reaches.</summary>
    public static string Bytes(double bytes) => bytes switch
    {
        >= GiBBytes => Invariant($"{bytes / GiBBytes:F1} GiB"),
        >= MiB => Invariant($"{bytes / MiB:F0} MiB"),
        >= KiB => Invariant($"{bytes / KiB:F0} KiB"),
        _ => Invariant($"{bytes:F0} B"),
    };

    /// <summary>"4.7 GiB" with <paramref name="decimals"/> decimals, whatever the size.</summary>
    public static string GiB(double bytes, int decimals = 1) => GiBNumber(bytes, decimals) + " GiB";

    /// <summary>The size in GiB without the unit ("4.7"), for ranges such as "12.9/14.9 GiB".</summary>
    public static string GiBNumber(double bytes, int decimals = 1) =>
        (bytes / GiBBytes).ToString("F" + decimals.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);

    /// <summary>"2 h 5 min", "3 min 20 s" or "45 s".</summary>
    public static string Duration(TimeSpan t) => t.TotalHours >= 1 ? $"{(int)t.TotalHours} h {t.Minutes} min"
        : t.TotalMinutes >= 1 ? $"{(int)t.TotalMinutes} min {t.Seconds} s"
        : $"{Math.Max(0, (int)t.TotalSeconds)} s";

    private static string Invariant(FormattableString s) => s.ToString(CultureInfo.InvariantCulture);
}
