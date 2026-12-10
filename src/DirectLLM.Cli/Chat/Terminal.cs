using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

namespace DirectLLM.Cli.Chat;

/// <summary>Console capabilities and text measuring (Program sets UTF-8 on both streams): ANSI colours through Windows' virtual terminal
/// processing (off when the stream is redirected, <c>NO_COLOR</c> is set or the console refuses), and the display
/// width of text (East Asian wide characters take two columns).</summary>
internal static partial class Terminal
{
    public const string Reset = "\e[0m";
    public const string Grey = "\e[90m";
    public const string Cyan = "\e[36m";
    public const string Bold = "\e[1m";
    public const string Green = "\e[32m";
    public const string Red = "\e[31m";

    /// <summary>Clears the current line and returns the cursor to its start.</summary>
    public const string ClearLine = "\r\e[2K";

    /// <summary>True if <c>NO_COLOR</c> asks for plain text (set and not empty, see no-color.org).</summary>
    public static bool NoColorRequested => Environment.GetEnvironmentVariable("NO_COLOR") is { Length: > 0 };

    /// <summary>Whether stdout can take ANSI colours; enables virtual terminal processing on Windows.</summary>
    public static bool StdoutColour { get; } = CanColour(Console.IsOutputRedirected, StdOutputHandle);

    /// <summary>Whether stderr can take ANSI colours and line rewrites; enables virtual terminal processing on Windows.</summary>
    public static bool StderrColour { get; } = CanColour(Console.IsErrorRedirected, StdErrorHandle);

    private static bool CanColour(bool redirected, int stdHandle)
    {
        if (redirected || NoColorRequested)
        {
            return false;
        }
        if (!OperatingSystem.IsWindows())
        {
            return Environment.GetEnvironmentVariable("TERM") != "dumb";
        }
        try
        {
            nint handle = GetStdHandle(stdHandle);
            if (handle == 0 || handle == -1 || !GetConsoleMode(handle, out uint mode))
            {
                return false;
            }
            return (mode & EnableVirtualTerminalProcessing) != 0 || SetConsoleMode(handle, mode | EnableVirtualTerminalProcessing);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return false;
        }
    }

    /// <summary>Columns of the console window, or null when there is none.</summary>
    public static int? Width
    {
        get
        {
            try
            {
                int w = Console.WindowWidth;
                return w > 0 ? w : null;
            }
            catch (IOException)
            {
                return null;
            }
        }
    }

    /// <summary>The columns <paramref name="text"/> takes in a terminal: wide and fullwidth characters (CJK, Hangul,
    /// most emoji) two, combining marks and control characters none, everything else one.</summary>
    public static int DisplayWidth(string text)
    {
        int width = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            width += RuneWidth(r);
        }
        return width;
    }

    /// <summary><paramref name="text"/> cut to at most <paramref name="columns"/> display columns, with an ellipsis when
    /// it was cut; never splits a character.</summary>
    public static string Truncate(string text, int columns)
    {
        if (DisplayWidth(text) <= columns)
        {
            return text;
        }
        if (columns <= 0)
        {
            return "";
        }
        var sb = new StringBuilder();
        int width = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            int w = RuneWidth(r);
            if (width + w > columns - 1)
            {
                break;
            }
            sb.Append(r.ToString());
            width += w;
        }
        return sb.Append('…').ToString();
    }

    public static int RuneWidth(Rune r)
    {
        int c = r.Value;
        if (c == 0 || c < 32 || (c >= 0x7f && c < 0xa0))
        {
            return 0;
        }
        UnicodeCategory cat = Rune.GetUnicodeCategory(r);
        if (cat is UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark or UnicodeCategory.Format || c == 0x200b)
        {
            return 0;
        }
        return IsWide(c) ? 2 : 1;
    }

    /// <summary>East Asian Wide (W) and Fullwidth (F) ranges, and the emoji blocks terminals draw two columns wide.</summary>
    private static bool IsWide(int c) =>
        c is (>= 0x1100 and <= 0x115f) // Hangul Jamo initials
            or (>= 0x2e80 and <= 0x303e) // CJK radicals, Kangxi, CJK symbols and punctuation
            or (>= 0x3041 and <= 0x33ff) // Hiragana, Katakana, Bopomofo, Hangul compatibility, CJK compatibility
            or (>= 0x3400 and <= 0x4dbf) // CJK extension A
            or (>= 0x4e00 and <= 0x9fff) // CJK unified ideographs
            or (>= 0xa000 and <= 0xa4cf) // Yi
            or (>= 0xa960 and <= 0xa97f) // Hangul Jamo extended A
            or (>= 0xac00 and <= 0xd7a3) // Hangul syllables
            or (>= 0xf900 and <= 0xfaff) // CJK compatibility ideographs
            or (>= 0xfe10 and <= 0xfe19) // vertical forms
            or (>= 0xfe30 and <= 0xfe6f) // CJK compatibility forms, small forms
            or (>= 0xff00 and <= 0xff60) // fullwidth forms
            or (>= 0xffe0 and <= 0xffe6) // fullwidth signs
            or (>= 0x1f300 and <= 0x1f64f) // pictographs, emoticons
            or (>= 0x1f900 and <= 0x1f9ff) // supplemental symbols and pictographs
            or (>= 0x20000 and <= 0x3fffd); // CJK extensions B and later

    private const int StdOutputHandle = -11;
    private const int StdErrorHandle = -12;
    private const uint EnableVirtualTerminalProcessing = 0x0004;

    [LibraryImport("kernel32.dll", SetLastError = true)]
    private static partial nint GetStdHandle(int nStdHandle);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetConsoleMode(nint hConsoleHandle, out uint lpMode);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool SetConsoleMode(nint hConsoleHandle, uint dwMode);
}

/// <summary>A one-line status on stderr that rewrites itself (load progress), shown only when stderr is a terminal.
/// Messages that must stay (warnings) go above it through <see cref="Line"/>.</summary>
internal sealed class StatusLine(TextWriter error, bool terminal)
{
    private string? _shown;

    public void Show(string text)
    {
        if (!terminal)
        {
            return;
        }
        // One column short of the width so the line never wraps, or \r would not return to its start.
        int columns = (Terminal.Width ?? 80) - 1;
        _shown = Terminal.Truncate(text, columns);
        error.Write(Terminal.ClearLine + Terminal.Grey + _shown + Terminal.Reset);
        error.Flush();
    }

    /// <summary>Writes a line that stays, then the status again.</summary>
    public void Line(string text)
    {
        string? shown = _shown;
        Clear();
        error.WriteLine(text);
        if (shown is not null)
        {
            Show(shown);
        }
    }

    public void Clear()
    {
        if (terminal && _shown is not null)
        {
            error.Write(Terminal.ClearLine);
            error.Flush();
        }
        _shown = null;
    }
}
