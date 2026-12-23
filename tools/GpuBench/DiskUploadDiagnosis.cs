using System.Diagnostics;

/// <summary>What the wrong 64-bit words of a destination are. The pattern can be inverted, so a word of the scratch file
/// says from which offset it came.</summary>
internal sealed unsafe class DiskMismatch
{
    /// <summary>What a destination is filled with before a run.</summary>
    public const ulong Sentinel = 0xA5A5A5A5A5A5A5A5;

    private const int Shown = 4;

    public long Untouched, Zero, Elsewhere, Other;

    /// <summary>The unit with the first wrong word, or int.MaxValue.</summary>
    public int FirstUnit { get; private set; } = int.MaxValue;

    private readonly List<(int Unit, long Offset, ulong Got)> _first = [];

    public long Wrong => Untouched + Zero + Elsewhere + Other;

    /// <summary>Compares <paramref name="unit"/> (number <paramref name="index"/>) of a scratch file of
    /// <paramref name="fileBytes"/>.</summary>
    public void Add(byte* memory, DiskUnit unit, int index, long fileBytes)
    {
        foreach (DiskExtent e in unit.Extents)
        {
            byte* p = memory + e.To;
            if (DiskPattern.Wrong(p, e.Offset, e.Bytes) == 0)
            {
                continue;
            }
            FirstUnit = Math.Min(FirstUnit, index);
            for (long i = 0; i < e.Bytes; i += 8)
            {
                ulong got = *(ulong*)(p + i);
                if (got == DiskPattern.Word(e.Offset + i))
                {
                    continue;
                }
                if (_first.Count < Shown)
                {
                    _first.Add((index, e.Offset + i, got));
                }
                switch (Kind(got, fileBytes))
                {
                    case 0: Untouched++; break;
                    case 1: Zero++; break;
                    case 2: Elsewhere++; break;
                    default: Other++; break;
                }
            }
        }
    }

    public void Add(DiskMismatch other)
    {
        (Untouched, Zero, Elsewhere, Other) = (Untouched + other.Untouched, Zero + other.Zero, Elsewhere + other.Elsewhere, Other + other.Other);
        FirstUnit = Math.Min(FirstUnit, other.FirstUnit);
        _first.AddRange(other._first);
        _first.Sort();
        _first.RemoveRange(Math.Min(Shown, _first.Count), Math.Max(0, _first.Count - Shown));
    }

    private static int Kind(ulong word, long fileBytes) =>
        word == Sentinel ? 0 : word == 0 ? 1 : DiskPattern.OffsetOf(word) is >= 0 and long at && at < fileBytes ? 2 : 3;

    public override string ToString() =>
        $"{Wrong} wrong words: {Untouched} still as before the run, {Zero} zero, {Elsewhere} from elsewhere in the file, {Other} other";

    public IEnumerable<string> First(long fileBytes) => _first.Select(w =>
        $"unit {w.Unit}, file offset {w.Offset}: got 0x{w.Got:X16} ({Kind(w.Got, fileBytes) switch
        {
            0 => "as before the run",
            1 => "zero",
            2 => $"belongs at {DiskPattern.OffsetOf(w.Got)}",
            _ => "unknown",
        }}), expected 0x{DiskPattern.Word(w.Offset):X16}, before the run 0x{Sentinel:X16}");
}

/// <summary>Another process that keeps the CPU and the memory manager busy, as test suites beside a run do: every thread
/// takes 16 MiB of new pages, fills, copies and frees them. It ends when its standard input closes, so also when this
/// process dies.</summary>
internal sealed unsafe class CpuLoad : IDisposable
{
    public const string ChildOption = "--load-child";

    private readonly Process _child;

    public CpuLoad(int threads)
    {
        var start = new ProcessStartInfo(Environment.ProcessPath!) { UseShellExecute = false, RedirectStandardInput = true };
        // "dotnet GpuBench.dll" needs the assembly first.
        if (Path.GetFileNameWithoutExtension(Environment.ProcessPath!).Equals("dotnet", StringComparison.OrdinalIgnoreCase))
        {
            start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "GpuBench.dll"));
        }
        foreach (string a in (string[])["disk-upload", ChildOption, threads.ToString()])
        {
            start.ArgumentList.Add(a);
        }
        _child = Process.Start(start)!;
    }

    public static int RunChild(int threads)
    {
        for (int i = 0; i < threads; i++)
        {
            new Thread(() =>
            {
                const int half = 8 << 20;
                while (true)
                {
                    byte* p = (byte*)System.Runtime.InteropServices.NativeMemory.Alloc(2 * half);
                    new Span<byte>(p, half).Fill(1);
                    new Span<byte>(p, half).CopyTo(new Span<byte>(p + half, half));
                    System.Runtime.InteropServices.NativeMemory.Free(p);
                }
            })
            { IsBackground = true }.Start();
        }
        Console.OpenStandardInput().ReadByte();
        return 0;
    }

    public void Dispose()
    {
        _child.StandardInput.Close();
        if (!_child.WaitForExit(3000))
        {
            _child.Kill();
        }
        _child.Dispose();
    }
}
