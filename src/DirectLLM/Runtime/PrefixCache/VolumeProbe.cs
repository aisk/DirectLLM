using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>What the disk tier asks of the volume holding its folder
/// (docs/design-prefix-cache.md, "Cache folder and drive"): whether its device has a seek penalty (a hard disk),
/// whether it is removable or remote, and its free space. Storage queries need no administrator rights.</summary>
internal static partial class VolumeProbe
{
    /// <summary>True for a hard disk, false for an SSD, null when Windows does not say (or not Windows).</summary>
    public static unsafe bool? SeekPenalty(string folder)
    {
        if (!OperatingSystem.IsWindows() || DriveLetter(folder) is not { } letter)
        {
            return null;
        }
        using SafeFileHandle volume = CreateFile($@"\\.\{letter}", 0, 3, 0, 3, 0, 0);
        if (volume.IsInvalid)
        {
            return null;
        }
        byte* buffer = stackalloc byte[64];
        var query = new StoragePropertyQuery { PropertyId = 7 }; // StorageDeviceSeekPenaltyProperty
        return DeviceIoControl(volume, 0x2D1400, &query, sizeof(StoragePropertyQuery), buffer, 64, out int n, 0) && n >= 9
            ? buffer[8] != 0
            : null;
    }

    /// <summary><see cref="SeekPenalty"/>, and when Windows does not say (USB bridges often do not), a probe of read
    /// latency: 32 unbuffered 4 KiB reads at random offsets of a file of 256 MiB or more already on the volume (found near
    /// the folder), else of a 64 MiB file written and flushed beside the folder and deleted (larger than a drive's
    /// cache). A median read over 2 ms is a rotating disk; an SSD answers in well under 0.5 ms. The probe's answer is kept
    /// per volume in the calibration folder (<paramref name="calibrationDirectory"/>, null: the process's), so the file is
    /// written once.</summary>
    public static bool? IsHardDisk(string folder, string? calibrationDirectory = null)
    {
        if (SeekPenalty(folder) is { } known)
        {
            return known;
        }
        string? dir = folder;
        while (dir is not null && !Directory.Exists(dir))
        {
            dir = Path.GetDirectoryName(dir);
        }
        return dir is null ? null : Remembered(CostModel.VolumeOf(dir), calibrationDirectory, () => Probe(dir));
    }

    /// <summary>The kept answer for <paramref name="volume"/>, else <paramref name="probe"/>'s, which is then kept unless
    /// it is null.</summary>
    internal static bool? Remembered(string volume, string? calibrationDirectory, Func<bool?> probe)
    {
        string path = CostCalibration.DriveKindPathFor(volume, calibrationDirectory);
        try
        {
            if (File.Exists(path) && File.ReadAllText(path).Trim() is var kept and ("hdd" or "ssd"))
            {
                return kept == "hdd";
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        bool? hard = probe();
        if (hard is { } known)
        {
            try
            {
                CacheFile.WriteText(path, known ? "hdd" : "ssd");
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                // Probed again next time.
            }
        }
        return hard;
    }

    private static bool? Probe(string dir)
    {
        string? probe = null;
        try
        {
            string? target = LargeFile(dir);
            if (target is null)
            {
                probe = Path.Combine(dir, $"dllm-probe-{Environment.ProcessId}-{Guid.NewGuid():N}.tmp");
                WriteProbe(probe, 64 << 20);
                target = probe;
            }
            return MedianReadMilliseconds(target) > 2;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
        finally
        {
            if (probe is not null)
            {
                try
                {
                    File.Delete(probe);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                }
            }
        }
    }

    /// <summary>A file of 256 MiB or more in <paramref name="dir"/>, its ancestors or the volume root, up to three
    /// levels down and a few thousand entries; null when there is none.</summary>
    private static string? LargeFile(string dir)
    {
        int seen = 0;
        var options = new EnumerationOptions { RecurseSubdirectories = true, MaxRecursionDepth = 3, IgnoreInaccessible = true, AttributesToSkip = FileAttributes.System | FileAttributes.ReparsePoint };
        for (string? d = dir; d is not null; d = Path.GetDirectoryName(d))
        {
            foreach (FileInfo f in new DirectoryInfo(d).EnumerateFiles("*", options))
            {
                if (++seen > 5000)
                {
                    return null;
                }
                if (f.Length >= (256L << 20))
                {
                    return f.FullName;
                }
            }
        }
        return null;
    }

    private static void WriteProbe(string path, int size)
    {
        using var buffer = new DiskFiles.Buffer();
        using SafeFileHandle w = DiskFiles.CreateWrite(path, size);
        Span<byte> chunk = buffer.Get(1 << 20);
        new Random(3).NextBytes(chunk);
        for (int o = 0; o < size; o += chunk.Length)
        {
            RandomAccess.Write(w, chunk, o);
        }
        DiskFiles.Flush(w);
    }

    private static double MedianReadMilliseconds(string path)
    {
        using var buffer = new DiskFiles.Buffer();
        using SafeFileHandle r = DiskFiles.OpenRead(path);
        long pages = RandomAccess.GetLength(r) / DiskFormat.Page;
        Span<byte> page = buffer.Get(DiskFormat.Page);
        var rng = new Random(5);
        var times = new double[32];
        for (int i = 0; i < times.Length; i++)
        {
            long offset = rng.NextInt64(pages) * DiskFormat.Page;
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            DiskFiles.ReadExactly(r, page, offset);
            times[i] = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }
        Array.Sort(times);
        return times[times.Length / 2];
    }

    /// <summary>The drive kind (fixed, removable, network...) of the volume, or null.</summary>
    public static DriveType? Kind(string folder)
    {
        try
        {
            return Path.GetPathRoot(Path.GetFullPath(folder)) is { Length: > 0 } root ? new DriveInfo(root).DriveType : null;
        }
        catch (Exception e) when (e is ArgumentException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Free bytes and total bytes of the volume, or (0, 0).</summary>
    public static (long Free, long Total) Space(string folder)
    {
        try
        {
            string? root = Path.GetPathRoot(Path.GetFullPath(folder));
            if (string.IsNullOrEmpty(root))
            {
                return (0, 0);
            }
            var d = new DriveInfo(root);
            return (d.AvailableFreeSpace, d.TotalSize);
        }
        catch (Exception e) when (e is ArgumentException or IOException or UnauthorizedAccessException)
        {
            return (0, 0);
        }
    }

    private static string? DriveLetter(string folder)
    {
        try
        {
            string? root = Path.GetPathRoot(Path.GetFullPath(folder));
            return root is { Length: >= 2 } && root[1] == ':' && char.IsAsciiLetter(root[0])
                ? char.ToUpperInvariant(root[0]) + ":"
                : null;
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return null;
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct StoragePropertyQuery
    {
        public int PropertyId, QueryType;
        public int Additional;
    }

    [LibraryImport("kernel32.dll", EntryPoint = "CreateFileW", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    private static partial SafeFileHandle CreateFile(string name, uint access, uint share, nint security, uint disposition,
        uint flags, nint template);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static unsafe partial bool DeviceIoControl(SafeFileHandle device, uint code, void* input, int inputSize,
        void* output, int outputSize, out int returned, nint overlapped);
}
