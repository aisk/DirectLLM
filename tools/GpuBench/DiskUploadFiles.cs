using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
using DirectLLM.Runtime;
using Microsoft.Win32.SafeHandles;

/// <summary>The volume a scratch file goes to: only one that Windows gave a drive letter, on a local disk, named by the
/// caller. Volumes are never enumerated, and a folder that leads elsewhere (a link, a mount point, a subst drive) is
/// refused.</summary>
internal sealed record DiskVolume(string Folder, string Letter, string FileSystem, string Bus, string Model, long FreeBytes)
{
    private static readonly string[] BusTypes =
    [
        "Unknown", "SCSI", "ATAPI", "ATA", "1394", "SSA", "Fibre Channel", "USB", "RAID", "iSCSI", "SAS", "SATA", "SD",
        "MMC", "Virtual", "File Backed Virtual", "Storage Spaces", "NVMe", "SCM", "UFS",
    ];

    public bool Nvme => Bus == "NVMe";

    /// <summary>Why this disk is not tested, or null. Windows calls USB hard disks fixed, so only the bus tells; no model
    /// is loaded from such a disk in earnest, and it may be somebody's backup.</summary>
    public string? Refused => Bus is "USB" or "1394" or "SD" or "iSCSI" or "Fibre Channel"
        ? $"{Letter} is an external or remote disk ({Bus})" : null;

    /// <summary>What to know about the results of a disk that is not plainly a physical one, or null.</summary>
    public string? Warning => Bus is "Unknown" or "Virtual" or "File Backed Virtual" or "Storage Spaces" or "RAID"
        ? $"{Letter} is on a bus of type {Bus}: which disk is behind it is not known" : null;

    /// <summary>The full path when it is "X:\..." on a local disk and no part of it is a link; throws otherwise.</summary>
    public static string CheckPath(string path)
    {
        string full = Path.GetFullPath(path);
        if (full.Length < 3 || !char.IsAsciiLetter(full[0]) || full[1] != ':' || full[2] != '\\')
        {
            throw new ArgumentException($"{path}: only paths on a drive letter are used");
        }
        var drive = new DriveInfo(full[..3]);
        if (drive.DriveType != DriveType.Fixed || !drive.IsReady)
        {
            throw new ArgumentException($"{path}: {full[..2]} is not a local disk that is ready ({drive.DriveType})");
        }
        for (string? p = full; p is not null; p = Path.GetDirectoryName(p))
        {
            if (Path.Exists(p) && Path.GetDirectoryName(p) is not null && (File.GetAttributes(p) & FileAttributes.ReparsePoint) != 0)
            {
                throw new ArgumentException($"{path}: {p} is a link or a mount point, so the volume is not certain");
            }
        }
        return full;
    }

    public static DiskVolume Of(string folder)
    {
        string full = CheckPath(folder);
        if (!Directory.Exists(full))
        {
            throw new ArgumentException($"{full}: no such folder");
        }
        var drive = new DriveInfo(full[..3]);
        (string bus, string model) = Query(full[..2]);
        return new DiskVolume(full, full[..2].ToUpperInvariant(), drive.DriveFormat, bus, model, drive.AvailableFreeSpace);
    }

    /// <summary>Bus and model of the volume's disk (no administrator rights, and no serial number).</summary>
    private static unsafe (string Bus, string Model) Query(string letter)
    {
        using SafeFileHandle volume = DiskNative.CreateFile($@"\\.\{letter}", 0, 3, 0, 3, 0, 0);
        byte* buffer = stackalloc byte[1024];
        int* query = stackalloc int[3]; // StorageDeviceProperty, PropertyStandardQuery
        query[0] = query[1] = query[2] = 0;
        if (volume.IsInvalid || !DiskNative.DeviceIoControl(volume, 0x2D1400, query, 12, buffer, 1024, out int n, 0) || n < 32)
        {
            return ("Unknown", "");
        }
        string Text(int at) => at > 0 && at < n ? Encoding.ASCII.GetString(new ReadOnlySpan<byte>(buffer + at, n - at)).Split('\0')[0].Trim() : "";
        int bus = *(int*)(buffer + 28);
        return (bus >= 0 && bus < BusTypes.Length ? BusTypes[bus] : bus.ToString(), $"{Text(*(int*)(buffer + 12))} {Text(*(int*)(buffer + 16))}".Trim());
    }
}

/// <summary>The spike's scratch file, in a folder of its own that a marker file identifies. The marker is written first and
/// stays locked while the run lives; <see cref="Dispose"/> deletes the two files and the folder. A run that was killed
/// leaves them, and the next one on the same folder (or --clean) deletes them: only when the marker is there, not locked
/// and says what it should, and never any other file.</summary>
internal sealed unsafe class DiskScratch : IDisposable
{
    public const long MaxBytes = 2L << 30, KeepFree = 20L << 30;
    private const string FolderName = "directllm-disk-upload", MarkerName = "directllm-disk-upload.marker", DataName = "scratch.bin";
    private const string Magic = "DirectLLM GpuBench disk-upload scratch folder. Safe to delete.";

    private readonly string _folder;
    private FileStream? _marker;

    public string Path { get; }

    public long Bytes { get; }

    /// <summary>Seconds the writing took.</summary>
    public double WriteSeconds { get; }

    public DiskScratch(DiskVolume volume, long bytes, CancellationToken ct)
    {
        if (bytes is <= 0 or > MaxBytes)
        {
            throw new ArgumentOutOfRangeException(nameof(bytes));
        }
        _folder = System.IO.Path.Combine(volume.Folder, FolderName);
        Path = System.IO.Path.Combine(_folder, DataName);
        Bytes = bytes;
        Clean(volume.Folder);
        // Asked again here: a leftover file is gone now.
        long free = new DriveInfo(volume.Letter).AvailableFreeSpace;
        if (free - bytes < KeepFree)
        {
            throw new IOException($"{volume.Letter} has {free >> 20} MiB free; the scratch file takes {bytes >> 20} and {KeepFree >> 20} stay free");
        }
        if (Directory.Exists(_folder))
        {
            throw new IOException($"{_folder} exists and is not this spike's (no valid marker, or other files in it): remove it or name another folder");
        }
        Directory.CreateDirectory(_folder);
        try
        {
            _marker = new FileStream(MarkerPath, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Read);
            _marker.Write(Encoding.ASCII.GetBytes(Magic));
            _marker.Flush(true);
            string root = CostModel.VolumeRoot(MarkerPath);
            if (!root.StartsWith(volume.Letter, StringComparison.OrdinalIgnoreCase))
            {
                throw new IOException($"{_folder} is really on {root}: name a folder on that drive instead");
            }
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            Write(ct);
            WriteSeconds = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalSeconds;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private string MarkerPath => System.IO.Path.Combine(_folder, MarkerName);

    /// <summary>Unbuffered and write-through, so that nothing of the file is in the page cache.</summary>
    private void Write(CancellationToken ct)
    {
        const int block = 8 << 20;
        byte* buffer = (byte*)NativeMemory.AlignedAlloc(block, 4096);
        try
        {
            using SafeFileHandle file = File.OpenHandle(Path, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                DiskNative.NoBuffering | FileOptions.WriteThrough, Bytes);
            for (long at = 0; at < Bytes; at += block)
            {
                ct.ThrowIfCancellationRequested();
                int n = (int)Math.Min(block, Bytes - at);
                nint p = (nint)buffer;
                long from = at;
                Parallel.For(0, (n + 0xFFFFF) >> 20, i =>
                {
                    int o = i << 20;
                    DiskPattern.Fill((byte*)p + o, from + o, Math.Min(1 << 20, n - o));
                });
                RandomAccess.Write(file, new ReadOnlySpan<byte>(buffer, n), at);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(buffer);
        }
    }

    /// <summary>Deletes what a killed run left in <paramref name="parent"/>. Returns whether there was something. Throws
    /// when another run is using it.</summary>
    public static bool Clean(string parent)
    {
        string folder = System.IO.Path.Combine(parent, FolderName), marker = System.IO.Path.Combine(folder, MarkerName);
        if (Directory.Exists(folder) && (File.GetAttributes(folder) & FileAttributes.ReparsePoint) == 0 && !Directory.EnumerateFileSystemEntries(folder).Any())
        {
            Directory.Delete(folder); // killed before it wrote the marker
            return true;
        }
        if (!File.Exists(marker) || (File.GetAttributes(folder) & FileAttributes.ReparsePoint) != 0)
        {
            return false;
        }
        try
        {
            // Another run holds it with FileShare.Read, so this fails while that one lives.
            using var f = new FileStream(marker, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            var text = new byte[Magic.Length + 1];
            int n = f.ReadAtLeast(text, text.Length, throwOnEndOfStream: false);
            // An empty marker: killed between creating and writing it.
            if (n != 0 && Encoding.ASCII.GetString(text, 0, n) != Magic)
            {
                return false;
            }
        }
        catch (IOException e)
        {
            throw new IOException($"{folder} is in use by another run ({e.Message})", e);
        }
        Remove(folder);
        return true;
    }

    private static void Remove(string folder)
    {
        // The data first: while it exists, so does the marker that lets a later run delete it.
        File.Delete(System.IO.Path.Combine(folder, DataName));
        File.Delete(System.IO.Path.Combine(folder, MarkerName));
        if (Directory.Exists(folder) && !Directory.EnumerateFileSystemEntries(folder).Any())
        {
            Directory.Delete(folder);
        }
    }

    public void Dispose()
    {
        if (_marker is null)
        {
            if (Directory.Exists(_folder) && !Directory.EnumerateFileSystemEntries(_folder).Any())
            {
                Directory.Delete(_folder);
            }
            return;
        }
        _marker.Dispose();
        _marker = null;
        // A handle of a cancelled read may still be closing.
        for (int i = 0; ; i++)
        {
            try
            {
                Remove(_folder);
                return;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                if (i == 20)
                {
                    Console.Error.WriteLine($"{_folder} could not be deleted ({e.Message}); the next run or --clean does it.");
                    return;
                }
                Thread.Sleep(100);
            }
        }
    }
}

/// <summary>Bytes that name their own place: the 64-bit word at file offset o is a hash of o, so a read from a wrong place
/// or one that never happened cannot pass.</summary>
internal static unsafe class DiskPattern
{
    public static ulong Word(long offset)
    {
        ulong x = ((ulong)offset >> 3) + 0x9E3779B97F4A7C15UL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
        return x ^ (x >> 31);
    }

    /// <summary>The offset whose word this is (every step of <see cref="Word"/> can be undone); -1 when there is none.</summary>
    public static long OffsetOf(ulong word)
    {
        ulong x = word ^ (word >> 31) ^ (word >> 62);
        x *= 0x319642B2D24D8EC3UL; // the inverses of Word's factors, modulo 2^64
        x = x ^ (x >> 27) ^ (x >> 54);
        x *= 0x96DE1B173F119089UL;
        x = x ^ (x >> 30) ^ (x >> 60);
        x -= 0x9E3779B97F4A7C15UL;
        return x < 1UL << 60 ? (long)(x << 3) : -1;
    }

    /// <summary><paramref name="offset"/> and <paramref name="bytes"/>: multiples of 8.</summary>
    public static void Fill(byte* p, long offset, long bytes)
    {
        for (long i = 0; i < bytes; i += 8)
        {
            *(ulong*)(p + i) = Word(offset + i);
        }
    }

    /// <summary>The number of wrong 64-bit words.</summary>
    public static long Wrong(byte* p, long offset, long bytes)
    {
        long wrong = 0;
        for (long i = 0; i < bytes; i += 8)
        {
            wrong += *(ulong*)(p + i) == Word(offset + i) ? 0 : 1;
        }
        return wrong;
    }
}

/// <summary>What BypassIO says of an open file (FSCTL_MANAGE_BYPASS_IO, FS_BPIO_OP_QUERY): it asks and changes
/// nothing.</summary>
internal static unsafe class BypassIo
{
    public static string Query(string path)
    {
        using SafeFileHandle file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, DiskNative.NoBuffering);
        long* input = stackalloc long[3]; // FS_BPIO_INPUT
        (input[0], input[1], input[2]) = (3, 0, 0);
        byte* output = stackalloc byte[1024];
        new Span<byte>(output, 1024).Clear();
        if (!DiskNative.DeviceIoControl(file, 0x90448, input, 24, output, 1024, out int n, 0))
        {
            int error = Marshal.GetLastPInvokeError();
            return $"query failed: {new Win32Exception(error).Message} ({error})";
        }
        // FS_BPIO_OUTPUT: operation, flags, two reserved words, then the status, the driver that refused and its reason.
        uint status = *(uint*)(output + 24), flags = *(uint*)(output + 4);
        string driver = new((char*)(output + 30), 0, Math.Min((int)*(ushort*)(output + 28), 32));
        string reason = new((char*)(output + 96), 0, Math.Min((int)*(ushort*)(output + 94), 128));
        return status == 0 ? $"supported{(flags != 0 ? $", flags 0x{flags:X}" : "")}" : $"not supported: {driver}: {reason.Trim('\0')} (0x{status:X8})";
    }
}

internal static unsafe partial class DiskNative
{
    /// <summary>FILE_FLAG_NO_BUFFERING.</summary>
    public const FileOptions NoBuffering = (FileOptions)0x20000000;

    [LibraryImport("kernel32.dll", EntryPoint = "CreateFileW", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    public static partial SafeFileHandle CreateFile(string name, uint access, uint share, nint security, uint disposition, uint flags, nint template);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool DeviceIoControl(SafeFileHandle device, uint code, void* input, int inputSize, void* output,
        int outputSize, out int returned, nint overlapped);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool CancelIoEx(SafeFileHandle file, nint overlapped);

    [StructLayout(LayoutKind.Sequential)]
    public struct MemoryRange
    {
        public nint Address;
        public nuint Bytes;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool PrefetchVirtualMemory(nint process, nuint entries, MemoryRange* ranges, uint flags);
}
