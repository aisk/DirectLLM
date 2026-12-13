using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>What the disk tier asks of the volume holding its folder (docs/design-prefix-cache-tiers.md 9.1): whether
/// its device has a seek penalty (a hard disk), whether it is removable or remote, and its free space. Storage queries
/// need no administrator rights.</summary>
public static partial class VolumeProbe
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
