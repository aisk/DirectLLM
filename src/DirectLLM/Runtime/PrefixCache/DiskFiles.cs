using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>Unbuffered file IO for the disk tier (docs/design-prefix-cache-tiers.md 6.4, 8.3): reads and writes of
/// 4 KiB-aligned parts from sector-aligned native buffers, so a cold restore or a write-behind leaves no trace in the
/// standby list (which on the MoE models holds the mapped experts). Falls back to buffered IO where the volume refuses.</summary>
internal static class DiskFiles
{
    private const FileOptions NoBuffering = (FileOptions)0x20000000;

    /// <summary>Opens for reading with read and delete sharing (another process may evict the file meanwhile).</summary>
    public static SafeFileHandle OpenRead(string path)
    {
        try
        {
            return File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete,
                NoBuffering | FileOptions.SequentialScan);
        }
        catch (Exception e) when (e is IOException { HResult: unchecked((int)0x80070057) } or ArgumentException)
        {
            return File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete,
                FileOptions.SequentialScan);
        }
    }

    /// <summary>Creates a file for writing without sharing.</summary>
    public static SafeFileHandle CreateWrite(string path, long length)
    {
        SafeFileHandle h;
        try
        {
            h = File.OpenHandle(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, NoBuffering, length);
        }
        catch (Exception e) when (e is IOException { HResult: unchecked((int)0x80070057) } or ArgumentException)
        {
            h = File.OpenHandle(path, FileMode.CreateNew, FileAccess.Write, FileShare.None, FileOptions.None, length);
        }
        return h;
    }

    /// <summary>Flushes a written file to the device (FlushFileBuffers).</summary>
    public static void Flush(SafeFileHandle h)
    {
        if (!FlushFileBuffers(h))
        {
            throw new IOException("FlushFileBuffers failed", Marshal.GetHRForLastWin32Error());
        }
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool FlushFileBuffers(SafeFileHandle file);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [DllImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetThreadPriority(nint thread, int priority);

    /// <summary>Puts the calling thread in background mode: low IO and memory priority (the writer).</summary>
    public static void BackgroundMode()
    {
        if (OperatingSystem.IsWindows())
        {
            SetThreadPriority(GetCurrentThread(), 0x00010000); // THREAD_MODE_BACKGROUND_BEGIN
        }
    }

    /// <summary>A page-aligned native buffer that grows as needed.</summary>
    public sealed unsafe class Buffer : IDisposable
    {
        private byte* _p;
        private long _size;

        public Span<byte> Get(long bytes)
        {
            if (bytes > _size)
            {
                Free();
                long size = DiskFormat.Pad(bytes);
                _p = (byte*)NativeMemory.AlignedAlloc((nuint)size, DiskFormat.Page);
                _size = size;
            }
            return new Span<byte>(_p, checked((int)bytes));
        }

        private void Free()
        {
            if (_p != null)
            {
                NativeMemory.AlignedFree(_p);
                _p = null;
                _size = 0;
            }
        }

        public void Dispose() => Free();
    }

    /// <summary>Reads exactly <paramref name="dst"/>.Length bytes at <paramref name="offset"/> (both 4 KiB multiples).</summary>
    public static void ReadExactly(SafeFileHandle h, Span<byte> dst, long offset)
    {
        int done = 0;
        while (done < dst.Length)
        {
            int n = RandomAccess.Read(h, dst[done..], offset + done);
            if (n <= 0)
            {
                throw new EndOfStreamException($"read {done} of {dst.Length} bytes at {offset}");
            }
            done += n;
        }
    }
}
