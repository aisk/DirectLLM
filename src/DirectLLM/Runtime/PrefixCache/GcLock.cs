using System.Diagnostics;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary><c>gc.lock</c>: a file opened without sharing, held while evicting, compacting or clearing.</summary>
internal sealed class GcLock : IDisposable
{
    private readonly FileStream _file;

    private GcLock(FileStream file) => _file = file;

    public static GcLock? TryTake(string root)
    {
        try
        {
            return new GcLock(new FileStream(Path.Combine(root, DiskPrefixStore.GcLockFile), FileMode.OpenOrCreate,
                FileAccess.ReadWrite, FileShare.None));
        }
        catch (IOException)
        {
            return null;
        }
    }

    public static GcLock Take(string root, TimeSpan timeout)
    {
        var sw = Stopwatch.StartNew();
        while (true)
        {
            if (TryTake(root) is { } l)
            {
                return l;
            }
            if (sw.Elapsed > timeout)
            {
                throw new IOException($"{Path.Combine(root, DiskPrefixStore.GcLockFile)} is held by another process");
            }
            Thread.Sleep(50);
        }
    }

    public void Dispose() => _file.Dispose();
}
