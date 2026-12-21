using System.Security.Cryptography;
using System.Text;

namespace DirectLLM.Runtime;

/// <summary>Writes the small JSON files of the calibration cache, which several processes (the app's server,
/// <c>dllm run</c>, parallel tests) read and replace at once: a write goes through a temporary file and a move, so a
/// reader never sees half a file. The move fails while another process has the file open (a reader, whatever share
/// mode it opened with, or an antivirus scan), so it is retried: a failed last save of the kernel-path file would
/// leave the crash guard's marker, a false crash at the next start.</summary>
internal static class CacheFile
{
    /// <summary>Attempts of the move, 10, 20, 30 and 40 ms apart (a reader holds a file for well under a
    /// millisecond).</summary>
    private const int MoveAttempts = 5;

    /// <summary>Writes <paramref name="text"/> to <paramref name="path"/> through a temporary file in the same folder
    /// (created when missing). Throws <see cref="IOException"/> or <see cref="UnauthorizedAccessException"/> when
    /// the file could not be written or replaced; the temporary file is removed then.</summary>
    public static void WriteText(string path, string text)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temporary, text);
            for (int attempt = 1; ; attempt++)
            {
                try
                {
                    File.Move(temporary, path, overwrite: true);
                    return;
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException && attempt < MoveAttempts)
                {
                    Thread.Sleep(10 * attempt);
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            try
            {
                File.Delete(temporary);
            }
            catch (Exception d) when (d is IOException or UnauthorizedAccessException)
            {
            }
            throw;
        }
    }

    /// <summary>The cross-process lock of the file <paramref name="path"/> (a named mutex of the session), for work
    /// that measures and then writes it. Null when another process holds it after <paramref name="wait"/>. Thread
    /// affine: dispose it on the thread that took it, and do not await while holding it. A lock whose owner died is
    /// taken.</summary>
    public static IDisposable? Lock(string path, TimeSpan wait = default)
    {
        string full = Path.GetFullPath(path).ToUpperInvariant();
        string name = @"Local\DirectLLM-calibration-" +
                      Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(full)), 0, 12);
        var mutex = new Mutex(false, name);
        bool owned;
        try
        {
            owned = mutex.WaitOne(wait);
        }
        catch (AbandonedMutexException)
        {
            owned = true;
        }
        if (!owned)
        {
            mutex.Dispose();
            return null;
        }
        return new Owned(mutex);
    }

    private sealed class Owned(Mutex mutex) : IDisposable
    {
        public void Dispose()
        {
            mutex.ReleaseMutex();
            mutex.Dispose();
        }
    }
}