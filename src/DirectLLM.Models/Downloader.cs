using System.Diagnostics;
using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace DirectLLM.Models;

/// <summary>One file to download: its path in the repository, its size and the expected SHA-256 (null: not
/// verified).</summary>
public sealed record DownloadFile(string Path, long Size, string? Sha256)
{
    /// <summary>The file's name on disk: the last component of <see cref="Path"/> (shards of one model land side by
    /// side, whichever repository folder they come from).</summary>
    public string LocalName => System.IO.Path.GetFileName(Path);
}

/// <summary>A download: files of one repository at one commit, into one folder. A multi-shard GGUF is one request
/// with its shards in order.</summary>
public sealed record DownloadRequest(string Repo, string Revision, IReadOnlyList<DownloadFile> Files, string Directory)
{
    public long TotalBytes => Files.Sum(f => f.Size);

    /// <summary>The final paths, in file order.</summary>
    public IReadOnlyList<string> LocalPaths => Files.Select(f => System.IO.Path.Combine(Directory, f.LocalName)).ToArray();
}

public enum DownloadPhase
{
    Downloading,
    Verifying,
    Done,
}

/// <summary>Progress of a download: <see cref="BytesDone"/> of <see cref="BytesTotal"/> over every file (while
/// verifying: bytes hashed of the current file's <see cref="FileBytes"/>), the transfer rate averaged over the last
/// 5 s.</summary>
public sealed record DownloadProgress(int FileIndex, int FileCount, string File, DownloadPhase Phase, long BytesDone,
    long BytesTotal, double BytesPerSecond, long FileBytesDone = 0, long FileBytes = 0)
{
    /// <summary>Estimated time left at the current rate (null when unknown).</summary>
    public TimeSpan? Remaining => BytesPerSecond > 0 && Phase == DownloadPhase.Downloading
        ? TimeSpan.FromSeconds((BytesTotal - BytesDone) / BytesPerSecond)
        : null;
}

/// <summary>A download that cannot go on: not enough disk space, a file the server does not have, a size or hash
/// that does not match. The <c>.part</c> file is kept unless the message says otherwise.</summary>
public class DownloadException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>The finished file's SHA-256 is not the expected one; the partial file was deleted.</summary>
public sealed class DownloadVerificationException(string message) : DownloadException(message);

public sealed record DownloaderOptions
{
    /// <summary>Space left free on the target volume after the download.</summary>
    public long FreeSpaceMargin { get; init; } = 1L << 30;

    /// <summary>Free bytes of the volume holding a folder (tests replace it).</summary>
    public Func<string, long> FreeSpace { get; init; } = DefaultFreeSpace;

    /// <summary>Consecutive failed attempts (network errors, server errors, short bodies) before a file gives up;
    /// any progress resets the count.</summary>
    public int MaxAttempts { get; init; } = 8;

    /// <summary>The wait before attempt n (from 1): 1 s doubling to 60 s.</summary>
    public Func<int, TimeSpan> RetryDelay { get; init; } =
        n => TimeSpan.FromSeconds(Math.Min(60, Math.Pow(2, Math.Max(0, n - 1))));

    /// <summary>A transfer that receives nothing for this long is dropped and retried.</summary>
    public TimeSpan StallTimeout { get; init; } = TimeSpan.FromSeconds(60);

    /// <summary>Progress reports per second at most (the last one of a file is always sent).</summary>
    public double MaxReportsPerSecond { get; init; } = 4;

    /// <summary>Called with a line for each retry (the reason and the wait).</summary>
    public Action<string>? Log { get; init; }

    public static long DefaultFreeSpace(string directory) =>
        new DriveInfo(Path.GetPathRoot(Path.GetFullPath(directory))!).AvailableFreeSpace;
}

/// <summary>Downloads repository files with resume and verification.
///
/// Each file is written to <c>&lt;name&gt;.part</c> next to its final name, with a sidecar
/// <c>&lt;name&gt;.part.json</c> naming the endpoint, repository, commit, path, size and SHA-256. The length of the
/// <c>.part</c> file is the resume position (<c>Range: bytes=N-</c>): a <c>206</c> continues it, a <c>200</c> (the
/// server ignored the range) or a sidecar that names something else starts it again. Network errors, server errors and
/// an expired CDN link (403/404 after a redirect: the resolve URL is requested again) are retried with backoff.
/// When the last byte is written the whole file is hashed; only a file with the expected SHA-256 is renamed to its
/// final name, and a mismatch deletes it. Cancelling (pause) keeps the <c>.part</c> file; <see cref="DeletePartial"/>
/// removes it. Free space (the remaining bytes plus a margin) is checked before the download and before each file.</summary>
public sealed class Downloader(HuggingFaceClient client, DownloaderOptions? options = null)
{
    private readonly DownloaderOptions _o = options ?? new DownloaderOptions();

    public const string PartSuffix = ".part";
    public const string SidecarSuffix = ".part.json";

    /// <summary>Downloads every file of <paramref name="request"/> that is not complete yet, in order; returns the
    /// final paths. A final file of the right size is taken as done (only verified files are ever renamed to it).</summary>
    public async Task<IReadOnlyList<string>> DownloadAsync(DownloadRequest request,
        IProgress<DownloadProgress>? progress = null, CancellationToken ct = default)
    {
        Directory.CreateDirectory(request.Directory);
        var reporter = new Reporter(progress, request, _o.MaxReportsPerSecond);
        IReadOnlyList<string> finals = request.LocalPaths;
        for (int i = 0; i < request.Files.Count; i++)
        {
            CheckFreeSpace(request, i);
            await DownloadFileAsync(request, i, finals[i], reporter, ct).ConfigureAwait(false);
        }
        reporter.Report(request.Files.Count - 1, DownloadPhase.Done, force: true);
        return finals;
    }

    /// <summary>Bytes still to download: the files not complete minus what their <c>.part</c> files hold.</summary>
    public static long RemainingBytes(DownloadRequest request, int fromFile = 0)
    {
        long remaining = 0;
        IReadOnlyList<string> finals = request.LocalPaths;
        for (int i = fromFile; i < request.Files.Count; i++)
        {
            DownloadFile f = request.Files[i];
            if (IsComplete(finals[i], f))
            {
                continue;
            }
            long have = File.Exists(finals[i] + PartSuffix) && SidecarMatches(request, f, finals[i])
                ? Math.Min(new FileInfo(finals[i] + PartSuffix).Length, f.Size)
                : 0;
            remaining += f.Size - have;
        }
        return remaining;
    }

    /// <summary>Whether every file of <paramref name="request"/> is complete on disk.</summary>
    public static bool IsDownloaded(DownloadRequest request) =>
        request.Files.Select((f, i) => IsComplete(request.LocalPaths[i], f)).All(x => x);

    /// <summary>Deletes the partial files (and sidecars) of <paramref name="request"/> (cancel).</summary>
    public static void DeletePartial(DownloadRequest request)
    {
        foreach (string final in request.LocalPaths)
        {
            File.Delete(final + PartSuffix);
            File.Delete(final + SidecarSuffix);
        }
    }

    private static bool IsComplete(string final, DownloadFile f) => File.Exists(final) && new FileInfo(final).Length == f.Size;

    private void CheckFreeSpace(DownloadRequest request, int fromFile)
    {
        long remaining = RemainingBytes(request, fromFile);
        if (remaining == 0)
        {
            return;
        }
        long free = _o.FreeSpace(request.Directory);
        if (free < remaining + _o.FreeSpaceMargin)
        {
            throw new DownloadException(
                $"not enough disk space in {request.Directory}: {Format.Bytes(remaining)} to download plus " +
                $"{Format.Bytes(_o.FreeSpaceMargin)} to keep free, {Format.Bytes(free)} free");
        }
    }

    private async Task DownloadFileAsync(DownloadRequest request, int index, string final, Reporter reporter,
        CancellationToken ct)
    {
        DownloadFile f = request.Files[index];
        if (IsComplete(final, f))
        {
            reporter.FileDone(index, f.Size);
            return;
        }
        string part = final + PartSuffix;
        if (File.Exists(part) && !SidecarMatches(request, f, final))
        {
            File.Delete(part); // a different file, commit or size: start again
        }
        WriteSidecar(request, f, final);
        int failures = 0;
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            long pos = File.Exists(part) ? new FileInfo(part).Length : 0;
            if (pos > f.Size)
            {
                File.Delete(part);
                pos = 0;
            }
            if (pos == f.Size)
            {
                break;
            }
            reporter.SetFile(index, pos);
            long before = pos;
            string? retry;
            try
            {
                retry = await TransferAsync(request, f, part, pos, index, reporter, ct).ConfigureAwait(false);
            }
            catch (Exception e) when (IsTransient(e, ct))
            {
                retry = e.Message;
            }
            if (retry is null)
            {
                continue; // the server ignored the range or sent the whole file: re-read the length
            }
            long after = File.Exists(part) ? new FileInfo(part).Length : 0;
            failures = after > before ? 1 : failures + 1;
            if (failures >= _o.MaxAttempts)
            {
                throw new DownloadException($"{f.Path}: giving up after {failures} failed attempts ({retry}); " +
                                            "the partial file is kept, run the download again to resume");
            }
            TimeSpan wait = _o.RetryDelay(failures);
            _o.Log?.Invoke($"{f.LocalName}: {retry}; retrying in {wait.TotalSeconds:F0} s");
            await Task.Delay(wait, ct).ConfigureAwait(false);
        }
        if (f.Sha256 is { } expected)
        {
            string actual = await HashAsync(part, index, reporter, ct).ConfigureAwait(false);
            if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
            {
                File.Delete(part);
                File.Delete(final + SidecarSuffix);
                throw new DownloadVerificationException(
                    $"{f.Path}: SHA-256 {actual} does not match the expected {expected.ToLowerInvariant()}; the file was deleted");
            }
        }
        File.Move(part, final, overwrite: true);
        File.Delete(final + SidecarSuffix);
        reporter.FileDone(index, f.Size);
    }

    /// <summary>One request from <paramref name="pos"/>: appends what arrives to the part file. Returns null when
    /// the loop should simply look again (done, or restarted from 0), or the reason to retry after a wait.</summary>
    private async Task<string?> TransferAsync(DownloadRequest request, DownloadFile f, string part, long pos, int index,
        Reporter reporter, CancellationToken ct)
    {
        using HttpResponseMessage response = await client
            .GetFileAsync(request.Repo, request.Revision, f.Path, pos, ct: ct).ConfigureAwait(false);
        HttpStatusCode status = response.StatusCode;
        bool fromEndpoint = response.RequestMessage?.RequestUri is { } uri &&
                            string.Equals(uri.Host, client.Endpoint.Host, StringComparison.OrdinalIgnoreCase);
        switch (status)
        {
            case HttpStatusCode.PartialContent:
                if (response.Content.Headers.ContentRange?.From is long start && start != pos)
                {
                    File.Delete(part); // not the range asked for: start again
                    return null;
                }
                break;
            case HttpStatusCode.OK:
                if (pos > 0)
                {
                    File.Delete(part); // the server ignored the range: the body starts at byte 0
                    pos = 0;
                    reporter.SetFile(index, 0);
                }
                break;
            case HttpStatusCode.RequestedRangeNotSatisfiable:
                long? length = response.Content.Headers.ContentRange?.Length;
                if (length is long total && total != f.Size)
                {
                    throw new DownloadException($"{f.Path}: the server has {total} bytes, {f.Size} were expected");
                }
                File.Delete(part); // the part file is past the end: start again
                return null;
            case HttpStatusCode.Forbidden or HttpStatusCode.NotFound or HttpStatusCode.Gone when !fromEndpoint:
                return $"the download link expired (HTTP {(int)status})"; // a fresh resolve gives a new link
            case HttpStatusCode.TooManyRequests or HttpStatusCode.RequestTimeout:
                return $"HTTP {(int)status}";
            default:
                if ((int)status >= 500)
                {
                    return $"HTTP {(int)status}";
                }
                await client.EnsureSuccessAsync(response, f.Path, ct).ConfigureAwait(false);
                throw new DownloadException($"{f.Path}: unexpected HTTP {(int)status}");
        }
        long? bodyLength = response.Content.Headers.ContentLength;
        if (bodyLength is long n && pos + n != f.Size)
        {
            throw new DownloadException($"{f.Path}: the server would send {pos + n} bytes in all, {f.Size} were expected");
        }
        await using Stream body = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        await using var output = new FileStream(part, pos == 0 ? FileMode.Create : FileMode.Append, FileAccess.Write,
            FileShare.Read, 1 << 20, FileOptions.Asynchronous);
        byte[] buffer = new byte[1 << 20];
        long written = pos;
        using var stall = CancellationTokenSource.CreateLinkedTokenSource(ct);
        while (true)
        {
            stall.CancelAfter(_o.StallTimeout);
            int read;
            try
            {
                read = await body.ReadAsync(buffer, stall.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                await output.FlushAsync(ct).ConfigureAwait(false);
                return $"no data for {_o.StallTimeout.TotalSeconds:F0} s";
            }
            if (read == 0)
            {
                break;
            }
            if (written + read > f.Size)
            {
                throw new DownloadException($"{f.Path}: the server sent more than the expected {f.Size} bytes");
            }
            try
            {
                await output.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
            }
            catch (IOException e) when (IsDiskFull(e))
            {
                throw new DownloadException($"the disk holding {request.Directory} is full; the partial file is kept", e);
            }
            written += read;
            reporter.Advance(index, read, written);
        }
        await output.FlushAsync(ct).ConfigureAwait(false);
        return written == f.Size ? null : $"the connection closed at byte {written} of {f.Size}";
    }

    private static bool IsTransient(Exception e, CancellationToken ct) =>
        !ct.IsCancellationRequested && e is HttpRequestException or TimeoutException ||
        (e is IOException io && !IsDiskFull(io) && e is not FileNotFoundException and not DirectoryNotFoundException) ||
        (e is OperationCanceledException && !ct.IsCancellationRequested); // a timeout inside HttpClient

    private static bool IsDiskFull(IOException e) => (e.HResult & 0xFFFF) is 0x70 or 0x27;

    private async Task<string> HashAsync(string path, int index, Reporter reporter, CancellationToken ct)
    {
        using var sha = SHA256.Create();
        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20,
            FileOptions.Asynchronous | FileOptions.SequentialScan);
        byte[] buffer = new byte[4 << 20];
        long done = 0, total = stream.Length;
        int read;
        while ((read = await stream.ReadAsync(buffer, ct).ConfigureAwait(false)) > 0)
        {
            sha.TransformBlock(buffer, 0, read, null, 0);
            done += read;
            reporter.Verifying(index, done, total);
        }
        sha.TransformFinalBlock([], 0, 0);
        return Convert.ToHexStringLower(sha.Hash!);
    }

    // ------------------------------------------------------------------ sidecar

    internal sealed record Sidecar(
        [property: JsonPropertyName("endpoint")] string Endpoint,
        [property: JsonPropertyName("repo")] string Repo,
        [property: JsonPropertyName("revision")] string Revision,
        [property: JsonPropertyName("path")] string Path,
        [property: JsonPropertyName("size")] long Size,
        [property: JsonPropertyName("sha256")] string? Sha256);

    private void WriteSidecar(DownloadRequest request, DownloadFile f, string final) =>
        File.WriteAllText(final + SidecarSuffix, JsonSerializer.Serialize(
            new Sidecar(client.Endpoint.ToString(), request.Repo, request.Revision, f.Path, f.Size, f.Sha256),
            DownloaderJson.Default.Sidecar));

    /// <summary>Whether the sidecar of <paramref name="final"/> describes the same file (the endpoint may differ: a
    /// mirror serves the same bytes).</summary>
    private static bool SidecarMatches(DownloadRequest request, DownloadFile f, string final)
    {
        try
        {
            Sidecar? s = JsonSerializer.Deserialize(File.ReadAllText(final + SidecarSuffix), DownloaderJson.Default.Sidecar);
            return s is not null && s.Repo == request.Repo && s.Revision == request.Revision && s.Path == f.Path &&
                   s.Size == f.Size && string.Equals(s.Sha256, f.Sha256, StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    // ------------------------------------------------------------------ progress

    /// <summary>Totals over the request, a 5 s rate window and the report rate limit.</summary>
    private sealed class Reporter(IProgress<DownloadProgress>? sink, DownloadRequest request, double maxPerSecond)
    {
        private readonly long[] _done = new long[request.Files.Count];
        private readonly Queue<(double Time, long Bytes)> _window = new();
        private readonly Stopwatch _clock = Stopwatch.StartNew();
        private long _transferred;
        private double _lastReport = double.NegativeInfinity;
        private (DownloadPhase Phase, long Done, long Total) _verify;

        public void SetFile(int index, long bytes)
        {
            _done[index] = bytes;
            Report(index, DownloadPhase.Downloading, force: true);
        }

        public void Advance(int index, int read, long fileBytes)
        {
            _done[index] = fileBytes;
            _transferred += read;
            Report(index, DownloadPhase.Downloading, force: false);
        }

        public void Verifying(int index, long done, long total)
        {
            _verify = (DownloadPhase.Verifying, done, total);
            Report(index, DownloadPhase.Verifying, force: done == total);
        }

        public void FileDone(int index, long size)
        {
            _done[index] = size;
            Report(index, DownloadPhase.Downloading, force: true);
        }

        public void Report(int index, DownloadPhase phase, bool force)
        {
            if (sink is null)
            {
                return;
            }
            double now = _clock.Elapsed.TotalSeconds;
            _window.Enqueue((now, _transferred));
            while (_window.Count > 1 && now - _window.Peek().Time > 5)
            {
                _window.Dequeue();
            }
            if (!force && now - _lastReport < 1 / maxPerSecond)
            {
                return;
            }
            _lastReport = now;
            (double t0, long b0) = _window.Peek();
            double rate = now - t0 > 0.2 ? (_transferred - b0) / (now - t0) : 0;
            DownloadFile f = request.Files[Math.Max(0, index)];
            (long fileDone, long fileTotal) = phase == DownloadPhase.Verifying ? (_verify.Done, _verify.Total) : (_done[index], f.Size);
            sink.Report(new DownloadProgress(index, request.Files.Count, f.LocalName, phase, _done.Sum(),
                request.TotalBytes, rate, fileDone, fileTotal));
        }
    }
}

[JsonSerializable(typeof(Downloader.Sidecar))]
[JsonSourceGenerationOptions(WriteIndented = true)]
internal sealed partial class DownloaderJson : JsonSerializerContext;

/// <summary>Human-readable sizes and rates.</summary>
public static class Format
{
    public static string Bytes(double bytes) => bytes switch
    {
        >= 1L << 30 => $"{bytes / (1L << 30):F1} GiB",
        >= 1L << 20 => $"{bytes / (1L << 20):F0} MiB",
        >= 1L << 10 => $"{bytes / (1L << 10):F0} KiB",
        _ => $"{bytes:F0} B",
    };

    public static string Duration(TimeSpan t) => t.TotalHours >= 1 ? $"{(int)t.TotalHours} h {t.Minutes} min"
        : t.TotalMinutes >= 1 ? $"{(int)t.TotalMinutes} min {t.Seconds} s"
        : $"{Math.Max(0, (int)t.TotalSeconds)} s";
}
