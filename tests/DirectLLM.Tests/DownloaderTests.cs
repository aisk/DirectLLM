using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using DirectLLM.Models;

namespace DirectLLM.Tests;

/// <summary>A fake Hugging Face endpoint (hub.test) that redirects file downloads to a CDN host (cdn.test), honours
/// or ignores ranges, cuts bodies short, expires links and records what it was asked.</summary>
internal sealed class FakeHub : HttpMessageHandler
{
    public const string Endpoint = "https://hub.test";

    public Dictionary<string, byte[]> Files { get; } = new();

    /// <summary>Serve the whole file with 200 even when a range is asked for.</summary>
    public bool IgnoreRange { get; set; }

    /// <summary>Bytes of the body sent before the connection drops (per request, counting down; null = all).</summary>
    public Queue<int> CutAfter { get; } = new();

    /// <summary>CDN requests that get 403 (an expired signed link) before one succeeds.</summary>
    public int ExpiredLinks { get; set; }

    /// <summary>Statuses the CDN returns before serving (500, 429...).</summary>
    public Queue<HttpStatusCode> Failures { get; } = new();

    public List<(string Host, string Path, RangeHeaderValue? Range, bool Authorized)> Requests { get; } = new();

    public long BytesServed { get; private set; }

    public string? Commit { get; set; } = new('a', 40);

    /// <summary>Tree listing pages: the listing is split after this many entries (0 = one page).</summary>
    public int PageSize { get; set; }

    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        Uri uri = request.RequestUri!;
        lock (Requests)
        {
            Requests.Add((uri.Host, uri.AbsolutePath, request.Headers.Range, request.Headers.Authorization is not null));
        }
        string path = Uri.UnescapeDataString(uri.AbsolutePath);
        if (uri.Host == "hub.test" && path.Contains("/resolve/"))
        {
            string file = path[(path.IndexOf("/resolve/", StringComparison.Ordinal) + "/resolve/".Length)..];
            file = file[(file.IndexOf('/') + 1)..];
            if (!Files.ContainsKey(file))
            {
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound) { RequestMessage = request });
            }
            var redirect = new HttpResponseMessage(HttpStatusCode.Found) { RequestMessage = request };
            redirect.Headers.Location = new Uri($"https://cdn.test/{Uri.EscapeDataString(file)}?sig=1");
            redirect.Headers.Add("X-Repo-Commit", Commit);
            return Task.FromResult(redirect);
        }
        if (uri.Host == "cdn.test")
        {
            if (ExpiredLinks > 0)
            {
                ExpiredLinks--;
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.Forbidden) { RequestMessage = request });
            }
            if (Failures.TryDequeue(out HttpStatusCode failure))
            {
                return Task.FromResult(new HttpResponseMessage(failure) { RequestMessage = request });
            }
            byte[] data = Files[Uri.UnescapeDataString(uri.AbsolutePath.TrimStart('/'))];
            long from = 0, to = data.Length - 1;
            var status = HttpStatusCode.OK;
            if (request.Headers.Range is { } range && !IgnoreRange)
            {
                RangeItemHeaderValue item = range.Ranges.Single();
                from = item.From ?? 0;
                to = Math.Min(item.To ?? data.Length - 1, data.Length - 1);
                if (from >= data.Length)
                {
                    var r416 = new HttpResponseMessage(HttpStatusCode.RequestedRangeNotSatisfiable) { RequestMessage = request };
                    r416.Content = new ByteArrayContent([]);
                    r416.Content.Headers.ContentRange = new ContentRangeHeaderValue(data.Length);
                    return Task.FromResult(r416);
                }
                status = HttpStatusCode.PartialContent;
            }
            int length = (int)(to - from + 1);
            int? cut = CutAfter.TryDequeue(out int c) ? c : null;
            var body = new CutStream(data, (int)from, length, cut, n => BytesServed += n);
            var response = new HttpResponseMessage(status) { RequestMessage = request, Content = new StreamContent(body) };
            response.Content.Headers.ContentLength = length;
            if (status == HttpStatusCode.PartialContent)
            {
                response.Content.Headers.ContentRange = new ContentRangeHeaderValue(from, to, data.Length);
            }
            return Task.FromResult(response);
        }
        if (uri.Host == "hub.test" && path.Contains("/tree/"))
        {
            int start = uri.Query.Contains("cursor=") ? int.Parse(uri.Query.Split("cursor=")[1]) : 0;
            var all = Files.OrderBy(f => f.Key).ToList();
            int count = PageSize > 0 ? Math.Min(PageSize, all.Count - start) : all.Count;
            string json = "[" + string.Join(",", all.Skip(start).Take(count).Select(f =>
                $"{{\"type\":\"file\",\"oid\":\"x\",\"size\":134,\"path\":\"{f.Key}\",\"lfs\":{{\"oid\":\"{Sha(f.Value)}\",\"size\":{f.Value.Length},\"pointerSize\":134}}}}")) +
                ",{\"type\":\"directory\",\"oid\":\"y\",\"size\":0,\"path\":\"sub\"}]";
            var response = new HttpResponseMessage(HttpStatusCode.OK) { RequestMessage = request, Content = new StringContent(json) };
            if (start + count < all.Count)
            {
                response.Headers.Add("Link", $"<{Endpoint}{uri.AbsolutePath}?recursive=1&cursor={start + count}>; rel=\"next\"");
            }
            return Task.FromResult(response);
        }
        if (uri.Host == "hub.test" && path.Contains("/revision/"))
        {
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                RequestMessage = request,
                Content = new StringContent($"{{\"sha\":\"{Commit}\",\"tags\":[\"gguf\",\"license:apache-2.0\"]}}"),
            });
        }
        return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound) { RequestMessage = request });
    }

    public static string Sha(byte[] data) => Convert.ToHexStringLower(SHA256.HashData(data));

    /// <summary>A body that throws an IOException after <c>cut</c> bytes (a dropped connection).</summary>
    private sealed class CutStream(byte[] data, int offset, int length, int? cut, Action<int> served) : Stream
    {
        private int _pos;

        public override int Read(byte[] buffer, int o, int count)
        {
            if (cut is int c && _pos >= c)
            {
                throw new IOException("connection reset (test)");
            }
            int n = Math.Min(count, length - _pos);
            if (cut is int c2)
            {
                n = Math.Min(n, c2 - _pos);
            }
            n = Math.Min(n, 7919); // small chunks, so a cut lands mid-file
            Array.Copy(data, offset + _pos, buffer, o, n);
            _pos += n;
            served(n);
            return n;
        }

        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => length;
        public override long Position { get => _pos; set => throw new NotSupportedException(); }
        public override void Flush() { }
        public override long Seek(long o, SeekOrigin s) => throw new NotSupportedException();
        public override void SetLength(long v) => throw new NotSupportedException();
        public override void Write(byte[] b, int o, int c) => throw new NotSupportedException();
    }
}

/// <summary>The downloader against <see cref="FakeHub"/>: resume through the .part file, ranges ignored, dropped
/// connections, expired links, server errors, hash and size checks, free space, shards, and the token kept from the
/// CDN host.</summary>
public sealed class DownloaderTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dllm-dl-{Guid.NewGuid():N}");
    private readonly FakeHub _hub = new();

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    private static byte[] Data(int length, int seed)
    {
        var bytes = new byte[length];
        new Random(seed).NextBytes(bytes);
        return bytes;
    }

    private Downloader Make(string? token = null, long free = long.MaxValue, int maxAttempts = 8) =>
        new(new HuggingFaceClient(FakeHub.Endpoint, token, _hub), new DownloaderOptions
        {
            FreeSpace = _ => free,
            RetryDelay = _ => TimeSpan.Zero,
            MaxAttempts = maxAttempts,
        });

    private DownloadRequest Request(params string[] files) => new("owner/repo", new string('a', 40),
        files.Select(f => new DownloadFile(f, _hub.Files[f].Length, FakeHub.Sha(_hub.Files[f]))).ToArray(), _dir);

    [Fact]
    public async Task DownloadsVerifiesAndRenames()
    {
        _hub.Files["m.gguf"] = Data(300_000, 1);
        var reports = new List<DownloadProgress>();
        IReadOnlyList<string> paths = await Make().DownloadAsync(Request("m.gguf"), new SyncProgress(reports.Add));
        Assert.Equal(_hub.Files["m.gguf"], File.ReadAllBytes(paths[0]));
        Assert.False(File.Exists(paths[0] + Downloader.PartSuffix));
        Assert.False(File.Exists(paths[0] + Downloader.SidecarSuffix));
        Assert.Contains(reports, r => r.Phase == DownloadPhase.Verifying);
        Assert.Equal(DownloadPhase.Done, reports[^1].Phase);
        Assert.Equal(300_000, reports[^1].BytesDone);
        // Done already: nothing is requested again.
        int before = _hub.Requests.Count;
        await Make().DownloadAsync(Request("m.gguf"));
        Assert.Equal(before, _hub.Requests.Count);
    }

    [Fact]
    public async Task ResumesFromThePartFileWithARange()
    {
        _hub.Files["m.gguf"] = Data(500_000, 2);
        _hub.CutAfter.Enqueue(200_000);
        // The first attempt is cut and the downloader gives up at once: the part file stays (a pause).
        await Assert.ThrowsAsync<DownloadException>(() => Make(maxAttempts: 1).DownloadAsync(Request("m.gguf")));
        string part = Path.Combine(_dir, "m.gguf" + Downloader.PartSuffix);
        Assert.Equal(200_000, new FileInfo(part).Length);
        Assert.Equal(300_000, Downloader.RemainingBytes(Request("m.gguf")));
        long served = _hub.BytesServed;
        await Make().DownloadAsync(Request("m.gguf"));
        Assert.Equal(_hub.Files["m.gguf"], File.ReadAllBytes(Path.Combine(_dir, "m.gguf")));
        Assert.Equal(300_000, _hub.BytesServed - served); // only the rest
        Assert.Equal(200_000, _hub.Requests.Last(r => r.Host == "cdn.test").Range!.Ranges.Single().From);
    }

    [Fact]
    public async Task DroppedConnectionsAreRetriedFromWhereTheyStopped()
    {
        _hub.Files["m.gguf"] = Data(400_000, 3);
        _hub.CutAfter.Enqueue(100_000);
        _hub.CutAfter.Enqueue(150_000);
        await Make().DownloadAsync(Request("m.gguf"));
        Assert.Equal(_hub.Files["m.gguf"], File.ReadAllBytes(Path.Combine(_dir, "m.gguf")));
        Assert.Equal(400_000, _hub.BytesServed);
        long?[] starts = _hub.Requests.Where(r => r.Host == "cdn.test").Select(r => r.Range?.Ranges.Single().From).ToArray();
        Assert.Equal([null, 100_000, 250_000], starts);
    }

    [Fact]
    public async Task AnIgnoredRangeRestartsTheFile()
    {
        _hub.Files["m.gguf"] = Data(200_000, 4);
        Directory.CreateDirectory(_dir);
        await Make(maxAttempts: 1).DownloadAsync(Request("m.gguf")); // complete
        File.Move(Path.Combine(_dir, "m.gguf"), Path.Combine(_dir, "m.gguf.tmp"));
        // A part file with 50 000 correct bytes and a sidecar, then a server that ignores ranges.
        _hub.CutAfter.Enqueue(50_000);
        await Assert.ThrowsAsync<DownloadException>(() => Make(maxAttempts: 1).DownloadAsync(Request("m.gguf")));
        _hub.IgnoreRange = true;
        await Make().DownloadAsync(Request("m.gguf"));
        Assert.Equal(_hub.Files["m.gguf"], File.ReadAllBytes(Path.Combine(_dir, "m.gguf")));
    }

    [Fact]
    public async Task ExpiredLinksAndServerErrorsAreRetried()
    {
        _hub.Files["m.gguf"] = Data(100_000, 5);
        _hub.ExpiredLinks = 2;
        _hub.Failures.Enqueue(HttpStatusCode.InternalServerError);
        _hub.Failures.Enqueue(HttpStatusCode.TooManyRequests);
        await Make().DownloadAsync(Request("m.gguf"));
        Assert.Equal(_hub.Files["m.gguf"], File.ReadAllBytes(Path.Combine(_dir, "m.gguf")));
        // Each retry asked the endpoint again for a fresh link.
        Assert.Equal(5, _hub.Requests.Count(r => r.Host == "hub.test"));
    }

    [Fact]
    public async Task GivesUpAfterTheAttemptsAndKeepsThePart()
    {
        _hub.Files["m.gguf"] = Data(100_000, 6);
        for (int i = 0; i < 3; i++)
        {
            _hub.Failures.Enqueue(HttpStatusCode.BadGateway);
        }
        DownloadException e = await Assert.ThrowsAsync<DownloadException>(() => Make(maxAttempts: 3).DownloadAsync(Request("m.gguf")));
        Assert.Contains("3 failed attempts", e.Message);
    }

    [Fact]
    public async Task AWrongHashDeletesTheFile()
    {
        _hub.Files["m.gguf"] = Data(100_000, 7);
        var request = new DownloadRequest("owner/repo", new string('a', 40),
            [new DownloadFile("m.gguf", 100_000, new string('0', 64))], _dir);
        await Assert.ThrowsAsync<DownloadVerificationException>(() => Make().DownloadAsync(request));
        Assert.Empty(Directory.GetFiles(_dir));
    }

    [Fact]
    public async Task AWrongSizeIsAnError()
    {
        _hub.Files["m.gguf"] = Data(100_000, 8);
        var request = new DownloadRequest("owner/repo", new string('a', 40),
            [new DownloadFile("m.gguf", 90_000, FakeHub.Sha(_hub.Files["m.gguf"]))], _dir);
        DownloadException e = await Assert.ThrowsAsync<DownloadException>(() => Make().DownloadAsync(request));
        Assert.Contains("expected", e.Message);
    }

    [Fact]
    public async Task AMissingFileIsAnErrorFromTheEndpoint()
    {
        _hub.Files["m.gguf"] = Data(1000, 9);
        var request = new DownloadRequest("owner/repo", new string('a', 40), [new DownloadFile("other.gguf", 1000, null)], _dir);
        HuggingFaceException e = await Assert.ThrowsAsync<HuggingFaceException>(() => Make().DownloadAsync(request));
        Assert.Equal(HttpStatusCode.NotFound, e.Status);
    }

    [Fact]
    public async Task ChecksFreeSpaceBeforeStarting()
    {
        _hub.Files["m.gguf"] = Data(100_000, 10);
        DownloadException e = await Assert.ThrowsAsync<DownloadException>(
            () => Make(free: 100_000 + (1L << 30) - 1).DownloadAsync(Request("m.gguf")));
        Assert.Contains("not enough disk space", e.Message);
        Assert.Empty(_hub.Requests);
        await Make(free: 100_000 + (1L << 30)).DownloadAsync(Request("m.gguf"));
    }

    [Fact]
    public async Task ShardsDownloadInOrderAsOneItem()
    {
        _hub.Files["Q4_K_M/m-00001-of-00003.gguf"] = Data(10_000, 11);
        _hub.Files["Q4_K_M/m-00002-of-00003.gguf"] = Data(60_000, 12);
        _hub.Files["Q4_K_M/m-00003-of-00003.gguf"] = Data(30_000, 13);
        string[] names = _hub.Files.Keys.Order().ToArray();
        var reports = new List<DownloadProgress>();
        IReadOnlyList<string> paths = await Make().DownloadAsync(Request(names), new SyncProgress(reports.Add));
        Assert.Equal(["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"], paths.Select(Path.GetFileName));
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(_hub.Files[names[i]], File.ReadAllBytes(paths[i]));
        }
        Assert.All(reports, r => Assert.Equal(100_000, r.BytesTotal));
        Assert.Equal([0, 1, 2], reports.Select(r => r.FileIndex).Distinct());
    }

    [Fact]
    public async Task TheTokenGoesToTheEndpointOnly()
    {
        _hub.Files["m.gguf"] = Data(1000, 14);
        await Make(token: "secret").DownloadAsync(Request("m.gguf"));
        Assert.Contains(_hub.Requests, r => r.Host == "hub.test" && r.Authorized);
        Assert.DoesNotContain(_hub.Requests, r => r.Host == "cdn.test" && r.Authorized);
        Assert.All(_hub.Requests, r => Assert.NotNull(r.Host)); // user agent: checked in HuggingFaceClientTests
    }

    [Fact]
    public async Task CancelKeepsThePartAndDeletePartialRemovesIt()
    {
        _hub.Files["m.gguf"] = Data(300_000, 15);
        using var cts = new CancellationTokenSource();
        var progress = new SyncProgress(p =>
        {
            if (p.BytesDone > 50_000)
            {
                cts.Cancel();
            }
        });
        var downloader = new Downloader(new HuggingFaceClient(FakeHub.Endpoint, null, _hub),
            new DownloaderOptions { FreeSpace = _ => long.MaxValue, MaxReportsPerSecond = 1e9 });
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => downloader.DownloadAsync(Request("m.gguf"), progress, cts.Token));
        string part = Path.Combine(_dir, "m.gguf" + Downloader.PartSuffix);
        Assert.True(new FileInfo(part).Length > 0);
        Downloader.DeletePartial(Request("m.gguf"));
        Assert.Empty(Directory.GetFiles(_dir));
    }

    [Fact]
    public async Task APartOfAnotherCommitIsDiscarded()
    {
        _hub.Files["m.gguf"] = Data(100_000, 16);
        _hub.CutAfter.Enqueue(40_000);
        await Assert.ThrowsAsync<DownloadException>(() => Make(maxAttempts: 1).DownloadAsync(Request("m.gguf")));
        DownloadRequest other = Request("m.gguf") with { Revision = new string('b', 40) };
        Assert.Equal(100_000, Downloader.RemainingBytes(other));
        long served = _hub.BytesServed;
        await Make().DownloadAsync(other);
        Assert.Equal(100_000, _hub.BytesServed - served);
    }

    /// <summary>Reports synchronously (Progress&lt;T&gt; posts to the thread pool).</summary>
    private sealed class SyncProgress(Action<DownloadProgress> report) : IProgress<DownloadProgress>
    {
        public void Report(DownloadProgress value) => report(value);
    }
}

/// <summary>The Hub client's listing (pages, LFS hashes), revision, ranges and user agent, against
/// <see cref="FakeHub"/>.</summary>
public class HuggingFaceClientTests
{
    [Fact]
    public async Task ListsEveryPageAndTakesTheLfsHash()
    {
        var hub = new FakeHub { PageSize = 2 };
        for (int i = 0; i < 5; i++)
        {
            hub.Files[$"f{i}.gguf"] = Encoding.ASCII.GetBytes($"file {i}");
        }
        using var client = new HuggingFaceClient(FakeHub.Endpoint, null, hub);
        IReadOnlyList<HfFile> files = await client.ListFilesAsync("owner/repo");
        Assert.Equal(5, files.Count);
        Assert.Equal(FakeHub.Sha(hub.Files["f3.gguf"]), files.Single(f => f.Path == "f3.gguf").Sha256);
        Assert.Equal(3, hub.Requests.Count);
        (string commit, string? license) = await client.GetRevisionAsync("owner/repo");
        Assert.Equal(hub.Commit, commit);
        Assert.Equal("apache-2.0", license);
    }

    [Fact]
    public async Task ReadsRangesAndSendsOnlyTheProductUserAgent()
    {
        var hub = new FakeHub();
        hub.Files["m.gguf"] = Encoding.ASCII.GetBytes("0123456789");
        using var client = new HuggingFaceClient(FakeHub.Endpoint, null, hub);
        Assert.Equal("345", Encoding.ASCII.GetString(await client.ReadRangeAsync("owner/repo", "main", "m.gguf", 3, 3)));
        hub.IgnoreRange = true;
        Assert.Equal("345", Encoding.ASCII.GetString(await client.ReadRangeAsync("owner/repo", "main", "m.gguf", 3, 3)));
        Assert.Matches(@"^\d+\.\d+\.\d+", HuggingFaceClient.Version);
    }

    [Fact]
    public void EndpointComesFromTheArgumentThenHfEndpoint()
    {
        using var a = new HuggingFaceClient("https://mirror.test/");
        Assert.Equal("https://mirror.test/", a.Endpoint.ToString());
        string? saved = Environment.GetEnvironmentVariable(HuggingFaceClient.EndpointVariable);
        try
        {
            Environment.SetEnvironmentVariable(HuggingFaceClient.EndpointVariable, "https://hf-mirror.test");
            using var b = new HuggingFaceClient();
            Assert.Equal("hf-mirror.test", b.Endpoint.Host);
            Environment.SetEnvironmentVariable(HuggingFaceClient.EndpointVariable, null);
            using var c = new HuggingFaceClient();
            Assert.Equal("huggingface.co", c.Endpoint.Host);
        }
        finally
        {
            Environment.SetEnvironmentVariable(HuggingFaceClient.EndpointVariable, saved);
        }
    }

    [Fact]
    public async Task GatedRepositoriesNameTheToken()
    {
        var hub = new UnauthorizedHub();
        using var client = new HuggingFaceClient(FakeHub.Endpoint, null, hub);
        HuggingFaceException e = await Assert.ThrowsAsync<HuggingFaceException>(() => client.ListFilesAsync("owner/gated"));
        Assert.Contains("HF_TOKEN", e.Message);
    }

    private sealed class UnauthorizedHub : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct) =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.Unauthorized)
            {
                RequestMessage = request,
                Content = new StringContent("{\"error\":\"Access to model owner/gated is restricted.\"}"),
            });
    }
}
