using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using DirectLLM.Server.Tests.Fakes;

namespace DirectLLM.Cli.Tests;

/// <summary><c>dllm pull owner/repo</c> against a local fake of the Hub's API on a real port: the revision and tree
/// listings, the GGUF header read in ranges, the download through a redirect, the SHA-256 check, the file in the
/// download folder, and a second pull that finds it already downloaded.</summary>
[Collection(ProcessStaticsCollection.Name)] // swaps Console.Out
public class PullCommandTests
{
    private const string Repo = "someone/tiny-qwen3-GGUF";
    private const string FileName = "tiny-qwen3-F32.gguf";

    [Fact]
    public async Task PullDownloadsVerifiesAndThenFindsTheFile()
    {
        byte[] data = File.ReadAllBytes(TinyModel.Qwen3.File.Path);
        using var hub = new LocalHub(Repo, FileName, data);
        using var folder = new CliRunner.TempFolder();

        CliRunner.Result r = await CliRunner.RunAsync("pull", Repo, "--endpoint", hub.Endpoint, "--models-dir", folder.Path);
        Assert.True(r.Exit == 0, r.ToString());
        string path = Assert.Single(r.OutLines);
        Assert.StartsWith(folder.Path, path, StringComparison.OrdinalIgnoreCase);
        Assert.EndsWith(FileName, path);
        Assert.Equal(data, File.ReadAllBytes(path));
        Assert.Contains("Verified 1 file(s)", r.Err);
        Assert.Contains("not from the DirectLLM catalog", r.Err);
        Assert.Contains(hub.Requests, p => p.Contains("/resolve/", StringComparison.Ordinal));

        int before = hub.Requests.Count(p => p.StartsWith("/cdn/", StringComparison.Ordinal));
        CliRunner.Result again = await CliRunner.RunAsync("pull", Repo, "--endpoint", hub.Endpoint, "--models-dir", folder.Path);
        Assert.True(again.Exit == 0, again.ToString());
        Assert.Equal(path, Assert.Single(again.OutLines));
        Assert.Contains("Already downloaded", again.Err);
        // The header is read again to resolve the repository, but the file is not downloaded again.
        Assert.True(hub.Requests.Count(p => p.StartsWith("/cdn/", StringComparison.Ordinal)) - before <= 2);
    }

    [Fact]
    public async Task PullOfAFileWithAnotherHashFails()
    {
        byte[] data = File.ReadAllBytes(TinyModel.Qwen3.File.Path);
        using var hub = new LocalHub(Repo, FileName, data, corrupt: true);
        using var folder = new CliRunner.TempFolder();
        CliRunner.Result r = await CliRunner.RunAsync("pull", Repo, "--endpoint", hub.Endpoint, "--models-dir", folder.Path);
        Assert.Equal(1, r.Exit);
        Assert.Contains("error: ", r.Err);
        Assert.Empty(r.Out);
    }

    [Fact]
    public async Task PullOfAMissingRepositoryFails()
    {
        using var hub = new LocalHub(Repo, FileName, [1, 2, 3]);
        using var folder = new CliRunner.TempFolder();
        CliRunner.Result r = await CliRunner.RunAsync("pull", "someone/missing", "--endpoint", hub.Endpoint, "--models-dir", folder.Path);
        Assert.Equal(1, r.Exit);
        Assert.Contains("HTTP 404", r.Err);
    }

    /// <summary>One repository with one file, served on a free localhost port: <c>api/models/.../revision</c> and
    /// <c>tree</c>, and <c>.../resolve/...</c> redirecting to <c>/cdn/</c>, which serves ranges. With
    /// <c>corrupt</c> the listing reports another SHA-256.</summary>
    private sealed class LocalHub : IDisposable
    {
        private readonly HttpListener _listener = new();
        private readonly string _repo, _file;
        private readonly byte[] _data;
        private readonly string _sha;
        private readonly Task _loop;
        private readonly List<string> _requests = [];

        public LocalHub(string repo, string file, byte[] data, bool corrupt = false)
        {
            _repo = repo;
            _file = file;
            _data = data;
            _sha = Convert.ToHexStringLower(SHA256.HashData(corrupt ? [.. data, 0] : data));
            int port = FreePort();
            Endpoint = $"http://localhost:{port}";
            _listener.Prefixes.Add(Endpoint + "/");
            _listener.Start();
            _loop = Task.Run(Loop);
        }

        public string Endpoint { get; }

        public IReadOnlyList<string> Requests
        {
            get
            {
                lock (_requests)
                {
                    return [.. _requests];
                }
            }
        }

        private static int FreePort()
        {
            var l = new TcpListener(IPAddress.Loopback, 0);
            l.Start();
            int port = ((IPEndPoint)l.LocalEndpoint).Port;
            l.Stop();
            return port;
        }

        private async Task Loop()
        {
            while (_listener.IsListening)
            {
                HttpListenerContext ctx;
                try
                {
                    ctx = await _listener.GetContextAsync();
                }
                catch (Exception e) when (e is HttpListenerException or ObjectDisposedException or InvalidOperationException)
                {
                    return;
                }
                try
                {
                    Serve(ctx);
                }
                catch (Exception e) when (e is HttpListenerException or IOException)
                {
                    // The client went away (it read only the header it needed).
                }
                finally
                {
                    try
                    {
                        ctx.Response.Close();
                    }
                    catch (Exception e) when (e is HttpListenerException or ObjectDisposedException)
                    {
                    }
                }
            }
        }

        private void Serve(HttpListenerContext ctx)
        {
            string path = Uri.UnescapeDataString(ctx.Request.Url!.AbsolutePath);
            lock (_requests)
            {
                _requests.Add(path);
            }
            HttpListenerResponse res = ctx.Response;
            string commit = new('c', 40);
            if (path == $"/api/models/{_repo}/revision/main")
            {
                Text(res, $"{{\"sha\":\"{commit}\",\"tags\":[\"gguf\",\"license:apache-2.0\"]}}");
            }
            else if (path == $"/api/models/{_repo}/tree/{commit}")
            {
                Text(res, $"[{{\"type\":\"file\",\"oid\":\"x\",\"size\":134,\"path\":\"{_file}\"," +
                          $"\"lfs\":{{\"oid\":\"{_sha}\",\"size\":{_data.Length},\"pointerSize\":134}}}}]");
            }
            else if (path == $"/{_repo}/resolve/{commit}/{_file}")
            {
                res.StatusCode = 302;
                res.Headers["Location"] = $"{Endpoint}/cdn/{_file}?sig=1";
                res.Headers["X-Repo-Commit"] = commit;
            }
            else if (path == $"/cdn/{_file}")
            {
                long from = 0, to = _data.Length - 1;
                if (ctx.Request.Headers["Range"] is { } range && range.StartsWith("bytes=", StringComparison.Ordinal))
                {
                    string[] parts = range["bytes=".Length..].Split('-');
                    from = long.Parse(parts[0]);
                    to = parts[1].Length > 0 ? Math.Min(long.Parse(parts[1]), _data.Length - 1) : _data.Length - 1;
                    if (from >= _data.Length)
                    {
                        res.StatusCode = 416;
                        res.Headers["Content-Range"] = $"bytes */{_data.Length}";
                        return;
                    }
                    res.StatusCode = 206;
                    res.Headers["Content-Range"] = $"bytes {from}-{to}/{_data.Length}";
                }
                res.ContentLength64 = to - from + 1;
                res.OutputStream.Write(_data, (int)from, (int)(to - from + 1));
            }
            else
            {
                res.StatusCode = 404;
                Text(res, "{\"error\":\"Repository not found\"}");
            }
        }

        private static void Text(HttpListenerResponse res, string text)
        {
            byte[] b = Encoding.UTF8.GetBytes(text);
            res.ContentType = "application/json";
            res.ContentLength64 = b.Length;
            res.OutputStream.Write(b);
        }

        public void Dispose()
        {
            _listener.Stop();
            _listener.Close();
            try
            {
                _loop.Wait(TimeSpan.FromSeconds(5));
            }
            catch (AggregateException)
            {
            }
        }
    }
}
