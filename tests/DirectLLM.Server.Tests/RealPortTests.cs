using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using DirectLLM.Hosting;
using DirectLLM.Server.Tests.Fakes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>The app's server (<see cref="HostedServer"/>) on real loopback ports through Kestrel: it serves over HTTP
/// on the port it was given, a port in use is reported instead of thrown, a restart moves to the new port with its
/// API key and frees the old one, and stopping frees the port. The model is the tiny one, loaded on demand.</summary>
public class RealPortTests
{
    /// <summary>A loopback port that was free a moment ago.</summary>
    private static int FreePort()
    {
        var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int port = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return port;
    }

    /// <summary>Whether nothing listens on <paramref name="port"/> (it can be bound again).</summary>
    private static bool IsFree(int port)
    {
        try
        {
            var l = new TcpListener(IPAddress.Loopback, port);
            l.Start();
            l.Stop();
            return true;
        }
        catch (SocketException)
        {
            return false;
        }
    }

    private static EngineHost TinyHost() => new(new EngineHostOptions
    {
        Load = (_, _, _) => TinyModel.LoadQwen3(),
        Calibrate = (_, _, _) => false,
    });

    private static HttpClient Client(int port, string? key = null)
    {
        var c = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}"), Timeout = TimeSpan.FromSeconds(60) };
        if (key is not null)
        {
            c.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", key);
        }
        return c;
    }

    [Fact]
    public async Task ServesOverHttpOnItsPortAndRestartsOnAnother()
    {
        await using EngineHost host = TinyHost();
        await host.UseAsync(Path.Combine(Path.GetTempPath(), "tiny.gguf"));
        await using var server = new HostedServer(host);
        var logs = new List<string>();
        int changes = 0;
        server.Changed += () => changes++;

        int port = FreePort();
        Assert.True(await server.StartAsync(port, apiKey: null, logs.Add), server.Error);
        Assert.True(server.IsRunning);
        Assert.Equal(port, server.Port);
        Assert.Equal($"http://127.0.0.1:{port}/v1", server.Endpoint);
        Assert.Null(server.Error);
        Assert.Contains($"Serving on http://127.0.0.1:{port}/v1", logs);
        Assert.False(IsFree(port));

        using (HttpClient client = Client(port))
        {
            Assert.Equal("unloaded", (string?)(await Health(client))["status"]);
            JsonNode tokens = await PostOk(client, "/v1/tokenize", new { content = "hi" });
            Assert.Equal(2, tokens["tokens"]!.AsArray().Count); // byte-level vocabulary
            Assert.Equal("ok", (string?)(await Health(client))["status"]);
            Assert.Equal(1, host.Loads);
        }

        // A restart with an API key on another port: the old port is free, the new one asks for the key.
        int second = FreePort();
        Assert.True(await server.StartAsync(second, "secret"), server.Error);
        Assert.Equal(second, server.Port);
        Assert.True(IsFree(port));
        using (HttpClient anonymous = Client(second))
        {
            using HttpResponseMessage res = await anonymous.PostAsync("/v1/tokenize", Json(new { content = "hi" }));
            Assert.Equal(HttpStatusCode.Unauthorized, res.StatusCode);
        }
        using (HttpClient keyed = Client(second, "secret"))
        {
            await PostOk(keyed, "/v1/tokenize", new { content = "hi" });
        }
        Assert.Equal(1, host.Loads); // the server's restart leaves the engine loaded

        await server.StopAsync();
        Assert.False(server.IsRunning);
        Assert.Null(server.Endpoint);
        Assert.True(IsFree(second));
        Assert.True(changes >= 3);
    }

    [Fact]
    public async Task PortZeroReportsTheBoundPortAndServesOnIt()
    {
        await using EngineHost host = TinyHost();
        await host.UseAsync(Path.Combine(Path.GetTempPath(), "tiny.gguf"));
        await using var server = new HostedServer(host);
        var logs = new List<string>();

        Assert.True(await server.StartAsync(0, apiKey: null, logs.Add), server.Error);
        Assert.NotEqual(0, server.Port);
        Assert.Equal($"http://127.0.0.1:{server.Port}/v1", server.Endpoint);
        Assert.Contains($"Serving on {server.Endpoint}", logs);
        Assert.False(IsFree(server.Port));

        // The reported endpoint serves.
        using (var client = new HttpClient { BaseAddress = new Uri(server.Endpoint + "/"), Timeout = TimeSpan.FromSeconds(60) })
        {
            using HttpResponseMessage res = await client.GetAsync("models");
            res.EnsureSuccessStatusCode();
            JsonNode models = JsonNode.Parse(await res.Content.ReadAsStringAsync())!;
            Assert.Equal("list", (string?)models["object"]);
            JsonNode tokens = await PostOk(client, "tokenize", new { content = "hi" });
            Assert.Equal(2, tokens["tokens"]!.AsArray().Count);
        }

        int bound = server.Port;
        await server.StopAsync();
        Assert.True(IsFree(bound));
    }

    /// <summary><c>dllm serve --port 0</c>'s path: <see cref="DirectLlmServer.RunAsync"/> prints the bound port.</summary>
    [Fact]
    public async Task ServeOnPortZeroPrintsTheBoundEndpoint()
    {
        await using EngineHost host = TinyHost();
        await host.UseAsync(Path.Combine(Path.GetTempPath(), "tiny.gguf"));
        var serving = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        await using var server = new DirectLlmServer(host, host.Queue, new DirectLlmServerOptions
        {
            Host = "127.0.0.1", Port = 0, ModelAlias = "tiny",
            Log = line => { if (line.StartsWith("Serving", StringComparison.Ordinal)) serving.TrySetResult(line); },
        });
        using var cts = new CancellationTokenSource();
        Task run = server.RunAsync(cts.Token);
        try
        {
            string line = await serving.Task.WaitAsync(TimeSpan.FromSeconds(30));
            Match m = Regex.Match(line, @"^Serving tiny on http://127\.0\.0\.1:(\d+) ");
            Assert.True(m.Success, line);
            int port = int.Parse(m.Groups[1].Value);
            Assert.NotEqual(0, port);
            using HttpClient client = Client(port);
            Assert.Equal("unloaded", (string?)(await Health(client))["status"]);
        }
        finally
        {
            await cts.CancelAsync();
            await run;
        }
    }

    [Fact]
    public async Task APortInUseIsReported()
    {
        var squatter = new TcpListener(IPAddress.Loopback, 0);
        squatter.Start();
        try
        {
            int port = ((IPEndPoint)squatter.LocalEndpoint).Port;
            await using EngineHost host = TinyHost();
            await using var server = new HostedServer(host);
            Assert.False(await server.StartAsync(port, apiKey: null));
            Assert.False(server.IsRunning);
            Assert.Null(server.Endpoint);
            Assert.Equal($"Port {port} is in use. Choose another in Settings.", server.Error);

            // Another port works and clears the error.
            int free = FreePort();
            Assert.True(await server.StartAsync(free, apiKey: null), server.Error);
            Assert.Null(server.Error);
            using HttpClient client = Client(free);
            Assert.Equal("no_model", (string?)(await Health(client))["status"]);
        }
        finally
        {
            squatter.Stop();
        }
    }
}
