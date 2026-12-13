using System.Collections.Concurrent;
using System.Net;
using System.Text;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using static DirectLLM.Server.Tests.ApiTestSupport;
using static DirectLLM.Server.Tests.ServerTests;

namespace DirectLLM.Server.Tests;

/// <summary>The request observer's contract (docs/design-app.md 6.7): exactly one <c>Finished</c> per <c>Started</c>
/// on every path (success, a 400, a full queue, a client that goes away, a failed load, a server stop), the error
/// code of a failure, the statistics of a reply, and no events for the polled endpoints.</summary>
public class RequestObserverTests
{
    private sealed class Recorder : IRequestObserver
    {
        public ConcurrentQueue<RequestStart> Starts { get; } = new();
        public ConcurrentQueue<RequestRecord> Records { get; } = new();
        public ConcurrentQueue<(long Id, RequestPhase Phase, int Prompt, int Output)> Progress { get; } = new();
        private readonly ConcurrentDictionary<long, int> _finishes = new();
        private readonly SemaphoreSlim _finished = new(0);

        void IRequestObserver.Started(RequestStart start) => Starts.Enqueue(start);

        void IRequestObserver.Progress(long id, RequestPhase phase, int promptTokens, int cachedTokens, int outputTokens) =>
            Progress.Enqueue((id, phase, promptTokens, outputTokens));

        void IRequestObserver.Finished(RequestRecord record)
        {
            _finishes.AddOrUpdate(record.Id, 1, (_, n) => n + 1);
            Records.Enqueue(record);
            _finished.Release();
        }

        /// <summary>Waits for <paramref name="count"/> more finished requests.</summary>
        public async Task WaitAsync(int count = 1)
        {
            for (int i = 0; i < count; i++)
            {
                Assert.True(await _finished.WaitAsync(TimeSpan.FromSeconds(30)), "a request did not finish");
            }
        }

        public void AssertBalanced()
        {
            Assert.Equal(Starts.Select(s => s.Id).Order(), Records.Select(r => r.Id).Order());
            Assert.All(_finishes.Values, n => Assert.Equal(1, n));
        }

        public RequestRecord Last => Records.Last();
    }

    private static CancellationTokenSource Guard() => new(TimeSpan.FromSeconds(60));

    [Fact]
    public async Task ASuccessReportsItsStatsAndPhases()
    {
        var rec = new Recorder();
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { ModelAlias = "tiny", Observer = rec });
        fx.Generator.Reply = _ => "Paris is the capital.";
        using var content = Json(Chat("Capital of France?", think: false));
        content.Headers.ContentType!.CharSet = "utf-8";
        using var request = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions") { Content = content };
        request.Headers.UserAgent.ParseAdd("claude-cli/2.1.346");
        using HttpResponseMessage res = await fx.Client.SendAsync(request);
        Assert.Equal(HttpStatusCode.OK, res.StatusCode);
        await rec.WaitAsync();
        RequestStart start = Assert.Single(rec.Starts);
        Assert.Equal("/v1/chat/completions", start.Path);
        Assert.Equal("claude-cli/2.1.346", start.UserAgent);
        RequestRecord r = rec.Last;
        Assert.Equal(200, r.Status);
        Assert.Null(r.ErrorCode);
        Assert.Equal("stop", r.FinishReason);
        Assert.NotNull(r.Stats);
        Assert.True(r.Stats!.PromptTokens > 0);
        Assert.Contains(rec.Progress, p => p.Phase == RequestPhase.Prefill && p.Prompt > 0);
        Assert.Contains(rec.Progress, p => p.Phase == RequestPhase.Decode);
        rec.AssertBalanced();
    }

    [Fact]
    public async Task PolledEndpointsAreNotReported()
    {
        var rec = new Recorder();
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { ModelAlias = "tiny", Observer = rec });
        await fx.Client.GetStringAsync("/health");
        await fx.Client.GetStringAsync("/v1/models");
        await PostOk(fx.Client, "/v1/tokenize", new { content = "hi" });
        await rec.WaitAsync();
        Assert.Equal("/v1/tokenize", Assert.Single(rec.Starts).Path);
    }

    [Fact]
    public async Task ABadRequestAndAnUnknownEndpointReportTheirCodes()
    {
        var rec = new Recorder();
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { ModelAlias = "tiny", Observer = rec });
        using (HttpResponseMessage bad = await fx.Client.PostAsync("/v1/chat/completions",
                   new StringContent("{not json", Encoding.UTF8, "application/json")))
        {
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
        }
        await rec.WaitAsync();
        Assert.Equal(400, rec.Last.Status);
        Assert.Contains("JSON", rec.Last.ErrorMessage);
        using (HttpResponseMessage missing = await fx.Client.GetAsync("/v1/nothing"))
        {
            Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);
        }
        await rec.WaitAsync();
        Assert.Equal(404, rec.Last.Status);
        Assert.Equal("not_found_error", rec.Last.ErrorCode);
        rec.AssertBalanced();
    }

    [Fact]
    public async Task AFullQueueAndAClientThatGoesAwayAreReported()
    {
        var rec = new Recorder();
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions
        {
            ModelAlias = "tiny", Observer = rec, MaxQueue = 0, KeepAliveInterval = TimeSpan.FromMilliseconds(5),
        });
        using CancellationTokenSource guard = Guard();
        fx.Generator.HoldAfter = 2;
        using var running = CancellationTokenSource.CreateLinkedTokenSource(guard.Token);
        var (resA, _) = await StartStream(fx.Client, "/v1/chat/completions",
            Chat("Write a long story.", think: false, maxTokens: 500, stream: true), running.Token);
        await fx.Generator.Holding.Task.WaitAsync(guard.Token);

        (HttpStatusCode status, _) = await Post(fx.Client, "/v1/chat/completions", Chat("x", think: false));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        await rec.WaitAsync();
        Assert.Equal(503, rec.Last.Status);
        Assert.Equal("queue_full", rec.Last.ErrorCode);

        // The running stream's client goes away.
        running.Cancel();
        resA.Dispose();
        await rec.WaitAsync();
        Assert.Equal(499, rec.Last.Status);
        Assert.Equal("client_closed", rec.Last.ErrorCode);
        rec.AssertBalanced();
    }

    [Fact]
    public async Task AFailedLoadIsReportedForPlainAndStreamedRequests()
    {
        var rec = new Recorder();
        var host = new EngineHost(new EngineHostOptions
        {
            Load = (_, _, _) => throw new IOException("the disk is on fire"), Calibrate = (_, _, _) => false,
        });
        await using (host)
        {
            await host.UseAsync(Path.Combine(Path.GetTempPath(), "broken.gguf"));
            await using FakeServer fx = await FakeServer.StartAsync(host, new DirectLlmServerOptions { Observer = rec });
            (HttpStatusCode status, _) = await Post(fx.Client, "/v1/chat/completions", Chat("hi", think: false));
            Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
            await rec.WaitAsync();
            Assert.Equal(503, rec.Last.Status);
            Assert.Equal("model_load_failed", rec.Last.ErrorCode);
            Assert.Contains(rec.Progress, p => p.Phase == RequestPhase.Loading);

            // A stream's headers went out while loading: status 200, and the failure's code.
            await PostSse(fx.Client, "/v1/chat/completions", Chat("hi", think: false, stream: true));
            await rec.WaitAsync();
            Assert.Equal(200, rec.Last.Status);
            Assert.Equal("model_load_failed", rec.Last.ErrorCode);
            rec.AssertBalanced();
        }
    }

    [Fact]
    public async Task StoppingTheServerFinishesTheRunningRequest()
    {
        var rec = new Recorder();
        FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { ModelAlias = "tiny", Observer = rec });
        using CancellationTokenSource guard = Guard();
        fx.Generator.HoldAfter = 2;
        Task<(HttpStatusCode, System.Text.Json.Nodes.JsonNode)> request =
            Post(fx.Client, "/v1/chat/completions", Chat("Write a long story.", think: false, maxTokens: 500));
        await fx.Generator.Holding.Task.WaitAsync(guard.Token);
        using var stopGuard = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        Task stop = fx.App.StopAsync(stopGuard.Token);
        await rec.WaitAsync();
        Assert.Equal(503, rec.Last.Status);
        Assert.Equal("shutting_down", rec.Last.ErrorCode);
        await stop;
        try
        {
            await request;
        }
        catch (Exception)
        {
            // The test client may see the connection end instead of the 503.
        }
        await fx.DisposeAsync();
        rec.AssertBalanced();
    }
}
