using System.Net;
using System.Text.Json.Nodes;
using DirectLLM.Server.Tests.Fakes;
using static DirectLLM.Server.Tests.ApiTestSupport;
using static DirectLLM.Server.Tests.ServerTests;

namespace DirectLLM.Server.Tests;

/// <summary>The one worker and its queue seen through HTTP: a client that goes away, queued requests (keep-alives,
/// their slots, 503 when full) and shutdown. A scripted reply holds at a gate, so a request is "still running" for as
/// long as the test needs, without a clock; the time limits only guard against hangs.</summary>
public class QueueServerTests
{
    private static Dictionary<string, object?> Long => Chat("Write a very long story about a dragon.", think: true, maxTokens: 1500, stream: true);

    private static CancellationTokenSource Guard() => new(TimeSpan.FromSeconds(60));

    /// <summary>Waits for a state of /health that the server reaches by itself (a guard against a hang only).</summary>
    private static async Task Until(HttpClient client, Func<JsonNode, bool> condition, CancellationToken ct)
    {
        while (!condition(await Health(client)))
        {
            await Task.Delay(1, ct);
        }
    }

    [Fact]
    public async Task ClientDisconnectCancelsGeneration()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        using CancellationTokenSource guard = Guard();
        fx.Generator.Reply = _ => "<think>\nOnce upon a time there was a dragon.\n</think>\n\nThe dragon slept.";
        fx.Generator.HoldAfter = 8;
        using var client = new CancellationTokenSource();
        var (res, reader) = await StartStream(fx.Client, "/v1/chat/completions", Long, client.Token);
        await fx.Generator.Holding.Task.WaitAsync(guard.Token);
        Assert.StartsWith("data: ", await NextLine(reader, l => l.StartsWith("data: "), guard.Token));
        Assert.True((bool)(await Health(fx.Client))["busy"]!);
        client.Cancel();
        res.Dispose();

        // The generation is cancelled where it held, and the request's end is logged once, as a cancellation.
        await fx.Generator.Cancelled.Task.WaitAsync(guard.Token);
        await fx.LogLine(l => l.StartsWith("/v1/chat/completions:")).WaitAsync(guard.Token);
        Assert.Contains(fx.Log, l => l.Contains("cancelled by the client"));
        Assert.DoesNotContain(fx.Log, l => l.Contains("/v1/chat/completions: prompt"));
        // And the session still works.
        fx.Generator.HoldAfter = null;
        JsonNode r = await PostOk(fx.Client, "/v1/chat/completions", Chat("Say OK.", think: false));
        Assert.Equal("The dragon slept.", (string?)r["choices"]![0]!["message"]!["content"]);
        Assert.False((bool)(await Health(fx.Client))["busy"]!);
    }

    [Fact]
    public async Task QueuedStreamGetsKeepAlivesAndCancellingItReleasesTheSlot()
    {
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions
        {
            MaxQueue = 1, KeepAliveInterval = TimeSpan.FromMilliseconds(5),
        });
        using CancellationTokenSource guard = Guard();
        fx.Generator.HoldAfter = 2;
        var (resA, readerA) = await StartStream(fx.Client, "/v1/chat/completions", Long, guard.Token);
        await fx.Generator.Holding.Task.WaitAsync(guard.Token);

        // B waits in the queue: its headers arrive once it is queued, then keep-alive comments.
        using var queued = CancellationTokenSource.CreateLinkedTokenSource(guard.Token);
        var (resB, readerB) = await StartStream(fx.Client, "/v1/chat/completions", Chat("Say hi.", think: false, stream: true), queued.Token);
        JsonNode health = await Health(fx.Client);
        Assert.Equal(1, (int)health["queued"]!);
        Assert.True((bool)health["busy"]!);
        Assert.Equal(": keep-alive", await NextLine(readerB, l => l.Length > 0, guard.Token));
        // The queue is full: C is turned away before its body is read.
        using (HttpResponseMessage full = await fx.Client.PostAsync("/v1/chat/completions", Json(Chat("x", false))))
        {
            JsonNode error = await AssertError(full, HttpStatusCode.ServiceUnavailable, code: "queue_full");
            Assert.Equal("server_busy", (string?)error["type"]);
            Assert.Equal("5", full.Headers.RetryAfter?.ToString());
        }

        // B gives up while A still runs: its slot is free again (its end is logged after the slot is released).
        queued.Cancel();
        resB.Dispose();
        await fx.LogLine(l => l.Contains("cancelled by the client")).WaitAsync(guard.Token);
        health = await Health(fx.Client);
        Assert.Equal(0, (int)health["queued"]!);
        Assert.True((bool)health["busy"]!);
        var (resC, readerC) = await StartStream(fx.Client, "/v1/chat/completions", Chat("Say hi.", think: false, stream: true), guard.Token);

        // A finishes; then C runs.
        fx.Generator.Release.SetResult();
        Assert.Equal("data: [DONE]", await NextLine(readerA, l => l == "data: [DONE]", guard.Token));
        Assert.Equal("data: [DONE]", await NextLine(readerC, l => l == "data: [DONE]", guard.Token));
        resA.Dispose();
        resC.Dispose();
        Assert.Equal(2, fx.Generator.Calls.Count);
    }

    [Fact]
    public async Task ZeroQueueAcceptsARequestOnlyWhenIdle()
    {
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { MaxQueue = 0 });
        using CancellationTokenSource guard = Guard();
        fx.Generator.HoldAfter = 1;
        Task<JsonNode> first = PostOk(fx.Client, "/v1/chat/completions", Chat("hi", think: false));
        await fx.Generator.Holding.Task.WaitAsync(guard.Token);
        JsonNode busy = await AssertError(await fx.Client.PostAsync("/v1/chat/completions", Json(Chat("hi", think: false))),
            HttpStatusCode.ServiceUnavailable, code: "queue_full");
        Assert.Contains("--max-queue is 0", (string?)busy["message"]);
        fx.Generator.Release.SetResult();
        await first.WaitAsync(guard.Token);
        // The slot is free as soon as the reply is out.
        await PostOk(fx.Client, "/v1/chat/completions", Chat("hi", think: false));
    }

    [Fact]
    public async Task ShutdownEndsRunningAndQueuedJobs()
    {
        FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { MaxQueue = 4 });
        await using (fx)
        {
            using CancellationTokenSource guard = Guard();
            fx.Generator.HoldAfter = 2;
            var (resA, readerA) = await StartStream(fx.Client, "/v1/chat/completions", Long, guard.Token);
            await fx.Generator.Holding.Task.WaitAsync(guard.Token);
            var (resB, readerB) = await StartStream(fx.Client, "/v1/chat/completions", Chat("Say hi.", think: false, stream: true), guard.Token);
            Task<HttpResponseMessage> queuedPlain = fx.Client.PostAsync("/v1/chat/completions", Json(Chat("Say hi.", think: false)), guard.Token);
            await Until(fx.Client, h => (int)h["queued"]! == 2, guard.Token);

            Task stop = fx.App.StopAsync(guard.Token);

            // The running stream ends with an error event instead of generating 1500 tokens, and so does the queued
            // one; the queued plain request gets a 503.
            Assert.Contains("shutting down", await NextLine(readerA, l => l.Contains("\"error\""), guard.Token));
            Assert.Contains("shutting down", await NextLine(readerB, l => l.Contains("\"error\""), guard.Token));
            using HttpResponseMessage plain = await queuedPlain;
            await AssertError(plain, HttpStatusCode.ServiceUnavailable, code: "shutting_down");
            await fx.Generator.Cancelled.Task.WaitAsync(guard.Token);
            await stop;
            resA.Dispose();
            resB.Dispose();
            Assert.Single(fx.Generator.Calls);
        }
    }
}
