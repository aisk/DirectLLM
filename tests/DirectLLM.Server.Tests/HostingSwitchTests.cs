using System.Collections.Concurrent;
using System.Text.Json.Nodes;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Server.Tests.Fakes;
using DirectLLM.Tokenizer;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>Changing the model in use (<see cref="EngineHost.UseAsync"/>) while the server is busy: a running
/// generation keeps the old model to its end, a queued request runs on the new one, and the old engine is released
/// once nothing uses it; a request waiting on a load of the old model is served by the new one. Two tiny models stand
/// in for the files, replies are scripted.</summary>
public class HostingSwitchTests
{
    private static readonly string ModelA = Path.Combine(Path.GetTempPath(), "model-a.gguf");
    private static readonly string ModelB = Path.Combine(Path.GetTempPath(), "model-b.gguf");

    private static readonly object Chat = new
    {
        messages = new[] { new { role = "user", content = "hi" } },
        max_tokens = 32, temperature = 0, enable_thinking = false,
    };

    private sealed class Setup : IAsyncDisposable
    {
        public required EngineHost Host { get; init; }
        public required DirectLlmServer Server { get; init; }
        public required WebApplication App { get; init; }
        public required ScriptedGenerator Generator { get; init; }
        public ConcurrentQueue<LoadedModel> Served { get; } = new();
        public ConcurrentDictionary<string, int> Loads { get; } = new();
        public ConcurrentQueue<Engine> Engines { get; } = new();
        public HttpClient Client => App.GetTestClient();

        public async ValueTask DisposeAsync()
        {
            Generator.Release.TrySetResult();
            await App.DisposeAsync();
            await Server.DisposeAsync();
            await Host.DisposeAsync();
        }
    }

    /// <summary>A host over model A (the tiny Qwen3) and model B (the tiny Qwen3 with Qwen3.5's template), loaded
    /// after <paramref name="gate"/> (null: at once), behind a server whose generator records the model of each
    /// request.</summary>
    private static async Task<Setup> Start(Func<string, Task>? gate = null)
    {
        Setup? setup = null;
        var host = new EngineHost(new EngineHostOptions
        {
            Load = (path, _, ct) =>
            {
                gate?.Invoke(path).Wait(ct);
                setup!.Loads.AddOrUpdate(path, 1, (_, n) => n + 1);
                Engine e = path == ModelA ? TinyModel.LoadQwen3() : TinyModel.LoadQwen35Flavour();
                setup.Engines.Enqueue(e);
                return e;
            },
            Calibrate = (_, _, _) => false,
        });
        var server = new DirectLlmServer(host, host.Queue, new DirectLlmServerOptions { Log = null });
        var generator = new ScriptedGenerator(TinyModel.Qwen3.Tokenizer);
        WebApplication app = server.Build(b => b.WebHost.UseTestServer());
        setup = new Setup { Host = host, Server = server, App = app, Generator = generator };
        server.Generator = m =>
        {
            setup.Served.Enqueue(m);
            return generator;
        };
        await app.StartAsync();
        await host.UseAsync(ModelA);
        return setup;
    }

    [Fact]
    public async Task ARunningRequestKeepsTheOldModelAndTheNextLoadsTheNew()
    {
        using var guard = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        await using Setup s = await Start();
        s.Generator.Reply = _ => "Hello from the first model.";
        s.Generator.HoldAfter = 3;
        Task<JsonNode> first = PostOk(s.Client, "/v1/chat/completions", Chat);
        await s.Generator.Holding.Task.WaitAsync(guard.Token);
        LoadedModel a = Assert.Single(s.Served);

        // Switch while the first request generates: the change shows at once, the old model is released later.
        Task use = s.Host.UseAsync(ModelB);
        Assert.Equal(ModelB, s.Host.ModelPath);
        JsonNode health = await Health(s.Client);
        Assert.Equal("model-b", (string?)health["model"]);
        Assert.Equal("unloaded", (string?)health["status"]);
        Assert.Null(s.Host.Current);
        Assert.False(use.IsCompleted);
        Assert.False(a.Engine.IsDisposed);

        Task<JsonNode> second = PostOk(s.Client, "/v1/chat/completions", Chat);
        Assert.False(second.IsCompleted);
        s.Generator.Release.SetResult();

        Assert.Equal("Hello from the first model.", (string?)(await first.WaitAsync(guard.Token))["choices"]![0]!["message"]!["content"]);
        await use.WaitAsync(guard.Token);
        Assert.True(a.Engine.IsDisposed);
        await second.WaitAsync(guard.Token);
        Assert.Equal(2, s.Served.Count);
        LoadedModel b = s.Served.Last();
        Assert.NotSame(a, b);
        Assert.Equal(TinyModel.Qwen35Flavour.File.Path, b.Engine.File.Path);
        Assert.False(b.Engine.IsDisposed);
        Assert.Equal(1, s.Loads[ModelA]);
        Assert.Equal(1, s.Loads[ModelB]);
        health = await Health(s.Client);
        Assert.Equal("ok", (string?)health["status"]);
        Assert.Equal("model-b", (string?)health["model"]);
        Assert.Equal(HostState.Ready, s.Host.State);
    }

    /// <summary>A request waiting on the load of model A when B is chosen: A's load ends, its engine is released
    /// unused, and the request runs on B.</summary>
    [Fact]
    public async Task ARequestWaitingOnTheOldLoadIsServedByTheNew()
    {
        using var guard = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        var loadingA = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseA = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        await using Setup s = await Start(path =>
        {
            if (path != ModelA)
            {
                return Task.CompletedTask;
            }
            loadingA.TrySetResult();
            return releaseA.Task;
        });
        s.Generator.Reply = _ => "Hello.";
        Task<JsonNode> request = PostOk(s.Client, "/v1/chat/completions", Chat);
        await loadingA.Task.WaitAsync(guard.Token);
        Assert.Equal(HostState.Loading, s.Host.State);

        Task use = s.Host.UseAsync(ModelB);
        Assert.Equal(HostState.Unloaded, s.Host.State); // B is in use and not loading yet
        releaseA.SetResult();

        Assert.Equal("Hello.", (string?)(await request.WaitAsync(guard.Token))["choices"]![0]!["message"]!["content"]);
        await use.WaitAsync(guard.Token);
        LoadedModel served = Assert.Single(s.Served);
        Assert.Equal(TinyModel.Qwen35Flavour.File.Path, served.Engine.File.Path);
        Engine a = s.Engines.First(e => e.File.Path == TinyModel.Qwen3.File.Path);
        Assert.True(a.IsDisposed);
        Assert.Equal(1, s.Loads[ModelA]);
        Assert.Equal(1, s.Loads[ModelB]);
        Assert.Equal(HostState.Ready, s.Host.State);
    }

    /// <summary>A chat turn of the app and an HTTP request in the same queue across a switch: the turn that started
    /// on A finishes on A, the request queued behind it runs on B.</summary>
    [Fact]
    public async Task AChatTurnAndAQueuedRequestSplitAcrossTheSwitch()
    {
        using var guard = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        await using Setup s = await Start();
        await s.Host.LoadAsync().WaitAsync(guard.Token);
        LoadedModel a = s.Host.Current!;
        s.Generator.HoldAfter = 2;
        s.Generator.Reply = _ => "From A.";
        // A server request holds the queue on A; the app's turn waits behind it (it runs the model itself, and is
        // stopped at its first piece: the random weights would write to the end of the context).
        Task<JsonNode> held = PostOk(s.Client, "/v1/chat/completions", Chat);
        await s.Generator.Holding.Task.WaitAsync(guard.Token);
        var turnEvents = new List<ChatEvent>();
        using var stop = new CancellationTokenSource();
        Task turn = Task.Run(async () =>
        {
            try
            {
                await foreach (ChatEvent e in s.Host.ChatAsync(new ChatTurnRequest([new ChatMessage("user", "hi")],
                                   ReasoningEffort.Off, new SamplingOverrides { Temperature = 0 }), stop.Token))
                {
                    turnEvents.Add(e);
                    if (e is ChatEvent.Piece)
                    {
                        stop.Cancel();
                    }
                }
            }
            catch (OperationCanceledException)
            {
            }
        });
        while (s.Host.Pending < 2)
        {
            await Task.Delay(5, guard.Token);
        }
        Task use = s.Host.UseAsync(ModelB);
        s.Generator.Release.SetResult();
        await held.WaitAsync(guard.Token);
        await turn.WaitAsync(guard.Token);
        await use.WaitAsync(guard.Token);
        // The turn was queued before the switch but started after it: it loaded and ran on B.
        Assert.IsType<ChatEvent.Loading>(turnEvents.First(e => e is not ChatEvent.Waiting));
        Assert.Contains(turnEvents, e => e is ChatEvent.Started);
        Assert.True(a.Engine.IsDisposed);
        Assert.Equal(TinyModel.Qwen35Flavour.File.Path, s.Host.Current!.Engine.File.Path);
        Assert.Equal(1, s.Loads[ModelB]);
    }

    /// <summary>An unload says what it saves while it does, and the host can cut it short: the log then names the conversation.
    /// Cut as soon as it says so, it writes nothing.</summary>
    [Fact]
    public async Task AnUnloadSaysWhatItSavesAndCanBeCutShort()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-tests", "host-save-" + Guid.NewGuid().ToString("N")[..8]);
        var log = new ConcurrentQueue<string>();
        try
        {
            await using var host = new EngineHost(new EngineHostOptions
            {
                Load = (_, o, _) => Engine.Load(TinyModel.Qwen3LongContext.File.Path, new EngineOptions
                {
                    Context = TinyModel.Qwen3LongContext.ContextSize, Device = ComputeDevice.Cpu, Log = o.Log, PrefixCacheBytes = 0,
                    PrefixCacheDiskBytes = 64L << 20, PrefixCacheDirectory = dir, Debug = new DebugOptions { PrefixDiskCap = 8L << 20 },
                }),
                Calibrate = (_, _, _) => false,
                Log = log.Enqueue,
            });
            await host.UseAsync(ModelA);
            await host.LoadAsync();
            LoadedModel m = host.Current!;
            DiskPrefixStore disk = m.Engine.DiskStore!;
            Assert.True(disk.WaitReady(TimeSpan.FromSeconds(60)));
            disk.ReadBytesPerSecond = 2e9;
            disk.Options = disk.Options with
            {
                MinDiskTokens = 64, MinDiskGainSeconds = 0, MinDiskRestoreSeconds = 0, FreeSpaceFloor = 0, FreeSpaceShare = 0,
                WaitedWriteSeconds = 60,
            };
            m.Session.Sync(Enumerable.Range(0, 5000).Select(i => 5 + i % 50).ToArray(), out _);
            string? saving = null;
            host.Changed += () =>
            {
                if (saving is null && host.Saving is { } line)
                {
                    saving = line;
                    host.CutSaveShort();
                }
            };
            Assert.Null(host.Saving);
            await host.UnloadAsync();
            Assert.Equal(0, disk.BytesWritten);
            Assert.StartsWith("saving a conversation of 4996 tokens to disk, ", saving);
            Assert.Null(host.Saving);
            Assert.Contains("warning: prefix-cache: a conversation of 4996 tokens was not saved whole (cut short): the next load can restore 0 tokens of it", log);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }
}
