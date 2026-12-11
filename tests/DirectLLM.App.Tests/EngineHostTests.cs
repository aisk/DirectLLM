using System.Net.Http.Json;
using System.Text.Json.Nodes;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Server;
using DirectLLM.Tokenizer;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;

namespace DirectLLM.App.Tests;

/// <summary>The host's state machine with a fake loader (no model), and one test with Qwen3-0.6B where a chat turn
/// and an HTTP request share the queue and one load.</summary>
public class EngineHostTests
{
    private static EngineHostOptions Fake(Func<string, Engine> load, Action? calibrate = null) => new()
    {
        Load = (path, _, _) => load(path),
        Calibrate = (_, _, _) =>
        {
            calibrate?.Invoke();
            return false;
        },
    };

    [Fact]
    public async Task NoModelRefusesWithNoModel()
    {
        await using var host = new EngineHost(Fake(_ => throw new InvalidOperationException("must not load")));
        Assert.Equal(HostState.NoModel, host.State);
        var e = await Assert.ThrowsAsync<ModelUnavailableException>(() => host.LoadAsync());
        Assert.Equal("no_model", e.Code);
        await Assert.ThrowsAsync<ModelUnavailableException>(async () =>
        {
            await foreach (ChatEvent _ in host.ChatAsync(new ChatTurnRequest([new ChatMessage("user", "hi")])))
            {
            }
        });
    }

    [Fact]
    public async Task UseLoadsNothing()
    {
        int loads = 0;
        await using var host = new EngineHost(Fake(_ =>
        {
            loads++;
            throw new InvalidOperationException("must not load");
        }));
        int changes = 0;
        host.Changed += () => changes++;
        await host.UseAsync(@"C:\models\a.gguf");
        Assert.Equal(HostState.Unloaded, host.State);
        Assert.Equal(@"C:\models\a.gguf", host.ModelPath);
        Assert.Equal("a", ((IEngineSource)host).ModelId);
        Assert.Equal(EngineState.Unloaded, ((IEngineSource)host).State);
        Assert.Equal(0, loads);
        Assert.True(changes > 0);
    }

    [Fact]
    public async Task FailedLoadIsReportedAndRetried()
    {
        int loads = 0;
        var states = new List<HostState>();
        EngineHost? h = null;
        await using var host = h = new EngineHost(Fake(_ =>
        {
            loads++;
            states.Add(h!.State);
            throw new IOException("the disk is on fire");
        }, calibrate: () => states.Add(h!.State)));
        await host.UseAsync(@"C:\models\a.gguf");
        var e = await Assert.ThrowsAsync<ModelUnavailableException>(() => host.LoadAsync());
        Assert.Equal("model_load_failed", e.Code);
        Assert.Equal(HostState.Failed, host.State);
        Assert.Contains("the disk is on fire", host.LoadError);
        Assert.Equal([HostState.Calibrating, HostState.Loading], states);

        await Assert.ThrowsAsync<ModelUnavailableException>(() => host.LoadAsync());
        Assert.Equal(2, loads);

        // Another model in use clears the failure.
        await host.UseAsync(@"C:\models\b.gguf");
        Assert.Equal(HostState.Unloaded, host.State);
        Assert.Null(host.LoadError);
    }

    [Fact]
    public async Task ACancelledTurnDoesNotCancelTheLoad()
    {
        var release = new TaskCompletionSource();
        int loads = 0;
        await using var host = new EngineHost(Fake(_ =>
        {
            loads++;
            release.Task.Wait();
            throw new IOException("done waiting");
        }));
        // The host's disposal waits for the load, so a failed assertion must still release the loader, or the test
        // would hang in DisposeAsync instead of failing.
        try
        {
            await host.UseAsync(@"C:\models\a.gguf");
            using var cts = new CancellationTokenSource();
            var events = new List<ChatEvent>();
            Task turn = Task.Run(async () =>
            {
                await foreach (ChatEvent e in host.ChatAsync(new ChatTurnRequest([new ChatMessage("user", "hi")]), cts.Token))
                {
                    events.Add(e);
                }
            });
            while (host.State != HostState.Loading)
            {
                await Task.Delay(10);
            }
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn);
            Assert.IsType<ChatEvent.Loading>(events.Single());
            Assert.Equal(HostState.Loading, host.State); // still loading
            // GetAsync joins the running load before it returns (LoadAsync would do so later, from the queue's job,
            // and a fixed delay before releasing the loader did not always let that job get there first).
            Task second = host.GetAsync(CancellationToken.None).AsTask();
            Assert.False(second.IsCompleted);
            release.SetResult();
            await Assert.ThrowsAsync<ModelUnavailableException>(() => second);
            Assert.Equal(1, loads); // the second caller waited for the first load
        }
        finally
        {
            release.TrySetResult();
        }
    }

    /// <summary>Qwen3-0.6B (JSON calls) and Qwen3.5-0.8B (XML calls) with the built-in tools behind the host: the model
    /// calls the calculator, the result goes back, and it answers with it.</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData("qwen3")]
    [InlineData("qwen3.5")]
    public async Task ASmallModelUsesTheCalculator(string model)
    {
        string path = TestModels.Require(model == "qwen3" ? TestModels.Qwen3_06B : TestModels.Qwen35_08B);
        await using var host = new EngineHost(new EngineHostOptions
        {
            Engine = new EngineOptions { Context = 4096, Device = GpuGate.Available ? ComputeDevice.Gpu : ComputeDevice.Cpu },
            Calibrate = (_, _, _) => false,
        });
        await host.UseAsync(path);
        var question = new[] { new ChatMessage("user", "What is 123456 * 789? Use the calculate tool.") };
        var events = new List<ChatEvent>();
        await foreach (ChatEvent e in host.ChatAsync(new ChatTurnRequest(question, ReasoningEffort.Off, new SamplingOverrides { Temperature = 0 },
                           Hosting.Chat.Tools.BuiltInTools.Create(webFetch: false))))
        {
            events.Add(e);
        }
        Hosting.Chat.Tools.ToolRun run = events.OfType<ChatEvent.Tool>().Select(t => t.Run).Last(r => r.Result is not null);
        Assert.Equal("calculate", run.Name);
        Assert.Equal("97406784", run.Result);
        ChatEvent.Finished done = Assert.IsType<ChatEvent.Finished>(events[^1]);
        Assert.Equal(2, done.ToolTurns.Count);
        Assert.Contains("97406784", done.Reply!.Content.Replace(",", ""));
    }

    /// <summary>Qwen3-0.6B behind the host: nothing loads until the first use, a chat turn and an HTTP request on the
    /// shared queue run on one load, and changing the model in use unloads it.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public async Task ChatTurnAndHttpRequestShareOneLoad()
    {
        string path = TestModels.Require(TestModels.Qwen3_06B);
        await using var host = new EngineHost(new EngineHostOptions
        {
            Engine = new EngineOptions { Context = 2048, Device = GpuGate.Available ? ComputeDevice.Gpu : ComputeDevice.Cpu },
            Calibrate = (_, _, _) => false,
        });
        await host.UseAsync(path);
        var server = new DirectLlmServer(host, host.Queue, new DirectLlmServerOptions { Log = null });
        WebApplication app = server.Build(b => b.WebHost.UseTestServer());
        await app.StartAsync();
        try
        {
            HttpClient client = app.GetTestClient();
            Assert.Equal("unloaded", (string?)JsonNode.Parse(await client.GetStringAsync("/health"))!["status"]);
            Assert.Equal(0, host.Loads);

            var question = new[] { new ChatMessage("user", "What is the capital of France? One word.") };
            Task<HttpResponseMessage> http = client.PostAsJsonAsync("/v1/chat/completions", new
            {
                messages = new[] { new { role = "user", content = "What is the capital of France? One word." } },
                max_tokens = 10, temperature = 0, enable_thinking = false,
            });
            var events = new List<ChatEvent>();
            await foreach (ChatEvent e in host.ChatAsync(new ChatTurnRequest(question, ReasoningEffort.Off, new SamplingOverrides { Temperature = 0 })))
            {
                events.Add(e);
            }
            HttpResponseMessage res = await http;
            Assert.True(res.IsSuccessStatusCode);
            JsonNode body = JsonNode.Parse(await res.Content.ReadAsStringAsync())!;
            Assert.Contains("Paris", (string?)body["choices"]![0]!["message"]!["content"]);

            string answer = string.Concat(events.OfType<ChatEvent.Piece>().Where(p => !p.IsReasoning).Select(p => p.Text));
            Assert.Contains("Paris", answer);
            Assert.IsType<ChatEvent.Started>(events.First(e => e is not ChatEvent.Waiting and not ChatEvent.Loading));
            ChatEvent.Finished done = Assert.IsType<ChatEvent.Finished>(events[^1]);
            Assert.False(done.Stopped);
            Assert.True(done.Stats.GeneratedTokens > 0);
            Assert.Equal(1, host.Loads);
            Assert.Equal(HostState.Ready, host.State);
            Assert.NotNull(host.Loaded);

            await host.UseAsync(null);
            Assert.Equal(HostState.NoModel, host.State);
            Assert.Null(host.Current);
        }
        finally
        {
            await app.DisposeAsync();
            await server.DisposeAsync();
        }
    }
}
