using DirectLLM.Hosting;
using DirectLLM.Runtime;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;

namespace DirectLLM.Server.Tests.Fakes;

/// <summary>An in-memory server over a <see cref="TinyModel"/> engine whose replies come from a
/// <see cref="ScriptedGenerator"/>, and its log. Each test starts its own; the engine is shared.</summary>
internal sealed class FakeServer : IAsyncDisposable
{
    private readonly Lock _lock = new();
    private readonly List<string> _log = [];
    private readonly List<(Func<string, bool> Match, TaskCompletionSource<string> Done)> _waiters = [];
    private bool _disposed;

    public required DirectLlmServer Server { get; init; }
    public required WebApplication App { get; init; }
    public required HttpClient Client { get; init; }
    public required ScriptedGenerator Generator { get; init; }

    /// <summary>The server's log lines so far.</summary>
    public IReadOnlyList<string> Log
    {
        get
        {
            lock (_lock)
            {
                return [.. _log];
            }
        }
    }

    /// <summary>A server over <paramref name="engine"/> (default <see cref="TinyModel.Qwen3"/>), alias "tiny" unless
    /// <paramref name="options"/> says otherwise. The options' log is replaced by the fake's.</summary>
    public static Task<FakeServer> StartAsync(DirectLlmServerOptions? options = null, Engine? engine = null)
    {
        engine ??= TinyModel.Qwen3;
        return StartAsync(o => new DirectLlmServer(engine, o), engine, options ?? new DirectLlmServerOptions { ModelAlias = "tiny" });
    }

    /// <summary>A server over <paramref name="host"/> and its queue (both stay the caller's), as <c>dllm serve</c> and the
    /// app run it; replies are scripted with the tiny Qwen3 tokenizer.</summary>
    public static Task<FakeServer> StartAsync(EngineHost host, DirectLlmServerOptions? options = null) =>
        StartAsync(o => new DirectLlmServer(host, host.Queue, o), TinyModel.Qwen3, options ?? new DirectLlmServerOptions());

    private static async Task<FakeServer> StartAsync(Func<DirectLlmServerOptions, DirectLlmServer> create, Engine engine,
        DirectLlmServerOptions options)
    {
        FakeServer? fake = null;
        DirectLlmServer server = create(options with { Log = line => fake?.Add(line) });
        var generator = new ScriptedGenerator(engine.Tokenizer);
        server.Generator = _ => generator;
        WebApplication app = server.Build(b => b.WebHost.UseTestServer());
        await app.StartAsync();
        fake = new FakeServer { Server = server, App = app, Client = app.GetTestClient(), Generator = generator };
        return fake;
    }

    private void Add(string line)
    {
        lock (_lock)
        {
            _log.Add(line);
            foreach (var w in _waiters.Where(w => w.Match(line)).ToList())
            {
                w.Done.TrySetResult(line);
                _waiters.Remove(w);
            }
        }
    }

    /// <summary>Completes with the first log line (logged already or later) that matches.</summary>
    public Task<string> LogLine(Func<string, bool> match)
    {
        lock (_lock)
        {
            if (_log.FirstOrDefault(match) is string line)
            {
                return Task.FromResult(line);
            }
            var done = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            _waiters.Add((match, done));
            return done.Task;
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        Generator.Release.TrySetResult();
        await App.DisposeAsync();
        await Server.DisposeAsync();
    }
}
