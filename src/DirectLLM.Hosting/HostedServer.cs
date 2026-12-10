using DirectLLM.Server;
using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.Hosting;

namespace DirectLLM.Hosting;

/// <summary>Starting and stopping the app's HTTP server (view models see this; tests fake it).</summary>
public interface IServerControl
{
    bool IsRunning { get; }
    int Port { get; }
    string? Endpoint { get; }
    string? Error { get; }
    event Action? Changed;
    Task<bool> StartAsync(int port, string? apiKey, Action<string>? log = null);
    Task StopAsync();
}

/// <summary>The app's HTTP server (docs/research/gui-design.md 6.4): the OpenAI-compatible endpoint over
/// <see cref="EngineHost"/>, sharing its queue with the chat window, bound to 127.0.0.1. It listens before any model
/// is loaded; the first request that needs the model loads it. Start and stop do not touch the engine.</summary>
public sealed class HostedServer(EngineHost host) : IServerControl, IAsyncDisposable
{
    private readonly SemaphoreSlim _gate = new(1, 1);
    private DirectLlmServer? _server;
    private WebApplication? _app;

    /// <summary>The loopback address; the server is never bound to the LAN.</summary>
    public const string Address = "127.0.0.1";

    public bool IsRunning => _app is not null;

    public int Port { get; private set; }

    /// <summary>"http://127.0.0.1:8080/v1" while running.</summary>
    public string? Endpoint => IsRunning ? EndpointFor(Port) : null;

    public static string EndpointFor(int port) => $"http://{Address}:{port}/v1";

    /// <summary>Why the last start failed ("port 8080 is in use"), or null.</summary>
    public string? Error { get; private set; }

    /// <summary>Raised when the server starts, stops or fails to start.</summary>
    public event Action? Changed;

    /// <summary>Starts listening on <paramref name="port"/> with <paramref name="apiKey"/> (null: none); restarts
    /// when already running. Returns false (and sets <see cref="Error"/>) when the port cannot be bound.</summary>
    public async Task<bool> StartAsync(int port, string? apiKey, Action<string>? log = null)
    {
        await _gate.WaitAsync().ConfigureAwait(false);
        try
        {
            await StopCoreAsync().ConfigureAwait(false);
            var server = new DirectLlmServer(host, host.Queue, new DirectLlmServerOptions
            {
                Host = Address, Port = port, ApiKey = string.IsNullOrEmpty(apiKey) ? null : apiKey, Log = log,
            });
            WebApplication app = server.Build();
            try
            {
                await app.StartAsync().ConfigureAwait(false);
            }
            catch (Exception e) when (e is IOException or System.Net.Sockets.SocketException or InvalidOperationException)
            {
                await app.DisposeAsync().ConfigureAwait(false);
                await server.DisposeAsync().ConfigureAwait(false);
                Error = e is IOException { InnerException: System.Net.Sockets.SocketException } or System.Net.Sockets.SocketException ||
                        e.Message.Contains("address already in use", StringComparison.OrdinalIgnoreCase)
                    ? $"Port {port} is in use. Choose another in Settings."
                    : $"The server could not start: {e.Message}";
                return false;
            }
            _server = server;
            _app = app;
            Port = port;
            Error = null;
            log?.Invoke($"Serving on {EndpointFor(port)}");
            return true;
        }
        finally
        {
            _gate.Release();
            Changed?.Invoke();
        }
    }

    public async Task StopAsync()
    {
        await _gate.WaitAsync().ConfigureAwait(false);
        try
        {
            await StopCoreAsync().ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
            Changed?.Invoke();
        }
    }

    private async Task StopCoreAsync()
    {
        if (_app is { } app)
        {
            _app = null;
            // Stopping cancels the server's running and queued generations (ApplicationStopping), then waits for
            // the requests to end.
            await app.StopAsync(TimeSpan.FromSeconds(5)).ConfigureAwait(false);
            await app.DisposeAsync().ConfigureAwait(false);
            await _server!.DisposeAsync().ConfigureAwait(false);
            _server = null;
        }
    }

    public async ValueTask DisposeAsync()
    {
        await StopAsync().ConfigureAwait(false);
        _gate.Dispose();
    }
}
