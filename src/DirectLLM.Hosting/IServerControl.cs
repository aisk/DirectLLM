namespace DirectLLM.Hosting;

/// <summary>Starting and stopping the app's HTTP server (view models see this; tests fake it). The server itself,
/// <c>HostedServer</c>, lives in <c>DirectLLM.Server</c>.</summary>
public interface IServerControl
{
    /// <summary>The loopback address; the server is never bound to the LAN.</summary>
    public const string Address = "127.0.0.1";

    /// <summary>"http://127.0.0.1:8080/v1" for port 8080.</summary>
    public static string EndpointFor(int port) => $"http://{Address}:{port}/v1";

    bool IsRunning { get; }
    /// <summary>The port bound while running: the system's choice when started on port 0.</summary>
    int Port { get; }

    /// <summary>The endpoint on the bound port while running, else null.</summary>
    string? Endpoint { get; }
    string? Error { get; }
    event Action? Changed;
    Task<bool> StartAsync(int port, string? apiKey, Action<string>? log = null);
    Task StopAsync();
}
