using DirectLLM.Hosting;

namespace DirectLLM.App.Services;

/// <summary>Unloads the model after N idle minutes (docs/design-app.md 6.2, off by default): idle means loaded,
/// with no job running or waiting in the queue (HTTP requests, chat turns, loads). The app calls <see cref="Check"/>
/// from a timer that runs in the tray too; tests call it with a manual clock.</summary>
internal sealed class IdleUnloader(IEngineHost host, Func<int> minutes, IClock clock)
{
    private DateTimeOffset _lastBusy = clock.Now;
    private Task _unloading = Task.CompletedTask;

    /// <summary>Notes activity, and unloads when the model has been idle for the setting's minutes. Returns whether it
    /// started an unload.</summary>
    public bool Check()
    {
        DateTimeOffset now = clock.Now;
        bool busy = host.Pending > 0 || host.State is HostState.Generating or HostState.Loading or HostState.Calibrating;
        if (busy || host.State != HostState.Ready)
        {
            _lastBusy = now;
            return false;
        }
        int limit = minutes();
        if (limit <= 0 || now - _lastBusy < TimeSpan.FromMinutes(limit) || !_unloading.IsCompleted)
        {
            return false;
        }
        _lastBusy = now;
        _unloading = host.UnloadAsync();
        _unloading.Forget("unloading the idle model");
        return true;
    }
}
