namespace DirectLLM.App.Services;

/// <summary>Starting the app again while it still quits, which may take a minute of saving conversations: the new process asks
/// the old one not to wait (<see cref="OnHurry"/>) and starts once it is gone. One per data folder
/// (<paramref name="key"/>); a process that ends gives up its turn.</summary>
internal sealed class InstanceHandover(string key) : IDisposable
{
    private readonly Mutex _turn = new(false, $@"Local\{key}-turn");
    private readonly EventWaitHandle _hurry = new(false, EventResetMode.AutoReset, $@"Local\{key}-hurry");
    private RegisteredWaitHandle? _listening;
    private bool _held;

    /// <summary>Waits for the process before this one. False when it is still there after <paramref name="timeout"/>. Call it
    /// on a thread that lives as long as the process: the turn is that thread's.</summary>
    public bool Take(TimeSpan timeout)
    {
        bool Wait(TimeSpan t)
        {
            try
            {
                return _turn.WaitOne(t);
            }
            catch (AbandonedMutexException)
            {
                return true; // that process has ended
            }
        }
        _held = Wait(TimeSpan.Zero);
        if (!_held)
        {
            _hurry.Set();
            _held = Wait(timeout);
        }
        _hurry.Reset();
        return _held;
    }

    /// <summary>While this process quits: <paramref name="hurry"/> runs, on any thread, when another one waits for it.</summary>
    public void OnHurry(Action hurry) =>
        _listening ??= ThreadPool.RegisterWaitForSingleObject(_hurry, (_, _) => hurry(), null, Timeout.Infinite, executeOnlyOnce: true);

    public void Dispose()
    {
        _listening?.Unregister(null);
        if (_held)
        {
            _held = false;
            _turn.ReleaseMutex();
        }
        _turn.Dispose();
        _hurry.Dispose();
    }
}
