using System.Runtime.InteropServices;

namespace DirectLLM.Cli.Commands;

/// <summary>How <c>dllm serve</c> ends. The first Ctrl+C asks it to (<see cref="Stop"/>), and it then saves its
/// conversations to the disk prefix cache for up to a minute; the second cuts that short, and the third ends the process.
/// When the console window closes or Windows shuts down, which leave about 5 s, all of it happens in
/// <see cref="ClosingGrace"/>.</summary>
internal sealed class StopSignals : IDisposable
{
    /// <summary>The time to save in when Windows ends the process, and then for the rest of the shutdown.</summary>
    private static readonly TimeSpan ClosingGrace = TimeSpan.FromSeconds(3), ClosingRest = TimeSpan.FromSeconds(1);

    private readonly CancellationTokenSource _stop;
    private readonly Action _cutSaveShort;
    private readonly ManualResetEventSlim _ended = new();
    private readonly List<PosixSignalRegistration> _registrations = new();
    private int _interrupts;

    public StopSignals(CancellationToken ct, Action cutSaveShort)
    {
        _stop = CancellationTokenSource.CreateLinkedTokenSource(ct);
        _cutSaveShort = cutSaveShort;
    }

    /// <summary>Cancelled when the command should end.</summary>
    public CancellationToken Stop => _stop.Token;

    public StopSignals Listen()
    {
        _registrations.Add(PosixSignalRegistration.Create(PosixSignal.SIGINT, c => c.Cancel = Interrupt()));
        _registrations.Add(PosixSignalRegistration.Create(PosixSignal.SIGHUP, _ => Close(ClosingGrace)));
        _registrations.Add(PosixSignalRegistration.Create(PosixSignal.SIGTERM, _ => Close(ClosingGrace)));
        return this;
    }

    // CancelAsync: what waits for the token must not go on, and save for a minute, on the thread of the signal.

    /// <summary>Ctrl+C. False: the process ends now.</summary>
    internal bool Interrupt()
    {
        switch (Interlocked.Increment(ref _interrupts))
        {
            case 1:
                _ = _stop.CancelAsync();
                return true;
            case 2:
                _ = _stop.CancelAsync();
                _cutSaveShort();
                return true;
            default:
                return false;
        }
    }

    /// <summary>Windows ends the process when this returns.</summary>
    internal void Close(TimeSpan grace)
    {
        _ = _stop.CancelAsync();
        if (!_ended.Wait(grace))
        {
            _cutSaveShort();
            _ended.Wait(ClosingRest);
        }
    }

    /// <summary>The command has ended, its engine released.</summary>
    public void Dispose()
    {
        _ended.Set();
        _registrations.ForEach(r => r.Dispose());
    }
}
