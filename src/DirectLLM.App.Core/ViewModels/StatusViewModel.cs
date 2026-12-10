using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using DirectLLM.App.Services;
using DirectLLM.Hosting;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.App.ViewModels;

/// <summary>A memory-governor event as the window shows it: a title, one sentence, and whether it is a warning.</summary>
public sealed record MemoryNotice(string Title, string Message, bool Warning);

/// <summary>Words for the memory governor's events (docs/research/gui-design.md 5).</summary>
public static class MemoryEventText
{
    public static string Size(ulong bytes) => bytes >= 1UL << 30
        ? string.Create(CultureInfo.InvariantCulture, $"{bytes / (double)(1UL << 30):F1} GiB")
        : string.Create(CultureInfo.InvariantCulture, $"{bytes >> 20} MiB");

    public static MemoryNotice Format(MemoryEvent e)
    {
        bool vram = e.Tier == MemoryTier.Vram;
        string unit = vram ? "cache pages" : "expert slots";
        string left = e.Units > 0 ? $"{e.LiveUnits} of {e.Units} {unit} left" : "";
        return e.Kind switch
        {
            MemoryEventKind.Shrink when vram => new MemoryNotice("Another program took video memory",
                $"DirectLLM released {Size(e.Bytes)} of {unit} and is running slower" + (left.Length > 0 ? $": {left}." : "."), true),
            MemoryEventKind.Shrink => new MemoryNotice("RAM is short",
                $"DirectLLM released {Size(e.Bytes)} of {unit} and reads more from the disk" + (left.Length > 0 ? $": {left}." : "."), true),
            MemoryEventKind.Grow => new MemoryNotice(vram ? "Video memory is free again" : "RAM is free again",
                $"DirectLLM took back {Size(e.Bytes)} of {unit}" + (e.Units > 0 ? $": {e.LiveUnits} of {e.Units} in use." : "."), false),
            MemoryEventKind.GrowFailed => new MemoryNotice("Memory is still short",
                "DirectLLM could not take the memory back and will try again later.", false),
            MemoryEventKind.Rebuild => new MemoryNotice("The model was reloaded",
                $"DirectLLM now runs {e.LiveUnits} of {e.Units} layers on the GPU; the conversation was kept.", false),
            _ => new MemoryNotice("Memory warning", e.Message, true),
        };
    }
}

/// <summary>The status bar's live figures (docs/research/gui-design.md 5): video memory and RAM, refreshed every
/// second while the window is visible, the decode speed (live while an answer streams, the last answer's otherwise),
/// and the memory governor's last event, shown for 15 s.</summary>
public sealed partial class StatusViewModel : ObservableObject
{
    /// <summary>How long a governor event stays visible.</summary>
    public static readonly TimeSpan EventDuration = TimeSpan.FromSeconds(15);

    private readonly IEngineHost _host;
    private readonly IUiDispatcher _ui;
    private readonly IClock _clock;
    private DateTimeOffset _eventUntil;
    private int _refreshing;

    public StatusViewModel(IEngineHost host, IUiDispatcher ui, IClock? clock = null)
    {
        _host = host;
        _ui = ui;
        _clock = clock ?? SystemClock.Instance;
        _host.MemoryEvent += e => _ui.Post(() => Show(MemoryEventText.Format(e)));
    }

    /// <summary>"VRAM 12.9/14.9 GiB", or empty when no model runs on the GPU.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasVram))]
    public partial string VramText { get; private set; } = "";

    public bool HasVram => VramText.Length > 0;

    /// <summary>"RAM 23.2 GiB free".</summary>
    [ObservableProperty]
    public partial string RamText { get; private set; } = "";

    /// <summary>Something of ours is in system memory (the VRAM item turns amber).</summary>
    [ObservableProperty]
    public partial bool IsDemoted { get; private set; }

    /// <summary>The governor's full report for the VRAM flyout, or a short line without one.</summary>
    [ObservableProperty]
    public partial string Report { get; private set; } = "";

    /// <summary>"61.3 tok/s", or empty before the first answer.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasSpeed))]
    public partial string SpeedText { get; private set; } = "";

    public bool HasSpeed => SpeedText.Length > 0;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasNotice))]
    public partial MemoryNotice? Notice { get; private set; }

    public bool HasNotice => Notice is not null;

    /// <summary>Called once a second by the window's timer: reads the memory off the UI thread and hides an event
    /// that has been shown long enough.</summary>
    public async Task TickAsync()
    {
        if (Notice is not null && _clock.Now >= _eventUntil)
        {
            Notice = null;
        }
        if (Interlocked.Exchange(ref _refreshing, 1) == 1)
        {
            return;
        }
        try
        {
            MemoryReading m = await Task.Run(_host.ReadMemory).ConfigureAwait(false);
            _ui.Post(() => Apply(m));
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            // A reading that fails (the engine was disposed meanwhile) leaves the last figures.
        }
        finally
        {
            Volatile.Write(ref _refreshing, 0);
        }
    }

    internal void Apply(MemoryReading m)
    {
        static string G(ulong b) => string.Create(CultureInfo.InvariantCulture, $"{b / (double)(1UL << 30):F1}");
        VramText = m.VramUsed is { } used && m.VramBudget is { } budget
            ? (m.Demoted ? "\u26A0 " : "") + $"VRAM {G(used)}/{G(budget)} GiB"
            : "";
        RamText = m.RamTotal > 0 ? $"RAM {G(m.RamAvailable)} GiB free" : "";
        IsDemoted = m.Demoted;
        Report = m.Report ?? (m.RamTotal > 0 ? $"RAM: {G(m.RamAvailable)} of {G(m.RamTotal)} GiB free. No model on the GPU." : "");
    }

    /// <summary>The decode speed: <paramref name="live"/> while an answer streams, else the finished answer's.</summary>
    public void ReportSpeed(double tokensPerSecond, bool live)
    {
        SpeedText = tokensPerSecond > 0
            ? string.Create(CultureInfo.InvariantCulture, $"{tokensPerSecond:F1} tok/s") + (live ? "…" : "")
            : SpeedText;
    }

    /// <summary>Shows <paramref name="notice"/> for <see cref="EventDuration"/>.</summary>
    public void Show(MemoryNotice notice)
    {
        Notice = notice;
        _eventUntil = _clock.Now + EventDuration;
    }

    public void DismissNotice() => Notice = null;
}
