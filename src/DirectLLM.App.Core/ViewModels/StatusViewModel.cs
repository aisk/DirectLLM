using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Hosting;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.App.ViewModels;

/// <summary>A memory-governor event as the window shows it: a title, one sentence, and whether it is a warning.</summary>
public sealed record MemoryNotice(string Title, string Message, bool Warning);

/// <summary>Words for the memory governor's events (docs/design-app.md, "Status bar").</summary>
internal static class MemoryEventText
{
    public static MemoryNotice Format(MemoryEvent e)
    {
        bool vram = e.Tier == MemoryTier.Vram;
        bool units = e.Units > 0;
        string bytes = Models.Format.Bytes(e.Bytes);
        // The VRAM tier's units are cache pages, the RAM tier's expert slots.
        return e.Kind switch
        {
            MemoryEventKind.Shrink when vram => new MemoryNotice(Loc.Get("Status_ShrinkVramTitle"),
                units ? Loc.Format("Status_ShrinkVramUnits", bytes, e.LiveUnits, e.Units) : Loc.Format("Status_ShrinkVram", bytes), true),
            MemoryEventKind.Shrink => new MemoryNotice(Loc.Get("Status_ShrinkRamTitle"),
                units ? Loc.Format("Status_ShrinkRamUnits", bytes, e.LiveUnits, e.Units) : Loc.Format("Status_ShrinkRam", bytes), true),
            MemoryEventKind.Grow when vram => new MemoryNotice(Loc.Get("Status_GrowVramTitle"),
                units ? Loc.Format("Status_GrowVramUnits", bytes, e.LiveUnits, e.Units) : Loc.Format("Status_GrowVram", bytes), false),
            MemoryEventKind.Grow => new MemoryNotice(Loc.Get("Status_GrowRamTitle"),
                units ? Loc.Format("Status_GrowRamUnits", bytes, e.LiveUnits, e.Units) : Loc.Format("Status_GrowRam", bytes), false),
            MemoryEventKind.GrowFailed => new MemoryNotice(Loc.Get("Status_GrowFailedTitle"), Loc.Get("Status_GrowFailed"), false),
            MemoryEventKind.Rebuild => new MemoryNotice(Loc.Get("Status_RebuildTitle"),
                Loc.Format("Status_Rebuild", e.LiveUnits, e.Units), false),
            _ => new MemoryNotice(Loc.Get("Status_WarningTitle"), e.Message, true),
        };
    }
}

/// <summary>The status bar's live figures (docs/design-app.md, "Status bar"): video memory and RAM, refreshed every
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

    internal StatusViewModel(IEngineHost host, IUiDispatcher ui, IClock? clock = null)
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

    /// <summary>"prefix cache 2 · 1.6/8.0 GiB" while the prefix cache is on (the Server page's memory line).</summary>
    [ObservableProperty]
    public partial string PrefixCacheText { get; private set; } = "";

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
        static string G(ulong b) => Models.Format.GiBNumber(b);
        VramText = m.VramUsed is { } used && m.VramBudget is { } budget
            ? (m.Demoted ? "\u26A0 " : "") + $"VRAM {G(used)}/{G(budget)} GiB"
            : "";
        RamText = m.RamTotal > 0 ? Loc.Format("Status_RamFree", G(m.RamAvailable)) : "";
        IsDemoted = m.Demoted;
        PrefixCacheText = m.PrefixCache is { BudgetBytes: > 0 } p
            ? Loc.Format("Status_PrefixCache", p.Entries, G((ulong)p.Bytes), G((ulong)p.BudgetBytes))
            : m.PrefixCache is { Disk: true } ? Loc.Get("Status_PrefixCacheDisk")
            : "";
        Report = m.Report ?? (m.RamTotal > 0 ? Loc.Format("Status_RamReport", G(m.RamAvailable), G(m.RamTotal)) : "");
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
