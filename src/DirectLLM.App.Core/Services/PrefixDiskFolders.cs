using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.App.Services;

/// <summary>The prefix cache's disk folder as Settings sees it (docs/design-prefix-cache-tiers.md 9, 12, 13): what a
/// folder holds, clearing it, its volume's read speed, and what the loaded model's engine reports. The app uses
/// <see cref="PrefixDiskFolders"/>; tests fake it (a measurement may write and read a 256 MiB file).
/// Every member but <see cref="Resolve"/> and <see cref="UserProfile"/> may touch the disk: call them off the UI
/// thread.</summary>
internal interface IPrefixDiskFolders
{
    /// <summary>The folder the cache uses for <paramref name="directory"/> (null: the environment's or the default).</summary>
    string Resolve(string? directory);

    /// <summary>The user's profile folder: a cache folder outside it gets no special protection.</summary>
    string UserProfile { get; }

    /// <summary>What the folder holds and its volume's kind (<see cref="PrefixDiskCache.Stat"/>).</summary>
    PrefixDiskFolder Stat(string? directory);

    /// <summary>The automatic budget on the folder's volume, 0 for off (<see cref="PrefixDiskCache.AutoBudget"/>).</summary>
    long AutoBudget(string? directory);

    /// <summary>The volume's sequential read rate in bytes per second (<see cref="PrefixDiskCache.MeasureReadSpeed"/>);
    /// may take seconds.</summary>
    double MeasureReadSpeed(string? directory, bool useCache);

    /// <summary>Deletes every model's files in the folder; returns the bytes freed (<see cref="PrefixDiskCache.Clear"/>).</summary>
    long Clear(string? directory);

    /// <summary>The loaded engine's disk tier, or null (no model loaded, or the disk tier is off).</summary>
    PrefixDiskStatus? EngineStatus { get; }

    /// <summary>The bytes a restore of <paramref name="tokens"/> tokens reads for the loaded model, or null when there
    /// is none.</summary>
    long? RestoreBytes(int tokens);
}

/// <summary><see cref="IPrefixDiskFolders"/> on <see cref="PrefixDiskCache"/> and the loaded engine.</summary>
internal sealed class PrefixDiskFolders(Func<Engine?> engine) : IPrefixDiskFolders
{
    public string Resolve(string? directory) => PrefixDiskCache.Resolve(directory);

    public string UserProfile => Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    public PrefixDiskFolder Stat(string? directory) => PrefixDiskCache.Stat(directory);

    public long AutoBudget(string? directory) => PrefixDiskCache.AutoBudget(directory);

    public double MeasureReadSpeed(string? directory, bool useCache) => PrefixDiskCache.MeasureReadSpeed(directory, useCache);

    public long Clear(string? directory) => PrefixDiskCache.Clear(directory);

    public PrefixDiskStatus? EngineStatus => engine()?.PrefixDiskStatus;

    public long? RestoreBytes(int tokens) => engine()?.PrefixRestoreBytes(tokens);
}
