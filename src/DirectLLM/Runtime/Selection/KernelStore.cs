using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>What the calibration found out about one candidate of a selector.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<CandidateStatus>))]
internal enum CandidateStatus
{
    /// <summary>Not looked at yet (the selector did not fit the stage budget).</summary>
    Pending,

    /// <summary>The device lacks a feature the candidate needs (<see cref="CandidateRecord.Reason"/> names it).</summary>
    Gated,

    /// <summary>Passed the known-answer check, not timed yet.</summary>
    Checked,

    /// <summary>Passed the check and was timed; another candidate was chosen.</summary>
    Measured,

    /// <summary>The selector's choice.</summary>
    Chosen,

    /// <summary>Failed the known-answer check (a wrong result), or threw <see cref="KernelCalibration.MaxFailures"/>
    /// times: never chosen on this adapter, driver and source stamp.</summary>
    Rejected,

    /// <summary>The process died while it ran <see cref="KernelCalibration.MaxCrashes"/> times in a row, or the device
    /// was removed: never chosen again on this adapter and driver, whatever the source stamp (<c>dllm calibrate</c>
    /// tries it once more).</summary>
    Blacklisted,
}

/// <summary>How far the calibration got with a selector.</summary>
[JsonConverter(typeof(JsonStringEnumConverter<SelectorState>))]
internal enum SelectorState
{
    /// <summary>Nothing checked yet.</summary>
    Pending,

    /// <summary>Stage 1 done: the safe candidate and the prior passed their checks (<see cref="SelectorRecord.Chosen"/>
    /// is the prior, or the safe candidate when the prior failed); the timed comparison is still to come.</summary>
    Checked,

    /// <summary>Stage 2 done: every runnable candidate was checked and timed.</summary>
    Measured,
}

/// <summary>One candidate's result.</summary>
internal sealed class CandidateRecord
{
    public string Name { get; set; } = "";

    public CandidateStatus Status { get; set; }

    public string? Reason { get; set; }

    /// <summary>Seconds of the selector's workload.</summary>
    public double? Seconds { get; set; }

    /// <summary>The prior's seconds over this candidate's (above 1: faster than the prior).</summary>
    public double? Ratio { get; set; }

    /// <summary>Relative error of the known-answer check.</summary>
    public double? Error { get; set; }

    public DateTime? MeasuredUtc { get; set; }

    /// <summary>Calibrations in a row whose process ended while this candidate ran (the crash guard); reset when it
    /// completes.</summary>
    public int Crashes { get; set; }

    /// <summary>Runs that threw (a timeout on a busy GPU, out of memory, a driver error): retried at later loads
    /// until <see cref="KernelCalibration.MaxFailures"/>.</summary>
    public int Failures { get; set; }
}

/// <summary>The crash guard's marker: the candidate a calibration process is running, and which process.</summary>
internal sealed class TryingMarker
{
    public string Selector { get; set; } = "";

    public string Candidate { get; set; } = "";

    public int ProcessId { get; set; }

    /// <summary>The process's start time (UTC ticks), so a reused process id is not taken for the same process.</summary>
    public long ProcessStartTicks { get; set; }

    public static TryingMarker ForThisProcess(string selector, string candidate)
    {
        using var p = System.Diagnostics.Process.GetCurrentProcess();
        return new TryingMarker
        {
            Selector = selector,
            Candidate = candidate,
            ProcessId = p.Id,
            ProcessStartTicks = StartTicks(p),
        };
    }

    /// <summary>Whether the process that wrote the marker still runs (then it is not a crash).</summary>
    public bool OwnerAlive()
    {
        try
        {
            using var p = System.Diagnostics.Process.GetProcessById(ProcessId);
            return p.HasExited ? false : StartTicks(p) is long t && (t == 0 || t == ProcessStartTicks);
        }
        catch (ArgumentException)
        {
            return false; // no such process
        }
        catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            return true; // cannot tell: not a crash
        }
    }

    private static long StartTicks(System.Diagnostics.Process p)
    {
        try
        {
            return p.StartTime.ToUniversalTime().Ticks;
        }
        catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            return 0;
        }
    }
}

/// <summary>One selector's results on an adapter.</summary>
internal sealed class SelectorRecord
{
    /// <summary>The <see cref="KernelSelectors.Stamp"/> the results were measured with.</summary>
    public string Stamp { get; set; } = "";

    public SelectorState State { get; set; }

    /// <summary>The candidate a load uses (stage 1: the checked prior).</summary>
    public string? Chosen { get; set; }

    /// <summary>The candidate the timings are relative to.</summary>
    public string? Prior { get; set; }

    public DateTime? MeasuredUtc { get; set; }

    public List<CandidateRecord> Candidates { get; set; } = [];

    public CandidateRecord? Candidate(string name) => Candidates.FirstOrDefault(c => c.Name == name);

    /// <summary>The record of <paramref name="name"/>, added when missing.</summary>
    public CandidateRecord Get(string name)
    {
        if (Candidate(name) is not { } c)
        {
            c = new CandidateRecord { Name = name };
            Candidates.Add(c);
        }
        return c;
    }

    public bool Excludes(string name) =>
        Candidate(name)?.Status is CandidateStatus.Rejected or CandidateStatus.Blacklisted;
}

/// <summary>The kernel-path calibration of one adapter (cache v2's GPU file): keyed by adapter name, PCI id, driver
/// and DirectML version, so a driver or DirectML update measures everything again; within it each selector carries
/// its source stamp, so a kernel change measures that selector only.</summary>
internal sealed class GpuCalibration
{
    public string Schema { get; set; } = KernelStore.Schema;

    public string Key { get; set; } = "";

    public DeviceCaps? Caps { get; set; }

    /// <summary>Set when a safe candidate gave a wrong result (or kept crashing or failing): loads go to the CPU while
    /// <see cref="UnusableSelector"/>'s source stamp is still <see cref="UnusableStamp"/>.</summary>
    public string? Unusable { get; set; }

    public string? UnusableSelector { get; set; }

    public string? UnusableStamp { get; set; }

    /// <summary>The crash guard: the candidate a calibration is compiling or running, and its process. Found after that
    /// process ended, it counts a crash of the candidate (<see cref="KernelStore.Load"/>).</summary>
    public TryingMarker? Trying { get; set; }

    public DateTime UpdatedUtc { get; set; }

    public Dictionary<string, SelectorRecord> Selectors { get; set; } = new(StringComparer.Ordinal);

    public SelectorRecord? Selector(string id) => Selectors.GetValueOrDefault(id);

}

/// <summary>Reads and writes <see cref="GpuCalibration"/> files: <c>gpu-&lt;hash&gt;.json</c> next to the cost-model
/// files (<see cref="HardwareCalibration.Directory"/> or a load's <see cref="EngineOptions.CacheDirectory"/>).</summary>
internal static class KernelStore
{
    /// <summary>The file layout's version: a file of another schema is ignored (and replaced at the next calibration).</summary>
    public const string Schema = "gpu calibration v1";

    public const string FilePrefix = "gpu-";

    /// <summary>The key of an adapter: name, PCI id, driver and DirectML version.</summary>
    public static string KeyFor(string adapter, string adapterId, string driver, string directMl) =>
        $"{adapter} [{adapterId}] driver {driver}, DirectML {directMl}";

    public static string KeyFor(GpuDevice device) =>
        KeyFor(device.AdapterName, device.AdapterId, device.DriverVersion, DirectMLInfo.Version);

    public static string PathFor(string key, string? directory)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes("gpu | " + key));
        return Path.Combine(HardwareCalibration.CacheDirectory(directory),
            FilePrefix + Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + ".json");
    }

    private static readonly JsonSerializerOptions s_json = new() { WriteIndented = true };

    /// <summary>The file of <paramref name="key"/> as stored (no crash-guard processing), or null when missing,
    /// unreadable, of another schema or another key.</summary>
    public static GpuCalibration? Read(string key, string? directory)
    {
        string path = PathFor(key, directory);
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }
            GpuCalibration? c = JsonSerializer.Deserialize<GpuCalibration>(File.ReadAllText(path), s_json);
            if (c is null || c.Schema != Schema || c.Key != key)
            {
                return null;
            }
            var selectors = new Dictionary<string, SelectorRecord>(StringComparer.Ordinal);
            foreach ((string id, SelectorRecord? rec) in c.Selectors ?? [])
            {
                if (id is not null && rec is not null)
                {
                    rec.Stamp ??= "";
                    rec.Candidates = (rec.Candidates ?? []).Where(r => r?.Name is not null).ToList();
                    selectors[id] = rec;
                }
            }
            c.Selectors = selectors;
            return c;
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return null; // unreadable, malformed or of a shape this build does not know: calibrate again
        }
    }

    /// <summary>The file of <paramref name="key"/> for a calibration to continue (the caller holds
    /// <see cref="Lock"/>). A crash-guard marker whose process has ended counts a crash of its candidate: after
    /// <see cref="KernelCalibration.MaxCrashes"/> in a row the candidate is blacklisted, before that it is retried
    /// (a normal kill, a closed app or a power loss leaves the marker too). A marker of a live process is left alone.</summary>
    public static GpuCalibration? Load(string key, string? directory, Action<string>? log = null)
    {
        GpuCalibration? c = Read(key, directory);
        if (c?.Trying is { } trying && !trying.OwnerAlive())
        {
            if (!c.Selectors.TryGetValue(trying.Selector, out SelectorRecord? rec))
            {
                c.Selectors[trying.Selector] = rec = new SelectorRecord();
            }
            CandidateRecord r = rec.Get(trying.Candidate);
            r.Crashes++;
            r.MeasuredUtc = DateTime.UtcNow;
            string what = $"{trying.Selector}:{trying.Candidate}";
            if (r.Crashes >= KernelCalibration.MaxCrashes && r.Status != CandidateStatus.Blacklisted)
            {
                (r.Status, r.Reason) = (CandidateStatus.Blacklisted,
                    $"the calibration process ended while it ran, {r.Crashes} times in a row (crash guard)");
                if (rec.Chosen == trying.Candidate)
                {
                    rec.Chosen = null;
                    rec.State = SelectorState.Pending;
                }
                log?.Invoke($"Kernel paths: {what} blacklisted for this driver (the calibration ended while it ran, {r.Crashes} times in a row)");
            }
            else if (r.Status != CandidateStatus.Blacklisted)
            {
                r.Reason = "the last calibration ended while it ran; tried again";
                log?.Invoke($"Kernel paths: the last calibration ended during {what}; trying it again");
            }
            c.Trying = null;
            Save(c, directory);
        }
        return c;
    }

    /// <summary>Records that <paramref name="candidate"/> of <paramref name="selector"/> failed while a load ran it
    /// (<paramref name="reason"/>): rejected for this adapter, driver and source stamp, and the selector's choice back
    /// to its prior when it was the candidate, so the next load does not take it. Skipped when another process holds
    /// the file (a calibration running), or without a record of the selector.</summary>
    public static void RecordLoadFailure(string key, string? directory, string selector, string candidate, string reason)
    {
        using IDisposable? held = Lock(key, directory, TimeSpan.FromSeconds(1));
        if (held is null || Read(key, directory) is not { } file || file.Selector(selector) is not { } rec)
        {
            return;
        }
        CandidateRecord r = rec.Get(candidate);
        (r.Status, r.Reason, r.MeasuredUtc) = (CandidateStatus.Rejected, $"failed in a load: {reason}", DateTime.UtcNow);
        if (rec.Chosen == candidate)
        {
            rec.Chosen = rec.Prior is { } prior && prior != candidate ? prior : null;
            if (rec.Chosen is null)
            {
                rec.State = SelectorState.Pending;
            }
            else if (rec.Candidate(rec.Chosen) is { } p)
            {
                p.Status = CandidateStatus.Chosen;
            }
        }
        Save(file, directory);
    }

    /// <summary>The cross-process lock of the file of <paramref name="key"/>, taken for a whole calibration so two
    /// processes (a server and the app, parallel tests) never calibrate one adapter at once nor overwrite each other's
    /// results. Null when another process holds it (after <paramref name="wait"/>).</summary>
    public static IDisposable? Lock(string key, string? directory, TimeSpan wait = default)
    {
        string path = Path.GetFullPath(PathFor(key, directory)).ToUpperInvariant();
        string name = @"Local\DirectLLM-calibration-" + Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(path)), 0, 12);
        var mutex = new Mutex(false, name);
        bool owned;
        try
        {
            owned = mutex.WaitOne(wait);
        }
        catch (AbandonedMutexException)
        {
            owned = true; // its owner died: the marker it left is handled by Load
        }
        if (!owned)
        {
            mutex.Dispose();
            return null;
        }
        return new Owned(mutex);
    }

    private sealed class Owned(Mutex mutex) : IDisposable
    {
        public void Dispose()
        {
            mutex.ReleaseMutex();
            mutex.Dispose();
        }
    }

    /// <summary>Writes the file (through a temporary file, so a crash never leaves half of one).</summary>
    public static void Save(GpuCalibration calibration, string? directory)
    {
        string path = PathFor(calibration.Key, directory);
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            calibration.UpdatedUtc = DateTime.UtcNow;
            string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            File.WriteAllText(temporary, JsonSerializer.Serialize(calibration, s_json));
            try
            {
                File.Move(temporary, path, overwrite: true);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                File.Delete(temporary);
                throw;
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not cached: the next load calibrates again.
        }
    }

    /// <summary>Deletes the file of <paramref name="key"/> (<c>dllm calibrate --reset</c>), blacklist included.</summary>
    public static bool Delete(string key, string? directory)
    {
        string path = PathFor(key, directory);
        try
        {
            if (!File.Exists(path))
            {
                return false;
            }
            File.Delete(path);
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>The file as JSON text (<c>dllm calibrate --json</c>, <c>dllm dev env --json</c>).</summary>
    public static string ToJson(GpuCalibration calibration) => JsonSerializer.Serialize(calibration, s_json);
}
