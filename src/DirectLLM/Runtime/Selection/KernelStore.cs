using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>Reads and writes <see cref="KernelFile"/> files: <c>gpu-&lt;hash&gt;.json</c> next to the cost-model
/// files (<see cref="CachePaths.Calibration"/>).</summary>
internal static class KernelStore
{
    /// <summary>The file layout's version: a file of another schema is ignored (and replaced at the next calibration),
    /// its blacklist with it, so a candidate that lost the device runs again. What only makes results stale goes into
    /// the stamp instead (<see cref="KernelSelectors.Stamp"/>), as <see cref="AdaptiveTiming.Version"/> does.</summary>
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
        return Path.Combine(CostCalibration.CacheDirectory(directory),
            FilePrefix + Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + ".json");
    }

    private static readonly JsonSerializerOptions s_json = new() { WriteIndented = true };

    /// <summary>The file of <paramref name="key"/> as stored (no crash-guard processing), or null when missing,
    /// unreadable, of another schema or another key.</summary>
    public static KernelFile? Read(string key, string? directory)
    {
        string path = PathFor(key, directory);
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }
            KernelFile? c = JsonSerializer.Deserialize<KernelFile>(File.ReadAllText(path), s_json);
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
    public static KernelFile? Load(string key, string? directory, Action<string>? log = null)
    {
        KernelFile? c = Read(key, directory);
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
    public static IDisposable? Lock(string key, string? directory, TimeSpan wait = default) =>
        CacheFile.Lock(PathFor(key, directory), wait); // an owner that died left a marker, which Load handles

    /// <summary>Writes the file (<see cref="CacheFile.WriteText"/>: a crash never leaves half of one). Serialized under
    /// a lock on <paramref name="calibration"/>, which the calibration's exit handlers take too: they clear the crash
    /// guard's marker from another thread.</summary>
    public static void Save(KernelFile calibration, string? directory)
    {
        string path = PathFor(calibration.Key, directory);
        try
        {
            string text;
            lock (calibration)
            {
                calibration.UpdatedUtc = DateTime.UtcNow;
                text = JsonSerializer.Serialize(calibration, s_json);
            }
            CacheFile.WriteText(path, text);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not cached: the next load calibrates again.
        }
    }

    /// <summary>Deletes the file of <paramref name="key"/> (<c>dllm calibrate --reset</c>), blacklist included. The
    /// caller holds <see cref="Lock"/>, so the file of a calibration running in another process is not deleted under
    /// it.</summary>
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
    public static string ToJson(KernelFile calibration) => JsonSerializer.Serialize(calibration, s_json);
}
