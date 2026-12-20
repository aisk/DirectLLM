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

    /// <summary>Failed the known-answer check (or threw): never chosen on this adapter, driver and source stamp.</summary>
    Rejected,

    /// <summary>The process died or the device was removed while it ran: never chosen again on this adapter and
    /// driver, whatever the source stamp.</summary>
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

    /// <summary>Set when a safe candidate failed its check: the GPU computes wrongly, loads go to the CPU.</summary>
    public string? Unusable { get; set; }

    /// <summary>The crash guard: "selector/candidate" while that candidate compiles or runs. Found at the next start,
    /// it blacklists the candidate (the process died there).</summary>
    public string? Trying { get; set; }

    public DateTime UpdatedUtc { get; set; }

    public Dictionary<string, SelectorRecord> Selectors { get; set; } = new(StringComparer.Ordinal);

    public SelectorRecord? Selector(string id) => Selectors.GetValueOrDefault(id);

    /// <summary>The candidate the crash guard names for <paramref name="selector"/>, or null.</summary>
    public string? TryingCandidate(string selector) =>
        Trying is { } t && t.StartsWith(selector + "/", StringComparison.Ordinal) ? t[(selector.Length + 1)..] : null;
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
            c.Selectors = new Dictionary<string, SelectorRecord>(c.Selectors, StringComparer.Ordinal);
            return c;
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException or NotSupportedException)
        {
            return null;
        }
    }

    /// <summary>The file of <paramref name="key"/> for a calibration to continue: a crash-guard marker left by a
    /// process that died is turned into a blacklisted candidate (logged and saved).</summary>
    public static GpuCalibration? Load(string key, string? directory, Action<string>? log = null)
    {
        GpuCalibration? c = Read(key, directory);
        if (c?.Trying is { } trying)
        {
            int slash = trying.IndexOf('/');
            if (slash > 0)
            {
                string selector = trying[..slash], candidate = trying[(slash + 1)..];
                if (!c.Selectors.TryGetValue(selector, out SelectorRecord? rec))
                {
                    c.Selectors[selector] = rec = new SelectorRecord();
                }
                CandidateRecord r = rec.Get(candidate);
                r.Status = CandidateStatus.Blacklisted;
                r.Reason = "the process ended while it compiled or ran (crash guard)";
                r.MeasuredUtc = DateTime.UtcNow;
                if (rec.Chosen == candidate)
                {
                    rec.Chosen = null;
                    rec.State = SelectorState.Pending;
                }
                log?.Invoke($"Kernel paths: {selector}:{candidate} blacklisted for this driver (the last calibration ended while it ran)");
            }
            c.Trying = null;
            Save(c, directory);
        }
        return c;
    }

    /// <summary>Writes the file (through a temporary file, so a crash never leaves half of one).</summary>
    public static void Save(GpuCalibration calibration, string? directory)
    {
        string path = PathFor(calibration.Key, directory);
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            calibration.UpdatedUtc = DateTime.UtcNow;
            string temporary = path + "." + Environment.ProcessId + ".tmp";
            File.WriteAllText(temporary, JsonSerializer.Serialize(calibration, s_json));
            File.Move(temporary, path, overwrite: true);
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
