using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime;

/// <summary>Measured SSD read rates of one volume (cached per volume, see
/// <see cref="HardwareCalibration.SaveSsd"/>).</summary>
internal sealed record SsdCalibration(string Volume, string Name, double Sequential, double Random, bool Unbuffered,
    DateTime MeasuredUtc);

/// <summary>Quick hardware calibration for the planner (about a second or two): GPU matvec bandwidth, CPU dot
/// bandwidth with the configured threads, upload bandwidth through the staging path, a submit/fence round trip and
/// the cost of small dependent dispatches. Results are cached under %LOCALAPPDATA%\DirectLLM\calibration, keyed by
/// adapter, driver, CPU and thread count (CPU-only planning uses any calibration of this CPU and thread count, see
/// <see cref="TryLoad"/>; SSD rates are cached per volume); missing or unreadable caches fall back to
/// <see cref="CostModel.Default"/>.
/// GPU work is split into short submissions (the GPU drives the desktop).</summary>
internal static unsafe partial class HardwareCalibration
{
    /// <summary>The process's cache directory (null = %LOCALAPPDATA%\DirectLLM\calibration), for the methods called
    /// without one: the hosts' calibration commands. An engine passes <see cref="EngineOptions.CalibrationDirectory"/>
    /// when its options set <see cref="EngineOptions.CacheDirectory"/>. Tests point it elsewhere.</summary>
    public static string? Directory { get; set; }

    private static string CacheDirectory(string? directory) => directory ?? Directory ??
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM", "calibration");

    /// <summary>The key of a machine configuration: adapter + driver + CPU + threads.</summary>
    public static string KeyFor(GpuDevice? device, int threads) =>
        $"{(device is null ? "no-gpu" : $"{device.AdapterName} [{device.AdapterId}] driver {device.DriverVersion}")} | " +
        CpuKeyFor(threads);

    private static string PathFor(string key, string? directory)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(key));
        return Path.Combine(CacheDirectory(directory), Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + ".json");
    }

    /// <summary>The CPU part of a key (CPU + threads): what a CPU-only configuration depends on.</summary>
    private static string CpuKeyFor(int threads) => $"{CpuName()} | {threads} threads";

    /// <summary>The cached calibration for this configuration, or null. Without a device (CPU-only planning and
    /// loading) every calibration of this CPU and thread count qualifies, the most recent first: the no-GPU key, or a
    /// GPU key written by <c>dllm calibrate</c> on a machine with a GPU (its CPU and SSD rates were measured on
    /// this machine; its GPU rates are not used without GPU layers).</summary>
    public static CostModel? TryLoad(GpuDevice? device, int threads, string? directory = null)
    {
        string key = KeyFor(device, threads);
        if (device is not null)
        {
            return Read(PathFor(key, directory), key);
        }
        string cpuKey = " | " + CpuKeyFor(threads);
        CostModel? best = Read(PathFor(key, directory), key);
        string dir = CacheDirectory(directory);
        try
        {
            if (!System.IO.Directory.Exists(dir))
            {
                return best;
            }
            foreach (string path in System.IO.Directory.EnumerateFiles(dir, "*.json"))
            {
                if (Path.GetFileName(path).StartsWith("ssd-", StringComparison.Ordinal))
                {
                    continue;
                }
                if (Read(path, null) is { } m && m.Key.EndsWith(cpuKey, StringComparison.Ordinal) &&
                    PathFor(m.Key, directory) == path && (best is null || m.MeasuredUtc > best.MeasuredUtc))
                {
                    best = m;
                }
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Keep what was found.
        }
        return best;
    }

    /// <summary>A plausible calibration from <paramref name="path"/> (with <paramref name="key"/>, if given), or null.</summary>
    private static CostModel? Read(string path, string? key)
    {
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }
            CostModel? m = JsonSerializer.Deserialize<CostModel>(File.ReadAllText(path));
            return m is not null && (key is null || m.Key == key) && m.Calibrated && Plausible(m) ? m : null;
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>The cached calibration, or the fitted defaults (never measures: loading a model stays fast).</summary>
    public static CostModel LoadOrDefault(GpuDevice? device, int threads, string? directory = null) =>
        TryLoad(device, threads, directory) ?? CostModel.Default;

    public static void Save(CostModel model, string? directory = null)
    {
        try
        {
            System.IO.Directory.CreateDirectory(CacheDirectory(directory));
            File.WriteAllText(PathFor(model.Key, directory), JsonSerializer.Serialize(model,
                new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not cached: the next plan measures again or uses the defaults.
        }
    }

    private static string SsdPathFor(string volume, string? directory)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes("ssd | " + volume.ToUpperInvariant()));
        return Path.Combine(CacheDirectory(directory), "ssd-" + Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + ".json");
    }

    /// <summary>Caches SSD rates for their volume, independently of the adapter / CPU / threads key, so every
    /// configuration (including the CPU-only probe) finds them.</summary>
    public static void SaveSsd(SsdCalibration ssd, string? directory = null)
    {
        try
        {
            System.IO.Directory.CreateDirectory(CacheDirectory(directory));
            File.WriteAllText(SsdPathFor(ssd.Volume, directory), JsonSerializer.Serialize(ssd,
                new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not cached.
        }
    }

    /// <summary>The cached SSD rates of <paramref name="volume"/> (<see cref="CostModel.VolumeOf"/>), or null.</summary>
    public static SsdCalibration? TryLoadSsd(string volume, string? directory = null)
    {
        try
        {
            string path = SsdPathFor(volume, directory);
            if (!File.Exists(path))
            {
                return null;
            }
            SsdCalibration? s = JsonSerializer.Deserialize<SsdCalibration>(File.ReadAllText(path));
            return s is not null && string.Equals(s.Volume, volume, StringComparison.OrdinalIgnoreCase) &&
                   Sane(s.Sequential, 1e6, 1e12) && Sane(s.Random, 1e6, 1e12) ? s : null;
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary><paramref name="model"/> with the SSD rates of the volume holding <paramref name="path"/>: the
    /// per-volume cache first, then the rates stored in the model when they belong to that volume, else the
    /// defaults (<see cref="CostModel.SsdCalibrated"/> false).</summary>
    public static CostModel WithSsdOf(CostModel model, string? path, string? directory = null)
    {
        if (path is null)
        {
            return model;
        }
        if (TryLoadSsd(CostModel.VolumeOf(path), directory) is { } ssd)
        {
            return model with
            {
                SsdSequentialBandwidth = ssd.Sequential,
                SsdRandomBandwidth = ssd.Random,
                SsdVolume = ssd.Volume,
                SsdVolumeName = ssd.Name,
            };
        }
        return model.ForFile(path);
    }

    private static bool Sane(double v, double lo, double hi) => double.IsFinite(v) && v >= lo && v <= hi;

    private static bool Plausible(CostModel m) =>
        Sane(m.VramBandwidth, 1e9, 100e12) && Sane(m.CpuBandwidth, 1e8, 10e12) &&
        Sane(m.UploadBandwidth, 1e8, 1e12) && Sane(m.SyncSeconds, 1e-7, 1);

    /// <summary>The CPU brand string (cpuid), or the processor count when unavailable.</summary>
    public static string CpuName()
    {
        if (X86Base.IsSupported && X86Base.CpuId(unchecked((int)0x80000000), 0).Eax >= unchecked((int)0x80000004))
        {
            var sb = new StringBuilder();
            for (int leaf = 0; leaf < 3; leaf++)
            {
                (int a, int b, int c, int d) = X86Base.CpuId(unchecked((int)0x80000002) + leaf, 0);
                foreach (int r in new[] { a, b, c, d })
                {
                    for (int i = 0; i < 4; i++)
                    {
                        char ch = (char)((r >> (8 * i)) & 0xFF);
                        if (ch != '\0')
                        {
                            sb.Append(ch);
                        }
                    }
                }
            }
            return sb.ToString().Trim();
        }
        return $"{RuntimeInformation.ProcessArchitecture} x{Environment.ProcessorCount}";
    }
}
