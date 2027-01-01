using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime;

/// <summary>Measured SSD read rates of one volume (cached per volume, see
/// <see cref="CostCalibration.SaveSsd"/>).</summary>
internal sealed record SsdCalibration(string Volume, string Name, double Sequential, double Random, bool Unbuffered,
    DateTime MeasuredUtc);

/// <summary>The cost-model calibration: a quick hardware measurement for the planner (about a second or two, a few
/// seconds on a slow device such as WARP): GPU matvec bandwidth, CPU dot bandwidth with the configured threads, upload
/// bandwidth through the staging path, a submit/fence round trip and the cost of small dependent dispatches. Results
/// are cached in the
/// calibration folder (<see cref="CachePaths.Calibration"/>, by default %LOCALAPPDATA%\DirectLLM\calibration), keyed
/// by adapter, driver, DirectML version, engine version, calibration schema, CPU and thread count (CPU-only planning
/// uses any calibration of this engine, CPU and thread count, see <see cref="TryLoad"/>; SSD rates are cached per
/// volume); missing or unreadable caches fall back to <see cref="CostModel.Default"/>.
/// GPU work is split into short submissions (the GPU drives the desktop).</summary>
internal static unsafe partial class CostCalibration
{
    /// <summary><paramref name="directory"/>, or the process's calibration folder (<see cref="CachePaths.Default"/>)
    /// for the methods called without one: the hosts' calibration commands. An engine passes its
    /// <see cref="EngineOptions.CalibrationDirectory"/>.</summary>
    internal static string CacheDirectory(string? directory) => directory ?? CachePaths.Default.Calibration;

    /// <summary>The version of what <see cref="Measure"/> measures and stores. Raise it when a measurement's
    /// workload, statistic or stored meaning changes, so every machine measures again on its next run.
    /// v2: adaptive timed loops, slow rates stored as measured (<see cref="CostModel.Unmeasured"/>).
    /// v3: samples start after the compiles, on a GPU at its working clocks (<see cref="AdaptiveTiming"/>).
    /// v4: the CPU experts' prefill rate (<see cref="CostModel.CpuExpertFlops"/>).</summary>
    public const string Schema = "calibration v4";

    /// <summary>The key of a machine configuration: adapter + driver + DirectML version, then
    /// <see cref="CpuKeyFor"/>. A new driver, DirectML or engine build changes the kernels' speed, so each is a new
    /// measurement (the calibration of 2026-12-09 on the dev machine outlived every kernel change after it when the
    /// key held only adapter, driver, CPU and threads).</summary>
    public static string KeyFor(GpuDevice? device, int threads) =>
        $"{(device is null ? "no-gpu" : $"{device.AdapterName} [{device.AdapterId}] driver {device.DriverVersion}, DirectML {DirectMLInfo.Version}")} | " +
        CpuKeyFor(threads);

    private static string PathFor(string key, string? directory)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(key));
        return Path.Combine(CacheDirectory(directory), Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + ".json");
    }

    /// <summary>The CPU part of a key (engine version and calibration schema, CPU, threads): what a CPU-only
    /// configuration depends on. The engine version is part of it so a CPU-only plan never takes a calibration
    /// another build measured.</summary>
    internal static string CpuKeyFor(int threads) => $"engine {BuildInfo.Version}, {Schema} | {CpuName()} | {threads} threads";

    /// <summary>The cached calibration for this configuration, or null. Without a device (CPU-only planning and
    /// loading) every calibration of this engine version, CPU and thread count qualifies, the most recent first: the no-GPU key, or a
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
                if (Path.GetFileName(path).StartsWith("ssd-", StringComparison.Ordinal) ||
                    Path.GetFileName(path).StartsWith(Selection.KernelStore.FilePrefix, StringComparison.Ordinal))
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

    /// <summary>The cross-process lock of the calibration of this configuration (<see cref="CacheFile.Lock"/>), held
    /// while it is measured: two processes starting at once would time the same GPU together and both store the
    /// halved rates. Null when another process held it for <paramref name="wait"/>.</summary>
    public static IDisposable? Lock(GpuDevice? device, int threads, string? directory, TimeSpan wait) =>
        CacheFile.Lock(PathFor(KeyFor(device, threads), directory), wait);

    /// <summary>The locks of a whole <c>dllm calibrate</c>: the cost model's of <paramref name="device"/> and
    /// <paramref name="threads"/> (<see cref="Lock"/>), then the kernel-path file's of <paramref name="kernelKey"/>
    /// (<see cref="Selection.KernelStore.Lock"/>; none without a key), each waited for up to <paramref name="wait"/>.
    /// Held from the reset of the kernel-path file to its last save, so another calibration never times the GPU
    /// beside this one's measurements (both would store the skewed times) nor deletes the file under it. The kernel
    /// stage takes its lock again on the same thread (the locks are reentrant), so dispose this on the thread that took
    /// it. Null when another process held either lock for <paramref name="wait"/>.</summary>
    public static IDisposable? LockAll(GpuDevice? device, int threads, string? kernelKey, string? directory,
        TimeSpan wait)
    {
        IDisposable? cost = Lock(device, threads, directory, wait);
        if (cost is null || kernelKey is null)
        {
            return cost;
        }
        IDisposable? kernels = Selection.KernelStore.Lock(kernelKey, directory, wait);
        if (kernels is null)
        {
            cost.Dispose();
            return null;
        }
        return new Both(kernels, cost);
    }

    private sealed class Both(IDisposable inner, IDisposable outer) : IDisposable
    {
        public void Dispose()
        {
            inner.Dispose();
            outer.Dispose();
        }
    }

    /// <summary>The cached calibration, or the fitted defaults (never measures: loading a model stays fast).</summary>
    public static CostModel LoadOrDefault(GpuDevice? device, int threads, string? directory = null) =>
        TryLoad(device, threads, directory) ?? CostModel.Default;

    public static void Save(CostModel model, string? directory = null)
    {
        try
        {
            CacheFile.WriteText(PathFor(model.Key, directory), JsonSerializer.Serialize(model,
                new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not cached: the next plan measures again or uses the defaults.
        }
    }

    private static string SsdPathFor(string volume, string? directory) => VolumePath("ssd", volume, directory, ".json");

    /// <summary>Where the disk prefix cache keeps whether a volume is a hard disk
    /// (<see cref="PrefixCache.VolumeProbe.IsHardDisk"/>).</summary>
    internal static string DriveKindPathFor(string volume, string? directory) =>
        VolumePath("drive", volume, directory, ".txt");

    private static string VolumePath(string prefix, string volume, string? directory, string extension)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(prefix + " | " + volume.ToUpperInvariant()));
        return Path.Combine(CacheDirectory(directory), prefix + "-" + Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + extension);
    }

    /// <summary>Caches SSD rates for their volume, independently of the adapter / CPU / threads key, so every
    /// configuration (including the CPU-only probe) finds them.</summary>
    public static void SaveSsd(SsdCalibration ssd, string? directory = null)
    {
        try
        {
            CacheFile.WriteText(SsdPathFor(ssd.Volume, directory), JsonSerializer.Serialize(ssd,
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

    /// <summary>A usable measurement: finite and positive. Slow is not wrong (WARP measured 3 GB/s matvec bandwidth,
    /// which the old 10 GB/s floor replaced with the RX 6800's 350), so there is no lower bound.</summary>
    private static bool Positive(double v) => double.IsFinite(v) && v > 0;

    /// <summary>Whether a cached model can be used: the rates every plan reads are finite and positive (however
    /// slow; a measurement that failed stored its default, see <see cref="CostModel.Unmeasured"/>).</summary>
    private static bool Plausible(CostModel m) =>
        Positive(m.VramBandwidth) && Positive(m.CpuBandwidth) && Positive(m.UploadBandwidth) &&
        Positive(m.CopyBandwidth) && Positive(m.SyncSeconds);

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
