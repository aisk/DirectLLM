using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>Measured inputs of the planner's decode cost model (<see cref="PlacementSolver"/>). <see cref="Default"/>
/// holds the constants fitted on the dev machine (RX 6800, Ryzen 7 5700X); <see cref="HardwareCalibration.Measure"/>
/// replaces them with a quick measurement of this machine, cached on disk.</summary>
public sealed record CostModel
{
    /// <summary>GPU weight read rate of the decode matvec kernels (bytes/s).</summary>
    public double VramBandwidth { get; init; } = 350e9;

    /// <summary>CPU weight read rate of the decode dot products with the configured threads (bytes/s).</summary>
    public double CpuBandwidth { get; init; } = 25e9;

    /// <summary>Host -> VRAM upload rate through the staging path (memcpy into write-combined memory + GPU copy).</summary>
    public double UploadBandwidth { get; init; } = 9e9;

    /// <summary>GPU copy rate from host-visible staging memory into VRAM (the GPU queue's share of an upload).</summary>
    public double CopyBandwidth { get; init; } = 9e9;

    /// <summary>Host round trip per cache-mode MoE layer (submit, wait for the routing, wake up).</summary>
    public double SyncSeconds { get; init; } = 0.25e-3;

    /// <summary>GPU cost of one small dependent dispatch (launch + barrier); decode runs a few dozen per layer whose
    /// work is far below the bandwidth cost. 0 = not modeled (the fitted defaults fold it into the rest).</summary>
    public double DispatchSeconds { get; init; }

    /// <summary>CPU cost of one Submit call (closing and executing a command list); 0 = not modeled.</summary>
    public double SubmitSeconds { get; init; }

    /// <summary>Fixed CPU cost per call of the CPU expert path (thread-pool jobs, quantization); 0 = not modeled.</summary>
    public double CpuCallSeconds { get; init; }

    /// <summary>Unbuffered sequential read rate of the SSD holding the model (8 MiB reads, 4 in flight).</summary>
    public double SsdSequentialBandwidth { get; init; } = 2e9;

    /// <summary>Unbuffered random read rate of 3 MiB reads, 4 in flight (expert misses).</summary>
    public double SsdRandomBandwidth { get; init; } = 1.5e9;

    /// <summary>Volume the SSD rates were measured on (<see cref="VolumeOf"/>); "" = the defaults above.</summary>
    public string SsdVolume { get; init; } = "";

    /// <summary>Display name of <see cref="SsdVolume"/> (its drive root, e.g. "D:\").</summary>
    public string SsdVolumeName { get; init; } = "";

    /// <summary>This model with the SSD rates of the volume holding <paramref name="path"/>: the measured ones when
    /// they were measured there, else the defaults.</summary>
    public CostModel ForFile(string? path)
    {
        if (path is null || SsdVolume.Length == 0 || OnVolume(path, SsdVolume))
        {
            return this;
        }
        return this with
        {
            SsdSequentialBandwidth = Default.SsdSequentialBandwidth,
            SsdRandomBandwidth = Default.SsdRandomBandwidth,
            SsdVolume = "",
        };
    }

    /// <summary>Whether the SSD rates were measured (<see cref="SsdVolume"/> non-empty).</summary>
    public bool SsdCalibrated => SsdVolume.Length > 0;

    /// <summary>Whether <paramref name="path"/> lies on <paramref name="volume"/>: its volume GUID path, or (older
    /// caches) its drive root.</summary>
    public static bool OnVolume(string path, string volume) =>
        string.Equals(VolumeOf(path), volume, StringComparison.OrdinalIgnoreCase) ||
        string.Equals(VolumeRoot(path), volume, StringComparison.OrdinalIgnoreCase);

    /// <summary>The volume of a file, resolved through junctions, mount points, symbolic links and subst drives
    /// (GetFinalPathNameByHandle): its volume GUID path ("\\?\VOLUME{...}\"), else the root of its final DOS path;
    /// for a path that cannot be opened, the root of the path as given.</summary>
    public static string VolumeOf(string path)
    {
        string? guid = FinalPath(path, VolumeNameGuid);
        if (guid is not null)
        {
            int close = guid.IndexOf("}\\", StringComparison.Ordinal);
            if (guid.StartsWith(@"\\?\Volume{", StringComparison.OrdinalIgnoreCase) && close > 0)
            {
                return guid[..(close + 2)].ToUpperInvariant();
            }
        }
        return VolumeRoot(path);
    }

    /// <summary>The drive root ("D:\") or share root of a file's final path (display name of its volume).</summary>
    public static string VolumeRoot(string path)
    {
        string full = FinalPath(path, VolumeNameDos) ?? Path.GetFullPath(path);
        if (full.StartsWith(@"\\?\UNC\", StringComparison.OrdinalIgnoreCase))
        {
            full = @"\\" + full[8..];
        }
        else if (full.StartsWith(@"\\?\", StringComparison.Ordinal))
        {
            full = full[4..];
        }
        return Path.GetPathRoot(full)?.ToUpperInvariant() ?? "";
    }

    private const uint VolumeNameDos = 0, VolumeNameGuid = 1;

    private static string? FinalPath(string path, uint flags)
    {
        try
        {
            using Microsoft.Win32.SafeHandles.SafeFileHandle h = File.OpenHandle(path, FileMode.Open, FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            var buffer = new char[1024];
            uint n = GetFinalPathNameByHandleW(h, buffer, (uint)buffer.Length, flags);
            return n > 0 && n < buffer.Length ? new string(buffer, 0, (int)n) : null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or
                                       NotSupportedException)
        {
            return null;
        }
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern uint GetFinalPathNameByHandleW(Microsoft.Win32.SafeHandles.SafeFileHandle file,
        [Out] char[] buffer, uint length, uint flags);

    /// <summary>Whether the numbers were measured on this machine (false = the fitted defaults).</summary>
    public bool Calibrated { get; init; }

    /// <summary>What the numbers belong to (adapter, driver, CPU, threads) and when they were measured.</summary>
    public string Key { get; init; } = "";

    public DateTime MeasuredUtc { get; init; }

    public static CostModel Default { get; } = new();

    public override string ToString() =>
        $"VRAM {VramBandwidth / 1e9:F0} GB/s, CPU {CpuBandwidth / 1e9:F1} GB/s, upload {UploadBandwidth / 1e9:F1} GB/s " +
        $"(GPU copy {CopyBandwidth / 1e9:F1}), " +
        $"sync {SyncSeconds * 1e6:F0} us" + (SubmitSeconds > 0 ? $", submit {SubmitSeconds * 1e6:F0} us" : "") +
        (DispatchSeconds > 0 ? $", kernel {DispatchSeconds * 1e6:F1} us" : "") +
        (CpuCallSeconds > 0 ? $", CPU call {CpuCallSeconds * 1e6:F0} us" : "") +
        $", SSD {SsdSequentialBandwidth / 1e6:F0}/{SsdRandomBandwidth / 1e6:F0} MB/s seq/random" +
        (SsdVolume.Length > 0 ? $" ({(SsdVolumeName.Length > 0 ? SsdVolumeName : SsdVolume).TrimEnd('\\')})" : " (default)") +
        (Calibrated ? $" (calibrated {MeasuredUtc:yyyy-MM-dd})" : " (defaults, not calibrated)");
}

/// <summary>Measured SSD read rates of one volume (cached per volume, see
/// <see cref="HardwareCalibration.SaveSsd"/>).</summary>
public sealed record SsdCalibration(string Volume, string Name, double Sequential, double Random, bool Unbuffered,
    DateTime MeasuredUtc);

/// <summary>Quick hardware calibration for the planner (about a second or two): GPU matvec bandwidth, CPU dot
/// bandwidth with the configured threads, upload bandwidth through the staging path, a submit/fence round trip and
/// the cost of small dependent dispatches. Results are cached under %LOCALAPPDATA%\DirectLLM\calibration, keyed by
/// adapter, driver, CPU and thread count; missing or unreadable caches fall back to <see cref="CostModel.Default"/>.
/// GPU work is split into short submissions (the GPU drives the desktop).</summary>
public static unsafe class HardwareCalibration
{
    /// <summary>Cache directory (null = %LOCALAPPDATA%\DirectLLM\calibration). Tests point it elsewhere.</summary>
    public static string? Directory { get; set; }

    private static string CacheDirectory => Directory ??
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM", "calibration");

    /// <summary>The key of a machine configuration: adapter + driver + CPU + threads.</summary>
    public static string KeyFor(GpuDevice? device, int threads) =>
        $"{(device is null ? "no-gpu" : $"{device.AdapterName} [{device.AdapterId}] driver {device.DriverVersion}")} | " +
        $"{CpuName()} | {threads} threads";

    private static string PathFor(string key)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(key));
        return Path.Combine(CacheDirectory, Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + ".json");
    }

    /// <summary>The cached calibration for this configuration, or null.</summary>
    public static CostModel? TryLoad(GpuDevice? device, int threads)
    {
        string key = KeyFor(device, threads);
        try
        {
            string path = PathFor(key);
            if (!File.Exists(path))
            {
                return null;
            }
            CostModel? m = JsonSerializer.Deserialize<CostModel>(File.ReadAllText(path));
            return m is not null && m.Key == key && m.Calibrated && Plausible(m) ? m : null;
        }
        catch (Exception e) when (e is IOException or JsonException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>The cached calibration, or the fitted defaults (never measures: loading a model stays fast).</summary>
    public static CostModel LoadOrDefault(GpuDevice? device, int threads) => TryLoad(device, threads) ?? CostModel.Default;

    public static void Save(CostModel model)
    {
        try
        {
            System.IO.Directory.CreateDirectory(CacheDirectory);
            File.WriteAllText(PathFor(model.Key), JsonSerializer.Serialize(model,
                new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not cached: the next plan measures again or uses the defaults.
        }
    }

    private static string SsdPathFor(string volume)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes("ssd | " + volume.ToUpperInvariant()));
        return Path.Combine(CacheDirectory, "ssd-" + Convert.ToHexString(hash, 0, 8).ToLowerInvariant() + ".json");
    }

    /// <summary>Caches SSD rates for their volume, independently of the adapter / CPU / threads key, so every
    /// configuration (including the CPU-only probe) finds them.</summary>
    public static void SaveSsd(SsdCalibration ssd)
    {
        try
        {
            System.IO.Directory.CreateDirectory(CacheDirectory);
            File.WriteAllText(SsdPathFor(ssd.Volume), JsonSerializer.Serialize(ssd,
                new JsonSerializerOptions { WriteIndented = true }));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Not cached.
        }
    }

    /// <summary>The cached SSD rates of <paramref name="volume"/> (<see cref="CostModel.VolumeOf"/>), or null.</summary>
    public static SsdCalibration? TryLoadSsd(string volume)
    {
        try
        {
            string path = SsdPathFor(volume);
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
    public static CostModel WithSsdOf(CostModel model, string? path)
    {
        if (path is null)
        {
            return model;
        }
        if (TryLoadSsd(CostModel.VolumeOf(path)) is { } ssd)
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

    /// <summary>Measures this machine (GPU parts only with a device; the SSD only with <paramref name="modelPath"/>,
    /// read-only, else the SSD rates of the cached calibration are kept) and caches the result. Values that fail a
    /// sanity check keep their default.</summary>
    public static CostModel Measure(GpuDevice? device, int threads, Action<string>? log = null, string? modelPath = null)
    {
        CostModel d = CostModel.Default;
        CostModel? previous = TryLoad(device, threads);
        double ssdSeq = previous?.SsdSequentialBandwidth ?? d.SsdSequentialBandwidth;
        double ssdRandom = previous?.SsdRandomBandwidth ?? d.SsdRandomBandwidth;
        string ssdVolume = previous?.SsdVolume ?? "", ssdName = previous?.SsdVolumeName ?? "";
        if (modelPath is not null)
        {
            (double seq, double rnd, bool unbuffered) = MeasureSsd(modelPath);
            string root = CostModel.VolumeRoot(modelPath);
            log?.Invoke($"SSD ({root.TrimEnd('\\')}, {(unbuffered ? "unbuffered" : "BUFFERED")}): " +
                        $"sequential {seq / 1e6:F0} MB/s, random 3 MiB reads {rnd / 1e6:F0} MB/s (queue depth 4)");
            if (Sane(seq, 1e6, 1e12) && Sane(rnd, 1e6, 1e12))
            {
                (ssdSeq, ssdRandom, ssdVolume, ssdName) = (seq, rnd, CostModel.VolumeOf(modelPath), root);
                SaveSsd(new SsdCalibration(ssdVolume, root, seq, rnd, unbuffered, DateTime.UtcNow));
            }
        }
        double cpu = MeasureCpuBandwidth(threads);
        double cpuCall = MeasureCpuCall(threads);
        log?.Invoke($"CPU dot bandwidth ({threads} threads): {cpu / 1e9:F1} GB/s, expert call overhead {cpuCall * 1e6:F0} us");
        double vram = d.VramBandwidth, upload = d.UploadBandwidth, sync = d.SyncSeconds, dispatch = 0, submit = 0,
            copy = d.CopyBandwidth;
        if (device is not null)
        {
            var kernels = new GpuKernels(device);
            vram = MeasureMatVec(device, kernels);
            log?.Invoke($"GPU matvec bandwidth: {vram / 1e9:F0} GB/s");
            using (var pool = new CpuThreadPool(threads))
            {
                upload = MeasureUpload(device, pool, out copy);
            }
            log?.Invoke($"Upload bandwidth (staging): {upload / 1e9:F1} GB/s, GPU copy from staging {copy / 1e9:F1} GB/s");
            sync = MeasureRoundTrip(device, kernels, out submit);
            dispatch = MeasureDispatch(device, kernels, vram);
            log?.Invoke($"Submit/fence round trip: {sync * 1e6:F0} us (Submit call {submit * 1e6:F0} us), " +
                        $"dependent small kernel: {dispatch * 1e6:F1} us");
        }
        var m = new CostModel
        {
            CpuBandwidth = Sane(cpu, 1e9, 1e12) ? cpu : d.CpuBandwidth,
            CpuCallSeconds = Sane(cpuCall, 1e-6, 0.1) ? cpuCall : 0,
            VramBandwidth = Sane(vram, 10e9, 10e12) ? vram : d.VramBandwidth,
            UploadBandwidth = Sane(upload, 0.2e9, 200e9) ? upload : d.UploadBandwidth,
            CopyBandwidth = Sane(copy, 0.2e9, 200e9) ? copy : d.CopyBandwidth,
            SyncSeconds = Sane(sync, 1e-6, 0.1) ? sync : d.SyncSeconds,
            DispatchSeconds = Sane(dispatch, 0.1e-6, 1e-3) ? dispatch : 0,
            SubmitSeconds = Sane(submit, 0.1e-6, 1e-2) ? submit : 0,
            SsdSequentialBandwidth = ssdSeq,
            SsdRandomBandwidth = ssdRandom,
            SsdVolume = ssdVolume,
            SsdVolumeName = ssdName,
            Calibrated = true,
            Key = KeyFor(device, threads),
            MeasuredUtc = DateTime.UtcNow,
        };
        Save(m);
        return m;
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

    // ------------------------------------------------------------------ SSD

    /// <summary>Unbuffered read rates from <paramref name="path"/> (read-only; the page cache is bypassed, so a cached
    /// file does not inflate them): sequential 8 MiB reads over up to 1 GiB from the middle of the file, then 3 MiB
    /// reads at random aligned offsets, 4 in flight each (<see cref="Storage.ExpertFileReader"/>).</summary>
    public static (double Sequential, double Random, bool Unbuffered) MeasureSsd(string path, int queueDepth = 4)
    {
        using var reader = new Storage.ExpertFileReader(path, queueDepth, 8 << 20);
        long length = reader.FileLength;
        if (length <= 0)
        {
            return (double.NaN, double.NaN, reader.Unbuffered);
        }
        // Small files (tests) shrink the reads to fit.
        long chunk = Math.Min(8L << 20, length), piece = Math.Min(3L << 20, length);
        nuint scratchBytes = (nuint)(chunk * queueDepth);
        byte* scratch = (byte*)NativeMemory.AlignedAlloc(scratchBytes, (nuint)reader.Alignment);
        try
        {
            // Sequential: [mid - span/2, mid + span/2), destinations rotate over the scratch (contents are discarded).
            long span = Math.Min(1L << 30, length / chunk * chunk);
            long start = Math.Max(0, (length - span) / 2 / chunk * chunk);
            var seq = new List<Storage.FileExtent>();
            for (long o = 0; o + chunk <= span; o += chunk)
            {
                seq.Add(new Storage.FileExtent(start + o, chunk, (nint)(scratch + (seq.Count % queueDepth) * chunk)));
            }
            double seqRate = TimeReads(reader, seq);
            // Random: 3 MiB at 4 KiB-aligned offsets, spread over the file; no two adjacent (nothing merges).
            var rng = new Random(7);
            var offsets = new List<long>();
            int count = (int)Math.Min(128, Math.Max(8, length / piece / 4));
            for (int i = 0; i < count; i++)
            {
                offsets.Add((long)(rng.NextDouble() * (length - piece)) / 4096 * 4096);
            }
            offsets.Sort();
            for (int i = 1; i < offsets.Count; i++)
            {
                if (offsets[i] < offsets[i - 1] + piece + 2 * 4096)
                {
                    offsets.RemoveAt(i--);
                }
            }
            // Destinations after the shuffle: the queueDepth reads in flight (consecutive in this order) never share
            // a scratch buffer.
            List<Storage.FileExtent> rnd = offsets.OrderBy(_ => rng.Next())
                .Select((o, i) => new Storage.FileExtent(o, piece, (nint)(scratch + (i % queueDepth) * chunk))).ToList();
            double rndRate = TimeReads(reader, rnd);
            return (seqRate, rndRate, reader.Unbuffered);
        }
        finally
        {
            NativeMemory.AlignedFree(scratch);
        }
    }

    /// <summary>Bytes per second of reading <paramref name="extents"/> as separate groups kept 4 in flight (so merging
    /// cannot join the sequential chunks into larger reads).</summary>
    private static double TimeReads(Storage.ExpertFileReader reader, List<Storage.FileExtent> extents)
    {
        if (extents.Count == 0)
        {
            return double.NaN;
        }
        long bytes = extents.Sum(e => e.Length);
        long t0 = Stopwatch.GetTimestamp();
        var pending = new Queue<Storage.ReadGroup>();
        foreach (Storage.FileExtent e in extents)
        {
            if (pending.Count >= reader.QueueDepth)
            {
                Storage.ReadGroup g = pending.Dequeue();
                g.Wait();
                g.ThrowIfFailed();
            }
            pending.Enqueue(reader.Submit([e]));
        }
        while (pending.TryDequeue(out Storage.ReadGroup? g))
        {
            g.Wait();
            g.ThrowIfFailed();
        }
        return bytes / Stopwatch.GetElapsedTime(t0).TotalSeconds;
    }

    // ------------------------------------------------------------------ CPU

    /// <summary>Q4_K weights with valid scales (d = dmin = 1.0) and random quants.</summary>
    private static byte* Q4KWeights(int rows, int cols, Random rng)
    {
        long rowBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, cols);
        long bytes = rowBytes * rows;
        byte* w = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 64);
        var span = new Span<byte>(w, checked((int)Math.Min(bytes, int.MaxValue)));
        rng.NextBytes(span);
        for (long b = 0; b < bytes; b += 144)
        {
            *(ushort*)(w + b) = 0x2C00; // d = 1/16
            *(ushort*)(w + b + 2) = 0x2C00; // dmin
        }
        return w;
    }

    /// <summary>Decode-style matvec (one token) over 256 MiB of Q4_K, larger than any CPU cache.</summary>
    private static double MeasureCpuBandwidth(int threads)
    {
        const int cols = 4096;
        long rowBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, cols);
        int rows = (int)((256L << 20) / rowBytes);
        var rng = new Random(1);
        byte* w = Q4KWeights(rows, cols, rng);
        float* x = (float*)NativeMemory.AlignedAlloc(cols * 4, 64);
        float* y = (float*)NativeMemory.AlignedAlloc((nuint)rows * 4, 64);
        try
        {
            for (int i = 0; i < cols; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2 - 1);
            }
            using var pool = new CpuThreadPool(threads);
            using var mm = new CpuMatMul(pool);
            var weight = new WeightRef("calibration", GgmlType.Q4_K, cols, rows, w);
            mm.Run(weight, x, 1, y); // page in, warm up
            double best = double.MaxValue;
            for (int r = 0; r < 4; r++)
            {
                long t0 = Stopwatch.GetTimestamp();
                mm.Run(weight, x, 1, y);
                best = Math.Min(best, Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
            return rowBytes * rows / best;
        }
        finally
        {
            NativeMemory.AlignedFree(w);
            NativeMemory.AlignedFree(x);
            NativeMemory.AlignedFree(y);
        }
    }

    /// <summary>Fixed cost of one small CPU expert computation (the CPU miss path of the expert cache): a
    /// 768x2048 gate/up and 2048x768 down of Q4_K, which reads ~2.7 MB, minus its bandwidth share.</summary>
    private static double MeasureCpuCall(int threads)
    {
        const int nEmbd = 2048, nff = 768;
        var rng = new Random(2);
        byte* gu = Q4KWeights(2 * nff, nEmbd, rng);
        byte* down = Q4KWeights(nEmbd, nff, rng);
        float* x = (float*)NativeMemory.AlignedAlloc(nEmbd * 4, 64);
        float* h = (float*)NativeMemory.AlignedAlloc(2 * nff * 4, 64);
        float* y = (float*)NativeMemory.AlignedAlloc(nEmbd * 4, 64);
        try
        {
            for (int i = 0; i < nEmbd; i++)
            {
                x[i] = (float)(rng.NextDouble() * 2 - 1);
            }
            using var pool = new CpuThreadPool(threads);
            using var mm = new CpuMatMul(pool);
            var wGu = new WeightRef("gu", GgmlType.Q4_K, nEmbd, 2 * nff, gu);
            var wDown = new WeightRef("down", GgmlType.Q4_K, nff, nEmbd, down);
            const int reps = 200;
            double best = double.MaxValue;
            for (int pass = 0; pass < 3; pass++)
            {
                long t0 = Stopwatch.GetTimestamp();
                for (int r = 0; r < reps; r++)
                {
                    mm.Run(wGu, x, 1, h);
                    mm.Run(wDown, h, 1, y);
                }
                best = Math.Min(best, Stopwatch.GetElapsedTime(t0).TotalSeconds / reps);
            }
            return best; // mostly overhead: the 2.7 MB stay in L3 across repetitions
        }
        finally
        {
            NativeMemory.AlignedFree(gu);
            NativeMemory.AlignedFree(down);
            NativeMemory.AlignedFree(x);
            NativeMemory.AlignedFree(h);
            NativeMemory.AlignedFree(y);
        }
    }

    // ------------------------------------------------------------------ GPU

    private static GpuBuffer RandomDeviceBuffer(GpuDevice device, ulong bytes, Random rng, string name)
    {
        var data = new byte[bytes];
        rng.NextBytes(data);
        // Keep fp16 fields finite: clear the top exponent bit of every 16-bit word.
        for (int i = 1; i < data.Length; i += 2)
        {
            data[i] &= 0x3F;
        }
        GpuBuffer b = device.CreateBuffer(bytes, GpuBufferKind.Device, name);
        device.Upload(b, data);
        return b;
    }

    /// <summary>Decode matvec bandwidth over the weight shapes of a dense 8B layer (q, k, v, o, gate, up, down in
    /// Q4_K; small k/v matrices run below the peak, as they do in decode), two copies so the working set exceeds
    /// the GPU's last-level cache, timed with timestamps around back-to-back dispatches.</summary>
    private static double MeasureMatVec(GpuDevice device, GpuKernels kernels)
    {
        (int NIn, int NOut)[] shapes =
            [(4096, 4096), (4096, 1024), (4096, 1024), (4096, 4096), (4096, 12288), (4096, 12288), (12288, 4096)];
        var rng = new Random(3);
        var weights = new List<(GpuBuffer W, int NIn, int NOut, ulong Bytes)>();
        GpuBuffer? x = null, y = null;
        try
        {
            for (int copy = 0; copy < 2; copy++)
            {
                foreach ((int nIn, int nOut) in shapes)
                {
                    ulong bytes = GpuKernels.WeightBytes(GgmlType.Q4_K, nIn, nOut);
                    weights.Add((RandomDeviceBuffer(device, bytes + GpuKernels.WeightTailPadding, rng, "calib-w"), nIn,
                        nOut, bytes));
                }
            }
            x = device.CreateBuffer(12288 * 4, GpuBufferKind.Device, "calib-x");
            device.Upload(x, Enumerable.Range(0, 12288).Select(i => (float)Math.Sin(i)).ToArray().AsSpan());
            y = device.CreateBuffer(12288 * 4, GpuBufferKind.Device, "calib-y");
            double total = weights.Sum(w => (double)w.Bytes);
            var samples = new List<double>();
            for (int r = 0; r < 12; r++)
            {
                using (device.Time("calib"))
                {
                    foreach ((GpuBuffer w, int nIn, int nOut, _) in weights)
                    {
                        kernels.MatVec(GgmlType.Q4_K, w, nIn, nOut, x, y);
                    }
                }
                IReadOnlyList<GpuTiming> t = device.ExecuteAndWait("calibration matvec");
                if (r > 1 && t.Count == 1 && t[0].Milliseconds > 0)
                {
                    samples.Add(total / (t[0].Milliseconds * 1e-3));
                }
            }
            samples.Sort();
            return samples.Count > 0 ? samples[samples.Count / 2] : double.NaN;
        }
        finally
        {
            foreach ((GpuBuffer w, _, _, _) in weights)
            {
                w.Dispose();
            }
            x?.Dispose();
            y?.Dispose();
            device.Flush("calibration");
        }
    }

    /// <summary>Uploads 128 MiB in 2 MiB pieces the way <see cref="ExpertUploader"/> does: a ring of write-combined
    /// staging buffers filled by a parallel memcpy, copied on the GPU, submitted every two pieces.</summary>
    private static double MeasureUpload(GpuDevice device, CpuThreadPool pool, out double copyBandwidth)
    {
        const int piece = 2 << 20, pieces = 64, ring = 8;
        copyBandwidth = double.NaN;
        byte* src = (byte*)NativeMemory.AlignedAlloc(piece * (nuint)pieces, 64);
        var staging = new GpuBuffer[ring];
        GpuBuffer? dst = null;
        try
        {
            new Random(4).NextBytes(new Span<byte>(src, piece * pieces));
            for (int i = 0; i < ring; i++)
            {
                staging[i] = device.CreateBuffer(piece, GpuBufferKind.HostVisible, $"calib-staging-{i}");
            }
            dst = device.CreateBuffer((ulong)piece * pieces, GpuBufferKind.Device, "calib-dst");
            double best = double.MaxValue;
            for (int pass = 0; pass < 3; pass++)
            {
                long t0 = Stopwatch.GetTimestamp();
                for (int p = 0; p < pieces; p++)
                {
                    GpuBuffer s = staging[p % ring];
                    if (s.Epoch == device.OpenEpoch)
                    {
                        device.Submit("calibration upload");
                    }
                    if (!device.IsComplete(s.LastUseFence))
                    {
                        device.Wait(s.LastUseFence);
                    }
                    byte* from = src + (long)p * piece;
                    byte* to = s.MappedPointer;
                    const int chunk = 256 << 10;
                    pool.For(piece / chunk, (a, b) =>
                    {
                        for (int c = a; c < b; c++)
                        {
                            Buffer.MemoryCopy(from + (long)c * chunk, to + (long)c * chunk, chunk, chunk);
                        }
                    });
                    device.Copy(dst.Slice((ulong)p * piece, piece), s.Slice(0, piece));
                    if (p % 2 == 1)
                    {
                        device.Submit("calibration upload");
                    }
                }
                device.Wait(device.Submit("calibration upload"));
                best = Math.Min(best, Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
            // The GPU side alone: copies from the (filled) staging ring, timed on the GPU. Background uploads
            // occupy the queue for this long, in line with the decode work.
            var samples = new List<double>();
            for (int r = 0; r < 5; r++)
            {
                using (device.Time("calib"))
                {
                    for (int i = 0; i < ring; i++)
                    {
                        device.Copy(dst.Slice((ulong)i * piece, piece), staging[i].Slice(0, piece));
                    }
                }
                IReadOnlyList<GpuTiming> t = device.ExecuteAndWait("calibration copy");
                if (t.Count == 1 && t[0].Milliseconds > 0)
                {
                    samples.Add((double)piece * ring / (t[0].Milliseconds * 1e-3));
                }
            }
            samples.Sort();
            copyBandwidth = samples.Count > 0 ? samples[samples.Count / 2] : double.NaN;
            return (double)piece * pieces / best;
        }
        finally
        {
            foreach (GpuBuffer? s in staging)
            {
                s?.Dispose();
            }
            dst?.Dispose();
            NativeMemory.AlignedFree(src);
            device.Flush("calibration");
        }
    }

    /// <summary>Record one tiny dispatch, submit, spin until its fence completes (like the MoE route sync).</summary>
    private static double MeasureRoundTrip(GpuDevice device, GpuKernels kernels, out double submitSeconds)
    {
        using GpuBuffer a = device.CreateBuffer(1024, GpuBufferKind.Device, "calib-a");
        using GpuBuffer b = device.CreateBuffer(1024, GpuBufferKind.Device, "calib-b");
        const int n = 300;
        double best = double.MaxValue;
        long submitTicks = 0;
        for (int pass = 0; pass < 3; pass++)
        {
            long t0 = Stopwatch.GetTimestamp();
            long ticks = 0;
            for (int i = 0; i < n; i++)
            {
                kernels.SiluMul(a, b, 256);
                long s0 = Stopwatch.GetTimestamp();
                ulong f = device.Submit("calibration sync");
                ticks += Stopwatch.GetTimestamp() - s0;
                long end = Stopwatch.GetTimestamp() + Stopwatch.Frequency / 200;
                while (!device.IsComplete(f) && Stopwatch.GetTimestamp() < end)
                {
                    Thread.SpinWait(20);
                }
                device.Wait(f);
            }
            double t = Stopwatch.GetElapsedTime(t0).TotalSeconds / n;
            if (t < best)
            {
                best = t;
                submitTicks = ticks;
            }
        }
        submitSeconds = (double)submitTicks / Stopwatch.Frequency / n;
        return best;
    }

    /// <summary>GPU time per small dependent kernel of decode: a chain of the latency-bound kernels a MoE layer
    /// runs (rmsnorm, a 2048 -> 512 Q4_K matvec, softmax top-k over 128 experts, silu*mul), each reading the
    /// previous one's output, so the time is launch, ramp-up and the barrier drain; the matvec's bandwidth share is
    /// subtracted.</summary>
    private static double MeasureDispatch(GpuDevice device, GpuKernels kernels, double vramBandwidth)
    {
        const int dim = 2048, rows = 512, nExp = 128, k = 8;
        ulong wBytes = GpuKernels.WeightBytes(GgmlType.Q4_K, dim, rows);
        var rng = new Random(5);
        using GpuBuffer w = RandomDeviceBuffer(device, wBytes + GpuKernels.WeightTailPadding, rng, "calib-w");
        using GpuBuffer norm = device.CreateBuffer(dim * 4, GpuBufferKind.Device, "calib-norm");
        using GpuBuffer x = device.CreateBuffer(dim * 4, GpuBufferKind.Device, "calib-x");
        using GpuBuffer h = device.CreateBuffer(dim * 4, GpuBufferKind.Device, "calib-h");
        using GpuBuffer z = device.CreateBuffer(rows * 4, GpuBufferKind.Device, "calib-z");
        using GpuBuffer ids = device.CreateBuffer(k * 4, GpuBufferKind.Device, "calib-ids");
        using GpuBuffer wts = device.CreateBuffer(k * 4, GpuBufferKind.Device, "calib-wts");
        using GpuBuffer status = device.CreateBuffer(16, GpuBufferKind.Device, "calib-status");
        device.Upload(norm, Enumerable.Repeat(1f, dim).ToArray().AsSpan());
        device.Upload(x, Enumerable.Range(0, dim).Select(i => (float)Math.Cos(i)).ToArray().AsSpan());
        const int layers = 100, perLayer = 4;
        var samples = new List<double>();
        for (int r = 0; r < 5; r++)
        {
            using (device.Time("calib"))
            {
                for (int i = 0; i < layers; i++)
                {
                    kernels.RmsNorm(x, norm, h, 1, dim, 1e-6f);
                    kernels.MatVec(GgmlType.Q4_K, w, dim, rows, h, z);
                    kernels.MoeTopK(z, ids, wts, 1, nExp, k, status);
                    kernels.SiluMul(z, x, rows); // writes z, read by the next matvec's input chain through x
                }
            }
            IReadOnlyList<GpuTiming> t = device.ExecuteAndWait("calibration dispatch");
            if (r > 0 && t.Count == 1)
            {
                double seconds = t[0].Milliseconds * 1e-3 / layers - wBytes / vramBandwidth;
                samples.Add(seconds / perLayer);
            }
        }
        samples.Sort();
        return samples.Count > 0 ? samples[samples.Count / 2] : double.NaN;
    }
}
