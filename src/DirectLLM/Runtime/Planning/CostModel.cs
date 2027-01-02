using System.Runtime.InteropServices;

namespace DirectLLM.Runtime;

/// <summary>Measured inputs of the planner's decode cost model (<see cref="PlacementSolver"/>). <see cref="Default"/>
/// holds the constants fitted on the dev machine (RX 6800, Ryzen 7 5700X); <see cref="CostCalibration.Measure"/>
/// replaces them with a quick measurement of this machine, cached on disk.</summary>
internal sealed record CostModel
{
    /// <summary>GPU weight read rate of the decode matvec kernels (bytes/s).</summary>
    public double VramBandwidth { get; init; } = 350e9;

    /// <summary>CPU weight read rate of the decode dot products with the configured threads (bytes/s).</summary>
    public double CpuBandwidth { get; init; } = 25e9;

    /// <summary>Host -> VRAM upload rate through the staging path (memcpy into write-combined memory + GPU copy).</summary>
    public double UploadBandwidth { get; init; } = 9e9;

    /// <summary>GPU copy rate from host-visible staging memory into VRAM (the GPU queue's share of an upload).</summary>
    public double CopyBandwidth { get; init; } = 9e9;

    /// <summary>CPU matmul throughput of a prefill batch (FLOP/s, Q4_K weights, 64 tokens, the configured threads);
    /// 0 = not measured (<see cref="DefaultCpuPrefillFlops"/>).</summary>
    public double CpuPrefillFlops { get; init; }

    /// <summary>Throughput of the routed experts a prefill batch computes on the CPU (FLOP/s, Q4_K experts of
    /// 2048 x 768, 16 rows each, read from RAM, the configured threads): <see cref="Cpu.CpuExpertCompute"/> runs other
    /// kernels than the matmul of <see cref="CpuPrefillFlops"/>. 0 = not measured (the prefill
    /// estimate then takes the matmul's rate). The estimate uses <see cref="PrefillConstants.CpuExpertShare"/> of
    /// it.</summary>
    public double CpuExpertFlops { get; init; }

    /// <summary>GPU GEMM throughput of a prefill batch (FLOP/s, Q4_K weights, 256 tokens); 0 = not measured
    /// (<see cref="DefaultGpuGemmFlops"/>).</summary>
    public double GpuGemmFlops { get; init; }

    /// <summary>Factor on <see cref="GpuGemmFlops"/> for the GEMM path a load runs (int8 or fp32, measured per adapter
    /// by the kernel calibration: <see cref="Selection.KernelChoices.GemmPathScale"/>); set when a plan resolves its
    /// kernel paths, never stored.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public double GpuGemmPathScale { get; init; } = 1;

    /// <summary>Seconds the decode readback a load runs saves per Cache-mode MoE layer against the copies the decode
    /// estimate was fitted to (the calibrated difference of the <c>decode-readback</c> candidates:
    /// <see cref="Selection.KernelChoices.ReadbackSavedSeconds"/>; 0 where it copies or was not timed); set when a plan
    /// resolves its kernel paths, never stored.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public double ReadbackSavedSeconds { get; init; }

    /// <summary>The prefill matmul rate of the path a load runs: <see cref="GpuGemmFlops"/> (or its default) times
    /// <see cref="GpuGemmPathScale"/>.</summary>
    public double GpuMatmulFlops => (GpuGemmFlops > 0 ? GpuGemmFlops : DefaultGpuGemmFlops) * GpuGemmPathScale;

    /// <summary>How far a timestamp region around one dispatch is from the dispatch's time measured over 32 in one
    /// region (relative, the median of 32 single regions); null when not measured (no GPU, a software adapter, an
    /// older calibration). Above <see cref="MaxSingleDispatchTimestampError"/> a single-dispatch region is not
    /// trusted: the read probe repeats its dispatches inside each region (<see cref="Gpu.ResidencyProbe"/>).</summary>
    public double? TimestampError { get; init; }

    /// <summary>Relative error up to which single-dispatch timestamp regions are trusted.</summary>
    public const double MaxSingleDispatchTimestampError = 0.2;

    /// <summary>Whether single-dispatch timestamp regions read right here (true when not measured, as assumed before).</summary>
    public bool SingleDispatchTimestamps => !(TimestampError > MaxSingleDispatchTimestampError);

    /// <summary>Assumed when <see cref="CpuPrefillFlops"/> was not measured: on the fast side of desktop CPUs (the
    /// dev machine's 8 cores measure ~0.4 TFLOP/s), so an unknown machine streams less rather than more.</summary>
    public const double DefaultCpuPrefillFlops = 0.6e12;

    /// <summary>Assumed when <see cref="GpuGemmFlops"/> was not measured: half the dev machine's ~10 TFLOP/s.</summary>
    public const double DefaultGpuGemmFlops = 5e12;

    /// <summary>Whether the prefill rates (<see cref="CpuPrefillFlops"/>, <see cref="GpuGemmFlops"/>) and the upload
    /// rate were measured on this machine.</summary>
    public bool PrefillCalibrated => Calibrated && CpuPrefillFlops > 0 && GpuGemmFlops > 0;

    /// <summary>Host round trip per cache-mode MoE layer (submit, wait for the routing, wake up).</summary>
    public double SyncSeconds { get; init; } = 0.25e-3;

    /// <summary>GPU cost of one small dependent dispatch (launch + barrier); decode runs a few dozen per layer whose
    /// work is far below the bandwidth cost. 0 = not modeled (the fitted defaults fold it into the rest).</summary>
    public double DispatchSeconds { get; init; }

    /// <summary>CPU cost of one Submit call (closing and executing a command list); 0 = not modeled.</summary>
    public double SubmitSeconds { get; init; }

    /// <summary>Fixed CPU cost per call of the CPU expert path (thread-pool jobs, quantization), and of a dense CPU layer's
    /// matmuls (<see cref="PlacementSolver.DenseCpuLayerCalls"/>). The default is the dev machine's (65 to 81 us
    /// measured).</summary>
    public double CpuCallSeconds { get; init; } = 70e-6;

    /// <summary>One row of a table read from the memory-mapped file on the forward path (Qwen4's n-gram embedding:
    /// 16 rows of 88 bytes a token, scattered over 13 GiB, so each can be a page the OS has to fetch). Not
    /// calibrated: 0.8-1.0 ms a token measured on Qwen4-35B-A3B decode (`ple.gather`, NVMe, the docs as text).</summary>
    public double MappedRowSeconds { get; init; } = 55e-6;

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

    /// <summary>The rate fields of a calibrated model that hold a default because their measurement gave no finite
    /// positive value, comma-separated ("UploadBandwidth, CopyBandwidth"); "" = everything was measured (the GPU
    /// fields of a calibration without a device are not listed: no plan without a GPU reads them). A string rather
    /// than a list keeps the record's value equality, which the cache round trip relies on.</summary>
    public string Unmeasured { get; init; } = "";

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
        (CpuPrefillFlops > 0 ? $", CPU prefill {CpuPrefillFlops / 1e9:F0} GFLOP/s" : "") +
        (CpuExpertFlops > 0 ? $", CPU experts {CpuExpertFlops / 1e9:F0} GFLOP/s" : "") +
        (GpuGemmFlops > 0 ? $", GPU GEMM {GpuGemmFlops / 1e12:F1} TFLOP/s" : "") +
        $", SSD {SsdSequentialBandwidth / 1e6:F0}/{SsdRandomBandwidth / 1e6:F0} MB/s seq/random" +
        (SsdVolume.Length > 0 ? $" ({(SsdVolumeName.Length > 0 ? SsdVolumeName : SsdVolume).TrimEnd('\\')})" : " (default)") +
        (Calibrated ? $" (calibrated {MeasuredUtc:yyyy-MM-dd}" + (Unmeasured.Length > 0 ? $"; defaults for {Unmeasured})" : ")")
            : " (defaults, not calibrated)");
}
