using System.Diagnostics;
using System.Runtime.InteropServices;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>Where a load puts its weights (the weight arena and resident experts, <see cref="GpuBackend.WeightKind"/>):
/// <list type="bullet">
/// <item><c>staging</c> (the default, prior and safe candidate): device memory (a default heap), filled through
/// write-combined staging buffers and GPU copies. On a discrete card the only candidate.</item>
/// <item><c>direct</c>: on a UMA adapter (an integrated GPU, whose "video memory" is system RAM) a CPU-visible
/// custom heap in system memory (<see cref="WeightBuffers.DirectKind"/>: write-back pages where the adapter is cache
/// coherent, write-combined ones otherwise), filled in place with no staging buffer and no GPU copy: by a memcpy from
/// the memory map, or with RAM tight by unbuffered reads of the file through the reader's bounce buffers (no page
/// cache copy; <see cref="ModelBuilder.ReadsUnbuffered"/>). The kernels read it directly. Never chosen on a software
/// adapter (WARP), where the key still forces it.</item>
/// </list>
/// A driver may place a custom heap where the GPU reads it slower than a default heap, so the choice is timed: the
/// workload is a load of 243 MiB of Q4_K weights from memory into a fresh buffer of the candidate's kind (creation,
/// upload, wait: the memory-map path with the file cached; a cold load reads the disk with either candidate),
/// then <see cref="DecodePasses"/> decode matvecs over all of them, the second part from the measured time of one
/// pass. The matvecs dominate (a model is decoded far more often than it is loaded), so a direct path that loads 2x
/// faster but reads 5% slower loses. Check: a 1024 x 96 Q4_K matrix uploaded into a buffer of the candidate's kind
/// must read back byte for byte and give the fp64 matvec.
///
/// A third candidate fits here when it lands: the GPU upload heap on discrete cards with resizable BAR (hw-paths plan
/// S11), gated on <see cref="DeviceCaps.GpuUploadHeap"/>.</summary>
internal sealed unsafe class WeightBufferSelector : IKernelSelector
{
    public const string SelectorId = "weight-buffers";

    public const string Staging = "staging", Direct = "direct";

    /// <summary>Decode passes over the weights the workload counts per load.</summary>
    public const int DecodePasses = 64;

    /// <summary>Matrices of the timed workload: 9 x 4096 x 12288 in Q4_K, 243 MiB.</summary>
    private const int Matrices = 9, NIn = 4096, NOut = 12288;

    private const int CheckIn = 1024, CheckOut = 96;

    public string Id => SelectorId;

    public string Description =>
        "weight buffers: staging (device memory filled through staging copies) or direct (on UMA adapters, system memory the GPU reads, filled in place)";

    public string Version => "2";

    public IReadOnlyList<string> Candidates { get; } = [Staging, Direct];

    public string Safe => Staging;

    public IReadOnlyList<string> ShaderFiles { get; } = ["matvec_q4_k.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 1.5;

    /// <summary>Direct needs a UMA adapter, and not a software one: WARP reports UMA, but its "GPU" is the CPU, and a
    /// calibration there must not pick a path for a GPU it does not have.</summary>
    public string? Gate(DeviceCaps caps, string candidate) =>
        ForceGate(caps, candidate) ?? (candidate == Direct && caps.Software
            ? "direct weight buffers are not chosen on a software adapter (force them with kernel=weight-buffers:direct)"
            : null);

    /// <summary>Forced (<c>kernel=weight-buffers:direct</c>) direct only needs UMA, so the WARP tests can run it.</summary>
    public string? ForceGate(DeviceCaps caps, string candidate) =>
        candidate == Direct && !caps.Uma
            ? "direct weight buffers need a UMA adapter (an integrated GPU); this one has its own video memory"
            : null;

    public string Default(DeviceCaps caps) => Staging;

    /// <summary>Staging everywhere until measured: what the engine did before, and a custom heap's GPU read speed is a
    /// driver's choice.</summary>
    public string Prior(DeviceCaps caps) => Staging;

    /// <summary>The buffer kind of <paramref name="candidate"/> on a device with <paramref name="caps"/>.</summary>
    public static GpuBufferKind KindOf(string candidate, DeviceCaps caps) => candidate switch
    {
        Staging => GpuBufferKind.Device,
        Direct => WeightBuffers.DirectKind(caps),
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { WeightKind = KindOf(candidate, caps) };

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) => [];

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuBufferKind kind = context.PathsFor(this, candidate).WeightKind;
        var rng = new Random(61);
        ulong bytes = GpuKernels.WeightBytes(GgmlType.Q4_K, CheckIn, CheckOut);
        byte[] w = new byte[bytes];
        fixed (byte* p = w)
        {
            FillQ4K(p, (long)bytes, rng);
        }
        float[] x = Floats(CheckIn, rng);
        using GpuBuffer wb = d.CreateWeightBuffer(bytes + GpuKernels.WeightTailPadding + 12, kind, "calib-wb-w");
        using GpuBuffer xb = Buffer<float>(d, x, "calib-wb-x");
        using GpuBuffer yb = d.CreateBuffer((ulong)CheckOut * 4 + 64, GpuBufferKind.Device, "calib-wb-y");
        d.Upload(wb, w.AsSpan());
        byte[] back = new byte[bytes];
        d.Readback(wb, back.AsSpan());
        if (!back.AsSpan().SequenceEqual(w))
        {
            return new CheckResult(false, double.NaN, $"wrong result: a {kind} buffer did not read back the bytes written");
        }
        new GpuKernels(d).MatVec(GgmlType.Q4_K, wb, CheckIn, CheckOut, xb, yb);
        float[] y = Read(d, yb, CheckOut);
        var expected = new double[CheckOut];
        long rowBytes = GgmlTypeInfo.RowSize(GgmlType.Q4_K, CheckIn);
        var row = new float[CheckIn];
        fixed (byte* p = w)
        fixed (float* r = row)
        {
            for (int o = 0; o < CheckOut; o++)
            {
                Quant.Dequant.Row(GgmlType.Q4_K, p + o * rowBytes, r, CheckIn);
                double s = 0;
                for (int i = 0; i < CheckIn; i++)
                {
                    s += (double)r[i] * x[i];
                }
                expected[o] = s;
            }
        }
        d.Flush("calibration");
        return CheckResult.Within(RelError(y, expected), 1e-5, $"matvec over a {kind} buffer");
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuBufferKind kind = context.PathsFor(this, candidate).WeightKind;
        ulong matrix = GpuKernels.WeightBytes(GgmlType.Q4_K, NIn, NOut);
        ulong total = matrix * Matrices;
        byte* src = (byte*)NativeMemory.AlignedAlloc((nuint)total, 4096);
        GpuBuffer? weights = null;
        GpuBuffer? x = null, y = null;
        try
        {
            FillPattern(src, (long)total);
            // The load: a fresh buffer (its pages committed), the upload, and the wait for it; the faster of two.
            double load = double.PositiveInfinity;
            for (int run = 0; run < 2; run++)
            {
                context.Cancellation.ThrowIfCancellationRequested();
                weights?.Dispose();
                weights = null;
                d.Flush("calibration");
                long t0 = Stopwatch.GetTimestamp();
                weights = d.CreateWeightBuffer(total + 256, kind, "calib-wb-load");
                d.Wait(d.Upload(weights.Slice(0, total), src, total));
                load = Math.Min(load, Stopwatch.GetElapsedTime(t0).TotalSeconds);
            }
            x = d.CreateBuffer((ulong)NIn * 4, GpuBufferKind.Device, "calib-wb-x");
            d.Upload(x, Enumerable.Range(0, NIn).Select(i => (float)Math.Sin(i)).ToArray().AsSpan());
            y = d.CreateBuffer((ulong)NOut * 4, GpuBufferKind.Device, "calib-wb-y");
            var kernels = new GpuKernels(d);
            GpuBuffer w = weights!, xb = x, yb = y;
            // One unit and one submission per matrix (no submission holds the whole pass, which on a slow
            // integrated GPU could near Windows' 2 s TDR); the median of up to 7 passes.
            double pass = AdaptiveTiming.SecondsPerPass((first, count) =>
            {
                double seconds = 0;
                for (int i = first; i < first + count; i++)
                {
                    int m = i;
                    seconds += AdaptiveTiming.GpuSeconds(d, "calibration weight-buffers matvec", () =>
                        kernels.MatVec(GgmlType.Q4_K, w.Slice((ulong)m * matrix, matrix + GpuKernels.WeightTailPadding),
                            NIn, NOut, xb, yb));
                }
                return seconds;
            }, Matrices, 1.0 / Matrices, 7, AdaptiveTiming.Statistic.Median);
            double seconds = load + DecodePasses * pass;
            return double.IsFinite(seconds) && seconds > 0 ? seconds : double.NaN;
        }
        finally
        {
            weights?.Dispose();
            x?.Dispose();
            y?.Dispose();
            d.Flush("calibration");
            NativeMemory.AlignedFree(src);
        }
    }

    /// <summary>Random Q4_K blocks with finite scales (d = dmin = 1/16).</summary>
    private static void FillQ4K(byte* p, long bytes, Random rng)
    {
        rng.NextBytes(new Span<byte>(p, checked((int)bytes)));
        for (long b = 0; b + 144 <= bytes; b += 144)
        {
            *(ushort*)(p + b) = 0x2C00;
            *(ushort*)(p + b + 2) = 0x2C00;
        }
    }

    /// <summary>Q4_K blocks over <paramref name="bytes"/> (a multiple of 144): 1 MiB of random blocks, repeated.</summary>
    private static void FillPattern(byte* p, long bytes)
    {
        long head = Math.Min(bytes, 144L * 7282);
        FillQ4K(p, head, new Random(62));
        for (long o = head; o < bytes; o += head)
        {
            long n = Math.Min(head, bytes - o);
            System.Buffer.MemoryCopy(p, p + o, n, n);
        }
    }
}
