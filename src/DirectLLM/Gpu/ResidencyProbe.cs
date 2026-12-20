namespace DirectLLM.Gpu;

/// <summary>Finds where a buffer physically lives by timing a GPU read of it (probe_read.hlsl): VRAM reads at
/// hundreds of GB/s, a buffer Windows demoted to system memory is read over PCIe at about 10-25 GB/s. No Windows API
/// reports placement per buffer (docs/design-memory.md 2.2), so this is the per-buffer answer.
///
/// Each range is read in two windows of <see cref="WindowBytes"/> (its start and its end, so a partly placed
/// buffer shows too), once per round in one submission, and the median of the rounds is kept: another process's GPU
/// work can stretch a dispatch, and a timestamp region can come out short (docs/decisions.md, "Timing"). The windows
/// move each round, so the 128 MiB last-level cache of the RX 6800 does not serve a repeat.</summary>
internal sealed class ResidencyProbe : IDisposable
{
    /// <summary>Bytes read per window; two windows per range.</summary>
    public const ulong WindowBytes = 16UL << 20;

    /// <summary>Rounds per measurement (the median is kept).</summary>
    public const int Rounds = 3;

    /// <summary>A read slower than this is system memory: PCIe 4.0 x16 reaches about 25 GB/s, PCIe 5.0 about 50,
    /// while the RX 6800's VRAM reads at 350-500 GB/s (<see cref="Runtime.CostModel.VramBandwidth"/>).</summary>
    public const double MaxSystemMemoryBandwidth = 60e9;

    private const uint Threads = 256 * 512;

    private readonly GpuDevice _device;
    private readonly GpuBuffer _result;
    private readonly int _dispatches;

    /// <param name="dispatchesPerRegion">Times each range's read runs inside its timestamp region: 1 where a
    /// single-dispatch region reads right (<see cref="Runtime.CostModel.SingleDispatchTimestamps"/>), more where the
    /// calibration found it off, so the region's error is spread over several reads.</param>
    public ResidencyProbe(GpuDevice device, int dispatchesPerRegion = 1)
    {
        _device = device;
        _dispatches = Math.Max(1, dispatchesPerRegion);
        _result = device.CreateBuffer(16, GpuBufferKind.Device, "residency-probe");
    }

    /// <summary>Reads per region where single-dispatch regions are not trusted.</summary>
    public const int UntrustedDispatchesPerRegion = 4;

    /// <summary>The bandwidth below which a range counts as demoted: <see cref="MaxSystemMemoryBandwidth"/>, or a
    /// quarter of <paramref name="vramBandwidth"/> on a card whose VRAM is slower than 240 GB/s.</summary>
    public static double DemotedBelow(double vramBandwidth) => Math.Min(MaxSystemMemoryBandwidth, vramBandwidth / 4);

    /// <summary>Read bandwidth (bytes/s) of each range, median of <see cref="Rounds"/> rounds. Submits the open
    /// list and waits. A range shorter than two windows is read whole (twice).</summary>
    public double[] MeasureReadBandwidth(IReadOnlyList<GpuBufferRange> ranges)
    {
        var samples = new double[ranges.Count][];
        for (int i = 0; i < ranges.Count; i++)
        {
            samples[i] = new double[Rounds];
        }
        ComputeKernel kernel = _device.GetKernel("probe_read.hlsl");
        var names = new string[ranges.Count];
        for (int i = 0; i < ranges.Count; i++)
        {
            names[i] = "probe_read " + i;
        }
        // Timestamp regions are collected per submission: one submission per round keeps them few.
        for (int round = 0; round < Rounds; round++)
        {
            var bytes = new ulong[ranges.Count];
            for (int i = 0; i < ranges.Count; i++)
            {
                using (_device.Time(names[i]))
                {
                    // Each repeat reads other windows, so a last-level cache cannot serve it from the previous one.
                    for (int r = 0; r < _dispatches; r++)
                    {
                        (GpuBufferRange a, GpuBufferRange b) = Windows(ranges[i], round * _dispatches + r);
                        uint count = (uint)(a.Length / 16);
                        bytes[i] += 2 * a.Length;
                        _device.Dispatch(kernel, Math.Min(Threads / 256, (count + 255) / 256), 1, 1, [count, Threads],
                            [a, b], [_result]);
                    }
                }
            }
            IReadOnlyList<GpuTiming> timings = _device.ExecuteAndWait("residency probe");
            for (int i = 0; i < ranges.Count; i++)
            {
                double ms = timings.FirstOrDefault(t => t.Name == names[i]).Milliseconds;
                samples[i][round] = ms > 0 ? bytes[i] / (ms / 1000) : double.PositiveInfinity;
            }
        }
        return samples.Select(s => s.Order().ElementAt(Rounds / 2)).ToArray();
    }

    /// <summary>The two windows of <paramref name="range"/> read in round <paramref name="round"/>: from the start
    /// and from the end, moved inward by a window per round while the range is long enough.</summary>
    private static (GpuBufferRange A, GpuBufferRange B) Windows(GpuBufferRange range, int round)
    {
        ulong len = range.Length & ~15UL;
        ulong w = Math.Min(WindowBytes, len);
        ulong shift = len >= 2 * (ulong)(round + 1) * w ? (ulong)round * w : 0;
        return (range.Slice(shift, w), range.Slice(len - w - shift, w));
    }

    public void Dispose() => _result.Dispose();
}
