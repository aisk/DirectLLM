using System.Diagnostics;
using SharpGen.Runtime;
using Vortice.DirectML;

namespace DirectLLM.Gpu;

/// <summary>Prefill GEMMs through DirectML (<see cref="DmlLinear"/> graphs), for the weight formats DirectML reads
/// as they are stored: F16 and F32 matrices in the GGUF layout, and Q4_0 matrices stored planar
/// (<see cref="GpuKernels.Q4PlanarBytes"/>). On GPUs with matrix units the driver's metacommands can run these on
/// them, which the own HLSL cannot reach before shader model 6.10 (docs/decisions.md, "Matrix units"); the
/// <c>dml-gemm</c> and <c>dml-gemm-q4</c> kernel paths choose this by measurement, with and without the metacommands.
///
/// One graph per shape (format, metacommands on or off, rows, n_out, n_in), rows from <see cref="RowLadder"/>: a GEMM
/// of m rows runs as at most two passes, the largest rung that fits and then the smallest rung that covers the rest,
/// placed to end at the last row (rows are independent, so the overlap recomputes a few rows harmlessly). Each pass
/// reads its rows of X in place and writes into this instance's output scratch (fp32, rows x n_out); the caller copies
/// or adds the m rows into Y (<see cref="GpuKernels"/>, gemm_reduce.hlsl). GEMMs of more than <see cref="MaxRows"/>
/// rows run in chunks of at most that many.
///
/// All shapes share one execution temporary and one zero-point plane (all 8: Q4_0's offset), grown on demand with a
/// flush first. Binding sets are written on the CPU when bound and read by the GPU when the work runs, so a set is never
/// rebound while work using it may be in flight: each distinct binding keeps its own set, and running out flushes
/// first (as <see cref="DmlAttention"/> does). DirectML failures (COM errors of DirectML calls) surface as
/// <see cref="DmlGemmException"/>; the caller disables the instance with one warning, the own kernels run from then on,
/// and <see cref="Failed"/> lets the load record it for the next. A descriptor heap without room after releasing every
/// other shape is <see cref="DmlGemmException.Transient"/>: that GEMM runs on the own kernels, the next one tries
/// again. Device loss, running out of video memory, argument errors and failures of the flushes (work recorded
/// before, not DirectML's) propagate.</summary>
internal sealed class DmlGemm : IDisposable
{
    /// <summary>Rows of the compiled shapes, largest first.</summary>
    public static readonly int[] RowLadder = [512, 256, 128, 64, 32, 16, 8];

    public const int MaxRows = 512;

    /// <summary>Fewest rows a DirectML GEMM runs (the smallest rung).</summary>
    public const int MinRows = 8;

    /// <summary>Binding sets per compiled shape: one per (weight, row slice of X, output) a prefill records, so a
    /// model's layers bind once and are recorded again at every batch.</summary>
    public const int BindingSets = 128;

    /// <summary>Shapes kept compiled (least recently used ones are released beyond this).</summary>
    public const int MaxShapes = 64;

    /// <summary>Descriptors the device reserves for DirectML GEMMs beside DirectML attention's
    /// (<see cref="GpuDeviceOptions.DmlDescriptorCapacity"/>); beyond them shapes are released and rebuilt.</summary>
    public const int DescriptorCapacity = 65536;

    private readonly GpuDevice _device;
    private readonly Action<string>? _log;

    private readonly record struct ShapeKey(DmlWeightFormat Format, bool MetaCommands, int Rows, int N, int K);

    private sealed class Shaped(DmlOperator op)
    {
        public readonly DmlOperator Op = op;
        public readonly Dictionary<(GpuBufferRange W, GpuBufferRange S, GpuBufferRange X, GpuBufferRange O), int> Sets = new();
        public long LastUse;
    }

    private readonly Dictionary<ShapeKey, Shaped> _ops = new();
    private readonly HashSet<ShapeKey> _pinned = new();
    private GpuBuffer? _temporary, _output, _zeroPoints;
    private long _useClock;

    public DmlGemm(GpuDevice device, Action<string>? log = null)
    {
        if (!device.HasDml)
        {
            throw new InvalidOperationException("DirectML GEMMs need a device created with EnableDirectML");
        }
        _device = device;
        _log = log;
    }

    /// <summary>Called once when a DirectML failure disables the instance: the format of the GEMM that failed and the
    /// reason (the load records it in the calibration file, so the next load takes the own path).</summary>
    public Action<DmlWeightFormat, string>? Failed { get; set; }

    /// <summary>Why the instance stopped using DirectML (null while it runs).</summary>
    public string? DisabledReason { get; private set; }

    public int ShapesBuilt { get; private set; }

    public double BuildMilliseconds { get; private set; }

    /// <summary>DirectML dispatches recorded.</summary>
    public long Passes { get; private set; }

    /// <summary>Bytes of the output scratch, the shared temporary and the zero points allocated so far.</summary>
    public ulong AllocatedBytes => (_output?.Size ?? 0) + (_temporary?.Size ?? 0) + (_zeroPoints?.Size ?? 0);

    /// <summary>Why DirectML GEMMs of <paramref name="format"/> cannot run on the device of <paramref name="caps"/> (no DirectML
    /// device, or a feature level below the format's), or null when they can.</summary>
    public static string? Unsupported(DeviceCaps caps, DmlWeightFormat format)
    {
        if (caps.DirectMLFeatureLevel is not { } level)
        {
            return "the device has no DirectML device (DirectML.dll missing, or the load turned DirectML off)";
        }
        (int major, int minor) = DmlLinear.FeatureLevel(format);
        string[] parts = level.Split('.');
        bool ok = parts.Length == 2 && int.TryParse(parts[0], out int a) && int.TryParse(parts[1], out int b) &&
                  (a > major || a == major && b >= minor);
        return ok ? null : $"DirectML GEMMs of {format} need DirectML feature level {major}.{minor}; the device has {level}";
    }

    /// <summary>The passes of a GEMM of <paramref name="m"/> rows (<see cref="MinRows"/> to <see cref="MaxRows"/>):
    /// (first row, rows) of at most two rungs, the second ending at the last row.</summary>
    public static IReadOnlyList<(int Row0, int Rows)> PassPlan(int m)
    {
        if (m < MinRows || m > MaxRows)
        {
            throw new ArgumentOutOfRangeException(nameof(m), $"{m} rows; a DirectML GEMM pass covers {MinRows}..{MaxRows}");
        }
        int first = RowLadder.First(r => r <= m);
        int rest = m - first;
        if (rest == 0)
        {
            return [(0, first)];
        }
        int second = RowLadder.Last(r => r >= rest);
        return [(0, first), (m - second, second)];
    }

    /// <summary>Chunks of a GEMM of <paramref name="m"/> rows (at least <see cref="MinRows"/>): (first row, rows),
    /// each of <see cref="MinRows"/> to <see cref="MaxRows"/> rows, without overlap (each chunk's rows are added
    /// into Y once).</summary>
    public static IReadOnlyList<(int Row0, int Rows)> Chunks(int m)
    {
        if (m < MinRows)
        {
            throw new ArgumentOutOfRangeException(nameof(m));
        }
        var chunks = new List<(int, int)>();
        int r0 = 0;
        while (m - r0 > MaxRows)
        {
            int left = m - r0;
            int take = left - MaxRows < MinRows ? MaxRows / 2 : MaxRows;
            chunks.Add((r0, take));
            r0 += take;
        }
        chunks.Add((r0, m - r0));
        return chunks;
    }

    /// <summary>Whether a GEMM with these shapes and ranges can run here: rows at least
    /// <see cref="MinRows"/>, n_in a multiple of 32, n_out a multiple of 4 (output rows 16-byte aligned), every
    /// binding offset 16-byte aligned, and the instance not disabled.</summary>
    public bool Applies(int m, int nIn, int nOut, GpuBufferRange w, GpuBufferRange x) =>
        DisabledReason is null && m >= MinRows && nIn % DmlLinear.Block == 0 && nOut % 4 == 0 &&
        (w.Offset & 15) == 0 && (x.Offset & 15) == 0;

    /// <summary>Records <c>X[m, n_in] W^T</c> for <paramref name="m"/> rows (<see cref="MinRows"/> to
    /// <see cref="MaxRows"/>) of <paramref name="x"/> into the output scratch and returns its m x n_out floats.
    /// <paramref name="w"/>: the weight (for <see cref="DmlWeightFormat.Uint4Block32"/> the planar Q4_0 range: nibbles,
    /// then the scales at <see cref="GpuKernels.Q4PlanarScaleOffset"/>). Throws <see cref="DmlGemmException"/> on a
    /// DirectML failure.</summary>
    internal GpuBufferRange Record(DmlWeightFormat format, bool metaCommands, GpuBufferRange w, int nIn, int nOut,
        GpuBufferRange x, int m)
    {
        IReadOnlyList<(int Row0, int Rows)> passes = PassPlan(m);
        return Guard(() =>
        {
            _pinned.Clear();
            foreach ((_, int rows) in passes)
            {
                _pinned.Add(new ShapeKey(format, metaCommands, rows, nOut, nIn));
            }
            foreach (ShapeKey key in _pinned)
            {
                Get(key);
            }
            GpuBufferRange output = Output((ulong)m * (ulong)nOut * 4);
            (GpuBufferRange weight, GpuBufferRange scales, GpuBufferRange zeroPoints) = WeightInputs(format, w, nIn, nOut);
            foreach ((int row0, int rows) in passes)
            {
                Shaped shaped = _ops[new ShapeKey(format, metaCommands, rows, nOut, nIn)];
                shaped.LastUse = ++_useClock;
                GpuBufferRange xs = x.Slice((ulong)row0 * (ulong)nIn * 4, (ulong)rows * (ulong)nIn * 4);
                GpuBufferRange os = output.Slice((ulong)row0 * (ulong)nOut * 4, (ulong)rows * (ulong)nOut * 4);
                GpuBufferRange[] ins = DmlLinear.Inputs(format) switch
                {
                    2 => [xs, weight],
                    3 => [xs, weight, scales],
                    _ => [xs, weight, scales, zeroPoints],
                };
                var key = (weight, scales, xs, os);
                if (!shaped.Sets.TryGetValue(key, out int set))
                {
                    if (shaped.Sets.Count == shaped.Op.BindingSets)
                    {
                        // Out of sets: wait until nothing recorded so far runs, then start over.
                        Drain("dml gemm sets");
                        shaped.Sets.Clear();
                    }
                    set = shaped.Sets.Count;
                    shaped.Op.Bind(set, ins, [os]);
                    shaped.Sets[key] = set;
                }
                shaped.Op.Record(set, [.. ins, os]);
                Passes++;
            }
            return output.Slice(0, (ulong)m * (ulong)nOut * 4);
        });
    }

    /// <summary>The weight, scale and zero-point ranges of <paramref name="format"/> over <paramref name="w"/>.</summary>
    private (GpuBufferRange Weight, GpuBufferRange Scales, GpuBufferRange ZeroPoints) WeightInputs(
        DmlWeightFormat format, GpuBufferRange w, int nIn, int nOut)
    {
        GpuBufferRange weight = w.Slice(0, DmlLinear.WeightBytes(format, nOut, nIn));
        if (format is DmlWeightFormat.F16 or DmlWeightFormat.F32)
        {
            return (weight, default, default);
        }
        if (format != DmlWeightFormat.Uint4Block32)
        {
            throw new ArgumentException($"DirectML GEMM: {format} weights are not stored by the engine");
        }
        GpuBufferRange scales = w.Slice(GpuKernels.Q4PlanarScaleOffset(nIn, nOut), DmlLinear.ScaleBytes(format, nOut, nIn));
        ulong zp = DmlLinear.ZeroPointBytes(format, nOut, nIn);
        return (weight, scales, ZeroPoints(zp).Slice(0, zp));
    }

    /// <summary>The output scratch, grown to <paramref name="bytes"/> when smaller (after a flush: recorded passes may
    /// still write the old one, whose binding sets are dropped).</summary>
    private GpuBuffer Output(ulong bytes)
    {
        if (_output is null || _output.Size < bytes)
        {
            Replace(ref _output, bytes, "dml-gemm-out", null);
        }
        return _output!;
    }

    /// <summary>The zero-point plane: every nibble 8 (Q4_0's offset), grown like <see cref="Output"/>.</summary>
    private GpuBuffer ZeroPoints(ulong bytes)
    {
        if (_zeroPoints is null || _zeroPoints.Size < bytes)
        {
            Replace(ref _zeroPoints, bytes, "dml-gemm-zp", 0x88);
        }
        return _zeroPoints!;
    }

    private void Replace(ref GpuBuffer? buffer, ulong bytes, string name, byte? fill)
    {
        if (buffer is not null)
        {
            Drain("dml gemm " + name);
            foreach (Shaped s in _ops.Values)
            {
                s.Sets.Clear();
            }
            buffer.Dispose();
            buffer = null;
        }
        ulong size = (bytes + 255) & ~255UL;
        buffer = _device.CreateBuffer(size, GpuBufferKind.Device, name);
        if (fill is byte value)
        {
            byte[] data = new byte[size];
            Array.Fill(data, value);
            _device.Upload(buffer, data);
        }
    }

    /// <summary>Runs <paramref name="action"/>, turning DirectML-side failures (COM errors of DirectML calls, a
    /// descriptor heap still full after releasing the other shapes) into <see cref="DmlGemmException"/>. Device loss,
    /// running out of video memory, argument errors and failures of a flush (<see cref="Drain"/>) propagate
    /// unchanged.</summary>
    private T Guard<T>(Func<T> action)
    {
        try
        {
            return action();
        }
        catch (DrainException e)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(e.InnerException!);
            throw; // unreachable
        }
        catch (DmlDescriptorsExhaustedException e) when (!_device.IsLost)
        {
            throw new DmlGemmException(e, transient: true);
        }
        catch (SharpGenException e) when (!_device.IsLost)
        {
            throw new DmlGemmException(e, transient: false);
        }
    }

    /// <summary>A flush inside <see cref="Guard"/>: what it throws belongs to the work recorded before, never to
    /// DirectML, so it propagates as it is.</summary>
    private void Drain(string why)
    {
        try
        {
            _device.Flush(why);
        }
        catch (Exception e)
        {
            throw new DrainException(e);
        }
    }

    private sealed class DrainException(Exception inner) : Exception(inner.Message, inner);

    /// <summary>Stops using DirectML after <paramref name="error"/> in a GEMM of <paramref name="format"/>: logs one
    /// warning, releases the shapes and buffers (once the GPU is done with them) and calls <see cref="Failed"/>.</summary>
    internal void Disable(Exception error, DmlWeightFormat format)
    {
        if (DisabledReason is not null)
        {
            return;
        }
        DisabledReason = error.Message.Split('\n')[0].Trim();
        _log?.Invoke(format == DmlWeightFormat.Uint4Block32
            ? $"warning: DirectML GEMM failed ({DisabledReason}); the planar Q4_0 matrices now run their prefill as " +
              "matvecs, much slower, until the next load (which stores them as Q8_0 again)"
            : $"warning: DirectML GEMM failed ({DisabledReason}); using the own GEMM kernels");
        ReleaseAll();
        Failed?.Invoke(format, DisabledReason);
    }

    /// <summary>Releases every shape and buffer (each once the GPU no longer uses it).</summary>
    private void ReleaseAll()
    {
        _pinned.Clear();
        EvictAll();
        _temporary?.Dispose();
        _output?.Dispose();
        _zeroPoints?.Dispose();
        (_temporary, _output, _zeroPoints) = (null, null, null);
    }

    private Shaped Get(ShapeKey key)
    {
        if (_ops.TryGetValue(key, out Shaped? shaped))
        {
            shaped.LastUse = ++_useClock;
            return shaped;
        }
        long t0 = Stopwatch.GetTimestamp();
        EvictBeyond(MaxShapes - 1);
        IDMLCompiledOperator compiled = DmlLinear.Compile(_device.Dml, key.Rows, key.N, key.K, key.Format, fp32Io: true,
            key.MetaCommands ? ExecutionFlags.None : ExecutionFlags.DisableMetaCommands);
        int inputs = DmlLinear.Inputs(key.Format);
        DmlOperator op;
        try
        {
            try
            {
                op = new DmlOperator(_device, compiled, inputs, BindingSets, sharedTemporary: true,
                    initializeInOpenList: true);
            }
            catch (DmlDescriptorsExhaustedException) when (!_device.IsLost && Evictable > 0)
            {
                // Descriptor heap exhausted: release every cached shape but the pinned ones once the GPU is done with
                // them, then retry once (a second exhaustion is transient for this GEMM).
                EvictBeyond(0);
                Drain("dml gemm descriptors");
                op = new DmlOperator(_device, compiled, inputs, BindingSets, sharedTemporary: true,
                    initializeInOpenList: true);
            }
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
        if (_temporary is null || _temporary.Size < op.ExecutionTemporaryBytes)
        {
            // Rebinding the temporary rewrites descriptors of work that may be in flight: drain first.
            try
            {
                if (_temporary is not null)
                {
                    Drain("dml gemm temporary");
                    _temporary.Dispose();
                    _temporary = null;
                }
                _temporary = _device.CreateBuffer(Math.Max((op.ExecutionTemporaryBytes + 255) & ~255UL, 256),
                    GpuBufferKind.Device, "dml-gemm-temp");
            }
            catch
            {
                op.Dispose();
                EvictAll();
                throw;
            }
            foreach (Shaped o in _ops.Values)
            {
                o.Op.BindTemporary(_temporary);
            }
        }
        op.BindTemporary(_temporary);
        shaped = new Shaped(op) { LastUse = ++_useClock };
        _ops[key] = shaped;
        ShapesBuilt++;
        double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        BuildMilliseconds += ms;
        Cpu.CpuProfiler.Add("dml-gemm.build", ms);
        return shaped;
    }

    /// <summary>Compiled shapes that are not pinned.</summary>
    private int Evictable => _ops.Keys.Count(k => !_pinned.Contains(k));

    /// <summary>Releases the least recently used shapes that are not pinned until at most <paramref name="keep"/>
    /// remain. Descriptors return to the heap once the GPU no longer uses them.</summary>
    private void EvictBeyond(int keep)
    {
        while (_ops.Count > keep)
        {
            KeyValuePair<ShapeKey, Shaped>[] candidates = _ops.Where(p => !_pinned.Contains(p.Key)).ToArray();
            if (candidates.Length == 0)
            {
                return;
            }
            KeyValuePair<ShapeKey, Shaped> oldest = candidates.MinBy(p => p.Value.LastUse);
            oldest.Value.Op.Dispose();
            _ops.Remove(oldest.Key);
        }
    }

    private void EvictAll()
    {
        foreach (Shaped s in _ops.Values)
        {
            s.Op.Dispose();
        }
        _ops.Clear();
    }

    public void Dispose() => ReleaseAll();

    /// <summary>VRAM a load reserves for the DirectML GEMMs of a model whose widest matrix side is
    /// <paramref name="maxWidth"/> and largest matrix <paramref name="maxElements"/> (the plan's estimate; the instance
    /// grows its buffers as the shapes it meets need): the output scratch (<see cref="MaxRows"/> fp32 rows), the
    /// graph's fp16 copies of X and Y, and with <paramref name="dequantize"/> the fp16 weights Dequantize writes when
    /// the driver does not fuse it into the GEMM, plus the zero points.</summary>
    public static ulong EstimateBytes(int maxWidth, long maxElements, bool dequantize)
    {
        ulong rows = MaxRows, w = (ulong)maxWidth, e = (ulong)maxElements;
        ulong bytes = rows * w * 4 + rows * w * 2 * 2;
        if (dequantize)
        {
            bytes += e * 2 + e / 64;
        }
        return bytes;
    }
}

/// <summary>A DirectML failure of <see cref="DmlGemm"/> (operator creation, compile, initialization, descriptors): the
/// caller falls back to the own GEMM kernels, for this GEMM only when <see cref="Transient"/> (descriptors), else
/// from then on.</summary>
internal sealed class DmlGemmException(Exception inner, bool transient) : Exception(inner.Message, inner)
{
    public bool Transient { get; } = transient;
}
