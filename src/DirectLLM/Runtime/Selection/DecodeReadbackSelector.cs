using DirectLLM.Gguf;
using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>How a mapped MoE decode layer's routing (ids, weights, normalized input, slot table, residual, status) reaches
/// the CPU (<see cref="DecodeReadbackPath"/>):
/// <list type="bullet">
/// <item><c>copies</c> (the default, prior and safe candidate): six copies into a READBACK heap.</item>
/// <item><c>direct</c>: the slot map's shader writes them into a write-back buffer in system memory
/// (<see cref="GpuBufferKind.HostReadback"/>). D3D12 allows the buffer on every architecture, but no document says how
/// well a driver runs shader writes to it, so it is only chosen once checked and measured faster. Never chosen on a
/// software adapter (WARP), nor on an integrated one without cache coherence, whose GPU does not snoop the CPU's caches;
/// the key forces it there.</item>
/// </list>
/// Check: <see cref="MoeReadback.Verify"/>, bit for bit, of <c>direct</c>. <c>copies</c> passes unchecked: it is what
/// every decode did before there was a choice, and a safe candidate that fails its check takes the GPU away. Workload: decode's chain with the sizes of Qwen3-30B-A3B
/// (top-8 of 128, 2048 floats each of input and residual): top-k, slot map and readback in one submission, a matvec in
/// place of the experts in the next, a spin on the first one's fence, and the CPU's reads. It is timed on the wall clock
/// (the copies cost recording and barriers besides the GPU's time), so both candidates pay the submissions and the
/// wait, and a CPU that reads the direct buffer slowly shows.</summary>
internal sealed unsafe class DecodeReadbackSelector : IKernelSelector
{
    public const string SelectorId = "decode-readback";

    public const string Copies = "copies", Direct = "direct";

    private const int Embd = 2048, Experts = 128, TopK = 8, Layers = 48;

    /// <summary>Output rows of the Q4_K matvec in place of a layer's experts (9 MiB).</summary>
    private const int MatVecRows = 8192;

    public string Id => SelectorId;

    public string Description =>
        "MoE decode with an expert cache: a layer's routing reaches the CPU through copies into a readback buffer, or written by the slot map's shader into system memory (direct)";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Copies, Direct];

    public string Safe => Copies;

    public IReadOnlyList<string> ShaderFiles { get; } = ["moe_map.hlsl", "moe_topk.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.1;

    public int SettledLoops => 0;

    public static DecodeReadbackPath ToPath(string candidate) => candidate switch
    {
        Copies => DecodeReadbackPath.Copies,
        Direct => DecodeReadbackPath.Direct,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate) => candidate != Direct ? null
        : caps.Software ? "the direct decode readback is not chosen on a software adapter (force it with decode-readback=direct)"
        : caps.Uma && !caps.CacheCoherentUma
            ? "the direct decode readback is not chosen on an integrated GPU without cache coherence (force it with decode-readback=direct)"
        : null;

    /// <summary>Forced, <c>direct</c> runs everywhere, so the WARP tests can run it: a load whose driver refuses the
    /// buffer copies (<see cref="GpuMoeShared.DirectRefused"/>).</summary>
    public string? ForceGate(DeviceCaps caps, string candidate) => null;

    public string Default(DeviceCaps caps) => Copies;

    public string Prior(DeviceCaps caps) => Copies;

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { DecodeReadback = ToPath(candidate) };

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) =>
        [new KernelSpec("moe_topk.hlsl"), candidate == Direct ? GpuKernels.MoeMapReadbackSpec : new KernelSpec("moe_map.hlsl")];

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        if (candidate == Copies)
        {
            return new CheckResult(true, 0, null);
        }
        GpuDevice d = context.Device;
        KernelPaths paths = context.PathsFor(this, candidate);
        string? wrong;
        try
        {
            wrong = MoeReadback.Verify(new GpuKernels(d, paths), paths.DecodeReadback);
        }
        catch (OutOfVideoMemoryException e) when (!d.IsLost && MoeReadback.RefusedByDriver(e))
        {
            wrong = e.Message; // rejected; any other failure throws and is tried again at a later load
        }
        d.Flush("calibration");
        return new CheckResult(wrong is null, wrong is null ? 0 : double.NaN, wrong);
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        KernelPaths paths = context.PathsFor(this, candidate);
        var kernels = new GpuKernels(d, paths);
        Workload w = context.Shared(SelectorId, () => new Workload(d));
        bool direct = paths.DecodeReadback == DecodeReadbackPath.Direct;
        MoeReadbackLayout layout = MoeReadbackLayout.For(TopK, 1, Embd, Layers, Embd, sequenced: direct);
        using GpuBuffer host = d.CreateBuffer(layout.Size,
            direct ? GpuBufferKind.HostReadback : GpuBufferKind.Readback, "calib-readback");
        var readback = new MoeReadback(host, layout);
        try
        {
            // The fastest pass of about a model's layers each: other work on the CPU only adds time to a chain like this.
            return AdaptiveTiming.SecondsPerRep(layers => AdaptiveTiming.CpuSeconds(() =>
            {
                for (int l = 0; l < layers; l++)
                {
                    w.Layer(d, kernels, readback, direct, l % Layers);
                }
                d.Wait(d.LastSubmittedFence);
            }), Layers, 15, AdaptiveTiming.Statistic.Best);
        }
        finally
        {
            d.Flush("calibration");
        }
    }

    /// <summary>The buffers of the timed chain, the same for both candidates.</summary>
    private sealed class Workload : IDisposable
    {
        private readonly CalibrationBuffers _owned = new();
        private readonly GpuBuffer _logits, _ids, _weights, _status, _map, _table, _norm, _hidden, _experts, _y;
        private readonly float[] _read = new float[2 * Embd];

        public Workload(GpuDevice d)
        {
            try
            {
                var rng = new Random(72);
                GpuBuffer Device(int words, string name) =>
                    _owned.Add(d.CreateBuffer((ulong)words * 4 + 64, GpuBufferKind.Device, name));
                _logits = _owned.Add(Buffer<float>(d, Floats(Experts, rng), "calib-readback-logits"));
                _ids = Device(TopK, "calib-readback-ids");
                _weights = Device(TopK, "calib-readback-weights");
                _status = _owned.Add(Buffer<uint>(d, new uint[Layers], "calib-readback-status"));
                _map = _owned.Add(Buffer<uint>(d, new uint[Layers * Experts], "calib-readback-map"));
                _table = Device(TopK, "calib-readback-table");
                _norm = _owned.Add(Buffer<float>(d, Floats(Embd, rng), "calib-readback-norm"));
                _hidden = _owned.Add(Buffer<float>(d, Floats(Embd, rng), "calib-readback-hidden"));
                _experts = _owned.Add(PatternWeights(d, GgmlType.Q4_K, Embd, MatVecRows, rng, "calib-readback-experts"));
                _y = Device(MatVecRows, "calib-readback-y");
            }
            catch
            {
                _owned.Dispose();
                throw;
            }
        }

        /// <summary>One layer of the chain: record, submit twice, wait for the first submission, read.</summary>
        public void Layer(GpuDevice d, GpuKernels k, MoeReadback readback, bool direct, int layer)
        {
            k.MoeTopK(_logits, _ids, _weights, 1, Experts, TopK, _status, layer);
            var sources = new MoeRouteSources(TopK, _ids.Slice(0, TopK * 4), _weights.Slice(0, TopK * 4), _status, layer)
            {
                Norm = _norm.Slice(0, Embd * 4),
                Table = _table.Slice(0, TopK * 4),
                Hidden = _hidden.Slice(0, Embd * 4),
            };
            if (direct)
            {
                k.MoeMapReadback(sources, _map, layer * Experts, Experts, _table, readback);
            }
            else
            {
                k.MoeMap(_ids, _map, layer * Experts, Experts, _table, TopK);
                readback.RecordCopies(d, sources);
            }
            ulong route = d.Submit("calibration decode-readback");
            k.MatVec(GgmlType.Q4_K, _experts, Embd, MatVecRows, _norm, _y);
            d.Submit("calibration decode-readback experts");
            d.WaitSpin(route);
            if (direct && !readback.Arrived())
            {
                throw new InvalidOperationException("a direct readback did not reach the CPU by its fence");
            }
            // Everything the CPU reads of a layer: the pairs, and the input and residual once each.
            uint sum = readback.Status[layer];
            for (int p = 0; p < TopK; p++)
            {
                sum += (uint)readback.Ids[p] + readback.Table[p] + BitConverter.SingleToUInt32Bits(readback.Weights[p]);
            }
            new ReadOnlySpan<float>(readback.Norm, Embd).CopyTo(_read);
            new ReadOnlySpan<float>(readback.Hidden, Embd).CopyTo(_read.AsSpan(Embd));
            _read[0] += sum & 1;
        }

        public void Dispose() => _owned.Dispose();
    }
}
