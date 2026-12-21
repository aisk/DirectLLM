using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The weight-reading steps of a CPU layer in forward order (<see cref="CpuBackend.PrefetchNext"/>).</summary>
internal enum CpuStep
{
    /// <summary>Attention q, k, v.</summary>
    AttnIn,

    /// <summary>Attention output.</summary>
    AttnOut,

    /// <summary>FFN gate and up, or the MoE router.</summary>
    FfnIn,

    /// <summary>FFN down (none for MoE: the routed experts are known only after the router).</summary>
    FfnOut,
}

/// <summary>State shared by the CPU blocks of one model: the worker pool, the matmul activation buffer and scratch.
/// Blocks run one at a time, so one set of scratch buffers serves every layer.</summary>
internal sealed unsafe class CpuBackend : IDisposable
{
    public ModelConfig Config { get; }
    public CpuThreadPool Pool { get; }
    public CpuMatMul MatMul { get; }

    private readonly Dictionary<string, NativeBuffer> _scratch = new();
    private readonly Dictionary<(int Layer, CpuStep Step), WeightRef[]> _steps = new();
    private readonly NativeBuffer _rope = new();
    private int _ropePos0 = -1, _ropeCount;

    /// <param name="tuning">The CPU kernels' switches (default: <see cref="CpuTuning.Default"/>).</param>
    /// <param name="attention">The attention switches the engine's GPU backend shares (default:
    /// <see cref="AttentionTuning.Default"/>).</param>
    public CpuBackend(ModelConfig config, int threads, CpuTuning? tuning = null, AttentionTuning? attention = null)
    {
        Config = config;
        Tuning = tuning ?? CpuTuning.Default;
        Attention = attention ?? AttentionTuning.Default;
        Pool = new CpuThreadPool(threads, Tuning.PinCores);
        MatMul = new CpuMatMul(Pool);
    }

    public CpuTuning Tuning { get; }
    public AttentionTuning Attention { get; }

    /// <summary>The model's LoRA adapters (null: none): the matmuls add the terms of the matrices they target
    /// (<see cref="CpuMatMul.Lora"/>), the embedding and the expert compute theirs.</summary>
    public Adapters.LoraSet? Lora
    {
        get => MatMul.Lora;
        init => MatMul.Lora = value;
    }

    /// <summary>The routing trace the MoE layers write to (debug key route-trace; null: none). The engine owns it.</summary>
    public RouteTraceWriter? RouteTrace { get; init; }

    /// <summary>Most bytes queued for idle prefetch at once: half the last-level cache, so the prefetched weights
    /// survive until their step streams the rest.</summary>
    public static long PrefetchBudget { get; } = (CpuTopology.LastLevelCacheBytes() ?? 8 << 20) / 2;

    /// <summary>Registers the weights a block reads in <paramref name="step"/> of <paramref name="layer"/>.</summary>
    public void RegisterStep(int layer, CpuStep step, params WeightRef[] weights) => _steps[(layer, step)] = weights;

    /// <summary>Decode, before <paramref name="layer"/> runs <paramref name="step"/>: queues the weights of the next
    /// registered step (in this layer, else the first of the next layer) for idle prefetch, replacing the queue.</summary>
    public void PrefetchNext(int layer, CpuStep step)
    {
        if (!Tuning.IdlePrefetch)
        {
            return;
        }
        Pool.ClearPrefetch();
        for (int l = layer; l <= layer + 1; l++)
        {
            for (CpuStep s = l == layer ? step + 1 : CpuStep.AttnIn; s <= CpuStep.FfnOut; s++)
            {
                if (_steps.TryGetValue((l, s), out WeightRef[]? weights))
                {
                    long budget = PrefetchBudget;
                    foreach (WeightRef w in weights)
                    {
                        long bytes = Math.Min(w.ByteSize, budget);
                        Pool.QueuePrefetch(w.Data, bytes);
                        budget -= bytes;
                    }
                    return;
                }
            }
        }
    }

    /// <summary>A named scratch buffer of at least <paramref name="floats"/> floats.</summary>
    public float* Scratch(string name, long floats)
    {
        if (!_scratch.TryGetValue(name, out NativeBuffer? b))
        {
            b = new NativeBuffer();
            _scratch[name] = b;
        }
        return (float*)b.EnsureCapacity(Math.Max(1, floats) * sizeof(float));
    }

    /// <summary>RoPE cos/sin tables for positions [pos0, pos0 + n): [n x headDim] (cos, sin interleaved per pair).
    /// Cached across the layers of one forward pass.</summary>
    public float* RopeTable(int pos0, int n)
    {
        int dims = Config.RopeDims;
        if (pos0 != _ropePos0 || n > _ropeCount)
        {
            float* t = (float*)_rope.EnsureCapacity((long)n * dims * sizeof(float));
            for (int i = 0; i < n; i++)
            {
                CpuOps.RopeCache(pos0 + i, dims, Config.RopeFreqBase, t + (long)i * dims, Config.RopeFreqFactors);
            }
            _ropePos0 = pos0;
            _ropeCount = n;
            _ropePositions = [];
        }
        return _rope.Floats;
    }

    private int[] _ropePositions = [];

    /// <summary>The RoPE table of a batch: <see cref="RopeTable(int, int)"/> at its slots, or for its M-RoPE
    /// positions (<see cref="BlockContext.Positions"/>) when it has them. Cached across the layers of one pass.</summary>
    public float* RopeTable(in BlockContext ctx, int n)
    {
        ReadOnlySpan<int> positions = ctx.Positions.Span;
        if (positions.IsEmpty)
        {
            return RopeTable(ctx.Pos0, n);
        }
        int dims = Config.RopeDims;
        if (!positions.Slice(0, n * 3).SequenceEqual(_ropePositions))
        {
            int[] sections = Config.RopeSections
                ?? throw new NotSupportedException($"{Config.Architecture} has no M-RoPE sections for image positions");
            float* t = (float*)_rope.EnsureCapacity((long)n * dims * sizeof(float));
            for (int i = 0; i < n; i++)
            {
                CpuOps.MRopeCache(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2], dims, Config.RopeFreqBase,
                    sections, t + (long)i * dims);
            }
            _ropePositions = positions.Slice(0, n * 3).ToArray();
            _ropePos0 = -1;
        }
        return _rope.Floats;
    }

    public void Dispose()
    {
        Pool.Dispose();
        MatMul.Dispose();
        _rope.Dispose();
        foreach (NativeBuffer b in _scratch.Values)
        {
            b.Dispose();
        }
    }
}
