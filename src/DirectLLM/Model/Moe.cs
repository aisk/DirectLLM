using DirectLLM.Gguf;

namespace DirectLLM.Model;

/// <summary>Qwen3 MoE routing, shared by every device: softmax over all experts, top-k, renormalized weights.
/// Pair p = t * k + j is the j-th selected expert of token t (selection order: descending probability, lowest
/// expert id first on ties).</summary>
public static unsafe class MoeRouting
{
    /// <summary>Smallest renormalization denominator (llama.cpp clamps the weight sum to 2^-14).</summary>
    public const float MinWeightSum = 6.103515625e-5f;

    /// <summary>Routes <paramref name="n"/> tokens: <paramref name="logits"/> [n x nExp] are turned into
    /// probabilities in place; <paramref name="ids"/> and <paramref name="weights"/> receive [n x k]. Throws
    /// <see cref="NonFiniteRouterLogitsException"/> when a logit is NaN or infinite (the selection would be
    /// meaningless and the layer's output NaN anyway).</summary>
    public static void Route(float* logits, int n, int nExp, int k, Span<int> ids, Span<float> weights, int layer = -1)
    {
        if (k <= 0 || k > nExp || ids.Length < n * k || weights.Length < n * k)
        {
            throw new ArgumentException($"route: {n} tokens, top-{k} of {nExp}");
        }
        for (int t = 0; t < n; t++)
        {
            float* l = logits + (long)t * nExp;
            for (int e = 0; e < nExp; e++)
            {
                if (!float.IsFinite(l[e]))
                {
                    throw new NonFiniteRouterLogitsException(layer, t, l[e]);
                }
            }
            Cpu.CpuOps.Softmax(l, nExp);
            Span<int> tid = ids.Slice(t * k, k);
            Span<float> tw = weights.Slice(t * k, k);
            float sum = 0;
            for (int j = 0; j < k; j++)
            {
                int best = -1;
                for (int e = 0; e < nExp; e++)
                {
                    if ((best < 0 || l[e] > l[best]) && tid[..j].IndexOf(e) < 0)
                    {
                        best = e;
                    }
                }
                tid[j] = best;
                tw[j] = l[best];
                sum += l[best];
            }
            sum = MathF.Max(sum, MinWeightSum);
            for (int j = 0; j < k; j++)
            {
                tw[j] /= sum;
            }
        }
    }
}

/// <summary>The MoE router produced a NaN or infinite logit: the activations diverged (or the weights are broken),
/// so the forward pass is stopped instead of routing every token to arbitrary experts.</summary>
public sealed class NonFiniteRouterLogitsException(int layer, int token, float value) : InvalidOperationException(
    $"{(layer >= 0 ? $"blk.{layer}" : "MoE layer")}: the expert router produced a non-finite logit" +
    $"{(token >= 0 ? $" ({value} for token {token} of the batch)" : "")}; the activations diverged, the forward pass " +
    "was stopped")
{
    public int Layer { get; } = layer;
}

/// <summary>The per-layer execution plan of a routed batch: the distinct experts that were selected and, per
/// expert, the pairs (token, slot) that use it, so each expert's weights are read once per batch (prefill dedupe).
/// Buffers are reused across calls; <see cref="Build"/> allocates only when the batch grows.</summary>
public sealed class MoePlan
{
    private int[] _pairExpert = [];
    private int[] _start = [];
    private int[] _order = [];
    private int[] _experts = [];
    private int[] _fill = [];
    private bool[] _planned = [];

    /// <summary>Tokens and experts per token of the planned batch.</summary>
    public int Tokens { get; private set; }

    public int TopK { get; private set; }

    public int ExpertCount { get; private set; }

    /// <summary>Pairs in the batch (Tokens * TopK), including pairs excluded by a filter.</summary>
    public int Pairs => Tokens * TopK;

    /// <summary>Distinct planned experts, ascending.</summary>
    public ReadOnlySpan<int> Experts => _experts.AsSpan(0, DistinctCount);

    public int DistinctCount { get; private set; }

    /// <summary>Planned pairs grouped per expert (ascending expert, pairs in order within an expert).</summary>
    public ReadOnlySpan<int> Order => _order.AsSpan(0, PlannedPairs);

    /// <summary>Number of pairs in <see cref="Order"/>.</summary>
    public int PlannedPairs { get; private set; }

    /// <summary>Expert id per pair [Pairs] as routed.</summary>
    public ReadOnlySpan<int> PairExpert => _pairExpert.AsSpan(0, Pairs);

    /// <summary>Whether pair <paramref name="pair"/> is in the plan (its expert passed the filter).</summary>
    public bool IsPlanned(int pair) => _planned[pair];

    /// <summary>The pairs of the i-th distinct expert, as a range of <see cref="Order"/>.</summary>
    public (int Start, int Count) PairsOf(int distinctIndex) =>
        (_start[_experts[distinctIndex]], _start[_experts[distinctIndex] + 1] - _start[_experts[distinctIndex]]);

    /// <summary>Plans a routed batch. <paramref name="include"/>, when given, selects which experts to plan
    /// (pairs of other experts are left out of <see cref="Order"/> and <see cref="Experts"/>).</summary>
    public void Build(ReadOnlySpan<int> ids, int tokens, int k, int nExp, Func<int, bool>? include = null)
    {
        int pairs = tokens * k;
        if (ids.Length < pairs)
        {
            throw new ArgumentException("ids too short");
        }
        Tokens = tokens;
        TopK = k;
        ExpertCount = nExp;
        if (_pairExpert.Length < pairs)
        {
            _pairExpert = new int[pairs];
            _order = new int[pairs];
            _planned = new bool[pairs];
        }
        if (_start.Length < nExp + 1)
        {
            _start = new int[nExp + 1];
            _fill = new int[nExp + 1];
            _experts = new int[nExp];
        }
        Array.Clear(_start, 0, nExp + 1);
        for (int p = 0; p < pairs; p++)
        {
            int e = ids[p];
            if ((uint)e >= (uint)nExp)
            {
                throw new InvalidDataException($"routed expert id {e} out of range [0, {nExp})");
            }
            _pairExpert[p] = e;
            bool planned = include is null || include(e);
            _planned[p] = planned;
            if (planned)
            {
                _start[e + 1]++;
            }
        }
        int distinct = 0;
        for (int e = 0; e < nExp; e++)
        {
            if (_start[e + 1] > 0)
            {
                _experts[distinct++] = e;
            }
            _start[e + 1] += _start[e];
        }
        DistinctCount = distinct;
        PlannedPairs = _start[nExp];
        Array.Copy(_start, _fill, nExp + 1);
        for (int p = 0; p < pairs; p++)
        {
            if (_planned[p])
            {
                _order[_fill[_pairExpert[p]]++] = p;
            }
        }
    }
}

/// <summary>Where one expert's three matrices live (GGUF layout).</summary>
public readonly record struct ExpertWeights(WeightRef Gate, WeightRef Up, WeightRef Down)
{
    public long Bytes => Gate.ByteSize + Up.ByteSize + Down.ByteSize;
}

/// <summary>Source of the routed experts' weights for one MoE layer. The canonical copy is the memory-mapped GGUF
/// (RAM through the page cache, SSD when cold); device caches copy from it.</summary>
public interface IExpertWeightProvider
{
    int Layer { get; }

    int ExpertCount { get; }

    ExpertWeights Get(int expert);
}

/// <summary>Expert weights straight from the memory-mapped GGUF (zero copy).</summary>
public sealed unsafe class MmapExpertWeights : IExpertWeightProvider
{
    private readonly byte* _gate, _up, _down;
    private readonly long _gateStride, _upStride, _downStride;

    public MmapExpertWeights(GgufFile f, int layer, int nEmbd, int nff, int nExp)
    {
        Layer = layer;
        ExpertCount = nExp;
        string p = $"blk.{layer}.";
        GgufTensor gate = f.GetTensor(p + "ffn_gate_exps.weight");
        GgufTensor up = f.GetTensor(p + "ffn_up_exps.weight");
        GgufTensor down = f.GetTensor(p + "ffn_down_exps.weight");
        CheckExperts(gate, nEmbd, nff, nExp);
        CheckExperts(up, nEmbd, nff, nExp);
        CheckExperts(down, nff, nEmbd, nExp);
        GateType = gate.Type;
        UpType = up.Type;
        DownType = down.Type;
        NEmbd = nEmbd;
        Nff = nff;
        _gate = f.TensorData(gate);
        _up = f.TensorData(up);
        _down = f.TensorData(down);
        _gateStride = GgmlTypeInfo.RowSize(GateType, nEmbd) * nff;
        _upStride = GgmlTypeInfo.RowSize(UpType, nEmbd) * nff;
        _downStride = GgmlTypeInfo.RowSize(DownType, nff) * nEmbd;
        _gateName = p + "ffn_gate_exps";
        _upName = p + "ffn_up_exps";
        _downName = p + "ffn_down_exps";
    }

    private readonly string _gateName, _upName, _downName;

    public int Layer { get; }
    public int ExpertCount { get; }
    public int NEmbd { get; }
    public int Nff { get; }
    public GgmlType GateType { get; }
    public GgmlType UpType { get; }
    public GgmlType DownType { get; }

    public long GateBytes => _gateStride;
    public long UpBytes => _upStride;
    public long DownBytes => _downStride;

    /// <summary>Bytes of one expert (gate + up + down).</summary>
    public long ExpertBytes => _gateStride + _upStride + _downStride;

    public ExpertWeights Get(int expert)
    {
        if ((uint)expert >= (uint)ExpertCount)
        {
            throw new ArgumentOutOfRangeException(nameof(expert));
        }
        return new ExpertWeights(
            new WeightRef(_gateName, GateType, NEmbd, Nff, _gate + expert * _gateStride),
            new WeightRef(_upName, UpType, NEmbd, Nff, _up + expert * _upStride),
            new WeightRef(_downName, DownType, Nff, NEmbd, _down + expert * _downStride));
    }

    public static void CheckExperts(GgufTensor t, int cols, int rows, int experts)
    {
        if (t.Dims.Length != 3 || t.Dims[0] != cols || t.Dims[1] != rows || t.Dims[2] != experts)
        {
            throw new InvalidDataException($"{t.Name}: expected [{cols}, {rows}, {experts}], got [{string.Join(", ", t.Dims)}]");
        }
    }
}

/// <summary>Cumulative counters of the routed-expert machinery (all MoE layers of a model). Counted per routed
/// (token, expert) pair would overstate prefill reuse, so hits and misses count distinct experts per layer and
/// batch: a hit is an expert already in VRAM, a miss one that had to be uploaded or computed on the CPU.</summary>
public sealed class ExpertStats
{
    public long Hits;
    public long Misses;

    /// <summary>Bytes copied host -> VRAM for misses.</summary>
    public long UploadedBytes;

    /// <summary>Distinct (layer, expert) uses computed on the CPU instead of the GPU.</summary>
    public long CpuExperts;

    /// <summary>Host waits for routed expert ids (one per MoE layer and batch in cache mode).</summary>
    public long Syncs;

    /// <summary>Tokens that went through the MoE layers (per forward step, counted once, not per layer).</summary>
    public long Tokens;

    public ExpertStatsSnapshot Snapshot() => new(Hits, Misses, UploadedBytes, CpuExperts, Syncs, Tokens);
}

public readonly record struct ExpertStatsSnapshot(long Hits, long Misses, long UploadedBytes, long CpuExperts,
    long Syncs, long Tokens)
{
    public double HitRate => Hits + Misses > 0 ? (double)Hits / (Hits + Misses) : 0;

    public double UploadedBytesPerToken => Tokens > 0 ? (double)UploadedBytes / Tokens : 0;

    public static ExpertStatsSnapshot operator -(ExpertStatsSnapshot a, ExpertStatsSnapshot b) =>
        new(a.Hits - b.Hits, a.Misses - b.Misses, a.UploadedBytes - b.UploadedBytes, a.CpuExperts - b.CpuExperts,
            a.Syncs - b.Syncs, a.Tokens - b.Tokens);

    public override string ToString() =>
        $"experts: hit {HitRate:P1} ({Hits} hits, {Misses} misses), {UploadedBytesPerToken / (1 << 20):F1} MiB uploaded/token" +
        (CpuExperts > 0 ? $", {CpuExperts} on CPU" : "");
}
