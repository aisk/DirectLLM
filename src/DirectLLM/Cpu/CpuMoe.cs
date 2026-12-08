using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>Runs planned routed experts on the CPU: out[t] = sum over the planned pairs (t, j) of
/// w[t, j] * W_down · (silu(W_gate · x[t]) * (W_up · x[t])), summed in selection order. Each expert's rows are read
/// once per batch: gate/up and down each run as one parallel pass over (expert, row block) units. Gate and up may
/// have different quant types (each gets activations quantized for its own dot product). Used by
/// <see cref="CpuMoeBlock"/> and by GPU MoE blocks that compute cache misses on the CPU.
///
/// The per-call state lives in fields read by delegates created once, so a call allocates nothing once the
/// buffers have grown to the batch size (it runs once per layer and token).</summary>
public sealed unsafe class CpuExpertCompute
{
    private const int UnitRows = 64;

    private readonly CpuBackend _b;
    private (int E, int R0, int R1)[] _units = [];
    private float[] _weights = [];
    private nint[] _gate = [], _up = [], _down = [];
    private int[] _order = [], _startOf = [], _experts = [];

    // State of the current call, read by the cached workers.
    private int _nff, _nEmbd, _k;
    private GgmlType _gateType, _upType, _downType;
    private long _gateRowBytes, _upRowBytes, _downRowBytes;
    private byte* _actGate, _actUp, _actDown;
    private long _arbGate, _arbUp, _arbDown;
    private float* _g, _u, _d, _out;
    private bool _accumulate;
    private MoePlan? _plan;
    private readonly Action<int, int> _gateUpUnit, _swigluItem, _downUnit, _combineRange;

    public CpuExpertCompute(CpuBackend backend)
    {
        _b = backend;
        _gateUpUnit = GateUpUnit;
        _swigluItem = SwigluItem;
        _downUnit = DownUnit;
        _combineRange = CombineRange;
    }

    /// <summary>Computes the planned pairs of <paramref name="plan"/> for the normalized input
    /// <paramref name="x"/> [n x n_embd] and writes (or adds to) <paramref name="output"/> [n x n_embd]. Tokens without
    /// planned pairs get zeros (or are left unchanged when accumulating).</summary>
    public void Run(float* x, MoePlan plan, ReadOnlySpan<float> pairWeights, IExpertWeightProvider weights,
        float* output, bool accumulate = false)
    {
        int n = plan.Tokens, k = plan.TopK, pairs = plan.Pairs, nExp = plan.ExpertCount;
        int nEmbd = _b.Config.EmbeddingLength, nff = _b.Config.ExpertFeedForwardLength;
        CpuThreadPool pool = _b.Pool;
        if (plan.DistinctCount == 0)
        {
            if (!accumulate)
            {
                new Span<float>(output, n * nEmbd).Clear();
            }
            return;
        }
        _g = _b.Scratch("moe_g", (long)pairs * nff);
        _u = _b.Scratch("moe_u", (long)pairs * nff);
        _d = _b.Scratch("moe_d", (long)pairs * nEmbd);
        if (_weights.Length < pairs)
        {
            _weights = new float[pairs];
            _order = new int[pairs];
        }
        pairWeights[..pairs].CopyTo(_weights);
        if (_gate.Length < nExp)
        {
            _gate = new nint[nExp];
            _up = new nint[nExp];
            _down = new nint[nExp];
            _experts = new int[nExp];
            _startOf = new int[nExp + 1];
        }
        foreach (int e in plan.Experts)
        {
            ExpertWeights ew = weights.Get(e);
            _gate[e] = (nint)ew.Gate.Data;
            _up[e] = (nint)ew.Up.Data;
            _down[e] = (nint)ew.Down.Data;
            _gateType = ew.Gate.Type;
            _upType = ew.Up.Type;
            _downType = ew.Down.Type;
            _gateRowBytes = ew.Gate.RowBytes;
            _upRowBytes = ew.Up.RowBytes;
            _downRowBytes = ew.Down.RowBytes;
        }
        plan.Order.CopyTo(_order);
        plan.Experts.CopyTo(_experts);
        _startOf[0] = 0;
        for (int i = 0; i < plan.DistinctCount; i++)
        {
            _startOf[i + 1] = _startOf[i] + plan.PairsOf(i).Count;
        }
        _plan = plan;
        _nff = nff;
        _nEmbd = nEmbd;
        _k = k;
        _out = output;
        _accumulate = accumulate;

        // Gate and up: units over (expert, rows of [gate | up]). CpuMatMul.Quantize reuses one buffer, so when the
        // two types need different activation formats the up activations are copied aside first.
        GgmlType gateAct = ActivationQuant.VecDotType(_gateType), upAct = ActivationQuant.VecDotType(_upType);
        if (gateAct != upAct)
        {
            byte* q = _b.MatMul.Quantize(_upType, x, n, nEmbd, out _arbUp);
            long bytes = _arbUp * n;
            byte* copy = (byte*)_b.Scratch("moe_act_up", (bytes + 3) / 4);
            Buffer.MemoryCopy(q, copy, bytes, bytes);
            _actUp = copy;
            _actGate = _b.MatMul.Quantize(_gateType, x, n, nEmbd, out _arbGate);
        }
        else
        {
            _actGate = _b.MatMul.Quantize(_gateType, x, n, nEmbd, out _arbGate);
            _actUp = _actGate;
            _arbUp = _arbGate;
        }
        int unitCount = 0;
        EnsureUnits(plan.DistinctCount * ((2 * nff + UnitRows - 1) / UnitRows + (nEmbd + UnitRows - 1) / UnitRows));
        for (int i = 0; i < plan.DistinctCount; i++)
        {
            for (int r = 0; r < 2 * nff; r += UnitRows)
            {
                _units[unitCount++] = (i, r, Math.Min(r + UnitRows, 2 * nff));
            }
        }
        pool.ForDynamic(unitCount, 1, _gateUpUnit);
        pool.ForDynamic(plan.PlannedPairs, 4, _swigluItem);

        // Down: units over (expert, output rows). Activations of unplanned pairs are quantized but never read.
        _actDown = _b.MatMul.Quantize(_downType, _g, pairs, nff, out _arbDown);
        unitCount = 0;
        for (int i = 0; i < plan.DistinctCount; i++)
        {
            for (int r = 0; r < nEmbd; r += UnitRows)
            {
                _units[unitCount++] = (i, r, Math.Min(r + UnitRows, nEmbd));
            }
        }
        pool.ForDynamic(unitCount, 1, _downUnit);

        // Weighted sum of the planned experts in selection order.
        pool.For(n, _combineRange);
        _plan = null;
    }

    private void GateUpUnit(int ui, int worker)
    {
        (int di, int r0, int r1) = _units[ui];
        int e = _experts[di];
        int nff = _nff, nEmbd = _nEmbd, k = _k;
        int i0 = _startOf[di], i1 = _startOf[di + 1];
        for (int r = r0; r < r1; r++)
        {
            bool isUp = r >= nff;
            int row = isUp ? r - nff : r;
            GgmlType type = isUp ? _upType : _gateType;
            byte* wrow = isUp ? (byte*)_up[e] + row * _upRowBytes : (byte*)_gate[e] + row * _gateRowBytes;
            byte* act = isUp ? _actUp : _actGate;
            long arb = isUp ? _arbUp : _arbGate;
            float* dst = isUp ? _u : _g;
            for (int i = i0; i < i1; i++)
            {
                int p = _order[i];
                dst[(long)p * nff + row] = VecDot.Dot(type, wrow, act + p / k * arb, nEmbd);
            }
        }
    }

    private void SwigluItem(int i, int worker)
    {
        int p = _order[i];
        CpuOps.SiluMul(_g + (long)p * _nff, _u + (long)p * _nff, _nff);
    }

    private void DownUnit(int ui, int worker)
    {
        (int di, int r0, int r1) = _units[ui];
        int e = _experts[di];
        int nff = _nff, nEmbd = _nEmbd;
        int i0 = _startOf[di], i1 = _startOf[di + 1];
        for (int r = r0; r < r1; r++)
        {
            byte* wrow = (byte*)_down[e] + r * _downRowBytes;
            for (int i = i0; i < i1; i++)
            {
                int p = _order[i];
                _d[(long)p * nEmbd + r] = VecDot.Dot(_downType, wrow, _actDown + p * _arbDown, nff);
            }
        }
    }

    private void CombineRange(int s, int e)
    {
        MoePlan plan = _plan!;
        int k = _k, nEmbd = _nEmbd;
        for (int t = s; t < e; t++)
        {
            float* ot = _out + (long)t * nEmbd;
            bool first = !_accumulate;
            for (int j = 0; j < k; j++)
            {
                int p = t * k + j;
                if (!plan.IsPlanned(p))
                {
                    continue;
                }
                float w = _weights[p];
                float* dp = _d + (long)p * nEmbd;
                if (first)
                {
                    for (int i = 0; i < nEmbd; i++)
                    {
                        ot[i] = dp[i] * w;
                    }
                    first = false;
                }
                else
                {
                    for (int i = 0; i < nEmbd; i++)
                    {
                        ot[i] += dp[i] * w;
                    }
                }
            }
            if (first)
            {
                new Span<float>(ot, nEmbd).Clear();
            }
        }
    }

    private void EnsureUnits(int count)
    {
        if (_units.Length < count)
        {
            _units = new (int, int, int)[count];
        }
    }
}

/// <summary>Qwen3 MoE FFN on the CPU, split into the device-neutral pieces: route (<see cref="MoeRouting"/>), plan
/// (<see cref="MoePlan"/>, experts deduplicated over the batch), weights (<see cref="IExpertWeightProvider"/>, the
/// mmap) and compute (<see cref="CpuExpertCompute"/>).</summary>
public sealed unsafe class CpuMoeBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly float* _norm;
    private readonly WeightRef _router;
    private readonly IExpertWeightProvider _experts;
    private readonly ExpertStore? _store;
    private readonly ExpertStats? _stats;
    private readonly CpuExpertCompute _compute;
    private readonly MoePlan _plan = new();
    private int[] _ids = [];
    private float[] _weights = [];

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "cpu";

    /// <summary><paramref name="store"/>: read the experts from the host arena instead of the mmap.
    /// <paramref name="stats"/> (default: the store's) counts the tokens when this is layer 0.</summary>
    public CpuMoeBlock(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null, ExpertStats? stats = null)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _norm = CpuBlockUtil.F32Vector(f, p + "ffn_norm.weight", c.EmbeddingLength);
        _router = CpuBlockUtil.Weight(f, p + "ffn_gate_inp.weight");
        CpuBlockUtil.Check(_router, c.EmbeddingLength, c.ExpertCount);
        var mmap = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        _store = store;
        _stats = stats ?? store?.Stats;
        _experts = store is not null ? store.ForLayer(layer) : mmap;
        foreach (GgmlType t in new[] { mmap.GateType, mmap.UpType, mmap.DownType })
        {
            if (!VecDot.HasDirect(t))
            {
                throw new NotSupportedException($"{p}: expert weight type {t} is not supported on the CPU");
            }
        }
        _compute = new CpuExpertCompute(backend);
    }

    public IExpertWeightProvider Experts => _experts;

    /// <summary>Batches of at least this many tokens touch most experts: their arena entries are evicted first.</summary>
    public const int ScanMinTokens = 32;

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens;
        int nEmbd = c.EmbeddingLength, nExp = c.ExpertCount, k = c.ExpertUsedCount;
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("norm", (long)n * nEmbd);
        float* logits = _b.Scratch("moe_logits", (long)n * nExp);
        float* o = _b.Scratch("o", (long)n * nEmbd);
        if (_ids.Length < n * k)
        {
            _ids = new int[n * k];
            _weights = new float[n * k];
        }

        CpuBlockUtil.NormRows(_b.Pool, x, _norm, norm, n, nEmbd, c.RmsEps);
        _b.MatMul.Run(_router, norm, n, logits);
        MoeRouting.Route(logits, n, nExp, k, _ids, _weights, Layer);
        _plan.Build(_ids, n, k, nExp);
        if (Layer == 0)
        {
            _store?.BeginStep(n);
            if (_stats is not null)
            {
                _stats.Tokens += n;
            }
        }
        if (n == 1)
        {
            _store?.Lookahead(Layer, x); // the next layer's experts are read while this one computes
        }
        try
        {
            _experts.Acquire(_plan.Experts, scan: n >= ScanMinTokens);
            _compute.Run(norm, _plan, _weights, _experts, o);
        }
        finally
        {
            _experts.Release();
        }
        _store?.IssuePrefetch();
        CpuOps.Add(x, o, (long)n * nEmbd);
    }

    public void Dispose()
    {
    }
}
