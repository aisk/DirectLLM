using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Runs planned routed experts on the CPU: out[t] = sum over the planned pairs (t, j) of
/// w[t, j] * W_down · (silu(W_gate · x[t]) * (W_up · x[t])), summed in selection order. Each expert's rows are read
/// once per batch: gate/up and down each run as one parallel pass over (expert, row block) units. Used by
/// <see cref="CpuMoeBlock"/> and by GPU MoE blocks that compute cache misses on the CPU.</summary>
public sealed unsafe class CpuExpertCompute
{
    private const int UnitRows = 64;

    private readonly CpuBackend _b;
    private (int E, int R0, int R1)[] _units = [];
    private float[] _weights = [];
    private nint[] _gate = [], _up = [], _down = [];

    public CpuExpertCompute(CpuBackend backend)
    {
        _b = backend;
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
        float* g = _b.Scratch("moe_g", (long)pairs * nff);
        float* u = _b.Scratch("moe_u", (long)pairs * nff);
        float* d = _b.Scratch("moe_d", (long)pairs * nEmbd);
        if (_weights.Length < pairs)
        {
            _weights = new float[pairs];
        }
        pairWeights[..pairs].CopyTo(_weights);
        if (_gate.Length < nExp)
        {
            _gate = new nint[nExp];
            _up = new nint[nExp];
            _down = new nint[nExp];
        }
        GgmlType guType = default, downType = default;
        long guRowBytes = 0, downRowBytes = 0;
        foreach (int e in plan.Experts)
        {
            ExpertWeights ew = weights.Get(e);
            _gate[e] = (nint)ew.Gate.Data;
            _up[e] = (nint)ew.Up.Data;
            _down[e] = (nint)ew.Down.Data;
            guType = ew.Gate.Type;
            downType = ew.Down.Type;
            guRowBytes = ew.Gate.RowBytes;
            downRowBytes = ew.Down.RowBytes;
            if (ew.Up.Type != guType)
            {
                throw new NotSupportedException($"layer {weights.Layer}: gate and up experts have different types");
            }
        }

        // Plan views captured by the workers.
        int[] order = plan.Order.ToArray();
        var startOf = new int[plan.DistinctCount + 1];
        int[] experts = plan.Experts.ToArray();
        for (int i = 0; i < plan.DistinctCount; i++)
        {
            startOf[i + 1] = startOf[i] + plan.PairsOf(i).Count;
        }
        float[] pw = _weights;
        nint[] gateP = _gate, upP = _up, downP = _down;

        // Gate and up: units over (expert, rows of [gate | up]).
        byte* act = _b.MatMul.Quantize(guType, x, n, nEmbd, out long arb);
        int unitCount = 0;
        EnsureUnits(plan.DistinctCount * ((2 * nff + UnitRows - 1) / UnitRows + (nEmbd + UnitRows - 1) / UnitRows));
        for (int i = 0; i < experts.Length; i++)
        {
            for (int r = 0; r < 2 * nff; r += UnitRows)
            {
                _units[unitCount++] = (i, r, Math.Min(r + UnitRows, 2 * nff));
            }
        }
        (int E, int R0, int R1)[] units = _units;
        pool.ForDynamic(unitCount, 1, (ui, _) =>
        {
            (int di, int r0, int r1) = units[ui];
            int e = experts[di];
            for (int r = r0; r < r1; r++)
            {
                bool isUp = r >= nff;
                int row = isUp ? r - nff : r;
                byte* wrow = (byte*)(isUp ? upP[e] : gateP[e]) + row * guRowBytes;
                float* dst = isUp ? u : g;
                for (int i = startOf[di]; i < startOf[di + 1]; i++)
                {
                    int p = order[i];
                    dst[(long)p * nff + row] = VecDot.Dot(guType, wrow, act + p / k * arb, nEmbd);
                }
            }
        });

        pool.ForDynamic(order.Length, 4, (i, _) =>
        {
            int p = order[i];
            CpuOps.SiluMul(g + (long)p * nff, u + (long)p * nff, nff);
        });

        // Down: units over (expert, output rows). Activations of unplanned pairs are quantized but never read.
        byte* actD = _b.MatMul.Quantize(downType, g, pairs, nff, out long arbD);
        unitCount = 0;
        for (int i = 0; i < experts.Length; i++)
        {
            for (int r = 0; r < nEmbd; r += UnitRows)
            {
                _units[unitCount++] = (i, r, Math.Min(r + UnitRows, nEmbd));
            }
        }
        pool.ForDynamic(unitCount, 1, (ui, _) =>
        {
            (int di, int r0, int r1) = units[ui];
            int e = experts[di];
            for (int r = r0; r < r1; r++)
            {
                byte* wrow = (byte*)downP[e] + r * downRowBytes;
                for (int i = startOf[di]; i < startOf[di + 1]; i++)
                {
                    int p = order[i];
                    d[(long)p * nEmbd + r] = VecDot.Dot(downType, wrow, actD + p * arbD, nff);
                }
            }
        });

        // Weighted sum of the planned experts in selection order.
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* ot = output + (long)t * nEmbd;
                bool first = !accumulate;
                for (int j = 0; j < k; j++)
                {
                    int p = t * k + j;
                    if (!plan.IsPlanned(p))
                    {
                        continue;
                    }
                    float w = pw[p];
                    float* dp = d + (long)p * nEmbd;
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
        });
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
    private readonly MmapExpertWeights _experts;
    private readonly CpuExpertCompute _compute;
    private readonly MoePlan _plan = new();
    private int[] _ids = [];
    private float[] _weights = [];

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "cpu";

    public CpuMoeBlock(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _norm = CpuBlockUtil.F32Vector(f, p + "ffn_norm.weight", c.EmbeddingLength);
        _router = CpuBlockUtil.Weight(f, p + "ffn_gate_inp.weight");
        CpuBlockUtil.Check(_router, c.EmbeddingLength, c.ExpertCount);
        _experts = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        foreach (GgmlType t in new[] { _experts.GateType, _experts.UpType, _experts.DownType })
        {
            if (!VecDot.HasDirect(t))
            {
                throw new NotSupportedException($"{p}: expert weight type {t} is not supported on the CPU");
            }
        }
        if (_experts.GateType != _experts.UpType)
        {
            throw new NotSupportedException($"{p}: gate and up experts have different types ({_experts.GateType}, {_experts.UpType})");
        }
        _compute = new CpuExpertCompute(backend);
    }

    public IExpertWeightProvider Experts => _experts;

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
        MoeRouting.Route(logits, n, nExp, k, _ids, _weights);
        _plan.Build(_ids, n, k, nExp);
        _compute.Run(norm, _plan, _weights, _experts, o);
        CpuOps.Add(x, o, (long)n * nEmbd);
    }

    public void Dispose()
    {
    }
}
