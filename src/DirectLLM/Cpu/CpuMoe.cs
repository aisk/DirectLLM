using System.Runtime.Intrinsics;
using DirectLLM.Adapters;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>Runs planned routed experts on the CPU: out[t] = sum over the planned pairs (t, j) of
/// w[t, j] * W_down · (silu(W_gate · x[t]) * (W_up · x[t])), summed in selection order. Each expert's rows are read
/// once per batch: gate/up and down each run as one parallel pass over (expert, matrix, rows) units, four tokens at a
/// time where the quant type has a <see cref="VecDotX4"/> kernel. Gate and up may
/// have different quant types (each gets activations quantized for its own dot product). Used by
/// <see cref="CpuMoeBody"/> and by GPU MoE blocks that compute cache misses on the CPU.
///
/// The per-call state lives in fields read by delegates created once, so a call allocates nothing once the
/// buffers have grown to the batch size (it runs once per layer and token).</summary>
internal sealed unsafe class CpuExpertCompute
{
    // A unit of the batched path: about this many dot products, so experts with few and with many tokens give units of
    // similar length, in rows between the limits (a multiple of RowBlock).
    private const int UnitDots = 8192, MaxUnitRows = 256;

    // Weight rows walked against a tile of tokens before the next ones (as in CpuMatMul), and the activations of a
    // tile: both fit the L2 cache together, however many tokens an expert has.
    private const int RowBlock = 16, TileBytes = 128 << 10, MaxTileTokens = 64;

    /// <summary>One-token calls take the single-region decode path (false: the batched path; tests compare them).</summary>
    public bool UseDecodePath { get; set; } = true;

    private readonly CpuBackend _b;
    private (int E, Matrix M, int R0, int R1)[] _units = [];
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
    private readonly Action<int, int> _unit, _swigluItem, _combineRange, _loraGateUpItem, _loraDownItem;

    // The adapters' expert pairs of the current call (null: none), the input and each planned pair's expert.
    private LoraExperts? _lora;
    private float* _x;
    private int[] _expertOf = [];

    public CpuExpertCompute(CpuBackend backend)
    {
        _b = backend;
        _unit = Unit;
        _swigluItem = SwigluItem;
        _combineRange = CombineRange;
        _loraGateUpItem = LoraGateUpItem;
        _loraDownItem = LoraDownItem;
        _decodeJob = DecodeWorker;
    }

    /// <summary>Computes the planned pairs of <paramref name="plan"/> for the normalized input
    /// <paramref name="x"/> [n x n_embd] and writes (or adds to) <paramref name="output"/> [n x n_embd]. Tokens without
    /// planned pairs get zeros (or are left unchanged when accumulating). <paramref name="lora"/>: the adapters' pairs
    /// of the layer's experts (added per pair, see <see cref="LoraExperts"/>).</summary>
    public void Run(float* x, MoePlan plan, ReadOnlySpan<float> pairWeights, IExpertWeightProvider weights,
        float* output, bool accumulate = false, LoraExperts? lora = null)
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
        _lora = lora;
        _x = x;
        // Gate and up pairs change the SwiGLU input, which the decode path computes inside its region: the batched
        // path adds them. Down pairs are added after the decode path's combine.
        if (n == 1 && plan.PlannedPairs == plan.DistinctCount && UseDecodePath && lora is not { GateUp: true })
        {
            RunDecode(x);
            if (lora is not null)
            {
                AddDecodeLora(lora);
            }
            _plan = null;
            _lora = null;
            return;
        }
        if (lora is not null)
        {
            if (_expertOf.Length < pairs)
            {
                _expertOf = new int[pairs];
            }
            for (int i = 0; i < plan.DistinctCount; i++)
            {
                for (int j = _startOf[i]; j < _startOf[i + 1]; j++)
                {
                    _expertOf[j] = _experts[i];
                }
            }
        }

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
        int unitCount = AddUnits(0, Matrix.Gate, nff);
        unitCount = AddUnits(unitCount, Matrix.Up, nff);
        pool.ForDynamic(unitCount, 1, _unit);
        if (lora is { GateUp: true })
        {
            pool.ForDynamic(plan.PlannedPairs, 1, _loraGateUpItem);
        }

        // SwiGLU, quantized for the down matrix while the row is in the cache.
        _arbDown = ActivationQuant.RowBytes(ActivationQuant.VecDotType(_downType), nff);
        _actDown = (byte*)_b.Scratch("moe_act_down", (pairs * _arbDown + 3) / 4);
        pool.ForDynamic(plan.PlannedPairs, 4, _swigluItem);

        pool.ForDynamic(AddUnits(0, Matrix.Down, nEmbd), 1, _unit);
        if (lora is { Down.Length: > 0 })
        {
            pool.ForDynamic(plan.PlannedPairs, 1, _loraDownItem);
        }

        // Weighted sum of the planned experts in selection order.
        pool.For(n, _combineRange);
        _plan = null;
        _lora = null;
    }

    /// <summary>The adapters' gate and up terms of the planned pair at <paramref name="i"/> (in plan order), added
    /// to its gate and up rows before SwiGLU.</summary>
    private void LoraGateUpItem(int i, int worker)
    {
        LoraExperts lora = _lora!;
        int p = _order[i], e = _expertOf[i];
        float* x = _x + (long)(p / _k) * _nEmbd;
        float* t = stackalloc float[Math.Min(lora.MaxRank, 1024)];
        float* tmp = lora.MaxRank <= 1024 ? t : (float*)_b.Scratch($"moe_lora_t{worker}", lora.MaxRank);
        CpuLora.AddExpert(lora.Gate, e, x, _g + (long)p * _nff, 1f, tmp);
        CpuLora.AddExpert(lora.Up, e, x, _u + (long)p * _nff, 1f, tmp);
    }

    /// <summary>The adapters' down term of the planned pair at <paramref name="i"/>, added to its expert output
    /// before the weighted sum.</summary>
    private void LoraDownItem(int i, int worker)
    {
        LoraExperts lora = _lora!;
        int p = _order[i], e = _expertOf[i];
        float* t = stackalloc float[Math.Min(lora.MaxRank, 1024)];
        float* tmp = lora.MaxRank <= 1024 ? t : (float*)_b.Scratch($"moe_lora_t{worker}", lora.MaxRank);
        CpuLora.AddExpert(lora.Down, e, _g + (long)p * _nff, _d + (long)p * _nEmbd, 1f, tmp);
    }

    /// <summary>The decode path's down terms, added to the combined output with each pair's routing weight (the
    /// gate and up terms take the batched path).</summary>
    private void AddDecodeLora(LoraExperts lora)
    {
        if (lora.Down.Length == 0)
        {
            return;
        }
        float* t = (float*)_b.Scratch("moe_lora_t", lora.MaxRank);
        for (int i = 0; i < _decodeE; i++)
        {
            int j = _pairOf[i];
            CpuLora.AddExpert(lora.Down, _experts[i], _g + (long)i * _nff, _out, _weights[j], t);
        }
    }

    private enum Matrix : byte
    {
        Gate,
        Up,
        Down,
    }

    /// <summary>Appends units covering <paramref name="rows"/> rows of one matrix of every planned expert; returns the
    /// new count.</summary>
    private int AddUnits(int count, Matrix m, int rows)
    {
        for (int i = 0; i < _plan!.DistinctCount; i++)
        {
            int tokens = _startOf[i + 1] - _startOf[i];
            int step = Math.Clamp(UnitDots / tokens / RowBlock * RowBlock, RowBlock, MaxUnitRows);
            for (int r = 0; r < rows; r += step)
            {
                if (count == _units.Length)
                {
                    Array.Resize(ref _units, Math.Max(256, 2 * count));
                }
                _units[count++] = (i, m, r, Math.Min(r + step, rows));
            }
        }
        return count;
    }

    /// <summary>One unit: rows of an expert's matrix against the activations of its pairs, a tile of pairs at a
    /// time.</summary>
    private void Unit(int ui, int worker)
    {
        (int di, Matrix m, int r0, int r1) = _units[ui];
        int e = _experts[di], k = _k;
        (GgmlType type, nint w, long rowBytes, nint act, long arb, nint dst, int rows, int cols) = m switch
        {
            Matrix.Gate => (_gateType, _gate[e], _gateRowBytes, (nint)_actGate, _arbGate, (nint)_g, _nff, _nEmbd),
            Matrix.Up => (_upType, _up[e], _upRowBytes, (nint)_actUp, _arbUp, (nint)_u, _nff, _nEmbd),
            _ => (_downType, _down[e], _downRowBytes, (nint)_actDown, _arbDown, (nint)_d, _nEmbd, _nff),
        };
        int tile = (int)Math.Clamp(TileBytes / arb / 4 * 4, 4, MaxTileTokens);
        byte** a = stackalloc byte*[MaxTileTokens];
        float** y = stackalloc float*[MaxTileTokens];
        int end = _startOf[di + 1];
        for (int i0 = _startOf[di]; i0 < end; i0 += tile)
        {
            int n = Math.Min(tile, end - i0);
            for (int i = 0; i < n; i++)
            {
                int p = _order[i0 + i];
                a[i] = (byte*)act + (m == Matrix.Down ? p : p / k) * arb;
                y[i] = (float*)dst + (long)p * rows;
            }
            for (int r = r0; r < r1; r += RowBlock)
            {
                CpuMatMul.Block(type, (byte*)w, rowBytes, r, Math.Min(r + RowBlock, r1), cols, a, y, n);
            }
        }
    }

    /// <summary>SiLU(gate) * up of a planned pair, and its activations for the down matrix.</summary>
    private void SwigluItem(int i, int worker)
    {
        int p = _order[i];
        float* g = _g + (long)p * _nff;
        CpuOps.SiluMul(g, _u + (long)p * _nff, _nff);
        ActivationQuant.QuantizeRow(ActivationQuant.VecDotType(_downType), g, _actDown + p * _arbDown, _nff);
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
                AddWeighted(ot, _d + (long)p * nEmbd, _weights[p], 0, nEmbd, first);
                first = false;
            }
            if (first)
            {
                new Span<float>(ot, nEmbd).Clear();
            }
        }
    }

    // ------------------------------------------------------------------ decode (one token)
    //
    // One parallel region per call. The rows of [gate_0 | up_0 | gate_1 | up_1 | ...] and then of
    // [down_0 | down_1 | ...] are split into one contiguous range per worker (contiguous streams use DRAM better
    // than interleaved units). The worker that finishes an expert's last gate/up rows applies SiLU * up and
    // quantizes the result for the down matrix; down rows wait for their expert; the weighted sum (in selection
    // order, as in CombineRange) waits for every down row. The arithmetic is the same as the batched path.

    private int _decodeE;
    private int[] _remaining = [];
    private int[] _ready = [];
    private int[] _pairOf = [];
    private int _downDone, _callId;
    private volatile bool _abort;
    private readonly CpuThreadPool.Job _decodeJob;

    private void RunDecode(float* x)
    {
        MoePlan plan = _plan!;
        int e = plan.DistinctCount, nff = _nff, nEmbd = _nEmbd;
        _decodeE = e;
        if (_remaining.Length < e)
        {
            _remaining = new int[e];
            _ready = new int[e];
            _pairOf = new int[e];
        }
        for (int i = 0; i < e; i++)
        {
            _remaining[i] = 2 * nff;
            _pairOf[i] = _order[_startOf[i]];
        }
        _callId++;
        _downDone = 0;
        _abort = false;
        GgmlType gateAct = ActivationQuant.VecDotType(_gateType), upAct = ActivationQuant.VecDotType(_upType);
        if (gateAct != upAct)
        {
            byte* q = _b.MatMul.Quantize(_upType, x, 1, nEmbd, out _arbUp);
            byte* copy = (byte*)_b.Scratch("moe_act_up", (_arbUp + 3) / 4);
            Buffer.MemoryCopy(q, copy, _arbUp, _arbUp);
            _actUp = copy;
            _actGate = _b.MatMul.Quantize(_gateType, x, 1, nEmbd, out _arbGate);
        }
        else
        {
            _actGate = _b.MatMul.Quantize(_gateType, x, 1, nEmbd, out _arbGate);
            _actUp = _actGate;
            _arbUp = _arbGate;
        }
        _arbDown = ActivationQuant.RowBytes(ActivationQuant.VecDotType(_downType), nff);
        _actDown = (byte*)_b.Scratch("moe_act_down", (e * _arbDown + 3) / 4);
        _b.Pool.Run(_decodeJob);
    }

    private void DecodeWorker(int w, int nw)
    {
        try
        {
            DecodeWork(w, nw);
        }
        catch
        {
            _abort = true;
            throw;
        }
    }

    private void DecodeWork(int w, int nw)
    {
        int e = _decodeE, nff = _nff, nEmbd = _nEmbd;
        int call = _callId;
        GgmlType downAct = ActivationQuant.VecDotType(_downType);

        // Gate and up rows.
        (int a0, int a1) = CpuThreadPool.Split(2 * e * nff, w, nw);
        while (a0 < a1)
        {
            int seg = a0 / nff;
            int r0 = a0 - seg * nff;
            int r1 = Math.Min(nff, r0 + (a1 - a0));
            int i = seg >> 1;
            int ex = _experts[i];
            bool isUp = (seg & 1) != 0;
            GgmlType type = isUp ? _upType : _gateType;
            long rowBytes = isUp ? _upRowBytes : _gateRowBytes;
            byte* wrow = (isUp ? (byte*)_up[ex] : (byte*)_gate[ex]) + r0 * rowBytes;
            byte* act = isUp ? _actUp : _actGate;
            float* dst = (isUp ? _u : _g) + (long)i * nff;
            for (int r = r0; r < r1; r++, wrow += rowBytes)
            {
                dst[r] = VecDot.Dot(type, wrow, act, nEmbd);
            }
            a0 += r1 - r0;
            if (Interlocked.Add(ref _remaining[i], -(r1 - r0)) == 0)
            {
                // Last rows of expert i: SiLU(gate) * up, quantized for the down matrix.
                float* g = _g + (long)i * nff;
                CpuOps.SiluMul(g, _u + (long)i * nff, nff);
                ActivationQuant.QuantizeRow(downAct, g, _actDown + i * _arbDown, nff);
                Volatile.Write(ref _ready[i], call);
            }
        }

        // Down rows.
        (a0, a1) = CpuThreadPool.Split(e * nEmbd, w, nw);
        int done = a1 - a0;
        while (a0 < a1)
        {
            int i = a0 / nEmbd;
            int r0 = a0 - i * nEmbd;
            int r1 = Math.Min(nEmbd, r0 + (a1 - a0));
            SpinUntil(ref _ready[i], call);
            byte* wrow = (byte*)_down[_experts[i]] + r0 * _downRowBytes;
            byte* act = _actDown + i * _arbDown;
            float* dst = _d + (long)i * nEmbd;
            for (int r = r0; r < r1; r++, wrow += _downRowBytes)
            {
                dst[r] = VecDot.Dot(_downType, wrow, act, nff);
            }
            a0 += r1 - r0;
        }
        Interlocked.Add(ref _downDone, done);

        // Weighted sum in selection order (the same arithmetic as CombineRange), over 8-float column ranges.
        for (int spins = 0; Volatile.Read(ref _downDone) != e * nEmbd; spins++)
        {
            if (_abort)
            {
                return;
            }
            Backoff(spins);
        }
        (int c0, int c1) = CpuThreadPool.Split(nEmbd / 8, w, nw);
        c0 *= 8;
        c1 = w == nw - 1 ? nEmbd : c1 * 8;
        if (c0 < c1)
        {
            CombineDecode(c0, c1);
        }
    }

    private void SpinUntil(ref int flag, int value)
    {
        for (int spins = 0; Volatile.Read(ref flag) != value; spins++)
        {
            if (_abort)
            {
                throw new OperationCanceledException("another CPU worker failed");
            }
            Backoff(spins);
        }
    }

    // Waits are short (one expert's rows); past a few thousand spins the worker being waited for is probably
    // descheduled (an oversubscribed machine), so give it the time slice.
    private static void Backoff(int spins)
    {
        if (spins < 4096)
        {
            Thread.SpinWait(4);
        }
        else
        {
            Thread.Yield();
        }
    }

    private void CombineDecode(int c0, int c1)
    {
        MoePlan plan = _plan!;
        int k = _k, nEmbd = _nEmbd;
        float* ot = _out;
        bool first = !_accumulate;
        for (int j = 0; j < k; j++)
        {
            if (!plan.IsPlanned(j))
            {
                continue;
            }
            int i = 0;
            while (_pairOf[i] != j)
            {
                i++;
            }
            float w = _weights[j];
            float* dp = _d + (long)i * nEmbd;
            AddWeighted(ot, dp, w, c0, c1, first);
            first = false;
        }
        if (first)
        {
            new Span<float>(ot + c0, c1 - c0).Clear();
        }
    }

    /// <summary>y[c] += x[c] * w over columns [<paramref name="c0"/>, <paramref name="c1"/>), or = for the
    /// <paramref name="first"/> term.</summary>
    private static void AddWeighted(float* y, float* x, float w, int c0, int c1, bool first)
    {
        Vector256<float> vw = Vector256.Create(w);
        int c = c0;
        if (first)
        {
            for (; c + 8 <= c1; c += 8)
            {
                (Vector256.Load(x + c) * vw).Store(y + c);
            }
            for (; c < c1; c++)
            {
                y[c] = x[c] * w;
            }
        }
        else
        {
            for (; c + 8 <= c1; c += 8)
            {
                (Vector256.Load(y + c) + Vector256.Load(x + c) * vw).Store(y + c);
            }
            for (; c < c1; c++)
            {
                y[c] += x[c] * w;
            }
        }
    }
}

/// <summary>The routed-experts body on the CPU (every MoE family), split into the device-neutral pieces: route
/// (<see cref="MoeRouting"/>), plan (<see cref="MoePlan"/>, experts deduplicated over the batch), weights
/// (<see cref="IExpertWeightProvider"/>: the mmap or the store) and compute (<see cref="CpuExpertCompute"/>). Wrapped
/// by <see cref="CpuPreNormBlock.Moe"/> (Qwen3 MoE, Qwen3.5 MoE) or <see cref="CpuHyperConnectionBlock"/> (Qwen4),
/// with the shared expert around it when the model has one (<see cref="CpuSharedExpertBody"/>).</summary>
internal sealed unsafe class CpuMoeBody : ICpuBody
{
    private readonly CpuBackend _b;
    private readonly WeightRef _router;
    private readonly IExpertWeightProvider _experts;
    private readonly ExpertStore? _store;
    private readonly ExpertStats? _stats;
    private readonly CpuExpertCompute _compute;
    private readonly MoePlan _plan = new();
    private readonly LoraExperts? _lora;
    private int[] _ids = [];
    private float[] _weights = [];

    public int Layer { get; }

    /// <summary><paramref name="store"/>: read the experts from the host arena instead of the mmap.
    /// <paramref name="stats"/> (default: the store's) counts the tokens when this is layer 0.</summary>
    public CpuMoeBody(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null, ExpertStats? stats = null)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _router = CpuBlockUtil.Weight(f, p + "ffn_gate_inp.weight");
        CpuBlockUtil.Check(_router, c.EmbeddingLength, c.ExpertCount);
        backend.RegisterStep(layer, CpuStep.FfnIn, _router);
        var mmap = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        _store = store;
        _stats = stats ?? store?.Stats;
        _experts = store is not null ? store.ForLayer(layer) : mmap;
        foreach (GgmlType t in new[] { mmap.GateType, mmap.UpType, mmap.DownType })
        {
            if (!VecDot.HasDirect(t))
            {
                throw new UnsupportedModelException(UnsupportedModelReason.QuantType,
                    $"{p}: expert weight type {t} is not supported on the CPU") { Device = ComputeDevice.Cpu };
            }
        }
        _compute = new CpuExpertCompute(backend);
        _lora = LoraExperts.For(backend.Lora, layer);
    }

    public IExpertWeightProvider Experts => _experts;

    /// <summary>Batches of at least this many tokens touch most experts: their arena entries are evicted first.</summary>
    public const int ScanMinTokens = 32;

    /// <summary><paramref name="output"/> [n x n_embd] = moe(<paramref name="input"/>), or += with
    /// <paramref name="accumulate"/>. <paramref name="residual"/>: the hidden state the store's lookahead predicts the
    /// next layer from (null: no lookahead).</summary>
    public void Forward(float* input, int n, float* output, bool accumulate, float* residual, in BlockContext ctx)
    {
        float* o = CpuBodyOutput.Target(_b, output, accumulate, n);
        Route(input, n, o, residual, ctx);
        CpuBodyOutput.Finish(_b, output, o, n);
    }

    private void Route(float* norm, int n, float* o, float* residual, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int nExp = c.ExpertCount, k = c.ExpertUsedCount;
        float* logits = _b.Scratch("moe_logits", (long)n * nExp);
        if (_ids.Length < n * k)
        {
            _ids = new int[n * k];
            _weights = new float[n * k];
        }

        long t0 = CpuProfiler.Start();
        _b.MatMul.Run(_router, norm, n, logits);
        MoeRouting.Route(logits, n, nExp, k, _ids, _weights, Layer);
        _plan.Build(_ids, n, k, nExp);
        CpuProfiler.Stop("moe.route", t0);
        if (_b.RouteTrace is { } trace && Layer < c.LayerCount)
        {
            TraceBatch(trace, n, ctx);
        }
        if (Layer == 0)
        {
            _store?.BeginStep(n);
            if (_stats is not null)
            {
                _stats.Tokens += n;
            }
        }
        if (n == 1 && residual is not null)
        {
            _store?.Lookahead(Layer, residual); // the next layer's experts are read while this one computes
        }
        try
        {
            _experts.Acquire(_plan.Experts, scan: n >= ScanMinTokens);
            t0 = CpuProfiler.Start();
            _compute.Run(norm, _plan, _weights, _experts, o, lora: _lora);
            CpuProfiler.Stop("moe.experts", t0);
        }
        finally
        {
            _experts.Release();
        }
        _store?.IssuePrefetch();
    }

    private RouteDecision[] _decisions = [];

    /// <summary>Writes the batch's routing to the trace (every expert on the CPU), after a step record at layer 0.</summary>
    private void TraceBatch(RouteTraceWriter trace, int n, in BlockContext ctx)
    {
        RoutePhase phase = !ctx.Decode ? RoutePhase.Prefill : n == 1 ? RoutePhase.Decode : RoutePhase.Verify;
        if (Layer == 0 && ctx.SubBatch == 0)
        {
            trace.Step(phase, n * ctx.SubBatches);
        }
        int pairs = n * _b.Config.ExpertUsedCount;
        if (_decisions.Length < pairs)
        {
            _decisions = new RouteDecision[pairs];
            Array.Fill(_decisions, RouteDecision.CpuLayer);
        }
        trace.Batch(phase, Layer, n, ctx.SubBatch, RouteBatchFlags.None, _ids.AsSpan(0, pairs), _weights.AsSpan(0, pairs),
            _decisions.AsSpan(0, pairs), [], []);
    }

    public void Dispose()
    {
    }
}
