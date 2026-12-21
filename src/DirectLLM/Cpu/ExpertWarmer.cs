using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Pulls the routed experts a MoE layer will probably use into the CPU caches while the CPU would otherwise
/// wait for the GPU. With the experts on the CPU and everything else on the GPU (a low-VRAM decode), the CPU idles
/// for the GPU part of every layer (attention, router, the route readback) and then reads about 20 MB of expert
/// weights at the DRAM bandwidth. Layer L leaves its MoE input residual, plus its MoE output where the residual is a
/// plain sum (<see cref="Remember"/>; the next layer's attention input); once layer L+1 has submitted its GPU work,
/// <see cref="Start"/> predicts L+1's router input from it (<see cref="IRouterInput"/>, the family's), applies L+1's
/// router, takes the top-k experts, and queues their rows for the pool's idle prefetch (gate and up in rank order,
/// then down, at most half the last-level cache; <see cref="CpuThreadPool.QueuePrefetch"/>). The prediction misses
/// the updates in between (attention, and on Qwen4 the MoE output too), so it gets most experts, not all; a wrong one
/// costs idle bandwidth only.</summary>
internal sealed unsafe class ExpertWarmer : IDisposable
{
    private readonly CpuBackend _b;
    private readonly IRouterInput _input;
    private readonly WeightRef[] _routers;
    private readonly NativeBuffer _hidden = new(), _x = new(), _logits = new(), _routerQ = new();
    private int _hiddenLayer = -1;
    private int _predictedLayer = -1, _predictedCount;
    private int[] _predicted = [];

    private readonly ExpertStats _stats;

    /// <summary><paramref name="layers"/>: MoE layers [0, layers) whose routers are loaded; <paramref name="input"/>
    /// predicts their router inputs (layers it does not cover are not warmed). <paramref name="stats"/> counts the
    /// experts warmed and used.</summary>
    public ExpertWarmer(CpuBackend backend, GgufFile f, int layers, IRouterInput input, ExpertStats stats)
    {
        _b = backend;
        _input = input;
        _stats = stats;
        ModelConfig c = backend.Config;
        _routers = new WeightRef[layers];
        // The prediction only ranks experts, so a Q8_0 copy of the routers does (a quarter of the F32 bytes to read
        // while the window for the prefetch is open).
        int nEmbd = c.EmbeddingLength, nExp = c.ExpertCount;
        bool requant = nEmbd % 32 == 0;
        long rowBytes = (long)nEmbd / 32 * ActivationQuant.Q8_0BlockBytes;
        byte* q = requant ? _routerQ.EnsureCapacity(rowBytes * nExp * layers) : null;
        float[] rowBuf = new float[nEmbd];
        for (int l = 0; l < layers; l++)
        {
            WeightRef router = CpuBlockUtil.Weight(f, $"blk.{l}.ffn_gate_inp.weight");
            CpuBlockUtil.Check(router, nEmbd, nExp);
            if (!requant || !Dequant.IsSupported(router.Type))
            {
                _routers[l] = router;
                continue;
            }
            byte* dst = q + rowBytes * nExp * l;
            fixed (float* r = rowBuf)
            {
                for (int e = 0; e < nExp; e++)
                {
                    Dequant.Row(router.Type, router.Row(e), r, nEmbd);
                    ActivationQuant.QuantizeQ8_0(r, dst + rowBytes * e, nEmbd);
                }
            }
            _routers[l] = new WeightRef(router.Name, GgmlType.Q8_0, nEmbd, nExp, dst);
        }
        _hidden.EnsureCapacity((long)input.Width * 4);
        _x.EnsureCapacity((long)nEmbd * 4);
        _logits.EnsureCapacity((long)nExp * 4);
    }

    /// <summary>Layer <paramref name="layer"/>'s MoE input residual <paramref name="hidden"/> (one token,
    /// <see cref="IRouterInput.Width"/> floats) plus its MoE output <paramref name="moeOut"/> [n_embd] (null: not
    /// available; ignored when the residual is not a plain sum): the input of the next layer.</summary>
    public void Remember(int layer, float* hidden, float* moeOut)
    {
        int width = _input.Width;
        float* h = _hidden.Floats;
        Buffer.MemoryCopy(hidden, h, (long)width * 4, (long)width * 4);
        if (moeOut is not null && _input.AddsBlockOutput)
        {
            CpuOps.Add(h, moeOut, _b.Config.EmbeddingLength);
        }
        _hiddenLayer = layer;
    }

    /// <summary>Predicts layer <paramref name="layer"/>'s experts from the remembered input of the previous layer
    /// and starts prefetching them on the idle workers (skipping those <paramref name="skip"/> says are elsewhere).
    /// No-op without a remembered input, or for experts that need <see cref="IExpertWeightProvider.Acquire"/>.</summary>
    public void Start(int layer, IExpertWeightProvider experts, Func<int, int, bool>? skip = null)
    {
        // Layer 0 has no previous layer in this step (the remembered input, if any, is an older one).
        bool ready = layer > 0 && _hiddenLayer == layer - 1;
        _hiddenLayer = -1;
        _predictedLayer = -1;
        if (!_b.Tuning.IdlePrefetch || !ready || layer >= _routers.Length || !_input.Covers(layer) ||
            experts.NeedsAcquire)
        {
            return;
        }
        long t0 = CpuProfiler.Start();
        ModelConfig c = _b.Config;
        int nExp = c.ExpertCount, k = c.ExpertUsedCount;
        _input.Predict(layer, _hidden.Floats, _x.Floats);
        _b.MatMul.Run(_routers[layer], _x.Floats, 1, _logits.Floats);
        float* logits = _logits.Floats;
        if (_predicted.Length < k)
        {
            _predicted = new int[k];
        }
        Span<bool> taken = stackalloc bool[nExp];
        _predictedCount = 0;
        for (int j = 0; j < k; j++)
        {
            int best = -1;
            for (int e = 0; e < nExp; e++)
            {
                if (!taken[e] && (best < 0 || logits[e] > logits[best]))
                {
                    best = e;
                }
            }
            if (best < 0)
            {
                break;
            }
            taken[best] = true;
            if (skip?.Invoke(layer, best) != true)
            {
                _predicted[_predictedCount++] = best;
            }
        }
        _predictedLayer = layer;
        _stats.Warmed += _predictedCount;

        // Gate and up of every predicted expert in rank order (the compute reads them first), then down.
        CpuThreadPool pool = _b.Pool;
        pool.ClearPrefetch();
        long budget = CpuBackend.PrefetchBudget;
        for (int pass = 0; pass < 2; pass++)
        {
            for (int j = 0; j < _predictedCount; j++)
            {
                ExpertWeights w = experts.Get(_predicted[j]);
                if (pass == 0)
                {
                    Queue(pool, w.Gate, ref budget);
                    Queue(pool, w.Up, ref budget);
                }
                else
                {
                    Queue(pool, w.Down, ref budget);
                }
            }
        }
        CpuProfiler.Stop("moe.warm-start", t0);
    }

    /// <summary>The experts predicted (and warmed) for layer <paramref name="layer"/> by its <see cref="Start"/>, empty
    /// when there was no prediction or it was scored already.</summary>
    public ReadOnlySpan<int> PredictedFor(int layer) =>
        _predictedLayer == layer ? _predicted.AsSpan(0, _predictedCount) : default;

    /// <summary>Counts how many of the warmed experts layer <paramref name="layer"/> used.</summary>
    public void Score(int layer, ReadOnlySpan<int> used)
    {
        if (_predictedLayer != layer)
        {
            return;
        }
        foreach (int e in used)
        {
            if (_predicted.AsSpan(0, _predictedCount).Contains(e))
            {
                _stats.WarmUsed++;
            }
        }
        _predictedLayer = -1;
    }

    private static void Queue(CpuThreadPool pool, in WeightRef w, ref long budget)
    {
        long bytes = Math.Min(w.ByteSize, budget);
        budget -= bytes;
        pool.QueuePrefetch(w.Data, bytes);
    }

    /// <summary>Drops what is left of the prefetch (the layer's experts are computed).</summary>
    public void Stop() => _b.Pool.ClearPrefetch();

    public void Dispose()
    {
        _hidden.Dispose();
        _routerQ.Dispose();
        _x.Dispose();
        _logits.Dispose();
    }
}
