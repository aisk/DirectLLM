using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>State shared by the CPU blocks of one model: the worker pool, the matmul activation buffer and scratch.
/// Blocks run one at a time, so one set of scratch buffers serves every layer.</summary>
public sealed unsafe class CpuBackend : IDisposable
{
    public ModelConfig Config { get; }
    public CpuThreadPool Pool { get; }
    public CpuMatMul MatMul { get; }

    private readonly Dictionary<string, NativeBuffer> _scratch = new();
    private readonly NativeBuffer _rope = new();
    private int _ropePos0 = -1, _ropeCount;

    public CpuBackend(ModelConfig config, int threads)
    {
        Config = config;
        Pool = new CpuThreadPool(threads);
        MatMul = new CpuMatMul(Pool);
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
                CpuOps.RopeCache(pos0 + i, dims, Config.RopeFreqBase, t + (long)i * dims);
            }
            _ropePos0 = pos0;
            _ropeCount = n;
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
