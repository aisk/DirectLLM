using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>Qwen3.5 MoE FFN on the CPU: the routed experts (<see cref="CpuMoeBlock"/>, which norms the hidden state
/// itself) plus the shared expert, a SwiGLU FFN gated per token by sigmoid(ffn_gate_inp_shexp . norm(x)):
/// x += moe(norm(x)) + sigmoid(w . norm(x)) * down(silu(gate(norm(x))) * up(norm(x))).</summary>
public sealed unsafe class CpuSharedExpertBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly IBlockExecutor _moe;
    private readonly float* _norm;
    private readonly float* _gateInp;
    private readonly WeightRef _gate, _up, _down;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => _moe.Device;

    /// <summary>Wraps <paramref name="moe"/> (the layer's routed experts, owned by this block).</summary>
    public CpuSharedExpertBlock(CpuBackend backend, GgufFile f, int layer, IBlockExecutor moe)
    {
        _b = backend;
        _moe = moe;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        _norm = CpuBlockUtil.F32Vector(f, p + c.FfnNormName, nEmbd);
        _gateInp = CpuBlockUtil.F32Vector(f, p + "ffn_gate_inp_shexp.weight", nEmbd);
        _gate = CpuBlockUtil.Weight(f, p + "ffn_gate_shexp.weight");
        _up = CpuBlockUtil.Weight(f, p + "ffn_up_shexp.weight");
        _down = CpuBlockUtil.Weight(f, p + "ffn_down_shexp.weight");
        CpuBlockUtil.Check(_gate, nEmbd, nff);
        CpuBlockUtil.Check(_up, nEmbd, nff);
        CpuBlockUtil.Check(_down, nff, nEmbd);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens;
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        CpuThreadPool pool = _b.Pool;
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("shexp_norm", (long)n * nEmbd);
        float* gate = _b.Scratch("shexp_gate", (long)n * nff);
        float* up = _b.Scratch("shexp_up", (long)n * nff);
        float* o = _b.Scratch("shexp_o", (long)n * nEmbd);

        // The shared expert reads x before the routed experts add to it.
        long t0 = CpuProfiler.Start();
        CpuBlockUtil.NormRows(pool, x, _norm, norm, n, nEmbd, c.RmsEps);
        CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_gate, (IntPtr)gate), (_up, (IntPtr)up));
        float* w = _gateInp;
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* g = gate + (long)t * nff;
                CpuOps.SiluMul(g, up + (long)t * nff, nff);
                float dot = 0;
                float* xr = norm + (long)t * nEmbd;
                for (int i = 0; i < nEmbd; i++)
                {
                    dot += xr[i] * w[i];
                }
                float scale = 1f / (1f + MathF.Exp(-dot));
                for (int j = 0; j < nff; j++)
                {
                    g[j] *= scale; // gating the down projection's input gates its output
                }
            }
        });
        _b.MatMul.Run(_down, gate, n, o);
        CpuProfiler.Stop("shexp", t0);

        _moe.Run(hidden, ctx);
        CpuOps.Add(x, o, (long)n * nEmbd);
    }

    public void Dispose() => _moe.Dispose();
}
