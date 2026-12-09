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

    /// <summary>Wraps <paramref name="moe"/> (the layer's routed experts, owned by this block). Without
    /// <paramref name="preNorm"/> the block has no FFN norm and runs only through <see cref="Forward"/>.</summary>
    public CpuSharedExpertBlock(CpuBackend backend, GgufFile f, int layer, IBlockExecutor moe, bool preNorm = true)
    {
        _b = backend;
        _moe = moe;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        _norm = preNorm ? CpuBlockUtil.F32Vector(f, p + c.FfnNormName, nEmbd) : null;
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
        if (_norm is null)
        {
            throw new InvalidOperationException("A MoE block without its FFN norm runs through Forward");
        }
        ModelConfig c = _b.Config;
        int n = hidden.NTokens;
        int nEmbd = c.EmbeddingLength;
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("shexp_norm", (long)n * nEmbd);
        float* o = _b.Scratch("shexp_o", (long)n * nEmbd);

        // The shared expert reads x before the routed experts add to it.
        long t0 = CpuProfiler.Start();
        CpuBlockUtil.NormRows(_b.Pool, x, _norm, norm, n, nEmbd, c.RmsEps);
        SharedExpert(norm, n, o);
        CpuProfiler.Stop("shexp", t0);

        _moe.Run(hidden, ctx);
        CpuOps.Add(x, o, (long)n * nEmbd);
    }

    /// <summary>Without the norm and residual add (Qwen4): <paramref name="output"/> [n x n_embd] = moe(x) +
    /// shared(x) for the mixed input <paramref name="x"/> [n x n_embd]. <paramref name="residual"/>: what the
    /// store's lookahead predicts the next layer from (see <see cref="CpuMoeBlock.Forward"/>).</summary>
    public void Forward(float* x, int n, float* output, float* residual = null)
    {
        var moe = _moe as CpuMoeBlock ?? throw new InvalidOperationException("Forward needs CPU routed experts");
        int nEmbd = _b.Config.EmbeddingLength;
        float* o = _b.Scratch("shexp_o", (long)n * nEmbd);
        long t0 = CpuProfiler.Start();
        SharedExpert(x, n, o);
        CpuProfiler.Stop("shexp", t0);
        moe.Forward(x, n, output, residual);
        CpuOps.Add(output, o, (long)n * nEmbd);
    }

    /// <summary>o = sigmoid(w . norm) * down(silu(gate(norm)) * up(norm)).</summary>
    private void SharedExpert(float* norm, int n, float* o)
    {
        ModelConfig c = _b.Config;
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        CpuThreadPool pool = _b.Pool;
        float* gate = _b.Scratch("shexp_gate", (long)n * nff);
        float* up = _b.Scratch("shexp_up", (long)n * nff);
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
    }

    public void Dispose() => _moe.Dispose();
}
