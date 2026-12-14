using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>The MoE body of Qwen3.5 MoE and Qwen4 on the CPU: the routed experts (<see cref="CpuMoeBody"/>) plus the
/// shared expert, a SwiGLU FFN gated per token by sigmoid(ffn_gate_inp_shexp . x):
/// moe(x) + sigmoid(w . x) * down(silu(gate(x)) * up(x)). Accumulating, the routed experts are added first and the
/// shared expert after them.</summary>
internal sealed unsafe class CpuSharedExpertBody : ICpuBody
{
    private readonly CpuBackend _b;
    private readonly CpuMoeBody _moe;
    private readonly float* _gateInp;
    private readonly WeightRef _gate, _up, _down;

    public int Layer { get; }

    /// <summary>Wraps <paramref name="moe"/> (the layer's routed experts, owned by this body).</summary>
    public CpuSharedExpertBody(CpuBackend backend, GgufFile f, int layer, CpuMoeBody moe)
    {
        _b = backend;
        _moe = moe;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        _gateInp = CpuBlockUtil.F32Vector(f, p + "ffn_gate_inp_shexp.weight", nEmbd);
        _gate = CpuBlockUtil.Weight(f, p + "ffn_gate_shexp.weight");
        _up = CpuBlockUtil.Weight(f, p + "ffn_up_shexp.weight");
        _down = CpuBlockUtil.Weight(f, p + "ffn_down_shexp.weight");
        CpuBlockUtil.Check(_gate, nEmbd, nff);
        CpuBlockUtil.Check(_up, nEmbd, nff);
        CpuBlockUtil.Check(_down, nff, nEmbd);
    }

    /// <summary>The MoE body of layer <paramref name="layer"/>: the routed experts (from <paramref name="store"/>,
    /// null: the mmap), with the shared expert when the model has one.</summary>
    public static ICpuBody CreateMoe(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null)
    {
        var moe = new CpuMoeBody(backend, f, layer, store);
        return backend.Config.HasSharedExpert ? new CpuSharedExpertBody(backend, f, layer, moe) : moe;
    }

    public void Forward(float* input, int n, float* output, bool accumulate, float* residual, in BlockContext ctx)
    {
        int nEmbd = _b.Config.EmbeddingLength;
        float* o = _b.Scratch("shexp_o", (long)n * nEmbd);
        // The shared expert reads the input before the routed experts write the output (a pre-norm wrapper's output
        // is the hidden state).
        long t0 = CpuProfiler.Start();
        SharedExpert(input, n, o);
        CpuProfiler.Stop("shexp", t0);
        _moe.Forward(input, n, output, accumulate, residual, ctx);
        CpuOps.Add(output, o, (long)n * nEmbd);
    }

    /// <summary>o = sigmoid(w . x) * down(silu(gate(x)) * up(x)).</summary>
    private void SharedExpert(float* x, int n, float* o)
    {
        ModelConfig c = _b.Config;
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        CpuThreadPool pool = _b.Pool;
        float* gate = _b.Scratch("shexp_gate", (long)n * nff);
        float* up = _b.Scratch("shexp_up", (long)n * nff);
        CpuBlockUtil.MatMulShared(_b.MatMul, x, n, (_gate, (IntPtr)gate), (_up, (IntPtr)up));
        float* w = _gateInp;
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* g = gate + (long)t * nff;
                CpuOps.SiluMul(g, up + (long)t * nff, nff);
                float dot = 0;
                float* xr = x + (long)t * nEmbd;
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
