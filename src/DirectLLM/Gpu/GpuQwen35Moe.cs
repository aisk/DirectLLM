using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Qwen3.5 MoE FFN on the GPU: the routed experts (<see cref="GpuMoeBlock"/>, any expert mode) plus the
/// shared expert, gated per token by sigmoid(ffn_gate_inp_shexp . norm(x)). The shared SwiGLU runs before the routed
/// experts (in <see cref="GpuBackend.Gate"/> / <see cref="GpuBackend.Up"/>, which the MoE block does not use) and is
/// scaled by the gate; its down projection accumulates into the hidden state after them.</summary>
public sealed class GpuSharedExpertBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuMoeBlock _moe;
    private readonly GpuBufferRange _norm;
    private readonly GpuBufferRange _gateInp;
    private readonly GpuWeight _gate, _up, _down;

    // Qwen4: no norm (the mixer leaves the input in Norm); the output goes to Y (see Run).
    private readonly bool _qwen4;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "gpu";

    public GpuMoeBlock Routed => _moe;

    /// <summary>Wraps <paramref name="moe"/> (owned by this block); uploads after it, in the order of
    /// <see cref="ArenaRequests"/>.</summary>
    public GpuSharedExpertBlock(GpuBackend backend, GgufFile f, int layer, GpuMoeBlock moe)
    {
        _b = backend;
        _moe = moe;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        _qwen4 = c.IsQwen4;
        if (!_qwen4)
        {
            _norm = backend.UploadVectors(f, p + "ffn_norm", nEmbd, p + c.FfnNormName);
        }
        _gateInp = backend.UploadVectors(f, p + "ffn_gate_inp_shexp", nEmbd, p + "ffn_gate_inp_shexp.weight");
        _gate = GpuWeight.Upload(backend, f, p + "ffn_gate_shexp.weight", nEmbd, nff);
        _up = GpuWeight.Upload(backend, f, p + "ffn_up_shexp.weight", nEmbd, nff);
        _down = GpuWeight.Upload(backend, f, p + "ffn_down_shexp.weight", nff, nEmbd);
    }

    /// <summary>Weight-arena requests of the shared expert (after <see cref="GpuMoeBlock.ArenaRequests"/>).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        if (!c.IsQwen4)
        {
            yield return (ulong)c.EmbeddingLength * 4;
        }
        yield return (ulong)c.EmbeddingLength * 4;
        foreach (string n in new[] { "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" })
        {
            yield return (ulong)f.GetTensor(p + n + ".weight").ByteSize;
        }
    }

    public static ulong WeightBytes(GgufFile f, ModelConfig c, int layer) =>
        ArenaRequests(f, c, layer).Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));

    /// <summary>Matrices that need GPU kernels.</summary>
    public static IEnumerable<string> MatrixNames(int layer) =>
        new[] { "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp" }.Select(n => $"blk.{layer}.{n}.weight");

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens;
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        GpuKernels k = _b.Kernels;
        _b.EnsureOnGpu(hidden);
        if (!_qwen4)
        {
            k.RmsNorm(_b.Hidden, _norm, _b.Norm, n, nEmbd, c.RmsEps);
        }
        _gate.MatMul(k, _b.Norm, n, _b.Gate);
        _up.MatMul(k, _b.Norm, n, _b.Up);
        k.SiluMul(_b.Gate, _b.Up, n * nff);
        k.ShexpScale(_b.Norm, _gateInp, _b.Gate, n, nEmbd, nff);
        if (_qwen4)
        {
            // Y = shared expert, then the routed experts add to it.
            _down.MatMul(k, _b.Gate, n, _b.Y!);
            _moe.Run(hidden, ctx);
            hidden.MarkOnDevice(_b);
            return;
        }
        _moe.Run(hidden, ctx); // overwrites Norm, adds the routed experts to Hidden
        _down.MatMul(k, _b.Gate, n, _b.Hidden, accumulate: true);
        hidden.MarkOnDevice(_b);
    }

    public void Dispose() => _moe.Dispose();
}
