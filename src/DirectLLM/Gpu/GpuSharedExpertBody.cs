using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The MoE body with Qwen3.5 / Qwen4's shared expert on the GPU: the routed experts (<see cref="GpuMoeBody"/>,
/// any expert mode) plus the shared SwiGLU expert, gated per token by sigmoid(ffn_gate_inp_shexp . x). The shared
/// expert runs first (in <see cref="GpuBackend.Gate"/> / <see cref="GpuBackend.Up"/>, which the routed body does not
/// use) and is scaled by the gate. Its down projection is added after the routed experts into an accumulated output
/// (Qwen3.5: the hidden state), and written before them into a written one (Qwen4: Y, which the routed experts then
/// add to).</summary>
public sealed class GpuSharedExpertBody : IGpuBody
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _gateInp;
    private readonly GpuWeight _gate, _up, _down;

    public int Layer { get; }

    public GpuMoeBody Routed { get; }

    /// <summary>Wraps <paramref name="routed"/> (owned by this body); uploads after it, in the order of
    /// <see cref="ArenaRequests"/>.</summary>
    public GpuSharedExpertBody(GpuBackend backend, GgufFile f, int layer, GpuMoeBody routed)
    {
        _b = backend;
        Routed = routed;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        _gateInp = backend.UploadVectors(f, p + "ffn_gate_inp_shexp", nEmbd, p + "ffn_gate_inp_shexp.weight");
        _gate = GpuWeight.Upload(backend, f, p + "ffn_gate_shexp.weight", nEmbd, nff);
        _up = GpuWeight.Upload(backend, f, p + "ffn_up_shexp.weight", nEmbd, nff);
        _down = GpuWeight.Upload(backend, f, p + "ffn_down_shexp.weight", nff, nEmbd);
    }

    /// <summary>The MoE body of layer <paramref name="layer"/>: the routed experts, with the shared expert when the
    /// model has one.</summary>
    public static IGpuBody CreateMoe(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer)
    {
        var routed = new GpuMoeBody(backend, moe, f, layer);
        return backend.Config.HasSharedExpert ? new GpuSharedExpertBody(backend, f, layer, routed) : routed;
    }

    /// <summary>Weight-arena requests of the MoE body of layer <paramref name="layer"/> in upload order: the router,
    /// then the shared expert when the model has one.</summary>
    public static IEnumerable<ulong> MoeArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        GpuMoeBody.ArenaRequests(f, c, layer).Concat(c.HasSharedExpert ? ArenaRequests(f, c, layer) : []);

    /// <summary>Weight-arena requests of the shared expert (after <see cref="GpuMoeBody.ArenaRequests"/>).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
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

    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        ModelConfig c = _b.Config;
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        GpuKernels k = _b.Kernels;
        _gate.MatMul(k, input, n, _b.Gate);
        _up.MatMul(k, input, n, _b.Up);
        k.SiluMul(_b.Gate, _b.Up, n * nff);
        k.ShexpScale(input, _gateInp, _b.Gate, n, nEmbd, nff);
        if (accumulate)
        {
            Routed.Record(input, n, ctx, output, accumulate: true);
            _down.MatMul(k, _b.Gate, n, output.Range, accumulate: true);
        }
        else
        {
            _down.MatMul(k, _b.Gate, n, output.Range);
            Routed.Record(input, n, ctx, output, accumulate: true);
        }
    }

    public void Dispose() => Routed.Dispose();
}
