using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The MoE body with Qwen3.5 / Qwen4's shared expert on the GPU: the routed experts (<see cref="GpuMoeBody"/>,
/// any expert mode) plus the shared SwiGLU expert, gated per token by sigmoid(ffn_gate_inp_shexp . x). The shared
/// expert runs first (in <see cref="GpuBackend.Gate"/> / <see cref="GpuBackend.Up"/>, which the routed body does not
/// use) and is scaled by the gate. Its down projection is added after the routed experts into an accumulated output
/// (Qwen3.5: the hidden state), and written before them into a written one (Qwen4: Y, which the routed experts then
/// add to).</summary>
internal sealed class GpuSharedExpertBody : IGpuBody
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _gateInp;
    private readonly GpuWeight _gate, _up, _down;

    /// <summary>Gate and up stacked by rows when they share a type: a one-token step runs one matvec for both
    /// (each row as before), larger batches the halves (_gate and _up are views of it).</summary>
    private readonly GpuWeight? _gateUp;

    public int Layer { get; }

    public GpuMoeBody Routed { get; }

    /// <summary>Wraps <paramref name="routed"/> (owned by this body); uploads after it, in the order of
    /// <see cref="Manifest"/>.</summary>
    public GpuSharedExpertBody(GpuBackend backend, GgufFile f, int layer, GpuMoeBody routed)
    {
        _b = backend;
        Routed = routed;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        _gateInp = backend.UploadVectors(f, p + "ffn_gate_inp_shexp", nEmbd, p + "ffn_gate_inp_shexp.weight");
        if (StacksGateUp(f, nEmbd, p))
        {
            GpuWeight stack = GpuWeight.UploadRows(backend, f, p + "ffn_gate+up_shexp", nEmbd,
                [p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"], [nff, nff]);
            _gateUp = stack;
            _gate = stack.RowRange(0, nff);
            _up = stack.RowRange(nff, nff);
        }
        else
        {
            _gate = GpuWeight.Upload(backend, f, p + "ffn_gate_shexp.weight", nEmbd, nff);
            _up = GpuWeight.Upload(backend, f, p + "ffn_up_shexp.weight", nEmbd, nff);
        }
        _down = GpuWeight.Upload(backend, f, p + "ffn_down_shexp.weight", nff, nEmbd);
    }

    private static bool StacksGateUp(GgufFile f, int nEmbd, string p) =>
        GpuWeight.CanStackRows(f, nEmbd, p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight");

    /// <summary>The MoE body of layer <paramref name="layer"/>: the routed experts, with the shared expert when the
    /// model has one.</summary>
    public static IGpuBody CreateMoe(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer)
    {
        var routed = new GpuMoeBody(backend, moe, f, layer);
        return backend.Config.HasSharedExpert ? new GpuSharedExpertBody(backend, f, layer, routed) : routed;
    }

    /// <summary>The manifest of the MoE body of layer <paramref name="layer"/> (<see cref="CreateMoe"/>): the routed
    /// experts, then the shared expert when the model has one.</summary>
    public static BlockManifest MoeManifest(GgufFile f, ModelConfig c, int layer) =>
        c.HasSharedExpert ? GpuMoeBody.Manifest(f, c, layer).Then(Manifest(f, c, layer)) : GpuMoeBody.Manifest(f, c, layer);

    /// <summary>Scratch of the MoE body of <see cref="CreateMoe"/>.</summary>
    public static IEnumerable<ScratchBuffer> MoeScratch(ModelConfig c) =>
        c.HasSharedExpert ? GpuMoeBody.Scratch(c).Concat(Scratch(c)) : GpuMoeBody.Scratch(c);

    /// <summary>The shared expert's manifest (after the routed body's): its gate input and SwiGLU matrices, and its
    /// decode kernels (gate, up, silu, gate scale, down; stacked: gate|up, the fused SwiGLU and gate scale, down).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        bool stack = StacksGateUp(f, c.EmbeddingLength, p);
        WeightSpec[] gateUp = stack
            ? [WeightSpec.StackedMatrix(f, p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight")]
            : [WeightSpec.Matrix(f, p + "ffn_gate_shexp.weight"), WeightSpec.Matrix(f, p + "ffn_up_shexp.weight")];
        return BlockManifest.Of(stack ? 3 : 5,
        [
            WeightSpec.Vectors(c.EmbeddingLength, p + "ffn_gate_inp_shexp.weight"),
            .. gateUp,
            WeightSpec.Matrix(f, p + "ffn_down_shexp.weight"),
        ]);
    }

    /// <summary>Scratch: the shared expert's gate and up activations (up holds both of a stacked matvec
    /// batch).</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
    [
        ScratchBuffer.PerToken(ScratchNames.Gate, c.SharedExpertFeedForwardLength),
        ScratchBuffer.PerToken(ScratchNames.Up, 2 * c.SharedExpertFeedForwardLength),
    ];

    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        if (Routed.RoutesAhead(n, ctx))
        {
            RecordAhead(input, n, ctx, output, accumulate);
            return;
        }
        RecordShared(input, n);
        if (accumulate)
        {
            Routed.Record(input, n, ctx, output, accumulate: true);
            _down.MatMul(_b.Kernels, _b.Gate, n, output.Range, accumulate: true);
        }
        else
        {
            _down.MatMul(_b.Kernels, _b.Gate, n, output.Range);
            Routed.Record(input, n, ctx, output, accumulate: true);
        }
    }

    /// <summary>Route-ahead (<see cref="GpuMoeBody.RoutesAhead"/>): the routed body's routing is submitted first, then
    /// the context's other token mixers (<see cref="BlockContext.Ahead"/>) and the shared expert are recorded while the
    /// CPU resolves the routed experts; both bodies read the routed body's copy of the input, which the mixers leave
    /// alone. The shared and routed outputs are added in the same order as without route-ahead.</summary>
    private void RecordAhead(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        GpuMoeShared m = Routed.Shared;
        GpuBufferRange copy = m.AheadInput(input, n);
        Action ahead = ctx.Ahead!;
        Routed.Record(copy, n, ctx, output, accumulate: true, () =>
        {
            _b.RunAside(ahead);
            RecordShared(copy, n);
            if (!accumulate)
            {
                _down.MatMul(_b.Kernels, _b.Gate, n, output.Range);
            }
        });
        if (accumulate)
        {
            _down.MatMul(_b.Kernels, _b.Gate, n, output.Range, accumulate: true);
        }
    }

    /// <summary>The shared expert's gated activation of <paramref name="n"/> tokens of <paramref name="input"/> into
    /// <see cref="GpuBackend.Gate"/>, for its down projection.</summary>
    private void RecordShared(GpuBufferRange input, int n)
    {
        ModelConfig c = _b.Config;
        int nEmbd = c.EmbeddingLength, nff = c.SharedExpertFeedForwardLength;
        GpuKernels k = _b.Kernels;
        if (n <= GpuKernels.MatVecMaxRows && _gateUp is { } gateUp)
        {
            // [gate | up] per token into Up, then silu(gate) * up * sigmoid(gate_inp . x) into Gate in one kernel.
            gateUp.MatMul(k, input, n, _b.Up);
            k.ShexpSwiglu(input, _gateInp, _b.Up, _b.Gate, n, nEmbd, nff);
        }
        else
        {
            _gate.MatMul(k, input, n, _b.Gate);
            _up.MatMul(k, input, n, _b.Up);
            k.SiluMul(_b.Gate, _b.Up, n * nff);
            k.ShexpScale(input, _gateInp, _b.Gate, n, nEmbd, nff);
        }
    }

    public void Dispose() => Routed.Dispose();
}
