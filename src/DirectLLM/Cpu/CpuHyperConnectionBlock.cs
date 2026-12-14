using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The Qwen4 wrapper around a CPU body (as <see cref="Gpu.GpuHyperConnectionBlock"/> on the GPU): the
/// hyper-connection residual R [n x hc x n_embd] is mixed into one input (<see cref="CpuHcMixer"/>, which replaces the
/// pre-norm), the body writes its output Y, and the combine adds Y into every stream with its own weight. On the n-gram
/// embedding layer, <see cref="CpuPle"/> first adds into R (it keeps its history in the layer's recurrent
/// state).</summary>
internal unsafe class CpuHyperConnectionBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;
    private readonly CpuPle? _ple;

    /// <param name="mixerPrefix">The mixer's tensors: "blk.N.hc_attn_" or "blk.N.hc_ffn_".</param>
    public CpuHyperConnectionBlock(CpuBackend backend, GgufFile f, int layer, BlockKind kind, string mixerPrefix,
        ICpuBody body, CpuPle? ple = null)
    {
        _b = backend;
        Layer = layer;
        Kind = kind;
        _mix = new CpuHcMixer(backend, f, mixerPrefix, inject: true);
        Body = body;
        _ple = ple;
    }

    public int Layer { get; }
    public BlockKind Kind { get; }
    public string Device => "cpu";
    public ICpuBody Body { get; }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength, hc = c.Qwen4!.HcCount;
        float* r = hidden.Pointer;
        if (_ple is not null)
        {
            DeltaNetStateLayer st = CpuDeltaNetBody.StateOf(ctx, Layer);
            st.OpenBatch(n);
            _ple.Apply(r, n, ctx.Tokens.Span, ctx.History, st);
        }
        float* mixed = _b.Scratch("hc.mixed", (long)n * nEmbd);
        float* inject = _b.Scratch("hc.inject", (long)n * hc);
        float* y = _b.Scratch("hc.y", (long)n * nEmbd);
        _mix.Mix(r, n, mixed, inject);
        Body.Forward(mixed, n, y, accumulate: false, residual: r, ctx);
        CpuHcMixer.Combine(_b.Pool, r, y, inject, n, hc, nEmbd);
    }

    public void Dispose() => Body.Dispose();
}

/// <summary>A hyper-connection token mixer (Qwen4's Gated DeltaNet and QSA attention): the body also creates the
/// layer's session state.</summary>
internal sealed class CpuHyperConnectionAttention(CpuBackend backend, GgufFile f, int layer, ICpuAttentionBody body,
    CpuPle? ple = null)
    : CpuHyperConnectionBlock(backend, f, layer, BlockKind.Attention, $"blk.{layer}.hc_attn_", body, ple),
        IAttentionBlock
{
    public IKvLayer CreateKvLayer(int capacity) => ((ICpuAttentionBody)Body).CreateKvLayer(capacity);
}
