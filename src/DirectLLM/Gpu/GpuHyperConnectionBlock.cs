using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The Qwen4 wrapper around a GPU body: the hyper-connection residual R [n x hc x n_embd] in
/// <see cref="GpuBackend.Hidden"/> is mixed into one input in <see cref="GpuBackend.Norm"/> (<see cref="GpuHcMixer"/>),
/// the body writes its output to the Y scratch (<see cref="ScratchNames.Y"/>), and the combine adds Y into every
/// stream. On the n-gram embedding layer, <see cref="GpuPle"/> first adds into R (it keeps its history in the layer's
/// recurrent state). An FFN or MoE block ends the layer (<see cref="GpuBackend.EndLayer"/> may submit).
///
/// Fusion (<see cref="GpuBackend.FuseHyperConnections"/>):
/// - decode-sized batches mix in the two fused dispatches (<see cref="GpuHcMixer.MixFused"/>);
/// - the MoE body's expert combine adds into R directly with the combine weights (its <see cref="GpuBodyOutput"/>
///   overrides <see cref="GpuBodyOutput.AddExperts"/>), so the block has no combine of its own;
/// - a fused token mixer leaves its combine pending (<see cref="GpuBackend.PendingResidual"/>) and the FFN mixer of
///   the same layer applies it inside its fused kernels; anything else that reads R first records it alone.</summary>
internal class GpuHyperConnectionBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly GpuPle? _ple;
    private readonly HcBodyOutput _output;

    /// <summary>Uploads the mixer <paramref name="mixerPrefix"/>, then creates the body and the n-gram embedding, in
    /// <see cref="Manifest"/> order.</summary>
    public GpuHyperConnectionBlock(GpuBackend backend, GgufFile f, int layer, BlockKind kind, string mixerPrefix,
        Func<IGpuBody> body, Func<GpuPle>? ple = null)
    {
        _b = backend;
        Layer = layer;
        Kind = kind;
        _mix = new GpuHcMixer(backend, f, mixerPrefix, inject: true,
            kind == BlockKind.Attention ? ScratchNames.HcDown : ScratchNames.HcDownFfn);
        Body = body();
        _ple = ple?.Invoke();
        _output = new HcBodyOutput(backend, _mix, backend.Scratch[ScratchNames.Y]);
    }

    /// <summary>A hyper-connection block's manifest: the mixer (with inject) and its combine, the body, and the
    /// n-gram embedding on its layer (<paramref name="ple"/>). The combine is a kernel of its own only for a token
    /// mixer whose mixer cannot fuse (otherwise it runs inside the next mixer's kernels, or for the MoE inside the
    /// expert combine).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, string mixerPrefix, BlockManifest body,
        BlockManifest? ple = null)
    {
        bool combineKernel = !body.HasExperts && !GpuHcMixer.Fusable(f, c, mixerPrefix, inject: true);
        return GpuHcMixer.Manifest(f, c, mixerPrefix, inject: true).Then(BlockManifest.Of(combineKernel ? 1 : 0, []))
            .Then(body).Then(ple ?? BlockManifest.Empty);
    }

    /// <summary>Scratch: the mixer's (<see cref="GpuHcMixer.Scratch"/>) and the block output Y [n_embd] that the
    /// combine adds into every stream.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
        GpuHcMixer.Scratch(c).Append(ScratchBuffer.PerToken(ScratchNames.Y, c.EmbeddingLength));

    public int Layer { get; }
    public BlockKind Kind { get; }
    public string Device => "gpu";
    public IGpuBody Body { get; }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        GpuBackend b = _b;
        int n = hidden.NTokens;
        b.EnsureOnGpu(hidden);
        Body.Begin(n, ctx);
        bool fused = _mix.CanFuse(n);
        // Only the FFN mixer right after its layer's token mixer takes that block's combine.
        HcPendingCombine? pending = b.PendingResidual as HcPendingCombine;
        if (b.PendingResidual is not null &&
            (pending is null || !fused || pending.Layer != Layer || Kind == BlockKind.Attention || _ple is not null))
        {
            b.FlushPendingResidual();
            pending = null;
        }
        b.PendingResidual = null;
        _ple?.Record(ctx.Tokens.Span, ctx.History, (GpuDeltaNetStateLayer)ctx.Kv[Layer], ctx.NextTokens.Span);
        if (fused)
        {
            _mix.MixFused(b.Hidden, n, b.Norm, pending);
        }
        else
        {
            _mix.Mix(b.Hidden, n, b.Norm);
        }
        _output.Combined = false;
        Body.Record(b.Norm, n, ctx, _output, accumulate: false);
        if (!_output.Combined)
        {
            if (fused && Kind == BlockKind.Attention)
            {
                b.PendingResidual = _mix.Pending(_output.Range, n, Layer);
            }
            else
            {
                _mix.Combine(_output.Range, n, b.Hidden);
            }
        }
        hidden.MarkOnDevice(b);
        Body.End(n, ctx);
        if (Kind != BlockKind.Attention)
        {
            b.EndLayer(n);
        }
    }

    public void Dispose()
    {
        Body.Dispose();
        _ple?.Dispose();
    }

    /// <summary>The body output Y; the MoE body's expert combine adds Y and the experts into every stream of R at
    /// once (<see cref="GpuHcMixer.CombineExperts"/>, ds4's moe_reduce) and marks the block combined.</summary>
    private sealed class HcBodyOutput(GpuBackend backend, GpuHcMixer mix, GpuBufferRange y) : GpuBodyOutput(y)
    {
        public bool Combined { get; set; }

        public override void AddExperts(GpuKernels k, GpuBufferRange down, GpuBufferRange weights,
            GpuBufferRange table, GpuBufferRange? extra, int n, int nEmbd, int expertsPerToken)
        {
            if (!backend.FuseHyperConnections)
            {
                base.AddExperts(k, down, weights, table, extra, n, nEmbd, expertsPerToken);
                return;
            }
            mix.CombineExperts(k, down, weights, table, extra, Range, backend.Hidden, n, expertsPerToken);
            Combined = true;
        }
    }
}

/// <summary>A hyper-connection token mixer (Qwen4's Gated DeltaNet and QSA attention): the body also creates the
/// layer's session state.</summary>
internal sealed class GpuHyperConnectionAttention(GpuBackend backend, GgufFile f, int layer, Func<IGpuAttentionBody> body,
    Func<GpuPle>? ple = null)
    : GpuHyperConnectionBlock(backend, f, layer, BlockKind.Attention, $"blk.{layer}.hc_attn_", body, ple),
        IAttentionBlock
{
    public IKvLayer CreateKvLayer(int capacity) => ((IGpuAttentionBody)Body).CreateKvLayer(capacity);
}
