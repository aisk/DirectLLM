using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The Qwen4 wrapper around a GPU body: the hyper-connection residual R [n x hc x n_embd] in
/// <see cref="GpuBackend.Hidden"/> is mixed into one input in <see cref="GpuBackend.Norm"/> (<see cref="GpuHcMixer"/>),
/// the body writes its output to the Y scratch (<see cref="ScratchNames.Y"/>), and the combine adds Y into every
/// stream. On the n-gram
/// embedding layer, <see cref="GpuPle"/> first adds into R (it keeps its history in the layer's recurrent state). An
/// FFN or MoE block ends the layer (<see cref="GpuBackend.EndLayer"/> may submit).
///
/// A fused mixer (mix fused into the input's first use, or the combine fused into the body's last kernel through
/// <see cref="GpuBodyOutput"/>) is another wrapper over the same bodies.</summary>
public class GpuHyperConnectionBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly GpuPle? _ple;
    private readonly GpuBodyOutput _output;

    /// <summary>Uploads the mixer <paramref name="mixerPrefix"/>, then creates the body and the n-gram embedding, in
    /// <see cref="Manifest"/> order.</summary>
    public GpuHyperConnectionBlock(GpuBackend backend, GgufFile f, int layer, BlockKind kind, string mixerPrefix,
        Func<IGpuBody> body, Func<GpuPle>? ple = null)
    {
        _b = backend;
        Layer = layer;
        Kind = kind;
        _mix = new GpuHcMixer(backend, f, mixerPrefix, inject: true);
        Body = body();
        _ple = ple?.Invoke();
        _output = new GpuBodyOutput(backend.Scratch[ScratchNames.Y]);
    }

    /// <summary>A hyper-connection block's manifest: the mixer (with inject) and its combine, the body, and the
    /// n-gram embedding on its layer (<paramref name="ple"/>).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, string mixerPrefix, BlockManifest body,
        BlockManifest? ple = null) =>
        GpuHcMixer.Manifest(f, c, mixerPrefix, inject: true).Then(BlockManifest.Of(1, [])).Then(body)
            .Then(ple ?? BlockManifest.Empty);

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
        _ple?.Record(ctx.Tokens.Span, (GpuDeltaNetStateLayer)ctx.Kv[Layer]);
        _mix.Mix(b.Hidden, n, b.Norm);
        Body.Record(b.Norm, n, ctx, _output, accumulate: false);
        _mix.Combine(_output.Range, n, b.Hidden);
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
}

/// <summary>A hyper-connection token mixer (Qwen4's Gated DeltaNet and QSA attention): the body also creates the
/// layer's session state.</summary>
public sealed class GpuHyperConnectionAttention(GpuBackend backend, GgufFile f, int layer, Func<IGpuAttentionBody> body,
    Func<GpuPle>? ple = null)
    : GpuHyperConnectionBlock(backend, f, layer, BlockKind.Attention, $"blk.{layer}.hc_attn_", body, ple),
        IAttentionBlock
{
    public IKvLayer CreateKvLayer(int capacity) => ((IGpuAttentionBody)Body).CreateKvLayer(capacity);
}
