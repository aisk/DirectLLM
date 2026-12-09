using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>A Qwen4 token mixer on the GPU: (the n-gram embedding on the PLE layer,) the hyper-connection mix, a Gated
/// DeltaNet (sigmoid gate) or QSA gated attention body, and the combine into every stream.</summary>
public sealed class GpuQwen4AttnBlock : IAttentionBlock
{
    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly GpuDeltaNetBlock? _deltaNet;
    private readonly GpuQsaAttention? _attn;
    private readonly GpuPle? _ple;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "gpu";

    public GpuQwen4AttnBlock(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        bool recurrent = c.Linear!.IsRecurrent(layer);
        if (c.Qwen4!.PleLayer == layer && !recurrent)
        {
            throw new NotSupportedException($"The n-gram embedding layer {layer} must be a recurrent layer");
        }
        // Upload order as GpuQwen4Blocks.AttentionArenaRequests.
        _mix = new GpuHcMixer(backend, f, $"blk.{layer}.hc_attn_", inject: true);
        if (recurrent)
        {
            _deltaNet = new GpuDeltaNetBlock(backend, f, layer, qwen4: true);
        }
        else
        {
            _attn = new GpuQsaAttention(backend, f, layer);
        }
        if (c.Qwen4.PleLayer == layer)
        {
            _ple = new GpuPle(backend, f, layer);
        }
    }

    public IKvLayer CreateKvLayer(int capacity)
    {
        if (_attn is not null)
        {
            return _attn.CreateKvLayer(capacity);
        }
        LinearAttentionConfig lc = _b.Config.Linear!;
        long extra = _ple?.StateFloats ?? 0;
        _b.CheckKvBudget(GpuDeltaNetStateLayer.TotalBytesFor(lc, extra));
        return new GpuDeltaNetStateLayer(_b, Layer, capacity, lc, extra, _ple?.HostInts ?? 0);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        int n = hidden.NTokens;
        GpuBackend b = _b;
        b.EnsureOnGpu(hidden);
        if (_deltaNet is not null)
        {
            var st = (GpuDeltaNetStateLayer)ctx.Kv[Layer];
            if (st.Position != ctx.Pos0)
            {
                throw new InvalidOperationException(
                    $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
            }
            st.BeginUpdate();
            _ple?.Record(ctx.Tokens.Span, st);
            _mix.Mix(b.Hidden, n, b.Norm);
            _deltaNet.Record(n, st.Conv, st.State, b.Y!);
            _mix.Combine(b.Y!, n, b.Hidden);
            hidden.MarkOnDevice(b);
            // Prompt batches leave a checkpoint behind (KvCache.Truncate can return to it); decode steps do not.
            st.Advance(n, checkpoint: ctx.Checkpoint);
            return;
        }
        _mix.Mix(b.Hidden, n, b.Norm);
        _attn!.Record(n, ctx, b.Y!);
        _mix.Combine(b.Y!, n, b.Hidden);
        hidden.MarkOnDevice(b);
    }

    public void Dispose() => _ple?.Dispose();
}
