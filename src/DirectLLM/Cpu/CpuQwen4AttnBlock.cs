using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>A Qwen4 token mixer: (the n-gram embedding on the PLE layer,) hyper-connection mix, then a Gated DeltaNet
/// (sigmoid gate) or a QSA gated attention body, then the combine into every stream.</summary>
public sealed unsafe class CpuQwen4AttnBlock : IAttentionBlock
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;
    private readonly CpuDeltaNetBlock? _deltaNet;
    private readonly CpuQsaAttention? _attn;
    private readonly CpuPle? _ple;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "cpu";

    public CpuQwen4AttnBlock(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        _mix = new CpuHcMixer(backend, f, $"blk.{layer}.hc_attn_", inject: true);
        bool recurrent = c.Linear!.IsRecurrent(layer);
        if (recurrent)
        {
            _deltaNet = new CpuDeltaNetBlock(backend, f, layer, qwen4: true);
        }
        else
        {
            _attn = new CpuQsaAttention(backend, f, layer);
        }
        if (c.Qwen4!.PleLayer == layer)
        {
            if (!recurrent)
            {
                throw new NotSupportedException($"The n-gram embedding layer {layer} must be a recurrent layer");
            }
            _ple = new CpuPle(backend, f, layer);
        }
    }

    public IKvLayer CreateKvLayer(int capacity) =>
        _attn is not null ? _attn.CreateKvLayer(capacity)
        : _ple is not null ? new DeltaNetStateLayer(capacity, _b.Config.Linear!, _ple.StateFloats)
        : _deltaNet!.CreateKvLayer(capacity);

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength, hc = c.Qwen4!.HcCount;
        float* r = hidden.Pointer;
        if (_ple is not null)
        {
            var st = (DeltaNetStateLayer)ctx.Kv[Layer];
            if (st.Position != ctx.Pos0)
            {
                throw new InvalidOperationException(
                    $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
            }
            _ple.Apply(r, n, ctx.Tokens.Span, st.Extra);
        }
        float* mixed = _b.Scratch("hc.mixed", (long)n * nEmbd);
        float* inject = _b.Scratch("hc.inject", (long)n * hc);
        float* y = _b.Scratch("hc.y", (long)n * nEmbd);
        _mix.Mix(r, n, mixed, inject);
        if (_deltaNet is not null)
        {
            _deltaNet.Forward(mixed, n, y, ctx);
        }
        else
        {
            _attn!.Forward(mixed, n, y, ctx);
        }
        CpuHcMixer.Combine(_b.Pool, r, y, inject, n, hc, nEmbd);
    }

    public void Dispose() => _deltaNet?.Dispose();
}
