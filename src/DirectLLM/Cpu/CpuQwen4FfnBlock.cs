using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>A Qwen4 FFN: hyper-connection mix, routed experts plus the gated shared expert, combine.</summary>
public sealed unsafe class CpuQwen4FfnBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;
    private readonly CpuSharedExpertBlock? _shared;
    private readonly CpuMoeBlock? _moe;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "cpu";

    public CpuQwen4FfnBlock(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null)
    {
        _b = backend;
        Layer = layer;
        _mix = new CpuHcMixer(backend, f, $"blk.{layer}.hc_ffn_", inject: true);
        var moe = new CpuMoeBlock(backend, f, layer, store, preNorm: false);
        if (backend.Config.HasSharedExpert)
        {
            _shared = new CpuSharedExpertBlock(backend, f, layer, moe, preNorm: false);
        }
        else
        {
            _moe = moe;
        }
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength, hc = c.Qwen4!.HcCount;
        float* r = hidden.Pointer;
        float* mixed = _b.Scratch("hc.mixed", (long)n * nEmbd);
        float* inject = _b.Scratch("hc.inject", (long)n * hc);
        float* y = _b.Scratch("hc.y", (long)n * nEmbd);
        _mix.Mix(r, n, mixed, inject);
        if (_shared is not null)
        {
            _shared.Forward(mixed, n, y, r);
        }
        else
        {
            _moe!.Forward(mixed, n, y, r);
        }
        CpuHcMixer.Combine(_b.Pool, r, y, inject, n, hc, nEmbd);
    }

    public void Dispose()
    {
        _shared?.Dispose();
        _moe?.Dispose();
    }
}
