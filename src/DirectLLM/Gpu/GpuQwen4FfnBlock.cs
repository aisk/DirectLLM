using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>A Qwen4 FFN on the GPU: the hyper-connection mix, the routed experts (any expert mode) plus the gated
/// shared expert into <see cref="GpuBackend.Y"/>, and the combine.</summary>
public sealed class GpuQwen4FfnBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly IBlockExecutor _inner;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "gpu";

    /// <summary>The routed-expert block (tests, expert statistics).</summary>
    public GpuMoeBlock Routed { get; }

    public GpuQwen4FfnBlock(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        _mix = new GpuHcMixer(backend, f, $"blk.{layer}.hc_ffn_", inject: true);
        Routed = new GpuMoeBlock(backend, moe, f, layer);
        _inner = backend.Config.HasSharedExpert ? new GpuSharedExpertBlock(backend, f, layer, Routed) : Routed;
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        int n = hidden.NTokens;
        b.EnsureOnGpu(hidden);
        _mix.Mix(b.Hidden, n, b.Norm);
        if (!c.HasSharedExpert)
        {
            b.Kernels.Zero(b.Y!.Slice(0, (ulong)n * (ulong)c.EmbeddingLength * 4));
        }
        _inner.Run(hidden, ctx); // routed (+ shared) experts into Y
        _mix.Combine(b.Y!, n, b.Hidden);
        hidden.MarkOnDevice(b);
    }

    public void Dispose() => _inner.Dispose();
}
