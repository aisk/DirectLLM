using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The math of one GPU block without its residual handling: what a layer computes from one input row per
/// token. A wrapper (<see cref="GpuPreNormBlock"/> for Qwen3/3.5, <see cref="GpuHyperConnectionBlock"/> for Qwen4)
/// prepares the input, calls the body and folds its output back into the hidden state, so the same body serves both.
///
/// Contract: <see cref="Record"/> reads <c>input</c> [n x n_embd] and writes <c>output</c> [n x n_embd], or adds into
/// it with <c>accumulate</c>. It does not touch <see cref="GpuBackend.Hidden"/> (except the MoE body's read-only
/// expert lookahead, see <see cref="GpuMoeBody"/>), nor the wrapper's scratch (<see cref="GpuBackend.Norm"/> is the
/// input the wrappers pass; Y and the HC buffers, <see cref="GpuHyperConnectionBlock.Scratch"/>, belong to the
/// hyper-connection wrapper). Records only: the wrapper owns <see cref="GpuBackend.EnsureOnGpu"/>,
/// <see cref="HiddenState.MarkOnDevice"/> and the layer's submit (<see cref="GpuBackend.EndLayer"/>).
///
/// Each body declares its weights (a static <c>Manifest</c>, in upload order: the weight manifest the planner and
/// the support check read) and its scratch (a static <c>Scratch</c>; it takes the buffers from
/// <see cref="GpuBackend.Scratch"/> by name).</summary>
internal interface IGpuBody : IDisposable
{
    int Layer { get; }

    /// <summary>Called first for each batch, before the wrapper records anything of the layer: checks the session
    /// state and opens it for an update (a recurrent body's state, a KV range).</summary>
    void Begin(int n, in BlockContext ctx)
    {
    }

    /// <summary>Records the body for <paramref name="n"/> tokens of <paramref name="input"/> into
    /// <paramref name="output"/>: written, or added to with <paramref name="accumulate"/>.</summary>
    void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate);

    /// <summary>Called after the wrapper recorded the whole layer: commits the batch to the session state (a
    /// recurrent body advances and checkpoints).</summary>
    void End(int n, in BlockContext ctx)
    {
    }
}

/// <summary>A token-mixer body (attention, Gated DeltaNet): also creates its layer's session state.</summary>
internal interface IGpuAttentionBody : IGpuBody
{
    IKvLayer CreateKvLayer(int capacity);
}

/// <summary>Where a body's result goes, chosen by its wrapper: <see cref="Range"/> [n x n_embd] (the hidden state of
/// a pre-norm block, the block output Y of a hyper-connection block). A body writes its last projection there; the MoE
/// body's last kernel, the weighted expert combine, goes through <see cref="AddExperts"/>, which a fused wrapper can
/// override to fold its own combine into it (e.g. MoE combine + hyper-connection combine in one kernel) without
/// changing the body. A wrapper creates its output once, so recording allocates nothing.</summary>
internal class GpuBodyOutput(GpuBufferRange range)
{
    public GpuBufferRange Range { get; } = range;

    /// <summary>Range += sum over each token's experts of weight x down (+ <paramref name="extra"/>, the experts the
    /// CPU computed): <c>moe_combine.hlsl</c>.</summary>
    public virtual void AddExperts(GpuKernels k, GpuBufferRange down, GpuBufferRange weights, GpuBufferRange table,
        GpuBufferRange? extra, int n, int nEmbd, int expertsPerToken) =>
        k.MoeCombine(down, weights, table, extra, Range, n, nEmbd, expertsPerToken);
}
