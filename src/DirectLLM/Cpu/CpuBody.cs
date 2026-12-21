using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The math of one CPU block without its residual handling, as <see cref="Gpu.IGpuBody"/> on the GPU: what a
/// layer computes from one input row per token. A wrapper (<see cref="CpuPreNormBlock"/> for Qwen3 MoE and Qwen3.5,
/// <see cref="CpuHyperConnectionBlock"/> for Qwen4) prepares the input, calls the body and folds its output back into
/// the hidden state, so the same body serves both.
///
/// Contract: <see cref="Forward"/> reads <c>input</c> [n x n_embd] and writes <c>output</c> [n x n_embd], or adds
/// into it with <c>accumulate</c> (the result is computed whole, then added, so the sum is the one a separate add
/// gives). It does not write <c>residual</c>, the layer's hidden state, which only the MoE body reads (the expert
/// lookahead predicts the next layer from it); a pre-norm wrapper passes the hidden state as both output and
/// residual. A recurrent body checks its session state and advances it.</summary>
internal unsafe interface ICpuBody : IDisposable
{
    int Layer { get; }

    void Forward(float* input, int n, float* output, bool accumulate, float* residual, in BlockContext ctx);
}

/// <summary>A token-mixer body (attention, Gated DeltaNet): also creates its layer's session state.</summary>
internal interface ICpuAttentionBody : ICpuBody
{
    IKvLayer CreateKvLayer(int capacity);
}

/// <summary>An attention body that can store a batch's KV without computing its output
/// (<see cref="IKvFillBlock"/>).</summary>
internal unsafe interface ICpuKvFillBody : ICpuAttentionBody
{
    /// <summary>The KV that <see cref="ICpuBody.Forward"/> of <paramref name="input"/> would store, and nothing
    /// else.</summary>
    void FillKv(float* input, int n, in BlockContext ctx);
}

internal static unsafe class CpuBodyOutput
{
    /// <summary>Where a body computes its result: <paramref name="output"/> itself, or a scratch buffer of
    /// [<paramref name="n"/> x n_embd] when the result is to be added (<see cref="Finish"/>).</summary>
    public static float* Target(CpuBackend b, float* output, bool accumulate, int n) =>
        accumulate ? b.Scratch("body.out", (long)n * b.Config.EmbeddingLength) : output;

    /// <summary>Adds the result in <paramref name="target"/> into <paramref name="output"/> when accumulating.</summary>
    public static void Finish(CpuBackend b, float* output, float* target, int n)
    {
        if (target != output)
        {
            CpuOps.Add(output, target, (long)n * b.Config.EmbeddingLength);
        }
    }
}
