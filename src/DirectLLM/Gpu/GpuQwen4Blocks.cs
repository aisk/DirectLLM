using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The GPU blocks of a Qwen4 (qwen4exp) model, graph as the CPU blocks in <see cref="Qwen4Blocks"/>. The
/// hidden state is the hyper-connection residual [n x hc x n_embd] in <see cref="GpuBackend.Hidden"/>. Each block is
/// the hyper-connection wrapper (<see cref="GpuHyperConnectionBlock"/>) around the body Qwen3.5 uses under its
/// pre-norm: Gated DeltaNet with a sigmoid gate, gated attention with QSA as its key selector, MoE with the shared
/// expert.</summary>
public static class GpuQwen4Blocks
{
    public static IAttentionBlock CreateAttention(GpuBackend backend, GgufFile f, int layer)
    {
        ModelConfig c = backend.Config;
        bool recurrent = c.Linear!.IsRecurrent(layer), ple = c.Qwen4!.PleLayer == layer;
        if (ple && !recurrent)
        {
            throw new NotSupportedException($"The n-gram embedding layer {layer} must be a recurrent layer");
        }
        // The n-gram embedding keeps its conv history and last tokens in the DeltaNet layer's state.
        return new GpuHyperConnectionAttention(backend, f, layer,
            recurrent
                ? () => new GpuDeltaNetBody(backend, f, layer, sigmoidGate: true, PleStateFloats(c, layer),
                    PleHostInts(c, layer))
                : () => new GpuGatedAttention(backend, f, layer, () => new GpuQsaIndexer(backend, f, layer)),
            ple ? () => new GpuPle(backend, f, layer) : null);
    }

    public static IBlockExecutor CreateFfn(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer)
    {
        if (!backend.Config.IsMoe)
        {
            throw new NotSupportedException("Dense Qwen4 (no experts) is not supported yet");
        }
        return new GpuHyperConnectionBlock(backend, f, layer, BlockKind.Moe, $"blk.{layer}.hc_ffn_",
            () => GpuSharedExpertBody.CreateMoe(backend, moe, f, layer));
    }

    /// <summary>Weight-arena requests of layer <paramref name="layer"/>'s attention block in upload order: the
    /// mixer, the body, and the n-gram embedding on its layer.</summary>
    public static IEnumerable<ulong> AttentionArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        IEnumerable<ulong> r = GpuHcMixer.ArenaRequests(f, c, $"blk.{layer}.hc_attn_", inject: true);
        r = r.Concat(c.Linear!.IsRecurrent(layer)
            ? GpuDeltaNetBody.ArenaRequests(f, c, layer)
            : GpuGatedAttention.ArenaRequests(f, c, layer).Concat(GpuQsaIndexer.ArenaRequests(f, c, layer)));
        return c.Qwen4!.PleLayer == layer ? r.Concat(GpuPle.ArenaRequests(f, c, layer)) : r;
    }

    /// <summary>Weight-arena requests of layer <paramref name="layer"/>'s FFN block in upload order: the mixer, the
    /// router, the shared expert.</summary>
    public static IEnumerable<ulong> FfnArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        GpuHcMixer.ArenaRequests(f, c, $"blk.{layer}.hc_ffn_", inject: true)
            .Concat(GpuSharedExpertBody.MoeArenaRequests(f, c, layer));

    /// <summary>Weight-arena requests of the output head: its mixer, then the output matrix.</summary>
    public static IEnumerable<ulong> HeadArenaRequests(GgufFile f, ModelConfig c)
    {
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        return GpuHcMixer.ArenaRequests(f, c, "output_hc_", inject: false).Append((ulong)t.ByteSize);
    }

    /// <summary>VRAM of one session's state for layer <paramref name="layer"/>: K/V and the indexer keys of an
    /// attention layer, or the recurrent state (with the n-gram conv history on the PLE layer) times
    /// (1 + checkpoints).</summary>
    public static ulong SessionBytes(ModelConfig c, int layer, int contextSize) =>
        c.Linear!.IsRecurrent(layer)
            ? GpuDeltaNetStateLayer.TotalBytesFor(c.Linear, PleStateFloats(c, layer))
            : GpuQsaKvLayer.BytesFor(c, contextSize);

    /// <summary>VRAM floats of the n-gram conv history on layer <paramref name="layer"/> (0 elsewhere).</summary>
    public static long PleStateFloats(ModelConfig c, int layer) =>
        c.Qwen4!.PleLayer == layer ? (long)c.Qwen4.PleConvHistory * c.HiddenWidth : 0;

    /// <summary>Host ints of the n-gram embedding's state on layer <paramref name="layer"/> (0 elsewhere): the last
    /// ngram_size - 1 token ids (+ 1, 0 = none).</summary>
    public static int PleHostInts(ModelConfig c, int layer) =>
        c.Qwen4!.PleLayer == layer ? c.Qwen4.PleNgramSize - 1 : 0;

    /// <summary>Matrices of layer <paramref name="layer"/> that need GPU kernels.</summary>
    public static IEnumerable<string> MatrixNames(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        var names = new List<string>();
        foreach (string m in new[] { "hc_attn_down_inject", "hc_attn_down", "hc_attn_inject", "hc_attn_up",
                     "hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject", "hc_ffn_up", "indexer.q_proj",
                     "indexer.k_proj", "ple_key", "ple_value", "ffn_gate_inp" })
        {
            if (f.FindTensor(p + m + ".weight") is not null)
            {
                names.Add(p + m + ".weight");
            }
        }
        names.AddRange(GpuQwen35Blocks.MatrixNames(f, c, layer));
        if (c.HasSharedExpert)
        {
            names.AddRange(GpuSharedExpertBody.MatrixNames(layer));
        }
        return names;
    }
}
