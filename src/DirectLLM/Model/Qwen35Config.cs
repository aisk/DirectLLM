using DirectLLM.Gguf;

namespace DirectLLM.Model;

/// <summary>Gated DeltaNet (linear attention) hyperparameters of a Qwen3.5 hybrid model (GGUF <c>qwen35.ssm.*</c>, as
/// llama.cpp's llama_model_qwen35 reads them), and which layers use it. The other layers are gated full attention.
///
/// Per linear-attention layer: q and k have <see cref="KeyHeads"/> heads of <see cref="HeadDim"/>, v has
/// <see cref="ValueHeads"/> heads of <see cref="HeadDim"/>; value head h reads key head h % KeyHeads (the GGUF stores
/// the value heads in that tiled order). The causal conv1d runs over the q|k|v channels with a window of
/// <see cref="ConvKernel"/>; the recurrent state is [ValueHeads x HeadDim x HeadDim] fp32.</summary>
internal sealed record LinearAttentionConfig
{
    /// <summary>ssm.conv_kernel: taps of the causal depthwise conv1d (4).</summary>
    public required int ConvKernel { get; init; }

    /// <summary>ssm.state_size: head dim of q, k and v (128).</summary>
    public required int HeadDim { get; init; }

    /// <summary>ssm.group_count: q/k heads.</summary>
    public required int KeyHeads { get; init; }

    /// <summary>ssm.time_step_rank: v heads (and gates).</summary>
    public required int ValueHeads { get; init; }

    /// <summary>attention.recurrent_layers (or every layer but each full_attention_interval-th one): true for the
    /// Gated DeltaNet layers. Covers the trunk and the MTP layers after it (<see cref="ModelConfig.NextnLayers"/>),
    /// which are full attention unless the array says otherwise.</summary>
    public required bool[] RecurrentLayers { get; init; }

    public int KeyDim => KeyHeads * HeadDim;
    public int ValueDim => ValueHeads * HeadDim;

    /// <summary>Channels of the conv1d: q, k and v.</summary>
    public int ConvChannels => 2 * KeyDim + ValueDim;

    /// <summary>fp32 elements of one layer's recurrent (delta) state.</summary>
    public long StateFloats => (long)ValueHeads * HeadDim * HeadDim;

    /// <summary>fp32 elements of one layer's conv state (the last ConvKernel - 1 inputs).</summary>
    public long ConvStateFloats => (long)(ConvKernel - 1) * ConvChannels;

    public bool IsRecurrent(int layer) => RecurrentLayers[layer];

    /// <summary>Reads the hybrid hyperparameters for <paramref name="layers"/> trunk layers and
    /// <paramref name="nextn"/> MTP layers after them.</summary>
    public static LinearAttentionConfig FromGguf(GgufFile f, string arch, int layers, int nextn = 0)
    {
        string p = arch + ".";
        int dInner = f.GetInt32(p + "ssm.inner_size");
        var c = new LinearAttentionConfig
        {
            ConvKernel = f.GetInt32(p + "ssm.conv_kernel"),
            HeadDim = f.GetInt32(p + "ssm.state_size"),
            KeyHeads = f.GetInt32(p + "ssm.group_count"),
            ValueHeads = f.GetInt32(p + "ssm.time_step_rank"),
            RecurrentLayers = ReadRecurrentLayers(f, p, layers, nextn),
        };
        if (c.ConvKernel < 2 || c.HeadDim <= 0 || c.HeadDim % 8 != 0 || c.KeyHeads <= 0 || c.ValueHeads <= 0 ||
            c.ValueHeads % c.KeyHeads != 0)
        {
            throw new InvalidDataException(
                $"Invalid linear attention: conv {c.ConvKernel}, head dim {c.HeadDim}, heads {c.KeyHeads}/{c.ValueHeads}");
        }
        if (dInner != c.ValueDim)
        {
            throw new NotSupportedException($"ssm.inner_size {dInner} != time_step_rank x state_size {c.ValueDim}");
        }
        return c;
    }

    private static bool[] ReadRecurrentLayers(GgufFile f, string p, int layers, int nextn)
    {
        var r = new bool[layers + nextn];
        if (f.GetArrayOrDefault<bool>(p + "attention.recurrent_layers") is { } flags)
        {
            if (flags.Length < layers)
            {
                throw new InvalidDataException($"attention.recurrent_layers has {flags.Length} entries, expected {layers}");
            }
            Array.Copy(flags, r, Math.Min(flags.Length, r.Length));
            return r;
        }
        int interval = f.GetInt32OrDefault(p + "full_attention_interval", 4);
        for (int i = 0; i < layers; i++)
        {
            r[i] = (i + 1) % interval != 0;
        }
        return r;
    }
}
