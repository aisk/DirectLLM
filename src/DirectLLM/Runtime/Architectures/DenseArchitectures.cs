using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>A dense pre-norm transformer on Qwen3's dense blocks (<see cref="CpuAttnBlock"/>, <see cref="GpuAttnBlock"/>,
/// the dense FFN, RMSNorm head), with the family's <see cref="AttentionStyle"/>: what Qwen2, Llama 3 and Granite differ
/// in from Qwen3. Dense only; the prefill stream (<see cref="GpuLayerStream"/>) records Qwen3's prologue, so their CPU
/// layers prefill on the CPU.</summary>
internal abstract class DenseArchitecture : QwenArchitecture
{
    /// <summary>The family's attention prologue, from the file and the common config.</summary>
    protected abstract AttentionStyle Style(GgufFile f, ModelConfig common);

    public override ModelConfig Configure(GgufFile f, ModelConfig common)
    {
        if (common.IsMoe)
        {
            throw new NotSupportedException($"{Name}: MoE models of '{common.Architecture}' are not supported");
        }
        // The blocks have no output or FFN biases; a file with them would run without them.
        foreach (string bias in (ReadOnlySpan<string>)["attn_output.bias", "ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"])
        {
            if (f.FindTensor("blk.0." + bias) is not null)
            {
                throw new NotSupportedException($"{Name}: blk.0.{bias} is not supported");
            }
        }
        return common with { Attention = Style(f, common), RopeFreqFactors = RopeFreqFactors(f, common) };
    }

    /// <summary><c>rope_freqs.weight</c> (F32 [rope_dims / 2]), or null when the file has none or only its header
    /// (planning reads no tensor data).</summary>
    private static unsafe float[]? RopeFreqFactors(GgufFile f, ModelConfig c)
    {
        if (f.FindTensor("rope_freqs.weight") is not { } t)
        {
            return null;
        }
        if (!GgufFile.IsFloatType(t.Type) || t.ElementCount != c.RopeDims / 2)
        {
            throw new InvalidDataException($"rope_freqs.weight: expected F32[{c.RopeDims / 2}], got {t}");
        }
        return f.HasData ? new ReadOnlySpan<float>(f.F32Data(t), c.RopeDims / 2).ToArray() : null;
    }

    public override IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? new GpuAttnBlock(b.RequireGpu(), b.File, layer) : new CpuAttnBlock(b.Cpu, b.File, layer);

    /// <summary>Qwen3's attention block and the dense FFN; not streamed (<see cref="GpuLayerStream.LayerBytes"/> is 0
    /// for any prologue but Qwen3's).</summary>
    public override LayerManifest DescribeLayer(GgufFile f, ModelConfig c, int layer) =>
        new(layer, GpuAttnBlock.Manifest(f, c, layer), DescribeFfn(f, c, layer),
            context => GpuAttnBlock.SessionBytes(c, context), GpuLayerStream.LayerBytes(f, c, layer));

    public override IEnumerable<ScratchBuffer> GpuScratch(ModelConfig c) =>
        GpuAttnBlock.Scratch(c).Concat(FfnScratch(c));
}

/// <summary>Qwen2 and Qwen2.5 (<c>qwen2</c>): Qwen3's dense graph with q/k/v biases and no QK norm.</summary>
internal sealed class Qwen2Architecture : DenseArchitecture
{
    public override string Name => "Qwen2";
    public override IReadOnlyList<string> GgufNames { get; } = ["qwen2"];

    protected override AttentionStyle Style(GgufFile f, ModelConfig common) =>
        new(QkNorm: false, Bias: true, Interleaved: false);

    public override IChatTemplate ChatTemplate(string? ggufTemplate) => Qwen25ChatTemplate.Instance;

    /// <summary>Qwen2.5's generation_config.json: temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.05.
    /// There is no thinking mode.</summary>
    public override SamplingOptions DefaultSampling(bool thinking) => SamplingOptions.Qwen25;
}

/// <summary>Llama 3.x (<c>llama</c>): no QK norm, interleaved RoPE with Llama 3's frequency factors, tied or separate
/// output head.</summary>
internal sealed class LlamaArchitecture : DenseArchitecture
{
    public override string Name => "Llama";
    public override IReadOnlyList<string> GgufNames { get; } = ["llama"];

    protected override AttentionStyle Style(GgufFile f, ModelConfig common) =>
        new(QkNorm: false, Bias: false, Interleaved: true);

    public override IChatTemplate ChatTemplate(string? ggufTemplate) => Llama3ChatTemplate.Instance;

    /// <summary>Llama 3.x's generation_config.json: temperature 0.6, top-p 0.9.</summary>
    public override SamplingOptions DefaultSampling(bool thinking) => SamplingOptions.Llama3;
}

/// <summary>Granite (<c>granite</c>, IBM's dense Granite 4.x): Llama's graph with its own attention scale
/// (<c>attention.scale</c>, folded into Q). The embedding, residual and logit multipliers of Granite 3.x are not
/// supported; Granite 4.x sets them to 1.</summary>
internal sealed class GraniteArchitecture : DenseArchitecture
{
    public override string Name => "Granite";
    public override IReadOnlyList<string> GgufNames { get; } = ["granite"];

    protected override AttentionStyle Style(GgufFile f, ModelConfig common)
    {
        string p = common.Architecture + ".";
        foreach (string key in (ReadOnlySpan<string>)["embedding_scale", "residual_scale", "logit_scale"])
        {
            float v = f.GetFloatOrDefault(p + key, 1f);
            if (v != 1f)
            {
                throw new NotSupportedException($"{Name}: {p}{key} = {v} is not supported (only 1, as in Granite 4.x)");
            }
        }
        float scale = f.GetFloatOrDefault(p + "attention.scale", 0f);
        return new AttentionStyle(QkNorm: false, Bias: false, Interleaved: true,
            QueryScale: scale == 0f ? 1f : scale * MathF.Sqrt(common.HeadDim));
    }

    public override IChatTemplate ChatTemplate(string? ggufTemplate) => GraniteChatTemplate.Instance;

    /// <summary>The GGUF's general.sampling values for Granite 4.2: temperature 1.0, top-p 0.95.</summary>
    public override SamplingOptions DefaultSampling(bool thinking) => SamplingOptions.Granite;
}
