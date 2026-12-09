using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>What the Qwen families share unless they override it: the pre-norm FFN (dense, MoE, or MoE with a shared
/// expert, by the config's shape), the plain token embedding and RMSNorm output head, and Qwen3's sampling
/// presets.</summary>
public abstract class QwenArchitecture : IModelArchitecture
{
    public abstract string Name { get; }
    public abstract IReadOnlyList<string> GgufNames { get; }
    public abstract ModelConfig Configure(GgufFile f, ModelConfig common);
    public abstract IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu);
    public abstract ChatTemplateKind ChatTemplate(string? ggufTemplate);

    public virtual IBlockExecutor CreateFfn(BlockBuild b, int layer, bool onGpu)
    {
        ModelConfig c = b.Config;
        if (!c.IsMoe)
        {
            return onGpu ? new GpuFfnBlock(b.RequireGpu(), b.File, layer) : new CpuFfnBlock(b.Cpu, b.File, layer);
        }
        if (onGpu)
        {
            var routed = new GpuMoeBlock(b.RequireGpu(), b.RequireMoe(), b.File, layer);
            return c.HasSharedExpert ? new GpuSharedExpertBlock(b.Gpu!, b.File, layer, routed) : routed;
        }
        var moe = new CpuMoeBlock(b.Cpu, b.File, layer, b.Store);
        return c.HasSharedExpert ? new CpuSharedExpertBlock(b.Cpu, b.File, layer, moe) : moe;
    }

    public virtual IEmbedding CreateEmbedding(BlockBuild b) => new CpuEmbedding(b.File);

    public virtual IOutputHead CreateHead(BlockBuild b, bool onGpu) =>
        onGpu ? new GpuOutputHead(b.RequireGpu(), b.File) : new CpuOutputHead(b.Cpu, b.File);

    /// <summary>Qwen3's recommended presets (<see cref="SamplingOptions.Qwen3Thinking"/>,
    /// <see cref="SamplingOptions.Qwen3NoThinking"/>); later families override them with their model cards'.</summary>
    public virtual SamplingOptions DefaultSampling(bool thinking) =>
        thinking ? SamplingOptions.Qwen3Thinking : SamplingOptions.Qwen3NoThinking;

    public override string ToString() => Name;
}

/// <summary>Qwen3 dense and MoE (<c>qwen3</c>, <c>qwen3moe</c>): pre-norm attention with QK norm and full RoPE.</summary>
public sealed class Qwen3Architecture : QwenArchitecture
{
    public override string Name => "Qwen3";
    public override IReadOnlyList<string> GgufNames { get; } = ["qwen3", "qwen3moe"];

    public override ModelConfig Configure(GgufFile f, ModelConfig common) => common;

    public override IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? new GpuAttnBlock(b.RequireGpu(), b.File, layer) : new CpuAttnBlock(b.Cpu, b.File, layer);

    /// <summary>Qwen3, or Qwen3.5's flavour when the GGUF template opens the think block itself (a Qwen3 model
    /// shipped with the newer template).</summary>
    public override ChatTemplateKind ChatTemplate(string? ggufTemplate) =>
        Tokenizer.ChatTemplate.OpensThinkBlock(ggufTemplate) ? ChatTemplateKind.Qwen35 : ChatTemplateKind.Qwen3;
}

/// <summary>Qwen3.5 dense and MoE (<c>qwen35</c>, <c>qwen35moe</c>): Gated DeltaNet layers between gated
/// full-attention layers (partial RoPE), post_attention_norm before the FFN, MoE with a shared expert.</summary>
public sealed class Qwen35Architecture : QwenArchitecture
{
    public override string Name => "Qwen3.5";
    public override IReadOnlyList<string> GgufNames { get; } = ["qwen35", "qwen35moe"];

    public override ModelConfig Configure(GgufFile f, ModelConfig common) => common with
    {
        Linear = LinearAttentionConfig.FromGguf(f, common.Architecture, common.LayerCount),
        FfnNormName = "post_attention_norm.weight",
        PartialRope = true,
    };

    public override IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? GpuQwen35Blocks.Create(b.RequireGpu(), b.File, layer) : Qwen35Blocks.CreateCpu(b.Cpu, b.File, layer);

    public override ChatTemplateKind ChatTemplate(string? ggufTemplate) => ChatTemplateKind.Qwen35;

    /// <summary>The Qwen3.5 model card's general-task presets (<see cref="SamplingOptions.Qwen35Thinking"/>,
    /// <see cref="SamplingOptions.Qwen35NoThinking"/>).</summary>
    public override SamplingOptions DefaultSampling(bool thinking) =>
        thinking ? SamplingOptions.Qwen35Thinking : SamplingOptions.Qwen35NoThinking;
}

/// <summary>Qwen4 (<c>qwen4exp</c>): the Qwen3.5 hybrid under hyper-connections (a multi-stream residual mixed into
/// each block's input and the head's), QSA sparse attention and the PLE n-gram embedding. MoE only.</summary>
public sealed class Qwen4Architecture : QwenArchitecture
{
    public override string Name => "Qwen4";
    public override IReadOnlyList<string> GgufNames { get; } = ["qwen4exp"];

    public override ModelConfig Configure(GgufFile f, ModelConfig common) => common with
    {
        Linear = LinearAttentionConfig.FromGguf(f, common.Architecture, common.LayerCount),
        Qwen4 = Qwen4Config.FromGguf(f, common.Architecture, common.LayerCount),
        // Not in the file (the mixer replaces it), so the expert store finds no router input to look ahead with.
        FfnNormName = "post_attention_norm.weight",
        PartialRope = true,
    };

    public override IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? GpuQwen4Blocks.CreateAttention(b.RequireGpu(), b.File, layer)
            : Qwen4Blocks.CreateAttention(b.Cpu, b.File, layer);

    public override IBlockExecutor CreateFfn(BlockBuild b, int layer, bool onGpu) =>
        // b.Moe is null only for a dense model, which CreateFfn rejects first.
        onGpu ? GpuQwen4Blocks.CreateFfn(b.RequireGpu(), b.Moe!, b.File, layer)
            : Qwen4Blocks.CreateFfn(b.Cpu, b.File, layer, b.Store);

    public override IEmbedding CreateEmbedding(BlockBuild b) => new CpuQwen4Embedding(b.File, b.Config);

    public override IOutputHead CreateHead(BlockBuild b, bool onGpu) =>
        onGpu ? new GpuQwen4Head(b.RequireGpu(), b.File) : new CpuQwen4Head(b.Cpu, b.File);

    public override ChatTemplateKind ChatTemplate(string? ggufTemplate) => ChatTemplateKind.Qwen4;

    /// <summary>The Qwen4 model card's presets (<see cref="SamplingOptions.Qwen4Thinking"/>,
    /// <see cref="SamplingOptions.Qwen4NoThinking"/>); thinking off is reasoning effort off.</summary>
    public override SamplingOptions DefaultSampling(bool thinking) =>
        thinking ? SamplingOptions.Qwen4Thinking : SamplingOptions.Qwen4NoThinking;
}
