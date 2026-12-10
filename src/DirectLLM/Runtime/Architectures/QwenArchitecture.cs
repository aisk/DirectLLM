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
        return onGpu
            ? GpuPreNormBlock.Moe(b.RequireGpu(), b.RequireMoe(), b.File, layer)
            : CpuPreNormBlock.Moe(b.Cpu, b.File, layer, b.Store);
    }

    public virtual IEmbedding CreateEmbedding(BlockBuild b) => new CpuEmbedding(b.File);

    public virtual IOutputHead CreateHead(BlockBuild b, bool onGpu) =>
        onGpu ? new GpuOutputHead(b.RequireGpu(), b.File) : new CpuOutputHead(b.Cpu, b.File);

    /// <summary>The FFN norm of the residual (<see cref="FfnNormRouterInput"/>): the pre-norm FFN's own router
    /// input.</summary>
    public virtual IRouterInput? CreateRouterInput(GgufFile f, ModelConfig c) =>
        c.IsMoe ? new FfnNormRouterInput(f, c) : null;

    public abstract LayerManifest DescribeLayer(GgufFile f, ModelConfig c, int layer);

    public abstract IEnumerable<ScratchBuffer> GpuScratch(ModelConfig c);

    /// <summary>The FFN of <see cref="CreateFfn"/>: the dense FFN block, or the pre-norm MoE body (routed experts and
    /// the shared expert when the model has one).</summary>
    protected static BlockManifest DescribeFfn(GgufFile f, ModelConfig c, int layer) =>
        !c.IsMoe
            ? GpuFfnBlock.Manifest(f, c, layer)
            : GpuPreNormBlock.Manifest(c, GpuPreNormBlock.FfnNorm(c, layer), GpuSharedExpertBody.MoeManifest(f, c, layer))
                .As(WeightRole.Router);

    /// <summary>Scratch of the FFN of <see cref="CreateFfn"/>.</summary>
    protected static IEnumerable<ScratchBuffer> FfnScratch(ModelConfig c) =>
        c.IsMoe ? GpuSharedExpertBody.MoeScratch(c) : GpuFfnBlock.Scratch(c);

    public virtual BlockManifest DescribeHead(GgufFile f, ModelConfig c) => GpuOutputHead.Manifest(f, c);

    public virtual IReadOnlyList<WeightSpec> DescribeGlobals(GgufFile f, ModelConfig c) =>
        [WeightSpec.Host(WeightRole.Embedding, "token_embd.weight")];

    /// <summary>Qwen3's recommended presets (<see cref="SamplingOptions.Qwen3Thinking"/>,
    /// <see cref="SamplingOptions.Qwen3NoThinking"/>); later families override them with their model cards'.</summary>
    public virtual SamplingOptions DefaultSampling(bool thinking) =>
        thinking ? SamplingOptions.Qwen3Thinking : SamplingOptions.Qwen3NoThinking;

    /// <summary>The MTP layer's attention and FFN from this family's factories at layer n_layer, under the draft head
    /// of their device. Experts: resident on the GPU (<see cref="GpuMoeBody"/>), from the mmap on the CPU (the host
    /// expert arena covers the trunk only).</summary>
    public IMtpHead? CreateMtp(BlockBuild build, IDraftProjection projection, int maxBatch, bool onGpu)
    {
        ModelConfig c = build.Config;
        if (c.NextnLayers < 1)
        {
            return null;
        }
        var b = new BlockBuild { File = build.File, Config = c, Cpu = build.Cpu, Gpu = build.Gpu, Moe = build.Moe };
        IAttentionBlock? attn = null;
        IBlockExecutor? ffn = null;
        try
        {
            attn = CreateAttention(b, c.LayerCount, onGpu);
            ffn = CreateFfn(b, c.LayerCount, onGpu);
            return onGpu
                ? new GpuMtpHead(b.RequireGpu(), b.File, attn, ffn, (GpuDraftProjection)projection, maxBatch)
                : new CpuMtpHead(b.Cpu, b.File, attn, ffn, projection, maxBatch);
        }
        catch
        {
            attn?.Dispose();
            ffn?.Dispose();
            throw;
        }
    }

    public virtual bool SpeculatesByDefault(bool gpu) => false;

    public virtual ExpertHitCurve ExpertHitCurve => ExpertHitCurve.Default;

    public virtual double CpuExpertLayerSeconds => 0;

    public virtual int DefaultSpeculativeDepth => 1;

    public virtual int DraftVocabulary => 0;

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

    /// <summary>Qwen3's attention block and the FFN; a dense layer can be streamed for prefill
    /// (<see cref="GpuLayerStream"/>, which records Qwen3's blocks).</summary>
    public override LayerManifest DescribeLayer(GgufFile f, ModelConfig c, int layer) =>
        new(layer, GpuAttnBlock.Manifest(f, c, layer), DescribeFfn(f, c, layer),
            context => GpuAttnBlock.SessionBytes(c, context),
            c.IsMoe ? 0 : GpuLayerStream.LayerBytes(f, c, layer));

    public override IEnumerable<ScratchBuffer> GpuScratch(ModelConfig c) =>
        GpuAttnBlock.Scratch(c).Concat(FfnScratch(c));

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
        Linear = LinearAttentionConfig.FromGguf(f, common.Architecture, common.LayerCount, common.NextnLayers),
        FfnNormName = "post_attention_norm.weight",
        PartialRope = true,
    };

    public override IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? GpuQwen35Blocks.Create(b.RequireGpu(), b.File, layer) : Qwen35Blocks.CreateCpu(b.Cpu, b.File, layer);

    /// <summary>The hybrid layers are not streamed: the prefill stream records only Qwen3's blocks.</summary>
    public override LayerManifest DescribeLayer(GgufFile f, ModelConfig c, int layer) =>
        GpuQwen35Blocks.Describe(f, c, layer, DescribeFfn(f, c, layer));

    public override IEnumerable<ScratchBuffer> GpuScratch(ModelConfig c) =>
        GpuQwen35Blocks.Scratch(c).Concat(FfnScratch(c));

    public override ChatTemplateKind ChatTemplate(string? ggufTemplate) => ChatTemplateKind.Qwen35;

    public override ExpertHitCurve ExpertHitCurve => ExpertHitCurve.Qwen35;

    /// <summary>On the GPU, adaptively (<see cref="SpeculationController"/>), where the GGUF has the MTP layer (Qwen3.5-9B
    /// from bartowski, 0.8B from ggml-org; not unsloth's conversions or the 35B-A3B ones). One draft on 9B Q4_K_M: code
    /// 68.8 -> 84.6 tok/s (91% accepted), English chat 68.7 -> 75.6 (71%), Chinese prose 68.7 -> 73.5 (66%); on 0.8B,
    /// which is dispatch-bound, it gains on code and loses 5% on Chinese prose (49%), which auto falls back from.</summary>
    public override bool SpeculatesByDefault(bool gpu) => gpu;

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
        Linear = LinearAttentionConfig.FromGguf(f, common.Architecture, common.LayerCount, common.NextnLayers),
        Qwen4 = Qwen4Config.FromGguf(f, common.Architecture, common.LayerCount, common.NextnLayers),
        PartialRope = true,
    };

    public override IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu) =>
        onGpu ? GpuQwen4Blocks.CreateAttention(b.RequireGpu(), b.File, layer, b.Cpu.Pool)
            : Qwen4Blocks.CreateAttention(b.Cpu, b.File, layer);

    public override IBlockExecutor CreateFfn(BlockBuild b, int layer, bool onGpu) =>
        // b.Moe is null only for a dense model, which CreateFfn rejects first.
        onGpu ? GpuQwen4Blocks.CreateFfn(b.RequireGpu(), b.Moe!, b.File, layer)
            : Qwen4Blocks.CreateFfn(b.Cpu, b.File, layer, b.Store);

    public override LayerManifest DescribeLayer(GgufFile f, ModelConfig c, int layer) =>
        GpuQwen4Blocks.Describe(f, c, layer);

    public override BlockManifest DescribeHead(GgufFile f, ModelConfig c) => GpuQwen4Blocks.DescribeHead(f, c);

    /// <summary>The token embedding and the n-gram table, which stays in the mmap (only the rows a token hashes to are
    /// read).</summary>
    public override IReadOnlyList<WeightSpec> DescribeGlobals(GgufFile f, ModelConfig c) =>
        c.Qwen4!.HasPle ? [.. base.DescribeGlobals(f, c), GpuPle.TableManifest] : base.DescribeGlobals(f, c);

    public override IEnumerable<ScratchBuffer> GpuScratch(ModelConfig c) => GpuQwen4Blocks.Scratch(c);

    public override IEmbedding CreateEmbedding(BlockBuild b) => new CpuQwen4Embedding(b.File, b.Config);

    /// <summary>The draft head picks from the first 98304 tokens (ds4's choice: the 248K vocabulary's tail is rare
    /// scripts and multi-word pieces), which cuts the draft projection's 515 MiB read by 60%.</summary>
    public override int DraftVocabulary => 98304;

    /// <summary>On both devices, adaptively (<see cref="SpeculationController"/>). On the CPU Qwen4-35B-A3B decodes
    /// 6.2 tok/s plainly and 7.0 with one draft (65% accepted), as a second row costs the CPU MoE little. On the GPU one
    /// draft gains about 23% on code and English chat but loses about 5% on Chinese prose (half the drafts accepted),
    /// so auto measures both kinds of step per session and keeps the faster.</summary>
    public override bool SpeculatesByDefault(bool gpu) => true;

    public override ExpertHitCurve ExpertHitCurve => ExpertHitCurve.Qwen4;

    /// <summary>Qwen4-35B-A3B decode (ctxbench at 1K to 31K, the CPU miss policy) ran 8-10% under the estimate at the
    /// measured hit rate after the n-gram gather was counted, the same at every cache size: about 75 us per layer
    /// on the CPU expert path that Qwen3 and Qwen3.5 do not pay (the warmer's router input over the four
    /// hyper-connection streams, read back whole, takes 52 us a layer against Qwen3.5's 35).</summary>
    public override double CpuExpertLayerSeconds => 75e-6;

    public override IOutputHead CreateHead(BlockBuild b, bool onGpu) =>
        onGpu ? GpuOutputHead.HyperConnection(b.RequireGpu(), b.File) : CpuOutputHead.HyperConnection(b.Cpu, b.File);

    /// <summary>The FFN mixer's per-stream norms, summed over the streams (<see cref="HcStreamMeanRouterInput"/>).</summary>
    public override IRouterInput? CreateRouterInput(GgufFile f, ModelConfig c) => new HcStreamMeanRouterInput(f, c);

    public override ChatTemplateKind ChatTemplate(string? ggufTemplate) => ChatTemplateKind.Qwen4;

    /// <summary>The Qwen4 model card's presets (<see cref="SamplingOptions.Qwen4Thinking"/>,
    /// <see cref="SamplingOptions.Qwen4NoThinking"/>); thinking off is reasoning effort off.</summary>
    public override SamplingOptions DefaultSampling(bool thinking) =>
        thinking ? SamplingOptions.Qwen4Thinking : SamplingOptions.Qwen4NoThinking;
}
