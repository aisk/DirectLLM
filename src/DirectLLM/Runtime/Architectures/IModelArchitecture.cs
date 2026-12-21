using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>One model family (Qwen3, Qwen3.5, Qwen4, and the dense Qwen2.5, Llama 3 and Granite 4.2): every decision
/// that depends on the family, resolved once from <c>general.architecture</c> (<see cref="ModelArchitectures"/>). It
/// reads the family's config, builds its blocks, embedding and output head on either device, declares what the GPU build of each takes (the weight manifest and
/// the scratch), and picks its chat template and sampling defaults. <see cref="ModelBuilder"/>, the planner
/// (<see cref="ModelInventory"/>) and the GPU support check (<see cref="GpuModel"/>) ask it instead of testing the
/// family.</summary>
internal interface IModelArchitecture
{
    /// <summary>Short family name, e.g. "Qwen3.5".</summary>
    string Name { get; }

    /// <summary>The <c>general.architecture</c> values of this family, e.g. "qwen35", "qwen35moe".</summary>
    IReadOnlyList<string> GgufNames { get; }

    /// <summary>The full config: <paramref name="common"/> (<see cref="ModelConfig.ReadCommon"/>) with this family's
    /// own fields (sub-configs, norm names, partial RoPE). Not validated yet.</summary>
    ModelConfig Configure(GgufFile f, ModelConfig common);

    /// <summary>The attention (or recurrent) block of <paramref name="layer"/>, on the GPU or the CPU.</summary>
    IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu);

    /// <summary>The FFN (dense or MoE) block of <paramref name="layer"/>, on the GPU or the CPU.</summary>
    IBlockExecutor CreateFfn(BlockBuild b, int layer, bool onGpu);

    /// <summary>The token embedding (always on the CPU).</summary>
    IEmbedding CreateEmbedding(BlockBuild b);

    /// <summary>The output head, on the GPU or the CPU.</summary>
    IOutputHead CreateHead(BlockBuild b, bool onGpu);

    /// <summary>The decode hit rate of the VRAM expert cache against the fraction of the experts it holds, fitted to
    /// the family's routing (<see cref="ExpertHitCurve"/>).</summary>
    ExpertHitCurve ExpertHitCurve { get; }

    /// <summary>Decode time per MoE layer that runs the CPU expert path beyond the calibrated call
    /// (<c>CpuCallSeconds</c>) and the expert bytes, fitted to the family like
    /// <see cref="ExpertHitCurve"/>; 0 where the calibrated cost already matches.</summary>
    double CpuExpertLayerSeconds { get; }

    /// <summary>What the decode-time expert lookahead (the CPU expert warmer, the arena prefetch) predicts a MoE
    /// layer's router input with, from the residual a layer earlier; null for a dense model.</summary>
    IRouterInput? CreateRouterInput(GgufFile f, ModelConfig c);

    /// <summary>What the GPU blocks of <paramref name="layer"/> upload, in upload order, with their decode kernels,
    /// shape checks, session state and prefill stream buffer: what <see cref="CreateAttention"/> and
    /// <see cref="CreateFfn"/> build on the GPU.</summary>
    LayerManifest DescribeLayer(GgufFile f, ModelConfig c, int layer);

    /// <summary>What the GPU output head (<see cref="CreateHead"/>) uploads, in upload order.</summary>
    BlockManifest DescribeHead(GgufFile f, ModelConfig c);

    /// <summary>The weights outside the layers and the head that stay in the mmap: the token embedding, an n-gram
    /// table.</summary>
    IReadOnlyList<WeightSpec> DescribeGlobals(GgufFile f, ModelConfig c);

    /// <summary>The VRAM scratch the GPU parts of this family declare (<see cref="GpuBackend"/> allocates their
    /// union, the planner counts it).</summary>
    IEnumerable<ScratchBuffer> GpuScratch(ModelConfig c);

    /// <summary>The chat template, given the GGUF's template source (null when it has none).</summary>
    IChatTemplate ChatTemplate(string? ggufTemplate);

    /// <summary>The recommended sampling settings with thinking on or off.</summary>
    SamplingOptions DefaultSampling(bool thinking);

    /// <summary>The multi-token-prediction draft head over the MTP layer after the trunk, projecting through
    /// <paramref name="projection"/>: on the GPU (<see cref="GpuMtpHead"/>, experts resident; the projection a
    /// <see cref="GpuDraftProjection"/>) or on the CPU (<see cref="CpuMtpHead"/>, experts from the mmap). Null when the
    /// model has no MTP layer. <paramref name="maxBatch"/>: the forward pass's batch size.</summary>
    IMtpHead? CreateMtp(BlockBuild b, IDraftProjection projection, int maxBatch, bool onGpu);

    /// <summary>What the GPU draft head (<see cref="CreateMtp"/> on the GPU) uploads: the MTP layer's blocks with
    /// their session state (<see cref="DescribeLayer"/> at layer n_layer) and the head's own weights
    /// (<see cref="GpuMtpHead.Manifest"/>).</summary>
    MtpManifest DescribeMtp(GgufFile f, ModelConfig c) =>
        MtpManifest.Of(f, c, DescribeLayer(f, c, c.LayerCount), GpuMtpHead.Manifest(f, c));

    /// <summary>The MTP draft head's norm before the draft projection, on the CPU (<see cref="CpuMtpHead"/>).</summary>
    ICpuHeadNorm CreateMtpHeadNorm(CpuBackend b, GgufFile f);

    /// <summary>The MTP draft head's norm before the draft projection, on the GPU (<see cref="GpuMtpHead"/>).</summary>
    IGpuHeadNorm CreateMtpHeadNorm(GpuBackend b, GgufFile f);

    /// <summary>Whether the feature the MTP layer chains is the trunk's output after output_norm (the draft head
    /// normalizes the trunk's rows itself) rather than its raw residual.</summary>
    bool MtpFeatureNormed { get; }

    /// <summary>What the GPU draft head uploads for its norms (after its input projection): the head norm of
    /// <see cref="CreateMtpHeadNorm(GpuBackend, GgufFile)"/>, then output_norm when <see cref="MtpFeatureNormed"/>.</summary>
    BlockManifest DescribeMtpHeadNorm(GgufFile f, ModelConfig c);

    /// <summary>K and V bytes a decoded token reads in <paramref name="layer"/> with <paramref name="keys"/> (at least
    /// 1) positions in the cache, each a row of <paramref name="rowBytes"/>: every row of a full-attention layer, none
    /// of a recurrent one, or what a sparse attention layer selects (<see cref="PlacementSolver.DecodeAttentionBytes"/>).</summary>
    double DecodeAttentionBytes(ModelConfig c, int layer, int keys, double rowBytes);

    /// <summary>Most keys a dense (DirectML) prefill attention pass sees at a context of
    /// <paramref name="contextSize"/> (<see cref="PlacementSolver.DmlKeyCapacity"/>): the context, unless every
    /// attention layer switches to sparse attention past a fixed window.</summary>
    int DmlKeyCapacity(ModelConfig c, int contextSize);

    /// <summary>Rows of the n-gram table (<see cref="ModelInventory.PleTableBytes"/>) a decoded token reads from the
    /// mmap; 0 without one.</summary>
    int PleRowsPerToken(ModelConfig c);

    /// <summary>The M-RoPE table of image positions is rebuilt from the batch start rounded down to a multiple of
    /// this (Qwen4: compressed keys pool their positions from there); 0 = from the batch start.</summary>
    int MRopeAlignment(ModelConfig c);

    /// <summary>Whether <see cref="SpeculativeMode.Auto"/> turns speculative decoding on for this family, for a trunk
    /// that decodes on the GPU (<paramref name="gpu"/>: any layer there) or on the CPU: where it measured faster than
    /// plain decoding.</summary>
    bool SpeculatesByDefault(bool gpu);

    /// <summary>Drafts per speculative step when the options leave it at 0.</summary>
    int DefaultSpeculativeDepth { get; }

    /// <summary>Vocabulary rows the draft head picks from when the options leave it at 0 (0: all).</summary>
    int DraftVocabulary { get; }
}

/// <summary>What an architecture builds blocks from: the file and config, the CPU backend, and for GPU blocks the GPU
/// backend and the GPU MoE state. <see cref="Store"/>: the host expert arena MoE blocks read their experts through
/// (null = the mmap).</summary>
internal sealed class BlockBuild
{
    public required GgufFile File { get; init; }
    public required ModelConfig Config { get; init; }
    public required CpuBackend Cpu { get; init; }
    public GpuBackend? Gpu { get; init; }
    public GpuMoeShared? Moe { get; init; }
    public ExpertStore? Store { get; init; }

    /// <summary>The GPU backend of a GPU block.</summary>
    public GpuBackend RequireGpu() => Gpu ?? throw new InvalidOperationException("GPU block requested in a CPU build");

    /// <summary>The GPU MoE state of a GPU MoE block.</summary>
    public GpuMoeShared RequireMoe() =>
        Moe ?? throw new InvalidOperationException("GPU MoE block requested without the GPU MoE state");
}

/// <summary>A model's weight manifest, read from GGUF headers only: per layer and for the head, the weights the GPU
/// build uploads in order (<see cref="LayerManifest"/>, <see cref="BlockManifest"/>), and the weights that stay in the
/// mmap. The inventory's byte classes, the arena simulation and the GPU support check all read it.</summary>
internal sealed record ModelManifest(IReadOnlyList<LayerManifest> Layers, BlockManifest Head,
    IReadOnlyList<WeightSpec> Globals)
{
    public static ModelManifest Read(GgufFile f, IModelArchitecture arch, ModelConfig c) => new(
        Enumerable.Range(0, c.LayerCount).Select(i => arch.DescribeLayer(f, c, i)).ToArray(),
        arch.DescribeHead(f, c), arch.DescribeGlobals(f, c))
    {
        Mtp = ReadMtp(f, arch, c),
    };

    /// <summary>This manifest with every Q4_0 matrix that <see cref="GpuWeight.Upload"/> takes whole and stores
    /// planar for DirectML (<see cref="GpuBackend.Q4Planar"/>, the <c>dml-gemm-q4</c> kernel path;
    /// <see cref="GpuWeight.PlanarEligible"/>, with <paramref name="outputs"/> the output projections too) sized so
    /// instead of widened to Q8_0. Stacks and parts of a matrix (the MTP layer's column halves) stay Q8_0, as the upload
    /// keeps them.</summary>
    public ModelManifest WithQ4Planar(GgufFile f, bool outputs = true)
    {
        WeightSpec Map(WeightSpec w) =>
            w.Form == WeightForm.Matrix && w.Tensors.Length == 1 && f.FindTensor(w.Name) is { Type: GgmlType.Q4_0 } t &&
            w.ArenaBytes == GpuWeight.UploadBytes(t)
                ? w with { ArenaBytes = GpuWeight.UploadBytes(t, q4Planar: true, outputs) }
                : w;
        BlockManifest Block(BlockManifest b) => b with { Weights = b.Weights.Select(Map).ToArray() };
        LayerManifest Layer(LayerManifest l) => l with { Attention = Block(l.Attention), Ffn = Block(l.Ffn) };
        return this with
        {
            Layers = Layers.Select(Layer).ToArray(),
            Head = Block(Head),
            Globals = Globals.Select(Map).ToArray(),
            Mtp = Mtp is { } m ? m with { Layer = Layer(m.Layer), Head = Block(m.Head) } : null,
        };
    }

    /// <summary>The GPU draft head's manifest (<see cref="IModelArchitecture.DescribeMtp"/>), or null without an MTP
    /// layer or when its tensors are not what the head reads.</summary>
    public MtpManifest? Mtp { get; init; }

    private static MtpManifest? ReadMtp(GgufFile f, IModelArchitecture arch, ModelConfig c)
    {
        if (c.NextnLayers < 1)
        {
            return null;
        }
        try
        {
            return arch.DescribeMtp(f, c);
        }
        catch (Exception e) when (UnsupportedModelException.Describes(e))
        {
            return null;
        }
    }

    /// <summary>Whether the GPU kernels cover the MTP draft head (its layer, its experts and its own weights).</summary>
    public bool MtpGpuSupported(GgufFile f)
    {
        if (Mtp is not { } m)
        {
            return false;
        }
        try
        {
            m.CheckGpu(f);
            return true;
        }
        catch (Exception e) when (UnsupportedModelException.Describes(e))
        {
            return false;
        }
    }

    /// <summary>The weight-arena requests of the first <paramref name="gpuLayers"/> layers, then the head's when
    /// <paramref name="withHead"/>: the order the GPU build allocates in.</summary>
    public IEnumerable<ulong> ArenaRequests(int gpuLayers, bool withHead)
    {
        IEnumerable<ulong> r = Layers.Take(gpuLayers).SelectMany(l => l.ArenaRequests);
        return withHead ? r.Concat(Head.ArenaRequests) : r;
    }

    /// <summary>Throws <see cref="UnsupportedModelException"/> when a weight or shape of the first
    /// <paramref name="gpuLayers"/> layers, or of the head when <paramref name="headOnGpu"/>, has no GPU kernel.</summary>
    public void CheckGpu(GgufFile f, int gpuLayers, bool headOnGpu)
    {
        foreach (LayerManifest l in Layers.Take(gpuLayers))
        {
            l.Attention.CheckGpu(f);
            l.Ffn.CheckGpu(f);
        }
        if (headOnGpu)
        {
            Head.CheckGpu(f);
        }
    }

    /// <summary>Whether the GPU kernels cover the head.</summary>
    public bool HeadGpuSupported(GgufFile f)
    {
        try
        {
            Head.CheckGpu(f);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }
}

/// <summary>The supported architectures and the lookup from <c>general.architecture</c>.</summary>
internal static class ModelArchitectures
{
    public static IReadOnlyList<IModelArchitecture> All { get; } =
        [new Qwen3Architecture(), new Qwen35Architecture(), new Qwen4Architecture(), new Qwen2Architecture(),
            new LlamaArchitecture(), new GraniteArchitecture()];

    /// <summary>Every supported <c>general.architecture</c> value.</summary>
    public static IReadOnlyList<string> SupportedNames { get; } = All.SelectMany(a => a.GgufNames).ToArray();

    /// <summary>The family of a <c>general.architecture</c> value; throws <see cref="UnsupportedModelException"/> for an
    /// unsupported one.</summary>
    public static IModelArchitecture For(string ggufName) =>
        All.FirstOrDefault(a => a.GgufNames.Contains(ggufName))
        ?? throw new UnsupportedModelException(UnsupportedModelReason.Architecture,
            $"Architecture '{ggufName}' is not supported (supported: {string.Join(", ", SupportedNames)})");

    /// <summary>The family of a config read by <see cref="ReadConfig"/>.</summary>
    public static IModelArchitecture Of(ModelConfig config) => For(config.Architecture);

    /// <summary>The family of <paramref name="f"/> and its validated config.</summary>
    public static (IModelArchitecture Architecture, ModelConfig Config) Resolve(GgufFile f)
    {
        string name = f.GetString("general.architecture");
        IModelArchitecture arch = For(name);
        return (arch, arch.Configure(f, ModelConfig.ReadCommon(f, name)).Validated());
    }

    /// <summary>The validated config of <paramref name="f"/>.</summary>
    public static ModelConfig ReadConfig(GgufFile f) => Resolve(f).Config;
}
