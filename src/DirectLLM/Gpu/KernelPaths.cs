using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The kernel paths of one load, resolved once and never changed: which candidate or path each
/// hardware-dependent decision (docs/design.md, "Kernel paths") takes, and the load-wide settings the kernels read.
/// <see cref="GpuKernels"/> takes them at construction; the backend, the MTP head, the layer stream and the vision
/// encoder of a load share one instance. A load gets it from Runtime.Selection.KernelChoices.ToPaths (the selectors'
/// choices, then the debug keys and the cost model); a selector's check and measurement build theirs with the same
/// Apply a load uses. Everything else starts from <see cref="Defaults"/>.</summary>
internal sealed record KernelPaths
{
    private KernelPaths()
    {
    }

    /// <summary>How hc_pre, lora and attn_group reduce across a group (selector <c>wave-reduction</c>). Must be one the
    /// device runs (<see cref="WaveReductions.Unsupported"/>).</summary>
    public WaveReduction WaveReduction { get; init; }

    /// <summary>Rows and threads per row group of the dense quantized matvecs (selector <c>matvec-shape</c>).</summary>
    public MatVecShapeKind MatVecShape { get; init; }

    /// <summary>The wave size the dense matvecs are pinned to (selector <c>matvec-wave</c>); 0: the driver's choice. Must
    /// be one the device can pin (<see cref="WavePins.Unsupported"/>).</summary>
    public int MatVecWave { get; init; }

    /// <summary>The wave size attn_tile.hlsl and attn_group.hlsl are pinned to (selector <c>attn-wave</c>); null: the
    /// size of <see cref="WaveReduction"/> (unpinned with the tree). A size other than 32 runs attn_group.hlsl's
    /// groupshared path.</summary>
    public int? AttentionWave { get; init; }

    /// <summary>The weight classes whose prefill GEMMs (of the <see cref="GpuKernels.SupportsInt8Gemm"/> types) run on
    /// int8 dot products (selectors <c>gemm-q4k</c>, <c>gemm-q6k</c>, <c>gemm-q8</c>; <c>kernel=gemm-*:fp32</c> clears
    /// every class). Any class needs shader model 6.4.</summary>
    public Int8GemmClass Int8Classes { get; init; }

    /// <summary>The prefill GEMMs of F16 and F32 weights (selector <c>dml-gemm</c>); DirectML only where the kernels
    /// have a <see cref="GpuKernels.DmlGemm"/>.</summary>
    public DmlGemmPath DenseGemm { get; init; }

    /// <summary>The GEMMs of Q4_0 weights (selector <c>dml-gemm-q4</c>): a DirectML path stores them planar
    /// (<see cref="Q4Planar"/>).</summary>
    public DmlGemmPath Q4Gemm { get; init; }

    /// <summary>With a DirectML GEMM path, also the layers' output projections (debug key <c>dml-gemm-outputs</c>).</summary>
    public bool DmlGemmOutputs { get; init; } = true;

    /// <summary>Threads per state column of the recurrent delta-rule kernel (selector <c>gdn-lanes</c>). A head dim
    /// the value does not divide runs with 4.</summary>
    public int GdnLanes { get; init; } = 8;

    /// <summary>How prefill cuts the routed pairs into the tiles of the expert GEMMs (selector <c>expert-tiles</c>).</summary>
    public ExpertTilePath ExpertTiles { get; init; } = ExpertTilePath.Mixed;

    /// <summary>Split-K and blocks per stage of the dense int8 GEMMs (selector <c>int8-gemm-tiles</c>).</summary>
    public Int8GemmTilePath Int8GemmTiles { get; init; }

    /// <summary>How the dense fp32 GEMMs of quantized weights hold their operands (selector <c>fp32-gemm-tiles</c>).
    /// <see cref="Fp32GemmTilePath.Wave16"/> only on a device whose waves have exactly 16 lanes.</summary>
    public Fp32GemmTilePath Fp32GemmTiles { get; init; }

    /// <summary>When the own attention path runs the tiled kernel (debug key <c>attn-tile</c>; off outside a load).</summary>
    public TiledAttentionMode TiledAttention { get; init; } = TiledAttentionMode.Off;

    /// <summary>Prefill attention through the own kernels or DirectML (selector <c>attn-prefill</c>). A load takes
    /// DirectML only where its plan reserved the VRAM (Runtime.PlacementPlan.WithAttention), and the kernels only
    /// with a <see cref="GpuKernels.DmlAttention"/>; <see cref="Gpu.PrefillAttention.KernelFor"/> is the rule.</summary>
    public PrefillAttentionPath PrefillAttention { get; init; }

    /// <summary>Smallest key count (pos0 + n) of a prefill batch that goes through DirectML on the
    /// <see cref="PrefillAttentionPath.Dml"/> path (debug key <c>dml-attention-min-keys</c>, else the adapter's
    /// <see cref="AdapterDefaults"/>).</summary>
    public int DmlAttentionMinKeys { get; init; } = AdapterDefaults.Fallback.DmlAttentionMinKeys;

    /// <summary>How the tiled kernel's tile shapes derive from the default (selector <c>attn-tile-shape</c>).</summary>
    public AttnTileShape AttnTileShape { get; init; }

    /// <summary>A tile config to use instead of <see cref="AttnTileShape"/>'s (benchmarks and tests of candidate
    /// configs); null: the config <see cref="AttnTileShape"/> gives for the head dim and group.</summary>
    public AttnTileConfig? AttnTileOverride { get; init; }

    /// <summary>Compute units of the adapter, for the GEMM tile choice (CUs on AMD, SMs on NVIDIA, Xe cores on Intel).
    /// Neither D3D12 nor DXGI reports it (only vendor libraries do): a load takes it from <see cref="AdapterDefaults"/>,
    /// or from the debug key <c>gpu-compute-units</c>.</summary>
    public int ComputeUnits { get; init; } = AdapterDefaults.Fallback.ComputeUnits;

    /// <summary>Query-key pairs (tokens x keys x heads) one attention submission may cover
    /// (<see cref="GpuKernels.DefaultAttentionWorkBudget"/> outside a load).</summary>
    public long AttentionWorkBudget { get; init; } = GpuKernels.DefaultAttentionWorkBudget;

    /// <summary>Simulated int8 KV rows (debug key <c>kv-sim</c>).</summary>
    public KvSimulation KvSimulation { get; init; }

    /// <summary>The formats of the KV cache's rows (<see cref="ModelConfig.Kv"/>); set by <see cref="WithKv"/>.</summary>
    public KvFormats Kv { get; private init; } = KvFormats.F16;

    public bool QuantizedKv => Kv != KvFormats.F16;

    /// <summary>These paths over a cache of <paramref name="kv"/> rows. Only the own kernels read quantized
    /// ones, so no batch runs through DirectML, whatever was chosen for fp16 rows. Rows whose K and V differ in coding
    /// are never tiled: on the RX 6800 attn_tile.hlsl gives wrong results for q8 K beside fp16 V at 32 lanes
    /// (docs/decisions.md), and no option asks for such rows.</summary>
    public KernelPaths WithKv(KvFormats kv) => this with
    {
        Kv = kv,
        PrefillAttention = kv == KvFormats.F16 ? PrefillAttention : PrefillAttentionPath.Own,
        TiledAttention = kv.K.Coding != kv.V.Coding && TiledAttention != TiledAttentionMode.PerHead
            ? TiledAttentionMode.Off : TiledAttention,
    };

    /// <summary>Where the load puts its weights (selector <c>weight-buffers</c>): device memory, or on a UMA adapter
    /// CPU-visible system memory (<see cref="WeightBuffers.DirectKind"/>).</summary>
    public GpuBufferKind WeightKind { get; init; } = GpuBufferKind.Device;

    /// <summary>How a mapped MoE decode layer's routing reaches the CPU (selector <c>decode-readback</c>).</summary>
    public DecodeReadbackPath DecodeReadback { get; init; }

    /// <summary>Whether Q4_0 matrices are stored planar for DirectML.</summary>
    public bool Q4Planar => Q4Gemm != DmlGemmPath.Own;

    /// <summary>Whether any GEMM path runs through DirectML.</summary>
    public bool UsesDmlGemm => DenseGemm != DmlGemmPath.Own || Q4Planar;

    /// <summary>The paths a device with <paramref name="caps"/> runs before any choice: the class's wave reduction prior,
    /// int8 GEMMs for every class where shader model 6.4 compiles, dot2 tiles where the device runs them, own GEMMs,
    /// 8 DeltaNet lanes, staging weight buffers, the fallback compute units and the default attention budget.</summary>
    public static KernelPaths Defaults(DeviceCaps caps) => new()
    {
        WaveReduction = WaveReductions.Prior(caps),
        Int8Classes = caps.ShaderModel >= Vortice.Direct3D12.ShaderModel.Model6_4 ? Int8GemmClass.All : Int8GemmClass.None,
        AttnTileShape = AttnTileConfig.SupportsDot2(caps) ? AttnTileShape.Dot2 : AttnTileShape.Fp32,
    };
}
