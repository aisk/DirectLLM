using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

/// <summary>Typed entry points for the engine's HLSL kernels: each validates
/// shapes and the byte ranges the kernel will touch, picks its variant and
/// dispatch geometry, and records it into the device's open list. Weights stay
/// in the GGUF block layout. All activations are fp32, the KV cache fp16.</summary>
internal sealed partial class GpuKernels
{
    /// <summary>Bytes some kernels read past the last quant block (dword loads of
    /// 2-byte aligned Q8_0/Q6_K blocks): weight ranges must include them.</summary>
    public const ulong WeightTailPadding = 4;

    /// <summary>Key slots per attention partial-result buffer entry, see
    /// <see cref="AttentionPartialBytes"/>.</summary>
    public const int AttentionTile = 128;

    private readonly GpuDevice _gpu;

    /// <summary>Kernels on <paramref name="gpu"/> with <see cref="KernelPaths.Defaults"/> for its caps.</summary>
    public GpuKernels(GpuDevice gpu) : this(gpu, KernelPaths.Defaults(gpu.Caps))
    {
    }

    /// <summary>Kernels on <paramref name="gpu"/> running <paramref name="paths"/>. A wave reduction the device cannot
    /// run, or int8 GEMMs below shader model 6.4, throw <see cref="NotSupportedException"/>.</summary>
    public GpuKernels(GpuDevice gpu, KernelPaths paths)
    {
        if (WaveReductions.Unsupported(gpu.Caps, paths.WaveReduction) is { } reason)
        {
            throw new NotSupportedException(reason);
        }
        if (paths.Int8Classes != Int8GemmClass.None && !gpu.SupportsInt8Dot)
        {
            throw new NotSupportedException($"{gpu.AdapterName} runs shader model {gpu.ShaderModel}; the int8 GEMMs need 6.4");
        }
        _gpu = gpu;
        Paths = paths;
        _waveReduction = paths.WaveReduction;
    }

    /// <summary>The kernel paths these kernels run (fixed at construction).</summary>
    public KernelPaths Paths { get; }

    /// <summary>Kernels on the same device and wiring (<see cref="Log"/>, <see cref="Submitter"/>,
    /// <see cref="Profile"/>, the scratch ranges, the tuning hooks and test switches, the DirectML objects) running
    /// <paramref name="paths"/>: for tests and benchmarks that compare paths over one setup.</summary>
    public GpuKernels With(KernelPaths paths) => new(_gpu, paths)
    {
        GroupedAttention = GroupedAttention,
        SparseGroupAttention = SparseGroupAttention,
        Log = Log,
        Submitter = Submitter,
        Profile = Profile,
        GemmScratch = GemmScratch,
        QuantScratch = QuantScratch,
        MatVecShapeOverride = MatVecShapeOverride,
        GemmTileOverride = GemmTileOverride,
        DmlGemm = DmlGemm,
        DmlAttention = DmlAttention,
    };

    /// <summary>The wave reduction the kernels run: <see cref="KernelPaths.WaveReduction"/>, or
    /// <see cref="WaveReduction.Tree"/> once the driver rejected a pinned kernel (<see cref="WaveKernel"/>).</summary>
    private WaveReduction _waveReduction;

    /// <summary>How hc_pre, lora and attn_group reduce across a group (<see cref="WaveReduction"/>):
    /// <see cref="KernelPaths.WaveReduction"/> until the driver rejects a pinned kernel, the tree from then on.</summary>
    public WaveReduction WaveReduction => _waveReduction;

    /// <summary><paramref name="file"/> compiled for the wave size <paramref name="wave"/> (0: unpinned, the
    /// file's groupshared variant; else WAVE = wave with <c>[WaveSize]</c> under <see cref="WaveReductions.Profile"/>).
    /// A driver that reports shader model 6.6 but rejects the pinned candidate (its DXIL or the pipeline) does not fail
    /// the forward pass: this kernel and every later one fall back to <see cref="WaveReduction.Tree"/>, with a line in
    /// <see cref="Log"/>.</summary>
    private ComputeKernel WaveKernel(string file, Dictionary<string, string> defines, int wave)
    {
        if (wave == 0)
        {
            return _gpu.GetKernel(file, defines);
        }
        var pinned = new Dictionary<string, string>(defines)
        {
            ["WAVE"] = wave.ToString(System.Globalization.CultureInfo.InvariantCulture),
        };
        try
        {
            return _gpu.GetKernel(file, pinned, profile: WaveReductions.Profile);
        }
        catch (Exception e) when (e is not DeviceRemovedException && !_gpu.IsLost)
        {
            Log?.Invoke($"warning: {_gpu.AdapterName} cannot run {file} with [WaveSize({wave})] " +
                        $"({e.Message.Split('\n')[0].Trim()}); using the groupshared reductions");
            _waveReduction = WaveReduction.Tree;
            return _gpu.GetKernel(file, defines);
        }
    }

    /// <summary>Receives the kernels' warnings (a pinned wave reduction the driver rejected); null drops them.</summary>
    public Action<string>? Log { get; set; }

    public GpuDevice Device => _gpu;

    /// <summary>Submits the open list when a kernel must split its work over several submissions (attention
    /// slices). The owner (<see cref="GpuBackend"/>) routes it through its own submit so its submission policy
    /// counters stay right; defaults to <see cref="GpuDevice.Submit"/>.</summary>
    public Func<string, ulong>? Submitter { get; set; }

    /// <summary>Wrap every dispatch in a timestamp region named after the kernel
    /// (adds global UAV barriers; for profiling only).</summary>
    public bool Profile { get; set; }

    private GpuDevice.TimingScope Region(string name) => Profile ? _gpu.Time(name) : default;

    private GpuDevice.TimingScope Region(string prefix, GgmlType type) =>
        Profile ? _gpu.Time(prefix + "." + type) : default;

    // ------------------------------------------------------------ kernel cache

    /// <summary>Kernels of this class, cached per (kernel, parameters) so a dispatch does not build define
    /// dictionaries or string keys (hundreds of dispatches per decoded token).</summary>
    private enum KernelId
    {
        MatVec, Gemm, RmsNorm, QkNormRope, Attn, AttnCombine, SiluMul, MoeTopK, MatVecExpert, GemmExpert, MoeSwiglu,
        MoeCombine, MoeMap, AttnMask, GemmReduce, Zero, GdnConv, GdnPrep, GdnRecurrent, GdnNormGate,
        GatedQkNormRope, SigmoidGate, ShexpScale, HcLo, HcMix, HcCombine, QsaStore, QsaPool, QsaQuery, QsaScore,
        QsaSelect, PleGate, PleConv, HcPre, HcMixFused, MoeCombineHc, AttnGroup, VitNorm, VitBias, VitAttn, VitQ8,
        QuantQ8, GemmQ8, GemmExpertQ8, Lora, AttnTile, MoeSwigluTile,
    }

    private readonly record struct KernelKey(KernelId Id, int A, int B, int C, int D, int E);

    private readonly Dictionary<KernelKey, ComputeKernel> _kernels = new();

    private ComputeKernel Kernel(KernelId id, int a = 0, int b = 0, int c = 0, int d = 0, int e = 0)
    {
        var key = new KernelKey(id, a, b, c, d, e);
        if (!_kernels.TryGetValue(key, out ComputeKernel? kernel))
        {
            kernel = Build(key);
            _kernels[key] = kernel;
        }
        return kernel;
    }

    private ComputeKernel Build(KernelKey k) => k.Id switch
    {
        // A = file index (MatVecInfo) | WTYPE << 8, B = TPR, C = NR, D = RPG, E = flags
        KernelId.MatVec => (k.A & 0xFF) == GenericMatVecFile
            ? _gpu.GetKernel(MatVecFiles[GenericMatVecFile], Defines(("WTYPE", k.A >> 8), ("TPR", k.B), ("NR", k.C),
                ("RPG", k.D), ("ACC", k.E & 1), ("MC", k.E >> 1)))
            : _gpu.GetKernel(MatVecFiles[k.A & 0xFF], Defines(("TPR", k.B), ("NR", k.C), ("RPG", k.D),
                ("ACC", k.E & 1), ("MC", k.E >> 1))),
        KernelId.Gemm => _gpu.GetKernel("gemm.hlsl", Defines(("WTYPE", k.A), ("BM", k.B), ("BN", k.C),
            ("ACC", k.D), ("SPLITK", k.E))),
        KernelId.GemmReduce => _gpu.GetKernel("gemm_reduce.hlsl", Defines(("ACC", k.A))),
        KernelId.QuantQ8 => _gpu.GetKernel("quant_q8_1.hlsl", Defines(("QK", k.A))),
        KernelId.GemmQ8 => _gpu.GetKernel("gemm_q8.hlsl", Defines(("WTYPE", k.A), ("BM", k.B), ("BN", k.C),
            ("ACC", k.D), ("SPLITK", k.E & 1), ("NB", k.E >> 1)), profile: Int8Profile),
        KernelId.GemmExpertQ8 => _gpu.GetKernel("gemm_q8_expert.hlsl", Defines(("WTYPE", k.A), ("BM", k.B),
            ("BN", k.C), ("NB", k.D)), profile: Int8Profile),
        KernelId.RmsNorm => k.A > 1 ? _gpu.GetKernel("rmsnorm.hlsl", Defines(("GROUPS", k.A))) : _gpu.GetKernel("rmsnorm.hlsl"),
        KernelId.QkNormRope => _gpu.GetKernel("qk_norm_rope.hlsl", QkNormRopeDefines(k.A, k.B)),
        KernelId.Attn => _gpu.GetKernel("attn.hlsl", k.B != 0 ? Defines(("HD", k.A), ("SPARSE", 1)) : Defines(("HD", k.A))),
        KernelId.AttnCombine => _gpu.GetKernel("attn_combine.hlsl", Defines(("HD", k.A))),
        // D = WAVE (0 or 32)
        KernelId.AttnGroup => WaveKernel("attn_group.hlsl", Defines(("HD", k.A), ("G", k.B), ("SPARSE", k.C)), k.D),
        // D = WAVE (0 or a pinned size), E = AttnTileConfig.Pack()
        KernelId.AttnTile => TileKernelBuild(k.A, k.B, k.C, AttnTileConfig.Unpack(k.D)),
        KernelId.SiluMul => _gpu.GetKernel("silu_mul.hlsl"),
        KernelId.MoeTopK => _gpu.GetKernel("moe_topk.hlsl"),
        KernelId.MatVecExpert => _gpu.GetKernel("matvec_expert.hlsl", Defines(("WTYPE", k.A), ("TPR", k.B),
            ("NR", k.C), ("RPG", k.D))),
        KernelId.GemmExpert => _gpu.GetKernel("gemm_expert.hlsl", Defines(("WTYPE", k.A), ("BM", k.B),
            ("BN", k.C))),
        KernelId.MoeSwiglu => _gpu.GetKernel("moe_swiglu.hlsl", Defines(("SPLIT", k.A), ("LORA", k.B))),
        // C = QK (0: fp32 output)
        KernelId.MoeSwigluTile => _gpu.GetKernel("moe_swiglu_tile.hlsl", Defines(("SPLIT", k.A), ("LORA", k.B),
            ("QK", k.C))),
        KernelId.MoeCombine => _gpu.GetKernel("moe_combine.hlsl"),
        KernelId.MoeMap => _gpu.GetKernel("moe_map.hlsl"),
        KernelId.AttnMask => _gpu.GetKernel("attn_mask.hlsl"),
        KernelId.Zero => _gpu.GetKernel("zero.hlsl"),
        // B = WAVE (0, 32 or 64)
        KernelId.Lora => WaveKernel("lora.hlsl", Defines(("EXPERT", k.A)), k.B),
        _ => BuildQwen35(k),
    };

    private ComputeKernel BuildQwen35(KernelKey k) => k.Id switch
    {
        KernelId.GdnConv => _gpu.GetKernel("gdn_conv.hlsl", Defines(("KERNEL", k.A))),
        KernelId.GdnPrep => _gpu.GetKernel("gdn_prep.hlsl", Defines(("D", k.A))),
        KernelId.GdnRecurrent => _gpu.GetKernel("gdn_recurrent.hlsl", Defines(("D", k.A), ("LANES", k.B))),
        KernelId.ShexpScale => k.A != 0 ? _gpu.GetKernel("shexp_scale.hlsl", Defines(("SWIGLU", 1)))
            : _gpu.GetKernel("shexp_scale.hlsl"),
        KernelId.GdnNormGate => _gpu.GetKernel("gdn_norm_gate.hlsl",
            k.B != 0 ? Defines(("D", k.A), ("SIGMOID", 1)) : Defines(("D", k.A))),
        KernelId.GatedQkNormRope => _gpu.GetKernel("gated_qk_norm_rope.hlsl", Defines(("HD", k.A), ("ROPE", k.B))),
        KernelId.SigmoidGate => _gpu.GetKernel("sigmoid_gate.hlsl"),
        _ => BuildQwen4(k),
    };

    private static Dictionary<string, string> Defines(params (string Key, object Value)[] pairs) =>
        pairs.ToDictionary(p => p.Key, p => p.Value.ToString()!);

    /// <summary>qk_norm_rope's defines for head dim <paramref name="hd"/> and the variant flags.</summary>
    private static Dictionary<string, string> QkNormRopeDefines(int hd, int flags)
    {
        Dictionary<string, string> d = Defines(("HD", hd));
        foreach ((int flag, string name) in (ReadOnlySpan<(int, string)>)
                 [(QkQIn, "QIN"), (QkNoNorm, "NONORM"), (QkBias, "BIAS"), (QkInterleaved, "INTERLEAVED")])
        {
            if ((flags & flag) != 0)
            {
                d[name] = "1";
            }
        }
        return d;
    }

    /// <summary>Y[r] = rms_norm(X[row0 + r]) * w for r in [0, rows).</summary>
    public void RmsNorm(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps,
        int row0 = 0) => RmsNormGrouped(x, w, y, rows, dim, eps, row0, groups: 1);

    /// <summary>Y[r] = rms_norm(X[row0 + r]) * w[(row0 + r) % groups] for r in [0, rows): Qwen4's per-stream norm of
    /// the hyper-connection residual (w is [groups][dim]).</summary>
    public void RmsNormGrouped(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps,
        int row0, int groups)
    {
        if (dim % 4 != 0 || rows <= 0 || rows > 65535 || row0 < 0)
        {
            throw new ArgumentException($"rmsnorm: rows {rows}, dim {dim} (multiple of 4), row0 {row0}");
        }
        x.Require((ulong)(row0 + rows) * (ulong)dim * 4, "rmsnorm X");
        if (groups < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(groups));
        }
        w.Require((ulong)groups * (ulong)dim * 4, "rmsnorm w");
        y.Require((ulong)rows * (ulong)dim * 4, "rmsnorm Y");
        using GpuDevice.TimingScope region = Region(groups > 1 ? "hc_norm" : "rmsnorm");
        _gpu.Dispatch(Kernel(KernelId.RmsNorm, groups), (uint)rows, 1, 1,
            [(uint)dim, BitConverter.SingleToUInt32Bits(eps), (uint)row0], [x, w], [y]);
    }

    /// <summary>g = silu(g) * u over <paramref name="count"/> floats.</summary>
    public void SiluMul(GpuBufferRange g, GpuBufferRange u, int count)
    {
        if (count <= 0 || count % 4 != 0)
        {
            throw new ArgumentException($"silu_mul: count {count} must be a positive multiple of 4");
        }
        g.Require((ulong)count * 4, "silu_mul G");
        u.Require((ulong)count * 4, "silu_mul U");
        uint groups = (uint)((count / 4 + 255) / 256);
        uint gx = Math.Min(groups, 65535u);
        uint gy = (groups + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("silu_mul");
        _gpu.Dispatch(Kernel(KernelId.SiluMul), gx, gy, 1, [(uint)count, gx], [u], [g]);
    }
}

/// <summary>GEMM dispatch shape: BM x BN output tile per thread group and the split-K factor (1 = none).</summary>
internal readonly record struct GemmTile(int Bm, int Bn, int SplitK = 1, int Nb = 2);
