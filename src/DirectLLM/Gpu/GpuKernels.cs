using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

/// <summary>Typed entry points for the engine's HLSL kernels: each validates
/// shapes and the byte ranges the kernel will touch, picks its variant and
/// dispatch geometry, and records it into the device's open list. Weights stay
/// in the GGUF block layout. All activations are fp32, the KV cache fp16 or <see cref="KernelPaths.Kv"/>.</summary>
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
    /// run, a wave size it cannot pin, or int8 GEMMs below shader model 6.4, throw <see cref="NotSupportedException"/>.</summary>
    public GpuKernels(GpuDevice gpu, KernelPaths paths)
    {
        if (WaveReductions.Unsupported(gpu.Caps, paths.WaveReduction) is { } reason)
        {
            throw new NotSupportedException(reason);
        }
        foreach (int pin in (ReadOnlySpan<int>)[paths.MatVecWave, paths.AttentionWave ?? 0])
        {
            if (pin != 0 && WavePins.Unsupported(gpu.Caps, pin) is { } why)
            {
                throw new NotSupportedException(why);
            }
        }
        if (paths.Int8Classes != Int8GemmClass.None && !gpu.SupportsInt8Dot)
        {
            throw new NotSupportedException($"{gpu.AdapterName} runs shader model {gpu.ShaderModel}; the int8 GEMMs need 6.4");
        }
        if (paths.QuantizedKv && paths.KvSimulation != KvSimulation.None)
        {
            throw new ArgumentException($"kv-sim rewrites fp16 KV rows; the cache's are {paths.Kv.Id}");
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
        SparseGroupAttention = SparseGroupAttention,
        Log = Log,
        Submitter = Submitter,
        Profile = Profile,
        GemmScratch = GemmScratch,
        QuantScratch = QuantScratch,
        KvPackScratch = KvPackScratch,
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

    /// <summary><paramref name="file"/> pinned to <paramref name="wave"/> lanes through the define
    /// <paramref name="pin"/>, for a kernel whose result does not depend on the wave size; 0 leaves it unpinned. A pin
    /// the driver rejects falls back to the unpinned kernel (the same result) and sets <see cref="PinRejected"/>.</summary>
    private ComputeKernel PinnedKernel(string file, Dictionary<string, string> defines, int wave,
        string profile = "cs_6_0", string pin = "WAVE")
    {
        if (wave != 0)
        {
            try
            {
                KernelSpec pinned = PinnedSpec(file, defines, wave, profile, pin);
                return _gpu.GetKernel(pinned.File, pinned.Defines, profile: pinned.Profile);
            }
            catch (Exception e) when (e is not DeviceRemovedException && !_gpu.IsLost)
            {
                PinRejected = true;
                Log?.Invoke($"warning: {_gpu.AdapterName} cannot run {file} with [WaveSize({wave})] " +
                            $"({e.Message.Split('\n')[0].Trim()}); using it unpinned");
            }
        }
        return _gpu.GetKernel(file, defines, profile: profile);
    }

    /// <summary>What <see cref="PinnedKernel"/> compiles for a pin the driver takes (0: the unpinned kernel).</summary>
    internal static KernelSpec PinnedSpec(string file, Dictionary<string, string> defines, int wave,
        string profile = "cs_6_0", string pin = "WAVE") => wave == 0 ? new KernelSpec(file, defines, profile)
        : new KernelSpec(file, new Dictionary<string, string>(defines)
        {
            [pin] = wave.ToString(System.Globalization.CultureInfo.InvariantCulture),
        }, WaveReductions.Profile);

    /// <summary>Whether the driver rejected a pin of <see cref="PinnedKernel"/>: a selector's candidate that pins must
    /// not be admitted on the unpinned kernel's result, nor timed on it. Set per kernel at its first use, so after a
    /// passed check another shape or weight type may still be rejected; a load then runs that kernel unpinned.</summary>
    public bool PinRejected { get; private set; }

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
        QuantQ8, GemmQ8, GemmExpertQ8, Lora, AttnTile, MoeSwigluTile, MoeMapReadback,
        GemmWave16, KvPack, Fwht,
    }

    private readonly record struct KernelKey(KernelId Id, int A, int B, int C, int D, int E);

    private readonly Dictionary<KernelKey, ComputeKernel> _kernels = new();

    /// <summary>Kernels built so far (for tests).</summary>
    internal int BuiltKernels => _kernels.Count;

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
        // A = file index (MatVecInfo) | WTYPE << 8, B = TPR, C = NR, D = RPG, E = flags | wave pin << 8
        KernelId.MatVec => PinnedKernel(MatVecFiles[k.A & 0xFF],
            MatVecDefines(k.A, k.B, k.C, k.D, (k.E & 1) != 0, (k.E & 2) != 0), k.E >> 8),
        KernelId.Gemm => _gpu.GetKernel("gemm.hlsl", Defines(("WTYPE", k.A), ("BM", k.B), ("BN", k.C),
            ("ACC", k.D), ("SPLITK", k.E))),
        KernelId.GemmWave16 => _gpu.GetKernel(WaveGemmFile, WaveGemmDefines(k.A, k.B != 0)),
        KernelId.GemmReduce => _gpu.GetKernel("gemm_reduce.hlsl", Defines(("ACC", k.A))),
        KernelId.QuantQ8 => _gpu.GetKernel("quant_q8_1.hlsl", Defines(("QK", k.A))),
        KernelId.GemmQ8 => _gpu.GetKernel("gemm_q8.hlsl", Defines(("WTYPE", k.A), ("BM", k.B), ("BN", k.C),
            ("ACC", k.D), ("SPLITK", k.E & 1), ("NB", k.E >> 1)), profile: Int8Profile),
        KernelId.GemmExpertQ8 => _gpu.GetKernel("gemm_q8_expert.hlsl", Defines(("WTYPE", k.A), ("BM", k.B),
            ("BN", k.C), ("NB", k.D)), profile: Int8Profile),
        // A = GROUPS, B = ADD
        KernelId.RmsNorm => k.A > 1 ? _gpu.GetKernel("rmsnorm.hlsl", Defines(("GROUPS", k.A)))
            : k.B != 0 ? _gpu.GetKernel("rmsnorm.hlsl", Defines(("ADD", 1))) : _gpu.GetKernel("rmsnorm.hlsl"),
        KernelId.QkNormRope => _gpu.GetKernel("qk_norm_rope.hlsl", QkNormRopeDefines(k.A, k.B)),
        // B = AttentionKeys, C = RowFormats
        KernelId.Attn => _gpu.GetKernel("attn.hlsl", WithRows(WithKeys(Defines(("HD", k.A)), (AttentionKeys)k.B), k.C)),
        KernelId.KvPack => _gpu.GetKernel("kv_pack.hlsl", Defines(("HD", k.A), ("ROT", k.B))),
        KernelId.Fwht => _gpu.GetKernel("fwht.hlsl", Defines(("HD", k.A), ("ROT", k.B))),
        KernelId.AttnCombine => _gpu.GetKernel("attn_combine.hlsl", Defines(("HD", k.A))),
        // C = AttentionKeys | RowFormats << 2, D = WAVE (0 or 32), E = PIN (0 or a wave size, with WAVE 0)
        KernelId.AttnGroup => k.E != 0
            ? PinnedKernel("attn_group.hlsl", GroupDefines(k), k.E, pin: "PIN")
            : WaveKernel("attn_group.hlsl", GroupDefines(k), k.D),
        // C = WAVE (0 or a pinned size), D = AttnTileConfig.Pack(), E = AttentionKeys | RowFormats << 2
        KernelId.AttnTile => TileKernelBuild(k.A, k.B, k.C, AttnTileConfig.Unpack(k.D), (AttentionKeys)(k.E & 3), k.E >> 2),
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
        KernelId.MoeMapReadback => _gpu.GetKernel(MoeMapReadbackSpec.File, MoeMapReadbackSpec.Defines),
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
        KernelId.SigmoidGate => k.A != 0 ? _gpu.GetKernel("sigmoid_gate.hlsl", Defines(("SEPARATE", 1)))
            : _gpu.GetKernel("sigmoid_gate.hlsl"),
        _ => BuildQwen4(k),
    };

    private static Dictionary<string, string> Defines(params (string Key, object Value)[] pairs) =>
        pairs.ToDictionary(p => p.Key, p => p.Value.ToString()!);

    /// <summary>qk_norm_rope's defines for head dim <paramref name="hd"/> and the variant flags.</summary>
    private static Dictionary<string, string> QkNormRopeDefines(int hd, int flags)
    {
        Dictionary<string, string> d = Defines(("HD", hd));
        foreach ((int flag, string name) in (ReadOnlySpan<(int, string)>)
                 [(QkQIn, "QIN"), (QkNoNorm, "NONORM"), (QkBias, "BIAS"), (QkInterleaved, "INTERLEAVED"),
                     (QkNoRope, "NOROPE")])
        {
            if ((flags & flag) != 0)
            {
                d[name] = "1";
            }
        }
        return d;
    }

    /// <summary>Which keys an attention kernel reads for a query (the defines SPARSE and WINDOW).</summary>
    private enum AttentionKeys
    {
        /// <summary>Every position up to its own.</summary>
        Causal,

        /// <summary>A list of slots (Qwen4's QSA).</summary>
        Sparse,

        /// <summary>The last <c>window</c> positions up to its own.</summary>
        Window,
    }

    private static Dictionary<string, string> WithKeys(Dictionary<string, string> defines, AttentionKeys keys)
    {
        if (keys != AttentionKeys.Causal)
        {
            defines[keys == AttentionKeys.Sparse ? "SPARSE" : "WINDOW"] = "1";
        }
        return defines;
    }

    /// <summary>The codings of the cache's K (bit 0) and V (bit 1) rows, in the keys of the attention kernels.</summary>
    private int RowFormats => (int)Paths.Kv.K.Coding | (int)Paths.Kv.V.Coding << 1;

    /// <summary>Adds KFMT and VFMT for <see cref="RowFormats"/>; nothing for fp16 rows, the shaders' default.</summary>
    private static Dictionary<string, string> WithRows(Dictionary<string, string> defines, int formats)
    {
        if (formats != 0)
        {
            defines["KFMT"] = (formats & 1) != 0 ? "1" : "0";
            defines["VFMT"] = (formats & 2) != 0 ? "1" : "0";
        }
        return defines;
    }

    /// <summary>attn_group's defines for head dim A, group B, and the keys and row formats C.</summary>
    private static Dictionary<string, string> GroupDefines(KernelKey k)
    {
        var keys = (AttentionKeys)(k.C & 3);
        Dictionary<string, string> d = Defines(("HD", k.A), ("G", k.B), ("SPARSE", keys == AttentionKeys.Sparse ? 1 : 0));
        return WithRows(keys == AttentionKeys.Window ? WithKeys(d, keys) : d, k.C >> 2);
    }

    /// <summary>Y[r] = rms_norm(X[row0 + r]) * w for r in [0, rows).</summary>
    public void RmsNorm(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps,
        int row0 = 0) => RmsNormGrouped(x, w, y, rows, dim, eps, row0, groups: 1);

    /// <summary>Y[r] += rms_norm(X[r]) * w for r in [0, rows): a post norm folding its block's output into the
    /// residual.</summary>
    public void AddRmsNorm(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps) =>
        RmsNormGrouped(x, w, y, rows, dim, eps, row0: 0, groups: 1, add: true);

    /// <summary>Y[r] = rms_norm(X[row0 + r]) * w[(row0 + r) % groups] for r in [0, rows): Qwen4's per-stream norm of
    /// the hyper-connection residual (w is [groups][dim]). <paramref name="add"/>: Y += (one group only).</summary>
    public void RmsNormGrouped(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps,
        int row0, int groups, bool add = false)
    {
        if (dim % 4 != 0 || rows <= 0 || rows > 65535 || row0 < 0)
        {
            throw new ArgumentException($"rmsnorm: rows {rows}, dim {dim} (multiple of 4), row0 {row0}");
        }
        x.Require((ulong)(row0 + rows) * (ulong)dim * 4, "rmsnorm X");
        if (groups < 1 || add && groups > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(groups));
        }
        w.Require((ulong)groups * (ulong)dim * 4, "rmsnorm w");
        y.Require((ulong)rows * (ulong)dim * 4, "rmsnorm Y");
        using GpuDevice.TimingScope region = Region(groups > 1 ? "hc_norm" : "rmsnorm");
        _gpu.Dispatch(Kernel(KernelId.RmsNorm, groups, add ? 1 : 0), (uint)rows, 1, 1,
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
