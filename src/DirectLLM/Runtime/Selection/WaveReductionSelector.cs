using DirectLLM.Adapters;
using DirectLLM.Gguf;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>How hc_pre, lora and attn_group reduce across a thread group (<see cref="Gpu.WaveReduction"/>): tree
/// (groupshared memory only, the safe candidate), wave32 or wave64 (wave intrinsics with <c>[WaveSize]</c>, shader
/// model 6.6 and a lane range that contains the size). The pinned variants assume a wave is a run of consecutive
/// thread indices, which HLSL does not promise: the known-answer check is what admits them on a device.
///
/// Check: each kernel on a small shape (hc_pre F32 4 streams of 256, a rank-8 LoRA 512 -> 300 over 3 rows, grouped
/// attention G = 4, head dim 128, 4 queries over 61-64 keys with scores up to about +-100, so a wrong tile maximum
/// overflows) against fp64 references. Workload: one Qwen4-35B-A3B-sized decode step of each (hc_pre 4 x 2048 into
/// 260 rows, a rank-16 LoRA 2048 -> 4096, attention of one token over 4096 keys and of 64 tokens over 4096 keys,
/// 16 heads in 4 groups); the median of passes.</summary>
internal sealed class WaveReductionSelector : IKernelSelector
{
    public const string SelectorId = "wave-reduction";

    public const string Tree = "tree", Wave32 = "wave32", Wave64 = "wave64";

    public string Id => SelectorId;

    public string Description => "how hc_pre, lora and attn_group reduce across a thread group: tree (groupshared memory, any wave size), wave32 or wave64 (wave intrinsics, [WaveSize] pinned)";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Tree, Wave32, Wave64];

    public string Safe => Tree;

    public IReadOnlyList<string> ShaderFiles { get; } = ["hc_pre.hlsl", "lora.hlsl", "attn_group.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.08;

    public static WaveReduction ToReduction(string candidate) => candidate switch
    {
        Wave32 => WaveReduction.Wave32,
        Wave64 => WaveReduction.Wave64,
        Tree => WaveReduction.Tree,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public static string ToCandidate(WaveReduction reduction) => reduction switch
    {
        WaveReduction.Wave32 => Wave32,
        WaveReduction.Wave64 => Wave64,
        _ => Tree,
    };

    public string? Gate(DeviceCaps caps, string candidate) => WaveReductions.Unsupported(caps, ToReduction(candidate));

    /// <summary>The round-0 rule (<see cref="WaveReductions.Prior"/>): what the kernels used before this selector.</summary>
    public string Default(DeviceCaps caps) => ToCandidate(WaveReductions.Prior(caps));

    /// <summary>The default: tree on Intel already, where llama.cpp turned subgroup-size pinning off in its scalar
    /// attention "due to performance issues when enforcing subgroup sizes" and pinned compiles are unverified here.</summary>
    public string Prior(DeviceCaps caps) => Default(caps);

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        int wave = (int)ToReduction(candidate);
        string profile = wave == 0 ? "cs_6_0" : WaveReductions.Profile;
        Dictionary<string, string> D(params (string Key, int Value)[] pairs)
        {
            var d = pairs.ToDictionary(p => p.Key, p => p.Value.ToString(System.Globalization.CultureInfo.InvariantCulture));
            if (wave != 0)
            {
                d["WAVE"] = wave.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }
            return d;
        }
        yield return new KernelSpec("hc_pre.hlsl", D(("WQ8", 0), ("HC", 4), ("BPT", 1), ("RPG", 8), ("PENDING", 0)), profile);
        yield return new KernelSpec("lora.hlsl", D(("EXPERT", 0)), profile);
        int attnWave = WaveReductions.AttentionWave(ToReduction(candidate));
        var attn = new Dictionary<string, string> { ["HD"] = "128", ["G"] = "4", ["SPARSE"] = "0" };
        if (attnWave != 0)
        {
            attn["WAVE"] = "32";
        }
        yield return new KernelSpec("attn_group.hlsl", attn, attnWave == 0 ? "cs_6_0" : WaveReductions.Profile);
    }

    private static GpuKernels KernelsFor(GpuDevice device, string candidate) =>
        new(device) { WaveReduction = ToReduction(candidate) };

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuKernels k = KernelsFor(d, candidate);
        var rng = new Random(11);
        CheckResult hc = new HcPreCase(d, 3, 256, 4, 20, rng).Check(k);
        CheckResult lora = new LoraCase(d, 8, 512, 300, 3, rng).Check(k);
        CheckResult attn = new AttentionCase(d, 4, 60, 8, 2, 128, rng, 90f).Check(k);
        if (k.WaveReduction != ToReduction(candidate))
        {
            // GpuKernels fell back to the tree: the driver rejected a pinned kernel, so the candidate cannot run here.
            return new CheckResult(false, double.NaN, $"the driver rejected the [WaveSize] kernels of {candidate}");
        }
        return hc.And(lora).And(attn);
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuKernels k = KernelsFor(d, candidate);
        var rng = new Random(12);
        using var hc = new HcPreCase(d, 1, 2048, 4, 260, rng);
        using var lora = new LoraCase(d, 16, 2048, 4096, 1, rng);
        using var decode = new AttentionCase(d, 1, 4095, 16, 4, 128, rng, 1f);
        using var prefill = new AttentionCase(d, 64, 4032, 16, 4, 128, rng, 1f);
        // Units: 8 hc_pre, 8 LoRA terms, one decode and one prefill attention (a decode step's share of each).
        double seconds = AdaptiveTiming.SecondsPerPass((first, count) => AdaptiveTiming.GpuSeconds(d, "calibration wave-reduction",
            () =>
            {
                for (int u = first; u < first + count; u++)
                {
                    switch (u)
                    {
                        case 0:
                            for (int i = 0; i < 8; i++)
                            {
                                hc.Run(k);
                            }
                            break;
                        case 1:
                            for (int i = 0; i < 8; i++)
                            {
                                lora.Run(k);
                            }
                            break;
                        case 2:
                            decode.Run(k);
                            break;
                        default:
                            prefill.Run(k);
                            break;
                    }
                }
            }), 4, 0.25, 7, AdaptiveTiming.Statistic.Median);
        return k.WaveReduction == ToReduction(candidate) ? seconds
            : throw new InvalidOperationException($"the driver rejected the [WaveSize] kernels of {candidate}");
    }

    // ------------------------------------------------------------------ cases

    /// <summary>||a - b|| / ||b|| over doubles.</summary>
    internal static double RelError(ReadOnlySpan<float> actual, ReadOnlySpan<double> expected)
    {
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double e = actual[i] - expected[i];
            num += e * e;
            den += expected[i] * expected[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-300));
    }

    private static float[] Floats(int count, Random rng, float amplitude = 1f)
    {
        var a = new float[count];
        for (int i = 0; i < count; i++)
        {
            a[i] = (float)(rng.NextDouble() * 2 - 1) * amplitude;
        }
        return a;
    }

    private static GpuBuffer Buffer<T>(GpuDevice d, ReadOnlySpan<T> data, string name) where T : unmanaged
    {
        GpuBuffer b = d.CreateBuffer((ulong)(data.Length * System.Runtime.CompilerServices.Unsafe.SizeOf<T>()) + 64,
            GpuBufferKind.Device, name);
        d.Upload(b, data);
        return b;
    }

    private static float[] Read(GpuDevice d, GpuBuffer b, int count)
    {
        d.Flush("calibration check");
        return d.Readback<float>(b, count);
    }

    /// <summary>hc_pre with F32 weights, no pending combine.</summary>
    private sealed class HcPreCase : IDisposable
    {
        private readonly GpuDevice _d;
        private readonly int _n, _nEmbd, _hc, _rows;
        private readonly float[] _r, _gamma, _w;
        private readonly GpuBuffer _rb, _gb, _wb, _db, _sb;
        private const float Eps = 1e-6f;

        public HcPreCase(GpuDevice d, int n, int nEmbd, int hc, int rows, Random rng)
        {
            (_d, _n, _nEmbd, _hc, _rows) = (d, n, nEmbd, hc, rows);
            int width = hc * nEmbd;
            _r = Floats(n * width, rng, 2f);
            _gamma = Floats(width, rng);
            _w = Floats(rows * width, rng, 0.1f);
            _rb = Buffer<float>(d, _r, "calib-hc-r");
            _gb = Buffer<float>(d, _gamma, "calib-hc-gamma");
            _wb = Buffer<float>(d, _w, "calib-hc-w");
            _db = d.CreateBuffer((ulong)n * (ulong)rows * 4 + 64, GpuBufferKind.Device, "calib-hc-d");
            _sb = d.CreateBuffer((ulong)n * (ulong)hc * 4 + 64, GpuBufferKind.Device, "calib-hc-scale");
        }

        public void Run(GpuKernels k) =>
            k.HcPre(_rb, _gb, GgmlType.F32, _wb, _rows, _db, _sb, _n, _nEmbd, _hc, Eps, null);

        public CheckResult Check(GpuKernels k)
        {
            try
            {
                Run(k);
                float[] d = Read(_d, _db, _n * _rows);
                float[] scale = _d.Readback<float>(_sb, _n * _hc);
                int width = _hc * _nEmbd;
                var expectD = new double[_n * _rows];
                var expectS = new double[_n * _hc];
                for (int t = 0; t < _n; t++)
                {
                    for (int s = 0; s < _hc; s++)
                    {
                        double ss = 0;
                        for (int i = 0; i < _nEmbd; i++)
                        {
                            double v = _r[t * width + s * _nEmbd + i];
                            ss += v * v;
                        }
                        expectS[t * _hc + s] = 1 / Math.Sqrt(ss / _nEmbd + Eps);
                    }
                    for (int row = 0; row < _rows; row++)
                    {
                        double acc = 0;
                        for (int s = 0; s < _hc; s++)
                        {
                            double dot = 0;
                            for (int i = 0; i < _nEmbd; i++)
                            {
                                int c = s * _nEmbd + i;
                                dot += (double)_w[row * width + c] * _gamma[c] * _r[t * width + c];
                            }
                            acc += expectS[t * _hc + s] * dot;
                        }
                        expectD[t * _rows + row] = acc;
                    }
                }
                return CheckResult.Within(RelError(d, expectD), 2e-5, "hc_pre D")
                    .And(CheckResult.Within(RelError(scale, expectS), 2e-5, "hc_pre scale"));
            }
            finally
            {
                Dispose();
            }
        }

        public void Dispose()
        {
            _d.Flush("calibration");
            _rb.Dispose();
            _gb.Dispose();
            _wb.Dispose();
            _db.Dispose();
            _sb.Dispose();
        }
    }

    /// <summary>A matrix's LoRA term, added to Y.</summary>
    private sealed unsafe class LoraCase : IDisposable
    {
        private readonly GpuDevice _d;
        private readonly int _rows;
        private readonly LoraTensor _t;
        private readonly float[] _x, _y;
        private readonly GpuBuffer _ab, _bb, _xb, _yb;
        private readonly GpuLoraPair _pair;

        public LoraCase(GpuDevice d, int rank, int nIn, int nOut, int rows, Random rng)
        {
            (_d, _rows) = (d, rows);
            _t = new LoraTensor("calibration", rank, nIn, nOut, 1, false, 0.37f);
            float[] a = Floats((int)_t.ALength, rng), b = Floats((int)_t.BLength, rng);
            a.CopyTo(new Span<float>(_t.A(), a.Length));
            b.CopyTo(new Span<float>(_t.B(), b.Length));
            _ab = Buffer<float>(d, a, "calib-lora-a");
            _bb = Buffer<float>(d, b, "calib-lora-b");
            _pair = new GpuLoraPair(_t, _ab, _bb);
            _x = Floats(rows * nIn, rng);
            _y = Floats(rows * nOut, rng);
            _xb = Buffer<float>(d, _x, "calib-lora-x");
            _yb = Buffer<float>(d, _y, "calib-lora-y");
        }

        public void Run(GpuKernels k) => k.Lora(_pair, _xb, _t.NIn, _rows, _yb, _t.NOut, 0);

        public CheckResult Check(GpuKernels k)
        {
            try
            {
                Run(k);
                float[] y = Read(_d, _yb, _rows * _t.NOut);
                var expect = new double[_rows * _t.NOut];
                var h = new double[_t.Rank];
                for (int r = 0; r < _rows; r++)
                {
                    for (int j = 0; j < _t.Rank; j++)
                    {
                        double s = 0;
                        for (int i = 0; i < _t.NIn; i++)
                        {
                            s += (double)_t.A()[j * _t.NIn + i] * _x[r * _t.NIn + i];
                        }
                        h[j] = s;
                    }
                    for (int o = 0; o < _t.NOut; o++)
                    {
                        double s = 0;
                        for (int j = 0; j < _t.Rank; j++)
                        {
                            s += (double)_t.B()[o * _t.Rank + j] * h[j];
                        }
                        expect[r * _t.NOut + o] = _y[r * _t.NOut + o] + _t.Scale * s;
                    }
                }
                return CheckResult.Within(RelError(y, expect), 2e-5, "lora");
            }
            finally
            {
                Dispose();
            }
        }

        public void Dispose()
        {
            _d.Flush("calibration");
            _ab.Dispose();
            _bb.Dispose();
            _xb.Dispose();
            _yb.Dispose();
            _t.Dispose();
        }
    }

    /// <summary>Causal grouped attention of n queries at [pos0, pos0 + n) over an fp16 cache.</summary>
    private sealed class AttentionCase : IDisposable
    {
        private readonly GpuDevice _d;
        private readonly int _n, _pos0, _nHead, _nKv, _hd, _slots;
        private readonly float[] _q;
        private readonly Half[] _k, _v;
        private readonly GpuBuffer _qb, _kb, _vb, _ob, _pb;

        public AttentionCase(GpuDevice d, int n, int pos0, int nHead, int nKv, int hd, Random rng, float amplitude)
        {
            (_d, _n, _pos0, _nHead, _nKv, _hd) = (d, n, pos0, nHead, nKv, hd);
            int keys = pos0 + n, kvDim = nKv * hd;
            // Every other query row is scaled up: its scores reach about +-100, so a wrong running maximum makes
            // exp overflow instead of cancelling out.
            _q = Floats(n * nHead * hd, rng);
            for (int t = 0; t < n; t += 2)
            {
                for (int i = 0; i < nHead * hd; i++)
                {
                    _q[t * nHead * hd + i] *= amplitude;
                }
            }
            _k = Floats(keys * kvDim, rng).Select(f => (Half)f).ToArray();
            _v = Floats(keys * kvDim, rng).Select(f => (Half)f).ToArray();
            _slots = n * nHead * 128;
            _qb = Buffer<float>(d, _q, "calib-attn-q");
            _kb = Buffer<Half>(d, _k, "calib-attn-k");
            _vb = Buffer<Half>(d, _v, "calib-attn-v");
            _ob = d.CreateBuffer((ulong)n * (ulong)nHead * (ulong)hd * 4 + 64, GpuBufferKind.Device, "calib-attn-o");
            _pb = d.CreateBuffer(GpuKernels.AttentionPartialBytes(_slots, hd), GpuBufferKind.Device, "calib-attn-part");
        }

        public void Run(GpuKernels k)
        {
            if (!k.UsesGroupedAttention(_nHead, _nKv, _hd))
            {
                throw new InvalidOperationException($"attention {_nHead}/{_nKv}x{_hd} does not take the grouped kernel");
            }
            k.Attention(_qb, _kb, _vb, _ob, _pb, _slots, _n, _pos0, _nHead, _nKv, _hd);
        }

        public CheckResult Check(GpuKernels k)
        {
            try
            {
                Run(k);
                float[] o = Read(_d, _ob, _n * _nHead * _hd);
                var expect = new double[o.Length];
                int kvDim = _nKv * _hd, g = _nHead / _nKv;
                double scale = 1 / Math.Sqrt(_hd);
                for (int t = 0; t < _n; t++)
                {
                    int len = _pos0 + t + 1;
                    var p = new double[len];
                    for (int h = 0; h < _nHead; h++)
                    {
                        int kv = h / g;
                        double max = double.NegativeInfinity;
                        for (int j = 0; j < len; j++)
                        {
                            double s = 0;
                            for (int i = 0; i < _hd; i++)
                            {
                                s += (double)_q[(t * _nHead + h) * _hd + i] * (double)_k[j * kvDim + kv * _hd + i];
                            }
                            p[j] = s * scale;
                            max = Math.Max(max, p[j]);
                        }
                        double sum = 0;
                        for (int j = 0; j < len; j++)
                        {
                            p[j] = Math.Exp(p[j] - max);
                            sum += p[j];
                        }
                        for (int i = 0; i < _hd; i++)
                        {
                            double acc = 0;
                            for (int j = 0; j < len; j++)
                            {
                                acc += p[j] * (double)_v[j * kvDim + kv * _hd + i];
                            }
                            expect[(t * _nHead + h) * _hd + i] = acc / sum;
                        }
                    }
                }
                return CheckResult.Within(RelError(o, expect), 5e-4, "grouped attention");
            }
            finally
            {
                Dispose();
            }
        }

        public void Dispose()
        {
            _d.Flush("calibration");
            _qb.Dispose();
            _kb.Dispose();
            _vb.Dispose();
            _ob.Dispose();
            _pb.Dispose();
        }
    }
}
