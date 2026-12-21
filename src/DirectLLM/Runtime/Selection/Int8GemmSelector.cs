using System.Buffers.Binary;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using Vortice.Direct3D12;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>Whether the prefill GEMMs of one weight class (<see cref="Int8GemmClass"/>) run on int8 dot products
/// (gemm_q8.hlsl over activations quantized by quant_q8_1.hlsl) or as fp32 dequant GEMMs (gemm.hlsl, the safe
/// candidate). D3D12 says only whether shader model 6.4's <c>dot4add_i8packed</c> compiles, not whether the hardware
/// runs it natively (NVIDIA Pascal, Intel Gen9-11 and WARP emulate it), so the choice is timed per class: the classes
/// differ in what the unpacking costs next to the dot products. The expert GEMMs follow the dense choice of their
/// class (same bodies).
///
/// Check: every type of the class on grid activations (exactly representable after the int8 quantization, so both
/// paths must match the fp64 product closely), 37 x 1280 -> 200 with the built-in tile and split-K. Workload: one
/// Qwen3-8B layer's matmuls (q, k, v over one input, o, gate and up over one input, down) at 256 tokens in the
/// representative type, activation quantization included and reused as prefill reuses it.</summary>
internal sealed class Int8GemmSelector : IKernelSelector
{
    public const string Int8 = "int8", Fp32 = "fp32";

    /// <summary>Selector ids: "gemm-q4k" (Q4_K, Q5_K), "gemm-q6k" (Q6_K), "gemm-q8" (Q8_0, IQ4_NL, and Q4_0 experts).</summary>
    public const string KQuantId = "gemm-q4k", Q6KId = "gemm-q6k", Block32Id = "gemm-q8";

    /// <summary>The selector of each class, in calibration order.</summary>
    public static Int8GemmSelector KQuant { get; } = new(Int8GemmClass.KQuant);

    public static Int8GemmSelector Q6K { get; } = new(Int8GemmClass.Q6K);

    public static Int8GemmSelector Block32 { get; } = new(Int8GemmClass.Block32);

    public static IReadOnlyList<Int8GemmSelector> All { get; } = [KQuant, Q6K, Block32];

    /// <summary>Tokens of the timed workload.</summary>
    public const int Tokens = 256;

    /// <summary>(n_in, n_out, input) of the workload: one Qwen3-8B layer; GEMMs with the same input share its
    /// quantized copy.</summary>
    private static readonly (int NIn, int NOut, int Input)[] Layer =
        [(4096, 4096, 0), (4096, 1024, 0), (4096, 1024, 0), (4096, 4096, 1), (4096, 12288, 2), (4096, 12288, 2), (12288, 4096, 3)];

    /// <summary>Distinct inputs of <see cref="Layer"/>.</summary>
    private const int Inputs = 4;

    /// <summary>Split-K scratch of the check and the workload.</summary>
    private const ulong ScratchBytes = 32UL << 20;

    private const int CheckRows = 37, CheckIn = 1280, CheckOut = 200;

    private Int8GemmSelector(Int8GemmClass weightClass)
    {
        Class = weightClass;
        (Id, Types) = weightClass switch
        {
            Int8GemmClass.KQuant => (KQuantId, new[] { GgmlType.Q4_K, GgmlType.Q5_K }),
            Int8GemmClass.Q6K => (Q6KId, new[] { GgmlType.Q6_K }),
            // Q4_0 is in the class too, but has a GEMM only in the expert kernels.
            Int8GemmClass.Block32 => (Block32Id, new[] { GgmlType.Q8_0, GgmlType.IQ4_NL }),
            _ => throw new ArgumentOutOfRangeException(nameof(weightClass)),
        };
    }

    public Int8GemmClass Class { get; }

    /// <summary>The weight types of the class with a dense GEMM (checked); the first is the workload's.</summary>
    public IReadOnlyList<GgmlType> Types { get; }

    public string Id { get; }

    public string Description =>
        $"prefill GEMMs of {string.Join(", ", Types)}{(Class == Int8GemmClass.Block32 ? " (and Q4_0 experts)" : "")} weights: int8 (dot4add over activations quantized to int8) or fp32 (dequantized weights)";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Int8, Fp32];

    public string Safe => Fp32;

    public IReadOnlyList<string> ShaderFiles { get; } = ["gemm.hlsl", "gemm_q8.hlsl", "quant_q8_1.hlsl", "gemm_reduce.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.25;

    public string? Gate(DeviceCaps caps, string candidate) =>
        candidate == Int8 && caps.ShaderModel < ShaderModel.Model6_4
            ? $"int8 dot products (dot4add_i8packed) need shader model 6.4; the device runs {DeviceCaps.ShaderModelText(caps.ShaderModel)}"
            : null;

    /// <summary>What the engine did before the selector: int8 wherever shader model 6.4 compiles.</summary>
    public string Default(DeviceCaps caps) => Gate(caps, Int8) is null ? Int8 : Fp32;

    /// <summary>The default on every class: the RX 6800 runs int8 at 14-22 TOPS against 10-12 TFLOPS fp32, and llama.cpp
    /// treats the packed dot as accelerated on every AMD, NVIDIA (Turing onwards) and Intel Xe part it knows.</summary>
    public string Prior(DeviceCaps caps) => Default(caps);

    /// <summary>The compute units of the device of <paramref name="caps"/>, looked up as <see cref="GpuDevice.Defaults"/>
    /// does (name, vendor:device id, lane counts).</summary>
    internal static int ComputeUnits(DeviceCaps caps) => AdapterDefaults.ComputeUnitsOf(caps.AdapterName,
        string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{caps.VendorId:x4}:{caps.DeviceId:x4}"), caps).Units;

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        bool int8 = candidate == Int8;
        int units = ComputeUnits(caps);
        IEnumerable<KernelSpec> specs = Types.SelectMany(t =>
            GpuKernels.GemmKernelSpecs(t, CheckRows, CheckOut, CheckIn, units, ScratchBytes, int8));
        foreach ((int nIn, int nOut, _) in Layer.Distinct())
        {
            specs = specs.Concat(GpuKernels.GemmKernelSpecs(Types[0], Tokens, nOut, nIn, units, ScratchBytes, int8));
        }
        return specs.Distinct();
    }

    /// <summary>The class's GEMMs on int8 for <see cref="Int8"/>, fp32 for <see cref="Fp32"/>; the other classes keep
    /// theirs.</summary>
    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) => candidate switch
    {
        Int8 => paths with { Int8Classes = paths.Int8Classes | Class },
        Fp32 => paths with { Int8Classes = paths.Int8Classes & ~Class },
        _ => throw new ArgumentException($"{Id} has no candidate '{candidate}'"),
    };

    /// <summary>Kernels set to the candidate's path for this class (the other classes keep the int8 default, which no
    /// workload here touches).</summary>
    private GpuKernels KernelsFor(CalibrationContext context, string candidate, GpuBuffer scratch, GpuBuffer quant) =>
        new(context.Device, context.PathsFor(this, candidate))
        {
            GemmScratch = scratch,
            QuantScratch = quant,
        };

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        using GpuBuffer scratch = d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-gemm-scratch");
        using GpuBuffer quant = d.CreateBuffer(GpuKernels.QuantizedActivationBytes(CheckRows, CheckIn), GpuBufferKind.Device,
            "calib-gemm-q8");
        GpuKernels k = KernelsFor(context, candidate, scratch, quant);
        var result = new CheckResult(true, 0, null);
        var rng = new Random(41 + (int)Class);
        try
        {
            foreach (GgmlType type in Types)
            {
                byte[] w = Weights(type, CheckIn, CheckOut, rng);
                float[] x = GridActivations(CheckRows * CheckIn, GpuKernels.ActivationBlock(type), rng);
                using GpuBuffer wb = Buffer<byte>(d, w, "calib-gemm-w");
                using GpuBuffer xb = Buffer<float>(d, x, "calib-gemm-x");
                using GpuBuffer yb = d.CreateBuffer((ulong)CheckRows * CheckOut * 4 + 64, GpuBufferKind.Device, "calib-gemm-y");
                k.Gemm(type, wb, CheckIn, CheckOut, xb, CheckRows, yb);
                float[] y = Read(d, yb, CheckRows * CheckOut);
                result = result.And(CheckResult.Within(RelError(y, Product(type, w, x, CheckRows, CheckIn, CheckOut)), 2e-5,
                    $"{type} GEMM"));
            }
        }
        finally
        {
            d.Flush("calibration");
        }
        return result;
    }

    /// <summary>The timed workload (the same for both candidates, built once per selector:
    /// <see cref="CalibrationContext.Shared"/>): split-K and int8 scratch, the layer's weights, its inputs, the output.</summary>
    private Kept<(GpuBuffer Scratch, GpuBuffer Quant, GpuBuffer[] W, GpuBuffer[] X, GpuBuffer Y)> MakeWorkload(GpuDevice d) =>
        CalibrationBuffers.Keep(owned =>
        {
            var rng = new Random(43);
            GpuBuffer scratch = owned.Add(d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-gemm-scratch"));
            GpuBuffer quant = owned.Add(d.CreateBuffer(GpuKernels.QuantizedActivationBytes(Tokens, 12288),
                GpuBufferKind.Device, "calib-gemm-q8"));
            GpuBuffer[] w = Layer.Select(s => owned.Add(PatternWeights(d, Types[0], s.NIn, s.NOut, rng))).ToArray();
            GpuBuffer[] x = Enumerable.Range(0, Inputs).Select(i =>
            {
                int nIn = Layer.First(s => s.Input == i).NIn;
                return owned.Add(Buffer<float>(d, Floats(Tokens * nIn, rng), "calib-gemm-x"));
            }).ToArray();
            GpuBuffer y = owned.Add(d.CreateBuffer((ulong)Tokens * 12288 * 4, GpuBufferKind.Device, "calib-gemm-y"));
            return (scratch, quant, w, x, y);
        });

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GgmlType type = Types[0];
        try
        {
            (GpuBuffer scratch, GpuBuffer quant, GpuBuffer[] w, GpuBuffer[] x, GpuBuffer y) =
                context.Shared(Id, () => MakeWorkload(d)).Value;
            GpuKernels k = KernelsFor(context, candidate, scratch, quant);
            // One unit and one submission per input (q/k/v, o, gate/up, down): GEMMs over one input keep sharing its
            // quantized copy, and no submission holds the whole layer (about 99 GFLOP, seconds on a slow integrated
            // GPU, near Windows' 2 s TDR).
            double flops = Layer.Sum(s => 2.0 * s.NIn * s.NOut * Tokens);
            double firstShare = Layer.Where(s => s.Input == 0).Sum(s => 2.0 * s.NIn * s.NOut * Tokens) / flops;
            return AdaptiveTiming.SecondsPerPass((first, count) =>
            {
                double seconds = 0;
                for (int input = first; input < first + count; input++)
                {
                    seconds += AdaptiveTiming.GpuSeconds(d, $"calibration {Id}", () =>
                    {
                        for (int i = 0; i < Layer.Length; i++)
                        {
                            if (Layer[i].Input == input)
                            {
                                k.Gemm(type, w[i], Layer[i].NIn, Layer[i].NOut, x[input], Tokens, y);
                            }
                        }
                    });
                }
                return seconds;
            }, Inputs, firstShare, 5, AdaptiveTiming.Statistic.Median);
        }
        finally
        {
            d.Flush("calibration");
        }
    }

    /// <summary>FLOPs of the workload (<see cref="Measure"/>'s seconds over this is its rate).</summary>
    public static double WorkloadFlops => Layer.Sum(s => 2.0 * s.NIn * s.NOut * Tokens);

    // ------------------------------------------------------------------ data

    /// <summary>Byte offsets of the fp16 scales a random block must have valid (finite, small) in each type.</summary>
    private static int[] ScaleOffsets(GgmlType type) => type switch
    {
        GgmlType.Q4_K or GgmlType.Q5_K => [0, 2],
        GgmlType.Q6_K => [208],
        GgmlType.Q8_0 or GgmlType.Q4_0 or GgmlType.IQ4_NL => [0],
        _ => throw new ArgumentException($"{type} is not an int8 GEMM type"),
    };

    /// <summary>Random blocks of <paramref name="type"/> with valid scales.</summary>
    internal static byte[] Weights(GgmlType type, int nIn, int nOut, Random rng)
    {
        var data = new byte[GgmlTypeInfo.RowSize(type, nIn) * nOut];
        rng.NextBytes(data);
        FixScales(type, data, rng);
        return data;
    }

    private static void FixScales(GgmlType type, Span<byte> data, Random rng)
    {
        int ts = GgmlTypeInfo.TypeSize(type);
        int[] offsets = ScaleOffsets(type);
        for (int b = 0; b + ts <= data.Length; b += ts)
        {
            foreach (int o in offsets)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(data.Slice(b + o),
                    BitConverter.HalfToUInt16Bits((Half)(0.001 + rng.NextDouble() * 0.01)));
            }
        }
    }

    /// <summary>Weights for timing in a device buffer: 8 MiB of random blocks repeated (the values do not matter, only
    /// that they are finite), so a 200 MB layer costs its upload and no 200 MB array.</summary>
    private static GpuBuffer PatternWeights(GpuDevice d, GgmlType type, int nIn, int nOut, Random rng)
    {
        long bytes = GgmlTypeInfo.RowSize(type, nIn) * nOut;
        int ts = GgmlTypeInfo.TypeSize(type);
        var pattern = new byte[Math.Min(bytes, (8L << 20) / ts * ts)];
        rng.NextBytes(pattern.AsSpan(0, Math.Min(pattern.Length, ts * 4096)));
        FixScales(type, pattern.AsSpan(0, Math.Min(pattern.Length, ts * 4096)), rng);
        for (int filled = Math.Min(pattern.Length, ts * 4096); filled < pattern.Length; filled *= 2)
        {
            pattern.AsSpan(0, Math.Min(filled, pattern.Length - filled)).CopyTo(pattern.AsSpan(filled));
        }
        return Repeated(d, pattern, (ulong)bytes, "calib-gemm-w");
    }

    /// <summary>Activations that lie on the int8 grid of their blocks of <paramref name="block"/>: d q with |q| at
    /// most 127, 127 reached in each block, d an fp16 value, so the int8 quantization reproduces them exactly.</summary>
    internal static float[] GridActivations(int n, int block, Random rng)
    {
        var x = new float[n];
        for (int b = 0; b < n / block; b++)
        {
            float d = (float)(Half)(0.002 + rng.NextDouble() * 0.03);
            int peak = rng.Next(block);
            for (int i = 0; i < block; i++)
            {
                int q = i == peak ? (rng.Next(2) == 0 ? 127 : -127) : rng.Next(-127, 128);
                x[b * block + i] = q * d;
            }
        }
        return x;
    }

    /// <summary>X W^T in fp64 over the dequantized weights.</summary>
    private static double[] Product(GgmlType type, byte[] w, float[] x, int m, int nIn, int nOut)
    {
        long rowBytes = GgmlTypeInfo.RowSize(type, nIn);
        var y = new double[m * nOut];
        // One weight row per task.
        Parallel.For(0, nOut, () => new float[nIn], (r, _, wf) =>
        {
            unsafe
            {
                fixed (byte* pw = w)
                fixed (float* pf = wf)
                {
                    Quant.Dequant.Row(type, pw + r * rowBytes, pf, nIn);
                }
            }
            for (int t = 0; t < m; t++)
            {
                double s = 0;
                for (int i = 0; i < nIn; i++)
                {
                    s += (double)wf[i] * x[t * nIn + i];
                }
                y[t * nOut + r] = s;
            }
            return wf;
        }, _ => { });
        return y;
    }
}
