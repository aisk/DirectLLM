using System.Text.RegularExpressions;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The quant-type dispatch lists agree (docs/adding-a-quant-type.md, "Where a type is decided"): each
/// type's support is decided
/// in several places (<see cref="Dequant.IsSupported"/>, <see cref="VecDot.HasDirect"/>,
/// <see cref="ActivationQuant.VecDotType"/>, <see cref="GpuKernels.SupportsMatMul"/>,
/// <see cref="GpuKernels.SupportsExperts"/>, <see cref="GpuWeight.StoredType"/> and the WTYPE lists of the HLSL), and
/// a type added to some of them only throws or falls back at run time. Then every type the CPU dequantizes, in the
/// generated <see cref="SyntheticModels.Qwen3QuantMix"/>, is multiplied by the CPU dot product and the GPU kernel the
/// engine uploads it for, against its dequantized values.</summary>
public unsafe class QuantConsistencyTests(ITestOutputHelper output)
{
    private static readonly GgmlType[] Types = Enum.GetValues<GgmlType>();

    private static bool IsFloat(GgmlType t) => t is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16;

    [Fact]
    public void PredicatesAgree()
    {
        foreach (GgmlType t in Types)
        {
            bool cpu = Dequant.IsSupported(t);
            Assert.True(cpu == VecDot.HasDirect(t), $"{t}: Dequant.IsSupported {cpu}, VecDot.HasDirect {VecDot.HasDirect(t)}");
            if (cpu)
            {
                Assert.True(GgmlTypeInfo.IsKnown(t), $"{t}: no block geometry");
                Assert.True(IsFloat(t) || ActivationQuant.VecDotType(t) is GgmlType.Q8_0 or GgmlType.Q8_K,
                    $"{t}: quantized weights with fp32 activations");
                // Every type the CPU runs has a GPU matmul, directly or as the type it is widened to.
                Assert.True(GpuKernels.SupportsMatMul(GpuWeight.StoredType(t)), $"{t}: no GPU matmul for {GpuWeight.StoredType(t)}");
                Assert.True(Dequant.IsSupported(GpuWeight.StoredType(t)), $"{t}: stored as {GpuWeight.StoredType(t)}");
            }
            if (GpuKernels.SupportsMatMul(t) || GpuKernels.SupportsExperts(t))
            {
                Assert.True(cpu, $"{t}: a GPU kernel but no CPU dequantization (the CPU fallback and the tests need it)");
                Assert.Equal(GgmlTypeInfo.BlockSize(t) == GgmlTypeInfo.QK_K ? 256 : 32, GpuKernels.RowGranularity(t));
            }
        }
    }

    /// <summary>The ggml type ids of the WTYPE guards in the shaders: the types gemm.hlsl and gemm_expert.hlsl accept
    /// are the ones <see cref="GpuKernels.SupportsMatMul"/> and <see cref="GpuKernels.SupportsExperts"/> send them,
    /// and mv_wtype.hlsl has row code for exactly the matmul types without a matvec file of their own.</summary>
    [Fact]
    public void ShaderTypeListsMatchPredicates()
    {
        int[] Ids(Func<GgmlType, bool> p) => Types.Where(p).Select(t => (int)t).Order().ToArray();

        Assert.Equal(Ids(GpuKernels.SupportsMatMul), Guard("gemm.hlsl"));
        Assert.Equal(Ids(GpuKernels.SupportsExperts), Guard("gemm_expert.hlsl"));
        int[] lowBit = Ids(t => GpuKernels.SupportsMatMul(t) && Shader($"matvec_{t.ToString().ToLowerInvariant()}.hlsl") is null);
        output.WriteLine($"generic matvec types: {string.Join(", ", lowBit.Select(i => (GgmlType)i))}");
        int[] rows = Regex.Matches(Shader("mv_wtype.hlsl")!, @"WTYPE == (\d+)").Select(m => int.Parse(m.Groups[1].Value))
            .Distinct().Order().ToArray();
        Assert.Equal(lowBit, rows);
    }

    private static string? Shader(string name)
    {
        using Stream? s = typeof(GgufFile).Assembly.GetManifestResourceStream("DirectLLM.Shaders." + name);
        return s is null ? null : new StreamReader(s).ReadToEnd();
    }

    /// <summary>The ids of the <c>#if WTYPE != a &amp;&amp; ...</c> before the shader's <c>#error unsupported WTYPE</c>.</summary>
    private static int[] Guard(string shader)
    {
        string text = Shader(shader) ?? throw new FileNotFoundException(shader);
        Match m = Regex.Match(text, @"#if (WTYPE != \d+(?:\s*\\?\s*&&\s*WTYPE != \d+)*)\s*#error unsupported WTYPE");
        Assert.True(m.Success, $"{shader}: no WTYPE guard");
        return Regex.Matches(m.Groups[1].Value, @"\d+").Select(x => int.Parse(x.Value)).Order().ToArray();
    }

    /// <summary>The 2-D matrices of the quant mix: one per type.</summary>
    internal static IEnumerable<GgufTensor> Matrices(GgufFile f) =>
        f.Tensors.Where(t => t.Name.StartsWith("blk.", StringComparison.Ordinal) && t.Dims.Length == 2)
            .GroupBy(t => t.Type).Select(g => g.First());

    /// <summary>W x in double from the dequantized rows (<paramref name="rows"/> of them).</summary>
    internal static double[] Reference(GgufFile f, GgufTensor t, float[] x, int rows)
    {
        int n = checked((int)t.Ne(0));
        long rowBytes = GgmlTypeInfo.RowSize(t.Type, n);
        var w = new float[(long)rows * n];
        fixed (float* pw = w)
        {
            for (int r = 0; r < rows; r++)
            {
                Dequant.Row(t.Type, f.TensorData(t) + r * rowBytes, pw + (long)r * n, n);
            }
        }
        return Fp64Reference.MatMul(x, w, 1, n, rows);
    }

    /// <summary>The CPU dot product (activations quantized as the engine does) of every type against the dequantized
    /// weights: within the activation quantization's error.</summary>
    [Fact]
    public void CpuDotMatchesDequantOnEveryType()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3QuantMix);
        var seen = new HashSet<GgmlType>();
        foreach (GgufTensor t in Matrices(f))
        {
            seen.Add(t.Type);
            int n = checked((int)t.Ne(0)), rows = Math.Min(64, checked((int)t.Ne(1)));
            float[] x = QuantRandom.Floats(n, new Random(3));
            double[] expected = Reference(f, t, x, rows);
            GgmlType vdt = ActivationQuant.VecDotType(t.Type);
            var a = new byte[ActivationQuant.RowBytes(vdt, n)];
            var y = new float[rows];
            long rowBytes = GgmlTypeInfo.RowSize(t.Type, n);
            fixed (float* px = x)
            fixed (byte* pa = a)
            {
                ActivationQuant.QuantizeRow(vdt, px, pa, n);
                for (int r = 0; r < rows; r++)
                {
                    y[r] = VecDot.Dot(t.Type, f.TensorData(t) + r * rowBytes, pa, n);
                }
            }
            double err = ErrorMetrics.L2Rel(y, expected.Select(v => (float)v).ToArray());
            output.WriteLine($"{t.Name} {t.Type} (x as {vdt}): rms rel err {err:E2}");
            Assert.True(err < (IsFloat(t.Type) ? 1e-5 : 2e-2), $"{t.Type}: rms rel err {err}");
        }
        Assert.Equal(SyntheticModels.QuantMixTypes.Order(), seen.Order());
    }
}

/// <summary>Every type as the engine uploads it (<see cref="GpuWeight.Upload"/>, which widens Q4_0 to Q8_0) and
/// multiplies it on the GPU (matvec and a GEMM batch), against the CPU's dequantization of the file's bytes.</summary>
public abstract unsafe class QuantConsistencyChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    [SkippableFact]
    public void GpuMatMulMatchesDequantOnEveryType()
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3QuantMix);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var backend = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        var kernels = new GpuKernels(device);
        const int m = 3;
        foreach (GgufTensor t in QuantConsistencyTests.Matrices(f))
        {
            int n = checked((int)t.Ne(0)), rows = checked((int)t.Ne(1));
            GpuWeight w = GpuWeight.Upload(backend, f, t.Name, n, rows);
            Assert.Equal(GpuWeight.StoredType(t.Type), w.Type);
            float[] x = QuantRandom.Floats(m * n, new Random(5));
            var expected = new float[m * rows];
            for (int i = 0; i < m; i++)
            {
                double[] e = QuantConsistencyTests.Reference(f, t, x[(i * n)..((i + 1) * n)], rows);
                for (int r = 0; r < rows; r++)
                {
                    expected[i * rows + r] = (float)e[r];
                }
            }
            using GpuBuffer xb = device.CreateBuffer((ulong)x.Length * 4 + 16, GpuBufferKind.Device, "x");
            using GpuBuffer yb = device.CreateBuffer((ulong)expected.Length * 4 + 16, GpuBufferKind.Device, "y");
            device.Upload(xb, x.AsSpan());
            kernels.MatVec(w.Type, w.Range, n, rows, xb, yb);
            device.Flush();
            double mv = ErrorMetrics.MaxRel(device.Readback<float>(yb, rows), expected.AsSpan(0, rows));
            kernels.Gemm(w.Type, w.Range, n, rows, xb, m, yb);
            device.Flush();
            double gemm = ErrorMetrics.MaxRel(device.Readback<float>(yb, m * rows), expected);
            output.WriteLine($"{t.Name} {t.Type} as {w.Type}: matvec rel err {mv:E2}, gemm {gemm:E2}");
            Assert.True(mv < 1e-5 && gemm < 1e-5, $"{t.Type}: matvec {mv}, gemm {gemm}");
        }
    }
}

/// <summary><see cref="QuantConsistencyChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class QuantConsistencyGpuTests(GpuFixture fixture, ITestOutputHelper output) : QuantConsistencyChecks(fixture, output);

/// <summary><see cref="QuantConsistencyChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class QuantConsistencyWarpTests(WarpFixture fixture, ITestOutputHelper output) : QuantConsistencyChecks(fixture, output);
