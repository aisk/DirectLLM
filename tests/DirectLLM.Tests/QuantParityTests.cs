using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Teacher-forced parity with llama.cpp of the low-bit quant mixes of Qwen3-0.6B
/// (<see cref="TestModels.Qwen3_06BQuants"/>): the CPU path quantizes activations like llama.cpp, the GPU path keeps
/// them in fp32. Fewer bits make a model more sensitive to rounding: llama.cpp against itself with flash attention on
/// vs off spreads by a mean KL of 0.015 (Q4_K_M), 0.0125 (Q3_K_M), 0.018 (IQ4_XS) and 0.13 (IQ2_XXS, top-1 81%), so
/// the bounds scale with the bit width (<see cref="Bounds"/>).</summary>
[Trait("Category", "Model")]
public class QuantParityTests(ITestOutputHelper output)
{
    public static TheoryData<string> Quants => new(TestModels.Qwen3_06BQuants);

    /// <summary>About 1.5x llama.cpp's flash-attention on/off spread at the bit width.</summary>
    internal static ParityBounds Bounds(string quant) => quant switch
    {
        "Q4_1" or "Q5_1" or "IQ4_NL" => new(MinTop1: 0.95, MaxMeanKl: 5e-3, MaxMedianKl: 1e-3),
        "Q2_K" or "Q3_K_M" or "IQ4_XS" => new(MinTop1: 0.94, MaxMeanKl: 2.5e-2, MaxMedianKl: 8e-3),
        "IQ3_XXS" or "IQ3_M" or "IQ2_M" => new(MinTop1: 0.9, MaxMeanKl: 5e-2, MaxMedianKl: 2e-2),
        _ => new(MinTop1: 0.78, MaxMeanKl: 0.25, MaxMedianKl: 0.15),
    };

    [SkippableTheory]
    [MemberData(nameof(Quants))]
    public void Cpu_TeacherForcedLogits(string quant)
    {
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_06BQuant(quant), 256, 2);
        Bounds(quant).Check(r);
    }
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuQuantParityTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableTheory]
    [MemberData(nameof(QuantParityTests.Quants), MemberType = typeof(QuantParityTests))]
    public void TeacherForcedLogits(string quant)
    {
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_06BQuant(quant), 256, 2, ComputeDevice.Gpu);
        QuantParityTests.Bounds(quant).Check(r);
    }

    /// <summary>MXFP4 routed experts (<see cref="TestModels.Qwen4WideMxfp4"/>) through the GPU expert kernels and the
    /// CPU expert path, within the Q8_0 model's bound (<see cref="Qwen4GpuTests"/>).</summary>
    [SkippableTheory]
    [InlineData(ComputeDevice.Gpu)]
    [InlineData(ComputeDevice.Cpu)]
    public void Mxfp4Experts_TeacherForcedLogits(ComputeDevice backend)
    {
        if (backend == ComputeDevice.Gpu)
        {
            gpu.Require();
        }
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4WideMxfp4, 256, 2, backend);
        new ParityBounds(MinTop1: 0.9, MaxMeanKl: 1e-3).Check(r);
    }
}

/// <summary>The DirectML GEMM paths forced (<c>kernel=dml-gemm:dml</c>, <c>kernel=dml-gemm-q4:dml</c>) on an F16 and a
/// Q4_0 quantization of Qwen3-0.6B (llama-quantize from the Q8_0 file, <c>--allow-requantize</c>), against llama.cpp on
/// the same files: DirectML reads the F16 weights in place and the Q4_0 ones planar, so a device without matrix units
/// can still check what a GPU with them would run. Bounds: the Q8_0 model's for F16, the 4-bit ones for Q4_0.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class DmlGemmParityTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData("F16", Runtime.Selection.DmlGemmSelector.DenseId)]
    [InlineData("Q4_0", Runtime.Selection.DmlGemmSelector.Q4Id)]
    public void ForcedDirectMLGemm_TeacherForcedLogits(string quant, string selector)
    {
        gpu.Require();
        var lines = new List<string>();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_06BQuant(quant), 256, 2, ComputeDevice.Gpu,
            configure: o => o with
            {
                Log = line =>
                {
                    output.WriteLine(line);
                    lines.Add(line);
                },
                Tuning = o.Tuning with
                {
                    Kernels = [new Runtime.Selection.KernelForce(selector, Runtime.Selection.DmlGemmSelector.Dml)],
                },
            });
        Assert.Contains(lines, l => l.Contains($"{selector} dml (forced)", StringComparison.Ordinal));
        Assert.DoesNotContain(lines, l => l.Contains("DirectML GEMM failed", StringComparison.Ordinal));
        (quant == "F16" ? new ParityBounds(MinTop1: 0.98, MaxMeanKl: 5e-3, MaxMedianKl: 1e-3) : QuantParityTests.Bounds("Q4_1")).Check(r);
    }
}
