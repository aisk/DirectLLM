using DirectLLM.Gguf;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>BF16 weights against the same values in F32: BF16 widens to fp32 exactly, so a model in BF16 gives the
/// logits of its F32 twin up to the order of the sums (the BF16 and F32 kernels accumulate differently).</summary>
public class Bf16Tests(ITestOutputHelper output)
{
    internal static readonly int[] Prompt = [10, 200, 33, 77, 5, 150, 90, 250, 1, 64, 128, 17, 3, 99, 180, 42];

    internal static float[] Logits(string path, ComputeDevice device) => Logits(path, device, out _);

    /// <summary>The logits of <see cref="Prompt"/>: its first 12 tokens as one batch (the GEMMs), the rest one at a
    /// time (the matvecs).</summary>
    internal static float[] Logits(string path, ComputeDevice device, out int vocab)
    {
        using Engine engine = Engine.Load(path, new EngineOptions { Context = 256, Device = device, Log = _ => { } });
        Assert.Equal(device, engine.Backend);
        vocab = engine.Config.VocabSize;
        using Session s = engine.CreateSession();
        var logits = new List<float>(s.EvalAll(Prompt[..12]));
        foreach (int t in Prompt[12..])
        {
            logits.AddRange(s.EvalAll([t]));
        }
        return [.. logits];
    }

    /// <summary>The synthetic dense model has BF16 matrices, embedding (the tied head) and norms.</summary>
    [Fact]
    public void SyntheticModelHasBf16Everywhere()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Bf16);
        Assert.All(f.Tensors, t => Assert.Equal(GgmlType.BF16, t.Type));
        using GgufFile g = GgufFile.Open(SyntheticModels.Qwen3Bf16AsF32);
        Assert.All(g.Tensors, t => Assert.Equal(GgmlType.F32, t.Type));
    }

    [Fact]
    public void CpuMatchesTheF32Twin()
    {
        float[] bf16 = Logits(SyntheticModels.Qwen3Bf16, ComputeDevice.Cpu);
        float[] f32 = Logits(SyntheticModels.Qwen3Bf16AsF32, ComputeDevice.Cpu);
        double err = QuantRandom.RmsRelError(bf16, f32);
        output.WriteLine($"cpu: rms rel err {err:E2}, max |d| {LogitsDiff.MaxAbsDiff(bf16, f32):E2}");
        Assert.True(err < 1e-5, $"rms rel err {err}");
    }
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
public class Bf16GpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    [SkippableFact]
    public void GpuMatchesTheF32TwinAndTheCpu()
    {
        fixture.Require();
        float[] bf16 = Bf16Tests.Logits(SyntheticModels.Qwen3Bf16, ComputeDevice.Gpu);
        float[] f32 = Bf16Tests.Logits(SyntheticModels.Qwen3Bf16AsF32, ComputeDevice.Gpu);
        float[] cpu = Bf16Tests.Logits(SyntheticModels.Qwen3Bf16, ComputeDevice.Cpu);
        double twin = QuantRandom.RmsRelError(bf16, f32), host = QuantRandom.RmsRelError(bf16, cpu);
        output.WriteLine($"gpu: rms rel err {twin:E2} against the F32 twin, {host:E2} against the CPU");
        Assert.True(twin < 1e-5, $"twin: rms rel err {twin}");
        // As the F32 twin's own GPU-CPU gap (1.5e-5: fp32 sums in another order); wiring mistakes give O(1).
        Assert.True(host < 1e-4, $"cpu: rms rel err {host}");
    }

    /// <summary>The GPU-sized tiny Qwen4 with every tensor the engine reads as floats in BF16 (the matrices but the
    /// routed experts, the token embedding, the norms, the conv taps of the n-gram embedding and the DeltaNet)
    /// against the same values in F32, on the GPU and the CPU: covers the hyper-connection mixers, the QSA indexer,
    /// the PLE and the MTP head on BF16.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void Qwen4MatchesTheF32Twin()
    {
        fixture.Require();
        TestModels.Require(TestModels.Qwen4WideF32);
        (string bf16, string f32) = Qwen4Files.Value;
        float[] gpu = Bf16Tests.Logits(bf16, ComputeDevice.Gpu, out int vocab);
        float[] gpuTwin = Bf16Tests.Logits(f32, ComputeDevice.Gpu);
        float[] cpu = Bf16Tests.Logits(bf16, ComputeDevice.Cpu), cpuTwin = Bf16Tests.Logits(f32, ComputeDevice.Cpu);
        LogitsDiff g = new LogitsDiff(vocab).AddAll(gpu, gpuTwin), c = new LogitsDiff(vocab).AddAll(cpu, cpuTwin),
            x = new LogitsDiff(vocab).AddAll(gpu, cpu);
        output.WriteLine($"gpu vs twin: {g}; cpu vs twin: {c}; gpu vs cpu: {x}");
        Assert.True(g.MeanKl < 1e-7 && g.Top1 == 1, $"gpu {g}");
        Assert.True(c.MeanKl < 1e-7 && c.Top1 == 1, $"cpu {c}");
        Assert.True(x.MeanKl < 1e-7 && x.Top1 >= 0.99, $"gpu vs cpu {x}");
    }

    private static readonly Lazy<(string Bf16, string F32)> Qwen4Files = new(() =>
    {
        using GgufFile f = GgufFile.Open(TestModels.Qwen4WideF32);
        GgufBuilder bf16 = GgufBuilder.From(f).Retype(GgmlType.BF16,
            (name, _) => !name.Contains("_exps.", StringComparison.Ordinal) && name != "per_layer_token_embd.weight");
        string a = Path.Combine(SyntheticModels.Directory, "qwen4-wide-bf16.gguf");
        string b = Path.Combine(SyntheticModels.Directory, "qwen4-wide-bf16-as-f32.gguf");
        bf16.Write(a);
        bf16.Retype(GgmlType.F32, (_, t) => t == GgmlType.BF16).Write(b);
        return (a, b);
    });
}
