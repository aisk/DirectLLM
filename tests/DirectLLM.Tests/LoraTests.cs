using System.Collections.Concurrent;
using DirectLLM.Adapters;
using DirectLLM.Gguf;
using DirectLLM.Runtime;
using DirectLLM.Gpu;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>One model and adapter of the LoRA tests: the model with its targets made F32 or Q8_0
/// (<see cref="SyntheticLora.Prepare"/>), a random adapter on those targets, and the model with the adapter merged into
/// its weights (the reference).</summary>
internal sealed record LoraCase(string Model, string Adapter, string Merged, float Scale)
{
    private static readonly ConcurrentDictionary<string, Lazy<LoraCase>> s_cases = new();

    /// <summary>The targets of each case: dense matrices (stacked q/k/v and gate/up included), routed experts (gate, up
    /// and down), shared experts, the token embedding and the output head.</summary>
    public static readonly Dictionary<string, string[]> Targets = new()
    {
        ["qwen3"] =
        [
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight",
            "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight", "blk.1.ffn_down.weight",
        ],
        ["qwen35moe"] =
        [
            "token_embd.weight", "output.weight", "blk.0.attn_qkv.weight", "blk.0.ssm_out.weight",
            "blk.3.attn_output.weight", "blk.0.ffn_down_exps.weight", "blk.1.ffn_gate_exps.weight",
            "blk.1.ffn_up_exps.weight", "blk.2.ffn_gate_exps.weight", "blk.2.ffn_down_exps.weight",
            "blk.3.ffn_up_exps.weight", "blk.1.ffn_down_shexp.weight", "blk.2.ffn_gate_shexp.weight",
        ],
        // The tensors of the Qwen4-35B-A3B adapters, and the routed experts' gate and up.
        ["qwen4"] =
        [
            "token_embd.weight", "output.weight", "blk.0.ssm_out.weight", "blk.1.ple_value.weight",
            "blk.3.attn_output.weight", "blk.1.ffn_down_exps.weight", "blk.3.ffn_down_exps.weight",
            "blk.3.ffn_gate_exps.weight", "blk.3.ffn_up_exps.weight", "blk.1.ffn_down_shexp.weight",
            "blk.0.attn_qkv_gate.weight",
        ],
    };

    /// <summary>The model of case <paramref name="name"/> (Qwen4's with F32 matrices: the case makes them F32).</summary>
    public static string ModelPath(string name) => name switch
    {
        "qwen3" => SyntheticModels.Qwen3,
        "qwen35moe" => SyntheticModels.Qwen35Moe,
        "qwen4" => TestModels.Require(TestModels.Qwen4WideF32),
        _ => throw new ArgumentException(name),
    };

    /// <summary>The case of model <paramref name="name"/> (written once per test process): every matrix F32, and with
    /// <paramref name="lattice"/> the routed experts Q8_0 on the lattice (see <see cref="SyntheticLora"/>), which the
    /// GPU runs; the merge is exact either way. Effective scale 1.5 · 8 / 4 = 3, or 1 · 8 / 4 = 2 on the lattice.</summary>
    public static LoraCase Get(string name, bool lattice) => s_cases.GetOrAdd($"{name}-{(lattice ? "q8" : "f32")}",
        key => new Lazy<LoraCase>(() =>
        {
            string model = SyntheticLora.Prepare(ModelPath(name), Targets[name], $"lora-base-{key}.gguf", lattice);
            float scale = lattice ? 1f : 1.5f;
            string adapter = SyntheticLora.Write(model, $"lora-{key}.gguf", Targets[name], rank: 4, alpha: 8, scale, seed: 11);
            string merged = SyntheticLora.Merge(model, adapter, scale, $"lora-merged-{key}.gguf");
            return new LoraCase(model, adapter, merged, scale);
        })).Value;
}

/// <summary>LoRA adapters (llama.cpp's GGUF format) at run time: the logits match the model with the adapter merged
/// into its weights, on dense, routed-expert and embedding targets; scale 0 is the model without the adapter; adapters
/// for another model are rejected with a typed error.</summary>
public class LoraTests(ITestOutputHelper output)
{
    internal static readonly int[] Prompt = [10, 200, 33, 77, 5, 150, 90, 250, 1, 64, 128, 17, 3, 99, 180, 42];
    private static readonly int[] Decode = [7, 140, 61];

    public static TheoryData<string> Cases => ["qwen3", "qwen35moe", "qwen4"];

    /// <summary>Prompt logits (one prefill) then the logits of three decode steps.</summary>
    internal static float[] Logits(string model, EngineOptions options)
    {
        using Engine engine = Engine.Load(model, options with
        {
            Context = 256,
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.Off },
            Log = _ => { },
        });
        using Session s = engine.CreateSession();
        var all = new List<float>(s.EvalAll(Prompt));
        foreach (int t in Decode)
        {
            all.AddRange(s.Eval([t]));
        }
        return [.. all];
    }

    /// <summary>The runtime adapter against the merged weights: the logits' rms relative error, and how far the adapter
    /// moves them (the model without it against the merged model).</summary>
    internal static (double Effect, double Error) AgainstMerged(ITestOutputHelper output, string name, string label,
        EngineOptions options, bool lattice)
    {
        LoraCase c = LoraCase.Get(name, lattice);
        float[] baseline = Logits(c.Model, options);
        float[] merged = Logits(c.Merged, options);
        float[] runtime = Logits(c.Model, options with { Adapters = [new LoraSpec(c.Adapter, c.Scale)] });
        // Prefill and decode run different paths: each must match, so the worse of the two counts.
        int split = merged.Length / (Prompt.Length + Decode.Length) * Prompt.Length;
        double Rms(float[] a, float[] b, bool decode) => decode
            ? QuantRandom.RmsRelError(a.AsSpan(split), b.AsSpan(split))
            : QuantRandom.RmsRelError(a.AsSpan(0, split), b.AsSpan(0, split));
        double effect = Math.Min(Rms(baseline, merged, false), Rms(baseline, merged, true));
        double err = Math.Max(Rms(runtime, merged, false), Rms(runtime, merged, true));
        output.WriteLine($"{label}: the adapter moves the logits by {effect:E2} (rms rel, the smaller of prefill and " +
                         $"decode); runtime vs merged {err:E2} (the larger)");
        Assert.True(effect > 0.05, $"{label}: the adapter barely changes the logits ({effect})");
        return (effect, err);
    }

    /// <summary>F32 cases match to rounding; lattice cases to the quantization of the experts' inputs, which the
    /// merged weights apply to the adapter's part of the product (see <see cref="SyntheticLora"/>).</summary>
    internal static void CheckAgainstMerged(ITestOutputHelper output, string name, string label, EngineOptions options,
        bool lattice)
    {
        (double effect, double err) = AgainstMerged(output, name, label, options, lattice);
        Assert.True(err < (lattice ? LatticeBound * effect : 1e-4),
            $"{label}: runtime vs merged {err}, the adapter's effect {effect}");
    }

    /// <summary>Relative to the adapter's effect. Measured 0.010 to 0.017.</summary>
    internal const double LatticeBound = 0.03;

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void CpuMatchesMergedWeights(string name) =>
        CheckAgainstMerged(output, name, name, new EngineOptions { Device = ComputeDevice.Cpu }, lattice: false);

    /// <summary>Q8_0 routed experts (the CPU quantizes their inputs).</summary>
    [SkippableTheory]
    [InlineData("qwen35moe")]
    [InlineData("qwen4")]
    public void CpuMatchesMergedQuantizedExperts(string name) =>
        CheckAgainstMerged(output, name, $"{name} q8", new EngineOptions { Device = ComputeDevice.Cpu }, lattice: true);

    /// <summary>F32 weights take no activation quantization on the CPU, so the runtime adapter and the merged weights
    /// agree to rounding.</summary>
    [SkippableFact]
    public void CpuMatchesMergedF32WeightsTightly()
    {
        string[] targets = LoraCase.Targets["qwen4"];
        string model = LoraCase.Get("qwen4", lattice: false).Model;
        string adapter = SyntheticLora.Write(model, "lora-qwen4-f32.gguf", targets, rank: 8, alpha: 0, userScale: 0.7f,
            seed: 12, type: Gguf.GgmlType.F16);
        string merged = SyntheticLora.Merge(model, adapter, 0.7f, "lora-merged-qwen4-f32.gguf");
        var options = new EngineOptions { Device = ComputeDevice.Cpu };
        float[] reference = Logits(merged, options);
        float[] runtime = Logits(model, options with { Adapters = [new LoraSpec(adapter, 0.7f)] });
        double err = QuantRandom.RmsRelError(runtime, reference);
        output.WriteLine($"F32 qwen4: runtime vs merged {err:E2}");
        Assert.True(err < 1e-4, $"runtime vs merged {err}");
    }

    [Fact]
    public void ScaleZeroIsTheModelWithoutTheAdapter()
    {
        LoraCase c = LoraCase.Get("qwen35moe", lattice: false);
        var options = new EngineOptions { Device = ComputeDevice.Cpu };
        Assert.Equal(Logits(c.Model, options), Logits(c.Model, options with { Adapters = [new LoraSpec(c.Adapter, 0)] }));
    }

    /// <summary>Two adapters add their terms: the same as merging one after the other.</summary>
    [Fact]
    public void TwoAdaptersAddUp()
    {
        LoraCase c = LoraCase.Get("qwen3", lattice: false);
        string second = SyntheticLora.Write(c.Model, "lora-qwen3-second.gguf",
            ["blk.0.attn_output.weight", "blk.1.ffn_down.weight", "blk.1.ffn_up.weight"], rank: 2, alpha: 0, userScale: -0.5f,
            seed: 13);
        string both = SyntheticLora.Merge(c.Merged, second, -0.5f, "lora-merged-qwen3-both.gguf");
        var options = new EngineOptions { Device = ComputeDevice.Cpu };
        float[] reference = Logits(both, options), first = Logits(c.Merged, options);
        float[] runtime = Logits(c.Model, options with { Adapters = [new LoraSpec(c.Adapter, c.Scale), new LoraSpec(second, -0.5f)] });
        double effect = QuantRandom.RmsRelError(first, reference), err = QuantRandom.RmsRelError(runtime, reference);
        output.WriteLine($"second adapter's effect {effect:E2}, runtime vs merged {err:E2}");
        Assert.True(err < 1e-4, $"runtime vs merged {err}, the second adapter's effect {effect}");
    }

    [Theory]
    [InlineData("a.gguf", false, "a.gguf", 1f)]
    [InlineData(@"D:\x\a.gguf", false, @"D:\x\a.gguf", 1f)]
    [InlineData(@"D:\x\a.gguf:1.8", true, @"D:\x\a.gguf", 1.8f)]
    [InlineData("a.gguf:-0.5", true, "a.gguf", -0.5f)]
    [InlineData(" a.gguf:0 ", true, "a.gguf", 0f)]
    public void ParsesSpecs(string text, bool scaled, string path, float scale)
    {
        LoraSpec s = LoraSpec.Parse(text, scaled);
        Assert.Equal(path, s.Path);
        Assert.Equal(scale, s.Scale);
    }

    [Theory]
    [InlineData("a.gguf")]
    [InlineData(@"D:\a.gguf")]
    [InlineData("a.gguf:x")]
    [InlineData("a.gguf:NaN")]
    [InlineData("")]
    public void RejectsBadScaledSpecs(string text) => Assert.Throws<ArgumentException>(() => LoraSpec.Parse(text, scaled: true));

    public static TheoryData<string, Enum> Rejections => new()
    {
        { "architecture", LoraAdapterError.Architecture },
        { "missing-target", LoraAdapterError.MissingTarget },
        { "shape", LoraAdapterError.Shape },
        { "half", LoraAdapterError.Tensor },
        { "suffix", LoraAdapterError.Tensor },
        { "model", LoraAdapterError.NotLora },
        { "alora", LoraAdapterError.NotLora },
        { "missing-file", LoraAdapterError.File },
    };

    [Theory]
    [MemberData(nameof(Rejections))]
    public void RejectsAdaptersOfAnotherModel(string kind, Enum reasonArg)
    {
        LoraAdapterError reason = (LoraAdapterError)reasonArg;
        string model = SyntheticModels.Qwen3;
        string[] one = ["blk.0.attn_q.weight"];
        string adapter = kind switch
        {
            "architecture" => SyntheticLora.Write(model, "lora-bad-arch.gguf", one, 4, 0, 1, 1, architecture: "llama"),
            "missing-target" => SyntheticLora.Write(model, "lora-bad-target.gguf", one, 4, 0, 1, 1,
                extra: b =>
                {
                    b.Raw("blk.9.attn_q.weight.lora_a", [256, 4], Gguf.GgmlType.F32, new byte[256 * 4 * 4]);
                    b.Raw("blk.9.attn_q.weight.lora_b", [4, 256], Gguf.GgmlType.F32, new byte[256 * 4 * 4]);
                }),
            "shape" => SyntheticLora.Write(model, "lora-bad-shape.gguf", [], 4, 0, 1, 1,
                extra: b =>
                {
                    b.Raw("blk.0.attn_q.weight.lora_a", [256, 4], Gguf.GgmlType.F32, new byte[256 * 4 * 4]);
                    b.Raw("blk.0.attn_q.weight.lora_b", [4, 300], Gguf.GgmlType.F32, new byte[300 * 4 * 4]);
                }),
            "half" => SyntheticLora.Write(model, "lora-bad-half.gguf", [], 4, 0, 1, 1,
                extra: b => b.Raw("blk.0.attn_q.weight.lora_a", [256, 4], Gguf.GgmlType.F32, new byte[256 * 4 * 4])),
            "suffix" => SyntheticLora.Write(model, "lora-bad-suffix.gguf", one, 4, 0, 1, 1,
                extra: b => b.Raw("blk.0.attn_q.weight.extra", [4], Gguf.GgmlType.F32, new byte[16])),
            "model" => SyntheticModels.Qwen2,
            "alora" => SyntheticLora.Write(model, "lora-bad-alora.gguf", one, 4, 0, 1, 1,
                extra: b => b.Add("adapter.alora.invocation_tokens", new[] { 1, 2 })),
            "missing-file" => Path.Combine(SyntheticModels.Directory, "no-such-adapter.gguf"),
            _ => throw new ArgumentException(kind),
        };
        var e = Assert.Throws<LoraAdapterException>(() => Engine.Load(model,
            new EngineOptions { Device = ComputeDevice.Cpu, Context = 64, Log = _ => { }, Adapters = [new LoraSpec(adapter)] }));
        output.WriteLine(e.Message);
        Assert.Equal(reason, e.Reason);
        Assert.Equal(adapter, e.AdapterPath);
        Assert.Contains(Path.GetFileName(adapter), e.Message);
    }

    /// <summary>The plan reserves the adapter's bytes.</summary>
    [Fact]
    public void ThePlanCountsTheAdapter()
    {
        LoraCase c = LoraCase.Get("qwen35moe", lattice: true);
        PlanReport without = Engine.Plan(c.Model, new EngineOptions { Context = 256 });
        PlanReport with = Engine.Plan(c.Model, new EngineOptions { Context = 256, Adapters = [new LoraSpec(c.Adapter, c.Scale)] });
        output.WriteLine(with.ToString());
        Assert.True(with.Inventory.LoraBytes > 0);
        if (with.Plan is { GpuLayers: > 0 } p)
        {
            Assert.True(p.LoraVramBytes > 0);
            Assert.Equal(without.Plan.TotalBytes + p.LoraVramBytes, p.TotalBytes);
        }
    }
}

/// <summary>The LoRA tests on the GPU: resident experts, a small slot cache (uploads, CPU misses), CPU experts, a
/// partial offload and the prefill stream.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class LoraGpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    public static TheoryData<string, string> Variants => new()
    {
        { "qwen3", "default" },
        { "qwen3", "partial" },
        { "qwen3", "stream" },
        { "qwen35moe", "default" },
        { "qwen35moe", "cache" },
        { "qwen35moe", "cpu-experts" },
        { "qwen35moe", "partial" },
        { "qwen4", "default" },
        { "qwen4", "cache" },
    };

    [SkippableTheory]
    [MemberData(nameof(Variants))]
    public void GpuMatchesMergedWeights(string name, string variant)
    {
        fixture.Require();
        TuningOptions tuning = variant switch
        {
            "default" => new TuningOptions(),
            "partial" => new TuningOptions { GpuLayers = 1 },
            "stream" => new TuningOptions { GpuLayers = 1, PrefillStream = PrefillStreamMode.On, PrefillStreamMinTokens = 2 },
            "cache" => new TuningOptions { ExpertMode = ExpertMode.Cache, MaxExpertSlots = 16 },
            "cpu-experts" => new TuningOptions { ExpertMode = ExpertMode.Cpu },
            _ => throw new ArgumentException(variant),
        };
        // The routed experts on the lattice: the GPU has no F32 expert kernels.
        LoraTests.CheckAgainstMerged(output, name, $"{name} {variant}",
            new EngineOptions { Device = ComputeDevice.Gpu, Tuning = tuning }, lattice: name != "qwen3");
    }

    [SkippableFact]
    public void ScaleZeroIsTheModelWithoutTheAdapter()
    {
        fixture.Require();
        LoraCase c = LoraCase.Get("qwen35moe", lattice: true);
        var options = new EngineOptions { Device = ComputeDevice.Gpu };
        Assert.Equal(LoraTests.Logits(c.Model, options),
            LoraTests.Logits(c.Model, options with { Adapters = [new LoraSpec(c.Adapter, 0)] }));
    }
}
