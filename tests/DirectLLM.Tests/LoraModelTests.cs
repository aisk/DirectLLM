using DirectLLM.Adapters;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The AtomicChat adapters of Qwen4-35B-A3B against llama.cpp with the same adapters (teacher-forced logits,
/// llama-perplexity's <c>--lora-scaled</c>): the Repair LoRA on the edited model, and the uncensoring LoRA at 1.8 on
/// the unedited base. Skipped when the files are not there (they are not test models).</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Huge")]
public class Qwen4LoraTests(GpuFixture gpu, ITestOutputHelper output)
{
    public static TheoryData<string, ComputeDevice> Cases => new()
    {
        { "repair", ComputeDevice.Gpu },
        { "uncensored", ComputeDevice.Gpu },
        { "uncensored", ComputeDevice.Cpu },
    };

    /// <summary>Two checks: the logits with the adapter against llama.cpp's with it, in Qwen4's parity bounds; and the
    /// adapter's own effect (log-probs with it minus without it) against llama.cpp's, which the first check alone
    /// would not see when the adapter is small next to the two implementations' difference. The effect is compared by
    /// its regression slope (ours on llama.cpp's, weighted by probability): 1 when ours is the same term, 0 without
    /// it, 1/1.8 with the scale left out, while the two implementations' own differences, which do not depend on the
    /// adapter, average out of it.</summary>
    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void Qwen4LoraMatchesLlamaCpp(string adapter, ComputeDevice device)
    {
        Slow.Require();
        if (device == ComputeDevice.Gpu)
        {
            gpu.Require();
        }
        (string model, string file, float scale) = adapter == "repair"
            ? (TestModels.Qwen4_35B_A3BUncensored, TestModels.Qwen4RepairLora, 1f)
            : (TestModels.Qwen4_35B_A3B, TestModels.Qwen4UncensoredLora, 1.8f);
        foreach (string f in new[] { model, file })
        {
            Skip.If(!File.Exists(f), $"{f} not found");
        }
        const int ctx = 256;
        var refWith = new LlamaLogitsFile(ParityTests.ReferenceFile(model, ctx, 1, lora: [(file, scale)]));
        var refWithout = new LlamaLogitsFile(ParityTests.ReferenceFile(model, ctx, 1));
        string dir = Path.Combine(Path.GetTempPath(), "dllm-parity");
        string oursWith = Path.Combine(dir, $"ours-{adapter}-{device}-with.bin");
        string oursWithout = Path.Combine(dir, $"ours-{adapter}-{device}-without.bin");
        var options = new EngineOptions
        {
            Context = ctx,
            Device = device,
            Log = output.WriteLine,
            Tuning = new TuningOptions { PrefillBatch = ctx },
            // No MTP head: parity needs none, and the AD model's (Q8_0 experts, larger than its other layers')
            // does not fit the expert staging buffers yet.
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.Off },
        };
        ParityReport with, without;
        using (Engine engine = BigEngines.Load(model, options with { Adapters = [new LoraSpec(file, scale)] }))
        {
            Assert.Equal(device, engine.Backend);
            with = LogitsParity.Compare(engine, refWith, save: oursWith);
            output.WriteLine($"{adapter} [{engine.DeviceSummary}] with the adapter, against llama.cpp with it: {with}");
        }
        using (Engine engine = BigEngines.Load(model, options))
        {
            without = LogitsParity.Compare(engine, refWithout, save: oursWithout);
            output.WriteLine($"{adapter} without the adapter, against llama.cpp without it: {without}");
        }
        (double effect, double error, double slope) = Effect(refWith, refWithout, new LlamaLogitsFile(oursWith),
            new LlamaLogitsFile(oursWithout));
        output.WriteLine($"{adapter}: the adapter moves llama.cpp's log-probs by {effect:F4} (rms, weighted by " +
                         $"probability); ours by {slope:F3} times that, the rest differing by {error:F4}");
        // Qwen4's own parity bounds (Qwen4BigGpuSessionTests.TeacherForcedLogits).
        new ParityBounds(MinTop1: 0.92, MaxMeanKl: 0.1, MaxMedianKl: 1e-3).Check(with);
        // The Repair LoRA measures 1.02; the uncensoring one 0.77 (GPU) and 0.79 (CPU), not isolated: every kind of
        // target matches merged weights to 1e-5 (LoraTests). The bound still fails an adapter left out (0) or its
        // scale (0.56).
        Assert.InRange(slope, 0.7, 1.3);
    }

    /// <summary>The adapter's effect on llama.cpp's log-probs (with minus without), how far ours is from it (both rms
    /// over every scored position and token, weighted by llama.cpp's probability with the adapter), and the slope of
    /// ours on it.</summary>
    private static (double Effect, double Error, double Slope) Effect(LlamaLogitsFile refWith, LlamaLogitsFile refWithout,
        LlamaLogitsFile oursWith, LlamaLogitsFile oursWithout)
    {
        int vocab = refWith.NVocab;
        var rw = new float[vocab];
        var ro = new float[vocab];
        var ow = new float[vocab];
        var oo = new float[vocab];
        double effect = 0, error = 0, cross = 0;
        for (int j = 0; j < refWith.PositionsPerChunk; j++)
        {
            refWith.LogProbs(0, j, rw);
            refWithout.LogProbs(0, j, ro);
            oursWith.LogProbs(0, j, ow);
            oursWithout.LogProbs(0, j, oo);
            for (int i = 0; i < vocab; i++)
            {
                // NaN: a token below the record's range (llama-perplexity's layout, which ours share).
                if (float.IsNaN(rw[i]) || float.IsNaN(ro[i]) || float.IsNaN(ow[i]) || float.IsNaN(oo[i]))
                {
                    continue;
                }
                double p = Math.Exp(rw[i]);
                double dRef = rw[i] - ro[i], dOurs = ow[i] - oo[i];
                effect += p * dRef * dRef;
                error += p * (dOurs - dRef) * (dOurs - dRef);
                cross += p * dOurs * dRef;
            }
        }
        return (Math.Sqrt(effect / refWith.PositionsPerChunk), Math.Sqrt(error / refWith.PositionsPerChunk),
            cross / effect);
    }
}
