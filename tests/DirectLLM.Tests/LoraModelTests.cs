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
    /// would not see when the adapter is small next to the two implementations' difference.</summary>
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
        (double effect, double error) = EffectError(refWith, refWithout, new LlamaLogitsFile(oursWith),
            new LlamaLogitsFile(oursWithout));
        output.WriteLine($"{adapter}: the adapter moves llama.cpp's log-probs by {effect:F4} (rms, weighted by " +
                         $"probability); ours differ from that by {error:F4} ({error / effect:P1})");
        // Qwen4's own parity bounds (Qwen4BigGpuSessionTests.TeacherForcedLogits).
        new ParityBounds(MinTop1: 0.92, MaxMeanKl: 0.1, MaxMedianKl: 1e-3).Check(with);
        Assert.True(error < 0.25 * effect, $"the adapter's effect is off by {error / effect:P1}");
    }

    /// <summary>The adapter's effect on llama.cpp's log-probs (with minus without), and how far ours is from it: rms
    /// over every scored position and token, weighted by llama.cpp's probability with the adapter.</summary>
    private static (double Effect, double Error) EffectError(LlamaLogitsFile refWith, LlamaLogitsFile refWithout,
        LlamaLogitsFile oursWith, LlamaLogitsFile oursWithout)
    {
        int vocab = refWith.NVocab;
        var rw = new float[vocab];
        var ro = new float[vocab];
        var ow = new float[vocab];
        var oo = new float[vocab];
        double effect = 0, error = 0;
        for (int j = 0; j < refWith.PositionsPerChunk; j++)
        {
            refWith.LogProbs(0, j, rw);
            refWithout.LogProbs(0, j, ro);
            oursWith.LogProbs(0, j, ow);
            oursWithout.LogProbs(0, j, oo);
            for (int i = 0; i < vocab; i++)
            {
                if (float.IsNaN(rw[i]) || float.IsNaN(ro[i]))
                {
                    continue;
                }
                double p = Math.Exp(rw[i]);
                double dRef = rw[i] - ro[i], dOurs = ow[i] - oo[i];
                effect += p * dRef * dRef;
                error += p * (dOurs - dRef) * (dOurs - dRef);
            }
        }
        return (Math.Sqrt(effect / refWith.PositionsPerChunk), Math.Sqrt(error / refWith.PositionsPerChunk));
    }
}
