using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The parity theory over kernel-path candidates: on a device, every (selector, candidate) the device can run
/// (<see cref="IKernelSelector.ForceGate"/>: also those the automatic choice skips there)
/// passes its known-answer check, a full calibration rejects nothing and picks a runnable candidate, and a load with
/// each candidate forced (<c>kernel=&lt;selector&gt;:&lt;candidate&gt;</c>) gives the logits of <c>kernel=default</c>
/// on a synthetic model that runs the selector's kernels (the grouped-attention shape, tiled for attn-tile-shape,
/// every quant type, Qwen3.5's DeltaNet, or a MoE model with an expert cache). Run on the hardware GPU (the RX 6800: the driver's wave
/// choice, pinned 32 and pinned 64 are the wave-reduction candidates) and on WARP (4 lanes, UMA: only tree).</summary>
public abstract class KernelSelectorParityChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    public static TheoryData<string, string> Candidates()
    {
        var data = new TheoryData<string, string>();
        foreach (IKernelSelector s in KernelSelectors.All)
        {
            foreach (string c in s.Candidates)
            {
                data.Add(s.Id, c);
            }
        }
        return data;
    }

    private IKernelSelector Runnable(GpuDevice device, string selector, string candidate)
    {
        IKernelSelector s = KernelSelectors.Find(selector)!;
        string? gate = s.ForceGate(device.Caps, candidate);
        Skip.If(gate is not null, gate);
        return s;
    }

    [SkippableTheory]
    [MemberData(nameof(Candidates))]
    public void EveryRunnableCandidatePassesItsKnownAnswerCheck(string selector, string candidate)
    {
        GpuDevice device = fixture.Require();
        IKernelSelector s = Runnable(device, selector, candidate);
        CheckResult r = s.Check(new CalibrationContext(device), candidate);
        output.WriteLine($"{selector}:{candidate} on {device.AdapterName}: error {r.Error:E2} {r.Reason}");
        Assert.True(r.Passed, r.Reason);
    }

    [SkippableFact]
    public void AFullCalibrationRejectsNothingAndChoosesARunnableCandidate()
    {
        GpuDevice device = fixture.Require();
        string dir = Path.Combine(Path.GetTempPath(), "dllm-kparity-" + Guid.NewGuid().ToString("N"));
        try
        {
            string key = KernelStore.KeyFor(device);
            KernelFile f = KernelCalibration.Run(new CalibrationContext(device), device.Caps, key,
                new KernelCalibration.Request { Mode = CalibrationMode.Full }, dir, output.WriteLine,
                KernelSelectors.StampsOf(device));
            foreach (string line in KernelCalibration.Table(f))
            {
                output.WriteLine(line);
            }
            Assert.Null(f.Unusable);
            foreach (IKernelSelector s in KernelSelectors.All)
            {
                SelectorRecord rec = f.Selector(s.Id)!;
                Assert.Equal(SelectorState.Measured, rec.State);
                Assert.DoesNotContain(rec.Candidates, c => c.Status is CandidateStatus.Rejected or CandidateStatus.Blacklisted);
                Assert.Null(s.Gate(device.Caps, rec.Chosen!));
            }
            KernelChoices t = KernelChoices.Resolve(device.Caps, device.AdapterName, device.AdapterId, new DebugOptions(),
                KernelStore.Read(key, dir), KernelSelectors.StampsOf(device));
            Assert.All(t.Choices, c => Assert.True(c.Source is ChoiceSource.Measured or ChoiceSource.OnlyCandidate, c.SourceText));
        }
        finally
        {
            try
            {
                Directory.Delete(dir, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Candidates))]
    public void AForcedCandidateGivesTheLogitsOfTheDefaults(string selector, string candidate)
    {
        GpuDevice device = fixture.Require();
        Runnable(device, selector, candidate);
        var rng = new Random(77);
        int[] tokens = Enumerable.Range(0, 300).Select(_ => rng.Next(256)).ToArray();
        // The int8 GEMMs round the activations, so the reference is kernel=default on the path the candidate takes
        // (int8 is the default wherever it runs): an int8 GEMM selector's candidate is forced on every int8 GEMM
        // selector (the quant mix has matrices of each class, so one class left on int8 would round), every other
        // selector's runs with both on the fp32 path (kernel=gemm-*:fp32).
        bool gemmSelector = Int8GemmSelector.All.Any(s => s.Id == selector);
        // The int8 GEMMs' tiles need them on int8 in both runs.
        bool tiles = selector == Int8GemmTilesSelector.SelectorId;
        bool int8 = tiles || candidate == Int8GemmSelector.Int8;
        // A model whose forward pass takes the selector's kernels (the quant mix has F16, F32 and Q4_0 matrices).
        string model = selector switch
        {
            GdnLanesSelector.SelectorId or ExpertTilesSelector.SelectorId => SyntheticModels.Qwen35Moe,
            Int8GemmTilesSelector.SelectorId or Fp32GemmTilesSelector.SelectorId or Int8GemmSelector.KQuantId or Int8GemmSelector.Q6KId or MatVecShapeSelector.SelectorId or
                MatVecWaveSelector.SelectorId or DmlGemmSelector.DenseId or DmlGemmSelector.Q4Id =>
                SyntheticModels.Qwen3QuantMix,
            DecodeReadbackSelector.SelectorId => SyntheticModels.Qwen3Moe,
            _ => SyntheticModels.Qwen3Grouped,
        };
        // Its decode runs over an expert cache; without background uploads, whose landing decides which experts the CPU
        // (whose rounding differs) computes.
        bool readback = selector == DecodeReadbackSelector.SelectorId;
        // DirectML's GEMMs and attention run in fp16 (the fp16-level error decisions.md allows, 2e-3 per product).
        double bound = candidate is DmlGemmSelector.Dml or DmlGemmSelector.DmlNoMeta or AttnPrefillSelector.Dml ? 5e-3 : 1e-4;
        // DirectML attention needs batches of 128 rows at small key counts, and a threshold the 280-token prompt reaches.
        bool attention = selector == AttnPrefillSelector.SelectorId;
        float[] Run(DebugOptions debug, bool fp32Gemms)
        {
            using Engine engine = Engine.Load(model, new EngineOptions
            {
                Context = 512,
                Device = ComputeDevice.Gpu,
                AdapterIndex = fixture.AdapterIndex,
                Log = _ => { },
                // The tiled attention kernel runs on every batch for its selector (auto starts at 2048 keys).
                Debug = debug with
                {
                    PrefillBatch = attention ? 128 : 64, DmlAttentionMinKeys = attention ? 64 : null,
                    Kernels = fp32Gemms ? [.. KernelSelectors.Parse("gemm-*:fp32"), .. debug.Kernels] : debug.Kernels,
                    ExpertMode = readback ? ExpertMode.Cache : debug.ExpertMode,
                    MaxExpertSlots = readback ? 200 : debug.MaxExpertSlots,
                    DecodeUploads = readback ? 0 : debug.DecodeUploads,
                    TiledAttention = selector == AttnTileShapeSelector.SelectorId ? TiledAttentionMode.On : debug.TiledAttention,
                },
            });
            using Session s = engine.CreateSession();
            var logits = new List<float>(s.EvalAll(tokens.AsSpan(0, 280)));
            for (int i = 280; i < tokens.Length; i++)
            {
                logits.AddRange(s.Eval(tokens.AsSpan(i, 1)));
            }
            return [.. logits];
        }
        float[] reference = Run(new DebugOptions { KernelDefaults = true }, fp32Gemms: !int8);
        KernelForce[] forces = gemmSelector
            ? [.. Int8GemmSelector.All.Select(g => new KernelForce(g.Id, candidate))]
            : [new KernelForce(selector, candidate)];
        if (!attention)
        {
            // The own attention kernels, as the reference runs them.
            forces = [.. forces, new KernelForce(AttnPrefillSelector.SelectorId, AttnPrefillSelector.Own)];
        }
        float[] forced = Run(new DebugOptions { Kernels = forces }, fp32Gemms: !gemmSelector && !tiles);
        double err = ErrorMetrics.L2Rel(forced, reference);
        output.WriteLine($"{selector}:{candidate} vs kernel=default: rms rel err {err:E2}");
        Assert.True(err < bound, $"rms rel err {err}");
    }
}

/// <summary><see cref="KernelSelectorParityChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class KernelSelectorParityGpuTests(GpuFixture gpu, ITestOutputHelper output) : KernelSelectorParityChecks(gpu, output);

/// <summary><see cref="KernelSelectorParityChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class KernelSelectorParityWarpTests(WarpFixture gpu, ITestOutputHelper output) : KernelSelectorParityChecks(gpu, output);
