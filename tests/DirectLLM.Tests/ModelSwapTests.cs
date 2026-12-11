using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Replacing the model (device-loss recovery, layer rebuild) when the new build fails: the engine rolls back
/// to a model it can build, or is faulted with a named exception, never left with a disposed model it still uses.
/// Qwen3-0.6B on the CPU; the failures are injected with <c>Engine.FailBuildsForTest</c>.</summary>
[Trait("Category", "Model")]
public class ModelSwapTests(ITestOutputHelper output)
{
    private static Engine LoadCpu(List<string> log) => Engine.Load(TestModels.Require(TestModels.Qwen3_06B), new EngineOptions
    {
        Context = 256,
        Device = ComputeDevice.Cpu,
        Threads = 4,
        Log = s => { lock (log) { log.Add(s); } },
    });

    [SkippableFact]
    public void FailedRecoveryBuildFallsBackToTheCpu()
    {
        var log = new List<string>();
        using Engine engine = LoadCpu(log);
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] before = s.Sync(prompt, out _);

        engine.FailBuildsForTest = 1;
        Assert.False(engine.RecoverDevice(force: true));
        Assert.False(engine.IsFaulted);
        Assert.Equal(0, engine.FailBuildsForTest);
        Assert.Equal(ComputeDevice.Cpu, engine.Backend);
        Assert.Contains(log, l => l.Contains("building the model failed"));

        // The session goes on with the replacement: its cache was invalidated, so it prefills again.
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        float diff = before.Zip(after).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| {diff}");
        Assert.True(diff < 1e-3f, $"{diff}");
    }

    [SkippableFact]
    public void EveryBuildFailingFaultsTheEngineUntilARecovery()
    {
        var log = new List<string>();
        using Engine engine = LoadCpu(log);
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] before = s.Sync(prompt, out _);

        engine.FailBuildsForTest = 2;
        var e = Assert.Throws<EngineFaultedException>(() => engine.RecoverDevice(force: true));
        output.WriteLine(e.Message);
        Assert.IsType<InvalidOperationException>(e.InnerException);
        Assert.True(engine.IsFaulted);
        Assert.StartsWith("faulted", engine.DeviceSummary);
        Assert.Null(engine.MemoryStatus);
        Assert.Throws<EngineFaultedException>(() => s.Sync(prompt, out _));
        Assert.Throws<EngineFaultedException>(() => engine.CreateSession());

        // RecoverDevice builds a model again; the session comes back with it.
        Assert.False(engine.RecoverDevice());
        Assert.False(engine.IsFaulted);
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(Array.IndexOf(before, before.Max()), Array.IndexOf(after, after.Max()));
    }

    [SkippableFact]
    public void DisposingAFaultedEngineReleasesTheRest()
    {
        var log = new List<string>();
        Engine engine = LoadCpu(log);
        Session s = engine.CreateSession();
        engine.FailBuildsForTest = 2;
        Assert.Throws<EngineFaultedException>(() => engine.RecoverDevice(force: true));
        s.Dispose();
        engine.Dispose();
        Assert.Throws<ObjectDisposedException>(() => engine.CreateSession());
    }
}

/// <summary>A layer rebuild whose new build fails keeps the placement it had: the GPU layers are built again and
/// every session's state comes back bit for bit.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuModelSwapTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableFact]
    public void FailedRebuildKeepsThePreviousPlacement()
    {
        gpu.Require();
        var log = new List<string>();
        using Engine engine = Engine.Load(TestModels.Require(TestModels.Qwen3_06B), new EngineOptions
        {
            Context = 256,
            Device = ComputeDevice.Gpu,
            Log = s => { lock (log) { log.Add(s); } },
            Tuning = new TuningOptions { PrefillBatch = 64 },
        });
        int[] tokens = engine.Tokenizer.Encode("The history of memory management in operating systems begins with " +
            "fixed partitions, moves through paging and segmentation, and arrives at virtual memory.",
            parseSpecial: false, addBos: false).Take(24).ToArray();
        PlacementPlan full = engine.Placement!;

        float[][] Run(Action between)
        {
            using Session s = engine.CreateSession();
            s.Sync(tokens[..16], out _);
            between();
            return tokens[16..].Select(t => s.Eval([t])).ToArray();
        }

        float[][] reference = Run(() => { });
        float[][] rolledBack = Run(() =>
        {
            engine.FailBuildsForTest = 1;
            using (engine.Gate.Enter())
            {
                // Half the VRAM would move layers to the CPU; the failed build rolls back to all of them.
                engine.RebuildLayers(false, full.TotalBytes / 2, "test");
            }
        });
        foreach (string line in log.Where(l => l.Contains("rebuild")))
        {
            output.WriteLine(line);
        }
        Assert.False(engine.IsFaulted);
        Assert.Equal(full.GpuLayers, engine.Placement!.GpuLayers);
        Assert.Contains(log, l => l.Contains($"kept {full.GpuLayers} GPU layers"));
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(reference[i].AsSpan().SequenceEqual(rolledBack[i]), $"step {i} differs after the rollback");
        }
    }
}
