using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Device loss and engine lifetime on Qwen3-0.6B with every layer on the GPU. Each test loads its own
/// engine because recovery replaces the model.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class DeviceLossTests(GpuFixture gpu, ITestOutputHelper output)
{
    private static Engine Load(ComputeDevice backend = ComputeDevice.Gpu) =>
        Engine.Load(TestModels.Qwen3_06B, new EngineOptions { Context = 512, Device = backend, Log = _ => { }, Tuning = new TuningOptions { PrefillBatch = 128 } });

    private void RequireGpuModel()
    {
        gpu.Require();
        TestModels.Require(TestModels.Qwen3_06B);
    }

    [SkippableFact]
    public void SimulatedLossInvalidatesSessionsAndRecovers()
    {
        RequireGpuModel();
        using Engine engine = Load();
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] before = s.Sync(prompt, out _);

        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Sync([.. prompt, 12095], out _));
        Assert.True(engine.IsDeviceLost);
        Assert.Empty(s.Tokens);

        // The next request rebuilds the device (AutoRecoverDevice) and re-prefills everything.
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.False(engine.IsDeviceLost);
        Assert.Equal(1, engine.Recoveries);
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        Assert.Equal(prompt, s.Tokens);
        Assert.Equal(prompt.Count, s.Kv.Length);
        float diff = before.Zip(after).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| before/after recovery: {diff}");
        Assert.True(diff < 1e-3f, $"{diff}");

        // Sessions created before the loss keep working too.
        using Session other = engine.CreateSession();
        float[] fresh = other.Sync(prompt, out _);
        Assert.Equal(Array.IndexOf(before, before.Max()), Array.IndexOf(fresh, fresh.Max()));
    }

    /// <summary>Recovery rebuilds the DirectML attention with the new device: the re-prefill runs through a fresh
    /// instance (new operators, descriptors and temporary) and gives the same logits.</summary>
    [SkippableFact]
    public void RecoveryRebuildsDmlAttention()
    {
        RequireGpuModel();
        using Engine engine = Engine.Load(TestModels.Qwen3_06B, new EngineOptions
        {
            Context = 2048,
            Device = ComputeDevice.Gpu,
            Log = _ => { },
            Tuning = new TuningOptions { DmlAttentionMinKeys = 64, PrefillBatch = 128 }
                .WithPrefillAttention(PrefillAttentionPath.Dml),
        });
        DmlAttention Dml() => engine.Model.Owned.OfType<GpuBackend>().Single().Kernels.DmlAttention
                              ?? throw new Xunit.Sdk.XunitException($"no DML attention: {engine.Placement?.DmlAttentionText}");
        Skip.If(engine.Placement?.DmlAttention == false, engine.Placement?.DmlAttentionText);
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode(string.Join(" ", Enumerable.Repeat("The capital of France is Paris.", 40)));
        Assert.InRange(prompt.Count, 200, 1000);
        DmlAttention before = Dml();
        float[] logits = s.Sync(prompt, out _);
        Assert.True(before.Passes > 0);

        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Sync([.. prompt, 12095], out _));
        float[] again = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(1, engine.Recoveries);
        DmlAttention after = Dml();
        Assert.NotSame(before, after);
        Assert.True(after.Enabled);
        Assert.True(after.Passes > 0);
        float diff = logits.Zip(again).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"DML passes {after.Passes}, shapes {after.ShapesBuilt} built in {after.BuildMilliseconds:F0} ms, " +
                         $"max |logit diff| {diff}");
        Assert.True(diff < 1e-3f, $"{diff}");
    }

    [SkippableFact]
    public void RecoveryFallsBackToTheCpu()
    {
        RequireGpuModel();
        using Engine engine = Load();
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] gpuLogits = s.Sync(prompt, out _);
        engine.FailGpuBuildForTest = true;
        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Eval([12095]));
        Assert.False(engine.RecoverDevice());
        Assert.Equal(ComputeDevice.Cpu, engine.Backend);
        Assert.Null(engine.Placement);
        float[] cpuLogits = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(Array.IndexOf(gpuLogits, gpuLogits.Max()), Array.IndexOf(cpuLogits, cpuLogits.Max()));
    }

    /// <summary>Disposing the engine while another thread generates cancels the generation and waits for it, instead
    /// of freeing D3D12 objects the forward pass is using.</summary>
    [SkippableFact]
    public async Task DisposeDuringGenerationCancelsAndWaits()
    {
        RequireGpuModel();
        Engine engine = Load();
        Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("Write a very long story about a dragon.");
        var first = new TaskCompletionSource();
        Task run = Task.Run(async () =>
        {
            await foreach (TokenPiece _ in s.GenerateAsync(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 400 }))
            {
                first.TrySetResult();
            }
        });
        await first.Task.WaitAsync(TimeSpan.FromSeconds(60));
        engine.Dispose();
        Exception? e = await Record.ExceptionAsync(() => run);
        output.WriteLine(e?.GetType().Name ?? "completed");
        Assert.True(e is OperationCanceledException or ObjectDisposedException, e?.ToString());
        Assert.Throws<ObjectDisposedException>(() => s.Eval([1]));
        s.Dispose();
    }
}
