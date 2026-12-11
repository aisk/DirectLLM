using DirectLLM.Gpu;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Cancelling <see cref="Engine.Load"/>: it stops between layers and upload chunks, throws
/// <see cref="OperationCanceledException"/>, and leaves nothing behind (the file's mapping, VRAM); a token cancelled
/// after the load changes nothing.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class LoadCancellationTests(GpuFixture gpu, ITestOutputHelper output)
{
    /// <summary>Cancels its source when the load reports layer <see cref="AtLayer"/> (reports come on the loading
    /// thread).</summary>
    private sealed class CancelAt(CancellationTokenSource cts, int atLayer, GpuDevice? probe = null) : IProgress<LoadProgress>
    {
        public List<LoadProgress> Reports { get; } = [];

        /// <summary>The process's video memory usage when it cancelled (with a probe device).</summary>
        public ulong UsageAtCancel { get; private set; }

        public void Report(LoadProgress value)
        {
            Reports.Add(value);
            if (value.Stage == LoadStage.Layers && value.Text.StartsWith($"Layer {atLayer} ", StringComparison.Ordinal))
            {
                UsageAtCancel = probe?.VideoMemory().Usage ?? 0;
                cts.Cancel();
            }
        }
    }

    private static EngineOptions Options(ComputeDevice device, IProgress<LoadProgress>? progress = null) => new()
    {
        Device = device,
        Context = 256,
        Threads = 4,
        Mmproj = EngineOptions.NoMmproj,
        Log = _ => { },
        LoadProgress = progress,
    };

    /// <summary>A private copy of the synthetic Qwen3, so the test can tell whether the cancelled load still maps it:
    /// a mapped file cannot be deleted.</summary>
    private static string CopyOfSyntheticModel()
    {
        string path = Path.Combine(Path.GetTempPath(), $"dllm-cancel-{Guid.NewGuid():N}.gguf");
        File.Copy(SyntheticModels.Qwen3, path);
        return path;
    }

    [SkippableTheory]
    [InlineData(ComputeDevice.Cpu)]
    [InlineData(ComputeDevice.Gpu)]
    public void ACancelledLoadReleasesTheFile(ComputeDevice device)
    {
        if (device == ComputeDevice.Gpu)
        {
            gpu.Require();
        }
        string path = CopyOfSyntheticModel();
        try
        {
            using var cts = new CancellationTokenSource();
            var progress = new CancelAt(cts, atLayer: 1);
            Assert.ThrowsAny<OperationCanceledException>(() => Engine.Load(path, Options(device, progress), cts.Token));
            Assert.DoesNotContain(progress.Reports, p => p.Stage is LoadStage.Uploading or LoadStage.Done);

            // Cancelled before it starts: nothing is opened.
            Assert.ThrowsAny<OperationCanceledException>(() => Engine.Load(path, Options(device), cts.Token));
        }
        finally
        {
            File.Delete(path); // throws while a mapping of the file is open
        }
        Assert.False(File.Exists(path));
    }

    /// <summary>Qwen3-0.6B on the GPU, cancelled halfway through its layers three times: the process's video memory
    /// usage comes back to where it was.</summary>
    [Trait("Category", "Model")]
    [SkippableFact]
    public void ACancelledGpuLoadReleasesItsVideoMemory()
    {
        GpuDevice probe = gpu.Require();
        string path = TestModels.Require(TestModels.Qwen3_06B);
        ulong LoadAndCancel()
        {
            using var cts = new CancellationTokenSource();
            var progress = new CancelAt(cts, atLayer: 14, probe);
            Assert.ThrowsAny<OperationCanceledException>(() => Engine.Load(path, Options(ComputeDevice.Gpu, progress), cts.Token));
            Assert.Contains(progress.Reports, p => p.Text == "Layer 14 of 28");
            return progress.UsageAtCancel;
        }
        LoadAndCancel(); // the first load compiles shaders and loads DLLs that stay
        ulong before = probe.VideoMemory().Usage;
        ulong during = 0;
        for (int i = 0; i < 3; i++)
        {
            during = Math.Max(during, LoadAndCancel());
        }
        ulong after = probe.VideoMemory().Usage;
        output.WriteLine($"video memory usage {before >> 20} MiB before, {during >> 20} MiB at the cancel, " +
                         $"{after >> 20} MiB after three cancelled loads");
        Assert.True(during > before + (128UL << 20), $"the half-loaded model holds {(during - before) >> 20} MiB");
        Assert.True(after < before + (32UL << 20), $"{before >> 20} -> {after >> 20} MiB");

        // The same file loads and generates afterwards.
        using Engine engine = Engine.Load(path, Options(ComputeDevice.Gpu));
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        using Session s = engine.CreateSession();
        Assert.Equal(engine.Config.VocabSize, s.Sync(engine.Tokenizer.Encode("The capital of France is"), out _).Length);
    }

    /// <summary>The load's token is the load's: cancelled after the load, it stops neither generation nor a rebuild.</summary>
    [SkippableFact]
    public void ATokenCancelledAfterTheLoadChangesNothing()
    {
        gpu.Require();
        using var cts = new CancellationTokenSource();
        using Engine engine = Engine.Load(SyntheticModels.Qwen3, Options(ComputeDevice.Gpu), cts.Token);
        cts.Cancel();
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] before = s.Sync(prompt, out _);
        engine.RecoverDevice(force: true);
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        float[] after = s.Sync(prompt, out _);
        Assert.Equal(before, after);
    }

    /// <summary>The device checks <see cref="GpuDevice.UploadCancellation"/> before each staging chunk.</summary>
    [SkippableFact]
    public void AnUploadStopsAtItsCancellation()
    {
        GpuDevice device = gpu.Require();
        byte[] data = Enumerable.Range(0, 1 << 20).Select(i => (byte)i).ToArray();
        using GpuBuffer buffer = device.CreateBuffer((ulong)data.Length, GpuBufferKind.Device, "cancel-test");
        try
        {
            device.UploadCancellation = new CancellationToken(canceled: true);
            Assert.ThrowsAny<OperationCanceledException>(() => device.Upload(buffer, data));
        }
        finally
        {
            device.UploadCancellation = default;
        }
        device.Wait(device.Upload(buffer, data));
        var back = new byte[data.Length];
        device.Readback(buffer, back);
        Assert.Equal(data, back);
    }
}
