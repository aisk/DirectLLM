using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Restores from disk across a restart, per family on the CPU and the GPU (docs/design-prefix-cache-tiers.md
/// 14): an engine writes a prompt's stable head (T1) and continues the conversation from it; a new engine on the same
/// folder restores the head from disk and continues the same way, bit for bit.</summary>
[Trait("Category", "Model")]
public sealed class PrefixDiskModelTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dllm-tests", "prefix-disk-model-" + Guid.NewGuid().ToString("N")[..8]);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (DirectoryNotFoundException)
        {
        }
    }

    /// <summary>The CPU rows; the GPU ones are in <see cref="PrefixDiskModelGpuTests"/>.</summary>
    public static TheoryData<string> Models =>
    [
        nameof(TestModels.Qwen3_06B),
        nameof(TestModels.Qwen25_05B),
        nameof(TestModels.Llama32_1B),
        nameof(TestModels.Qwen35_08B),
        nameof(TestModels.Qwen4Tiny),
    ];

    private static readonly DiskTierOptions Lowered = new()
    {
        MinDiskTokens = 256,
        MinDiskGainSeconds = 0,
        MinDiskRestoreSeconds = 0,
        FreeSpaceFloor = 0,
    };

    private Engine Load(string model, ComputeDevice device, DiskTriggers triggers = DiskTriggers.StableHead) =>
        Load(_dir, model, device, triggers);

    private static Engine Load(string dir, string model, ComputeDevice device,
        DiskTriggers triggers = DiskTriggers.StableHead) =>
        PrefixAnchorTests.Load(model, device, diskDir: dir, diskBytes: 1L << 30,
            tuning: new TuningOptions { PrefillBatch = 64, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32"), PrefixDiskWrite = triggers });

    private static DiskPrefixStore Disk(Engine engine)
    {
        DiskPrefixStore disk = engine.DiskStore!;
        Assert.True(disk.WaitReady(TimeSpan.FromSeconds(120))); // the index loads on the thread pool, which a full test run keeps busy
        disk.Options = Lowered;
        disk.ReadBytesPerSecond = 2e9;
        return disk;
    }

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void AStableHeadRestoresFromDiskBitForBit(string model) =>
        StableHeadRestoresFromDiskBitForBit(output, _dir, model, ComputeDevice.Cpu);

    internal static void StableHeadRestoresFromDiskBitForBit(ITestOutputHelper output, string dir, string model,
        ComputeDevice device)
    {
        float[] expected;
        int[] second;
        using (Engine first = Load(dir, model, device))
        {
            PrefixAnchorTests.SmallThresholds(first);
            first.PrefixStore!.Chain = first.DiskStore!.Chain;
            DiskPrefixStore disk = Disk(first);
            int[] sys = LongPrompts.SystemBlock(first, 1, 1500);
            int[] prompt = [.. sys, .. LongPrompts.Random(first, 2, 600)];
            second = [.. prompt[..1280], .. LongPrompts.Random(first, 3, 500)];
            using Session s = first.CreateSession();
            _ = s.Generate(prompt, new SamplingOptions { Temperature = 0 }, new GenerationOptions { MaxTokens = 1 }).ToList();
            Assert.True(disk.Drain(TimeSpan.FromSeconds(60), now: true));
            Assert.Contains(disk.Nodes, n => n.Kind == DiskNodeKind.Extent && n.End == 1280);
            // The reference: the same session continues from 1280 (the anchor there on a hybrid model).
            expected = s.Sync(second, out int kept);
            Assert.Equal(1280, kept);
        }
        using Engine again = Load(dir, model, device);
        PrefixAnchorTests.SmallThresholds(again);
        again.PrefixStore!.Chain = again.DiskStore!.Chain;
        DiskPrefixStore disk2 = Disk(again);
        using Session x = again.CreateSession();
        float[] restored = x.Sync(second, out int reused);
        output.WriteLine($"{model} {device}: reused {reused} from {x.LastPrefixSource}; {disk2.Status.Files} files, {disk2.Status.Bytes >> 10} KiB");
        Assert.Equal(PrefixSource.Disk, x.LastPrefixSource);
        Assert.Equal(1280, reused);
        Assert.Equal(expected, restored);
    }

    /// <summary>A request with <c>cache_prompt: false</c> writes nothing, and with the tier off nothing is read.</summary>
    [SkippableFact]
    public void AnOptedOutRequestWritesNothing()
    {
        using Engine engine = Load(nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu);
        PrefixAnchorTests.SmallThresholds(engine);
        engine.PrefixStore!.Chain = engine.DiskStore!.Chain;
        DiskPrefixStore disk = Disk(engine);
        int[] prompt = [.. LongPrompts.SystemBlock(engine, 1, 1500), .. LongPrompts.Random(engine, 2, 600)];
        using Session s = engine.CreateSession();
        _ = s.Generate(prompt, new SamplingOptions { Temperature = 0 }, new GenerationOptions { MaxTokens = 1, CachePrompt = false }).ToList();
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30), now: true));
        Assert.Empty(disk.Nodes);
    }

    /// <summary>T5: the live conversation is written at unload and restored, up to the checkpoint before its
    /// generation prompt, by the next engine; also when a host (the server's LoadedModel) disposes its session before
    /// the engine, having queued the unload writes first.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheLiveConversationIsWrittenAtUnload(bool sessionFirst)
    {
        int[] prompt, next;
        using (Engine first = Load(nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu, DiskTriggers.Unload))
        {
            PrefixAnchorTests.SmallThresholds(first);
            Disk(first);
            prompt = [.. LongPrompts.SystemBlock(first, 1, 1500), .. LongPrompts.Random(first, 2, 900)];
            next = [.. prompt[..^2], .. LongPrompts.Random(first, 3, 50)];
            Session s = first.CreateSession();
            _ = s.Generate(prompt, new SamplingOptions { Temperature = 0 }, new GenerationOptions { MaxTokens = 1 }).ToList();
            Assert.Empty(first.DiskStore!.Nodes); // nothing before the unload
            if (sessionFirst)
            {
                first.QueueUnloadWrites();
                s.Dispose();
            }
            first.Dispose();
            s.Dispose();
        }
        using Engine again = Load(nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu, DiskTriggers.Unload);
        PrefixAnchorTests.SmallThresholds(again);
        Disk(again);
        using Session x = again.CreateSession();
        x.Sync(next, out int reused);
        Assert.Equal(PrefixSource.Disk, x.LastPrefixSource);
        Assert.Equal(prompt.Length - Session.RecurrentCheckpointTail, reused);
    }

    /// <summary>T3: a parked conversation restored from RAM is written after the delay.</summary>
    [SkippableFact]
    public void AConversationReturnedToIsWritten()
    {
        using Engine engine = Load(nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu, DiskTriggers.ReturnedTo);
        PrefixAnchorTests.SmallThresholds(engine);
        DiskPrefixStore disk = Disk(engine);
        disk.Options = disk.Options with { ParkWriteDelaySeconds = 0 };
        int[] a = [.. LongPrompts.SystemBlock(engine, 1, 1500), .. LongPrompts.Random(engine, 2, 900)];
        int[] b = LongPrompts.Random(engine, 4, 700);
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        s.Sync(b, out _);
        Assert.Empty(disk.Nodes);
        s.Sync([.. a, 7, 8], out _);
        Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30), now: true));
        Assert.Contains(disk.Nodes, n => n.Kind == DiskNodeKind.Anchor && n.First == a.Length - Session.RecurrentCheckpointTail);
    }
}

/// <summary><see cref="PrefixDiskModelTests"/>' restore across a restart on the GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Gpu")]
public sealed class PrefixDiskModelGpuTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dllm-tests", "prefix-disk-model-" + Guid.NewGuid().ToString("N")[..8]);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (DirectoryNotFoundException)
        {
        }
    }

    public static TheoryData<string> Models =>
    [
        nameof(TestModels.Qwen3_06B),
        nameof(TestModels.Qwen25_05B),
        nameof(TestModels.Llama32_1B),
        nameof(TestModels.Granite42_3B),
        nameof(TestModels.Qwen35_08B),
        nameof(TestModels.Qwen4Wide),
    ];

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void AStableHeadRestoresFromDiskBitForBit(string model) =>
        PrefixDiskModelTests.StableHeadRestoresFromDiskBitForBit(output, _dir, model, ComputeDevice.Gpu);
}