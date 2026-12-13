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

    public static TheoryData<string, ComputeDevice> Models => new()
    {
        { nameof(TestModels.Qwen3_06B), ComputeDevice.Cpu },
        { nameof(TestModels.Qwen3_06B), ComputeDevice.Gpu },
        { nameof(TestModels.Qwen25_05B), ComputeDevice.Cpu },
        { nameof(TestModels.Qwen25_05B), ComputeDevice.Gpu },
        { nameof(TestModels.Llama32_1B), ComputeDevice.Cpu },
        { nameof(TestModels.Llama32_1B), ComputeDevice.Gpu },
        { nameof(TestModels.Granite42_3B), ComputeDevice.Gpu },
        { nameof(TestModels.Qwen35_08B), ComputeDevice.Cpu },
        { nameof(TestModels.Qwen35_08B), ComputeDevice.Gpu },
        { nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu },
        { nameof(TestModels.Qwen4Wide), ComputeDevice.Gpu },
    };

    private static readonly DiskTierOptions Lowered = new()
    {
        MinDiskTokens = 256,
        MinDiskGainSeconds = 0,
        MinDiskRestoreSeconds = 0,
        FreeSpaceFloor = 0,
    };

    private Engine Load(string model, ComputeDevice device) =>
        PrefixAnchorTests.Load(model, device, diskDir: _dir, diskBytes: 1L << 30,
            tuning: new TuningOptions { PrefillBatch = 64, GemmInt8 = false, PrefixDiskWrite = DiskTriggers.StableHead });

    private static DiskPrefixStore Disk(Engine engine)
    {
        DiskPrefixStore disk = engine.DiskStore!;
        Assert.True(disk.WaitReady(TimeSpan.FromSeconds(30)));
        disk.Options = Lowered;
        disk.ReadBytesPerSecond = 2e9;
        return disk;
    }

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void AStableHeadRestoresFromDiskBitForBit(string model, ComputeDevice device)
    {
        float[] expected;
        int[] second;
        using (Engine first = Load(model, device))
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
        using Engine again = Load(model, device);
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
}
