using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Restores from disk across a restart (docs/design-prefix-cache.md, "Restore from disk"): an engine writes a
/// prompt's stable head (T1) and continues the conversation from it; a new engine on the same folder restores the head
/// from disk and continues the same way, bit for bit. Here on the tiny Qwen4, and the
/// writes of whole conversations on a synthetic hybrid model; <see cref="PrefixDiskSyntheticTests"/> has the other
/// kinds of cache, <see cref="PrefixDiskWriteTests"/> the real models.</summary>
[Trait("Category", "Model")]
public sealed class PrefixDiskModelTests : IDisposable
{
    private const long WriteCap = 4L << 20;

    private readonly PrefixDiskDir _dir = new(nameof(PrefixDiskModelTests), WriteCap);

    public void Dispose() => _dir.Dispose();

    private static DiskTierOptions Lowered(long cap) => new()
    {
        MinDiskTokens = 256,
        MinDiskGainSeconds = 0,
        MinDiskRestoreSeconds = 0,
        FreeSpaceFloor = 0,
        FreeSpaceShare = 0,
        MaxWriteBytesPerDay = cap,
        HardWriteCap = true,
    };

    private Engine Load(string model, ComputeDevice device, DiskTriggers triggers = DiskTriggers.StableHead) =>
        Load(_dir, model, device, triggers);

    private static Engine Load(PrefixDiskDir dir, string model, ComputeDevice device,
        DiskTriggers triggers = DiskTriggers.StableHead, SpeculativeMode speculative = SpeculativeMode.Off) =>
        PrefixAnchorTests.Load(model, device, diskDir: dir.Path, diskBytes: 128L << 20, speculative: speculative,
            debug: new DebugOptions { PrefillBatch = 64, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32"), PrefixDiskWrite = triggers, PrefixDiskCap = dir.Allowance });

    private DiskPrefixStore Disk(Engine engine) => Disk(_dir, engine);

    private static DiskPrefixStore Disk(PrefixDiskDir dir, Engine engine)
    {
        DiskPrefixStore disk = engine.DiskStore!;
        Assert.True(disk.WaitReady(TimeSpan.FromSeconds(120))); // the index loads on the thread pool, which a full test run keeps busy
        disk.Options = Lowered(dir.Allowance);
        disk.ReadBytesPerSecond = 2e9;
        return disk;
    }

    internal static void StableHeadRestoresFromDiskBitForBit(ITestOutputHelper output, PrefixDiskDir dir, string model,
        ComputeDevice device)
    {
        float[] expected;
        int[] second;
        int head;
        using (Engine first = Load(dir, model, device))
        {
            PrefixAnchorTests.SmallThresholds(first);
            first.PrefixStore!.Chain = first.DiskStore!.Chain;
            DiskPrefixStore disk = Disk(dir, first);
            using Session s = first.CreateSession();
            // Short, to spare the SSD; a hybrid model takes no anchor below PrefixAnchor.MinPosition.
            head = s.Kv.IsRecurrent ? PrefixAnchor.MinPosition : 512;
            int[] sys = LongPrompts.SystemBlock(first, 1, head + 100);
            int[] prompt = [.. sys, .. LongPrompts.Random(first, 2, 300)];
            second = [.. prompt[..head], .. LongPrompts.Random(first, 3, 300)];
            _ = s.Generate(prompt, new SamplingOptions { Temperature = 0 }, new GenerationOptions { MaxTokens = 1 }).ToList();
            Assert.True(disk.Drain(TimeSpan.FromSeconds(60), now: true));
            Assert.Contains(disk.Nodes, n => n.Kind == DiskNodeKind.Extent && n.End == head);
            // The reference: the same session continues from the head's end (the anchor there on a hybrid model).
            expected = s.Sync(second, out int kept);
            Assert.Equal(head, kept);
        }
        using Engine again = Load(dir, model, device);
        PrefixAnchorTests.SmallThresholds(again);
        again.PrefixStore!.Chain = again.DiskStore!.Chain;
        DiskPrefixStore disk2 = Disk(dir, again);
        using Session x = again.CreateSession();
        float[] restored = x.Sync(second, out int reused);
        output.WriteLine($"{model} {device}: reused {reused} from {x.LastPrefixSource}; {disk2.Status.Files} files, {disk2.Status.Bytes >> 10} KiB");
        Assert.Equal(PrefixSource.Disk, x.LastPrefixSource);
        Assert.Equal(head, reused);
        Assert.Equal(expected, restored);
    }

    /// <summary>States written by an engine with the draft head restore in one without it, and the reverse (the planner may
    /// leave the head out after an update, or in another context): the trunk's rows give the same replies, the draft
    /// layer's are skipped, or missing and filled again.</summary>
    [SkippableTheory]
    [InlineData(SpeculativeMode.On, SpeculativeMode.Off)]
    [InlineData(SpeculativeMode.Off, SpeculativeMode.On)]
    public void StatesMoveBetweenEnginesWithAndWithoutTheDraftHead(SpeculativeMode writer, SpeculativeMode reader)
    {
        const int reply = 12;
        int[] prompt, next, expected;
        int[] Reply(Session s, int[] p) => [.. s.Generate(p, new SamplingOptions { Temperature = 0 },
            new GenerationOptions { MaxTokens = reply }).Select(x => x.Token).Where(t => t >= 0)];
        using (Engine first = Load(_dir, nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu, speculative: writer))
        {
            PrefixAnchorTests.SmallThresholds(first);
            first.PrefixStore!.Chain = first.DiskStore!.Chain;
            DiskPrefixStore disk = Disk(first);
            Assert.Equal(writer == SpeculativeMode.On, first.Model.Mtp is not null);
            int[] head = LongPrompts.SystemBlock(first, 1, PrefixAnchor.MinPosition + 100);
            prompt = [.. head, .. LongPrompts.Random(first, 2, 300)];
            next = [.. prompt[..PrefixAnchor.MinPosition], .. LongPrompts.Random(first, 3, 300)];
            using Session s = first.CreateSession();
            _ = Reply(s, prompt);
            Assert.True(disk.Drain(TimeSpan.FromSeconds(60), now: true));
            expected = Reply(s, next);
        }
        using Engine again = Load(_dir, nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu, speculative: reader);
        PrefixAnchorTests.SmallThresholds(again);
        again.PrefixStore!.Chain = again.DiskStore!.Chain;
        Disk(again);
        using Session x = again.CreateSession();
        Assert.Equal(reader == SpeculativeMode.On, x.Speculates);
        Assert.Equal(expected, Reply(x, next));
        Assert.Equal(PrefixSource.Disk, x.LastPrefixSource);
        Assert.Equal(reader == SpeculativeMode.On, x.LastStats.DraftedTokens > 0);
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
        using (Engine first = Load("qwen35moe", ComputeDevice.Cpu, DiskTriggers.Unload))
        {
            PrefixAnchorTests.SmallThresholds(first);
            Disk(first);
            prompt = [.. LongPrompts.SystemBlock(first, 1, 150), .. LongPrompts.Random(first, 2, 150)];
            next = [.. prompt[..^2], .. LongPrompts.Random(first, 3, 50)];
            Session s = first.CreateSession();
            _ = s.Generate(prompt, new SamplingOptions { Temperature = 0 }, new GenerationOptions { MaxTokens = 1 }).ToList();
            Assert.Empty(first.DiskStore!.Nodes); // nothing before the unload
            if (sessionFirst)
            {
                first.SaveAtUnload();
                s.Dispose();
            }
            first.Dispose();
            s.Dispose();
        }
        using Engine again = Load("qwen35moe", ComputeDevice.Cpu, DiskTriggers.Unload);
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
        using Engine engine = Load("qwen35moe", ComputeDevice.Cpu, DiskTriggers.ReturnedTo);
        PrefixAnchorTests.SmallThresholds(engine);
        DiskPrefixStore disk = Disk(engine);
        disk.Options = disk.Options with { ReturnWriteDelaySeconds = 0 };
        int[] a = [.. LongPrompts.SystemBlock(engine, 1, 150), .. LongPrompts.Random(engine, 2, 150)];
        int[] b = LongPrompts.Random(engine, 4, 300);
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

/// <summary><see cref="PrefixDiskModelTests"/>' restore across a restart on synthetic models: one that keeps KV rows
/// only and a hybrid one with recurrent layers. A few hundred KB of writes each.</summary>
public sealed class PrefixDiskSyntheticTests(ITestOutputHelper output) : IDisposable
{
    internal const long WriteCap = 4L << 20;

    private readonly PrefixDiskDir _dir = new(nameof(PrefixDiskSyntheticTests), WriteCap);

    public void Dispose() => _dir.Dispose();

    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    public void AStableHeadRestoresFromDiskBitForBit(string model) =>
        PrefixDiskModelTests.StableHeadRestoresFromDiskBitForBit(output, _dir, model, ComputeDevice.Cpu);
}

/// <summary><see cref="PrefixDiskSyntheticTests"/> on the GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public sealed class PrefixDiskSyntheticGpuTests(ITestOutputHelper output) : IDisposable
{
    private readonly PrefixDiskDir _dir = new(nameof(PrefixDiskSyntheticGpuTests), PrefixDiskSyntheticTests.WriteCap);

    public void Dispose() => _dir.Dispose();

    [SkippableTheory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    public void AStableHeadRestoresFromDiskBitForBit(string model) =>
        PrefixDiskModelTests.StableHeadRestoresFromDiskBitForBit(output, _dir, model, ComputeDevice.Gpu);
}

/// <summary><see cref="PrefixDiskModelTests"/>' restore across a restart on real models, per family, on the CPU. Writes
/// tens of MB a model: set DLLM_DISK_WRITE_TESTS=1.</summary>
[Trait("Category", "Model")]
[Trait("Category", "Slow")]
[Trait("Category", "DiskWrite")]
public sealed class PrefixDiskWriteTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>512 tokens of Qwen3-0.6B's KV are 56 MiB, the most any of these models writes.</summary>
    internal const long WriteCap = 96L << 20;

    private readonly PrefixDiskDir _dir = new(nameof(PrefixDiskWriteTests), WriteCap);

    public void Dispose() => _dir.Dispose();

    [SkippableTheory]
    [InlineData(nameof(TestModels.Qwen3_06B))]
    [InlineData(nameof(TestModels.Qwen25_05B))]
    [InlineData(nameof(TestModels.Llama32_1B))]
    [InlineData(nameof(TestModels.Qwen35_08B))]
    [InlineData(nameof(TestModels.Qwen4Tiny))]
    public void AStableHeadRestoresFromDiskBitForBit(string model)
    {
        DiskWriteTests.Require();
        PrefixDiskModelTests.StableHeadRestoresFromDiskBitForBit(output, _dir, model, ComputeDevice.Cpu);
    }
}

/// <summary><see cref="PrefixDiskWriteTests"/> on the GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "DiskWrite")]
public sealed class PrefixDiskWriteGpuTests(ITestOutputHelper output) : IDisposable
{
    private readonly PrefixDiskDir _dir = new(nameof(PrefixDiskWriteGpuTests), PrefixDiskWriteTests.WriteCap);

    public void Dispose() => _dir.Dispose();

    [SkippableTheory]
    [InlineData(nameof(TestModels.Qwen3_06B))]
    [InlineData(nameof(TestModels.Qwen25_05B))]
    [InlineData(nameof(TestModels.Llama32_1B))]
    [InlineData(nameof(TestModels.Granite42_3B))]
    [InlineData(nameof(TestModels.Qwen35_08B))]
    [InlineData(nameof(TestModels.Qwen4Wide))]
    public void AStableHeadRestoresFromDiskBitForBit(string model)
    {
        DiskWriteTests.Require();
        PrefixDiskModelTests.StableHeadRestoresFromDiskBitForBit(output, _dir, model, ComputeDevice.Gpu);
    }
}
