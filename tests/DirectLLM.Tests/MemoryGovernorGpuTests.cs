using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The memory governor on the GPU: the read probe, the machine probe's signals, an engine whose expert cache
/// shrinks between decode steps (its logits must stay with the cache-less run's), and the load back-off.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class MemoryGovernorGpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    [SkippableFact]
    public void ReadProbeSeesVramAtVramSpeed()
    {
        GpuDevice device = fixture.Require();
        using GpuBuffer a = device.CreateBuffer(64UL << 20, GpuBufferKind.Device, "probe-a");
        using GpuBuffer b = device.CreateBuffer(40UL << 20, GpuBufferKind.Device, "probe-b");
        using GpuBuffer small = device.CreateBuffer(1UL << 20, GpuBufferKind.Device, "probe-small");
        using var probe = new ResidencyProbe(device);
        double[] bw = probe.MeasureReadBandwidth([a, b, small]);
        output.WriteLine(string.Join(" ", bw.Select(x => $"{x / 1e9:F0} GB/s")));
        // An integrated GPU's device memory is system memory: only that the probe reads it at all.
        double floor = device.IsUma ? 0 : ResidencyProbe.MaxSystemMemoryBandwidth;
        Assert.True(bw[0] > floor, $"{bw[0] / 1e9:F0} GB/s");
        Assert.True(bw[1] > floor, $"{bw[1] / 1e9:F0} GB/s");
        Assert.True(bw[2] > 0);
    }

    [SkippableFact]
    public void MachineProbeReadsDxgiPdhAndRam()
    {
        GpuDevice device = fixture.Require();
        using var probe = new WindowsMemoryProbe(device, background: false);
        MemorySnapshot s = probe.Sample();
        output.WriteLine(probe.Sources);
        output.WriteLine(s.Describe());
        Assert.True(s.VramBudget > 0);
        Assert.True(s.RamTotal > 0 && s.RamAvailable > 0 && s.CommitAvailable > 0 && s.WorkingSet > 0);
        Assert.Equal(device.DedicatedVideoMemory, s.AdapterDedicatedTotal);
        if (s.AdapterDedicatedUsed is { } used)
        {
            // An integrated GPU's buffers are shared memory: its small dedicated segment may be unused.
            Assert.InRange(used, device.IsUma ? 0UL : 1UL, device.DedicatedVideoMemory);
            Assert.NotNull(s.PhysicalFree);
        }
        if (s.KmtDemoted is not null)
        {
            Assert.Contains("D3DKMT", probe.Sources);
            Assert.NotNull(s.KmtUsage);
        }
    }

    /// <summary>Qwen3-30B-A3B with a 4-page expert cache, teacher-forced one token per step: two pages are dropped
    /// as demoted after step 24 (a scripted probe), the rest after step 40 (a release, as for a KV allocation). The
    /// logits of every segment must stay with the run whose experts never use a cache (CPU experts), as closely as the
    /// full cache does; KV length and recurrent state are untouched.</summary>
    [Trait("Category", "Model")]
    [Trait("Category", "Slow")]
    [Trait("Category", "Huge")]
    [Trait(HugeModel.Trait, HugeModel.Qwen3)]
    [SkippableFact]
    public void ShrinkingAndGrowingTheCacheMidSessionMatchesTheCachelessRun()
    {
        Slow.Require();
        fixture.Require();
        string path = TestModels.Require(TestModels.Qwen3_30B_A3B);
        const int prefill = 16, steps = 56;
        var log = new List<string>();
        var options = new EngineOptions { Context = 256, Device = ComputeDevice.Gpu, Log = log.Add };
        float[][] reference;
        int[] tokens;
        using (Engine cpu = BigEngines.Load(path, options with { Debug = options.Debug with { ExpertMode = ExpertMode.Cpu } }))
        {
            tokens = cpu.Tokenizer.Encode(
                "The history of memory management in operating systems begins with fixed partitions, moves through " +
                "paging and segmentation, and arrives at virtual memory with demand paging, where the working set of " +
                "a program decides what stays resident and what is written to the backing store when memory is short. " +
                "Later systems added memory-mapped files, copy-on-write sharing between processes, and compressed " +
                "stores, so that a page evicted under pressure can come back quickly when the program touches it again.",
                parseSpecial: false, addBos: false).Take(prefill + steps).ToArray();
            Assert.Equal(prefill + steps, tokens.Length);
            reference = Run(cpu, tokens, prefill, _ => { });
        }
        using Engine cached = BigEngines.Load(path, options with
        {
            Debug = options.Debug with { ExpertMode = ExpertMode.Cache, MaxExpertSlots = 1100 },
        });
        MemoryGovernor governor = cached.Model.Memory!;
        // With the card held by another process's model, the plan also keeps experts in a host arena (a second
        // governor item); this test is about the GPU cache alone. The 30B model is too big to pin the memory figures
        // (FixedVram) and still allocate.
        Skip.If(governor.Items.Any(i => i is Storage.ExpertArenaMemory),
            $"the free VRAM put experts in a host arena as well: {cached.DeviceSummary}");
        var cache = Assert.IsType<GpuExpertCacheMemory>(Assert.Single(governor.Items));
        Assert.Equal(4, cache.Units);
        Assert.Equal(4, cache.LiveUnits);
        float[][] got = Run(cached, tokens, prefill, step =>
        {
            using (cached.Gate.Enter())
            {
                if (step == 24)
                {
                    cache.FakeBandwidth = i => i is 1 or 3 ? 10e9 : 400e9;
                    ulong released = governor.Verify("test");
                    Assert.True(released > (3UL << 28), $"{released} bytes released");
                    cache.FakeBandwidth = null;
                    Assert.Equal(2, cache.LiveUnits);
                }
                else if (step == 40)
                {
                    Assert.True(governor.Release(ulong.MaxValue, "test") > 0);
                    Assert.Equal(0, cache.LiveUnits);
                }
                else if (step == 48)
                {
                    cache.FakeBandwidth = _ => 400e9;
                    ElasticGrow grown = cache.Grow();
                    cache.FakeBandwidth = null;
                    Assert.True(grown.Bytes > 0, grown.Failure);
                    Assert.Equal(0, grown.First);
                    Assert.Equal(grown.Count, cache.LiveUnits);
                }
            }
        });
        int vocab = cached.Config.VocabSize;
        var segments = new[] { (From: 0, To: 24 - prefill), (From: 24 - prefill, To: 40 - prefill), (From: 40 - prefill, To: 48 - prefill),
            (From: 48 - prefill, To: steps) };
        foreach ((int from, int to) in segments)
        {
            var d = new LogitsDiff(vocab);
            for (int i = from; i < to; i++)
            {
                d.Add(reference[i], got[i]);
            }
            output.WriteLine($"steps {from + prefill}..{to + prefill}: top-1 {d.Top1:P0}, mean KL {d.MeanKl:E2}, max KL {d.MaxKl:E2}");
            Assert.True(d.Top1 >= 0.9, $"steps {from + prefill}..{to + prefill}: top-1 {d.Top1:P0}");
            Assert.True(d.MeanKl < 1e-2, $"steps {from + prefill}..{to + prefill}: mean KL {d.MeanKl}");
        }
        Assert.Contains(log, l => l.Contains("dropped expert cache pages 1,3"));
        MemoryStatus status = cached.MemoryStatus!;
        Assert.Equal(4, status.UnitsReleased);
        output.WriteLine(status.Describe());
    }

    /// <summary>Teacher-forced: the prompt's first <paramref name="prefill"/> tokens in one step, then one token per
    /// step; <paramref name="beforeStep"/> runs before each single-token step. Returns the logits of every
    /// single-token step.</summary>
    private static float[][] Run(Engine engine, int[] tokens, int prefill, Action<int> beforeStep)
    {
        using Session s = engine.CreateSession();
        s.Eval(tokens.AsSpan(0, prefill));
        var logits = new float[tokens.Length - prefill][];
        for (int i = prefill; i < tokens.Length; i++)
        {
            beforeStep(i);
            logits[i - prefill] = s.Eval(tokens.AsSpan(i, 1));
        }
        Assert.Equal(tokens.Length, s.Kv.Length);
        return logits;
    }

    /// <summary>A build whose allocation runs out of video memory is planned again one expert-cache page smaller.</summary>
    [Trait("Category", "Model")]
    [Trait("Category", "Slow")]
    [Trait("Category", "Huge")]
    [Trait(HugeModel.Trait, HugeModel.Qwen3)]
    [SkippableFact]
    public void LoadBacksOffAfterOutOfVideoMemory()
    {
        Slow.Require();
        fixture.Require();
        string path = TestModels.Require(TestModels.Qwen3_30B_A3B);
        var log = new List<string>();
        ModelBuilder.FailBuildsForTest.Value = 2;
        using Engine e = BigEngines.Load(path, new EngineOptions
        {
            Context = 256,
            Device = ComputeDevice.Gpu,
            Log = log.Add,
            Debug = new DebugOptions { ExpertMode = ExpertMode.Cache, MaxExpertSlots = 1100 },
        });
        foreach (string l in log.Where(l => l.Contains("retrying")))
        {
            output.WriteLine(l);
        }
        Assert.Equal(2, log.Count(l => l.Contains("out of video memory while loading")));
        Assert.Equal(ComputeDevice.Gpu, e.Backend);
        Assert.True(e.Placement!.ExpertSlots < 1100 - 600, $"{e.Placement.ExpertSlots} slots");
        using Session s = e.CreateSession();
        Assert.Equal(e.Config.VocabSize, s.Eval([1, 2, 3]).Length);
    }
}
