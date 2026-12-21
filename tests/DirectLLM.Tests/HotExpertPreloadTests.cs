using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The hot-expert preload on the GPU: <see cref="HotExpertPreload.Step"/> fills free slots in the list's
/// order with the experts' bytes and never evicts, and an engine writes its list at unload and preloads it after the
/// next load.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class HotExpertPreloadTests(GpuFixture fixture, ITestOutputHelper output)
{
    private static void RunPreload(GpuMoeShared moe, IReadOnlyList<HotExpert> list)
    {
        int next = 0;
        for (int steps = 0; moe.Preload!.Step(list, ref next); steps++)
        {
            Assert.True(steps < 10_000, "the preload does not end");
            moe.Uploader!.WhenCopied().Wait();
        }
    }

    [SkippableFact]
    public unsafe void PreloadFillsFreeSlotsInListOrderAndNeverEvicts()
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        const int slots = 24;
        using var moe = new GpuMoeShared(gpu, cpu, f,
            new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = slots, PerLayerCache = false }, c.LayerCount);
        Assert.True(moe.KeepsHotExperts);
        int nExp = c.ExpertCount;
        // A forward pass used one expert already: the preload goes behind it and keeps it.
        Assert.True(moe.AllocateSlot(0, 0) >= 0);
        var list = Enumerable.Range(0, slots + 10)
            .Select(i => new HotExpert(i % c.LayerCount, (i * 7 + 1) % nExp)).Distinct().ToList();
        list.Add(new HotExpert(0, 0)); // cached already: skipped
        RunPreload(moe, list);

        Assert.Equal(slots - 1, moe.Preload!.Experts);
        List<HotExpert> hot = moe.Preload!.HotExperts();
        Assert.Equal([new HotExpert(0, 0), .. list.Take(slots - 1)], hot);
        ExpertSlotLru lru = moe.Cache!.LruFor(0, out _, out _);
        Assert.Equal(0, lru.Evictions);
        moe.EnsureMapValid();
        device.Flush();
        uint[] map = device.Readback<uint>(moe.SlotMap!, c.LayerCount * nExp);
        foreach (HotExpert h in hot)
        {
            int slot = moe.Cache.LruFor(h.Layer, out int slotBase, out int keyBase).Find(keyBase + h.Expert) + slotBase;
            Assert.Equal((uint)slot, map[h.Layer * nExp + h.Expert]);
        }
        // The slots hold the experts' bytes, [gate | up | down] as in the file.
        foreach (HotExpert h in list.Take(3))
        {
            var experts = new MmapExpertWeights(f, h.Layer, c.EmbeddingLength, c.ExpertFeedForwardLength, nExp);
            ExpertWeights w = experts.Get(h.Expert);
            int slot = lru.Find(h.Layer * nExp + h.Expert);
            using GpuBuffer copy = device.CreateBuffer((ulong)w.Bytes, GpuBufferKind.Device, "copy");
            device.Copy(copy.Slice(0, (ulong)w.Bytes), moe.Cache.SlotRange(slot).Slice(0, (ulong)w.Bytes));
            device.Flush();
            byte[] got = device.Readback<byte>(copy, (int)w.Bytes);
            Assert.True(new ReadOnlySpan<byte>(w.Gate.Data, (int)w.Gate.ByteSize).SequenceEqual(got.AsSpan(0, (int)w.Gate.ByteSize)));
            Assert.True(new ReadOnlySpan<byte>(w.Down.Data, (int)w.Down.ByteSize)
                .SequenceEqual(got.AsSpan((int)(w.Gate.ByteSize + w.Up.ByteSize))));
        }
        // Full: another preload adds nothing.
        RunPreload(moe, [new HotExpert(1, nExp - 1), new HotExpert(2, nExp - 2)]);
        Assert.Equal(slots - 1, moe.Preload!.Experts);
    }

    [SkippableFact]
    public async Task AnEngineKeepsItsListAndPreloadsItAfterTheNextLoad()
    {
        fixture.Require();
        string dir = Path.Combine(Path.GetTempPath(), "dllm-hot-" + Guid.NewGuid().ToString("N"));
        var log = new List<string>();
        EngineOptions options = new()
        {
            Device = ComputeDevice.Gpu,
            Context = 256,
            Threads = 4,
            Mmproj = EngineOptions.NoMmproj,
            CacheDirectory = dir,
            Log = line =>
            {
                lock (log)
                {
                    log.Add(line);
                }
            },
            Tuning = DebugKeys.Apply(["experts=cache", "expert-slots=32"]),
        };
        try
        {
            string path;
            using (Engine engine = Engine.Load(SyntheticModels.Qwen3Moe, options))
            {
                path = engine.HotExpertPath!;
                Assert.NotNull(path);
                using Session s = engine.CreateSession();
                s.Eval(Enumerable.Range(1, 40).ToArray());
                for (int i = 0; i < 8; i++)
                {
                    s.Eval([3 + i]);
                }
            }
            Assert.True(File.Exists(path));
            using (Engine engine = Engine.Load(SyntheticModels.Qwen3Moe, options))
            {
                await engine.HotExpertPreload.WaitAsync(TimeSpan.FromSeconds(30));
                lock (log)
                {
                    output.WriteLine(string.Join("\n", log.Where(l => l.Contains("experts:"))));
                    Assert.Contains(log, l => l.StartsWith("experts: preloaded", StringComparison.Ordinal));
                }
                // The model works on the preloaded cache.
                using Session s = engine.CreateSession();
                s.Eval(Enumerable.Range(1, 8).ToArray());
            }
            // Off: no list is read or written.
            File.Delete(path);
            using (Engine engine = Engine.Load(SyntheticModels.Qwen3Moe, options with { PreloadHotExperts = false }))
            {
                Assert.Null(engine.HotExpertPath);
                using Session s = engine.CreateSession();
                s.Eval([1, 2, 3]);
            }
            Assert.False(File.Exists(path));
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }
}
