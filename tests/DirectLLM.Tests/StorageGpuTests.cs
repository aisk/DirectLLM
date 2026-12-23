using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The GPU MoE block reading its misses and uploads from the host arena, against the CPU block.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class StorageGpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(ExpertMissPolicy.Cpu, 16)]
    [InlineData(ExpertMissPolicy.Upload, 16)]
    [InlineData(ExpertMissPolicy.Upload, 64)]
    public void GpuMoeFromArenaMatchesCpu(Enum policyArg, int slots)
    {
        ExpertMissPolicy policy = (ExpertMissPolicy)policyArg;
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var store = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c) + 16,
            Prefetch = PrefetchMode.On,
        }, cpu: cpu, routerInput: ModelArchitectures.Of(c).CreateRouterInput(f, c));
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = slots,
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
        }, 4, store, store.RouterInput);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        foreach (int layer in new[] { 0, 1, 3 })
        {
            using var gpuMoe = GpuPreNormBlock.Moe(gpu, shared, f, layer);
            using var cpuMoe = CpuPreNormBlock.Moe(cpu, f, layer);
            foreach ((int n, int seed) in new[] { (1, 1), (1, 1), (1, 2), (20, 3), (3, 4) })
            {
                HiddenState hc = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                HiddenState hg = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                float[] x0 = hc.Span.ToArray();
                cpuMoe.Run(hc, ctx);
                gpuMoe.Run(hg, ctx);
                float[] dc = hc.Span.ToArray(), dg = hg.Span.ToArray();
                for (int i = 0; i < x0.Length; i++)
                {
                    dc[i] -= x0[i];
                    dg[i] -= x0[i];
                }
                double err = ErrorMetrics.L2Rel(dg, dc);
                output.WriteLine($"{policy} slots {slots}, layer {layer}, n {n}: rel err {err:E2}");
                Assert.True(err < 3e-2, $"layer {layer}, n {n}: rel err {err}");
            }
        }
        shared.CommitUploads(wait: true);
        gpu.Device.Flush("test");
        store.WaitForPrefetches();
        ExpertStatsSnapshot s = shared.Stats.Snapshot();
        output.WriteLine(s.ToString());
        Assert.True(s.ArenaEnabled && s.ArenaMisses > 0);
        Assert.Equal(store.Arena.Used, store.Arena.LruOrder().Length); // no pins leaked (incl. background uploads)
    }

    /// <summary>A prefill batch whose second window of arena reads fails, after the experts of the first were uploaded: those
    /// stay cached, the ones without a copy leave the cache, no pin is leaked, and the next batch gives the output of a
    /// fresh cache.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFailedArenaReadLeavesOnlyCopiedExperts(bool copyQueue)
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var store = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c) + 16,
            Prefetch = PrefetchMode.Off,
        }, cpu: cpu);
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = 64,
            CopyQueue = copyQueue,
            PrefillPassExperts = 3,
        }, 4, store, null);
        using var block = GpuPreNormBlock.Moe(gpu, shared, f, 1);
        using var kv = new KvCache([], 0);
        float[] Run()
        {
            HiddenState h = RandomHidden(30, c.EmbeddingLength, 9);
            block.Run(h, new BlockContext(0, kv, default));
            return h.Span.ToArray();
        }
        float[] expected = Run();
        ExpertSlotLru lru = shared.Cache!.LruFor(1, out _, out _);
        int all = lru.Used;
        Skip.If(all <= GpuMoeBody.UploadWindow, $"{all} experts are one window");
        shared.ResetCache();
        device.Flush("test");
        store.Arena.Clear();
        ExpertCopyStream stream = shared.Uploader!.Stream;
        bool uploading = false;
        stream.BeforePiece = _ => Volatile.Write(ref uploading, true);
        store.Reader.ReadFault = (_, _, _, _) => Volatile.Read(ref uploading) ? ExpertFileReaderTests.Injected() : null;
        try
        {
            Assert.Throws<IOException>(() => Run());
        }
        finally
        {
            stream.BeforePiece = null;
            store.Reader.ReadFault = null;
        }
        output.WriteLine($"{lru.Used} of {all} experts left");
        Assert.InRange(lru.Used, 1, all - 1);
        Assert.Equal(0, store.Arena.TotalPins);
        gpu.AbortForward();
        Assert.Equal(expected, Run());
        Assert.Equal(all, lru.Used);
    }

    /// <summary>Device loss on an engine whose experts come from the host arena: recovery disposes the old store
    /// (reader threads, arena memory) and builds a new one, and decoding continues with the same result. Slow (a
    /// whole 18 GB engine, twice): set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [Trait("Category", "Model")]
    [SkippableFact]
    [Trait("Category", "Huge")]
    [Trait(HugeModel.Trait, HugeModel.Qwen3)]
    public unsafe void DeviceLossRecoveryRebuildsTheArena()
    {
        Slow.Require();
        fixture.Require();
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        var logs = new List<string>();
        using Engine engine = BigEngines.Load(TestModels.Qwen3_30B_A3B, new EngineOptions
        {
            Context = 256,
            Device = ComputeDevice.Gpu,
            Log = s =>
            {
                lock (logs)
                {
                    logs.Add(s);
                }
            },
            Debug = new DebugOptions { GpuLayers = 8, ExpertArena = 4L << 30, PrefillBatch = 64 },
        });
        ExpertStore before = engine.Model.Owned.OfType<ExpertStore>().Single();
        output.WriteLine(engine.DeviceSummary);
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] first = s.Sync(prompt, out _);

        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Eval([12095]));
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(1, engine.Recoveries);
        Assert.True(before.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => before.Arena.Slot(0));
        ExpertStore now = engine.Model.Owned.OfType<ExpertStore>().Single();
        Assert.NotSame(before, now);
        Assert.Equal(0, now.Arena.TotalPins);
        Assert.Equal(Array.IndexOf(first, first.Max()), Array.IndexOf(after, after.Max()));
        float diff = first.Zip(after).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| before/after recovery: {diff}");
        Assert.True(diff < 1e-2f, $"{diff}");
    }
}
