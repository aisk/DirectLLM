using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The prefill stream (<see cref="GpuLayerStream"/>) through the engine on Qwen3-0.6B with 8 of 28 layers
/// on the GPU: streamed batches at pos0 &gt; 0 after CPU decode, truncate and rewind, aborts mid-batch, device loss,
/// DirectML attention over the stream's KV buffer and a stream that fails to build. Each case is compared with the
/// same engine options and the stream off (the CPU layers prefill on the CPU), so a wrong KV write-back, a stale
/// staged part or a stale KV prefix shows up as an O(1) logit error, while the GPU-vs-CPU rounding of the streamed
/// layers stays far below it.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class PrefillStreamTests(GpuFixture gpu, ITestOutputHelper output)
{
    private const int GpuLayers = 8, Batch = 64;

    /// <summary>Largest |logit difference| allowed between a streamed and a CPU prefill past position 0 (measured
    /// on 0.6B: at most 0.5, the same as GPU layers vs CPU layers; a wrong KV row or stale weights give several
    /// units). Position 0 differs by up to ~4 between any GPU and CPU layers and is compared by its top token.</summary>
    private const float Tolerance = 1.0f;

    /// <summary>Largest |logit difference| between streamed layers and the same layers resident on the GPU
    /// (measured: 0.24; only the head and the KV round trip through the host differ).</summary>
    private const float GpuTolerance = 0.5f;

    private readonly List<string> _log = [];

    private Engine Load(PrefillStreamMode mode, int minTokens = 16, int context = 1024,
        bool dml = false, int dmlMinKeys = 0, int batch = Batch, int gpuLayers = GpuLayers)
    {
        gpu.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        var placement = new TuningOptions
        {
            GpuLayers = gpuLayers,
            PrefillStream = mode,
            PrefillStreamMinTokens = minTokens,
            DmlAttentionMinKeys = dmlMinKeys > 0 ? dmlMinKeys : new TuningOptions().DmlAttentionMinKeys,
        }.WithPrefillAttention(dml ? PrefillAttentionPath.Dml : PrefillAttentionPath.Own);
        Engine e = FixedVram.Load(TestModels.Qwen3_06B, new EngineOptions
        {
            Context = context,
            Device = ComputeDevice.Gpu,
            Log = s =>
            {
                lock (_log)
                {
                    _log.Add(s);
                }
            },
            Tuning = placement with { PrefillBatch = batch },
        });
        Assert.Equal(gpuLayers, e.Placement!.GpuLayers);
        return e;
    }

    private static GpuLayerStream? Stream(Engine e) => e.Model.Owned.OfType<GpuLayerStream>().SingleOrDefault();

    private List<int> Prompt(Engine e, int repeats) => e.Tokenizer.Encode(string.Join(" ",
        Enumerable.Range(0, repeats).Select(i => $"Paragraph {i}: the river carried {i * 7 % 13} boats past the old mill.")));

    private float Compare(float[] got, float[] expected, string what, float tolerance = Tolerance)
    {
        float max = MaxDiff(got, expected, 0, what);
        Check(max, what, tolerance);
        return max;
    }

    /// <summary>Largest |got - expected| from index <paramref name="from"/> on; fails on a NaN.</summary>
    private static float MaxDiff(float[] got, float[] expected, int from, string what)
    {
        Assert.Equal(expected.Length, got.Length);
        float max = 0;
        for (int i = from; i < got.Length; i++)
        {
            Assert.False(float.IsNaN(got[i]), $"{what}: NaN at {i}");
            max = Math.Max(max, MathF.Abs(got[i] - expected[i]));
        }
        return max;
    }

    private void Check(float max, string what, float tolerance)
    {
        output.WriteLine($"{what}: max |logit diff| {max:F4}");
        Assert.True(max < tolerance, $"{what}: max |logit diff| {max}");
    }

    private static int ArgMax(float[] v) => Array.IndexOf(v, v.Max());

    /// <summary>A multi-batch prompt (batches at pos0 0, 64, 128, ...), greedy decode on the CPU, then a second turn
    /// whose batches stream again at pos0 &gt; 0 over KV written by both the stream and the CPU: every position's
    /// logits match the stream-off engine, and the decoded tokens are the same.</summary>
    [SkippableFact]
    public void StreamedMultiBatchPrefillMatchesCpuPrefill()
    {
        using Engine on = Load(PrefillStreamMode.On);
        using Engine off = Load(PrefillStreamMode.Off);
        GpuLayerStream stream = Stream(on) ?? throw new Xunit.Sdk.XunitException("no stream");
        Assert.Null(Stream(off));
        List<int> prompt = Prompt(on, 30);
        Assert.InRange(prompt.Count, 4 * Batch + 1, 900);
        using Session a = on.CreateSession(), b = off.CreateSession();

        int vocab = on.Config.VocabSize;
        int[] tokens = prompt.ToArray();
        float[] lastRow = [];
        using (Engine allGpu = Load(PrefillStreamMode.Off, gpuLayers: 28))
        {
            using Session g = allGpu.CreateSession();
            // Two batches per call: the engines split them as one call would, and only 128 rows of logits per engine
            // are alive (the whole prompt is about 1.5 GB over the three).
            float cpuMax = 0, gpuMax = 0;
            for (int start = 0; start < tokens.Length; start += 2 * Batch)
            {
                int[] part = tokens[start..Math.Min(tokens.Length, start + 2 * Batch)];
                float[] la = a.EvalAll(part), lb = b.EvalAll(part), lg = g.EvalAll(part);
                if (start == 0)
                {
                    Assert.Equal(ArgMax(lb[..vocab]), ArgMax(la[..vocab]));
                }
                cpuMax = Math.Max(cpuMax, MaxDiff(la, lb, start == 0 ? vocab : 0, "stream vs CPU"));
                gpuMax = Math.Max(gpuMax, MaxDiff(la, lg, 0, "stream vs GPU"));
                lastRow = lb[^vocab..];
            }
            Check(cpuMax, $"{prompt.Count}-token prompt, positions 1+", Tolerance);
            Check(gpuMax, "vs all layers on the GPU, all positions", GpuTolerance);
        }
        int streamedLayers = 28 - GpuLayers;
        long batches = (prompt.Count + Batch - 1) / Batch;
        // The last batch may be under the 16-token minimum.
        Assert.InRange(stream.LayersStreamed, (batches - 1) * streamedLayers, batches * streamedLayers);

        // Greedy decode on the CPU layers (single tokens never stream); both engines get the same tokens.
        long before = stream.LayersStreamed;
        int token = ArgMax(lastRow);
        for (int step = 0; step < 4; step++)
        {
            float[] da = a.Eval([token]), db = b.Eval([token]);
            Compare(da, db, $"decode step {step}");
            token = ArgMax(db);
        }
        Assert.Equal(before, stream.LayersStreamed);

        // A second turn after the decode: streamed at pos0 > 0 over host KV from the stream and the CPU.
        List<int> turn = Prompt(on, 4);
        Compare(a.EvalAll(turn.ToArray()), b.EvalAll(turn.ToArray()), $"second turn of {turn.Count} at {a.Kv.Length - turn.Count}");
        Assert.True(stream.LayersStreamed > before);
    }

    /// <summary>Sync to a shorter prompt that shares a prefix (truncate), then to a longer one (rewind past the old
    /// end): the streamed batches start at the common prefix and read its KV back from the host caches.</summary>
    [SkippableFact]
    public void TruncateAndRewindStreamFromTheCommonPrefix()
    {
        using Engine on = Load(PrefillStreamMode.On);
        using Engine off = Load(PrefillStreamMode.Off);
        List<int> full = Prompt(on, 24);
        using Session a = on.CreateSession(), b = off.CreateSession();
        a.Sync(full, out _);

        // Truncate to 100 tokens plus a different 60-token tail.
        List<int> other = [.. full.Take(100), .. Prompt(on, 5).Take(60)];
        float[] got = a.Sync(other, out int reused);
        Assert.Equal(100, reused);
        Compare(got, b.Sync(other, out _), "after truncate to 100");

        // Back to the full prompt: the tail streams from 100 again (its old rows were overwritten).
        got = a.Sync(full, out reused);
        Assert.Equal(100, reused);
        using Session fresh = off.CreateSession();
        Compare(got, fresh.Sync(full, out _), "rewound to the full prompt");
    }

    /// <summary>An exception in the middle of a streamed batch (after some layers recorded copies and kernels):
    /// the pending GPU work is discarded, the stream forgets what it staged, the KV keeps the completed chunks,
    /// and the next prefill streams correctly again.</summary>
    [SkippableFact]
    public void AbortMidBatchDiscardsStagedState()
    {
        using Engine on = Load(PrefillStreamMode.On);
        using Engine off = Load(PrefillStreamMode.Off);
        GpuLayerStream stream = Stream(on)!;
        List<int> prompt = Prompt(on, 16);
        Assert.True(prompt.Count > 2 * Batch);
        using Session a = on.CreateSession();

        int layerCalls = 0;
        on.Model.Trace = (name, _) =>
        {
            // Second chunk, after the FFN of the 13th layer (8 GPU + 5 streamed layers into it).
            if (name.StartsWith("l_out-", StringComparison.Ordinal) && ++layerCalls == 28 + 13)
            {
                throw new InvalidOperationException("abort for the test");
            }
        };
        Assert.Throws<InvalidOperationException>(() => a.Sync(prompt, out _));
        on.Model.Trace = null;
        Assert.Equal(Batch, a.Kv.Length); // the first chunk completed
        Assert.Equal(prompt.Take(Batch), a.Tokens);

        float[] got = a.Sync(prompt, out int reused);
        Assert.Equal(Batch, reused);
        using Session b = off.CreateSession();
        Compare(got, b.Sync(prompt, out _), "after an abort mid-batch");
        Assert.True(stream.LayersStreamed > 0);
    }

    /// <summary>Device loss during a session with a stream: the next request rebuilds the model with a new stream,
    /// re-prefills through it and gives the logits from before the loss.</summary>
    [SkippableFact]
    public void DeviceLossRebuildsTheStream()
    {
        using Engine on = Load(PrefillStreamMode.On);
        GpuLayerStream before = Stream(on)!;
        using Session s = on.CreateSession();
        List<int> prompt = Prompt(on, 10);
        float[] logits = s.Sync(prompt, out _);
        Assert.True(before.LayersStreamed > 0);

        Assert.True(on.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Sync([.. prompt, 12095], out _));
        float[] again = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(1, on.Recoveries);
        GpuLayerStream after = Stream(on) ?? throw new Xunit.Sdk.XunitException("recovery built no stream");
        Assert.NotSame(before, after);
        Assert.True(after.LayersStreamed > 0);
        float diff = logits.Zip(again).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| before/after recovery: {diff}");
        Assert.True(diff < 1e-3f, $"{diff}");
    }

    /// <summary>Streamed layers whose batches reach the DirectML key threshold run DirectML attention over the
    /// stream's VRAM KV buffer (padded slots zeroed like a GPU layer's), and match the CPU.</summary>
    [SkippableFact]
    public void DmlAttentionRunsOverTheStreamKv()
    {
        // 128-token batches: DirectML needs at least 128 query rows at its smallest key bucket.
        using Engine on = Load(PrefillStreamMode.On, context: 2048, dml: true, dmlMinKeys: 64, batch: 128);
        Skip.If(on.Placement?.DmlAttention == false, on.Placement?.DmlAttentionText);
        using Engine off = Load(PrefillStreamMode.Off, context: 2048, batch: 128);
        DmlAttention dml = on.Model.Owned.OfType<GpuBackend>().Single().Kernels.DmlAttention!;
        List<int> prompt = Prompt(on, 20);
        using Session a = on.CreateSession(), b = off.CreateSession();
        long passes = dml.Passes;
        Compare(a.Sync(prompt, out _), b.Sync(prompt, out _), "DirectML attention over the stream KV");
        // Every full 128-token batch reaches 64 keys, in the GPU layers and the streamed ones.
        Assert.True(prompt.Count >= 256, $"{prompt.Count}");
        Assert.True(dml.Passes - passes >= 2 * 28, $"{dml.Passes - passes} passes");
        Assert.DoesNotContain(_log, l => l.Contains("DirectML") && l.Contains("warning"));
    }

    /// <summary>Shrink level 3 through the governor's items: the prefill stream and the DirectML attention reservation
    /// released between turns (the CPU layers prefill on the CPU, attention on the own kernel), then restored (both
    /// run again). Every turn matches the stream-off engine, and the VRAM comes and goes with them.</summary>
    [SkippableFact]
    public void ReleasedReservationsRunWithoutThemAndRestoredOnesRunAgain()
    {
        using Engine on = Load(PrefillStreamMode.On, context: 2048, dml: true, dmlMinKeys: 64, batch: 128);
        Skip.If(on.Placement?.DmlAttention == false, on.Placement?.DmlAttentionText);
        using Engine off = Load(PrefillStreamMode.Off, context: 2048, batch: 128);
        GpuLayerStream stream = Stream(on) ?? throw new Xunit.Sdk.XunitException("no stream");
        GpuKernels kernels = on.Model.Owned.OfType<GpuBackend>().Single().Kernels;
        Runtime.Memory.IElasticMemory[] reservations = on.Model.Memory!.Items.Where(i => i.Optional).ToArray();
        Assert.Equal(["DirectML attention", "prefill stream"], reservations.Select(i => i.Name).Order());
        List<int> prompt = Prompt(on, 20);
        int third = prompt.Count / 3;
        using Session a = on.CreateSession(), b = off.CreateSession();

        Compare(a.Sync(prompt[..third], out _), b.Sync(prompt[..third], out _), "held");
        long streamed = stream.LayersStreamed;
        ulong vram;
        using (on.Gate.Enter())
        {
            vram = on.Model.Owned.OfType<GpuBackend>().Single().Device.AllocatedBytes(GpuBufferKind.Device);
            foreach (Runtime.Memory.IElasticMemory r in reservations)
            {
                Assert.True(r.Shrink(r.Bytes, "test") > 0, r.Name);
                Assert.Equal(0, r.LiveUnits);
            }
            Assert.Null(kernels.DmlAttention);
            Assert.True(stream.Released);
        }
        Compare(a.Sync(prompt[..(2 * third)], out _), b.Sync(prompt[..(2 * third)], out _), "released");
        Assert.Equal(streamed, stream.LayersStreamed);
        using (on.Gate.Enter())
        {
            ulong released = on.Model.Owned.OfType<GpuBackend>().Single().Device.AllocatedBytes(GpuBufferKind.Device);
            output.WriteLine($"device buffers {vram >> 20} MiB held, {released >> 20} MiB released");
            Assert.True(released < vram);
            foreach (Runtime.Memory.IElasticMemory r in reservations)
            {
                Runtime.Memory.ElasticGrow g = r.Grow();
                Assert.True(g.Bytes > 0, $"{r.Name}: {g.Failure}");
            }
        }
        DmlAttention dml = kernels.DmlAttention!;
        long passes = dml.Passes;
        Compare(a.Sync(prompt, out _), b.Sync(prompt, out _), "restored");
        Assert.True(stream.LayersStreamed > streamed);
        Assert.True(dml.Passes > passes);
        Assert.DoesNotContain(_log, l => l.Contains("DirectML") && l.Contains("warning"));
    }

    /// <summary>A stream that cannot be built drops only the stream, with one warning: the GPU layers stay, the CPU
    /// layers prefill on the CPU, and the logits are the stream-off ones.</summary>
    [SkippableFact]
    public void StreamBuildFailureDropsOnlyTheStream()
    {
        Engine on;
        ModelBuilder.FailStreamForTest.Value = true;
        try
        {
            on = Load(PrefillStreamMode.On);
        }
        finally
        {
            ModelBuilder.FailStreamForTest.Value = false;
        }
        using (on)
        {
            Assert.Equal(ComputeDevice.Gpu, on.Backend);
            Assert.Null(Stream(on));
            Assert.Single(_log, l => l.Contains("warning: prefill stream disabled"));
            using Engine off = Load(PrefillStreamMode.Off);
            List<int> prompt = Prompt(on, 6);
            using Session a = on.CreateSession(), b = off.CreateSession();
            float[] got = a.Sync(prompt, out _), expected = b.Sync(prompt, out _);
            float diff = got.Zip(expected).Max(p => MathF.Abs(p.First - p.Second));
            Assert.True(diff < 1e-3f, $"{diff}");
        }
    }

    /// <summary>The cost model decides per batch: with the plan's rates, a 2-token batch never streams and the
    /// engine's per-batch decisions agree with the plan's.</summary>
    [SkippableFact]
    public void AutoDecidesPerBatchLikeThePlan()
    {
        using Engine auto = Load(PrefillStreamMode.Auto, minTokens: 0);
        GpuLayerStream? stream = Stream(auto);
        Skip.If(stream is null, "no stream reserved: " + string.Join("; ", auto.Placement!.Notes));
        StreamCostModel m = stream.Cost ?? throw new Xunit.Sdk.XunitException("no cost model");
        Assert.Same(auto.Placement!.StreamCost, m);
        using Session s = auto.CreateSession();
        int pos = 0;
        foreach (int n in new[] { 2, 16, 40, 64 })
        {
            long before = stream.LayersStreamed;
            s.Eval(Prompt(auto, 8).Take(n).ToArray());
            bool streamed = stream.LayersStreamed > before;
            output.WriteLine($"batch {n} at {pos}: {(streamed ? "GPU" : "CPU")} (est. {m.StreamSeconds(n, pos) * 1e3:F2} vs " +
                             $"{m.CpuSeconds(n, pos) * 1e3:F2} ms per layer)");
            Assert.Equal(m.Streams(n, pos), streamed);
            pos += n;
        }
        Assert.False(m.Streams(2, 0));
    }
}

/// <summary>Prefill-only expert slots at run time on Qwen3-30B-A3B with <c>--experts cpu</c>: prefill batches look
/// experts up in the VRAM slots (uploading misses) and run the grouped GEMM, decode computes every expert on the
/// CPU without touching the slots, and the logits match the same engine without slots (<c>--prefill-miss cpu</c>).</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Slow")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen3)]
public class PrefillExpertSlotTests(GpuFixture gpu, ITestOutputHelper output)
{
    private static Engine Load(ExpertMissPolicy prefillMiss) => BigEngines.Load(TestModels.Qwen3_30B_A3B, new EngineOptions
    {
        Context = 1024,
        Device = ComputeDevice.Gpu,
        Log = _ => { },
        Tuning = new TuningOptions { ExpertMode = ExpertMode.Cpu, PrefillMissPolicy = prefillMiss, PrefillBatch = 256 },
    });

    [SkippableFact]
    public void ForcedCpuExpertsPrefillThroughTheSlots()
    {
        Slow.Require();
        gpu.Require();
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        float[] withSlots, withoutSlots;
        List<int> prompt;
        int next;
        using (Engine e = Load(ExpertMissPolicy.Upload))
        {
            PlacementPlan p = e.Placement!;
            output.WriteLine(p.ToString());
            Assert.Equal(ExpertMode.Cpu, p.ExpertMode);
            Assert.True(p.PrefillExpertSlots >= PlacementSolver.MinSlots(e.Config), $"{p.PrefillExpertSlots} slots");
            prompt = e.Tokenizer.Encode(string.Join(" ", Enumerable.Range(0, 20).Select(i => $"Item {i}: a lamp, a desk and {i} books.")));
            using Session s = e.CreateSession();
            ExpertStatsSnapshot s0 = e.ExpertStats!.Value;
            withSlots = s.Sync(prompt, out _);
            ExpertStatsSnapshot s1 = e.ExpertStats!.Value;
            ExpertStatsSnapshot prefill = s1 - s0;
            output.WriteLine($"prefill: {prefill}");
            Assert.True(prefill.Hits + prefill.Misses > 0, "prefill did not use the slots");
            Assert.True(prefill.UploadedBytes > 0);
            next = Array.IndexOf(withSlots, withSlots.Max());
            s.Eval([next]);
            ExpertStatsSnapshot decode = e.ExpertStats!.Value - s1;
            output.WriteLine($"decode: {decode}");
            Assert.Equal(0, decode.Hits + decode.Misses);
            Assert.True(decode.CpuExperts > 0);
        }
        using (Engine e = Load(ExpertMissPolicy.Cpu))
        {
            Assert.Equal(0, e.Placement!.PrefillExpertSlots);
            using Session s = e.CreateSession();
            withoutSlots = s.Sync(prompt, out _);
        }
        float diff = withSlots.Zip(withoutSlots).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| slots vs CPU experts: {diff}");
        Assert.Equal(Array.IndexOf(withoutSlots, withoutSlots.Max()), next);
        Assert.True(diff < 1.5f, $"{diff}");
    }
}
