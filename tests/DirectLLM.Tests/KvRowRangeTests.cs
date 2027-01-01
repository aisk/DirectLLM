using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>A cache read and written a range of rows at a time (<see cref="IKvLayer.SaveRows"/>,
/// <see cref="IKvLayer.LoadRows"/>, <see cref="KvCache.Adopt"/>) against the whole of it, bit for bit, for every kind of
/// layer on one device.</summary>
public abstract class KvRowRangeChecks
{
    /// <summary>More than a GPU layer starts with (<see cref="KvCache.InitialPositions"/>), and not at a pool's end.</summary>
    private const int Length = 4501;

    private const int Capacity = 6000, Window = 48, Dim = 8, Ratio = 4;

    private static readonly Random s_random = new(7);

    public static TheoryData<string> Kinds => new() { "f16", "q8h+f16", "window", "qsa", "qsa-bare" };

    private static ModelConfig Config(string kind) => PlannerInputs.Dense8B().Config with
    {
        HeadDim = 64,
        HeadCountKv = 2,
        Kv = kind == "q8h+f16" ? new KvFormats(KvFormat.Q8Head(-1), KvFormat.F16) : KvFormats.F16,
        Qwen4 = new Qwen4Config
        {
            HcCount = 4, HcLowRank = 1, CompressRatios = [Ratio], CompressRatio = Ratio,
            IndexerHeads = 1, IndexerDim = Dim, IndexerTopK = 8,
        },
    };

    private protected abstract IKvLayer Plain(ModelConfig c, int capacity, KvWindow window);

    private protected abstract IKvLayer Qsa(ModelConfig c, int capacity, bool indexed);

    protected abstract EngineOptions Device { get; }

    private IKvLayer Create(string kind)
    {
        using var rows = new WindowRows(24, 8);
        ModelConfig c = Config(kind);
        return kind.StartsWith("qsa", StringComparison.Ordinal) ? Qsa(c, Capacity, indexed: kind == "qsa")
            : Plain(c, Capacity, new KvWindow(Capacity, kind == "window" ? Window : 0));
    }

    /// <summary>The rows [first, end) a layer of this kind could hold, random; the indexer keys are finite.</summary>
    private static KvLayerState Rows(string kind, int first, int end)
    {
        ModelConfig c = Config(kind);
        bool qsa = kind.StartsWith("qsa", StringComparison.Ordinal);
        return new KvLayerState
        {
            Start = first,
            Length = end,
            K = Bytes((end - first) * c.KRowBytes),
            V = Bytes((end - first) * c.VRowBytes),
            IndexRaw = qsa ? Halves((end - first) * Dim) : null,
            IndexPooled = qsa ? Halves((end / Ratio - first / Ratio) * Dim) : null,
        };

        static byte[] Bytes(int n)
        {
            var b = new byte[n];
            s_random.NextBytes(b);
            return b;
        }

        static ushort[] Halves(int n) => Enumerable.Range(0, n).Select(_ => (ushort)s_random.Next(1, 30000)).ToArray();
    }

    private static void Same(KvLayerState expected, KvLayerState actual)
    {
        Assert.Equal((expected.Start, expected.Length, expected.MinLength), (actual.Start, actual.Length, actual.MinLength));
        Assert.Equal(expected.K, actual.K);
        Assert.Equal(expected.V, actual.V);
        Assert.Equal(expected.IndexRaw, actual.IndexRaw);
        Assert.Equal(expected.IndexPooled, actual.IndexPooled);
    }

    /// <summary>Ranges of whole blocks with a partial last one, as the disk tier cuts them, and ranges that cut pools.</summary>
    [SkippableTheory]
    [MemberData(nameof(Kinds))]
    public void RangesHoldTheRowsOfAWholeSave(string kind)
    {
        using IKvLayer layer = Create(kind);
        layer.Load(Rows(kind, 0, Length));
        KvLayerState whole = layer.Save(Length);
        Assert.Equal(kind == "window", whole.Start > 0);
        Assert.Equal(kind == "qsa-bare", whole.IndexPooled?.All(x => x == 0) == true);
        foreach (int step in kind == "window" ? [16, 7] : new[] { 1024, 701 })
        {
            List<int> cuts = [.. Enumerable.Range(0, Length).Select(i => whole.Start + i * step).TakeWhile(p => p < Length), Length];
            var ranges = cuts.Zip(cuts.Skip(1), (first, end) => layer.SaveRows(first, end)).ToList();
            Same(whole, new KvLayerState
            {
                Start = whole.Start,
                Length = Length,
                MinLength = ranges[0].MinLength,
                K = [.. ranges.SelectMany(r => r.K!)],
                V = [.. ranges.SelectMany(r => r.V!)],
                IndexRaw = whole.IndexRaw is null ? null : [.. ranges.SelectMany(r => r.IndexRaw!)],
                IndexPooled = whole.IndexPooled is null ? null : [.. ranges.SelectMany(r => r.IndexPooled!)],
            });

            // Other rows in every place, then each range back in its own.
            layer.LoadRows(Rows(kind, whole.Start, Length));
            if (kind != "qsa-bare")
            {
                Assert.NotEqual(whole.K, layer.Save(Length).K);
            }
            foreach (KvLayerState r in Enumerable.Reverse(ranges))
            {
                layer.LoadRows(r);
            }
            Same(whole, layer.Save(Length));
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Kinds))]
    public void ARangeOfTheSameSizeReusesTheArrays(string kind)
    {
        using IKvLayer layer = Create(kind);
        layer.Load(Rows(kind, 0, Length));
        int at = Length - 64;
        KvLayerState first = layer.SaveRows(at, at + 32), expected = layer.SaveRows(at + 32, at + 64);
        KvLayerState second = layer.SaveRows(at + 32, at + 64, first), shorter = layer.SaveRows(at + 32, at + 40, second);
        Same(layer.SaveRows(at + 32, at + 40), shorter);
        Same(expected, second);
        Assert.Same(first.K, second.K);
        Assert.Same(first.V, second.V);
        Assert.Same(first.IndexRaw, second.IndexRaw);
        Assert.Same(first.IndexPooled, second.IndexPooled);
    }

    /// <summary>Rows the storage does not have: below a window's first, past the end, and of another shape.</summary>
    [SkippableTheory]
    [MemberData(nameof(Kinds))]
    public void ARangeOutsideTheStorageIsRejected(string kind)
    {
        using IKvLayer layer = Create(kind);
        layer.Load(Rows(kind, 0, Length));
        int origin = layer.Origin;
        Assert.Throws<InvalidOperationException>(() => layer.SaveRows(origin - 4, Length));
        Assert.Throws<InvalidOperationException>(() => layer.SaveRows(origin, Capacity + 1));
        Assert.Throws<InvalidOperationException>(() => layer.LoadRows(Rows(kind, Capacity - 8, Capacity + 8)));
        KvLayerState rows = Rows(kind, origin, origin + 8);
        Assert.Throws<InvalidOperationException>(() =>
            layer.LoadRows(new KvLayerState { Start = origin, Length = origin + 9, K = rows.K, V = rows.V, IndexRaw = rows.IndexRaw, IndexPooled = rows.IndexPooled }));
    }

    [SkippableTheory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    [InlineData("muse-glimmer")]
    public void ACacheReadInRangesContinuesTheSame(string model) => Continues(SyntheticModels.All[model](), 600, 512);

    /// <summary>Ranges longer than a sliding-window layer's storage: it keeps the newest rows of one range, and refuses a range
    /// that needs rows of the one before.</summary>
    [SkippableFact]
    public void AWindowTakesTheNewestRowsOfOneRangeOnly()
    {
        using IKvLayer expected = Create("window"), layer = Create("window"), refused = Create("window");
        KvLayerState all = Rows("window", 0, Length);
        expected.Load(all);
        layer.LoadRows(all);
        Same(expected.Save(Length), layer.Save(Length));
        int half = Length - Window / 2;
        ModelConfig c = Config("window");
        KvLayerState Part(int first, int end) => new()
        {
            Start = first, Length = end, K = all.K![(first * c.KRowBytes)..(end * c.KRowBytes)], V = all.V![(first * c.VRowBytes)..(end * c.VRowBytes)],
        };
        refused.LoadRows(Part(0, half));
        int origin = refused.Origin;
        // Within the gap the next rows fit beside the others; past it they would have to move.
        Assert.Throws<InvalidOperationException>(() => refused.LoadRows(Part(half, Length)));
        Assert.Equal(origin, refused.Origin);
    }

    /// <summary>More positions than a GPU layer starts with: the cache grows before the rows are loaded (a small step, as
    /// the synthetic models end at 4096 positions).</summary>
    [SkippableTheory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    public void AGrownCacheReadInRangesContinuesTheSame(string model)
    {
        KvCache.StepForTest = 256;
        try
        {
            Continues(SyntheticModels.All[model](), 1500, 4096);
        }
        finally
        {
            KvCache.StepForTest = 0;
        }
    }

    /// <summary>A growth would lose the rows that are loaded and not adopted, and a layer that fails leaves no part of a
    /// conversation: the cache is empty and takes the next one.</summary>
    [SkippableFact]
    public void AFailureBetweenTheRowsAndTheirAdoptionLeavesAnEmptyCache()
    {
        KvCache.StepForTest = 512;
        try
        {
            FailsBetweenTheRowsAndTheirAdoption();
        }
        finally
        {
            KvCache.StepForTest = 0;
        }
    }

    private void FailsBetweenTheRowsAndTheirAdoption()
    {
        using Engine engine = Engine.Load(SyntheticModels.All["qwen35moe"](), Device with { Context = 4096, Log = _ => { } });
        using Session session = engine.CreateSession(), restored = engine.CreateSession();
        int[] tokens = Enumerable.Range(0, 300).Select(i => 3 + i % 190).ToArray();
        float[] expected = session.Eval(tokens).ToArray();
        engine.Model.FlushDevices();
        KvCache from = session.Kv, to = restored.Kv;
        KvLayerState[] rows = from.SaveRows(0, tokens.Length);
        float[]?[] states = from.SaveRecurrent();
        int lastKv = Array.FindLastIndex(rows, r => r.K is not null);
        int lastRecurrent = Array.FindLastIndex(states, s => s is not null);
        Assert.True(Array.FindIndex(states, s => s is not null) < lastRecurrent);
        KvLayerState good = rows[lastKv];
        KvLayerState[] badRows = [.. rows];
        badRows[lastKv] = new KvLayerState { Length = good.Length, K = good.K![..^1], V = good.V };
        float[]?[] badStates = [.. states];
        badStates[lastRecurrent] = null;

        to.Reserve(tokens.Length);
        to.LoadRows(rows);
        if (to.Allocated < to.Capacity)
        {
            Assert.Throws<InvalidOperationException>(() => to.Reserve(to.Capacity));
        }
        Assert.Throws<InvalidOperationException>(() => to.LoadRows(badRows));
        to.Reserve(tokens.Length + 1); // nothing is loaded any more
        to.LoadRows(rows);
        Assert.Throws<ArgumentException>(() => to.Adopt(tokens, badStates));
        Assert.Equal(0, to.Length);
        to.Reserve(to.Capacity);
        Assert.Equal(expected, restored.Eval(tokens).ToArray());
        to.Clear();
        engine.Model.FlushDevices();
        to.LoadRows(rows);
        to.Adopt(tokens, states);
        Assert.Equal(session.Eval([5]), restored.Eval([5]));
    }

    /// <summary>Past the dense range, where the pools pick what is read, and not at a pool's end.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void AQsaCacheReadInRangesContinuesTheSame() => Continues(TestModels.Require(QsaModel), 2112 + 50, 4096);

    protected abstract string QsaModel { get; }

    /// <summary>A session's cache read in ranges of 256 positions into one window of host memory, each written to another
    /// cache before the next is read: the same state as a whole save, and the same logits after it.</summary>
    private void Continues(string path, int length, int context)
    {
        using Engine engine = Engine.Load(path, Device with
        {
            Context = Math.Max(context, 1024),
            Log = _ => { },
            Debug = new DebugOptions { PrefillBatch = 512 },
        });
        var random = new Random(3);
        int[] tokens = Enumerable.Range(0, length + 12).Select(_ => random.Next(200)).ToArray();
        using Session session = engine.CreateSession(), restored = engine.CreateSession();
        session.Eval(tokens.AsSpan(0, length));
        restored.Eval(tokens.AsSpan(length)); // another conversation before it
        restored.Kv.Clear();
        engine.Model.FlushDevices();

        KvCache from = session.Kv, to = restored.Kv;
        to.Reserve(length);
        KvLayerState[]? window = null;
        for (int first = 0; first < length; first += 256)
        {
            window = from.SaveRows(first, Math.Min(length, first + 256), window);
            to.LoadRows(window);
        }
        Assert.Equal(0, to.Length);
        to.Adopt(tokens.AsSpan(0, length), from.IsRecurrent ? from.SaveRecurrent() : null);
        Assert.Equal(tokens.Take(length), to.Tokens);

        KvCacheState expected = from.Save(), actual = to.Save();
        for (int i = 0; i < expected.Layers.Length; i++)
        {
            Same(expected.Layers[i], actual.Layers[i]);
            Assert.Equal(expected.Layers[i].State, actual.Layers[i].State);
        }
        for (int i = length; i < tokens.Length; i++)
        {
            Assert.Equal(session.Eval(tokens.AsSpan(i, 1)), restored.Eval(tokens.AsSpan(i, 1)));
        }
    }
}

/// <summary><see cref="KvRowRangeChecks"/> on the CPU, and what does not depend on the device.</summary>
public class KvRowRangeTests : KvRowRangeChecks
{
    private protected override IKvLayer Plain(ModelConfig c, int capacity, KvWindow window) =>
        new CpuKvLayer(capacity, c.Kv, c.HeadCountKv, c.HeadDim, window);

    private protected override IKvLayer Qsa(ModelConfig c, int capacity, bool indexed) =>
        new CpuQsaKvLayer(capacity, c.Kv, c.HeadCountKv, c.HeadDim, c.Qwen4!, indexed);

    protected override EngineOptions Device => new() { Device = ComputeDevice.Cpu };

    protected override string QsaModel => TestModels.Qwen4Tiny;

    /// <summary>The positions of an image come from the prompt, as <see cref="KvCache.Restore"/> takes them.</summary>
    [Fact]
    public void AdoptTakesTheImagePositionsFromThePrompt()
    {
        using Engine engine = Engine.Load(SyntheticModels.Qwen3,
            new EngineOptions { Context = 64, Device = ComputeDevice.Cpu, Log = _ => { } });
        using Session a = engine.CreateSession(), b = engine.CreateSession();
        var media = new PromptMedia([new MediaSpan(3, 4, 2, 7, () => [])]);
        int[] log = Enumerable.Range(0, 20).ToArray();
        a.Kv.StagePositions(log.Length, media, 0);
        b.Kv.Adopt(log, null, media);
        Assert.True(b.Kv.HasMedia);
        Assert.Equal(log.Select(a.Kv.RopePosition), log.Select(b.Kv.RopePosition));
        Assert.Equal(log.Select(a.Kv.MediaKey), log.Select(b.Kv.MediaKey));
        Assert.Throws<InvalidOperationException>(() => b.Kv.Adopt(log, null));
        Assert.Throws<InvalidOperationException>(() => b.Kv.LoadRows([]));
        // A prefix that ends inside the image, and the rest of the prompt after it.
        using Session d = engine.CreateSession();
        d.Kv.Adopt(log.AsSpan(0, 6), null, media);
        Assert.Equal(log[..6].Select(a.Kv.RopePosition), log[..6].Select(d.Kv.RopePosition));
        d.Kv.StagePositions(log.Length - 6, media, 6);
        Assert.Equal(log.Select(a.Kv.RopePosition), log.Select(d.Kv.RopePosition));
        Assert.Equal(log.Select(a.Kv.MediaKey), log.Select(d.Kv.MediaKey));
    }
}

/// <summary><see cref="KvRowRangeChecks"/> on a D3D12 device.</summary>
public abstract class KvRowRangeDeviceChecks(DeviceFixture fixture) : KvRowRangeChecks
{
    private protected override IKvLayer Plain(ModelConfig c, int capacity, KvWindow window) =>
        new GpuKvLayer(fixture.Require(), 0, capacity, c.KRowBytes, c.VRowBytes, window: window);

    private protected override IKvLayer Qsa(ModelConfig c, int capacity, bool indexed) =>
        new GpuQsaKvLayer(fixture.Require(), 0, capacity, c, indexed);

    /// <summary>A range larger than one staging copy (32 MiB) that does not start at the buffer's first row.</summary>
    [SkippableFact]
    public void ARangeOfSeveralStagingCopiesKeepsItsPlace()
    {
        const int rowBytes = 4096, first = 100, rows = (40 << 20) / rowBytes;
        using var layer = new GpuKvLayer(fixture.Require(), 0, first + rows + 8, rowBytes, rowBytes, window: new KvWindow(first + rows + 8, 0));
        layer.Resize(first + rows + 8, 0);
        var random = new Random(5);
        byte[] k = new byte[rows * rowBytes], v = new byte[rows * rowBytes];
        random.NextBytes(k);
        random.NextBytes(v);
        layer.LoadRows(new KvLayerState { Start = first, Length = first + rows, K = k, V = v });
        KvLayerState back = layer.SaveRows(first, first + rows);
        Assert.True(k.AsSpan().SequenceEqual(back.K));
        Assert.True(v.AsSpan().SequenceEqual(back.V));
        KvLayerState tail = layer.SaveRows(first + rows - 3, first + rows);
        Assert.True(k.AsSpan(^(3 * rowBytes)..).SequenceEqual(tail.K));
    }

    protected override EngineOptions Device
    {
        get
        {
            fixture.Require();
            return new EngineOptions { Device = ComputeDevice.Gpu, AdapterIndex = fixture.AdapterIndex };
        }
    }

    protected override string QsaModel => TestModels.Qwen4Wide;
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
public class KvRowRangeGpuTests(GpuFixture fixture) : KvRowRangeDeviceChecks(fixture);

/// <summary><see cref="KvRowRangeDeviceChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class KvRowRangeWarpTests(WarpFixture fixture) : KvRowRangeDeviceChecks(fixture);
