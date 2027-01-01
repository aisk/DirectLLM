using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The rows a sliding-window layer keeps (<see cref="KvWindow"/>), by themselves.</summary>
public class KvWindowTests
{
    private const int Window = 48, Reserve = 24, Gap = 8;

    private static KvWindow Create(int capacity = 1000)
    {
        using var rows = new WindowRows(Reserve, Gap);
        return new KvWindow(capacity, Window);
    }

    /// <summary>For every batch size that is allowed, a session keeps its window, its reserve and room for the batch.</summary>
    [Fact]
    public void EveryBatchFits()
    {
        KvWindow w = Create();
        Assert.Equal(Window + Reserve + Gap, w.Rows);
        for (int n = 1; n <= w.MaxBatch; n++)
        {
            w = Create();
            int moves = 0, tokens = 0;
            for (int pos = 0; pos + n <= 1000; pos += n)
            {
                int next = w.Next(pos, n);
                Assert.Equal(0, next % KvWindow.Step);
                if (next != w.Origin)
                {
                    moves++;
                    w.MoveTo(next);
                }
                int slot = w.Slot(pos, n, w.Rows);
                Assert.InRange(slot + n, 1, w.Rows);
                Assert.Equal(pos, w.RestorableLength(pos));
                if (next > 0 && n == 1)
                {
                    Assert.Equal(pos + n - Reserve, w.RestorableLength(pos + n - Reserve));
                }
                tokens = pos + n;
            }
            Assert.InRange(moves, 1, Math.Max(tokens / (Gap - KvWindow.Step + 1), tokens / n));
        }
    }

    [Fact]
    public void GoesBackOnlyWhereTheWindowIsWhole()
    {
        KvWindow w = Create();
        w.MoveTo(w.Next(80, 1));
        int shortest = w.MinLength;
        Assert.True(w.Origin > 0);
        Assert.Equal(shortest, w.RestorableLength(shortest));
        Assert.Equal(0, w.RestorableLength(shortest - 1));
        w.Truncate(shortest);
        Assert.Throws<InvalidOperationException>(() => w.Truncate(shortest - 1));
        Assert.Throws<InvalidOperationException>(() => w.Slot(shortest - 1, 1, w.Rows));
        w.Truncate(0);
        Assert.Equal(0, w.Origin);
    }

    [Fact]
    public void KeepsEverythingWithoutAWindowOrInAShortContext()
    {
        foreach (KvWindow w in new[] { new KvWindow(1000, 0), Create(80) })
        {
            Assert.Equal(int.MaxValue, w.MaxBatch);
            int capacity = w.Rows;
            Assert.Equal(0, w.Next(capacity - 1, 1));
            Assert.Equal(1, w.RestorableLength(1));
        }
    }
}

/// <summary>Sessions whose sliding-window layers drop rows against sessions that keep them all, bit for bit: a query
/// reads the same rows. The synthetic models keep a reserve of <see cref="Reserve"/> tokens, so they drop rows every few
/// batches.</summary>
public abstract class WindowedKvChecks(ITestOutputHelper output)
{
    protected const int Reserve = 24, Gap = 8;

    /// <summary>The largest batch such a cache takes whole; a larger one is cut, and other batches round differently.</summary>
    protected const int Batch = 28;

    private const int Context = 1024;

    protected const string All = "all", Half = "half", Stream = "stream", Dml = "dml";

    /// <summary>The engine of a model with <paramref name="where"/> saying which layers run on the GPU.</summary>
    protected abstract Engine Load(string model, string where, int batch);

    protected EngineOptions Options(int batch) => new()
    {
        Context = Context,
        Log = output.WriteLine,
        Debug = new DebugOptions { PrefillBatch = batch },
    };

    protected static int[] Tokens(int n, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => rng.Next(256)).ToArray();
    }

    /// <summary>A session that keeps <paramref name="reserve"/> tokens behind the window, or every row (null).</summary>
    protected static Session Create(Engine engine, int? reserve = Reserve)
    {
        using var rows = new WindowRows(reserve, Gap);
        return engine.CreateSession();
    }

    protected void Same(Engine engine, float[] expected, float[] actual, string what, double maxError = 0)
    {
        Assert.Equal(expected.Length, actual.Length);
        int vocab = engine.Config.VocabSize;
        (double Error, int Token) worst = Enumerable.Range(0, expected.Length / vocab)
            .Select(t => (ErrorMetrics.L2Rel(actual.AsSpan(t * vocab, vocab), expected.AsSpan(t * vocab, vocab)), t)).Max();
        output.WriteLine($"{what}: rel err {worst.Error:E2}");
        Assert.True(worst.Error <= maxError, $"{what}: rel err {worst.Error:E2} at token {worst.Token} of {expected.Length / vocab}");
    }

    private static float[] Decode(Session s, ReadOnlySpan<int> tokens)
    {
        var logits = new List<float>();
        foreach (int t in tokens)
        {
            logits.AddRange(s.Eval([t]));
        }
        return logits.ToArray();
    }

    /// <summary>Twenty windows (at least): a prompt in batches whose rows are dropped on the way, single tokens, and a prompt
    /// again, which the stream loads from a cache that starts past 0.</summary>
    protected void RunsLong(string model, string where, int batch, int kept = Reserve, double maxError = 0)
    {
        using Engine engine = Load(model, where, batch);
        int[] tokens = Tokens(Context - 4, 1);
        float[] Run(int? reserve)
        {
            using Session s = Create(engine, reserve);
            float[] logits = [.. s.EvalAll(tokens.AsSpan(0, 400)), .. Decode(s, tokens.AsSpan(400, 300)), .. s.EvalAll(tokens.AsSpan(700))];
            Assert.Equal(reserve is null, s.Kv.Origin == 0);
            Assert.Equal(tokens.Length, s.Kv.Length);
            for (int layer = 0; layer < engine.Config.LayerCount; layer++)
            {
                Assert.Equal(reserve is not null && engine.Config.WindowOf(layer) > 0, s.Kv[layer].Origin > 0);
            }
            return logits;
        }
        Same(engine, Run(null), Run(kept), model, maxError);
    }

    /// <summary>A rewind the layers hold keeps its rows; one token further back they start over, and so does the text.</summary>
    protected void Rewinds(string model, string where)
    {
        using Engine engine = Load(model, where, Batch);
        int[] tokens = Tokens(300, 2), other = Tokens(150, 3);
        float[] Continue(Session s) => [.. s.EvalAll(other.AsSpan(0, 60)), .. Decode(s, other.AsSpan(60, 30)), .. s.EvalAll(other.AsSpan(90))];
        float[] Fresh(int kept)
        {
            using Session s = Create(engine, null);
            s.Eval(tokens.AsSpan(0, 200));
            Decode(s, tokens.AsSpan(200));
            s.Kv.Truncate(kept);
            Assert.Equal(kept, s.Kv.Length);
            return Continue(s);
        }
        using Session rewound = Create(engine);
        void Fill()
        {
            rewound.Eval(tokens.AsSpan(0, 200));
            Decode(rewound, tokens.AsSpan(200));
        }
        Fill();
        int shortest = rewound.Kv.Origin + engine.Config.SlidingWindow - 1;
        Assert.InRange(shortest, 1, tokens.Length - Reserve);
        rewound.Kv.Truncate(shortest);
        Assert.Equal(shortest, rewound.Kv.Length);
        Same(engine, Fresh(shortest), Continue(rewound), $"rewound to {shortest}");

        rewound.Kv.Truncate(0);
        Fill();
        Assert.Equal(0, rewound.Kv.SettledLength(shortest - 1));
        rewound.Kv.Truncate(shortest - 1);
        Assert.Equal((0, 0), (rewound.Kv.Length, rewound.Kv.Origin));
        rewound.Eval(tokens.AsSpan(0, 200));
        Decode(rewound, tokens.AsSpan(200..(shortest - 1)));
        Same(engine, Fresh(shortest - 1), Continue(rewound), $"read again up to {shortest - 1}");
    }

    /// <summary>A parked state restored into caches that keep as many rows, more, fewer and all of them; and one that kept
    /// all into a cache that does not.</summary>
    protected void Restores(string model, string where)
    {
        using Engine engine = Load(model, where, 14);
        int[] tokens = Tokens(300, 4), next = Tokens(120, 5);
        float[] Continue(Session s) => [.. Decode(s, next.AsSpan(0, 20)), .. s.EvalAll(next.AsSpan(20))];
        float[]? expected = null;
        foreach (int? saved in new int?[] { null, Reserve })
        {
            using Session s = Create(engine, saved);
            s.Eval(tokens);
            engine.Model.FlushDevices();
            KvCacheState state = s.Kv.Save();
            Assert.Equal(s.Kv.SaveBytes(s.Kv.Length), state.Bytes);
            var snapshot = new SessionSnapshot(state, null);
            Assert.Equal(saved is null, snapshot.FromStart);
            int shortest = s.Kv.Origin == 0 ? 0 : s.Kv.Origin + engine.Config.SlidingWindow - 1;
            Assert.Equal((shortest, tokens.Length), (snapshot.SettledLength(shortest), snapshot.SettledLength(tokens.Length)));
            Assert.Equal(saved is null ? 5 : 0, snapshot.SettledLength(saved is null ? 5 : shortest - 1));
            expected ??= Continue(s);
            foreach (int? reserve in new int?[] { Reserve, 2 * Reserve, Gap, null })
            {
                using Session t = Create(engine, reserve);
                t.Eval(tokens.AsSpan(0, 250)); // the state replaces another one that dropped rows
                engine.Model.FlushDevices();
                t.Kv.Restore(state);
                Assert.Equal(tokens.Length, t.Kv.Length);
                Same(engine, expected, Continue(t), $"kept {saved}, restored into {reserve}");
            }
        }
    }

    private sealed class FailingSink : IHiddenSink
    {
        public void Reserve(int positions)
        {
        }

        public void Accept(HiddenState hidden, int pos0) => throw new OperationCanceledException();
    }

    /// <summary>A pass that dropped rows and then failed: the rows are where the layer reads them, though what the pass
    /// recorded may be thrown away.</summary>
    protected void SurvivesAFailedPass(string model, string where)
    {
        using Engine engine = Load(model, where, Batch);
        int[] tokens = Tokens(260, 6);
        float[] Run(bool fail, int? reserve)
        {
            using Session s = Create(engine, reserve);
            s.Eval(tokens.AsSpan(0, 160));
            var logits = new List<float>();
            var buffer = new float[engine.Config.VocabSize];
            int moved = 0;
            foreach (int n in Enumerable.Repeat(1, 40).Concat([Batch, Batch]))
            {
                ReadOnlySpan<int> step = tokens.AsSpan(s.Kv.Length, n);
                if (fail)
                {
                    (int length, int origin) = (s.Kv.Length, s.Kv.Origin);
                    int[] copy = step.ToArray();
                    // First a pass whose recorded work cannot be submitted and is dropped (GpuBackend.AbortForward).
                    s.Kv.Stage(copy);
                    engine.Model.Owned.OfType<GpuBackend>().SingleOrDefault()?.Device.DiscardPendingWork();
                    Assert.Throws<OperationCanceledException>(() => engine.Model.ForwardInto(copy, s.Kv, buffer, sink: new FailingSink()));
                    Assert.Equal(length, s.Kv.Length);
                    Assert.True(s.Kv.HoldsLength);
                    moved += s.Kv.Origin > origin ? 1 : 0;
                }
                logits.AddRange(s.Eval(step));
            }
            Assert.True(!fail || moved > 3, $"{moved} failed passes dropped rows");
            return logits.ToArray();
        }
        Same(engine, Run(false, null), Run(true, Reserve), model);
    }

    /// <summary>Batches above what the rows have room for are cut, not refused.</summary>
    protected void CutsLargeBatches(string model, string where)
    {
        using Engine engine = Load(model, where, 256);
        int[] tokens = Tokens(500, 7);
        using Session whole = Create(engine, null), cut = Create(engine);
        Assert.InRange(cut.Kv.MaxBatch, Reserve, 256);
        float[] expected = whole.Eval(tokens), actual = cut.Eval(tokens);
        double err = ErrorMetrics.L2Rel(actual, expected);
        output.WriteLine($"batches of {cut.Kv.MaxBatch}: rel err {err:E2}");
        Assert.True(err < 2e-2, $"{err}"); // other batches round differently
    }
}

/// <summary><see cref="WindowedKvChecks"/> on the CPU.</summary>
public class WindowedKvCpuTests(ITestOutputHelper output) : WindowedKvCpuChecks(output, KvFormats.F16);

/// <summary><see cref="WindowedKvChecks"/> on the CPU with q8 rows.</summary>
public class WindowedKvQ8CpuTests(ITestOutputHelper output) : WindowedKvCpuChecks(output, KvFormats.Q8Head);

public abstract class WindowedKvCpuChecks : WindowedKvChecks
{
    private readonly KvFormats _kv;

    private protected WindowedKvCpuChecks(ITestOutputHelper output, KvFormats kv)
        : base(output) => _kv = kv;

    protected override Engine Load(string model, string where, int batch)
    {
        EngineOptions o = Options(batch);
        return Engine.Load(SyntheticModels.All[model](), o with { Device = ComputeDevice.Cpu, Debug = o.Debug with { Kv = _kv } });
    }

    [Theory]
    [InlineData("muse-glimmer", 28)]
    [InlineData("muse-glimmer", 7)]
    [InlineData("muse-glimmer-grouped", 25)]
    public void LongSessions(string model, int batch) => RunsLong(model, "", batch);

    [Theory]
    [InlineData("muse-glimmer")]
    [InlineData("muse-glimmer-grouped")]
    public void Rewind(string model) => Rewinds(model, "");

    [Theory]
    [InlineData("muse-glimmer")]
    [InlineData("muse-glimmer-grouped")]
    public void Restore(string model) => Restores(model, "");

    [Theory]
    [InlineData("muse-glimmer")]
    [InlineData("muse-glimmer-grouped")]
    public void FailedPasses(string model) => SurvivesAFailedPass(model, "");

    [Fact]
    public void LargeBatches() => CutsLargeBatches("muse-glimmer", "");
}

/// <summary><see cref="WindowedKvChecks"/> with layers on the GPU: all of them, half of them beside CPU layers, and half with
/// the prefill stream running the others, whose cache in host memory starts later than the stream's own.</summary>
public abstract class WindowedKvGpuChecks : WindowedKvChecks
{
    private readonly DeviceFixture _fixture;
    private readonly KvFormats _kv;

    private protected WindowedKvGpuChecks(DeviceFixture fixture, ITestOutputHelper output, KvFormats kv)
        : base(output) => (_fixture, _kv) = (fixture, kv);

    protected override Engine Load(string model, string where, int batch)
    {
        _fixture.Require();
        EngineOptions o = Options(batch).WithKv(_kv);
        int layers = SyntheticModels.MuseLayers(model);
        Engine engine = Engine.Load(SyntheticModels.All[model](), o with
        {
            Device = ComputeDevice.Gpu,
            AdapterIndex = _fixture.AdapterIndex,
            Debug = o.Debug with
            {
                GpuLayers = where is Half or Stream ? layers / 2 : null,
                PrefillStream = where == Stream ? PrefillStreamMode.On : PrefillStreamMode.Off,
                DmlAttentionMinKeys = where == Dml ? 1 : null,
                Kernels = where == Dml
                    ? [new Runtime.Selection.KernelForce(Runtime.Selection.AttnPrefillSelector.SelectorId, Runtime.Selection.AttnPrefillSelector.Dml)]
                    : [],
            },
        });
        Assert.Equal(where is Half or Stream ? layers / 2 : layers, engine.Placement!.GpuLayers);
        Skip.If(where == Dml && engine.Model.Owned.OfType<GpuBackend>().Single().Kernels.DmlAttention is null, "no DirectML attention");
        Assert.Equal(where == Stream, engine.Model.Owned.OfType<GpuLayerStream>().Any());
        return engine;
    }

    [SkippableTheory]
    [InlineData("muse-glimmer", All, 28)]
    [InlineData("muse-glimmer", All, 7)]
    [InlineData("muse-glimmer", Half, 28)]
    [InlineData("muse-glimmer", Stream, 28)]
    [InlineData("muse-glimmer", Stream, 7)]
    [InlineData("muse-glimmer-grouped", All, 25)]
    [InlineData("muse-glimmer-grouped", Stream, 25)]
    public void LongSessions(string model, string where, int batch) => RunsLong(model, where, batch);

    /// <summary>DirectML takes batches of 128 tokens on, and cache ranges that start at a multiple of 4 rows. It pads the keys as
    /// far as the cache has rows, and its fp16 sums differ with their count.</summary>
    [SkippableTheory]
    [InlineData("muse-glimmer-f32")]
    [InlineData("muse-glimmer-grouped-f32")]
    public void LongSessionsWithDirectML(string model) => RunsLong(model, Dml, 128, kept: 200, maxError: 2e-3);

    [SkippableTheory]
    [InlineData("muse-glimmer", All)]
    [InlineData("muse-glimmer", Stream)]
    [InlineData("muse-glimmer-grouped", All)]
    [InlineData("muse-glimmer-grouped", Stream)]
    public void Rewind(string model, string where) => Rewinds(model, where);

    [SkippableTheory]
    [InlineData("muse-glimmer", All)]
    [InlineData("muse-glimmer", Stream)]
    [InlineData("muse-glimmer-grouped", All)]
    public void Restore(string model, string where) => Restores(model, where);

    [SkippableTheory]
    [InlineData("muse-glimmer", All)]
    [InlineData("muse-glimmer", Stream)]
    [InlineData("muse-glimmer-grouped", All)]
    public void FailedPasses(string model, string where) => SurvivesAFailedPass(model, where);

    /// <summary>A move whose submission fails: the layers on the GPU keep the rows they had and those on the CPU, which moved
    /// theirs, the new ones; the session goes on as if nothing had failed.</summary>
    [SkippableTheory]
    [InlineData("muse-glimmer", All)]
    [InlineData("muse-glimmer", Half)]
    [InlineData("muse-glimmer", Stream)]
    [InlineData("muse-glimmer-grouped", All)]
    public void FailedMoves(string model, string where)
    {
        using Engine engine = Load(model, where, Batch);
        GpuDevice device = engine.Model.Owned.OfType<GpuBackend>().Single().Device;
        int[] tokens = Tokens(260, 8);
        float[] Run(bool fail, int? reserve)
        {
            using Session s = Create(engine, reserve);
            s.Eval(tokens.AsSpan(0, 160));
            var logits = new List<float>();
            int failed = 0;
            foreach (int n in Enumerable.Repeat(1, 40).Concat([Batch, Batch]))
            {
                int[] step = tokens.AsSpan(s.Kv.Length, n).ToArray();
                int[] before = Origins(s);
                if (fail && Enumerable.Range(0, before.Length).Any(l => s.Kv[l].Device == "gpu" && Moves(engine, before[l], l, s.Kv.Length, n)))
                {
                    int length = s.Kv.Length;
                    device.FailSubmitForTest = what => what == "kv move";
                    try
                    {
                        Assert.Throws<InvalidOperationException>(() => engine.Model.ForwardInto(step, s.Kv, new float[engine.Config.VocabSize]));
                    }
                    finally
                    {
                        device.FailSubmitForTest = null;
                    }
                    failed++;
                    Assert.Equal(length, s.Kv.Length);
                    Assert.True(s.Kv.HoldsLength);
                    int[] after = Origins(s);
                    for (int l = 0; l < before.Length; l++)
                    {
                        bool moved = s.Kv[l].Device == "cpu" && Moves(engine, before[l], l, length, n);
                        Assert.True(moved ? after[l] > before[l] : after[l] == before[l], $"layer {l}: {before[l]} -> {after[l]}");
                    }
                }
                logits.AddRange(s.Eval(step));
            }
            Assert.True(!fail || failed > 3, $"{failed} moves failed");
            return logits.ToArray();
        }
        Same(engine, Run(false, null), Run(true, Reserve), model);
    }

    private static int[] Origins(Session s) => Enumerable.Range(0, s.Kv.LayerCount).Select(l => s.Kv[l].Origin).ToArray();

    /// <summary>Whether a layer whose rows start at <paramref name="origin"/> has no room for the batch.</summary>
    private static bool Moves(Engine engine, int origin, int layer, int pos0, int n) =>
        engine.Config.WindowOf(layer) is > 0 and int window && pos0 + n - origin > window + Reserve + Gap;

    [SkippableTheory]
    [InlineData("muse-glimmer", All)]
    [InlineData("muse-glimmer", Stream)]
    public void LargeBatches(string model, string where) => CutsLargeBatches(model, where);

    /// <summary>A session that takes its planned KV at once (<see cref="KvCache.HoldCapacity"/>) asks for the window's rows
    /// only, keeps them through a clear, and gives the logits of one that grows.</summary>
    [SkippableFact]
    public void TheWindowIsHeldFromTheStart()
    {
        KvCache.StepForTest = 16;
        try
        {
            using Engine engine = Load("muse-glimmer", All, 7);
            using Session grows = Create(engine);
            long start = grows.Kv.Bytes;
            ulong asked = 0;
            engine.Model.KvPlanned = bytes => (asked += bytes) > 0;
            using Session held = Create(engine);
            long full = held.Kv.Bytes;
            Assert.Equal((ulong)(full - start), asked);
            Assert.Equal((SyntheticModels.MuseWindow + Reserve + Gap) / 16 * grows.Kv[0].Bytes, held.Kv[0].Bytes);
            int[] tokens = Tokens(300, 5);
            Assert.Equal(grows.Eval(tokens), held.Eval(tokens));
            Assert.Equal(full, held.Kv.Bytes);
            held.Kv.Clear();
            Assert.Equal(full, held.Kv.Bytes);
        }
        finally
        {
            KvCache.StepForTest = 0;
        }
    }

    /// <summary>The rows grow with the session like every layer's (here in steps of 16), and give their VRAM back to a short
    /// one.</summary>
    [SkippableFact]
    public void TheRowsGrow()
    {
        KvCache.StepForTest = 16;
        try
        {
            RunsLong("muse-glimmer", All, 7);
            using Engine engine = Load("muse-glimmer", All, 7);
            using Session s = Create(engine);
            long start = s.Kv[0].Bytes;
            s.Eval(Enumerable.Range(0, 300).ToArray().Select(i => i % 256).ToArray());
            long full = s.Kv[0].Bytes;
            Assert.Equal((SyntheticModels.MuseWindow + Reserve + Gap) / 16 * start, full);
            s.Kv.Truncate(s.Kv.Length);
            Assert.Equal(full, s.Kv[0].Bytes); // still needed
            s.Kv.Clear();
            Assert.Equal(start, s.Kv[0].Bytes);
        }
        finally
        {
            KvCache.StepForTest = 0;
        }
    }
}

/// <summary><see cref="WindowedKvGpuChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class WindowedKvGpuTests(GpuFixture fixture, ITestOutputHelper output) : WindowedKvGpuChecks(fixture, output, KvFormats.F16);

/// <summary><see cref="WindowedKvGpuChecks"/> on the hardware GPU with q8 rows (DirectML has no attention for them).</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class WindowedKvQ8GpuTests(GpuFixture fixture, ITestOutputHelper output) : WindowedKvGpuChecks(fixture, output, KvFormats.Q8Head);

/// <summary><see cref="WindowedKvGpuChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class WindowedKvWarpTests(WarpFixture fixture, ITestOutputHelper output) : WindowedKvGpuChecks(fixture, output, KvFormats.F16);

/// <summary><see cref="WindowedKvGpuChecks"/> on WARP with q8 rows.</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class WindowedKvQ8WarpTests(WarpFixture fixture, ITestOutputHelper output) : WindowedKvGpuChecks(fixture, output, KvFormats.Q8Head);
