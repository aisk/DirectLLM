using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Tests;

/// <summary>What a Qwen4 QSA layer saves of its indexer keys (<see cref="CpuQsaKvLayer.Save"/>): the rows that batches
/// wrote, without the pool that has started but is not complete, and zeros for a layer without an indexer. The buffers
/// are poisoned first, as recycled heap memory would leave them.</summary>
public unsafe class QsaKvStateTests
{
    /// <summary>Large and finite: a pool holding it wins every selection, so reading one shows in the logits.</summary>
    private const float Poison = 1000f;

    private const int Capacity = 64, Dim = 8, Ratio = 4, KvDim = 4;

    private static CpuQsaKvLayer Poisoned(bool indexed)
    {
        var q = new Qwen4Config
        {
            HcCount = 4, HcLowRank = 1, CompressRatios = [Ratio], CompressRatio = Ratio,
            IndexerHeads = 1, IndexerDim = Dim, IndexerTopK = 8,
        };
        var layer = new CpuQsaKvLayer(Capacity, KvFormats.F16, 1, KvDim, q, indexed);
        new Span<ushort>((ushort*)layer.Kv.K, Capacity * KvDim).Fill(1);
        new Span<ushort>((ushort*)layer.Kv.V, Capacity * KvDim).Fill(2);
        PoisonIndex(layer, 0, Dim, Ratio);
        return layer;
    }

    /// <summary>Overwrites the indexer rows that no batch of the first <paramref name="length"/> positions
    /// wrote.</summary>
    private static void PoisonIndex(CpuQsaKvLayer layer, int length, int dim, int ratio)
    {
        int pools = layer.Capacity / ratio + 1, complete = length / ratio;
        new Span<float>(layer.Raw + (long)length * dim, (layer.Capacity - length) * dim).Fill(Poison);
        new Span<float>(layer.Pooled + (long)complete * dim, (pools - complete) * dim).Fill(Poison);
    }

    /// <summary>In the middle of a pool, at a pool's end and at the capacity.</summary>
    [Theory]
    [InlineData(22)]
    [InlineData(20)]
    [InlineData(Capacity)]
    public void SavesOnlyCompletePools(int length)
    {
        using CpuQsaKvLayer layer = Poisoned(indexed: true), restored = Poisoned(indexed: true);
        int raw = length * Dim, complete = length / Ratio * Dim;
        for (int i = 0; i < raw; i++)
        {
            layer.Raw[i] = i + 1;
        }
        for (int i = 0; i < complete; i++)
        {
            layer.Pooled[i] = -i - 1;
        }
        KvLayerState state = layer.Save(length);
        Assert.Equal(Enumerable.Range(0, raw).Select(i => BitConverter.HalfToUInt16Bits((Half)(i + 1))), state.IndexRaw!);
        Assert.Equal(Enumerable.Range(0, complete).Select(i => BitConverter.HalfToUInt16Bits((Half)(-i - 1))), state.IndexPooled!);

        restored.Load(state);
        AssertSame(state, restored.Save(length));
        AssertSame(state, ThroughABlock(state, layer.Layout));
    }

    /// <summary>Without indexer weights nothing writes the indexer keys: neither the state nor a disk block may hold
    /// what the buffers do.</summary>
    [Fact]
    public void SavesZerosForALayerWithoutAnIndexer()
    {
        using CpuQsaKvLayer layer = Poisoned(indexed: false);
        KvLayerState state = layer.Save(22);
        Assert.Equal(new ushort[22 * Dim], state.IndexRaw!);
        Assert.Equal(new ushort[22 / Ratio * Dim], state.IndexPooled!);
        AssertSame(state, ThroughABlock(state, layer.Layout));
    }

    /// <summary>The state written to a block of the disk tier and read back.</summary>
    private static KvLayerState ThroughABlock(KvLayerState state, KvRowLayout layout)
    {
        KvRowLayout[] layouts = [layout];
        var cache = new KvCacheState
        {
            Length = state.Length, Capacity = Capacity, FirstLayer = 0, Log = new int[state.Length], Layers = [state],
        };
        byte[] block = new byte[DiskFormat.BlockBytes(layouts, null)];
        DiskFormat.PackBlock(cache.Layers, layouts, 0, state.Length, block);
        var read = new DiskFormat.Assembly(layouts, 0, state.Length);
        DiskFormat.UnpackBlock(block, layouts, read, 0, state.Length);
        return read.States(state.Length)[0];
    }

    /// <summary>A block cut from a range of rows is the one cut from the whole state; rows the range does not hold, or a
    /// range that starts inside a pool, are an error and not zeros on the disk.</summary>
    [Fact]
    public void ABlockOfARangeIsTheBlockOfTheWhole()
    {
        using CpuQsaKvLayer layer = Poisoned(indexed: true);
        KvRowLayout[] layouts = [layer.Layout];
        byte[] whole = new byte[DiskFormat.BlockBytes(layouts, null)], part = new byte[whole.Length];
        DiskFormat.PackBlock([layer.Save(24)], layouts, 2 * Ratio, 10, whole);
        KvLayerState[] range = [layer.SaveRows(Ratio, 24)];
        DiskFormat.PackBlock(range, layouts, 2 * Ratio, 10, part);
        Assert.Equal(whole, part);
        Assert.Throws<InvalidOperationException>(() => DiskFormat.PackBlock(range, layouts, 0, 8, part));
        Assert.Throws<InvalidOperationException>(() => DiskFormat.PackBlock(range, layouts, 2 * Ratio, 24, part));
        Assert.Throws<InvalidOperationException>(() => DiskFormat.PackBlock([layer.SaveRows(Ratio + 1, 24)], layouts, 2 * Ratio, 8, part));
    }

    private static void AssertSame(KvLayerState expected, KvLayerState actual)
    {
        Assert.Equal(expected.K, actual.K);
        Assert.Equal(expected.V, actual.V);
        Assert.Equal(expected.IndexRaw, actual.IndexRaw);
        Assert.Equal(expected.IndexPooled, actual.IndexPooled);
    }

    /// <summary>No token reads an indexer row before a batch wrote it: past the dense range, with a pool half full, a
    /// session over poisoned buffers and one restored from its state decode through the next pools with the logits of
    /// an untouched session, bit for bit.</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData(false)]
    [InlineData(true)]
    public void DecodingNeverReadsAnUnwrittenRow(bool q8)
    {
        using Engine engine = Engine.Load(TestModels.Require(TestModels.Qwen4Tiny), new EngineOptions
        {
            Context = 4096,
            Device = ComputeDevice.Cpu,
            Log = _ => { },
            KvType = q8 ? KvType.Q8 : KvType.F16,
            Debug = new DebugOptions { PrefillBatch = 512 },
        });
        Qwen4Config q = engine.Config.Qwen4!;
        int length = q.SparseFrom + 50;
        Assert.NotEqual(0, length % q.CompressRatio);
        int[] tokens = TestData.LongTokens(engine, length + 3 * q.CompressRatio);
        using Session plain = engine.CreateSession(), poisoned = engine.CreateSession(), restored = engine.CreateSession();
        PoisonSession(poisoned, q);
        PoisonSession(restored, q);
        Assert.Equal(plain.Eval(tokens.AsSpan(0, length)), poisoned.Eval(tokens.AsSpan(0, length)));

        KvCacheState state = poisoned.Kv.Save();
        int qsa = 0;
        foreach (KvLayerState layer in state.Layers.Where(l => l.IndexPooled is not null))
        {
            qsa++;
            Assert.Equal(length / q.CompressRatio * q.IndexerDim, layer.IndexPooled!.Length);
            Assert.DoesNotContain(BitConverter.HalfToUInt16Bits((Half)Poison), layer.IndexPooled);
        }
        Assert.True(qsa > 0);
        restored.Kv.Restore(state);
        for (int i = length; i < tokens.Length; i++)
        {
            float[] expected = plain.Eval(tokens.AsSpan(i, 1));
            Assert.Equal(expected, poisoned.Eval(tokens.AsSpan(i, 1)));
            Assert.Equal(expected, restored.Eval(tokens.AsSpan(i, 1)));
        }
    }

    private static void PoisonSession(Session s, Qwen4Config q)
    {
        for (int l = 0; l < s.Kv.LayerCount; l++)
        {
            if (s.Kv[l] is CpuQsaKvLayer layer)
            {
                PoisonIndex(layer, s.Kv.Length, q.IndexerDim, q.CompressRatio);
            }
        }
    }
}
