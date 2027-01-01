using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary><see cref="KvFormat"/> and the row sizes it gives the cache layers, the planner and the disk tier's
/// identity. No kernel writes a quantized row yet: the layers only move bytes here.</summary>
public unsafe class KvFormatTests
{
    private static readonly KvFormats Q8Head = new(KvFormat.Q8Head(-1), KvFormat.Q8Head(64));

    /// <summary>K and V rows of different sizes.</summary>
    private static readonly KvFormats Mixed = new(KvFormat.Q8Head(-1), KvFormat.F16);

    public static TheoryData<string> Formats => new() { "f16", "q8h", "q8h+f16" };

    private static KvFormats Of(string id) => new[] { KvFormats.F16, Q8Head, Mixed }.Single(f => f.Id == id);

    /// <summary>The last column: a format with a scale per 32 values, which none uses; the size follows from the format
    /// alone.</summary>
    [Theory]
    [InlineData(64, 128, 68, 68)]
    [InlineData(128, 256, 132, 136)]
    [InlineData(256, 512, 260, 272)]
    public void AHeadIsItsScalesAndItsValues(int headDim, int f16, int q8Head, int q8Blocks)
    {
        Assert.Equal((0, 0, f16), Layout(KvFormat.F16));
        Assert.Equal((1, 4, q8Head), Layout(Q8Head.K));
        Assert.Equal((headDim / 32, q8Blocks - headDim, q8Blocks), Layout(new KvFormat("test", KvCoding.Q8, 32, 0)));

        (int, int, int) Layout(KvFormat f) => (f.Scales(headDim), f.ValueOffset(headDim), f.HeadBytes(headDim));
    }

    /// <summary>Two configs of one file are equal, have the fp16 rows, and print nothing of the format.</summary>
    [Fact]
    public void AConfigIsFp16UnlessSet()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Llama);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        Assert.Equal(KvFormats.F16, c.Kv);
        Assert.Equal((c.KvDim * 2, c.KvDim * 2, c.KvDim * 4), (c.KRowBytes, c.VRowBytes, c.KvRowBytes));
        Assert.Equal(c, c with { Kv = new KvFormats(KvFormat.F16, KvFormat.F16) });
        Assert.NotEqual(c, c with { Kv = Q8Head });
        Assert.DoesNotContain(" Kv =", c.ToString());
        Assert.DoesNotContain("RowBytes", c.ToString());
    }

    [Fact]
    public void AnotherFormatFilesUnderAnotherKey()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3);
        SnapshotIdentity f16 = SnapshotIdentity.Of(f, [], KvFormats.F16);
        Assert.Equal("f16", f16.KvFormat);
        string[] keys = [.. new[] { KvFormats.F16, Q8Head, Mixed }.Select(kv => SnapshotIdentity.Of(f, [], kv).Key)];
        Assert.Equal(f16.Key, keys[0]);
        Assert.Equal(keys.Length, keys.Distinct().Count());
        Assert.Equal(keys[1], SnapshotIdentity.Of(f, [], Q8Head).Key);
    }

    [Fact]
    public void ThePlannerCountsTheFormatsRows()
    {
        ModelInventory f16 = Dense8B(), q8 = f16 with { Config = f16.Config with { Kv = Q8Head } };
        Assert.Equal(128, f16.Config.HeadDim);
        Assert.Equal(f16.SessionBytes(0, 32768) * 132 / 256, q8.SessionBytes(0, 32768));
        // A parked conversation too, so a smaller format asks for less RAM and more of them fit the budget.
        Assert.Equal(f16.SnapshotBytes(32768, mtp: false) * 132 / 256, q8.SnapshotBytes(32768, mtp: false));

        // With a manifest (a real file) the format comes through the build's options.
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Grouped);
        ModelConfig c = ModelArchitectures.ReadConfig(f) with { Kv = Mixed };
        ModelInventory inv = ModelBuilder.Options.From(new EngineOptions { Context = 512 }, c, null).Inventory(f);
        Assert.Equal(Mixed, inv.Config.Kv);
        Assert.Equal(1000UL * (ulong)(c.HeadCountKv * (132 + 256)), inv.SessionBytes(0, 1000));
        Assert.Equal((ulong)inv.Layers * inv.SessionBytes(0, 1000), inv.SnapshotBytes(1000, mtp: false));
    }

    /// <summary>A CPU layer of each format moves, saves and loads whole rows, also with a sliding window that dropped some,
    /// and its state survives a block of the disk tier.</summary>
    [Theory]
    [MemberData(nameof(Formats))]
    public void ACpuLayerKeepsItsRows(string format)
    {
        ModelConfig c = Dense8B().Config with { Kv = Of(format) };
        const int capacity = 256, window = 16, batch = 8, length = 200;
        KvWindow.ForTest.Value = (16, 16);
        try
        {
            using CpuKvLayer layer = Layer(), restored = Layer();
            for (int pos = 0; pos < length; pos += batch)
            {
                layer.MakeRoom(pos, batch);
                int slot = layer.Slot(pos, batch);
                for (int i = 0; i < batch; i++)
                {
                    Row(layer.K, c.KRowBytes, slot + i).Fill((byte)(pos + i));
                    Row(layer.V, c.VRowBytes, slot + i).Fill((byte)~(pos + i));
                }
            }
            Assert.True(layer.Origin > 0);
            Assert.Equal((c.KRowBytes, c.VRowBytes), (layer.Layout.KRowBytes, layer.Layout.VRowBytes));

            KvLayerState state = layer.Save(length);
            int rows = length - state.Start;
            Assert.Equal(layer.SaveBytes(length), state.K!.Length + state.V!.Length);
            Assert.Equal(Enumerable.Range(0, rows * c.KRowBytes).Select(i => (byte)(state.Start + i / c.KRowBytes)), state.K);
            Assert.Equal(Enumerable.Range(0, rows * c.VRowBytes).Select(i => (byte)~(state.Start + i / c.VRowBytes)), state.V);
            restored.Load(state);
            KvLayerState again = restored.Save(length);
            Assert.Equal(state.K, again.K);
            Assert.Equal(state.V, again.V);

            KvRowLayout[] layouts = [layer.Layout];
            var whole = new KvLayerState { Length = rows, K = state.K, V = state.V };
            var cache = new KvCacheState { Length = rows, Capacity = capacity, FirstLayer = 0, Log = new int[rows], Layers = [whole] };
            byte[] block = new byte[DiskFormat.BlockBytes(layouts, null)];
            DiskFormat.PackBlock(cache.Layers, layouts, 0, rows, block);
            var read = new DiskFormat.Assembly(layouts, 0, rows);
            DiskFormat.UnpackBlock(block, layouts, read, 0, rows);
            Assert.Equal(state.K, read.States(rows)[0].K);
            Assert.Equal(state.V, read.States(rows)[0].V);
        }
        finally
        {
            KvWindow.ForTest.Value = null;
        }

        CpuKvLayer Layer() => new(capacity, c.KRowBytes, c.VRowBytes, new KvWindow(capacity, window));
        static Span<byte> Row(ushort* rows, int rowBytes, int slot) => new((byte*)rows + (long)slot * rowBytes, rowBytes);
    }

    /// <summary>A state saved in another format does not load.</summary>
    [Fact]
    public void AStateOfAnotherFormatIsRejected()
    {
        ModelConfig c = Dense8B().Config, q = c with { Kv = Mixed };
        using var f16 = new CpuKvLayer(16, c.KRowBytes, c.VRowBytes);
        using var mixed = new CpuKvLayer(16, q.KRowBytes, q.VRowBytes);
        KvLayerState state = f16.Save(8);
        f16.Load(state);
        Assert.ThrowsAny<Exception>(() => mixed.Load(state));
    }
}
