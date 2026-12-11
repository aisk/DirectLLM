using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary><see cref="KvCache.Reserve"/>: growing layers in steps, taking VRAM back from the elastic memory when a
/// growth does not fit, and failing with a clear error (keeping what the cache holds) when nothing is left.</summary>
public class KvGrowthTests
{
    /// <summary>A growable layer of <c>Room</c> positions at most (beyond that it is out of video memory).</summary>
    private sealed class FakeLayer(int capacity, int start) : IKvLayer
    {
        public int Room = int.MaxValue;
        public int Capacity { get; } = capacity;
        public int Allocated { get; private set; } = start;
        public string Device => "gpu";
        public long Bytes => Allocated;
        public long BytesAt(int positions) => positions;

        public void Resize(int positions, int length)
        {
            Assert.True(length <= Math.Min(positions, Allocated));
            if (positions > Room)
            {
                throw new OutOfVideoMemoryException($"no room for {positions}");
            }
            Allocated = positions;
        }

        public KvLayerState Save(int length) => new() { Length = length };
        public void Load(KvLayerState state) { }
        public void Dispose() { }
    }

    private sealed class FakeBlock(FakeLayer layer) : IAttentionBlock
    {
        public int Layer => 0;
        public BlockKind Kind => BlockKind.Attention;
        public string Device => "gpu";
        public IKvLayer CreateKvLayer(int capacity) => layer;
        public void Run(HiddenState hidden, in BlockContext ctx) { }
        public void Dispose() { }
    }

    /// <summary>Gives the layer <c>Grant</c> more positions of room per call, <c>Calls</c> times.</summary>
    private sealed class FakeReclaim(FakeLayer layer) : IKvReclaim
    {
        public int Calls, Grant;
        public ulong ReturnedBytes;

        public ulong Reclaim(ulong bytes, string reason)
        {
            if (Calls == 0)
            {
                return 0;
            }
            Calls--;
            layer.Room += Grant;
            return (ulong)Grant;
        }

        public void Returned(ulong bytes) => ReturnedBytes += bytes;
    }

    private static (KvCache Kv, FakeLayer Layer, FakeReclaim Reclaim) Create(int capacity, int start)
    {
        var layer = new FakeLayer(capacity, start);
        var reclaim = new FakeReclaim(layer);
        return (new KvCache([new FakeBlock(layer)], capacity) { Reclaim = reclaim }, layer, reclaim);
    }

    [Fact]
    public void GrowsInStepsUpToTheCapacity()
    {
        (KvCache kv, FakeLayer layer, _) = Create(3 * KvCache.InitialPositions + 100, KvCache.InitialPositions);
        kv.Reserve(10);
        Assert.Equal(KvCache.InitialPositions, layer.Allocated);
        kv.Reserve(KvCache.InitialPositions + 1);
        Assert.Equal(2 * KvCache.InitialPositions, layer.Allocated);
        kv.Reserve(3 * KvCache.InitialPositions + 1);
        Assert.Equal(kv.Capacity, layer.Allocated);
    }

    [Fact]
    public void TakesVramBackWhenAGrowthDoesNotFit()
    {
        (KvCache kv, FakeLayer layer, FakeReclaim reclaim) = Create(4 * KvCache.InitialPositions, KvCache.InitialPositions);
        layer.Room = KvCache.InitialPositions;
        reclaim.Calls = 1;
        reclaim.Grant = KvCache.InitialPositions;
        kv.Reserve(KvCache.InitialPositions + 1);
        Assert.Equal(2 * KvCache.InitialPositions, layer.Allocated);
        Assert.Equal(0, reclaim.Calls);
    }

    [Fact]
    public void GrowsJustEnoughWhenAFullStepDoesNotFit()
    {
        (KvCache kv, FakeLayer layer, _) = Create(4 * KvCache.InitialPositions, KvCache.InitialPositions);
        layer.Room = KvCache.InitialPositions + 10;
        kv.Reserve(KvCache.InitialPositions + 5);
        Assert.Equal(KvCache.InitialPositions + 5, layer.Allocated);
    }

    [Fact]
    public void StopsWithAClearErrorWhenNothingIsLeft()
    {
        (KvCache kv, FakeLayer layer, _) = Create(4 * KvCache.InitialPositions, KvCache.InitialPositions);
        layer.Room = KvCache.InitialPositions;
        int[] tokens = Enumerable.Range(0, 100).ToArray();
        kv.Stage(tokens);
        kv.Advance(tokens.Length);
        var e = Assert.Throws<ContextOverflowException>(() => kv.Reserve(KvCache.InitialPositions + 1));
        Assert.Contains($"cannot grow past {KvCache.InitialPositions} tokens", e.Message);
        Assert.Equal(KvCache.InitialPositions, layer.Allocated);
        Assert.Equal(100, kv.Length);
    }

    [Fact]
    public void ShrinksAndReturnsTheVramForAShortContext()
    {
        (KvCache kv, FakeLayer layer, FakeReclaim reclaim) = Create(8 * KvCache.InitialPositions, KvCache.InitialPositions);
        kv.Reserve(6 * KvCache.InitialPositions);
        long grown = layer.Allocated;
        kv.Stage(Enumerable.Range(0, 100).ToArray());
        kv.Advance(100);
        kv.Truncate(10);
        Assert.Equal(KvCache.InitialPositions, layer.Allocated);
        Assert.Equal((ulong)(grown - KvCache.InitialPositions), reclaim.ReturnedBytes);
    }
}
