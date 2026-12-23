using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Tests;

/// <summary>The CPU side of the expert uploads without a device: the pieces of a parallel copy
/// (<see cref="ExpertPieces"/>).</summary>
public sealed unsafe class ExpertCopyTests
{
    /// <summary>Experts in host memory (random bytes, the matrices apart) and a slot for each.</summary>
    private sealed class Experts : IDisposable
    {
        private readonly byte* _source, _slots;

        /// <param name="gateRows">Rows of 1088 bytes of an expert's gate, up and down matrix.</param>
        public Experts(int count, int gateRows, int upRows, int downRows)
        {
            const int cols = 1024;
            long row = GgmlTypeInfo.RowSize(GgmlType.Q8_0, cols);
            Bytes = row * (gateRows + upRows + downRows);
            long stride = Bytes + 3 * 64;
            _source = (byte*)NativeMemory.AlignedAlloc((nuint)(count * stride), 64);
            _slots = (byte*)NativeMemory.AlignedAlloc((nuint)(count * Bytes), 64);
            new Random(17).NextBytes(new Span<byte>(_source, checked((int)(count * stride))));
            new Span<byte>(_slots, checked((int)(count * Bytes))).Clear();
            Weights = new ExpertWeights[count];
            for (int e = 0; e < count; e++)
            {
                byte* gate = _source + e * stride, up = gate + gateRows * row + 64, down = up + upRows * row + 64;
                Weights[e] = new ExpertWeights(new WeightRef("g", GgmlType.Q8_0, cols, gateRows, gate),
                    new WeightRef("u", GgmlType.Q8_0, cols, upRows, up),
                    new WeightRef("d", GgmlType.Q8_0, cols, downRows, down));
            }
        }

        public ExpertWeights[] Weights { get; }

        public long Bytes { get; }

        public byte* Slot(int e) => _slots + e * Bytes;

        /// <summary>Whether <paramref name="slot"/> holds expert <paramref name="e"/>: gate, up and down back to
        /// back.</summary>
        public bool Holds(byte* slot, int e)
        {
            foreach (WeightRef w in (WeightRef[])[Weights[e].Gate, Weights[e].Up, Weights[e].Down])
            {
                if (!new ReadOnlySpan<byte>(w.Data, (int)w.ByteSize).SequenceEqual(new ReadOnlySpan<byte>(slot, (int)w.ByteSize)))
                {
                    return false;
                }
                slot += w.ByteSize;
            }
            return true;
        }

        public void Dispose()
        {
            NativeMemory.AlignedFree(_source);
            NativeMemory.AlignedFree(_slots);
        }
    }

    [Theory]
    [InlineData(1, 1, 1)] // less than a piece
    [InlineData(241, 100, 300)] // matrices that end inside pieces
    [InlineData(700, 10, 500)] // a matrix over several pieces
    public void PiecesCoverEveryExpertOnce(int gateRows, int upRows, int downRows)
    {
        using var x = new Experts(5, gateRows, upRows, downRows);
        using var pool = new CpuThreadPool(4);
        var pieces = new ExpertPieces();
        int each = ExpertPieces.Of(x.Bytes);
        pieces.Clear(5, 5 * each);
        for (int e = 0; e < 5; e++)
        {
            Assert.Equal(each, pieces.Add(x.Slot(e), x.Weights[e]));
        }
        Assert.Equal((5, 5 * each, 5 * x.Bytes), (pieces.Experts, pieces.Count, pieces.Bytes));
        Assert.Equal(Enumerable.Range(0, 5 * each).Select(p => p / each), Enumerable.Range(0, 5 * each).Select(pieces.ExpertOf));
        pool.For(pieces.Count, pieces.CopyRange);
        for (int e = 0; e < 5; e++)
        {
            Assert.True(x.Holds(x.Slot(e), e), $"expert {e}");
        }
    }

    [Fact]
    public void AnotherCopyAllocatesNothing()
    {
        using var x = new Experts(4, 100, 100, 100);
        using var pool = new CpuThreadPool(2);
        var pieces = new ExpertPieces();
        Action<int, int> copy = pieces.CopyRange;
        void Copy()
        {
            pieces.Clear(4, 4 * ExpertPieces.Of(x.Bytes));
            for (int e = 0; e < 4; e++)
            {
                pieces.Add(x.Slot(e), x.Weights[e]);
            }
            pool.For(pieces.Count, copy);
        }
        Copy();
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++)
        {
            Copy();
        }
        Assert.Equal(before, GC.GetAllocatedBytesForCurrentThread());
    }
}
