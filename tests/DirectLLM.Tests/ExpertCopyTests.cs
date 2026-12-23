using System.Collections.Concurrent;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;

namespace DirectLLM.Tests;

/// <summary>The CPU side of the expert uploads without a device: the pieces of a parallel copy
/// (<see cref="ExpertPieces"/>), and the stream that takes any number of experts through a ring of staging buffers
/// (<see cref="ExpertCopyStream"/>), against a target that plays the GPU.</summary>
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

    /// <summary>A ring of staging buffers and a GPU that runs the queued copies late: a copy is done only after a few
    /// polls or when somebody waits for it. It checks the order of everything it is asked to do.</summary>
    private sealed class LateGpu(Experts experts, int ring, int polls) : IExpertCopyTarget, IDisposable
    {
        private readonly byte* _ring = (byte*)NativeMemory.AlignedAlloc((nuint)(ring * experts.Bytes), 64);
        private readonly int[] _reading = Enumerable.Repeat(-1, ring).ToArray();
        private readonly Queue<int> _copies = new();
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private int _polls;

        public List<int> Opened { get; } = [];

        public List<int> Queued { get; } = [];

        public int Waits { get; private set; }

        public Action<int>? OnQueue { get; set; }

        public Action<int>? OnWait { get; set; }

        public int Capacity => ring;

        private byte* Staging(int index) => _ring + index % ring * experts.Bytes;

        public byte* TryOpen(int index)
        {
            CheckThread();
            Assert.Equal(Opened.Count, index);
            if (_copies.Count > 0 && ++_polls % polls == 0)
            {
                CopyOne();
            }
            if (_reading[index % ring] >= 0)
            {
                return null;
            }
            // Whatever is still in the buffer must not pass for the expert.
            new Span<byte>(Staging(index), (int)experts.Bytes).Fill(0xCD);
            Opened.Add(index);
            return Staging(index);
        }

        public void WaitOpen(int index)
        {
            CheckThread();
            Assert.Equal(Opened.Count, Queued.Count); // nothing open: the stream would hold up nobody
            Waits++;
            OnWait?.Invoke(index);
            while (_reading[index % ring] >= 0)
            {
                CopyOne();
            }
        }

        public void Queue(int index)
        {
            CheckThread();
            Assert.Equal(Queued.Count, index);
            Assert.True(experts.Holds(Staging(index), index), $"expert {index} queued before it was copied");
            OnQueue?.Invoke(index);
            Queued.Add(index);
            _reading[index % ring] = index;
            _copies.Enqueue(index);
        }

        /// <summary>Runs the copies still queued.</summary>
        public void Finish()
        {
            while (_copies.Count > 0)
            {
                CopyOne();
            }
        }

        private void CopyOne()
        {
            int index = _copies.Dequeue();
            Assert.True(experts.Holds(Staging(index), index), $"expert {index}'s staging buffer changed under the GPU");
            Buffer.MemoryCopy(Staging(index), experts.Slot(index), experts.Bytes, experts.Bytes);
            _reading[index % ring] = -1;
        }

        private void CheckThread() => Assert.Equal(_thread, Environment.CurrentManagedThreadId);

        public void Dispose() => NativeMemory.AlignedFree(_ring);
    }

    /// <summary>Every expert reaches its slot, queued in order, whatever the ring (also smaller than the experts) and the
    /// number of threads (also more than cores).</summary>
    [Theory]
    [InlineData(1, 2)]
    [InlineData(2, 3)]
    [InlineData(8, 2)]
    [InlineData(8, 5)]
    [InlineData(8, 64)]
    [InlineData(40, 4)]
    public void TheStreamQueuesFullBuffersInOrder(int threads, int ring)
    {
        WorkerThreads.Run(() =>
        {
            var stream = new ExpertCopyStream();
            using var pool = new CpuThreadPool(threads);
            foreach ((int count, int polls) in new[] { (1, 1), (ring, 3), (50, 1), (50, 7), (50, int.MaxValue) })
            {
                using var x = new Experts(count, 241, 100, 300);
                using var gpu = new LateGpu(x, ring, polls);
                stream.Run(pool, x.Weights, count, gpu);
                gpu.Finish();
                Assert.Equal(count, stream.Queued);
                Assert.Equal(count * x.Bytes, stream.Bytes);
                Assert.Equal(Enumerable.Range(0, count), gpu.Queued);
                for (int e = 0; e < count; e++)
                {
                    Assert.True(x.Holds(x.Slot(e), e), $"{count} experts, {polls} polls: expert {e}");
                }
                if (polls == int.MaxValue && ring < count)
                {
                    Assert.True(gpu.Waits > 0);
                }
            }
        }, hang: TimeSpan.FromSeconds(60));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void TheStreamCopiesOnAsManyThreadsAsAsked(int threads)
    {
        WorkerThreads.Run(() =>
        {
            using var x = new Experts(40, 241, 100, 300);
            using var pool = new CpuThreadPool(6);
            using var gpu = new LateGpu(x, 8, 2);
            var used = new ConcurrentDictionary<int, bool>();
            var stream = new ExpertCopyStream { BeforePiece = _ => used[Environment.CurrentManagedThreadId] = true };
            stream.Run(pool, x.Weights, 40, gpu, threads: threads);
            gpu.Finish();
            Assert.InRange(used.Count, 1, threads);
            Assert.All(Enumerable.Range(0, 40), e => Assert.True(x.Holds(x.Slot(e), e)));
        });
    }

    [Fact]
    public void ThreadsFollowTheShareOfPagesNotMapped()
    {
        var t = new UploadThreads(8, 2);
        Assert.Equal([2, 2, 8, 8], new[] { 0, 0.05, 0.1, 1 }.Select(u => t.For(u, 16)));
        Assert.Equal([2, 4, 4], new[] { 0, 1.0, 0.1 }.Select(u => t.For(u, 4))); // a pool smaller than asked
        Assert.Equal([1, 1], new[] { 0, 1.0 }.Select(u => t.For(u, 1)));
        Assert.Equal([6, 6], new[] { 0, 1.0 }.Select(u => new UploadThreads(6, 6).For(u, 8)));
        Assert.Equal([8, 1], new[] { 0, 1.0 }.Select(u => new UploadThreads(1, 8).For(u, 8)));
    }

    /// <summary>The pages of a mapped file count as mapped once this process touched them, although the file is in the page
    /// cache before.</summary>
    [SkippableFact]
    public void AMappedFilesPagesAreInTheWorkingSetOnceTouched()
    {
        Skip.IfNot(OperatingSystem.IsWindows(), "Windows' working set");
        const int page = 64 << 10, pages = 32;
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, new byte[page * pages]);
            using MemoryMappedFile file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            using MemoryMappedViewAccessor view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* p = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            try
            {
                SystemMemory.PageQuery[] sample = Enumerable.Range(0, pages)
                    .Select(i => new SystemMemory.PageQuery { Address = (nint)(p + i * page + page / 2) }).ToArray();
                Assert.Equal(0, SystemMemory.InWorkingSet(sample));
                int sum = 0;
                for (int i = 0; i < pages / 2; i++)
                {
                    sum += Volatile.Read(ref p[i * page + page / 2]);
                }
                Assert.Equal(0, sum);
                Assert.Equal(pages / 2, SystemMemory.InWorkingSet(sample));
            }
            finally
            {
                view.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>While the GPU holds every staging buffer the workers block instead of spinning, every one of them, and
    /// the next expert, a failure of the target and a cancellation wake them.</summary>
    [Theory]
    [InlineData(-1, false)]
    [InlineData(7, false)]
    [InlineData(7, true)]
    public void WorkersBlockWhileTheRingIsFull(int ending, bool cancel)
    {
        WorkerThreads.Run(() =>
        {
            const int threads = 6, count = 12, ring = 2;
            using var x = new Experts(count, 241, 100, 300);
            using var pool = new CpuThreadPool(threads);
            using var cts = new CancellationTokenSource();
            var stream = new ExpertCopyStream();
            int asleep = 0;
            using var gpu = new LateGpu(x, ring, int.MaxValue);
            gpu.OnWait = index =>
            {
                Assert.True(SpinWait.SpinUntil(() => stream.Blocked == threads - 1, WorkerThreads.Hang),
                    $"{stream.Blocked} of {threads - 1} workers blocked");
                asleep++;
                if (index >= ending && ending >= 0)
                {
                    if (!cancel)
                    {
                        throw new InvalidOperationException("lost");
                    }
                    cts.Cancel();
                }
            };
            if (ending < 0)
            {
                stream.Run(pool, x.Weights, count, gpu, cts.Token);
                gpu.Finish();
                Assert.All(Enumerable.Range(0, count), e => Assert.True(x.Holds(x.Slot(e), e)));
            }
            else
            {
                Exception e = Assert.ThrowsAny<Exception>(() => stream.Run(pool, x.Weights, count, gpu, cts.Token));
                Assert.True(cancel ? e is OperationCanceledException : e.Message == "lost", e.ToString());
            }
            Assert.True(asleep > 0);
            Assert.Equal(0, stream.Blocked);
        });
    }

    /// <summary>A worker's exception ends the stream on the calling thread, after every worker has left it, and the stream
    /// works again afterwards.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(17)]
    [InlineData(95)]
    public void AFailedPieceEndsTheStream(int failing)
    {
        WorkerThreads.Run(() =>
        {
            using var x = new Experts(40, 241, 100, 300);
            using var pool = new CpuThreadPool(6);
            var stream = new ExpertCopyStream();
            int inside = 0;
            stream.BeforePiece = piece =>
            {
                Interlocked.Increment(ref inside);
                Thread.Yield();
                Interlocked.Decrement(ref inside);
                if (piece == failing)
                {
                    throw new IOException("boom");
                }
            };
            using (var gpu = new LateGpu(x, 4, 2))
            {
                Exception e = Assert.ThrowsAny<Exception>(() => stream.Run(pool, x.Weights, 40, gpu));
                Assert.Equal("boom", (e as AggregateException)?.InnerException?.Message ?? e.Message);
                Assert.Equal(0, Volatile.Read(ref inside));
                Assert.Equal(gpu.Queued.Count, stream.Queued);
                Assert.True(stream.Queued <= failing / ExpertPieces.Of(x.Bytes));
            }
            stream.BeforePiece = null;
            using var again = new LateGpu(x, 4, 2);
            stream.Run(pool, x.Weights, 40, again);
            Assert.Equal(40, stream.Queued);
        });
    }

    /// <summary>An exception of the target (a lost device, a failed pass) and a cancellation end the stream too; the
    /// experts queued before stay queued.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFailedTargetAndACancellationEndTheStream(bool cancel)
    {
        WorkerThreads.Run(() =>
        {
            using var x = new Experts(40, 241, 100, 300);
            using var pool = new CpuThreadPool(4);
            using var cts = new CancellationTokenSource();
            using var gpu = new LateGpu(x, 4, 2);
            gpu.OnQueue = i =>
            {
                if (i == 11 && !cancel)
                {
                    throw new InvalidOperationException("lost");
                }
                if (i == 10 && cancel)
                {
                    cts.Cancel();
                }
            };
            var stream = new ExpertCopyStream();
            Exception e = Assert.ThrowsAny<Exception>(() => stream.Run(pool, x.Weights, 40, gpu, cts.Token));
            Assert.True(cancel ? e is OperationCanceledException : e.Message == "lost", e.ToString());
            Assert.Equal(11, stream.Queued);
            Assert.Equal(Enumerable.Range(0, 11), gpu.Queued);
        });
    }

    /// <summary>The pool disposed while a stream runs: the stream completes or throws, and never hangs.</summary>
    [Fact]
    public void APoolDisposedMeanwhileDoesNotHangTheStream()
    {
        for (int round = 0; round < 20; round++)
        {
            using var x = new Experts(30, 50, 50, 50);
            var pool = new CpuThreadPool(4);
            using var started = new ManualResetEventSlim();
            var stream = new ExpertCopyStream { BeforePiece = _ => started.Set() };
            Thread caller = WorkerThreads.Start(() =>
            {
                using var gpu = new LateGpu(x, 3, 2);
                try
                {
                    stream.Run(pool, x.Weights, 30, gpu);
                }
                catch (ObjectDisposedException)
                {
                }
            }, "stream");
            Assert.True(started.Wait(WorkerThreads.Hang));
            WorkerThreads.Run(pool.Dispose, "dispose");
            Assert.True(caller.Join(WorkerThreads.Hang), "the stream hung");
        }
    }

    [Fact]
    public void AnotherStreamAllocatesNothing()
    {
        using var x = new Experts(20, 100, 100, 100);
        using var pool = new CpuThreadPool(3);
        using var gpu = new Discard(x);
        var stream = new ExpertCopyStream();
        stream.Run(pool, x.Weights, 20, gpu);
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 50; i++)
        {
            stream.Run(pool, x.Weights, 20, gpu);
        }
        Assert.Equal(before, GC.GetAllocatedBytesForCurrentThread());
    }

    /// <summary>A target without a GPU: every buffer is free at once.</summary>
    private sealed class Discard(Experts experts) : IExpertCopyTarget, IDisposable
    {
        private readonly byte* _ring = (byte*)NativeMemory.AlignedAlloc((nuint)(2 * experts.Bytes), 64);

        public int Capacity => 2;

        public byte* TryOpen(int index) => _ring + index % 2 * experts.Bytes;

        public void WaitOpen(int index)
        {
        }

        public void Queue(int index)
        {
        }

        public void Dispose() => NativeMemory.AlignedFree(_ring);
    }
}
