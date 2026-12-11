using System.Runtime.InteropServices;
using DirectLLM.Storage;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The unbuffered expert file reader against a temp file of known content: read planning (alignment,
/// merging, splitting), the bytes it returns, advisory groups, and its failure paths (the unbuffered fallback,
/// injected errors, Dispose with reads stuck in flight).</summary>
public class ExpertFileReaderTests(ITestOutputHelper output)
{
    [Fact]
    public void PlanAlignsMergesAndSplits()
    {
        const int align = 4096, max = 64 << 10;
        FileExtent[] extents =
        [
            new(10_000, 5_000, 0),          // [8192, 16384)
            new(15_000, 1_000, 100_000),    // overlaps the previous aligned range: merged
            new(16_384, 100, 200_000),      // touches it: merged
            new(200_000, 3_000, 300_000),   // far: own read
            new(300_001, 150_000, 400_000), // larger than one read: split
            new(420_000, 10, 50_000),       // inside the split extent, after its first piece
        ];
        (FileReadOp[] ops, FileExtent[] pieces) = ExpertFileReader.Plan(extents, align, max);
        foreach (FileReadOp op in ops)
        {
            Assert.Equal(0, op.Offset % align);
            Assert.Equal(0, op.Length % align);
            Assert.True(op.Length <= max);
            for (int p = op.FirstPiece; p < op.FirstPiece + op.PieceCount; p++)
            {
                Assert.True(pieces[p].Offset >= op.Offset && pieces[p].Offset + pieces[p].Length <= op.Offset + op.Length);
            }
        }
        Assert.Equal(3, ops[0].PieceCount);
        Assert.Equal(200_000 / align * align, ops[1].Offset);
        Assert.Equal(150_000, pieces.Where(p => p.Destination >= 400_000).Sum(p => p.Length));
        Assert.True(ops.Length >= 5); // 1 + 1 + at least 3 for the split extent
        // Pieces of the split extent land back to back.
        FileExtent[] split = pieces.Where(p => p.Destination >= 400_000).ToArray();
        for (int i = 1; i < split.Length; i++)
        {
            Assert.Equal(split[i - 1].Offset + split[i - 1].Length, split[i].Offset);
            Assert.Equal(split[i - 1].Destination + (nint)split[i - 1].Length, split[i].Destination);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public unsafe void ReaderReturnsTheRequestedBytes(bool unbuffered)
    {
        const long length = (5 << 20) + 1234; // not a multiple of the sector size
        string path = PatternFile(length);
        try
        {
            using var reader = new ExpertFileReader(path, queueDepth: 4, maxReadBytes: 1 << 20, unbuffered);
            output.WriteLine($"unbuffered requested {unbuffered}, used {reader.Unbuffered}");
            var rng = new Random(5);
            (long Offset, long Length)[] want =
            [
                (0, 1), (1, 4095), (4095, 2), (777_777, 300_000), (1_077_777, 12_345), // adjacent: merged
                (2_000_003, 2_500_000), // several reads
                (length - 3000, 3000), // ends at the unaligned end of the file
                ..Enumerable.Range(0, 20).Select(_ => ((long)rng.Next(0, (int)length - 70_000), (long)rng.Next(1, 70_000))),
            ];
            long total = want.Sum(w => w.Length);
            byte* buffer = (byte*)NativeMemory.Alloc((nuint)total);
            try
            {
                var extents = new List<FileExtent>();
                long at = 0;
                foreach ((long o, long n) in want)
                {
                    extents.Add(new FileExtent(o, n, (nint)(buffer + at)));
                    at += n;
                }
                ReadGroup g = reader.Submit(extents.ToArray());
                g.Wait();
                g.ThrowIfFailed();
                Assert.True(g.ReadCount < extents.Count + 3, $"{g.ReadCount} reads for {extents.Count} extents");
                at = 0;
                foreach ((long o, long n) in want)
                {
                    for (long i = 0; i < n; i++)
                    {
                        if (buffer[at + i] != Pattern(o + i))
                        {
                            Assert.Fail($"extent ({o}, {n}): byte {i} differs");
                        }
                    }
                    at += n;
                }
                Assert.InRange(reader.BytesRead, 1, g.ReadBytes); // the last read stops at the end of the file
                // Adjacent extents (gate | up | down style) become one read.
                ReadGroup merged = reader.Submit([new(8192, 1000, (nint)buffer), new(9192, 1000, (nint)(buffer + 1000)),
                    new(10192, 1000, (nint)(buffer + 2000))]);
                merged.Wait();
                merged.ThrowIfFailed();
                Assert.Equal(1, merged.ReadCount);
                Assert.Equal(Pattern(9192), buffer[1000]);
                Assert.Throws<ArgumentOutOfRangeException>(() => reader.Submit([new(length - 10, 11, (nint)buffer)]));
            }
            finally
            {
                NativeMemory.Free(buffer);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void AdvisoryGroupsCompleteAndRunCallbacks()
    {
        string path = PatternFile(1 << 20);
        try
        {
            using var reader = new ExpertFileReader(path, queueDepth: 2);
            var buf = new byte[64 * 1024];
            var handle = GCHandle.Alloc(buf, GCHandleType.Pinned);
            try
            {
                int called = 0;
                ReadGroup g = reader.Submit([new FileExtent(100, buf.Length, handle.AddrOfPinnedObject())], advisory: true,
                    onComplete: _ => Interlocked.Increment(ref called));
                g.Wait();
                Assert.Equal(1, called); // runs before waiters wake
                Assert.Equal(Pattern(100), buf[0]);
            }
            finally
            {
                handle.Free();
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    internal static IOException Injected(string what = "injected read failure") => new(what);

    /// <summary>ERROR_INVALID_PARAMETER as RandomAccess reports it when a volume refuses an unbuffered read.</summary>
    private static IOException Refused() => new("injected: unbuffered read refused", unchecked((int)0x80070057));

    [Fact]
    public void PlanAndReaderRejectReadsSmallerThanThreeBlocks()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => ExpertFileReader.Plan([new(0, 100_000, 0)], 4096, 2 * 4096));
        (FileReadOp[] ops, _) = ExpertFileReader.Plan([new(5, 100_000, 0)], 4096, 3 * 4096); // terminates
        Assert.All(ops, o => Assert.True(o.Length <= 3 * 4096));
        string path = PatternFile(1 << 16);
        try
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new ExpertFileReader(path, maxReadBytes: 8192));
            using var reader = new ExpertFileReader(path, maxReadBytes: 3 * 65536);
            output.WriteLine($"sector {reader.SectorSize}, alignment {reader.Alignment}, unbuffered {reader.Unbuffered}");
            Assert.True(reader.SectorSize >= 512 && (reader.SectorSize & (reader.SectorSize - 1)) == 0);
            Assert.True(reader.Alignment >= ExpertFileReader.DefaultAlignment && reader.Alignment % reader.SectorSize == 0);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>Several lanes hit the "unbuffered refused" error at once: one switches to buffered reads, the others
    /// retry on the new handle instead of failing (review bug 1).</summary>
    [Fact]
    public unsafe void UnbufferedFallbackOnSeveralLanesAtOnce()
    {
        const long length = 8 << 20;
        string path = PatternFile(length);
        try
        {
            var logs = new List<string>();
            using var reader = new ExpertFileReader(path, queueDepth: 4, maxReadBytes: 1 << 20, log: s =>
            {
                lock (logs)
                {
                    logs.Add(s);
                }
            });
            Skip.IfNot(reader.Unbuffered, "the temp volume refuses unbuffered reads");
            using var barrier = new Barrier(4);
            int refused = 0;
            reader.ReadFault = (_, _, unbuffered, _) =>
            {
                if (!unbuffered)
                {
                    return null;
                }
                barrier.SignalAndWait(TimeSpan.FromSeconds(5)); // every lane is inside an unbuffered read
                Interlocked.Increment(ref refused);
                return Refused();
            };
            const int n = 4, size = 100_000;
            byte* buffer = (byte*)NativeMemory.Alloc(n * size);
            try
            {
                // Four far-apart extents: four separate reads, one per lane.
                var extents = Enumerable.Range(0, n)
                    .Select(i => new FileExtent(i * (2L << 20) + 17, size, (nint)(buffer + i * size))).ToArray();
                ReadGroup g = reader.Submit(extents);
                Assert.True(g.Wait(TimeSpan.FromSeconds(30)));
                g.ThrowIfFailed();
                Assert.Equal(4, refused);
                Assert.False(reader.Unbuffered);
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < size; j += 997)
                    {
                        Assert.Equal(Pattern(extents[i].Offset + j), buffer[i * size + j]);
                    }
                }
                Assert.Single(logs, s => s.Contains("buffered"));
            }
            finally
            {
                NativeMemory.Free(buffer);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public unsafe void InjectedReadErrorsFailTheGroup()
    {
        string path = PatternFile(1 << 20);
        try
        {
            using var reader = new ExpertFileReader(path, queueDepth: 2);
            reader.ReadFault = (offset, _, _, _) => offset >= 512 << 10 ? Injected() : null;
            byte* buffer = (byte*)NativeMemory.Alloc(2 << 10);
            try
            {
                ReadGroup ok = reader.Submit([new(100, 1000, (nint)buffer)]);
                ok.Wait();
                ok.ThrowIfFailed();
                ReadGroup bad = reader.Submit([new(100, 1000, (nint)buffer), new(600 << 10, 1000, (nint)(buffer + 1000))]);
                bad.Wait();
                Assert.True(bad.Failed);
                Assert.Throws<IOException>(bad.ThrowIfFailed);
                Assert.Throws<IOException>(() => reader.Read([new(700 << 10, 10, (nint)buffer)]));
            }
            finally
            {
                NativeMemory.Free(buffer);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>Dispose with reads in flight (stuck until cancelled) and queued: queued groups fail at once, the
    /// stuck reads are cancelled after the grace period, and every group completes.</summary>
    [Fact]
    public unsafe void DisposeCancelsReadsInFlightAndFailsQueuedOnes()
    {
        string path = PatternFile(4 << 20);
        try
        {
            var reader = new ExpertFileReader(path, queueDepth: 2) { DisposeGrace = TimeSpan.FromMilliseconds(200) };
            int entered = 0;
            reader.ReadFault = (_, _, _, ct) =>
            {
                Interlocked.Increment(ref entered);
                ct.WaitHandle.WaitOne(); // a stuck disk, released only by the cancellation
                return new OperationCanceledException(ct);
            };
            byte* buffer = (byte*)NativeMemory.Alloc(64 << 10);
            try
            {
                var groups = Enumerable.Range(0, 6)
                    .Select(i => reader.Submit([new(i * (512L << 10), 4096, (nint)buffer)], advisory: i % 2 == 1)).ToList();
                WorkerThreads.WaitUntil(() => Volatile.Read(ref entered) == 2, "both lanes inside a read");
                // Dispose returns after the grace periods (its own Join timeouts); without the cancellation it would
                // wait for the stuck reads forever. A thread of the workers' priority, so the guard measures a hang
                // and not how long a busy machine left a normal-priority test thread waiting.
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                WorkerThreads.Run(reader.Dispose, "reader-dispose");
                output.WriteLine($"dispose took {System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F0} ms");
                Assert.All(groups, g =>
                {
                    Assert.True(g.IsCompleted);
                    Assert.True(g.Failed);
                });
                Assert.Throws<ObjectDisposedException>(() => reader.Submit([new(0, 10, (nint)buffer)]));
                reader.Dispose(); // idempotent
            }
            finally
            {
                NativeMemory.Free(buffer);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>A read that ignores cancellation (hung driver): Dispose gives up after two grace periods, fails its
    /// group, and the lane never writes into the destination afterwards.</summary>
    [Fact]
    public unsafe void DisposeAbandonsLanesStuckForever()
    {
        string path = PatternFile(1 << 20);
        using var release = new ManualResetEventSlim(false);
        byte* buffer = (byte*)NativeMemory.Alloc(4096);
        try
        {
            new Span<byte>(buffer, 4096).Fill(0xCC);
            var logs = new List<string>();
            var reader = new ExpertFileReader(path, queueDepth: 1, log: s => logs.Add(s))
            {
                DisposeGrace = TimeSpan.FromMilliseconds(150),
            };
            int entered = 0;
            reader.ReadFault = (_, _, _, _) =>
            {
                Interlocked.Increment(ref entered);
                release.Wait(TimeSpan.FromSeconds(30));
                return null; // then reads for real (or fails on the closed handle)
            };
            ReadGroup g = reader.Submit([new(0, 4096, (nint)buffer)]);
            WorkerThreads.WaitUntil(() => Volatile.Read(ref entered) == 1, "the lane inside its read");
            // The read never ends: Dispose must give up on it (a hang otherwise).
            WorkerThreads.Run(reader.Dispose, "reader-dispose");
            Assert.True(g.IsCompleted && g.Failed);
            Assert.Contains(logs, s => s.Contains("abandoned"));
            release.Set();
            Thread.Sleep(300); // let the lane finish its read
            Assert.True(new ReadOnlySpan<byte>(buffer, 4096).IndexOfAnyExcept((byte)0xCC) < 0,
                "an abandoned lane wrote into the destination");
        }
        finally
        {
            release.Set();
            Thread.Sleep(50);
            NativeMemory.Free(buffer);
            File.Delete(path);
        }
    }
}
