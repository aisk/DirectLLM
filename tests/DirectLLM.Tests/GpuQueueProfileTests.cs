using System.Diagnostics;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The stamps of <c>profile=queue</c> on a device of their own: idle gaps found, back-to-back work not
/// called idle, what begin stamps mark on this adapter, the copy queue's lists, and no trace of it when off.</summary>
public abstract class QueueProfileChecks(DeviceFixture fixture, ITestOutputHelper output) : IDisposable
{
    private const int Values = 1 << 20;

    private readonly List<string> _messages = [];

    private GpuDevice Open(bool stamps = true, int capacity = 1024)
    {
        fixture.RequireAdapter();
        var gpu = new GpuDevice(new GpuDeviceOptions
        {
            AdapterIndex = fixture.AdapterIndex ?? -1, QueueTimestamps = stamps, TimestampCapacity = capacity,
            DebugLayer = TestEnvironment.D3D12Debug, DebugMessages = _messages.Add,
        });
        Assert.True(gpu.DebugLayerActive || !TestEnvironment.D3D12Debug,
            "the D3D12 debug layer is not installed (Windows optional feature Graphics Tools)");
        return gpu;
    }

    /// <summary>Under DLLM_D3D12_DEBUG=1: prints what the debug layer said; an error fails the test.</summary>
    public void Dispose()
    {
        foreach (string m in _messages)
        {
            output.WriteLine(m);
        }
        Assert.DoesNotContain(_messages, m => m.StartsWith("D3D12 Error", StringComparison.Ordinal) ||
            m.StartsWith("D3D12 Corruption", StringComparison.Ordinal));
    }

    private QueueTimeline Report(GpuDevice gpu)
    {
        output.WriteLine($"{gpu.AdapterName}, driver {gpu.DriverVersion}");
        output.WriteLine(gpu.QueueProfiler!.EndWindow());
        return gpu.QueueProfiler.Last!;
    }

    [SkippableFact]
    public void AGapBetweenSubmissionsIsIdleTimeOfTheSecond()
    {
        using GpuDevice gpu = Open();
        var kernels = new GpuKernels(gpu);
        using GpuBuffer a = gpu.CreateBuffer(Values * 4, GpuBufferKind.Device, "a");
        using GpuBuffer b = gpu.CreateBuffer(Values * 4, GpuBufferKind.Device, "b");
        kernels.SiluMul(a, b, Values); // compiles the kernel
        gpu.Flush();
        gpu.QueueProfiler!.ProbeBeginStamps();

        gpu.QueueProfiler.BeginWindow();
        kernels.SiluMul(a, b, Values);
        ulong first = gpu.Submit("first");
        Thread.Sleep(50);
        Assert.True(gpu.IsComplete(first));
        kernels.SiluMul(a, b, Values);
        gpu.Wait(gpu.Submit("second"));
        QueueTimeline apart = Report(gpu);
        Assert.Empty(apart.Distrust);
        Assert.Equal(2, apart.Submissions);
        Assert.True(apart.Labels["second"].IdleMs >= 40, $"{apart.Labels["second"].IdleMs} ms idle");
        Assert.True(apart.Labels["second"].SeenIdleMs <= apart.Labels["second"].IdleMs + QueueTimeline.ToleranceMs);
        Assert.Equal(1, apart.Labels["second"].Drained);

        gpu.QueueProfiler.BeginWindow();
        for (int i = 0; i < 20; i++)
        {
            kernels.SiluMul(a, b, Values); // long enough to cover the next recording
        }
        gpu.Submit("first");
        kernels.SiluMul(a, b, Values);
        gpu.Wait(gpu.Submit("second"));
        QueueTimeline together = Report(gpu);
        Assert.True(together.ClocksAgree);
        Assert.True(together.Labels["second"].IdleMs < 1, $"{together.Labels["second"].IdleMs} ms idle");
    }

    /// <summary>An end stamp taken before its list is done would pass for idle time, and no clock check sees it: only
    /// the fence does. The list ends in work of milliseconds a piece (a GEMM; a copy to system memory, as a routing
    /// readback ends), so a stamp that misses the last one is early by more than the limit.
    ///
    /// The CPU polls the fence instead of blocking on an event, whose wake-up alone can take most of a millisecond.
    /// It can still lose its core for as long as a list runs, often so under the debug layer, and sees the fence late.
    /// That leaves the time from the submit to the end stamp as it is, while an early stamp shortens it by as much as it
    /// is early: <see cref="EarlyRounds"/> asks for both. When every list has the error none is shorter than another,
    /// but then the smallest gap has it too, and next to no delay of the CPU. (Not asked of WARP: its worker threads
    /// compete with the polling thread for the cores in every round.)</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnEndStampIsNotTakenBeforeTheListIsDone(bool endsInCopy)
    {
        using GpuDevice gpu = Open();
        var kernels = new GpuKernels(gpu);
        const int n = 4096;
        int m = gpu.Caps.Software ? 8 : 512;
        using GpuBuffer w = gpu.CreateBuffer((ulong)n * n * 4 + 4, GpuBufferKind.Device, "w"); // tail padding of weights
        using GpuBuffer x = gpu.CreateBuffer((ulong)m * n * 4, GpuBufferKind.Device, "x");
        using GpuBuffer y = gpu.CreateBuffer((ulong)m * n * 4, GpuBufferKind.Device, "y");
        using GpuBuffer back = gpu.CreateBuffer(w.Size, GpuBufferKind.Readback, "back");
        using GpuBuffer a = gpu.CreateBuffer(4096, GpuBufferKind.Device, "a");
        using GpuBuffer b = gpu.CreateBuffer(4096, GpuBufferKind.Device, "b");
        void Record(int gemms)
        {
            for (int i = 0; i < gemms; i++)
            {
                kernels.Gemm(GgmlType.F32, w, n, n, x, m, y);
            }
            if (endsInCopy)
            {
                gpu.Copy(back, 0, w, 0, w.Size);
            }
        }
        Record(1); // compiles the kernels
        kernels.SiluMul(a, b, 1024);
        gpu.Flush();
        int count = 1;
        double ms;
        while (true)
        {
            Record(count);
            long t0 = Stopwatch.GetTimestamp();
            gpu.Flush();
            ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            if (ms >= 20 || count >= 1024)
            {
                break;
            }
            count *= 2;
        }
        double limit = Math.Clamp(ms / count / 2, 0.3, 1);
        output.WriteLine($"{count} GEMMs{(endsInCopy ? " and a copy" : "")}, {ms:F1} ms; limit {limit:F2} ms");
        var rounds = new List<(double Gap, double Length)>();
        for (int round = 0; round < 5; round++)
        {
            gpu.QueueProfiler!.BeginWindow();
            Record(count);
            ulong first = gpu.Submit("long");
            kernels.SiluMul(a, b, 1024); // recorded ahead, so that only the submit follows the fence
            while (!gpu.IsComplete(first))
            {
                Thread.SpinWait(20);
            }
            gpu.Wait(gpu.Submit("second"));
            QueueTimeline t = Report(gpu);
            Assert.True(t.ClocksAgree, string.Join("; ", t.Distrust));
            double gap = Assert.Single(t.Labels["long"].EndToSeenMs), idle = t.Labels["second"].IdleMs;
            // From the submits to the end stamps; the second list's part is next to nothing.
            double length = t.WallMs - t.StarvedMs;
            output.WriteLine($"round {round}: end stamp to fence seen {gap:F3} ms, idle before the second {idle:F3} ms, submit to end stamp {length:F3} ms");
            rounds.Add((gap, length));
        }
        int early = EarlyRounds(rounds, limit);
        Assert.True(early <= 1, $"{early} of 5 rounds: the end stamp comes before the end of the list");
        // The debug layer adds 0.1 to 0.3 ms to every submission and look at the fence: under it only a stamp that
        // misses the list's last work (twice the limit) can be told from that.
        double most = gpu.DebugLayerActive ? limit : 0.15, smallest = rounds.Min(r => r.Gap);
        Assert.True(gpu.Caps.Software || smallest <= most, $"every end stamp is at least {smallest:F3} ms early or its fence late");
    }

    /// <summary>The rounds whose end stamp came more than <paramref name="limit"/> ms before the fence was seen and in
    /// which the list also looks that much shorter than in the longest round: without the second, the CPU was late.</summary>
    internal static int EarlyRounds(IReadOnlyCollection<(double Gap, double Length)> rounds, double limit)
    {
        double longest = rounds.Max(r => r.Length);
        return rounds.Count(r => r.Gap > limit && longest - r.Length > limit);
    }

    /// <summary>What a begin stamp after an idle gap marks is the driver's choice, so either answer passes; no clear
    /// answer does not.</summary>
    [SkippableFact]
    public void BeginStampsGiveAClearAnswer()
    {
        using GpuDevice gpu = Open();
        gpu.QueueProfiler!.BeginWindow();
        for (int i = 0; i < 8; i++)
        {
            gpu.Wait(gpu.ExecuteIsolated(_ => { }, "empty"));
            Thread.Sleep(50);
        }
        QueueTimeline t = Report(gpu);
        output.WriteLine($"begin stamps: {t.Evidence.Verdict} ({t.Evidence.AtStart} at the start, {t.Evidence.Early} early)");
        Assert.NotEqual(BeginStamps.NotShown, t.Evidence.Verdict);
        Assert.True(t.Evidence.AtStart == 0 || t.Evidence.Early == 0, "begin stamps mark the start only sometimes");
        Assert.True(t.Labels["empty"].IdleMs >= 7 * 40);
    }

    [SkippableFact]
    public void ACopyQueueWaitIsCountedAndBounded()
    {
        using GpuDevice gpu = Open();
        var kernels = new GpuKernels(gpu);
        const ulong bytes = 64UL << 20;
        using GpuBuffer staging = gpu.CreateBuffer(bytes, GpuBufferKind.HostVisible, "staging");
        using GpuBuffer slot = gpu.CreateBuffer(bytes, GpuBufferKind.Device, "slot");
        using GpuBuffer b = gpu.CreateBuffer(Values * 4, GpuBufferKind.Device, "b");
        kernels.SiluMul(slot, b, Values);
        gpu.Flush();
        gpu.QueueProfiler!.ProbeBeginStamps();
        gpu.QueueProfiler.BeginWindow();
        for (int i = 0; i < 4; i++)
        {
            gpu.QueueCopy(slot, staging);
            kernels.SiluMul(slot, b, Values);
            gpu.Wait(gpu.Submit("reader"));
        }
        QueueTimeline t = Report(gpu);
        Assert.True(t.ClocksAgree);
        Assert.False(t.WaitEndsDropped);
        Assert.Equal(t.Waits, t.Labels["reader"].Waits);
        // A software copy queue may be done before the compute list is submitted, which then has nothing to wait for.
        if (gpu.Caps.CopyQueueTimestamps && !gpu.Caps.Software)
        {
            Assert.True(t.Waits > 0);
            Assert.True(t.WaitMs > 0, "no time attributed to the copies");
        }
    }

    /// <summary>While a detached copy into one slot of a buffer has not run, compute work may read another slot, but a
    /// write of one, recorded or through an upload, waits for the copy: D3D12 allows one writing queue per buffer (the
    /// debug layer reports a second).</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AComputeWriteWaitsForACopyIntoAnotherSlot(bool upload)
    {
        using GpuDevice gpu = Open(stamps: false);
        using var s = new Slots(gpu);
        ulong copy, write;
        using (gpu.HoldQueue(copies: true))
        {
            copy = gpu.QueueCopy(s.First, s.Source, detached: true);
            gpu.SubmitCopies();
            gpu.Copy(s.Seen, s.Second);
            gpu.Wait(gpu.Submit("reader")); // does not wait for the copy
            if (upload)
            {
                write = gpu.Upload<float>(s.Page, Slots.Data, Slots.Bytes);
            }
            else
            {
                gpu.Copy(s.Second, s.Source);
                write = gpu.Submit("writer");
            }
            Assert.Throws<TimeoutException>(() => gpu.Wait(write, Held));
        }
        gpu.Wait(write);
        Assert.True(gpu.CopyComplete(copy));
        s.CheckPage();
    }

    /// <summary>A joined copy into one slot of a buffer waits by itself for submitted compute work that writes another,
    /// recorded or through an upload, and for nothing once that has completed.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACopyWaitsForAComputeWriteOfAnotherSlot(bool upload)
    {
        using GpuDevice gpu = Open(stamps: false);
        using var s = new Slots(gpu);
        ulong copy;
        using (gpu.HoldQueue(copies: false))
        {
            if (upload)
            {
                gpu.Upload<float>(s.Page, Slots.Data, Slots.Bytes);
            }
            else
            {
                gpu.Copy(s.Second, s.Source);
                gpu.Submit("writer");
            }
            copy = gpu.QueueCopy(s.First, s.Source);
            gpu.SubmitCopies();
            Assert.False(SpinWait.SpinUntil(() => gpu.CopyComplete(copy), Held), "the copy ran beside the write");
        }
        gpu.WaitCopy(copy);
        gpu.Wait(gpu.LastSubmittedFence);
        s.CheckPage();
        using (gpu.HoldQueue(copies: false))
        {
            gpu.Copy(s.Seen, s.Second);
            gpu.Submit("reader"); // a reader is the caller's to order
            copy = gpu.QueueCopy(s.First, s.Source);
            gpu.SubmitCopies();
            gpu.WaitCopy(copy);
        }
    }

    /// <summary>How long a submission that must wait for a held queue is watched; one that does not wait is done long
    /// before.</summary>
    private static readonly TimeSpan Held = TimeSpan.FromMilliseconds(300);

    /// <summary>A buffer of two slots, and the bytes for them.</summary>
    private sealed class Slots : IDisposable
    {
        private const int Values = 1024;
        public const ulong Bytes = Values * 4;
        public static readonly float[] Data = Enumerable.Range(0, Values).Select(i => i * 0.5f).ToArray();

        private readonly GpuDevice _gpu;

        public Slots(GpuDevice gpu)
        {
            _gpu = gpu;
            Source = gpu.CreateBuffer(Bytes, GpuBufferKind.HostVisible, "source");
            Page = gpu.CreateBuffer(2 * Bytes, GpuBufferKind.Device, "page");
            Seen = gpu.CreateBuffer(Bytes, GpuBufferKind.Device, "seen");
            gpu.Upload<float>(Source, Data);
        }

        public GpuBuffer Source { get; }
        public GpuBuffer Page { get; }
        public GpuBuffer Seen { get; }
        public GpuBufferRange First => Page.Slice(0, Bytes);
        public GpuBufferRange Second => Page.Slice(Bytes, Bytes);

        public void CheckPage()
        {
            Assert.Equal(Data, _gpu.Readback<float>(Page, Values));
            Assert.Equal(Data, _gpu.Readback<float>(Page, Values, Bytes));
        }

        public void Dispose()
        {
            Source.Dispose();
            Page.Dispose();
            Seen.Dispose();
        }
    }

    [SkippableFact]
    public void DiscardedWorkAndTransfersKeepTheStampsUsable()
    {
        using GpuDevice gpu = Open();
        var kernels = new GpuKernels(gpu);
        using GpuBuffer a = gpu.CreateBuffer(4096, GpuBufferKind.Device, "a");
        using GpuBuffer b = gpu.CreateBuffer(4096, GpuBufferKind.Device, "b");
        Assert.False(gpu.HasPendingWork); // the open list's begin stamp is no work
        ulong submissions = gpu.SubmissionCount;
        gpu.Submit();
        Assert.Equal(submissions, gpu.SubmissionCount);
        gpu.QueueProfiler!.BeginWindow();
        // More lists than there are query slots.
        for (int i = 0; i < 100; i++)
        {
            kernels.SiluMul(a, b, 1024);
            gpu.DiscardPendingWork();
            Assert.False(gpu.HasPendingWork);
            kernels.SiluMul(a, b, 1024);
            gpu.Submit("work");
            gpu.Readback<float>(b, 16);
        }
        QueueTimeline t = Report(gpu);
        Assert.Equal(100, t.Labels["work"].Count);
        Assert.Equal(100, t.Labels["readback"].Count);
        Assert.False(t.Unattributed.ContainsKey(QueueTimeline.MissingEnd));
        Assert.Equal(0, t.Violations);
    }

    [SkippableFact]
    public void OffCreatesNothing()
    {
        using (GpuDevice gpu = Open(stamps: false))
        {
            Assert.Null(gpu.QueueProfiler);
            var kernels = new GpuKernels(gpu);
            using GpuBuffer a = gpu.CreateBuffer(4096, GpuBufferKind.Device, "a");
            using GpuBuffer b = gpu.CreateBuffer(4096, GpuBufferKind.Device, "b");
            kernels.SiluMul(a, b, 1024);
            Assert.Empty(gpu.ExecuteAndWait());
        }
        // The user's regions keep the whole range of a submission, with and without the stamps.
        foreach (bool stamps in new[] { false, true })
        {
            using GpuDevice small = Open(stamps, capacity: 2);
            using (small.Time("region"))
            {
            }
            Assert.Throws<InvalidOperationException>(() => small.Time("one too many"));
            Assert.Single(small.ExecuteAndWait());
        }
    }
}

/// <summary><see cref="QueueProfileChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class QueueProfileGpuTests(GpuFixture fixture, ITestOutputHelper output) : QueueProfileChecks(fixture, output);

/// <summary><see cref="QueueProfileChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class QueueProfileWarpTests(WarpFixture fixture, ITestOutputHelper output) : QueueProfileChecks(fixture, output);

/// <summary>How <see cref="QueueProfileChecks.AnEndStampIsNotTakenBeforeTheListIsDone"/> tells an early stamp from a CPU
/// that looked late, without a device.</summary>
public class EndStampRoundTests
{
    /// <summary>Rounds measured on an RX 6800 under the debug layer: the CPU was late by up to one and a half lists.</summary>
    private static readonly (double Gap, double Length)[] Measured =
        [(46.382, 30.9), (0.082, 30.9), (0.152, 30.7), (27.942, 31.0), (0.095, 30.8)];

    [Fact]
    public void ALateCpuIsNotAnEarlyStamp() => Assert.Equal(0, QueueProfileChecks.EarlyRounds(Measured, 0.97));

    /// <summary>The same rounds with stamps that miss the last of the 16 GEMMs in some of them.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public void AStampThatMissesTheLastWorkIsFound(int early)
    {
        const double piece = 1.93;
        (double, double)[] rounds = [.. Measured.Select((r, i) => i < early ? (r.Gap + piece, r.Length - piece) : r)];
        Assert.Equal(early, QueueProfileChecks.EarlyRounds(rounds, 0.97));
    }
}
