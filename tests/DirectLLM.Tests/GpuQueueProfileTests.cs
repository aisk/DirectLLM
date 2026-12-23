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

        // The queue is held until both are submitted: however late this thread runs, the first cannot be done before.
        gpu.QueueProfiler.BeginWindow();
        ulong last;
        using (gpu.HoldQueue(copies: false))
        {
            kernels.SiluMul(a, b, Values);
            gpu.Submit("first");
            kernels.SiluMul(a, b, Values);
            last = gpu.Submit("second");
        }
        gpu.Wait(last);
        QueueTimeline together = Report(gpu);
        Assert.True(together.ClocksAgree);
        Assert.Equal(0, together.Labels["second"].Drained);
        double idle = together.Labels["second"].IdleMs, early = together.Unattributed.GetValueOrDefault(QueueTimeline.BeforeFence);
        Assert.True(idle + early <= QueueTimeline.ToleranceMs, $"{idle} ms idle, {early} ms by an early end stamp");
    }

    /// <summary>An end stamp taken before its list is done would pass for idle time, and no clock check sees it: only
    /// the fence does. The list ends in work of milliseconds a piece (a GEMM; a copy to system memory, as a routing
    /// readback ends), so a stamp that misses the last one is early by more than the limit.
    ///
    /// The CPU polls the fence, and may lose its core for longer than a list runs. So the time from the end stamp to
    /// the look that found the fence completed proves nothing; the look before does, which found it not completed: an
    /// end stamp older than that look is early by at least the difference, whatever the CPU did since. A round in which
    /// the two looks lie far apart proves little, so it is repeated. What is left is the GPU's: a stamp taken too
    /// early, or a fence written late (another process's work in between: one round in five may exceed the limit). The
    /// smallest difference limits an error every list has. (Not asked of WARP: its worker threads compete with the
    /// polling thread for the cores in every round.)</summary>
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
        var early = new List<double>();
        for (int round = 0; early.Count < 5; round++)
        {
            Skip.If(round == 50, $"only {early.Count} of 50 rounds had two looks at the fence within {CloseLooksMs} ms: the CPU is too busy");
            gpu.QueueProfiler!.BeginWindow();
            Record(count);
            long notDone = Stopwatch.GetTimestamp();
            ulong first = gpu.Submit("long");
            kernels.SiluMul(a, b, 1024); // recorded ahead, so that only the submit follows the fence
            while (true)
            {
                long look = Stopwatch.GetTimestamp(); // before the fence is read: it was not completed at this time either
                if (gpu.IsComplete(first))
                {
                    break;
                }
                notDone = look;
                Thread.SpinWait(20);
            }
            double apart = Stopwatch.GetElapsedTime(notDone).TotalMilliseconds;
            gpu.Wait(gpu.Submit("second"));
            QueueTimeline t = Report(gpu);
            Assert.True(t.ClocksAgree, string.Join("; ", t.Distrust));
            double gap = Assert.Single(t.Labels["long"].EndToSeenMs);
            output.WriteLine($"round {round}: end stamp to fence seen {gap:F3} ms, not completed {apart:F3} ms before: early by {gap - apart:F3} ms or more");
            if (gpu.Caps.Software || apart <= CloseLooksMs)
            {
                early.Add(gap - apart);
            }
        }
        int over = early.Count(e => e > limit);
        Assert.True(over <= 1, $"{over} of 5 rounds: the end stamp comes before the end of the list");
        Assert.True(gpu.Caps.Software || early.Min() <= 0.15, $"every end stamp is at least {early.Min():F3} ms before its fence");
    }

    /// <summary>Two looks at a fence this close together tell when it completed well enough for a limit of 0.15 ms.</summary>
    private const double CloseLooksMs = 0.05;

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
