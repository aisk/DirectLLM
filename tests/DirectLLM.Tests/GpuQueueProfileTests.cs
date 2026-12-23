using System.Diagnostics;
using DirectLLM.Gpu;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The stamps of <c>profile=queue</c> on a device of their own: idle gaps found, back-to-back work not
/// called idle, what begin stamps mark on this adapter, the copy queue's lists, and no trace of it when off.</summary>
public abstract class QueueProfileChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const int Values = 1 << 20;

    private GpuDevice Open(bool stamps = true)
    {
        fixture.Require();
        return new GpuDevice(new GpuDeviceOptions { AdapterIndex = fixture.AdapterIndex ?? -1, QueueTimestamps = stamps });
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
        using GpuBuffer staging = gpu.CreateBuffer(bytes, GpuBufferKind.HostVisible, "expert-staging-test");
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
        using GpuDevice gpu = Open(stamps: false);
        Assert.Null(gpu.QueueProfiler);
        var kernels = new GpuKernels(gpu);
        using GpuBuffer a = gpu.CreateBuffer(4096, GpuBufferKind.Device, "a");
        using GpuBuffer b = gpu.CreateBuffer(4096, GpuBufferKind.Device, "b");
        kernels.SiluMul(a, b, 1024);
        Assert.Empty(gpu.ExecuteAndWait());
        // The user's regions keep the whole range of a submission, with and without the stamps.
        foreach (bool stamps in new[] { false, true })
        {
            using var small = new GpuDevice(new GpuDeviceOptions
            {
                AdapterIndex = fixture.AdapterIndex ?? -1, QueueTimestamps = stamps, TimestampCapacity = 2,
            });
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
