using DirectLLM.Cpu;

namespace DirectLLM.Tests;

public class ThreadPoolTests
{
    [Fact]
    public void ForCoversEveryIndexOnce()
    {
        using var pool = new CpuThreadPool(4);
        foreach (int count in new[] { 1, 3, 4, 7, 1000 })
        {
            var hits = new int[count];
            pool.For(count, (s, e) =>
            {
                for (int i = s; i < e; i++)
                {
                    Interlocked.Increment(ref hits[i]);
                }
            });
            Assert.All(hits, h => Assert.Equal(1, h));
            var dyn = new int[count];
            pool.ForDynamic(count, 3, (i, _) => Interlocked.Increment(ref dyn[i]));
            Assert.All(dyn, h => Assert.Equal(1, h));
        }
    }

    [Fact]
    public void WorkerExceptionPropagates()
    {
        using var pool = new CpuThreadPool(4);
        Assert.ThrowsAny<Exception>(() => pool.Run((w, n) =>
        {
            if (w == 2)
            {
                throw new InvalidOperationException("boom");
            }
        }));
        // The pool stays usable.
        int sum = 0;
        pool.Run((w, n) => Interlocked.Add(ref sum, 1));
        Assert.Equal(4, sum);
    }

    /// <summary>Dispose while a job runs: Run either completes or throws ObjectDisposedException, never hangs.
    ///
    /// The caller of Run is a thread of its own at the workers' priority, not a thread-pool task. The test used to
    /// call Run through Task.Run, so the job could only start once the .NET thread pool scheduled that task on a
    /// normal-priority thread; on a machine whose cores are busy with above-normal threads (the pool's own workers, in
    /// this test run or in another process running a model) that took longer than the 10 s the test allowed, and the
    /// wait for the job's start failed although the pool had done nothing wrong. Both waits below are kernel waits on
    /// that thread and the job's start event, so they measure only threads that compete on equal terms with the
    /// pool's workers.</summary>
    [Fact]
    public void DisposeDuringRunDoesNotHang()
    {
        for (int iter = 0; iter < 50; iter++)
        {
            var pool = new CpuThreadPool(4);
            using var started = new ManualResetEventSlim();
            Exception? failure = null;
            int sleep = 5 + iter % 3;
            var caller = new Thread(() =>
            {
                try
                {
                    pool.Run((w, n) =>
                    {
                        started.Set();
                        Thread.Sleep(w == 0 ? 1 : sleep);
                    });
                }
                catch (ObjectDisposedException)
                {
                }
                catch (Exception e)
                {
                    failure = e;
                }
            })
            {
                IsBackground = true,
                Priority = ThreadPriority.AboveNormal,
                Name = "pool-caller",
            };
            caller.Start();
            Assert.True(started.WaitHandle.WaitOne(TimeSpan.FromSeconds(10)), "The job did not start");
            if (iter % 2 == 0)
            {
                Thread.Sleep(iter % 4);
            }
            pool.Dispose();
            Assert.True(caller.Join(TimeSpan.FromSeconds(10)), "Run hung after Dispose");
            Assert.Null(failure);
            Assert.Throws<ObjectDisposedException>(() => pool.Run((_, _) => { }));
        }
    }

    /// <summary>Run racing with Dispose from the start (workers may exit before the job is published). The caller is
    /// a thread of the workers' priority, as in <see cref="DisposeDuringRunDoesNotHang"/>: through <c>Task.Run</c> the
    /// limit measured how long a busy machine took to start a thread-pool task.</summary>
    [Fact]
    public void RunRacingDisposeDoesNotHang()
    {
        for (int iter = 0; iter < 200; iter++)
        {
            var pool = new CpuThreadPool(3);
            Exception? failure = null;
            Thread caller = WorkerThreads.Start(() =>
            {
                try
                {
                    pool.Run((_, _) => { });
                }
                catch (ObjectDisposedException)
                {
                }
                catch (Exception e)
                {
                    failure = e;
                }
            }, "pool-caller");
            pool.Dispose();
            Assert.True(caller.Join(WorkerThreads.Hang), "Run hung after Dispose");
            Assert.Null(failure);
        }
    }

    /// <summary>More workers than processors: every job still reaches every worker, and the pool keeps moving. Each
    /// Run is a barrier over all 3 x cores workers, so one needs every worker to get a time slice. Next to threads of
    /// the same priority that never yield (other tests' CPU workers; reproduced with a busy loop at above-normal
    /// priority on each of the 16 logical processors) a waiting worker that yields hands its core to such a thread
    /// for a whole quantum, and so does a worker still to run: 2000 Runs took 164-182 s (about 85 ms each) where
    /// they take 0.4 s on an idle machine. The caller already ran at the workers' priority; the 30 s limit on the
    /// whole run measured the load, not the pool. Now the test fails only when no Run completes for 30 s.</summary>
    [Fact]
    public void OversubscribedPoolMakesProgress()
    {
        using var pool = new CpuThreadPool(Environment.ProcessorCount * 3);
        long total = 0, runs = 0;
        WorkerThreads.RunWhileProgressing(() =>
        {
            for (int i = 0; i < 2000; i++)
            {
                pool.Run((w, n) => Interlocked.Increment(ref total));
                Interlocked.Increment(ref runs);
            }
        }, () => Interlocked.Read(ref runs), "pool-caller", stall: TimeSpan.FromSeconds(30));
        Assert.Equal(2000L * pool.Threads, total);
    }

    /// <summary>The idle prefetch queue only issues prefetches: any address (even unmapped) is safe, jobs still run
    /// and see their results, sleeping workers wake for it, and Dispose with a queue pending does not hang.</summary>
    [Fact]
    public unsafe void IdlePrefetchIsHarmless()
    {
        var pool = new CpuThreadPool(4);
        byte[] data = new byte[1 << 20];
        fixed (byte* p = data)
        {
            pool.QueuePrefetch(p, data.Length);
            pool.QueuePrefetch((byte*)0x10, 1 << 16); // unmapped
            pool.QueuePrefetch((byte*)(nint)(-1L << 20), 1 << 16); // non-canonical / kernel space
            long total = 0;
            for (int i = 0; i < 200; i++)
            {
                pool.Run((w, n) => Interlocked.Increment(ref total));
            }
            Assert.Equal(200L * pool.Threads, total);
            Thread.Sleep(10); // workers go to sleep after 2 ms; queuing wakes them
            pool.ClearPrefetch();
            pool.QueuePrefetch(p, data.Length);
            pool.Run((w, n) => Interlocked.Increment(ref total));
            Assert.Equal(201L * pool.Threads, total);
            pool.QueuePrefetch(p, data.Length);
        }
        pool.Dispose();
    }

    [Fact]
    public void LastLevelCacheIsReported()
    {
        long? llc = CpuTopology.LastLevelCacheBytes();
        if (OperatingSystem.IsWindows())
        {
            Assert.NotNull(llc);
            Assert.InRange(llc!.Value, 256L << 10, 4L << 30);
        }
    }

    [Fact]
    public void DefaultThreadsIsPhysicalCoreCount()
    {
        int? cores = CpuTopology.PerformanceCoreCount();
        if (OperatingSystem.IsWindows())
        {
            // The machine's cores, against the machine's logical processors: Environment.ProcessorCount is what this
            // process may use (DOTNET_PROCESSOR_COUNT, the affinity mask), which can be fewer than the cores.
            Assert.NotNull(cores);
            Assert.InRange(cores!.Value, 1, (int)GetActiveProcessorCount(0xFFFF));
        }
        // The default never exceeds what the process may use.
        Assert.InRange(CpuThreadPool.DefaultThreads, 1, Environment.ProcessorCount);
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    private static extern uint GetActiveProcessorCount(ushort group);

    [Fact]
    public void CoresCoverDistinctProcessors()
    {
        IReadOnlyList<CpuTopology.Core> cores = CpuTopology.Cores();
        if (OperatingSystem.IsWindows())
        {
            Assert.Equal(CpuTopology.PerformanceCoreCount(), cores.Count);
        }
        Assert.All(cores, c => Assert.NotEqual(0UL, c.Mask));
        Assert.Equal(cores.Count, cores.Distinct().Count());
        // No logical processor belongs to two cores.
        foreach (IGrouping<ushort, CpuTopology.Core> group in cores.GroupBy(c => c.Group))
        {
            ulong seen = 0;
            foreach (CpuTopology.Core c in group)
            {
                Assert.Equal(0UL, seen & c.Mask);
                seen |= c.Mask;
            }
        }
    }

    /// <summary>A pinning pool computes like any other, and its caller scope binds the thread to the pool's first core
    /// and gives it its affinity back.</summary>
    [Fact]
    public unsafe void PinnedPoolRunsAndRestoresTheCaller()
    {
        int threads = Math.Min(2, CpuTopology.Cores().Count);
        using var pool = new CpuThreadPool(Math.Max(2, threads), pinCores: true);
        Assert.Equal(OperatingSystem.IsWindows() && threads == 2, pool.PinsCores);
        var hits = new int[1000];
        ulong before = 0, during = 0, after = 0;
        var caller = new Thread(() =>
        {
            before = Affinity();
            using (pool.PinCaller())
            {
                during = Affinity();
                pool.ForDynamic(hits.Length, 7, (i, _) => Interlocked.Increment(ref hits[i]));
            }
            after = Affinity();
        });
        caller.Start();
        caller.Join();
        Assert.All(hits, h => Assert.Equal(1, h));
        Assert.Equal(before, after);
        if (pool.PinsCores)
        {
            Assert.NotEqual(0UL, during);
            Assert.Equal(0UL, during & ~CpuTopology.Cores().Select(c => c.Mask).Aggregate((a, b) => a | b));
            Assert.NotEqual(before, during);
        }

        static ulong Affinity()
        {
            if (!OperatingSystem.IsWindows())
            {
                return 0;
            }
            var a = new GroupAffinity();
            return GetThreadGroupAffinity(GetCurrentThread(), &a) != 0 ? a.Mask : 0;
        }
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct GroupAffinity
    {
        public ulong Mask;
        public ushort Group;
        public ushort R0, R1, R2;
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    private static extern unsafe int GetThreadGroupAffinity(nint thread, GroupAffinity* affinity);

    [SkippableFact]
    public void CapabilityCheckPassesOnThisMachine()
    {
        Skip.IfNot(System.Runtime.Intrinsics.X86.Avx2.IsSupported, "no AVX2");
        Assert.True(CpuCapabilities.IsSupported);
        CpuCapabilities.EnsureSupported();
    }
}
