using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

public class SamplerTests
{
    private static float[] Logits(params float[] v) => v;

    [Fact]
    public void GreedyPicksArgmax()
    {
        var s = new Sampler(SamplingOptions.Greedy);
        Assert.Equal(2, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
    }

    /// <summary>Speculative sampling keeps the distribution: accepting a draft with probability p(draft) and
    /// otherwise drawing from p without it gives the tokens <see cref="Sampler.Sample"/> gives, for a likely, an
    /// unlikely and a filtered-out draft; greedy accepts exactly the argmax.</summary>
    [Fact]
    public void SpeculativeSamplingKeepsTheDistribution()
    {
        float[] l = Logits(0.5f, 2f, 1.5f, -1f, 0f);
        var options = new SamplingOptions { Temperature = 0.8f, TopK = 4, TopP = 1, MinP = 0, Seed = 7 };
        const int draws = 200_000;
        double[] expected = new double[l.Length];
        var plain = new Sampler(options);
        for (int i = 0; i < draws; i++)
        {
            expected[plain.Sample(l)]++;
        }
        foreach (int draft in new[] { 1, 0, 3 })
        {
            var s = new Sampler(options with { Seed = 11 + draft });
            double[] actual = new double[l.Length];
            int accepted = 0;
            for (int i = 0; i < draws; i++)
            {
                int t = s.SampleSpeculative(l, draft, out bool ok);
                Assert.Equal(t == draft, ok);
                accepted += ok ? 1 : 0;
                actual[t]++;
            }
            for (int t = 0; t < l.Length; t++)
            {
                Assert.True(Math.Abs(actual[t] - expected[t]) / draws < 0.006,
                    $"draft {draft}: token {t} drawn {actual[t]} times, plain sampling {expected[t]}");
            }
            Assert.Equal(expected[draft] / draws, (double)accepted / draws, 2);
        }
        Assert.Equal(0d, expected[3]); // top-k 4 drops the lowest logit, so its draft is never accepted
        var greedy = new Sampler(SamplingOptions.Greedy);
        Assert.Equal(1, greedy.SampleSpeculative(l, 1, out bool hit));
        Assert.True(hit);
        Assert.Equal(1, greedy.SampleSpeculative(l, 2, out hit));
        Assert.False(hit);
    }

    /// <summary>Auto speculation keeps the faster kind of step: with Qwen4-35B's measured costs (a speculative step
    /// 1.57 times a plain one) it speculates at 92% acceptance and decodes plainly at 50%, probes the other kind every
    /// interval, and follows a change of text both ways.</summary>
    [Fact]
    public void SpeculationControllerKeepsTheFasterStep()
    {
        const double plain = 0.025, spec = plain * 1.57;
        // Runs n steps of a text whose drafts are accepted at rate a (as a fraction of steps that gain a token).
        (int Spec, int Plain) Steps(SpeculationController c, double a, int n)
        {
            int s = 0, p = 0;
            double credit = 0;
            for (int i = 0; i < n; i++)
            {
                if (c.Next())
                {
                    s++;
                    credit += a;
                    int tokens = 1;
                    if (credit >= 1)
                    {
                        credit -= 1;
                        tokens = 2;
                    }
                    c.Record(true, spec, tokens);
                }
                else
                {
                    p++;
                    c.Record(false, plain, 1);
                }
            }
            return (s, p);
        }
        var code = new SpeculationController(16);
        (_, int p1) = Steps(code, 0.92, 200);
        Assert.True(code.On);
        Assert.True(code.Gain > 1.15, $"gain {code.Gain:F2}");
        Assert.InRange(p1, SpeculationController.PlainWarmup,
            SpeculationController.PlainWarmup + 200 / (16 * SpeculationController.PlainProbeFactor) + 1);
        (int s2, _) = Steps(code, 0.50, 400);
        Assert.False(code.On);
        Assert.True(s2 < 400 / 4, $"{s2} speculative steps of 400 on a 50% text");
        Steps(code, 0.92, 400);
        Assert.True(code.On);
        var never = new SpeculationController(0);
        Steps(never, 0.0, 50);
        Assert.True(never.On);
    }

    [Fact]
    public void RepeatPenaltyFollowsLlamaCpp()
    {
        var s = new Sampler(SamplingOptions.Greedy with { RepeatPenalty = 2f, PenaltyLastN = 64 });
        s.Accept(2);
        // logit 3 -> 1.5 (divided), so token 3 (2.0) wins.
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        var t = new Sampler(SamplingOptions.Greedy with { PresencePenalty = 2.5f });
        t.Accept(2);
        Assert.Equal(3, t.Sample(Logits(0.1f, 1f, 3f, 2f)));
    }

    [Fact]
    public void TopKOneIsGreedy()
    {
        var s = new Sampler(new SamplingOptions { Temperature = 1.5f, TopK = 1, Seed = 1 });
        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(2, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        }
    }

    [Fact]
    public void SeedIsReproducibleAndMinPFilters()
    {
        float[] l = Enumerable.Range(0, 100).Select(i => (float)Math.Sin(i)).ToArray();
        var a = new Sampler(new SamplingOptions { Temperature = 1f, Seed = 42, TopK = 0, TopP = 1, MinP = 0 });
        var b = new Sampler(new SamplingOptions { Temperature = 1f, Seed = 42, TopK = 0, TopP = 1, MinP = 0 });
        for (int i = 0; i < 50; i++)
        {
            Assert.Equal(a.Sample(l), b.Sample(l));
        }
        // min-p 0.9: only logits within log(0.9) of the max survive.
        var c = new Sampler(new SamplingOptions { Temperature = 1f, Seed = 3, TopK = 0, TopP = 1, MinP = 0.9f });
        float max = l.Max();
        for (int i = 0; i < 50; i++)
        {
            Assert.True(l[c.Sample(l)] >= max + MathF.Log(0.9f));
        }
    }

    [Fact]
    public void PenaltyLastNMinusOneCoversWholeHistory()
    {
        var s = new Sampler(SamplingOptions.Greedy with { RepeatPenalty = 4f, PenaltyLastN = -1 });
        s.Accept(2);
        for (int i = 0; i < 5000; i++)
        {
            s.Accept(0);
        }
        // Token 2 was seen 5000 tokens ago and is still penalized: 3 / 4 < 2.
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));

        var w = new Sampler(SamplingOptions.Greedy with { RepeatPenalty = 4f, PenaltyLastN = 64 });
        w.Accept(2);
        for (int i = 0; i < 5000; i++)
        {
            w.Accept(0);
        }
        Assert.Equal(2, w.Sample(Logits(0.1f, 1f, 3f, 2f)));
    }

    [Fact]
    public void FrequencyPenaltyCountsRepeats()
    {
        var s = new Sampler(SamplingOptions.Greedy with { FrequencyPenalty = 0.6f, PenaltyLastN = -1 });
        s.Accept(2);
        s.Accept(2);
        s.Accept(1);
        // 3 - 2*0.6 = 1.8 < 2.0; 1 - 0.6 = 0.4
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        // Counts are cleared between samples.
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        Assert.Equal(2, s.Sample(Logits(0.1f, 1f, 3.3f, 2f)));
    }

    /// <summary>Top-p without top-k must keep exactly the nucleus of a full sort.</summary>
    [Theory]
    [InlineData(0.5f, 0f)]
    [InlineData(0.9f, 0f)]
    [InlineData(0.99f, 0.01f)]
    [InlineData(1f, 0.2f)]
    public void TopPWithoutTopKKeepsNucleus(float topP, float minP)
    {
        var rnd = new Random(7);
        float[] l = Enumerable.Range(0, 5000).Select(_ => (float)(rnd.NextDouble() * 8)).ToArray();
        // Reference nucleus from a full sort.
        int[] order = Enumerable.Range(0, l.Length).OrderByDescending(i => l[i]).ToArray();
        double max = l.Max(), sum = l.Sum(x => Math.Exp(x - max));
        var allowed = new HashSet<int>();
        double cum = 0;
        foreach (int i in order)
        {
            allowed.Add(i);
            cum += Math.Exp(l[i] - max) / sum;
            if (cum >= topP - 1e-6)
            {
                break;
            }
        }
        var s = new Sampler(new SamplingOptions { Temperature = 1f, TopK = 0, TopP = topP, MinP = minP, Seed = 5 });
        var seen = new HashSet<int>();
        for (int i = 0; i < 2000; i++)
        {
            int id = s.Sample(l);
            Assert.Contains(id, allowed);
            Assert.True(l[id] >= max + Math.Log(minP) - 1e-5);
            seen.Add(id);
        }
        Assert.True(seen.Count > 10);
    }
}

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

    [SkippableFact]
    public void CapabilityCheckPassesOnThisMachine()
    {
        Skip.IfNot(System.Runtime.Intrinsics.X86.Avx2.IsSupported, "no AVX2");
        Assert.True(CpuCapabilities.IsSupported);
        CpuCapabilities.EnsureSupported();
    }
}

/// <summary>End-to-end tests on Qwen3-0.6B-Q8_0. One engine per class and backend.</summary>
public abstract class EngineFixtureBase : IDisposable
{
    public Engine? Engine { get; }
    public ComputeDevice Backend { get; }
    private readonly string? _error;

    protected EngineFixtureBase(ComputeDevice backend)
    {
        Backend = backend;
        if (!File.Exists(TestModels.Qwen3_06B))
        {
            _error = $"{TestModels.Qwen3_06B} not found";
            return;
        }
        if (backend == ComputeDevice.Gpu && !GpuGate.Available)
        {
            _error = GpuGate.UnavailableReason;
            return;
        }
        Engine = FixedVram.Load(TestModels.Qwen3_06B, Options(512) with { Tuning = new TuningOptions { PrefillBatch = 128 } });
    }

    public EngineOptions Options(int ctx) => new() { Context = ctx, Device = Backend };

    public Engine Require()
    {
        TestModels.Require(TestModels.Qwen3_06B);
        Skip.If(Engine == null, _error ?? "no engine");
        return Engine!;
    }

    public void Dispose() => Engine?.Dispose();
}

public sealed class EngineFixture() : EngineFixtureBase(ComputeDevice.Cpu);

public sealed class GpuEngineFixture() : EngineFixtureBase(ComputeDevice.Gpu);

[Trait("Category", "Model")]
public class EndToEndTests(EngineFixture fixture, Xunit.Abstractions.ITestOutputHelper output)
    : EndToEndTestsBase(fixture, output), IClassFixture<EngineFixture>;

/// <summary>The same end-to-end checks with every layer and the output head on the GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuEndToEndTests(GpuEngineFixture fixture, Xunit.Abstractions.ITestOutputHelper output)
    : EndToEndTestsBase(fixture, output), IClassFixture<GpuEngineFixture>
{
    [SkippableFact]
    public void RunsOnTheGpu()
    {
        Engine engine = fixture.Require();
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        Assert.NotNull(engine.Placement);
        Assert.True(engine.Placement!.HeadOnGpu);
        Assert.Equal(engine.Config.LayerCount, engine.Placement.GpuLayers);
    }
}

public abstract class EndToEndTestsBase(EngineFixtureBase fixture, Xunit.Abstractions.ITestOutputHelper output)
{
    /// <summary>llama-simple -m Qwen3-0.6B-Q8_0.gguf -n 32 "The capital of France is" (greedy).</summary>
    private const string LlamaSimpleReference =
        " Paris. The capital of France is also the capital of the Republic of France. The capital of France is also the capital of the European Union. The capital of";

    [SkippableFact]
    public void GreedyMatchesLlamaSimple()
    {
        Engine engine = fixture.Require();
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        Assert.Equal([785, 6722, 315, 9625, 374], prompt);
        string text = string.Concat(s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 32 }).Select(p => p.Text));
        output.WriteLine(text);
        Assert.Equal(LlamaSimpleReference, text);
        Assert.Equal(FinishReason.Length, s.LastStats.FinishReason);
    }

    [SkippableFact]
    public void LastTokenLogitsMatchLlamaCpp()
    {
        // llama-eval-callback, same prompt: result_output starts 4.9821, 8.0272, 3.1938 (4.9601, 7.9955, 3.1769 with -fa off).
        // Per-layer sums agree to ~0.1%; the residual stream carries outliers in the thousands, so final logits
        // move by a few tenths, the same order as llama.cpp's own flash-attention on/off spread on other tokens.
        Engine engine = fixture.Require();
        using Session s = engine.CreateSession();
        float[] logits = s.Sync([785, 6722, 315, 9625, 374], out _);
        output.WriteLine($"{logits[0]} {logits[1]} {logits[2]}");
        Assert.Equal(4.9821, logits[0], 0.3);
        Assert.Equal(8.0272, logits[1], 0.3);
        Assert.Equal(3.1938, logits[2], 0.3);
        Assert.Equal(12095, Array.IndexOf(logits, logits.Max())); // " Paris"
    }

    [SkippableFact]
    public void SyncReusesCommonPrefixAndMatchesFullEval()
    {
        Engine engine = fixture.Require();
        List<int> a = engine.Tokenizer.Encode("The quick brown fox jumps over the lazy dog. The quick brown fox");
        List<int> b = engine.Tokenizer.Encode("The quick brown fox jumps over the lazy dog. A slow green turtle");
        using Session s = engine.CreateSession();
        s.Sync(a, out int reused);
        Assert.Equal(0, reused);
        float[] incremental = s.Sync(b, out reused);
        int lcp = a.Zip(b).TakeWhile(p => p.First == p.Second).Count();
        Assert.Equal(lcp, reused);
        Assert.Equal(b, s.Tokens);

        using Session fresh = engine.CreateSession();
        float[] full = fresh.Sync(b, out _);
        float maxDiff = full.Zip(incremental).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| incremental vs full: {maxDiff}");
        Assert.True(maxDiff < 0.05f, $"max diff {maxDiff}");
        Assert.Equal(Array.IndexOf(full, full.Max()), Array.IndexOf(incremental, incremental.Max()));

        // Same prompt again: nothing to evaluate.
        s.Sync(b, out reused);
        Assert.Equal(b.Count, reused);
    }

    /// <summary>Two sessions of one engine generating concurrently (the engine-wide gate serializes their forward
    /// passes) give the same text as generating alone; without the gate they corrupted the shared scratch.</summary>
    [SkippableFact]
    public async Task ConcurrentSessionsMatchSequential()
    {
        Engine engine = fixture.Require();
        var gen = new GenerationOptions { MaxTokens = 24 };
        List<int> p1 = engine.Tokenizer.Encode("The capital of France is");
        List<int> p2 = engine.Tokenizer.Encode("Water boils at a temperature of");
        string Alone(List<int> p)
        {
            using Session s = engine.CreateSession();
            return string.Concat(s.Generate(p, SamplingOptions.Greedy, gen).Select(x => x.Text));
        }
        async Task<string> Async(List<int> p)
        {
            using Session s = engine.CreateSession();
            string text = "";
            await foreach (TokenPiece x in s.GenerateAsync(p, SamplingOptions.Greedy, gen))
            {
                text += x.Text;
            }
            return text;
        }
        string e1 = Alone(p1), e2 = Alone(p2);
        for (int round = 0; round < 3; round++)
        {
            string[] got = await Task.WhenAll(Task.Run(() => Async(p1)), Task.Run(() => Async(p2)));
            Assert.Equal(e1, got[0]);
            Assert.Equal(e2, got[1]);
        }
    }

    /// <summary>A multi-chunk prefill cancelled in its second chunk keeps the first chunk: tokens and KV length
    /// agree, no device work is left recorded, and continuing with Eval gives the same logits as an uninterrupted
    /// evaluation (before the fix Eval wrote to positions after the discarded tokens).</summary>
    [SkippableFact]
    public void CancelledPrefillKeepsTokensAndKvConsistent()
    {
        Engine engine = fixture.Require();
        List<int> prompt = engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog. ", 30)));
        int batch = engine.Model.MaxBatch;
        Assert.True(prompt.Count > 2 * batch, $"{prompt.Count} tokens");
        using Session s = engine.CreateSession();
        using var cts = new CancellationTokenSource();
        int seen = 0;
        engine.Model.Trace = (name, _) =>
        {
            if (name == "l_out-5" && ++seen == 2)
            {
                cts.Cancel(); // second chunk, mid-way through the layers
            }
        };
        try
        {
            Assert.ThrowsAny<OperationCanceledException>(() => s.Eval(prompt.ToArray(), cts.Token));
        }
        finally
        {
            engine.Model.Trace = null;
        }
        Assert.Equal(batch, s.Kv.Length);
        Assert.Equal(prompt.Take(batch), s.Tokens);
        foreach (GpuBackend g in engine.Model.Owned.OfType<GpuBackend>())
        {
            Assert.False(g.Device.HasPendingWork);
        }

        float[] resumed = s.Eval(prompt.Skip(batch).ToArray());
        Assert.Equal(prompt, s.Tokens);
        using Session fresh = engine.CreateSession();
        float[] full = fresh.Sync(prompt, out _);
        float maxDiff = full.Zip(resumed).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| resumed vs full: {maxDiff}");
        Assert.True(maxDiff < 0.05f, $"max diff {maxDiff}");
    }

    [SkippableFact]
    public void KvCacheTruncateAndClear()
    {
        Engine engine = fixture.Require();
        using Session s = engine.CreateSession();
        s.Sync(engine.Tokenizer.Encode("one two three four"), out _);
        int n = s.Kv.Length;
        s.Kv.Truncate(n + 10);
        Assert.Equal(n, s.Kv.Length);
        s.Kv.Truncate(2);
        Assert.Equal(2, s.Kv.Length);
        s.Clear();
        Assert.Equal(0, s.Kv.Length);
        Assert.Empty(s.Tokens);
    }

    [SkippableFact]
    public void ContextOverflowStopsWithLength()
    {
        fixture.Require();
        using Engine small = Engine.Load(TestModels.Qwen3_06B, fixture.Options(24));
        using Session s = small.CreateSession();
        List<int> prompt = small.Tokenizer.Encode("Count from one to one hundred: one, two, three,");
        var pieces = s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 1000 }).ToList();
        Assert.Equal(FinishReason.Length, s.LastStats.FinishReason);
        Assert.Equal(24, s.Kv.Length);
        Assert.Equal(24 - prompt.Count + 1, s.LastStats.GeneratedTokens);
    }

    [SkippableFact]
    public async Task ChatStopsOnImEndAndCancels()
    {
        Engine engine = fixture.Require();
        using Session s = engine.CreateSession();
        var options = new GenerationOptions { MaxTokens = 64, RenderSpecial = false };
        Model.Prompt Chat(string text) => s.BuildChatPrompt([Tokenizer.ChatMessage.User(text)], ReasoningEffort.Off);
        string reply = "";
        await foreach (TokenPiece p in s.GenerateAsync(Chat("Reply with just the word: yes"), SamplingOptions.Greedy, options))
        {
            reply += p.Text;
        }
        output.WriteLine(reply);
        Assert.Equal(FinishReason.Stop, s.LastStats.FinishReason);
        Assert.Contains("yes", reply, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("<|im_end|>", reply);

        using var cts = new CancellationTokenSource();
        int n = 0;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (TokenPiece p in s.GenerateAsync(Chat("Write a long story."), SamplingOptions.Greedy, options, cts.Token))
            {
                if (++n == 3)
                {
                    cts.Cancel();
                }
            }
        });
        Assert.Equal(3, n);
    }
}
