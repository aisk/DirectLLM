using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>An engine for the session tests, loaded on first use, so a skipped class touches neither the file nor the
/// device.</summary>
public abstract class SessionModelFixture : IDisposable
{
    private readonly LazyEngine _engine;

    /// <param name="tolerance">Largest |dlogit| between two evaluations that split the batches differently. Null: there is
    /// none, since on a 35B GPU model a prompt batch and decode steps (GEMM vs matvec) can pick other experts, which moves
    /// single logits by units; the tests then compare sessions with the same batches bit for bit, or many
    /// positions.</param>
    /// <param name="trained">A trained model: its greedy replies are text (the random test models give arbitrary
    /// tokens), so the chat tests run.</param>
    /// <param name="longPrompts">Run the prompts past Qwen4's sparse attention start (fast models only).</param>
    /// <param name="gpuDecodeMisses">Expert cache misses in decode run on the GPU (uploaded) instead of the CPU: a
    /// CPU miss quantizes the activations, so with the default the logits of a decode step depend on what the cache
    /// held, and two sessions can only be compared bit for bit when every expert runs on the GPU.</param>
    /// <param name="fp32Gemm">Prefill GEMMs on fp32 activations (<c>kernel=gemm-*:fp32</c>): the int8
    /// GEMMs quantize a batch's activations where decode's matvecs do not, and a rounding step that flips with the
    /// order of a sum moves single logits by up to about 0.25 on the tiny models, far past tolerances meant for the
    /// order of summation.</param>
    /// <param name="shared">The big model's shared engine (<see cref="BigEngines.Shared"/>, which has the batch and
    /// decode-miss settings of these tests) instead of one of the fixture's own; the other load options are
    /// ignored.</param>
    /// <param name="superBatch">Tokens of a super-batch (<see cref="DebugOptions.SuperBatchTokens"/>; 0: off, null:
    /// auto as in a load of dllm): prompts run layer by layer over that many tokens on a GPU build with every layer
    /// on the GPU.</param>
    protected SessionModelFixture(string path, ComputeDevice backend, int contextSize = 4096, int batch = 64,
        bool slow = false, float? tolerance = 1e-3f, bool trained = true, bool longPrompts = false,
        bool gpuDecodeMisses = false, bool shared = false, bool fp32Gemm = false, int? superBatch = null)
    {
        ModelPath = path;
        Backend = backend;
        IsShared = shared;
        IsSlow = slow;
        Tolerance = tolerance;
        Trained = trained;
        LongPrompts = longPrompts;
        GpuDecodeMisses = gpuDecodeMisses;
        _engine = new(path,
            new EngineOptions
            {
                Context = contextSize,
                Device = backend,
                // The MTP draft head where the model has one: generation speculates (exactly, see
                // SpeculativeGreedyMatchesPlain), and a test can turn it off per generation.
                Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = SpeculativeOptions.MaxDepth },
                Log = _ => { },
                Debug = new DebugOptions { DecodeMissPolicy = gpuDecodeMisses ? Gpu.ExpertMissPolicy.Upload : Gpu.ExpertMissPolicy.Cpu, PrefillBatch = batch,
                    Kernels = fp32Gemm ? Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32") : [], SuperBatchTokens = superBatch },
            });
    }

    public string ModelPath { get; }
    public ComputeDevice Backend { get; }
    public bool IsShared { get; }
    public bool IsSlow { get; }
    public float? Tolerance { get; }
    public bool Trained { get; }
    public bool LongPrompts { get; }
    public bool GpuDecodeMisses { get; }

    /// <summary>The engine, or a skip: slow without DLLM_SLOW_TESTS=1, no GPU, or no model file.</summary>
    public Engine Require()
    {
        if (IsSlow)
        {
            Slow.Require();
        }
        if (!IsShared)
        {
            return _engine.Require();
        }
        if (Backend == ComputeDevice.Gpu)
        {
            GpuGate.Require();
        }
        TestModels.Require(ModelPath);
        Engine e = BigEngines.Shared(ModelPath, Backend);
        Assert.Equal(Backend, e.Backend);
        return e;
    }

    public void Dispose() => _engine.Dispose();
}

/// <summary>The session over a recurrent model: prefix reuse through the recurrent checkpoints, rewinds, chat
/// continuation, cancellation in prefill and in decode, and (Qwen4) rewinds past the start of the sparse attention.
/// Every test compares a resumed session with a fresh one. Run for Qwen3.5 and Qwen4 on the CPU and the GPU: the
/// small models always, the 35B ones as slow tests.</summary>
public abstract class SessionTests(SessionModelFixture fixture, ITestOutputHelper output)
{
    protected SessionModelFixture Fixture { get; } = fixture;

    protected ITestOutputHelper Output { get; } = output;

    /// <summary>Within the fixture's tolerance: for two sessions that split their batches differently.</summary>
    private void AssertClose(float[] expected, float[] actual, string what = "")
    {
        var d = new LogitsDiff(expected.Length);
        d.Add(expected, actual);
        Output.WriteLine($"{what} {d}");
        Assert.True(d.MaxAbs < Fixture.Tolerance, $"{what} {d} (tolerance {Fixture.Tolerance})");
    }

    /// <summary>Bit for bit: for two sessions that evaluated the same tokens in the same kinds of batches. The logits
    /// must be finite: two sessions that both give NaN compare equal.</summary>
    private static void AssertSame(float[] expected, float[] actual, string what)
    {
        if (!expected.AsSpan().SequenceEqual(actual))
        {
            var d = new LogitsDiff(expected.Length);
            d.Add(expected, actual);
            Assert.Fail($"{what} differs: {d}");
        }
        Assert.True(Array.TrueForAll(actual, float.IsFinite), $"{what}: the logits are not finite");
    }

    /// <summary>Evaluates a prompt and then <paramref name="reply"/> one decode step at a time, which gives the bits of
    /// verify steps too (<see cref="VerifyBatchMatchesDecodeSteps"/>). The reference for a session that continues after
    /// decode: a fresh prompt batch over the reply rounds differently, and on a 35B model one position can then be a KL
    /// of 1 away with nothing wrong (<see cref="PromptBatchMatchesDecodeSteps"/>).</summary>
    private static void Replay(Session session, IReadOnlyList<int> prompt, IEnumerable<int> reply)
    {
        session.Sync(prompt, out _);
        foreach (int token in reply)
        {
            session.Eval([token]);
        }
    }

    private static List<int> Repeated(Engine engine, int times) =>
        engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog. ", times)));

    /// <summary>The checkpoints a prompt of <paramref name="count"/> tokens leaves through <see cref="Session.Sync"/>
    /// from an empty cache: at the batch ends of all but the last 4 tokens, 4 tokens before the end and at the end;
    /// the newest <see cref="DeltaNetStateLayer.MaxCheckpoints"/> are kept.</summary>
    private static int[] Checkpoints(int count, int batch)
    {
        int head = count - Session.RecurrentCheckpointTail;
        return Enumerable.Range(1, head / batch).Select(k => k * batch).Append(head).Append(count).Distinct()
            .TakeLast(DeltaNetStateLayer.MaxCheckpoints).ToArray();
    }

    /// <summary>A layer in the middle of the trunk, for a trace hook that cancels between layers.</summary>
    private static int MiddleLayer(Engine engine) => Math.Min(5, engine.Config.LayerCount - 2);

    /// <summary>A new prompt sharing a prefix resumes from the latest checkpoint at or before the common prefix
    /// (the recurrent state cannot drop tokens), and gives the logits of a fresh evaluation.</summary>
    [SkippableFact]
    public void SyncResumesFromACheckpoint()
    {
        Engine engine = Fixture.Require();
        List<int> a = engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog. ", 4)) + "Then it");
        List<int> b = engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog. ", 4)) + "A slow green turtle");
        int lcp = a.Zip(b).TakeWhile(p => p.First == p.Second).Count();
        using Session s = engine.CreateSession();
        s.Sync(a, out int reused);
        Assert.Equal(0, reused);
        int expectedReuse = Checkpoints(a.Count, engine.Model.MaxBatch).Append(0).Where(p => p <= lcp).Max();
        float[] incremental = s.Sync(b, out reused);
        Output.WriteLine($"prompt {a.Count} tokens, common prefix {lcp}, reused {reused}");
        Assert.Equal(expectedReuse, reused);
        Assert.Equal(b, s.Tokens);
        Assert.Equal(b.Count, s.Kv.Length);

        using Session fresh = engine.CreateSession();
        AssertResumed(fresh.Sync(b, out _), incremental);

        // The same prompt again: nothing to evaluate. Its last token again (lcp = count - 1): back to the
        // checkpoint 4 tokens before the end.
        s.Sync(b, out reused);
        Assert.Equal(b.Count, reused);
        List<int> c = b.Take(b.Count - 1).Append(b[^2]).ToList();
        Assert.NotEqual(b[^1], b[^2]);
        float[] changedLast = s.Sync(c, out reused);
        Assert.Equal(b.Count - Session.RecurrentCheckpointTail, reused);
        using Session fresh2 = engine.CreateSession();
        AssertResumed(fresh2.Sync(c, out _), changedLast);

        // Without a tolerance one position says little (4% of the right ones are over a KL of 0.05, over half of those
        // resumed from a wrong state under it): ResumedPromptsMatchFreshOnes compares many.
        void AssertResumed(float[] expected, float[] actual)
        {
            if (Fixture.Tolerance is not null)
            {
                AssertClose(expected, actual);
            }
        }
    }

    /// <summary>The models without a tolerance: 32 prompts of real text, resumed from a checkpoint 5 or 12 tokens before
    /// their end, against fresh evaluations. The same prompts resumed from recurrent states one token too old must fail
    /// the limit, so the test shows on every run that it can tell. The limit is on the mean: over 32 positions of
    /// Qwen4-35B it is 6e-3 (99.9% of the resampled means under 1.6e-2), and 0.19 (99.9% over 4.9e-2) from the old
    /// states (docs/decisions.md, "Resumed prompts against fresh ones on Qwen4-35B").</summary>
    [SkippableFact]
    public void ResumedPromptsMatchFreshOnes()
    {
        const double maxMeanKl = 0.02;
        const int windows = 4, stride = 300;
        Engine engine = Fixture.Require();
        Skip.If(Fixture.Tolerance is not null, "compared within a tolerance (SyncResumesFromACheckpoint)");
        int[] text = [.. engine.Tokenizer.Encode(File.ReadAllText(TestModels.DataFile("parity_corpus_long.txt")))];
        LogitsDiff right = new(engine.Config.VocabSize), wrong = new(engine.Config.VocabSize);
        using Session resumed = engine.CreateSession(), old = engine.CreateSession(), fresh = engine.CreateSession();
        for (int w = 0; w < windows; w++)
        {
            int[] t = text[(w * stride)..((w + 1) * stride)];
            foreach (int at in new[] { 24, 50, 94, 150 })
            {
                // A cache whose prompt shares t[..position], which leaves a checkpoint there, and then differs.
                void Leave(Session session, int position) => session.Sync([.. t[..position],
                    .. Enumerable.Repeat(t[position] == 11 ? 12 : 11, Session.RecurrentCheckpointTail)], out _);
                // From an empty cache: a prefix pieced together by earlier resumes rounds differently in every batch.
                KvCacheState Saved(Session session, int position)
                {
                    session.Clear();
                    Leave(session, position);
                    engine.Model.FlushDevices();
                    return session.Kv.Save();
                }
                KvCacheState stale = WithRecurrentStates(Saved(resumed, at), at, Saved(old, at - 1), at - 1);
                foreach (int tail in new[] { 5, 12 })
                {
                    int[] prompt = t[..(at + tail)];
                    fresh.Clear();
                    float[] expected = fresh.Sync(prompt, out _);
                    Leave(resumed, at);
                    right.Add(expected, resumed.Sync(prompt, out int reused));
                    Assert.Equal(at, reused);
                    old.Kv.Restore(stale);
                    wrong.Add(expected, old.Sync(prompt, out reused));
                    Assert.Equal(at, reused);
                }
            }
        }
        Output.WriteLine($"resumed: {right}");
        Output.WriteLine($"from recurrent states one token too old: {wrong}");
        Assert.True(right.MeanKl < maxMeanKl, $"resumed: {right} (mean KL limit {maxMeanKl})");
        Assert.True(wrong.MeanKl > maxMeanKl, $"wrong states pass: {wrong} (mean KL limit {maxMeanKl})");
    }

    /// <summary><paramref name="state"/> with the recurrent layers' checkpoints at <paramref name="position"/> replaced
    /// by those of <paramref name="other"/> at <paramref name="otherPosition"/>.</summary>
    private static KvCacheState WithRecurrentStates(KvCacheState state, int position, KvCacheState other, int otherPosition) => new()
    {
        Length = state.Length,
        Capacity = state.Capacity,
        FirstLayer = state.FirstLayer,
        Log = state.Log,
        Layers = [.. state.Layers.Select((l, i) => l.State is null ? l : new KvLayerState
        {
            Length = l.Length,
            State = l.State,
            Checkpoints = [.. l.Checkpoints.Select(c => c.Position != position ? c
                : (position, other.Layers[i].Checkpoints.Single(o => o.Position == otherPosition).State))],
        })],
    };

    /// <summary>A prompt of six batches keeps only the newest checkpoints: a rewind into the first batches goes back to
    /// the oldest one left at or before the common prefix, or to 0. That is a batch end, so a fresh evaluation runs the
    /// same batches and gives the same bits. In super-batches it may group those batches otherwise, which changes the
    /// order of the layers but no batch's rows or results (<see cref="SuperBatchGpuTests"/>; on Qwen4 it changes which
    /// kernel applies a short batch's pending combine, <see cref="Qwen4KernelChecks"/>).</summary>
    [SkippableFact]
    public void RewindPastEvictedCheckpointsFallsBack()
    {
        Engine engine = Fixture.Require();
        int batch = engine.Model.MaxBatch;
        List<int> a = Repeated(engine, 60).Take(6 * batch + 10).ToList();
        Assert.Equal(6 * batch + 10, a.Count);
        int[] kept = Checkpoints(a.Count, batch);
        using Session s = engine.CreateSession();
        foreach (int lcp in new[] { 3 * batch + 5, kept[0] + 1, kept[1] + 2 })
        {
            s.Sync(a, out _);
            List<int> b = [.. a.Take(lcp), a[lcp] == 11 ? 12 : 11, .. a.Skip(lcp + 1).Take(5)];
            float[] resumed = s.Sync(b, out int reused);
            Output.WriteLine($"common prefix {lcp}, reused {reused}, checkpoints {string.Join(",", kept)}");
            Assert.Equal(kept.Append(0).Where(p => p <= lcp).Max(), reused);
            Assert.Equal(0, reused % batch);
            using Session fresh = engine.CreateSession();
            AssertSame(fresh.Sync(b, out _), resumed, $"lcp {lcp}");
        }
    }

    /// <summary>Generated tokens leave no checkpoint: a prompt that keeps the original prompt and changes the reply
    /// resumes at the end of the prompt, with the bits of a session that went on from there without the reply.</summary>
    [SkippableFact]
    public void RewindAfterDecodeResumesAtThePrompt()
    {
        Engine engine = Fixture.Require();
        List<int> prompt = Repeated(engine, 3);
        using Session s = engine.CreateSession();
        List<int> reply = s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 6, RenderSpecial = false })
            .Where(p => p.Token >= 0).Select(p => p.Token).ToList();
        Assert.Equal(6, reply.Count);
        Assert.Equal(prompt.Count + reply.Count, s.Kv.Length); // the last token is evaluated too
        List<int> next = [.. prompt, reply.Count > 0 && reply[0] == 11 ? 12 : 11, 13];
        float[] resumed = s.Sync(next, out int reused);
        Assert.Equal(prompt.Count, reused);
        using Session replay = engine.CreateSession();
        replay.Sync(prompt, out _);
        AssertSame(replay.Sync(next, out _), resumed, "the changed reply");
        if (Fixture.Tolerance is not null)
        {
            using Session fresh = engine.CreateSession();
            AssertClose(fresh.Sync(next, out _), resumed);
        }
    }

    /// <summary>A KV cache that grows as the context fills (and shrinks for a shorter prompt) gives the logits and the
    /// greedy reply of one created with room for them: a growth copies the rows bit for bit.</summary>
    [SkippableFact]
    public void GrowingKvMatchesAPreallocatedOne()
    {
        Engine engine = Fixture.Require();
        List<int> prompt = Repeated(engine, 12);
        var options = new GenerationOptions { MaxTokens = 24, RenderSpecial = false };
        using Session roomy = engine.CreateSession();
        float[] expected = roomy.Sync(prompt, out _);
        List<int> expectedReply = roomy.Generate(prompt, SamplingOptions.Greedy, options)
            .Where(p => p.Token >= 0).Select(p => p.Token).ToList();
        Session grown;
        KvCache.StepForTest = 32;
        try
        {
            grown = engine.CreateSession();
        }
        finally
        {
            KvCache.StepForTest = 0;
        }
        using (grown)
        {
            int start = grown.Kv.Allocated;
            KvCache.StepForTest = 32;
            try
            {
                Assert.Equal(expected, grown.Sync(prompt, out _));
                Assert.Equal(expectedReply, grown.Generate(prompt, SamplingOptions.Greedy, options)
                    .Where(p => p.Token >= 0).Select(p => p.Token).ToList());
                int large = grown.Kv.Allocated;
                Output.WriteLine($"{prompt.Count} + {expectedReply.Count} tokens: {start} -> {large} positions");
                if (engine.Backend == ComputeDevice.Gpu)
                {
                    Assert.True(large > start, $"the GPU cache grew ({start} -> {large})");
                }
                // A short prompt shrinks the cache again, and still matches a fresh evaluation.
                List<int> shorter = prompt[..8];
                float[] resumed = grown.Sync(shorter, out _);
                Assert.Equal(roomy.Sync(shorter, out _), resumed);
                if (engine.Backend == ComputeDevice.Gpu)
                {
                    Assert.True(grown.Kv.Allocated < large, $"the GPU cache shrank ({large} -> {grown.Kv.Allocated})");
                }
            }
            finally
            {
                KvCache.StepForTest = 0;
            }
        }
    }

    /// <summary>A chat's second turn reuses the first prompt up to its generation prompt's think block.</summary>
    [SkippableFact]
    public async Task ChatContinuationReusesThePrompt()
    {
        Engine engine = Fixture.Require();
        Skip.IfNot(Fixture.Trained, "a random model's reply does not survive detokenizing");
        using Session s = engine.CreateSession();
        var options = new GenerationOptions { MaxTokens = 16, RenderSpecial = false };
        ChatMessage[] turn1 = [ChatMessage.User("Name a color.")];
        string reply = "";
        await foreach (TokenPiece p in s.GenerateAsync(s.BuildChatPrompt(turn1, ReasoningEffort.Off), SamplingOptions.Greedy, options))
        {
            reply += p.Text;
        }
        int prompt1 = s.LastStats.PromptTokens;
        ChatMessage[] turn2 = [.. turn1, ChatMessage.Assistant(reply), ChatMessage.User("Another one.")];
        await foreach (TokenPiece _ in s.GenerateAsync(s.BuildChatPrompt(turn2, ReasoningEffort.Off), SamplingOptions.Greedy, options))
        {
        }
        Output.WriteLine($"reply '{reply}', prompt 1: {prompt1} tokens, turn 2 reused {s.LastStats.ReusedTokens}");
        // Qwen3.5's template re-renders the reply without the think block, so the second prompt resumes from the
        // checkpoint 4 tokens before the first one's end; Qwen4 keeps the block and may reuse the reply too.
        Assert.InRange(s.LastStats.ReusedTokens, prompt1 - Session.RecurrentCheckpointTail,
            engine.Config.Qwen4 is not null ? int.MaxValue : prompt1 - Session.RecurrentCheckpointTail);
    }

    /// <summary>A prefill cancelled in its second batch keeps the first batch: the layers that ran part of the second
    /// batch go back to the first batch's checkpoint, and continuing gives the bits of an uninterrupted run. In
    /// super-batches the first two batches are one step, which commits nothing until it ends: the cache goes back to
    /// its start.</summary>
    [SkippableFact]
    public void CancelledPrefillRollsTheStateBack()
    {
        Engine engine = Fixture.Require();
        int batch = engine.Model.MaxBatch;
        int committed = engine.Model.SuperBatchTokens >= 2 * batch ? 0 : batch;
        List<int> prompt = Repeated(engine, 15);
        Assert.True(prompt.Count > 2 * batch, $"{prompt.Count} tokens");
        using Session s = engine.CreateSession();
        using var cts = new CancellationTokenSource();
        int seen = 0;
        string at = $"l_out-{MiddleLayer(engine)}";
        engine.Model.Trace = (name, _) =>
        {
            if (name == at && ++seen == 2)
            {
                cts.Cancel(); // second batch, after the first layers (recurrent ones among them) advanced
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
        Assert.Equal(committed, s.Kv.Length);
        Assert.Equal(prompt.Take(committed), s.Tokens);

        float[] resumed = s.Eval(prompt.Skip(committed).ToArray());
        using Session whole = engine.CreateSession();
        AssertSame(whole.Eval(prompt.ToArray()), resumed, "the continued prompt");
        if (Fixture.Tolerance is not null)
        {
            using Session fresh = engine.CreateSession();
            AssertClose(fresh.Sync(prompt, out _), resumed);
        }
    }

    /// <summary>A super-batch cancelled after the first layers ran all of its sub-batches (more checkpoints than the
    /// ring keeps) goes back to its start, whose checkpoint the recurrent layers kept, and continuing gives the bits
    /// of an uninterrupted run. An engine with longer super-batches (the big models' auto 4096 tokens, as long as
    /// their test context) runs this one with super-batches of <see cref="CancelledSuperBatches"/> batches.</summary>
    [SkippableFact]
    public void CancelledSuperBatchKeepsItsStart()
    {
        Engine engine = Fixture.Require();
        int batch = engine.Model.MaxBatch, configured = engine.Model.SuperBatchTokens;
        int super = Math.Min(configured, CancelledSuperBatches * batch);
        Skip.If(super < CheckpointRing<object>.MaxCheckpoints * batch,
            $"super-batches of {super} tokens (at least {CheckpointRing<object>.MaxCheckpoints} batches of {batch} needed)");
        int[] prompt = Repeated(engine, 120).Take(batch + super).ToArray();
        Assert.Equal(batch + super, prompt.Length);
        engine.Model.SuperBatchTokens = super;
        try
        {
            using Session s = engine.CreateSession();
            s.Eval(prompt[..batch]);
            using var cts = new CancellationTokenSource();
            int seen = 0, last = super / batch;
            string at = $"l_out-{MiddleLayer(engine)}";
            engine.Model.Trace = (name, _) =>
            {
                if (name == at && ++seen == last)
                {
                    cts.Cancel(); // the middle layer's last sub-batch: the layers before it ran every sub-batch
                }
            };
            try
            {
                Assert.ThrowsAny<OperationCanceledException>(() => s.Eval(prompt[batch..], cts.Token));
            }
            finally
            {
                engine.Model.Trace = null;
            }
            Assert.Equal(batch, s.Kv.Length);
            float[] resumed = s.Eval(prompt[batch..]);
            using Session fresh = engine.CreateSession();
            fresh.Eval(prompt[..batch]);
            AssertSame(fresh.Eval(prompt[batch..]), resumed, "the continued prompt");
        }
        finally
        {
            engine.Model.SuperBatchTokens = configured; // the big engines are shared with the other classes
        }
    }

    /// <summary>Batches in the super-batch of <see cref="CancelledSuperBatchKeepsItsStart"/> at most: more than the
    /// checkpoint ring keeps, and with the batch before it well within a 4096-token context.</summary>
    private const int CancelledSuperBatches = 8;

    /// <summary>Cancelling a generation while a decode step runs (between its layers) lets the step finish: the
    /// session keeps the prompt and every token the generation yielded, the recurrent state is not rolled back to the
    /// prompt's checkpoint, and the next prompt that extends the reply reuses all of it with the logits, bit for bit, of
    /// a session that decoded exactly the yielded tokens. With speculation (depth 1: verify steps of 2 rows) the step that is cancelled has decided tokens the
    /// generation never yields, and the session drops them.</summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(1)]
    public void CancelledDecodeKeepsTheReply(int depth)
    {
        Engine engine = Fixture.Require();
        using Session s = engine.CreateSession();
        IReadOnlyList<int> prompt = s.BuildChatPrompt([ChatMessage.User("Count from one to twenty in words.")], ReasoningEffort.Off);
        using var cts = new CancellationTokenSource();
        int decodeSteps = 0;
        var yielded = new List<int>();
        string at = $"l_out-{MiddleLayer(engine)}";
        int rows = engine.Model.Mtp is null ? 1 : depth + 1;
        engine.Model.Trace = (name, h) =>
        {
            if (name == at && h.NTokens == rows && ++decodeSteps == 5)
            {
                cts.Cancel(); // inside the fifth decode step
            }
        };
        try
        {
            Assert.ThrowsAny<OperationCanceledException>(() =>
            {
                foreach (TokenPiece p in s.Generate(prompt, SamplingOptions.Greedy,
                             new GenerationOptions { MaxTokens = 32, RenderSpecial = false, SpeculativeDepth = depth }, cts.Token))
                {
                    yielded.Add(p.Token);
                }
            });
        }
        finally
        {
            engine.Model.Trace = null;
        }
        // Before the fifth step: the first token and at least one decided token per step.
        Assert.InRange(yielded.Count, 5, rows == 1 ? 5 : 1 + 4 * rows);
        Assert.Equal(prompt.Concat(yielded), s.Tokens);
        Assert.Equal(s.Tokens.Count, s.Kv.Length);

        List<int> next = [.. prompt, .. yielded, .. engine.Tokenizer.Encode(" and")];
        float[] resumed = s.Sync(next, out int reused);
        Assert.Equal(prompt.Count + yielded.Count, reused);
        using Session replay = engine.CreateSession();
        Replay(replay, prompt, yielded);
        AssertSame(replay.Sync(next, out _), resumed, "the continued reply");
        if (Fixture.Tolerance is not null)
        {
            using Session fresh = engine.CreateSession();
            AssertClose(fresh.Sync(next, out _), resumed);
        }
    }

    /// <summary>A reply evaluated in one prompt batch and in decode steps. On the models without a tolerance the two round
    /// differently (int8 GEMMs quantize a batch's activations, a matvec does not) and may route to other experts, so
    /// single positions differ by KLs up to about 1: the median over the positions and the share of far ones are
    /// what stays small.</summary>
    [SkippableFact]
    public void PromptBatchMatchesDecodeSteps()
    {
        Engine engine = Fixture.Require();
        string[] questions = ["Count from one to twenty in words.", "Explain why the sky is blue.", "List five European capitals."];
        int vocab = engine.Config.VocabSize;
        var kls = new List<double>();
        foreach (string question in questions)
        {
            using Session steps = engine.CreateSession(), batch = engine.CreateSession();
            IReadOnlyList<int> prompt = steps.BuildChatPrompt([ChatMessage.User(question)], ReasoningEffort.Off);
            int next = ArgMax(steps.Sync(prompt, out _));
            batch.Sync(prompt, out _);
            var reply = new List<int>();
            var logits = new List<float[]>();
            for (int i = 0; i < 16; i++)
            {
                reply.Add(next);
                logits.Add(steps.Eval([next]));
                next = ArgMax(logits[^1]);
            }
            float[] rows = batch.EvalAll(reply.ToArray());
            for (int i = 0; i < reply.Count; i++)
            {
                var d = new LogitsDiff(vocab);
                d.Add(rows.AsSpan(i * vocab, vocab), logits[i]);
                kls.Add(d.MeanKl);
                Assert.True(Fixture.Tolerance is null || d.MaxAbs < Fixture.Tolerance,
                    $"'{question}' step {i}: {d} (tolerance {Fixture.Tolerance})");
            }
        }
        kls.Sort();
        double median = kls[kls.Count / 2];
        double far = kls.Count(k => k > 0.05) / (double)kls.Count;
        Output.WriteLine($"KL over {kls.Count} positions: median {median:E2}, mean {kls.Average():E2}, max {kls[^1]:E2}, " +
            $"{far:P0} above 0.05");
        Assert.True(median < 1e-3, $"median KL {median:E2}");
        // A fault in fewer than half of the positions leaves the median alone. Qwen4-35B has 7-10% above 0.05.
        Assert.True(far <= 0.25, $"{far:P0} of the positions have a KL above 0.05");
    }

    /// <summary>Every prompt batch leaves a checkpoint, also a batch of one token: a prompt of 5 tokens (its first
    /// part is one token) and one whose first part ends in a one-token batch (MaxBatch + 1 tokens) can both be resumed
    /// 4 tokens before their end, where a fresh evaluation starts a batch too: the bits are the same.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)] // batch + 1 + the 4-token tail
    public void OneTokenPromptBatchesTakeACheckpoint(bool afterAFullBatch)
    {
        Engine engine = Fixture.Require();
        int length = (afterAFullBatch ? engine.Model.MaxBatch : 0) + 1 + Session.RecurrentCheckpointTail;
        List<int> a = Repeated(engine, 30).Take(length).ToList();
        Assert.Equal(length, a.Count);
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        List<int> b = [.. a.Take(length - 1), a[^1] == a[^2] ? a[^3] : a[^2]];
        float[] incremental = s.Sync(b, out int reused);
        Assert.Equal(length - Session.RecurrentCheckpointTail, reused);
        using Session fresh = engine.CreateSession();
        AssertSame(fresh.Sync(b, out _), incremental, "the changed last token");
    }

    /// <summary>Qwen4: a prompt past the start of the sparse attention, rewound to a checkpoint in the sparse range
    /// (the pools past it are stale until rebuilt), then decode steps there: the logits of a fresh evaluation.</summary>
    [SkippableFact]
    public void RewindAcrossTheSparseThreshold()
    {
        Engine engine = Fixture.Require();
        Skip.If(engine.Config.Qwen4 is null || !Fixture.LongPrompts, "Qwen4's sparse range on a small model only");
        int from = engine.Config.Qwen4!.SparseFrom;
        int[] a = LongTokens(engine, from + 250);
        int lcp = from + 150;
        int[] b = [.. a.Take(lcp), a[lcp] == 11 ? 12 : 11, .. a.Skip(lcp + 1).Take(20)];
        using Session s = engine.CreateSession(), fresh = engine.CreateSession();
        s.Sync(a, out _);
        float[] resumed = s.Sync(b, out int reused);
        Output.WriteLine($"sparse from {from}, common prefix {lcp}, reused {reused}");
        Assert.InRange(reused, from, lcp);
        AssertClose(fresh.Sync(b, out _), resumed, "prompt");
        foreach (int t in a.Skip(lcp + 30).Take(4))
        {
            AssertClose(fresh.Eval([t]), s.Eval([t]), "decode");
        }
    }

    private static int ArgMax(float[] v) => Array.IndexOf(v, v.Max());

    /// <summary>Positions of the speculation slots of every recurrent layer.</summary>
    private static IEnumerable<IReadOnlyList<int>> SpeculationSlots(KvCache kv) =>
        Enumerable.Range(0, kv.LayerCount).Select(i => kv[i] switch
        {
            DeltaNetStateLayer l => l.SpeculationPositions,
            Gpu.GpuDeltaNetStateLayer g => g.SpeculationPositions,
            _ => null,
        }).OfType<IReadOnlyList<int>>();

    /// <summary>Speculative decoding with a trivial drafter (the last token, repeated): each step evaluates the next
    /// token and <see cref="CheckpointRing{TBuffer}.SpeculationSlots"/> drafts one decode step at a time, then rolls
    /// the rejected drafts back through the speculation slots (no replay: the cache lands on the exact length). The
    /// logits of every step and the recurrent state at the end are bit-identical to plain greedy decoding.</summary>
    [SkippableFact]
    public void SpeculativeDecodeRollsBackExactly()
    {
        Engine engine = Fixture.Require();
        const int slots = CheckpointRing<NativeBuffer>.SpeculationSlots;
        List<int> prompt = Repeated(engine, 3);
        using Session plain = engine.CreateSession(), spec = engine.CreateSession();

        float[] logits = plain.Sync(prompt, out _);
        var expected = new List<float[]> { logits };
        const int steps = 12;
        for (int i = 0; i < steps + slots + 1; i++)
        {
            logits = plain.Eval([ArgMax(logits)]);
            expected.Add(logits);
        }

        logits = spec.Sync(prompt, out _);
        var actual = new List<float[]> { logits };
        spec.Kv.BeginSpeculation();
        int rollbacks = 0, rounds = 0;
        while (actual.Count <= steps)
        {
            int x0 = ArgMax(logits);
            int length = spec.Kv.Length;
            // Verify: evaluate the token and its drafts, then keep the drafts the model agrees with.
            // The drafter repeats the last token; every other round it drafts the next vocabulary id instead, so a
            // random model stuck on one token still rejects some drafts.
            int draft = rounds++ % 2 == 0 ? x0 : (x0 + 1) % engine.Config.VocabSize;
            var rows = new List<float[]> { spec.Eval([x0]) };
            for (int d = 0; d < slots; d++)
            {
                rows.Add(spec.Eval([draft]));
            }
            int accepted = 0;
            while (accepted < slots && ArgMax(rows[accepted]) == draft)
            {
                accepted++;
            }
            if (accepted < slots)
            {
                spec.Kv.Truncate(length + 1 + accepted);
                Assert.Equal(length + 1 + accepted, spec.Kv.Length); // restored from a slot, not an older checkpoint
                rollbacks++;
            }
            actual.AddRange(rows.Take(accepted + 1));
            logits = rows[accepted];
        }
        spec.Kv.EndSpeculation();
        Assert.All(SpeculationSlots(spec.Kv), Assert.Empty);
        Output.WriteLine($"{actual.Count - 1} tokens, {rollbacks} rollbacks");
        Assert.True(rollbacks > 0);

        // Plain decoding to the end of the reference: the same logits and state.
        Assert.Equal(plain.Tokens.Take(spec.Kv.Length), spec.Tokens);
        while (spec.Kv.Length < plain.Kv.Length)
        {
            actual.Add(spec.Eval([plain.Tokens[spec.Kv.Length]]));
        }
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.True(expected[i].AsSpan().SequenceEqual(actual[i]), $"step {i}: logits differ");
        }
        AssertSameRecurrentState(plain.Kv, spec.Kv);
    }

    /// <summary>The CPU recurrent states of two caches hold the same bits (GPU layers: compared through the logits).</summary>
    private static unsafe void AssertSameRecurrentState(KvCache a, KvCache b)
    {
        for (int i = 0; i < a.LayerCount; i++)
        {
            if (a[i] is DeltaNetStateLayer x && b[i] is DeltaNetStateLayer y)
            {
                long floats = x.ConvFloats + x.StateFloats + x.ExtraFloats;
                Assert.True(new ReadOnlySpan<float>(x.Conv, (int)floats).SequenceEqual(new ReadOnlySpan<float>(y.Conv, (int)floats)),
                    $"layer {i}: recurrent state differs");
            }
        }
    }

    /// <summary>Speculative verification in one batch (the token and its drafts as rows of one forward pass): the
    /// logits are bit-identical to the same batch without speculation (the state is kept after each row without
    /// changing the computation), and rolling back to any row continues bit for bit like a session that decoded only
    /// the accepted tokens.</summary>
    [SkippableFact]
    public void BatchedVerifyRollsBackToEveryRow()
    {
        Engine engine = Fixture.Require();
        const int slots = CheckpointRing<NativeBuffer>.SpeculationSlots;
        List<int> prompt = Repeated(engine, 3);
        using Session plain = engine.CreateSession(), spec = engine.CreateSession();
        float[] logits = plain.Sync(prompt, out _);
        spec.Sync(prompt, out _);
        int x0 = ArgMax(logits);
        int[] batch = [x0, .. Enumerable.Repeat(x0, slots)];
        int length = prompt.Count;
        float[] expected = plain.EvalAll(batch);
        for (int keep = slots; keep >= 0; keep--)
        {
            spec.Kv.Truncate(length);
            Assert.Equal(length, spec.Kv.Length);
            spec.Kv.BeginSpeculation();
            float[] rows = spec.EvalAll(batch);
            Assert.True(expected.AsSpan().SequenceEqual(rows), "the speculative batch changed the logits");
            // Accept keep drafts: back to the state after row keep (the last row is the live state).
            spec.Kv.Truncate(length + 1 + keep);
            Assert.Equal(length + 1 + keep, spec.Kv.Length);
            spec.Kv.EndSpeculation();
            int next = x0;
            float[] resumed = spec.Eval([next]);
            using Session replay = engine.CreateSession();
            Replay(replay, prompt, batch.Take(1 + keep));
            AssertSame(replay.Eval([next]), resumed, $"accepted {keep}");
            if (Fixture.Tolerance is not null)
            {
                using Session fresh = engine.CreateSession();
                fresh.Sync([.. prompt, .. batch.Take(1 + keep)], out _);
                AssertClose(fresh.Eval([next]), resumed, $"accepted {keep}, fresh");
            }
        }
    }

    /// <summary>Records what an <see cref="IHiddenSink"/> receives: the position and a copy of the rows per batch.</summary>
    private sealed class RecordingSink : IHiddenSink
    {
        public List<(int Pos0, float[] Rows)> Batches { get; } = new();

        public void Accept(HiddenState hidden, int pos0) => Batches.Add((pos0, hidden.Span.ToArray()));
    }

    /// <summary>The hidden sink receives every batch's final hidden state (the trunk's last l_out, before the head) at
    /// its position, and does not change the logits.</summary>
    [SkippableFact]
    public void HiddenSinkSeesTheFinalHiddenState()
    {
        Engine engine = Fixture.Require();
        // The model directly, as a session would: under the gate, so no background work (the memory governor's idle
        // check, the hot-expert preload) uses the device meanwhile.
        using EngineGate.Releaser held = engine.Gate.Enter();
        Transformer model = engine.Model;
        int[] tokens = Repeated(engine, 12).Take(model.MaxBatch + 9).ToArray();
        Assert.Equal(model.MaxBatch + 9, tokens.Length);

        float[] Run(IHiddenSink? sink, List<float[]>? trace)
        {
            using KvCache kv = model.CreateKvCache(tokens.Length);
            string last = $"l_out-{engine.Config.LayerCount - 1}";
            model.Trace = trace is null ? null : (name, h) =>
            {
                if (name == last)
                {
                    trace.Add(h.Span.ToArray());
                }
            };
            try
            {
                return model.Forward(tokens, kv, allLogits: true, sink: sink);
            }
            finally
            {
                model.Trace = null;
            }
        }

        float[] plain = Run(null, null);
        var sink = new RecordingSink();
        float[] withSink = Run(sink, null);
        var trace = new List<float[]>();
        Run(null, trace);
        Assert.True(plain.AsSpan().SequenceEqual(withSink), "the sink changed the logits");
        Assert.Equal([0, model.MaxBatch], sink.Batches.Select(c => c.Pos0));
        Assert.Equal(tokens.Length * engine.Config.HiddenWidth, sink.Batches.Sum(c => c.Rows.Length));
        Assert.Equal(trace.Count, sink.Batches.Count);
        for (int i = 0; i < trace.Count; i++)
        {
            Assert.True(trace[i].AsSpan().SequenceEqual(sink.Batches[i].Rows), $"batch {i}: the sink's rows differ from l_out");
        }
    }

    /// <summary>A speculative verify batch (a token and its drafts, a decode batch of up to
    /// <see cref="SpeculativeOptions.MaxDepth"/> + 1 rows) gives each row the logits of a decode step, bit for bit:
    /// the GPU runs such batches as multi-row matvecs (not GEMMs) and its expert misses as in decode.</summary>
    [SkippableFact]
    public void VerifyBatchMatchesDecodeSteps()
    {
        Engine engine = Fixture.Require();
        // The model directly, as a session would: under the gate, so no background work (the memory governor's idle
        // check, the hot-expert preload) uses the device meanwhile.
        using EngineGate.Releaser held = engine.Gate.Enter();
        Transformer model = engine.Model;
        int vocab = engine.Config.VocabSize;
        List<int> prompt = Repeated(engine, 3);
        int[] next = [.. Repeated(engine, 1).Take(SpeculativeOptions.MaxDepth + 1)];
        using KvCache a = model.CreateKvCache(256), b = model.CreateKvCache(256);
        model.Forward(prompt.ToArray(), a);
        model.Forward(prompt.ToArray(), b);
        float[] rows = new float[next.Length * vocab];
        model.ForwardInto(next, a, rows, allLogits: true, decode: true);
        for (int i = 0; i < next.Length; i++)
        {
            float[] one = new float[vocab];
            model.ForwardInto([next[i]], b, one, decode: true);
            Assert.True(one.AsSpan().SequenceEqual(rows.AsSpan(i * vocab, vocab)), $"row {i} differs from its decode step");
        }
    }

    /// <summary>Greedy generation with the MTP draft head gives the tokens plain greedy decoding gives, at every
    /// depth, and leaves the same cache behind (a later turn reuses it).</summary>
    [SkippableFact]
    public void SpeculativeGreedyMatchesPlain()
    {
        Engine engine = Fixture.Require();
        Skip.If(engine.Model.Mtp is null, "no MTP layer");
        Skip.If(engine.Backend == ComputeDevice.Gpu && engine.Model.ExpertStats is not null && !Fixture.GpuDecodeMisses &&
            engine.Placement?.ExpertMode != Gpu.ExpertMode.Resident, "decode steps depend on the expert cache (CPU misses)");
        List<int> prompt = Fixture.Trained
            ? engine.CreateSession().BuildChatPrompt([ChatMessage.User("Count from one to twenty in words.")], ReasoningEffort.Off).ToList()
            : Repeated(engine, 2);
        const int tokens = 48;
        int[] Run(int depth, out GenerationStats stats, out int[] cache, SpeculationController? adaptive = null)
        {
            using Session s = engine.CreateSession();
            s.Adaptive = adaptive;
            int[] reply = [.. s.Generate(prompt, SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = tokens, SpeculativeDepth = depth }).Select(p => p.Token).Where(t => t >= 0)];
            stats = s.LastStats;
            cache = [.. s.Tokens];
            Assert.False(s.Kv.Speculating);
            return reply;
        }
        Output.WriteLine($"MTP draft head on the {engine.Model.Mtp!.Device}" +
            (engine.Placement?.MtpNote is { } note ? $" ({note})" : ""));
        int[] plain = Run(0, out _, out int[] plainCache);
        for (int depth = 1; depth <= SpeculativeOptions.MaxDepth; depth++)
        {
            int[] spec = Run(depth, out GenerationStats stats, out int[] cache);
            Output.WriteLine($"depth {depth}: {stats.AcceptedDrafts}/{stats.DraftedTokens} drafts accepted " +
                $"({stats.AcceptanceRate:P0}), {stats.SpeculativeSteps} steps");
            Assert.Equal(plain, spec);
            Assert.Equal(plainCache, cache);
            Assert.True(stats.SpeculativeSteps > 0);
            if (Fixture.Trained)
            {
                Assert.True(stats.AcceptedDrafts > 0, "a trained MTP head accepts some drafts");
            }
        }
        // Auto's adaptive choice mixes plain and speculative steps (a probe every second step mixes them whatever the
        // timing says); the tokens and the cache stay those of plain decoding.
        int[] mixed = Run(1, out GenerationStats m, out int[] mixedCache, new SpeculationController(probeInterval: 2));
        Output.WriteLine($"adaptive: {m.SpeculativeSteps} speculative steps, {m.PlainSteps} plain");
        Assert.Equal(plain, mixed);
        Assert.Equal(plainCache, mixedCache);
        Assert.True(m.SpeculativeSteps > 0 && m.PlainSteps > 0);
    }

    /// <summary>The MTP draft head runs where the plan put it: on the GPU next to a trunk that is all there (the GPU
    /// kernels cover its layer), else on the CPU.</summary>
    [SkippableFact]
    public void MtpHeadRunsWhereThePlanSays()
    {
        Engine engine = Fixture.Require();
        Skip.If(engine.Model.Mtp is null, "no MTP layer");
        IMtpHead mtp = engine.Model.Mtp;
        Output.WriteLine($"MTP draft head on the {mtp.Device}; plan: {engine.Placement?.MtpNote ?? "-"}");
        Assert.Equal(engine.Placement is { MtpOnGpu: true } ? "gpu" : "cpu", mtp.Device);
        if (engine.Placement is { } p && p.GpuLayers == engine.Config.LayerCount && p.HeadOnGpu && engine.Options.Speculative.Mode == SpeculativeMode.Auto)
        {
            Assert.Equal("gpu", mtp.Device);
        }
    }

    [SkippableFact]
    public void GreedyAnswer()
    {
        Engine engine = Fixture.Require();
        Skip.IfNot(Fixture.Trained, "a random model");
        using Session s = engine.CreateSession();
        IReadOnlyList<int> prompt = s.BuildChatPrompt([ChatMessage.User("What is the capital of France? Answer in one word.")], ReasoningEffort.Off);
        string text = string.Concat(s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 8, RenderSpecial = false })
            .Select(p => p.Text));
        Output.WriteLine(text);
        Assert.Contains("Paris", text);
    }

    /// <summary>The prefix cache: a conversation replaced by another prompt is parked and restored for its next turn,
    /// bit for bit (<see cref="PrefixCacheScenarios"/>).</summary>
    [SkippableFact]
    public void PrefixCacheRestoresAConversationBitForBit()
    {
        Engine engine = Fixture.Require();
        PrefixCacheScenarios.RestoresAConversationBitForBit(engine, Output);
    }

    /// <summary>The prefix cache resumes a recurrent state at a checkpoint below the parked length.</summary>
    [SkippableFact]
    public void PrefixCacheRestoresBelowTheEntrysLength()
    {
        Engine engine = Fixture.Require();
        PrefixCacheScenarios.RestoresBelowTheEntrysLength(engine, Output);
    }

    [SkippableFact]
    public void PrefixCacheRotatesThreeConversations()
    {
        Engine engine = Fixture.Require();
        PrefixCacheScenarios.RotatesThreeConversationsUnderABudgetOfTwo(engine, Output);
        PrefixCacheScenarios.CachePromptFalseStillParks(engine);
    }
}

/// <summary>The tiny Qwen4 (<see cref="TestModels.Qwen4Tiny"/>) on the CPU.</summary>
public sealed class Qwen4Fixture() : SessionModelFixture(TestModels.Qwen4Tiny, ComputeDevice.Cpu, trained: false,
    longPrompts: true)
{
}

/// <summary>The GPU-sized tiny Qwen4 (<see cref="TestModels.Qwen4Wide"/>) with every layer on the GPU, in batches of
/// 64.</summary>
public sealed class Qwen4GpuSessionFixture() : SessionModelFixture(TestModels.Qwen4Wide, ComputeDevice.Gpu,
    tolerance: 1e-2f, trained: false, longPrompts: true, fp32Gemm: true)
{
}

[Trait("Category", "Model")]
public class Qwen4SessionTests(Qwen4Fixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen4Fixture>
{
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class Qwen4GpuSessionTests(Qwen4GpuSessionFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen4GpuSessionFixture>
{
}

/// <summary><see cref="Qwen4GpuSessionFixture"/> with prompts in super-batches of 4 batches (256 tokens).</summary>
public sealed class Qwen4GpuSuperBatchSessionFixture() : SessionModelFixture(TestModels.Qwen4Wide, ComputeDevice.Gpu,
    tolerance: 1e-2f, trained: false, longPrompts: true, fp32Gemm: true, superBatch: 256)
{
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class Qwen4GpuSuperBatchSessionTests(Qwen4GpuSuperBatchSessionFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen4GpuSuperBatchSessionFixture>
{
}

/// <summary>Qwen3.5-0.8B on the GPU (<see cref="Qwen35GpuFixture"/>) with prompts in super-batches of 4 batches
/// (256 tokens).</summary>
public sealed class Qwen35GpuSuperBatchFixture() : SessionModelFixture(TestModels.Qwen35_08B, ComputeDevice.Gpu,
    contextSize: 512, tolerance: 2e-3f, fp32Gemm: true, superBatch: 256)
{
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class Qwen35GpuSuperBatchSessionTests(Qwen35GpuSuperBatchFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen35GpuSuperBatchFixture>
{
}

