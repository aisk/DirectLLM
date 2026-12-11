using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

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
