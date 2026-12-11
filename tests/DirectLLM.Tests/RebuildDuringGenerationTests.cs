using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>A layer rebuild in the middle of a generation, with a second session holding a finished turn: the
/// generation goes on from where it was (with the MTP draft head where the model has one, so speculation crosses the
/// rebuild), and the other session's next turn reuses its cache. With every layer staying on the GPU both give the
/// tokens of a run without the rebuild; with half the layers moved to the CPU both keep their caches and go on. The
/// rebuild runs between two tokens of the generation, under the gate, as the memory policy would between turns.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class RebuildDuringGenerationTests(GpuFixture gpu, ITestOutputHelper output)
{
    private const int ReplyTokens = 32, RebuildAfter = 12, TurnTokens = 12;

    public static TheoryData<string> Models => new() { "qwen3", "qwen35", "qwen4" };

    private static string PathOf(string model) => model switch
    {
        "qwen3" => TestModels.Qwen3_06B,
        "qwen35" => TestModels.Qwen35_08B,
        _ => TestModels.Qwen4Wide,
    };

    private sealed record Result(int[] Reply, int[] SecondTurn, int SecondTurnReused, GenerationStats ReplyStats);

    /// <summary>Session B answers a first turn; session A then generates, and <paramref name="between"/> runs after
    /// <see cref="RebuildAfter"/> of its tokens; then B answers a second turn on top of its first.</summary>
    private static Result Run(Engine engine, Action between)
    {
        var options = new GenerationOptions { MaxTokens = ReplyTokens };
        List<int> promptA = engine.Tokenizer.Encode("The history of memory management in operating systems begins with");
        List<int> promptB = engine.Tokenizer.Encode("A short guide to brewing tea: first, warm the pot, then");
        using Session a = engine.CreateSession();
        using Session b = engine.CreateSession();
        int[] firstTurn = Tokens(b.Generate(promptB, SamplingOptions.Greedy, options with { MaxTokens = TurnTokens }));

        var reply = new List<int>();
        bool done = false;
        foreach (TokenPiece piece in a.Generate(promptA, SamplingOptions.Greedy, options))
        {
            if (piece.Token >= 0)
            {
                reply.Add(piece.Token);
            }
            if (reply.Count == RebuildAfter && !done)
            {
                between();
                done = true;
            }
        }
        Assert.True(done, $"the reply ended after {reply.Count} tokens");
        Assert.False(a.Kv.Speculating);
        GenerationStats replyStats = a.LastStats;

        List<int> turn2 = [.. promptB, .. firstTurn, .. engine.Tokenizer.Encode(" Next,")];
        int[] secondTurn = Tokens(b.Generate(turn2, SamplingOptions.Greedy, options with { MaxTokens = TurnTokens }));
        return new Result([.. reply], secondTurn, b.LastStats.ReusedTokens, replyStats);
    }

    private static int[] Tokens(IEnumerable<TokenPiece> pieces) => [.. pieces.Select(p => p.Token).Where(t => t >= 0)];

    private static Engine Load(string model) => Engine.Load(TestModels.Require(PathOf(model)), new EngineOptions
    {
        Context = 512,
        Device = ComputeDevice.Gpu,
        Log = _ => { },
        // The draft head where the model has one (Qwen3.5, Qwen4), so the reply speculates across the rebuild.
        Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 },
        Tuning = new TuningOptions { PrefillBatch = 64 },
    });

    private static void Rebuild(Engine engine, ulong vramCap)
    {
        using (engine.Gate.Enter())
        {
            engine.RebuildLayers(false, vramCap, "test");
        }
    }

    private void Log(string model, string what, Result r) =>
        output.WriteLine($"{model} {what}: reply {string.Join(" ", r.Reply)}; {r.ReplyStats.SpeculativeSteps} speculative " +
            $"steps, {r.ReplyStats.AcceptedDrafts}/{r.ReplyStats.DraftedTokens} drafts accepted; second turn reused " +
            $"{r.SecondTurnReused} tokens");

    /// <summary>A rebuild in place: the reply and the other session's second turn are those of a run without it, and
    /// the second turn reuses the first's cache.</summary>
    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void RebuildInPlaceDuringAReplyKeepsBothSessions(string model)
    {
        gpu.Require();
        using var vram = new FixedVram();
        using Engine engine = Load(model);
        Result reference = Run(engine, () => { });
        int gpuLayers = engine.Placement!.GpuLayers;
        Result rebuilt = Run(engine, () => Rebuild(engine, 0));
        Log(model, "reference", reference);
        Log(model, "rebuilt", rebuilt);
        Assert.Equal(gpuLayers, engine.Placement!.GpuLayers);
        Assert.Equal(1, engine.MemoryStatus!.Events.Count(x => x.Kind == Runtime.Memory.MemoryEventKind.Rebuild));
        Assert.Equal(reference.Reply, rebuilt.Reply);
        Assert.Equal(reference.SecondTurn, rebuilt.SecondTurn);
        Assert.Equal(reference.SecondTurnReused, rebuilt.SecondTurnReused);
        Assert.True(rebuilt.SecondTurnReused > 0, "the second turn reuses the first's cache");
        if (engine.Model.Mtp is not null)
        {
            Assert.True(rebuilt.ReplyStats.SpeculativeSteps > 0);
            Assert.Equal(reference.ReplyStats.DraftedTokens, rebuilt.ReplyStats.DraftedTokens);
            Assert.Equal(reference.ReplyStats.AcceptedDrafts, rebuilt.ReplyStats.AcceptedDrafts);
        }
    }

    /// <summary>A rebuild with half the layers: the reply goes on to its length and the other session's second turn
    /// still reuses its cache, the states of the moved layers now in CPU caches.</summary>
    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void RebuildWithFewerLayersDuringAReplyKeepsBothSessions(string model)
    {
        gpu.Require();
        using var vram = new FixedVram();
        using Engine engine = Load(model);
        Result reference = Run(engine, () => { });
        PlacementPlan full = engine.Placement!;
        Result rebuilt = Run(engine, () => Rebuild(engine, full.TotalBytes / 2));
        Log(model, "reference", reference);
        Log(model, "rebuilt", rebuilt);
        output.WriteLine($"{model}: {full.GpuLayers} -> {engine.Placement?.GpuLayers ?? 0} GPU layers");
        Assert.InRange(engine.Placement?.GpuLayers ?? 0, 0, full.GpuLayers - 1);
        Assert.Equal(ReplyTokens, rebuilt.Reply.Length);
        Assert.Equal(reference.SecondTurnReused, rebuilt.SecondTurnReused);
        if (engine.Model.Mtp is not null)
        {
            Assert.True(rebuilt.ReplyStats.SpeculativeSteps > 0);
        }
    }
}
