using DirectLLM.Runtime;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The context and the prefill batch weighed together (<see cref="PlacementSolver.ChooseContextAndBatch"/>):
/// the context rule's context, unless its plan at its batch slows the floor's reference turn past the limit.</summary>
public class ContextBatchTests
{
    private static readonly PlanOptions Opts = new() { MaxBatch = 256, Debug = new DebugOptions { PrefillStream = PrefillStreamMode.Off } };

    private const int Ceiling = 32768;

    private static double Turn(ModelInventory inv, HardwareInfo hw, int ctx, int batch) =>
        PlacementSolver.ReferenceTurnSeconds(
            PlacementSolver.Solve(inv, hw, Opts with { ContextSize = ctx, MaxBatch = batch }), ContextSize.AutoFloor - 1);

    private static int Batch(ModelInventory inv, HardwareInfo hw, int ctx) =>
        PlacementSolver.ChooseBatch(inv, hw, Opts with { ContextSize = ctx });

    /// <summary>Over a sweep of card sizes: the batch is the batch rule's at the chosen context, the context at most
    /// the context rule's, and its turn is within the limit of the floor's; a smaller one is chosen only when
    /// the context rule's would not. A slot cache on a small card is where this moves the context: the golden plans
    /// of Qwen3-30B-A3B and Qwen4-35B-A3B pin those moves; the synthetic 30B MoE moved at 2.75-3 GiB (8192 / 512
    /// against 4096 / 512) only while the prefill estimate charged a small cache 30-40% too little, and keeps 8192 now.</summary>
    [Theory]
    [InlineData("moe30b")]
    [InlineData("dense8b")]
    public void KeepsTheContextRuleUnlessItsBatchSlowsTheTurn(string model)
    {
        ModelInventory inv = model == "moe30b" ? Moe30B() : Dense8B();
        for (double gib = 1.5; gib <= 16; gib += 0.25)
        {
            HardwareInfo hw = Machine(gib, 32);
            (int byDecode, _) = PlacementSolver.ChooseContext(inv, _ => hw, Opts, Ceiling);
            (int ctx, int batch, string note) = PlacementSolver.ChooseContextAndBatch(inv, _ => hw, Opts, Ceiling);
            Assert.True(ctx <= byDecode, $"{gib} GiB: {ctx} above the context rule's {byDecode}");
            Assert.Equal(Batch(inv, hw, ctx), batch);
            if (ctx == ContextSize.AutoFloor && byDecode == ContextSize.AutoFloor)
            {
                continue;
            }
            double floor = Turn(inv, hw, ContextSize.AutoFloor, Batch(inv, hw, ContextSize.AutoFloor));
            if (ctx > ContextSize.AutoFloor)
            {
                Assert.True(Turn(inv, hw, ctx, batch) <= ContextSize.AutoFullLimit(floor, PlacementSolver.BatchTurnDecodeTokens), $"{gib} GiB: {note}");
            }
            if (ctx < byDecode)
            {
                Assert.True(Turn(inv, hw, byDecode, Batch(inv, hw, byDecode)) > ContextSize.AutoFullLimit(floor, PlacementSolver.BatchTurnDecodeTokens),
                    $"{gib} GiB: {note}");
                Assert.Contains("turn", note);
            }
        }
    }

    /// <summary>A context the plan does not choose, or a forced batch, leaves the rules apart: the floor, or a
    /// ceiling at the floor, is the context rule's answer with the batch rule's batch.</summary>
    [Fact]
    public void AtTheFloorItIsTheBatchRule()
    {
        ModelInventory inv = Moe30B();
        HardwareInfo hw = Machine(14, 32);
        (int ctx, int batch, _) = PlacementSolver.ChooseContextAndBatch(inv, _ => hw, Opts, 4096);
        Assert.Equal(4096, ctx);
        Assert.Equal(Batch(inv, hw, 4096), batch);
    }
}
