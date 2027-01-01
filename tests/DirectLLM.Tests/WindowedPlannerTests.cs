using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>Plans of models whose layers read a sliding window (<see cref="KvWindow"/>), and of the output head at long
/// context.</summary>
public class WindowedPlannerTests
{
    private const int Window = Windowed8BWindow, Context = 32768;

    private static PlanOptions Options => Ctx4K with { ContextSize = Context, MaxBatch = 256 };

    [Fact]
    public void ASlidingLayerCountsItsRows()
    {
        ModelInventory inv = Windowed8B();
        ModelConfig kv = inv.Config;
        int rows = Window + KvWindow.DefaultReserve + KvWindow.Gap;
        Assert.Equal(GpuKvLayer.BytesFor(rows, kv), inv.SessionBytes(0, Context));
        Assert.Equal(GpuKvLayer.BytesFor(Context, kv), inv.SessionBytes(3, Context));
        Assert.Equal(GpuKvLayer.BytesFor(4096, kv), inv.SessionBytes(0, 4096));
        ModelInventory less = inv with { WindowReserve = KvWindow.SmallReserve };
        Assert.Equal(GpuKvLayer.BytesFor(Window + KvWindow.SmallReserve + KvWindow.Gap, kv), less.SessionBytes(0, Context));
        // A snapshot holds rows, not the state copies of a recurrent layer, whose bytes do not grow either.
        ulong expected = 0;
        for (int i = 0; i < inv.Layers; i++)
        {
            expected += inv.SessionBytes(i, Context);
        }
        Assert.Equal(expected, inv.SnapshotBytes(Context, mtp: false));
    }

    /// <summary>The small reserve for a layer or the head on the GPU that makes decoding faster by enough, and never for
    /// less.</summary>
    [Fact]
    public void TheReserveShrinksWhereALayerIsWorthIt()
    {
        ModelInventory inv = Windowed8B(), small = inv with { WindowReserve = KvWindow.SmallReserve };
        int shrunk = 0, kept = 0, tooLittle = 0;
        for (double vram = 2; vram < 8; vram += 0.05)
        {
            HardwareInfo hw = Machine(vram, cost: Measured);
            PlacementPlan plan = PlacementSolver.Solve(inv, hw, Options);
            PlacementPlan less = PlacementSolver.Solve(small, hw, Options); // the small reserve in both tries
            Assert.True(plan.TotalBytes <= hw.VramBudget);
            Assert.Equal(Window, plan.Window);
            if (plan.WindowReserve == KvWindow.SmallReserve)
            {
                shrunk++;
                Assert.Equal((less.GpuLayers, less.HeadOnGpu), (plan.GpuLayers, plan.HeadOnGpu));
                Assert.Contains($"up to {KvWindow.SmallReserve} tokens", plan.Describe());
            }
            else
            {
                kept++;
                Assert.Equal(KvWindow.DefaultReserve, plan.WindowReserve);
                if (less.WeightBytes > plan.WeightBytes)
                {
                    double gain = PlacementSolver.DecodeGain(less, plan);
                    Assert.True(gain < PlacementSolver.SmallReserveGain, $"{vram:F2} GiB: {gain:P1}");
                    tooLittle++;
                }
            }
        }
        Assert.True(shrunk > 0 && kept > 0 && tooLittle > 0,
            $"{shrunk} plans shrank the reserve, {kept} kept it, {tooLittle} of them for a small gain");
        // Everything on the GPU: nothing to gain.
        Assert.Equal(KvWindow.DefaultReserve, PlacementSolver.Solve(inv, Machine(14, cost: Measured), Options).WindowReserve);
    }

    /// <summary>A forced batch the cache has no room for beside the window: the plan has the batch that runs.</summary>
    [Theory]
    [InlineData(KvWindow.DefaultReserve, 5118)]
    [InlineData(KvWindow.SmallReserve, 2046)]
    public void TheBatchFitsTheRows(int reserve, int most)
    {
        ModelInventory inv = Windowed8B() with { WindowReserve = reserve };
        PlacementPlan Plan(int batch, int context) =>
            PlacementSolver.Solve(inv, Machine(0, cost: Measured), Options with { ContextSize = context, MaxBatch = batch });
        Assert.Equal(most, new KvWindow(Context, Window, reserve).MaxBatch);
        Assert.Equal(most, Plan(8192, Context).MaxBatch);
        Assert.Equal(1024, Plan(1024, Context).MaxBatch);
        Assert.Equal(2048, Plan(2048, 4096).MaxBatch); // every row is kept
        Assert.Equal(8192, PlacementSolver.Solve(Dense8B(), Machine(0, cost: Measured), Options with { MaxBatch = 8192 }).MaxBatch);
    }

    [Fact]
    public void AModelWithoutAWindowHasNone()
    {
        PlacementPlan plan = PlacementSolver.Solve(Dense8B(), Machine(4, cost: Measured), Options);
        Assert.Equal(0, plan.Window);
        Assert.DoesNotContain("sliding-window", plan.Describe());
    }

    [Fact]
    public void AnUncalibratedCostPricesTheCpuCalls() => Assert.InRange(CostModel.Default.CpuCallSeconds, 50e-6, 100e-6);
}
