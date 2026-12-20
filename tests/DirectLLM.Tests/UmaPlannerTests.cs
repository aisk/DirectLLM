using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The placement solver on a UMA adapter (an integrated GPU, <see cref="HardwareInfo.Uma"/>): the GPU's
/// buffers come out of the free RAM, one pool with the host-read weights and the caches; there is no expert cache
/// tier (resident if the experts fit, else on the CPU, as the cost model decides); the prefill stream stays off.</summary>
public class UmaPlannerTests
{
    private static HardwareInfo Uma(double budgetGiB, double ramGiB, CostModel? cost = null) =>
        Machine(budgetGiB, ramGiB, cost) with { Uma = true };

    [Fact]
    public void GpuBuffersComeOutOfTheFreeRam()
    {
        // 36 layers of 400 MiB: 14 GiB of weights.
        ModelInventory inv = Inventory(36, moe: false);
        PlacementPlan discrete = PlacementSolver.Solve(inv, Machine(16, 8), Ctx4K);
        Assert.Equal(36, discrete.GpuLayers);

        // The same budget on a UMA adapter with 8 GiB free: the GPU gets at most 8 - 4 GiB (HostReserveBytes).
        PlacementPlan uma = PlacementSolver.Solve(inv, Uma(16, 8), Ctx4K);
        Assert.Equal(8UL - 4 << 30, uma.AvailableBytes);
        Assert.InRange(uma.GpuLayers, 1, 35);
        Assert.True(uma.TotalBytes <= uma.AvailableBytes);
        Assert.Contains(uma.Notes, n => n.Contains("UMA adapter") && n.Contains("system RAM"));
        Assert.DoesNotContain(discrete.Notes, n => n.Contains("UMA"));

        // The DXGI budget still bounds the pool when it is the smaller one.
        Assert.Equal(Machine(2, 64).UsableVram, PlacementSolver.Solve(inv, Uma(2, 64), Ctx4K).AvailableBytes);
        // Unknown free RAM: only the budget.
        Assert.Equal(Machine(16, 0).UsableVram, PlacementSolver.Solve(inv, Uma(16, 0), Ctx4K).AvailableBytes);
    }

    [Fact]
    public void ThePrefixCacheSeesTheRamTheGpuTook()
    {
        ModelInventory inv = Inventory(36, moe: false, attn: 20 << 20, ffn: 60 << 20);
        PlacementPlan discrete = PlacementSolver.Solve(inv, Machine(8, 24), Ctx4K);
        PlacementPlan uma = PlacementSolver.Solve(inv, Uma(8, 24), Ctx4K);
        Assert.Equal(discrete.GpuLayers, uma.GpuLayers);
        Assert.True(uma.PrefixCacheBytes < discrete.PrefixCacheBytes,
            $"UMA {uma.PrefixCacheBytes >> 20} MiB, discrete {discrete.PrefixCacheBytes >> 20} MiB");
        // A quarter of the RAM left after the GPU's buffers, the host items and the reserve.
        ulong gpu = uma.TotalBytes;
        Assert.Equal(PlacementSolver.PrefixCacheAuto(Machine(8, 24) with { RamAvailable = (24UL << 30) - gpu },
            inv.EmbeddingBytes + inv.LoraBytes + inv.VisionBytes, 0, uma.PrefixEntryBytes).Bytes, uma.PrefixCacheBytes);
    }

    [Fact]
    public void MoeExpertsAreResidentOrOnTheCpuNeverCached()
    {
        // 48 layers x 128 experts x 3 MiB = 18 GiB of experts.
        ModelInventory inv = Moe30B();
        // Discrete card with 15.2 GiB: a slot cache.
        Assert.Equal(ExpertMode.Cache, PlacementSolver.Solve(inv, Machine(15.2, 64, Measured), Ctx4K).ExpertMode);

        // UMA with a large pool and a GPU that reads faster than the CPU: resident.
        CostModel igpu = Measured with { VramBandwidth = 90e9, CpuBandwidth = 60e9 };
        PlacementPlan big = PlacementSolver.Solve(inv, Uma(48, 64, igpu), Ctx4K);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.Equal(48, big.GpuLayers);

        // A pool too small for every expert: the CPU computes them, no slots for decode or prefill.
        PlacementPlan small = PlacementSolver.Solve(inv, Uma(48, 20, igpu), Ctx4K);
        Assert.Equal(ExpertMode.Cpu, small.ExpertMode);
        Assert.Equal(0, small.ExpertSlots);
        Assert.Equal(0, small.PrefillExpertSlots);
        Assert.Equal(0UL, small.ExpertVramBytes);
        Assert.True(small.GpuLayers > 0);
        Assert.Equal(0UL, small.StreamBytes);

        // Resident experts fit, but the CPU cores read the RAM faster than the GPU: the cost model keeps them on the
        // CPU.
        CostModel slowGpu = Measured with { VramBandwidth = 30e9, CpuBandwidth = 60e9 };
        PlacementPlan cpu = PlacementSolver.Solve(inv, Uma(48, 64, slowGpu), Ctx4K);
        Assert.Equal(ExpertMode.Cpu, cpu.ExpertMode);
        Assert.Equal(0UL, cpu.ExpertVramBytes);
        Assert.True(cpu.EstimatedTokensPerSecond >=
                    PlacementSolver.Solve(inv, Uma(48, 64, slowGpu), Ctx4K with { Tuning = Ctx4K.Tuning with { ExpertMode = ExpertMode.Resident } })
                        .EstimatedTokensPerSecond);
    }

    [Fact]
    public void ForcedExpertModesStillApplyOnUma()
    {
        ModelInventory inv = Moe30B();
        CostModel igpu = Measured with { VramBandwidth = 90e9, CpuBandwidth = 60e9 };
        PlacementPlan cache = PlacementSolver.Solve(inv, Uma(48, 20, igpu),
            Ctx4K with { Tuning = Ctx4K.Tuning with { ExpertMode = ExpertMode.Cache } });
        Assert.Equal(ExpertMode.Cache, cache.ExpertMode);
        Assert.True(cache.ExpertSlots >= PlacementSolver.MinSlots(inv.Config));
        Assert.True(cache.TotalBytes <= cache.AvailableBytes);

        // experts=cpu: decode on the CPU as asked, and no prefill slots (no cache tier on UMA).
        PlacementPlan cpu = PlacementSolver.Solve(inv, Uma(48, 64, igpu),
            Ctx4K with { Tuning = Ctx4K.Tuning with { ExpertMode = ExpertMode.Cpu } });
        Assert.Equal(ExpertMode.Cpu, cpu.ExpertMode);
        Assert.Equal(0, cpu.PrefillExpertSlots);

        Assert.Throws<OutOfVideoMemoryException>(() => PlacementSolver.Solve(inv, Uma(48, 20, igpu),
            Ctx4K with { Tuning = Ctx4K.Tuning with { ExpertMode = ExpertMode.Resident } }));
    }

    [Fact]
    public void TheStreamStaysOffOnUma()
    {
        ModelInventory inv = Dense8B();
        PlacementPlan uma = PlacementSolver.Solve(inv, Uma(2.5, 64, Measured), Ctx4K);
        Assert.InRange(uma.GpuLayers, 1, 35);
        Assert.Equal(0UL, uma.StreamBytes);
        Assert.Contains(uma.Notes, n => n.Contains("prefill-stream=on forces it"));
    }
}
