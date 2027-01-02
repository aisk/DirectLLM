using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The placement solver on synthetic inventories: dense and MoE placement, expert modes and slot caps, the
/// calibrated cost model, hit-rate curves, KV per session, the RAM arena and SSD tiers, and size parsing.</summary>
public class PlannerTests
{
    [Fact]
    public void SolverPlacesDenseModels()
    {
        ModelInventory inv = Inventory(36, moe: false);
        PlacementPlan all = PlacementSolver.Solve(inv, Machine(16, 16), Ctx4K);
        Assert.Equal(36, all.GpuLayers);
        Assert.True(all.HeadOnGpu);
        Assert.Equal(ExpertMode.Cpu, all.ExpertMode);
        Assert.True(all.GpuBeatsCpu);

        PlacementPlan part = PlacementSolver.Solve(inv, Machine(4, 16), Ctx4K);
        Assert.InRange(part.GpuLayers, 1, 35);
        Assert.False(part.HeadOnGpu);
        Assert.True(part.TotalBytes <= part.AvailableBytes);
        Assert.True(part.RamReadPerToken > 0);

        Assert.Throws<OutOfVideoMemoryException>(() => PlacementSolver.Solve(inv, Machine(4, 16), Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = 36 } }));
        Assert.Equal(0, PlacementSolver.Solve(inv, new HardwareInfo(), Ctx4K).GpuLayers);
    }

    /// <summary>The head and the last layers come in whole pieces: a dense model's head goes to the GPU beside CPU layers,
    /// or stays on the CPU beside all of them, where that is the faster turn.</summary>
    [Fact]
    public void ADenseModelsHeadGoesWhereTheTurnIsFastest()
    {
        ModelInventory inv = Inventory(36, moe: false), without = inv with { HeadGpuSupported = false };
        bool besideCpuLayers = false, onCpuAlone = false;
        for (double gib = 2; gib < 16; gib += 1.0 / 16)
        {
            PlacementPlan plan = PlacementSolver.Solve(inv, Machine(gib, 16, Measured), Ctx4K);
            PlacementPlan layers = PlacementSolver.Solve(without, Machine(gib, 16, Measured), Ctx4K);
            Assert.True(plan.TotalBytes <= plan.AvailableBytes);
            Assert.True(PlacementSolver.ReferenceTurnSeconds(plan, 512) <= PlacementSolver.ReferenceTurnSeconds(layers, 512));
            besideCpuLayers |= plan.HeadOnGpu && plan.GpuLayers < 36;
            onCpuAlone |= !plan.HeadOnGpu && plan.GpuLayers == 36;
        }
        Assert.True(besideCpuLayers && onCpuAlone);

        // A forced count keeps its layers and takes the head where it fits.
        PlacementPlan forced = PlacementSolver.Solve(inv, Machine(16, 16, Measured), Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = 20 } });
        Assert.Equal((20, true), (forced.GpuLayers, forced.HeadOnGpu));
        PlacementPlan moe = PlacementSolver.Solve(Moe30B(), Machine(16, 16, Measured), Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = 20 } });
        Assert.Equal((20, false), (moe.GpuLayers, moe.HeadOnGpu));

        // Every layer fits, the head does not: the forced count takes the automatic plan's placement, and a placement
        // to return to is planned as it was.
        PlacementPlan alone = Enumerable.Range(16, 240).Select(i => PlacementSolver.Solve(inv, Machine(i / 16.0, 16, Measured), Ctx4K))
            .First(p => p.GpuLayers == 36 && !p.HeadOnGpu);
        HardwareInfo tight = Enumerable.Range(16, 240).Select(i => Machine(i / 16.0, 16, Measured)).First(hw => hw.UsableVram == alone.AvailableBytes);
        PlacementPlan all = PlacementSolver.Solve(inv, tight, Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = 36 } });
        Assert.Equal((36, false), (all.GpuLayers, all.HeadOnGpu));
        foreach ((int layers, bool head) in new[] { (36, false), (20, true), (20, false), (1, true) })
        {
            PlacementPlan back = PlacementSolver.Solve(inv, tight, Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = layers, HeadOnGpu = head } });
            Assert.Equal((layers, head), (back.GpuLayers, back.HeadOnGpu));
        }

        // The hidden state goes to the CPU and back: one more wait than with the head on the CPU.
        CostModel cost = Measured;
        double Seconds(bool head) => PlacementSolver.Estimate(inv, cost, 20, head, ExpertMode.Cpu, 0, ExpertMissPolicy.Cpu).Seconds;
        double moved = inv.HeadTensorBytes / cost.CpuBandwidth - inv.HeadTensorBytes / cost.VramBandwidth -
                       PlacementSolver.HeadKernels * cost.DispatchSeconds;
        Assert.Equal(moved - cost.SyncSeconds - cost.SubmitSeconds, Seconds(false) - Seconds(true), 9);
    }

    [Fact]
    public void PartialDenseOffloadReservesThePrefillStream()
    {
        ModelInventory inv = Dense8B();
        HardwareInfo small = Machine(2.6, 16, Measured);
        PlacementPlan off = PlacementSolver.Solve(inv, small, Ctx4K with { Debug = Ctx4K.Debug with { PrefillStream = PrefillStreamMode.Off } });
        PlacementPlan auto = PlacementSolver.Solve(inv, small, Ctx4K);
        Assert.InRange(off.GpuLayers, 2, 35);
        Assert.Equal(0UL, off.StreamBytes);
        Assert.Null(off.StreamCost);
        ulong expected = PlacementSolver.StreamReserve(inv, 4096, auto.GpuLayers);
        Assert.True(expected > 0);
        Assert.Equal(expected, auto.StreamBytes);
        Assert.NotNull(auto.StreamCost);
        Assert.InRange(auto.GpuLayers, Math.Max(1, off.GpuLayers - 2), off.GpuLayers);
        Assert.True(auto.TotalBytes <= auto.AvailableBytes);
        Assert.Equal(PlacementSolver.StreamHostBytes(inv, auto.GpuLayers, 256), auto.StreamHostBytes);
        Assert.InRange(auto.StreamHostBytes, 64UL << 20, 256UL << 20);
        Assert.Contains("prefill stream", auto.ToString());
        Assert.Contains("Prefill of the CPU layers", auto.Describe());
        Assert.Contains("staging ring", auto.Describe());
        Assert.NotNull(auto.StreamReason);

        // Every layer on the GPU, or a MoE model: no stream.
        Assert.Equal(0UL, PlacementSolver.Solve(inv, Machine(16, 16, Measured), Ctx4K).StreamBytes);
        Assert.Equal(0UL, PlacementSolver.Solve(Moe30B(), Machine(4), Ctx4K).StreamBytes);

        // Explicit layers that only fit without the stream keep the layers; the CPU layers prefill on the CPU.
        if (auto.GpuLayers < off.GpuLayers)
        {
            PlacementPlan explicitLayers = PlacementSolver.Solve(inv, small, Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = off.GpuLayers } });
            Assert.Equal(off.GpuLayers, explicitLayers.GpuLayers);
            Assert.Equal(0UL, explicitLayers.StreamBytes);
            Assert.Contains(explicitLayers.Notes, n => n.Contains("prefill streaming"));
            // On: the stream is required, so the same layers are an error.
            Assert.Throws<OutOfVideoMemoryException>(() => PlacementSolver.Solve(inv, small,
                Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = off.GpuLayers, PrefillStream = PrefillStreamMode.On } }));
        }
        // Room for a layer, but not for a layer and the stream: the layer wins.
        inv = inv with { HeadGpuSupported = false };
        ulong one = PlacementSolver.Solve(inv, Machine(16, 16), Ctx4K with { Debug = Ctx4K.Debug with { GpuLayers = 1, PrefillStream = PrefillStreamMode.Off } }).TotalBytes;
        HardwareInfo tight = Machine(0, 16) with
        {
            GpuAvailable = true,
            VramBudget = Math.Max((ulong)Math.Ceiling(one / PlacementSolver.BudgetFraction) + 1, one + PlacementSolver.ReserveBytes + 1),
        };
        PlacementPlan single = PlacementSolver.Solve(inv, tight, Ctx4K);
        Assert.Equal(1, single.GpuLayers);
        Assert.Equal(0UL, single.StreamBytes);
    }

    /// <summary>The output head takes the place of GPU layers only where a short turn is faster and decode is not slower over
    /// the context, and where not every layer fits both placements win somewhere.</summary>
    [Fact]
    public void TheHeadTakesTheLayersPlaceOnlyWhereItDecodesFaster()
    {
        ModelInventory inv = Dense8B();
        int head = 0, layers = 0;
        for (int i = 0; i < 128; i++)
        {
            double gib = 2 + i / 2 / 16.0;
            PlanOptions o = Ctx4K with { ContextSize = i % 2 == 0 ? 4096 : 32768 };
            HardwareInfo hw = Machine(gib, 16, Measured);
            PlacementPlan plan = PlacementSolver.Solve(inv, hw, o);
            PlacementPlan withLayers = PlacementSolver.Solve(inv, hw, o with { Debug = o.Debug with { HeadOnGpu = false } });
            if (plan.GpuLayers == plan.LayerCount || withLayers.GpuLayers == withLayers.LayerCount)
            {
                continue;
            }
            if (!plan.HeadOnGpu)
            {
                layers++;
                continue;
            }
            head++;
            Assert.True(plan.GpuLayers < withLayers.GpuLayers);
            double gain = PlacementSolver.DecodeGain(plan, withLayers);
            Assert.True(gain >= -PlacementSolver.NearTie, $"{gib} GiB: {gain:P1}");
            Assert.True(PlacementSolver.ReferenceTurnSeconds(plan, 512) < PlacementSolver.ReferenceTurnSeconds(withLayers, 512));
        }
        Assert.True(head > 0 && layers > 0, $"{head} with the head, {layers} without");
    }

    /// <summary>At 32K the head wins a short chat by more than the layers win a full context (measured on Qwen3-8B,
    /// docs/decisions.md): neither end decides alone.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    public void AShortChatCountsInALongContext(double vram)
    {
        ModelInventory inv = Dense8B();
        HardwareInfo hw = Machine(vram, cost: Measured);
        PlanOptions o = Ctx4K with { ContextSize = 32768 };
        PlacementPlan plan = PlacementSolver.Solve(inv, hw, o);
        PlacementPlan layers = PlacementSolver.Solve(inv, hw, o with { Debug = o.Debug with { HeadOnGpu = false } });
        Assert.True(plan.HeadOnGpu);
        Assert.True(plan.GpuLayers < layers.GpuLayers);
        Assert.True(plan.Estimator!.At(512) > layers.Estimator!.At(512));
        Assert.True(plan.EstimatedFullTokensPerSecond < layers.EstimatedFullTokensPerSecond);
        // The same difference seen from the other side.
        Assert.Equal(1, (1 + PlacementSolver.DecodeGain(plan, layers)) * (1 + PlacementSolver.DecodeGain(layers, plan)), 9);
    }

    /// <summary>The reservation rule: free when it fits next to the layers; when it costs GPU layers, only if a
    /// typical turn's prefill gain exceeds its decode loss (Auto), always with On; never on UMA adapters (Auto).</summary>
    [Fact]
    public void PrefillStreamReservationFollowsTheTurnCost()
    {
        ModelInventory inv = Dense8B();
        // Find a budget where the stream costs exactly one layer, and one where it fits in the slack.
        HardwareInfo? costs = null, slack = null;
        for (double gib = 1.5; gib < 5 && (costs is null || slack is null); gib += 1.0 / 64)
        {
            HardwareInfo hw = Machine(gib, 16, Measured);
            int without = PlacementSolver.Solve(inv, hw, Ctx4K with { Debug = Ctx4K.Debug with { PrefillStream = PrefillStreamMode.Off } }).GpuLayers;
            PlacementPlan forced = PlacementSolver.Solve(inv, hw, Ctx4K with { Debug = Ctx4K.Debug with { PrefillStream = PrefillStreamMode.On } });
            if (without >= 36 || forced.StreamBytes == 0)
            {
                continue;
            }
            if (forced.GpuLayers == without - 1)
            {
                costs ??= hw;
            }
            else if (forced.GpuLayers == without)
            {
                slack ??= hw;
            }
        }
        Assert.NotNull(costs);
        Assert.NotNull(slack);

        PlacementPlan free = PlacementSolver.Solve(inv, slack, Ctx4K);
        Assert.True(free.StreamBytes > 0);
        Assert.Contains("no GPU layer lost", free.StreamReason);

        // 8B on a 5700X-like CPU: one GPU layer costs ~5 ms per decoded token, the stream saves seconds of prefill.
        PlacementPlan pays = PlacementSolver.Solve(inv, costs, Ctx4K);
        Assert.True(pays.StreamBytes > 0);
        Assert.Contains("costs 1 GPU layer", pays.StreamReason);
        (bool ok, double gain, double loss, _) = PlacementSolver.StreamPaysOff(inv, costs, Ctx4K, pays.GpuLayers,
            pays.GpuLayers + 1, n => n == 36);
        Assert.True(ok && gain > loss && loss > 0, $"gain {gain}, loss {loss}");

        // A CPU as fast as the GPU path makes streaming worthless: the layer is kept.
        HardwareInfo fastCpu = costs with { Cost = Measured with { CpuPrefillFlops = 50e12 } };
        PlacementPlan kept = PlacementSolver.Solve(inv, fastCpu, Ctx4K);
        Assert.Equal(0UL, kept.StreamBytes);
        Assert.Equal(pays.GpuLayers + 1, kept.GpuLayers);
        Assert.Contains(kept.Notes, n => n.Contains("prefill stream not reserved"));
        // On reserves it anyway.
        PlacementPlan on = PlacementSolver.Solve(inv, fastCpu, Ctx4K with { Debug = Ctx4K.Debug with { PrefillStream = PrefillStreamMode.On } });
        Assert.True(on.StreamBytes > 0);
        Assert.True(on.StreamCost!.Force);

        // UMA: no stream in Auto (with a note), On forces it.
        PlacementPlan uma = PlacementSolver.Solve(inv, slack with { Uma = true }, Ctx4K);
        Assert.Equal(0UL, uma.StreamBytes);
        Assert.Contains(uma.Notes, n => n.Contains("UMA"));
        Assert.True(PlacementSolver.Solve(inv, slack with { Uma = true }, Ctx4K with { Debug = Ctx4K.Debug with { PrefillStream = PrefillStreamMode.On } }).StreamBytes > 0);
    }

    /// <summary>The second way to reserve the stream: a long prompt gets much faster and decode loses little. Qwen3-8B at 6G
    /// and 16K reads long prompts through the stream, whatever the batch rule takes; at 4K, where no long prompt fits, three sessions keep their layers.</summary>
    [Fact]
    public void ALongPromptKeepsThePrefillStream()
    {
        ModelInventory inv = Dense8B();
        // With a CPU this fast a short prompt alone does not pay for the stream.
        CostModel fastCpu = Measured with { CpuPrefillFlops = 4 * Measured.CpuPrefillFlops };
        PlacementPlan Plan(double gib, PlanOptions o, PrefillStreamMode mode = PrefillStreamMode.Auto, CostModel? cost = null) =>
            PlacementSolver.Solve(inv, Machine(gib, 32, cost ?? Measured), o with { Debug = o.Debug with { PrefillStream = mode } });
        PlanOptions long512 = Ctx4K with { ContextSize = 16384, MaxBatch = 512 };
        PlanOptions cpuHead = long512 with { Debug = long512.Debug with { HeadOnGpu = false } };
        int kept = 0;
        for (double gib = 1; gib < 8; gib += 1.0 / 16)
        {
            foreach (PlanOptions o in new[] { cpuHead, cpuHead with { ContextSize = 32768 } })
            {
                PlacementPlan plan = Plan(gib, o, cost: fastCpu), off = Plan(gib, o, PrefillStreamMode.Off, fastCpu);
                if (plan.StreamReason?.Contains("cold 8192-token prompt") != true)
                {
                    continue;
                }
                kept++;
                Assert.True(PlacementSolver.DecodeGain(plan, off) >= -PlacementSolver.LongPromptDecodeLoss, $"{gib} GiB");
                Assert.True(plan.Prefill!.Seconds(8192, 0) * PlacementSolver.LongPromptSpeedup <= off.Prefill!.Seconds(8192, 0), $"{gib} GiB");
            }
        }
        Assert.True(kept > 0);

        // A larger batch does not take the VRAM of a stream that fits at the smallest one.
        for (double gib = 4; gib < 7; gib += 1.0 / 16)
        {
            HardwareInfo hw = Machine(gib, 32, Measured);
            PlacementPlan chosen = PlacementSolver.Solve(inv, hw, long512 with { MaxBatch = PlacementSolver.ChooseBatch(inv, hw, long512) });
            PlacementPlan smallest = PlacementSolver.Solve(inv, hw, long512 with { MaxBatch = 128 });
            Assert.True(chosen.StreamBytes > 0 || smallest.StreamBytes == 0, $"{gib} GiB");
        }

        PlanOptions sessions = Ctx4K with { Sessions = 3 };
        Assert.Equal(Plan(6, sessions, PrefillStreamMode.Off).GpuLayers, Plan(6, sessions).GpuLayers);
    }

    /// <summary>The per-batch decision: small batches stay on the CPU, large ones stream; the KV prefix copy makes
    /// long positions cost more on the streamed side; uncalibrated rates need a larger batch; the min-tokens
    /// override and On replace the costs.</summary>
    [Fact]
    public void StreamCostModelDecidesPerBatch()
    {
        ModelInventory inv = Dense8B();
        StreamCostModel m = PlacementSolver.StreamCost(inv, Measured, new DebugOptions(), 20);
        Assert.Equal(1.2, m.Margin);
        Assert.False(m.Streams(1, 0));
        Assert.False(m.Streams(8, 0));
        Assert.True(m.Streams(64, 0));
        Assert.True(m.Streams(256, 0));
        int min0 = m.MinStreamedTokens(0, 256);
        Assert.InRange(min0, 9, 40);
        // The KV prefix: 4 KiB per position and layer, so 32K positions add ~128 MiB per layer to the streamed side.
        Assert.True(m.StreamSeconds(64, 32768) > m.StreamSeconds(64, 0) + 100e6 / m.UploadBandwidth);
        // A slow link (2 GB/s) needs larger batches.
        StreamCostModel slow = PlacementSolver.StreamCost(inv, Measured with { UploadBandwidth = 2e9 }, new DebugOptions(), 20);
        Assert.True(slow.MinStreamedTokens(0, 256) > min0);
        // Uncalibrated: default rates and a 2x margin.
        StreamCostModel unknown = PlacementSolver.StreamCost(inv, CostModel.Default, new DebugOptions(), 20);
        Assert.Equal(2, unknown.Margin);
        Assert.False(unknown.Calibrated);
        Assert.True(unknown.MinStreamedTokens(0, 256) > min0);
        // Overrides.
        StreamCostModel fixedMin = PlacementSolver.StreamCost(inv, Measured, new DebugOptions { PrefillStreamMinTokens = 100 }, 20);
        Assert.False(fixedMin.Streams(99, 0));
        Assert.True(fixedMin.Streams(100, 0));
        StreamCostModel forced = PlacementSolver.StreamCost(inv, Measured, new DebugOptions { PrefillStream = PrefillStreamMode.On }, 20);
        Assert.True(forced.Streams(2, 0));
        Assert.False(forced.Streams(1, 0));
    }

    /// <summary>--experts cpu keeps the decode experts on the CPU and gives prefill the VRAM that is left as slots,
    /// like the automatic Cpu choice; --prefill-miss cpu turns them off.</summary>
    [Fact]
    public void ForcedCpuExpertsGetPrefillSlots()
    {
        ModelInventory inv = Moe30B();
        PlacementPlan cpu = PlacementSolver.Solve(inv, Machine(4, 32, Measured), Ctx4K with { Debug = Ctx4K.Debug with { ExpertMode = ExpertMode.Cpu } });
        Assert.Equal(ExpertMode.Cpu, cpu.ExpertMode);
        Assert.Equal(0, cpu.ExpertSlots);
        Assert.True(cpu.PrefillExpertSlots >= PlacementSolver.MinSlots(inv.Config), $"{cpu.PrefillExpertSlots}");
        Assert.Equal((ulong)cpu.PrefillExpertSlots * cpu.ExpertSlotBytes, cpu.ExpertVramBytes);
        Assert.True(cpu.TotalBytes <= cpu.AvailableBytes);
        Assert.Contains("prefill:", cpu.ExpertModeText);
        PlacementPlan none = PlacementSolver.Solve(inv, Machine(4, 32, Measured),
            Ctx4K with { Debug = new DebugOptions { ExpertMode = ExpertMode.Cpu, PrefillMissPolicy = ExpertMissPolicy.Cpu } });
        Assert.Equal(0, none.PrefillExpertSlots);
        Assert.Equal(0UL, none.ExpertVramBytes);
    }

    /// <summary>The quantized activations of the expert GEMMs are reserved only where such a GEMM runs: not with every
    /// expert on the CPU, which leaves their VRAM to the layers, but with prefill-only slots, a cache or resident experts.</summary>
    [Fact]
    public void ScratchHoldsExpertActivationsOnlyWhereExpertsRunOnTheGpu()
    {
        ModelInventory inv = Moe30B();
        ulong Scratch(bool gpuExperts) => PlacementSolver.ScratchBytes(inv.Config, Ctx4K.MaxBatch, Ctx4K.ContextSize, gpuExperts);
        Assert.Equal(GpuKernels.QuantizedActivationBytes(Ctx4K.MaxBatch, GpuBackend.GemmInputWidth(inv.Config)) -
            GpuKernels.QuantizedActivationBytes(Ctx4K.MaxBatch, GpuBackend.GemmInputWidth(inv.Config, gpuExperts: false)),
            Scratch(true) - Scratch(false));
        Assert.True(Scratch(true) > Scratch(false));
        PlanOptions Off(int? layers) => Ctx4K with
        {
            Debug = new DebugOptions
            {
                ExpertMode = ExpertMode.Cpu, PrefillMissPolicy = ExpertMissPolicy.Cpu, GpuLayers = layers, SuperBatchTokens = 0,
            },
        };
        PlanOptions noSuperBatch = Ctx4K with { Debug = Ctx4K.Debug with { SuperBatchTokens = 0 } };
        foreach ((double vram, PlanOptions o, bool gpuExperts) in new[]
        {
            (1.0, noSuperBatch, false), (4.0, Off(null), false), (16.0, noSuperBatch, true), (48.0, noSuperBatch, true),
            (4.0, noSuperBatch with { Debug = noSuperBatch.Debug with { ExpertMode = ExpertMode.Cpu } }, true),
        })
        {
            PlacementPlan p = PlacementSolver.Solve(inv, Machine(vram, 32, Measured), o);
            Assert.True(p.GpuLayers > 0);
            Assert.Equal(gpuExperts, p.ExpertsOnGpu);
            Assert.Equal(Scratch(gpuExperts), p.ScratchBytes);
            Assert.True(p.TotalBytes <= p.AvailableBytes);
        }
        // A forced layer count that fits only without the expert scratch.
        PlacementPlan all = PlacementSolver.Solve(inv, Machine(4, 32, Measured), Off(48));
        HardwareInfo tight = Machine(4, 32, Measured) with { VramLimit = all.TotalBytes };
        Assert.Equal(all.TotalBytes, tight.UsableVram);
        Assert.Equal(48, PlacementSolver.Solve(inv, tight, Off(48)).GpuLayers);
        Assert.Equal(48, PlacementSolver.Solve(inv, tight, Off(null)).GpuLayers);
        Assert.Throws<OutOfVideoMemoryException>(() => PlacementSolver.Solve(inv,
            tight with { VramLimit = all.TotalBytes - 4096 }, Off(48)));
    }

    [Fact]
    public void SolverPicksResidentCacheOrCpuExperts()
    {
        // 48 layers x 128 experts x 3 MiB = 18 GiB of experts.
        ModelInventory inv = Inventory(48, moe: true, attn: 10 << 20);
        PlacementPlan big = PlacementSolver.Solve(inv, Machine(40, 16), Ctx4K);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.Equal(0UL, big.PcieBytesPerToken);

        PlacementPlan card16 = PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K);
        Assert.Equal(48, card16.GpuLayers);
        Assert.Equal(ExpertMode.Cache, card16.ExpertMode);
        Assert.True(card16.ExpertSlots > 3000 && card16.ExpertSlots < 48 * 128);
        Assert.True(card16.TotalBytes <= card16.AvailableBytes);
        Assert.True(card16.RamReadPerToken > 0); // misses computed on the CPU by default
        Assert.True(PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with { Debug = Ctx4K.Debug with { DecodeMissPolicy = ExpertMissPolicy.Upload } })
            .PcieBytesPerToken > 0);

        // 100 slots: two per layer (a quarter of a token's experts hit at best). With the background uploads' copies
        // on the copy queue they cost the decode nothing and the hits are pure gain: the cache stays (measured 7.7%
        // over the CPU experts with 64 slots on Qwen3-30B-A3B).
        Assert.Equal(ExpertMode.Cache, PlacementSolver.Solve(inv, Machine(15.2, 16),
            Ctx4K with { Debug = Ctx4K.Debug with { MaxExpertSlots = 100 } }).ExpertMode);
        // In line (decode-copies=inline) and without admission (decode-admit=off) every CPU-path layer's upload stalls
        // the decode: the CPU experts are estimated faster, so the solver drops the cache unless it is forced.
        PlanOptions inline = Ctx4K with { Debug = Ctx4K.Debug with { DecodeCopyQueue = false, DecodeAdmitHalfLife = 0 } };
        PlacementPlan capped = PlacementSolver.Solve(inv, Machine(15.2, 16), inline with { Debug = inline.Debug with { MaxExpertSlots = 100 } });
        Assert.Equal(ExpertMode.Cpu, capped.ExpertMode);
        // Prefill keeps the slots (its misses are uploaded for the grouped GEMM); decode uses none.
        Assert.Equal(0, capped.ExpertSlots);
        Assert.Equal(100, capped.PrefillExpertSlots);
        Assert.Equal(100 * capped.ExpertSlotBytes, capped.ExpertVramBytes);
        Assert.Contains("prefill: 100 VRAM slots", capped.ToString());
        Assert.True(capped.TotalBytes <= capped.AvailableBytes);
        PlacementPlan cpuPrefill = PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with
        {
            Debug = new DebugOptions { MaxExpertSlots = 100, PrefillMissPolicy = ExpertMissPolicy.Cpu, DecodeCopyQueue = false, DecodeAdmitHalfLife = 0 },
        });
        Assert.Equal(0, cpuPrefill.PrefillExpertSlots);
        Assert.Equal(0UL, cpuPrefill.ExpertVramBytes);
        Assert.Equal(100, PlacementSolver.Solve(inv, Machine(15.2, 16),
            Ctx4K with { Debug = Ctx4K.Debug with { MaxExpertSlots = 100, ExpertMode = ExpertMode.Cache } }).ExpertSlots);
        Assert.True(capped.EstimatedTokensPerSecond < card16.EstimatedTokensPerSecond);

        // Room for the non-expert weights only: experts go to the CPU.
        PlacementPlan tiny = PlacementSolver.Solve(inv, Machine(1.76, 16), Ctx4K);
        Assert.Equal(ExpertMode.Cpu, tiny.ExpertMode);
        Assert.True(tiny.GpuLayers > 0);
        Assert.Throws<OutOfVideoMemoryException>(() =>
            PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with { Debug = Ctx4K.Debug with { ExpertMode = ExpertMode.Resident } }));
        Assert.Equal(ExpertMode.Cpu, PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with { Debug = Ctx4K.Debug with { ExpertMode = ExpertMode.Cpu } }).ExpertMode);
    }

    /// <summary>The MTP draft head goes on the GPU next to a trunk that is all there and pays its VRAM (weights,
    /// resident experts, KV, buffers) out of the expert cache; when VRAM is tight it stays on the CPU, with a note.
    /// Without speculation nothing is reserved.</summary>
    [SkippableTheory]
    [InlineData("qwen4-35b")]
    [InlineData("qwen35-0.8b")]
    [Trait("Category", "Model")]
    public void MtpDraftHeadIsPlannedInVram(string model)
    {
        string path = model == "qwen4-35b" ? TestModels.Qwen4_35B_A3B : TestModels.Qwen35_08B;
        TestModels.Require(path);
        using var f = Gguf.GgufFile.Open(path);
        ModelInventory inv = ModelInventory.FromGguf(f);
        Assert.True(inv.MtpGpuSupported);
        PlacementPlan off = PlacementSolver.Solve(inv, Machine(14, 20, Measured), Ctx4K);
        PlacementPlan on = PlacementSolver.Solve(inv, Machine(14, 20, Measured), Ctx4K with { Mtp = true });
        Assert.False(off.MtpOnGpu);
        Assert.Null(off.MtpNote);
        Assert.True(on.MtpOnGpu, on.Describe());
        Assert.Equal(inv.MtpBytes(on.GpuLayers, 4096, 1, Ctx4K.MaxBatch), on.MtpBytes);
        Assert.True(on.TotalBytes <= on.AvailableBytes, on.Describe());
        if (inv.Config.IsMoe)
        {
            // 256 resident Q4_0 experts of the MTP layer (1.7 MiB each) at least.
            Assert.True(on.MtpBytes > inv.MtpExpertBytes && inv.MtpExpertBytes > 400UL << 20, on.Describe());
            Assert.True(on.ExpertSlots < off.ExpertSlots, on.Describe());
            Assert.Equal(off.ExpertMode, on.ExpertMode);
        }
        // A trunk that is not all on the GPU keeps the draft head on the CPU.
        PlacementPlan partial = PlacementSolver.Solve(inv, Machine(14, 20, Measured), Ctx4K with { Mtp = true, Debug = Ctx4K.Debug with { GpuLayers = inv.Config.LayerCount - 1 } });
        Assert.False(partial.MtpOnGpu);
        Assert.NotNull(partial.MtpNote);
        // A card whose expert cache would shrink too much keeps the draft head on the CPU too.
        if (inv.Config.IsMoe)
        {
            PlacementPlan tight = PlacementSolver.Solve(inv, Machine(5, 20, Measured), Ctx4K with { Mtp = true });
            Assert.False(tight.MtpOnGpu, tight.Describe());
            Assert.NotNull(tight.MtpNote);
        }
    }

    /// <summary>The rule of <c>--speculative auto</c>: beside a trunk that is wholly on the GPU the draft head is on the GPU or
    /// left out, and the plan is then the one of <c>--speculative off</c>; a trunk with CPU layers, <c>on</c> and
    /// <c>mtp-device=cpu</c> keep the CPU head.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void AutoLeavesOutADraftHeadThatDoesNotFitOnTheGpu()
    {
        TestModels.Require(TestModels.Qwen4_35B_A3B);
        using var f = Gguf.GgufFile.Open(TestModels.Qwen4_35B_A3B);
        PlacementPlan Plan(SpeculativeMode mode, double vram, DebugOptions? debug = null, int context = 4096, double ram = 20) =>
            Engine.Plan(f, Machine(vram, ram, Measured), new EngineOptions
            {
                Context = context, Speculative = new SpeculativeOptions { Mode = mode }, Debug = debug ?? new DebugOptions(),
            }).Plan;
        Assert.True(Plan(SpeculativeMode.Auto, 14) is { MtpOnGpu: true, NoMtp: false, MtpNote: null, Speculation: not null });

        // A 16 GB card keeps it at 262144 tokens, and the prompts their super-batches.
        PlacementPlan kept = Plan(SpeculativeMode.Auto, 14, context: 262144, ram: 24), plain = Plan(SpeculativeMode.Off, 14, context: 262144, ram: 24);
        Assert.True(kept.MtpOnGpu, kept.Describe());
        Assert.True(plain.SuperBatchTokens > 0 && kept.SuperBatchTokens > 0, kept.Describe());

        PlacementPlan none = Plan(SpeculativeMode.Auto, 12, context: 262144), off = Plan(SpeculativeMode.Off, 12, context: 262144),
            on = Plan(SpeculativeMode.On, 12, context: 262144);
        Assert.Equal(none.LayerCount, none.GpuLayers);
        Assert.True(none is { NoMtp: true, MtpOnGpu: false, Speculation: null }, none.Describe());
        Assert.Contains("would turn the experts", none.MtpNote);
        Assert.Contains("would cost the expert cache", Plan(SpeculativeMode.Auto, 14, context: 262144, ram: 12).MtpNote);
        Assert.Contains("MTP draft head: none, speculative decoding is off", none.Describe());
        Assert.DoesNotContain("With speculative decoding", none.Describe());
        Assert.Equal(off.ExpertSlots, none.ExpertSlots);
        Assert.Equal(off.TotalBytes, none.TotalBytes);
        Assert.Equal(off.PrefixEntryBytes, none.PrefixEntryBytes);
        Assert.Equal(off.PrefixCacheBytes, none.PrefixCacheBytes);
        Assert.Equal(off.EstimatedColdPrefillTokensPerSecond, none.EstimatedColdPrefillTokensPerSecond);
        Assert.True(on is { NoMtp: false, MtpOnGpu: false, MtpNote: not null, Speculation: not null }, on.Describe());
        Assert.True(on.EstimatedColdPrefillTokensPerSecond < none.EstimatedColdPrefillTokensPerSecond);
        Assert.Contains("MTP draft head: on CPU", on.Describe());

        PlacementPlan forced = Plan(SpeculativeMode.Auto, 14, new DebugOptions { GpuMtp = false });
        Assert.True(forced is { NoMtp: false, MtpOnGpu: false, Speculation: not null }, forced.Describe());
        PlacementPlan partial = Plan(SpeculativeMode.Auto, 14, new DebugOptions { GpuLayers = none.LayerCount - 1 });
        Assert.True(partial is { NoMtp: false, MtpOnGpu: false, MtpNote: not null, Speculation: not null }, partial.Describe());
        PlacementPlan cpu = Engine.Plan(f, Machine(0, 20, Measured), new EngineOptions { Context = 4096, Device = ComputeDevice.Cpu }).Plan;
        Assert.True(cpu is { NoMtp: false, Speculation: not null }, cpu.Describe());
    }

    /// <summary>With <c>--speculative auto</c> the draft head joins the plan of <c>--speculative off</c>: the context and the
    /// prefill batch are the same whether it gets in or not, and without it the whole plan is. Only a longer context, which
    /// the plans with the head can reach, is taken instead. Beside a trunk with CPU layers it is planned with the rest.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void TheDraftHeadDoesNotMoveTheContextOrTheBatch()
    {
        TestModels.Require(TestModels.Qwen4_35B_A3B);
        using var f = Gguf.GgufFile.Open(TestModels.Qwen4_35B_A3B);
        int heads = 0, none = 0, longer = 0;
        foreach (double vram in (double[])[8, 10, 12, 14.1, 16])
        {
            foreach (double ram in (double[])[16, 24])
            {
                foreach (ContextSize context in (ContextSize[])[ContextSize.Auto, ContextSize.Agents])
                {
                    PlacementPlan Plan(SpeculativeMode mode) => Engine.Plan(f, Machine(vram, ram, Measured), new EngineOptions
                    {
                        Context = context, Speculative = new SpeculativeOptions { Mode = mode },
                    }).Plan;
                    PlacementPlan off = Plan(SpeculativeMode.Off), auto = Plan(SpeculativeMode.Auto);
                    if (off.GpuLayers < off.LayerCount || !off.HeadOnGpu)
                    {
                        continue;
                    }
                    string at = $"{vram} GiB, {ram} GiB of RAM, {context}:\n{off.Describe()}\n{auto.Describe()}";
                    Assert.True(auto.ContextSize >= off.ContextSize, at);
                    if (auto.ContextSize > off.ContextSize)
                    {
                        longer++;
                        Assert.True(auto.GpuLayers == auto.LayerCount && auto.HeadOnGpu, at);
                        Assert.True(!context.IsAgents || auto.ContextSize <= ContextSize.AgentTarget || auto.ReadSeconds <= ContextSize.AgentReadSeconds, at);
                        continue;
                    }
                    Assert.True((off.ContextSize, off.MaxBatch, off.GpuLayers, off.HeadOnGpu, off.ExpertMode) ==
                                (auto.ContextSize, auto.MaxBatch, auto.GpuLayers, auto.HeadOnGpu, auto.ExpertMode), at);
                    Assert.True(auto.MtpOnGpu != auto.NoMtp, at);
                    if (auto.MtpOnGpu)
                    {
                        heads++;
                        Assert.True(auto.ExpertSlots < off.ExpertSlots, at);
                        continue;
                    }
                    none++;
                    Assert.True((off.ExpertSlots, off.SuperBatchTokens, off.TotalBytes, off.PrefixCacheBytes, off.EstimatedTokensPerSecond, off.ReadSeconds) ==
                                (auto.ExpertSlots, auto.SuperBatchTokens, auto.TotalBytes, auto.PrefixCacheBytes, auto.EstimatedTokensPerSecond, auto.ReadSeconds), at);
                }
            }
        }
        Assert.True(heads > 0 && none > 0 && longer > 0, $"{heads} plans with the head, {none} without, {longer} with a longer context");
    }

    /// <summary><c>--speculative auto</c> never has a shorter context than the search without the draft head or the one with it in
    /// the plan. The second reaches further where the plan at 4096 tokens, which the rules measure against, is slower with the
    /// head.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void TheDraftHeadNeverShortensTheContext()
    {
        TestModels.Require(TestModels.Qwen4_35B_A3B);
        using var f = Gguf.GgufFile.Open(TestModels.Qwen4_35B_A3B);
        ModelInventory inv = ModelInventory.FromGguf(f);
        (int Auto, int Off) Check(double vram, double ram, bool agents)
        {
            HardwareInfo hw = Machine(vram, ram, Measured);
            PlacementPlan Plan(SpeculativeMode mode) => Engine.Plan(f, hw, new EngineOptions
            {
                Context = agents ? ContextSize.Agents : ContextSize.Auto, Speculative = new SpeculativeOptions { Mode = mode },
            }).Plan;
            PlacementPlan auto = Plan(SpeculativeMode.Auto), off = Plan(SpeculativeMode.Off);
            var with = new PlanOptions { Mtp = true, MtpOnGpuOnly = true, Speculation = SpeculativeMode.Auto, AgentsGoal = agents };
            int planned = agents
                ? PlacementSolver.ChooseAgentContext(inv, _ => hw, with, ContextSize.AgentCeiling, ContextSize.AgentCeiling, ContextSize.AgentReadSeconds, autoBatch: true).ContextSize
                : PlacementSolver.ChooseContextAndBatch(inv, _ => hw, with, ContextSize.AutoCeiling).Context;
            Assert.True(auto.ContextSize >= off.ContextSize && auto.ContextSize >= planned,
                $"{vram} GiB, {ram} GiB of RAM, agents {agents}: {auto.ContextSize} against {off.ContextSize} (off) and {planned} (with the head)");
            return (auto.ContextSize, off.ContextSize);
        }
        foreach (double vram in (double[])[6, 7, 8, 10, 12, 14.1, 16])
        {
            foreach (double ram in (double[])[16, 24])
            {
                Check(vram, ram, agents: false);
                Check(vram, ram, agents: true);
            }
        }
        (int longer, int without) = Check(12, 16, agents: true);
        Assert.True(longer > 200_000 && without == 131072, $"{longer} against {without}");
        (longer, without) = Check(8, 16, agents: false);
        Assert.True(longer == 65536 && without == 32768, $"{longer} against {without}");
    }

    /// <summary>A context past the agents' own goal that the plan without the draft head reads in time, but the one with it does
    /// not, is planned without it.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void ADraftHeadThatMakesAContextReadTooLongIsLeftOut()
    {
        TestModels.Require(TestModels.Qwen4_35B_A3B);
        using var f = Gguf.GgufFile.Open(TestModels.Qwen4_35B_A3B);
        ModelInventory inv = ModelInventory.FromGguf(f);
        HardwareInfo hw = Machine(14, 24, Measured);
        var off = new PlanOptions { ContextSize = 262144, MaxBatch = 1024 };
        PlanOptions o = off with { Mtp = true, MtpOnGpuOnly = true, Speculation = SpeculativeMode.Auto };
        PlacementPlan Plan(PlanOptions at, double? seconds) =>
            PlacementSolver.Solve(inv, hw, PlacementSolver.WithDraftHead(inv, hw, at, o, seconds)!);
        PlacementPlan kept = Plan(off, null), plain = PlacementSolver.Solve(inv, hw, off);
        Assert.True(kept.MtpOnGpu, kept.Describe());
        double read = PlacementSolver.Solve(inv, hw, PlacementSolver.WithDraftHead(inv, hw, off, o, null)! with { KvFirst = false }).ReadSeconds;
        Assert.True(Plan(off, read + 1).MtpOnGpu);
        PlacementPlan none = Plan(off, read - 1);
        Assert.True(none is { NoMtp: true, MtpOnGpu: false, Speculation: null }, none.Describe());
        Assert.Contains("min to read from nothing", none.MtpNote);
        Assert.Equal(plain.ExpertSlots, none.ExpertSlots);
        Assert.Equal(plain.TotalBytes, none.TotalBytes);
        // The limit is for contexts past 64K; a trunk with CPU layers is not this rule's.
        Assert.True(Plan(off with { ContextSize = ContextSize.AgentTarget }, 1).MtpOnGpu);
        Assert.Null(PlacementSolver.WithDraftHead(inv, hw, off with { Debug = new DebugOptions { GpuLayers = 20 } }, o, null));
    }

    /// <summary>An engine loaded without the draft head plans without it from then on, whatever its layers do.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void ALoadWithoutTheDraftHeadStaysWithoutIt()
    {
        TestModels.Require(TestModels.Qwen4_35B_A3B);
        using var f = Gguf.GgufFile.Open(TestModels.Qwen4_35B_A3B);
        var build = new ModelBuilder.Options { ContextSize = 4096, NoMtpNote = "no room at the load" };
        foreach (double vram in (double[])[6, 14])
        {
            PlacementPlan p = ModelBuilder.PlanOn(f, build, Machine(vram, 20, Measured), gpu: true).Plan;
            Assert.True(p is { NoMtp: true, MtpOnGpu: false, Speculation: null, MtpNote: "no room at the load" }, p.Describe());
        }
        PlacementPlan half = ModelBuilder.PlanOn(f, build with { Debug = new DebugOptions { GpuLayers = 20 } }, Machine(14, 20, Measured), gpu: true).Plan;
        Assert.Equal(20, half.GpuLayers);
        Assert.True(half is { NoMtp: true, Speculation: null }, half.Describe());
        Assert.Null(ModelBuilder.PlanOn(f, build, Machine(14, 20, Measured), gpu: false).Plan.Speculation);
        // Without the note the same build drafts.
        Assert.True(ModelBuilder.PlanOn(f, build with { NoMtpNote = null }, Machine(14, 20, Measured), gpu: true).Plan.MtpOnGpu);
    }

    /// <summary>The speculative estimate stands beside the plain one and changes nothing else: a step costs the plain
    /// step times 1.5 plus the draft and decides 1 + acceptance tokens; auto never goes below plain decoding, on
    /// speculates every step.</summary>
    [Fact]
    public void SpeculativeEstimateStandsBesideThePlainOne()
    {
        Assert.Equal(1.65 / (1.5 / 40 + 1.4e-3), PlacementSolver.SpeculativeTokensPerSecond(40, 0.65, 1.4e-3, adaptive: false), 9);
        // At 20% acceptance speculation loses: on reports it, auto decodes plainly.
        Assert.True(PlacementSolver.SpeculativeTokensPerSecond(40, 0.2, 1.4e-3, adaptive: false) < 40);
        Assert.Equal(40, PlacementSolver.SpeculativeTokensPerSecond(40, 0.2, 1.4e-3, adaptive: true));

        ModelInventory inv = Inventory(36, moe: false);
        PlacementPlan plain = PlacementSolver.Solve(inv, Machine(16, 16, Measured), Ctx4K);
        PlacementPlan auto = PlacementSolver.Solve(inv, Machine(16, 16, Measured), Ctx4K with { Speculation = SpeculativeMode.Auto });
        PlacementPlan on = PlacementSolver.Solve(inv, Machine(16, 16, Measured), Ctx4K with { Speculation = SpeculativeMode.On });
        Assert.Null(plain.Speculation);
        Assert.Null(PlacementSolver.Solve(inv, Machine(16, 16, Measured), Ctx4K with { Speculation = SpeculativeMode.Off }).Speculation);
        Assert.Equal(plain.EstimatedTokensPerSecond, auto.EstimatedTokensPerSecond);
        Assert.Equal(plain.GpuLayers, auto.GpuLayers);
        SpeculationEstimate a = auto.Speculation!, o = on.Speculation!;
        Assert.True(a.Adaptive);
        Assert.False(o.Adaptive);
        // No MTP bytes in this plan: the draft head is costed on the CPU.
        Assert.Equal(PlacementSolver.CpuDraftSeconds, a.DraftSeconds);
        Assert.Equal(PlacementSolver.SpeculativeTokensPerSecond(plain.EstimatedTokensPerSecond, PlacementSolver.SpeculativeAcceptance,
            PlacementSolver.CpuDraftSeconds, adaptive: true), a.TokensPerSecond, 9);
        Assert.True(a.LowTokensPerSecond <= a.TokensPerSecond && a.TokensPerSecond <= a.HighTokensPerSecond);
        Assert.True(a.LowTokensPerSecond >= plain.EstimatedTokensPerSecond);
        Assert.True(o.LowTokensPerSecond <= a.LowTokensPerSecond);
        Assert.Contains("With speculative decoding", auto.Describe());
        Assert.DoesNotContain("With speculative decoding", plain.Describe());
    }

    /// <summary>The engine's plan carries the speculative estimate where the build speculates by default (Qwen3.5 with
    /// its MTP layer, on the GPU) and not with <c>--speculative off</c>, and the context it picks is the plain
    /// estimate's.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void EnginePlanEstimatesSpeculationWhereTheBuildSpeculates()
    {
        TestModels.Require(TestModels.Qwen35_08B);
        using var f = Gguf.GgufFile.Open(TestModels.Qwen35_08B);
        Skip.If(ModelArchitectures.ReadConfig(f).NextnLayers == 0, "this Qwen3.5-0.8B conversion has no MTP layer");
        HardwareInfo hw = Machine(14, 20, Measured);
        PlacementPlan auto = Engine.Plan(f, hw).Plan;
        PlacementPlan off = Engine.Plan(f, hw, new EngineOptions { Speculative = new SpeculativeOptions { Mode = SpeculativeMode.Off } }).Plan;
        Assert.NotNull(auto.Speculation);
        Assert.True(auto.Speculation!.Adaptive);
        Assert.True(auto.MtpOnGpu, auto.Describe());
        Assert.Equal(PlacementSolver.GpuDraftSeconds, auto.Speculation.DraftSeconds);
        Assert.Null(off.Speculation);
        Assert.Equal(off.ContextSize, auto.ContextSize);
        // Deeper drafts are not modelled.
        Assert.Null(Engine.Plan(f, hw, new EngineOptions { Speculative = new SpeculativeOptions { Depth = 2 } }).Plan.Speculation);
        // Qwen3.5 does not speculate on the CPU by default.
        Assert.Null(Engine.Plan(f, hw, new EngineOptions { Device = ComputeDevice.Cpu }).Plan.Speculation);
    }

    /// <summary>Qwen3.5-35B-A3B Q4_K_M has Q5_K down experts: the GPU expert kernels cover them, so a 16 GB card gets
    /// a VRAM expert cache (it got none, the experts ran on the CPU). Experts without GPU kernels stay on the CPU,
    /// and forcing them into VRAM is an error rather than a silent CPU plan.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void Qwen35MoeGetsAVramExpertCache()
    {
        TestModels.Require(TestModels.Qwen35_35B_A3B);
        using var f = Gguf.GgufFile.Open(TestModels.Qwen35_35B_A3B);
        ModelInventory inv = ModelInventory.FromGguf(f);
        Assert.All(inv.ExpertGpuSupported, Assert.True);
        PlacementPlan p = PlacementSolver.Solve(inv, Machine(14, 20, Measured), Ctx4K);
        Assert.Equal(inv.Config.LayerCount, p.GpuLayers);
        Assert.Equal(ExpertMode.Cache, p.ExpertMode);
        Assert.True(p.ExpertVramBytes > 8UL << 30, p.ToString());
        // 18 GiB of experts do not fit comfortably in 20 GiB of free RAM, but with 11 GiB of them cached in VRAM the
        // host only serves the misses: the mmap (warm across runs in the page cache), not a cold arena. With the
        // experts on the CPU every expert is read from the host: the arena.
        Assert.Equal(ExpertSource.Mmap, p.ExpertSource);
        Assert.Equal(ExpertSource.Arena,
            PlacementSolver.Solve(inv, Machine(14, 20, Measured), Ctx4K with { Debug = Ctx4K.Debug with { ExpertMode = ExpertMode.Cpu } }).ExpertSource);

        ModelInventory unsupported = Inventory(48, moe: true, attn: 10 << 20);
        unsupported = new ModelInventory
        {
            Config = unsupported.Config,
            AttentionBytes = unsupported.AttentionBytes,
            FfnBytes = unsupported.FfnBytes,
            MoeSharedBytes = unsupported.MoeSharedBytes,
            ExpertBytes = unsupported.ExpertBytes,
            ExpertSlotBytes = unsupported.ExpertSlotBytes,
            ExpertGpuSupported = new bool[48],
            HeadTensorBytes = unsupported.HeadTensorBytes,
            HeadRows = unsupported.HeadRows,
            EmbeddingBytes = unsupported.EmbeddingBytes,
            FileBytes = unsupported.FileBytes,
        };
        Assert.Equal(ExpertMode.Cpu, PlacementSolver.Solve(unsupported, Machine(15.2, 16), Ctx4K).ExpertMode);
        Assert.Throws<NotSupportedException>(() =>
            PlacementSolver.Solve(unsupported, Machine(15.2, 16), Ctx4K with { Debug = Ctx4K.Debug with { ExpertMode = ExpertMode.Cache } }));
    }

    [Fact]
    public void PlannerUsesCalibratedInputs()
    {
        ModelInventory inv = Moe30B();
        PlacementPlan fitted = PlacementSolver.Solve(inv, Machine(15.2), Ctx4K);
        PlacementPlan calibrated = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured), Ctx4K);
        Assert.False(fitted.CostModel.Calibrated);
        Assert.True(calibrated.CostModel.Calibrated);
        Assert.Contains("calibrated", calibrated.Describe());
        Assert.Contains("uncalibrated", fitted.Describe());
        Assert.Equal(fitted.ExpertSlots, calibrated.ExpertSlots); // placement is about memory, not speed
        Assert.NotEqual(fitted.EstimatedTokensPerSecond, calibrated.EstimatedTokensPerSecond);
        // Faster hardware, faster estimate.
        PlacementPlan fast = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured with { VramBandwidth = 800e9 }), Ctx4K);
        Assert.True(fast.EstimatedTokensPerSecond > calibrated.EstimatedTokensPerSecond);
        PlacementPlan slowSync = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured with { SyncSeconds = 1e-3 }), Ctx4K);
        Assert.True(slowSync.EstimatedTokensPerSecond < calibrated.EstimatedTokensPerSecond);
    }

    [Fact]
    public void AutoPicksTheCpuOverASlowCalibratedGpuForDenseModels()
    {
        ModelInventory inv = Dense8B();
        // Measured RX 6800-like rates: the GPU wins.
        PlacementPlan fast = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured), Ctx4K);
        Assert.Equal(36, fast.GpuLayers);
        Assert.True(fast.GpuBeatsCpu);
        Assert.True(fast.AutoUsesGpu);
        Assert.EndsWith("-> GPU", fast.Describe().Split('\n').First(l => l.StartsWith("Estimated decode")).TrimEnd());

        // A software rasterizer or small integrated GPU as measured (WARP: 3 GB/s matvec, slow uploads and
        // round trips) against a 25 GB/s CPU: the CPU wins, and Auto takes it for a dense model too.
        CostModel slowGpu = Measured with
        {
            VramBandwidth = 3e9,
            CpuBandwidth = 25e9,
            UploadBandwidth = 0.05e9,
            CopyBandwidth = 0.05e9,
            SyncSeconds = 2e-3,
            DispatchSeconds = 200e-6,
            GpuGemmFlops = 10e9,
        };
        PlacementPlan slow = PlacementSolver.Solve(inv, Machine(15.2, 32, slowGpu), Ctx4K);
        Assert.True(slow.GpuLayers > 0);
        Assert.False(slow.GpuBeatsCpu);
        Assert.False(slow.AutoUsesGpu);
        Assert.Contains("-> CPU", slow.Describe());

        // A GPU that decodes slower but prefills faster than the CPU (an integrated GPU on the same RAM) stays.
        PlacementPlan igpu = PlacementSolver.Solve(inv, Machine(15.2, 32, slowGpu with { GpuGemmFlops = 2e12 }), Ctx4K);
        Assert.False(igpu.GpuBeatsCpu);
        Assert.True(igpu.AutoUsesGpu);

        // A near tie in decode does not move it either: the CPU must win by DenseCpuMargin.
        PlacementPlan tie = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured with { VramBandwidth = 30e9, CpuBandwidth = 30e9 }), Ctx4K);
        Assert.True(tie.EstimatedCpuTokensPerSecond < PlacementPlan.DenseCpuMargin * tie.EstimatedTokensPerSecond);
        Assert.True(tie.AutoUsesGpu);

        // The same comparison on the uncalibrated defaults keeps a dense model on the GPU: the defaults are the
        // RX 6800's and say nothing about this GPU.
        PlacementPlan uncalibrated = PlacementSolver.Solve(inv, Machine(15.2, 32, slowGpu with { Calibrated = false }), Ctx4K);
        Assert.False(uncalibrated.GpuBeatsCpu);
        Assert.True(uncalibrated.AutoUsesGpu);
        // A MoE model is compared either way.
        PlacementPlan moe = PlacementSolver.Solve(Moe30B(), Machine(15.2, 32, slowGpu with { Calibrated = false }), Ctx4K);
        Assert.Equal(moe.GpuBeatsCpu, moe.AutoUsesGpu);
    }

    [Fact]
    public void PlannerCountsMissBytesOnce()
    {
        ModelInventory inv = Moe30B();
        ModelConfig c = inv.Config;
        foreach (double gib in new[] { 15.2, 8.0, 5.0 })
        {
            PlacementPlan p = PlacementSolver.Solve(inv, Machine(gib, 32, Measured), Ctx4K);
            Assert.Equal(ExpertMode.Cache, p.ExpertMode);
            ulong experts = 0, dense = inv.HeadTensorBytes;
            for (int i = 0; i < c.LayerCount; i++)
            {
                experts += (ulong)c.ExpertUsedCount * inv.ExpertBytes[i];
                dense += inv.AttentionBytes[i] + inv.MoeSharedBytes[i] +
                         (ulong)PlacementSolver.DecodeAttentionBytes(c, i, Ctx4K.DecodeKeys, i < p.GpuLayers);
            }
            // Every routed expert byte is read once: from VRAM (hit) or by the CPU (miss); K and V with the context
            // half full.
            double total = p.VramReadPerToken + (double)p.RamReadPerToken;
            Assert.InRange(total, dense + experts - 1024.0 * c.LayerCount, dense + experts + 1024.0 * c.LayerCount);
            // Cpu miss policy: one background upload per layer that missed.
            Assert.True(p.PcieBytesPerToken <= (ulong)c.LayerCount * inv.ExpertBytes[0]);
        }
    }

    /// <summary>Prefill's CPU experts take their own calibrated rate where there is one, the matmul's otherwise, and
    /// the first touch of their pages costs the first group after a load only.</summary>
    [Fact]
    public void CpuExpertsPrefillAtTheirOwnRate()
    {
        ModelInventory inv = Moe30B();
        PlanOptions o = Ctx4K with
        {
            Debug = Ctx4K.Debug with { ExpertMode = ExpertMode.Cpu, PrefillMissPolicy = ExpertMissPolicy.Cpu },
        };
        double Cpu(double flops, bool cold, double touch = 0, ExpertSource source = ExpertSource.Mmap)
        {
            HardwareInfo hw = Machine(15.2, 32, Measured with { CpuExpertFlops = flops });
            return PlacementSolver.PrefillOf(inv, PlacementSolver.Solve(inv, hw, o) with { ExpertSource = source }, o,
                PrefillConstants.Fitted with { ColdTouchSecondsPerByte = touch }).Terms(512, 0, cold).Cpu;
        }
        double share = PrefillConstants.Fitted.CpuExpertShare, same = Measured.CpuPrefillFlops / share;
        Assert.Equal(Cpu(0, false), Cpu(same, false), 9);
        Assert.True(Cpu(same / 2, false) > 1.3 * Cpu(same, false));
        Assert.Equal(Cpu(same, false), Cpu(same, true), 9);
        Assert.Equal(Cpu(same, false, 50e-12), Cpu(same, false), 9);
        Assert.True(Cpu(same, true, 50e-12) > Cpu(same, false, 50e-12));
        // The touch is the mapped file's: it needs no calibrated expert rate, and the arena's reads do not pay it.
        Assert.Equal(Cpu(same, true, 50e-12), Cpu(0, true, 50e-12), 9);
        Assert.Equal(Cpu(same, false), Cpu(same, true, 50e-12, ExpertSource.Arena), 9);
    }

    [Fact]
    public void HitRateDependsOnPartitionMode()
    {
        ModelConfig c = Moe30B().Config;
        // Per-layer partitions (fewer than two tokens' worth of slots): at most slots/layer of a token's k experts.
        double perLayer = PlacementSolver.EstimateHitRate(253, 48, c);
        Assert.InRange(perLayer, 0.25, 0.5);
        Assert.True(perLayer <= 253.0 / 48 / 8);
        // The same slots as one global LRU smaller than a token's working set (48 x 8) thrash.
        Assert.Equal(0, PlacementSolver.EstimateHitRate(253, 48, c, perLayerOption: false));
        // Fewer slots than layers: global LRU, nothing survives a token.
        Assert.Equal(0, PlacementSolver.EstimateHitRate(40, 48, c));
        // Big caches: global LRU, high hit rates.
        Assert.InRange(PlacementSolver.EstimateHitRate(4207, 48, c), 0.97, 1.0);
        Assert.InRange(PlacementSolver.EstimateHitRate(1624, 48, c), 0.7, 0.85); // measured: 72% at 1500 slots
        // Qwen3.5's routing is flatter: the same fraction of its experts hits less.
        Assert.True(ExpertHitCurve.Qwen35.HitRate(0.25) < ExpertHitCurve.Default.HitRate(0.25));
        Assert.True(PlacementSolver.EstimateHitRate(1624, 48, c) > PlacementSolver.EstimateHitRate(800, 48, c));
    }

    /// <summary>Misses cluster in layers: at 91% hits a third of the MoE layers take the CPU path (measured 34% on
    /// Qwen3.5-35B-A3B), not the 53% of independent misses.</summary>
    [Fact]
    public void LayerMissesCluster()
    {
        double p = ExpertHitCurve.Qwen35.LayerMissRate(0.914, 8);
        Assert.InRange(p, 0.3, 0.4);
        Assert.True(p < 1 - Math.Pow(0.914, 8));
        Assert.Equal(0, ExpertHitCurve.Default.LayerMissRate(1, 8));
    }

    /// <summary>Qwen4's n-gram rows (once per token) and its extra cost per CPU-path layer (once per layer that
    /// missed) add to the decode estimate; a family without them estimates as before.</summary>
    [Fact]
    public void FamilyHostCostsAddToTheDecodeEstimate()
    {
        ModelInventory inv = Moe30B();
        CostModel m = Machine(15.2, 32, Measured).Cost;
        PlacementSolver.DecodeEstimate Run(ModelInventory i, ExpertMode mode) =>
            PlacementSolver.Estimate(i, m, 48, true, mode, 2000, ExpertMissPolicy.Cpu, cacheHitRate: 0.9);
        double baseCache = Run(inv, ExpertMode.Cache).Seconds, baseCpu = Run(inv, ExpertMode.Cpu).Seconds;
        ModelInventory family = inv with { PleRowsPerToken = 16, CpuExpertLayerSeconds = 75e-6 };
        double layers = inv.HitCurve.LayerMissRate(0.9, inv.Config.ExpertUsedCount) * 48;
        Assert.Equal(baseCache + 16 * m.MappedRowSeconds + layers * 75e-6, Run(family, ExpertMode.Cache).Seconds, 9);
        Assert.Equal(baseCpu + 16 * m.MappedRowSeconds + 48 * 75e-6, Run(family, ExpertMode.Cpu).Seconds, 9);
    }

    /// <summary>A direct decode readback saves its calibrated time per Cache-mode layer, and nothing where decode does
    /// not read the routing back for CPU misses.</summary>
    [Fact]
    public void TheDirectReadbackSavesItsTimePerCacheLayer()
    {
        ModelInventory inv = Moe30B();
        CostModel copies = Machine(15.2, 32, Measured).Cost, direct = copies with { ReadbackSavedSeconds = 20e-6 };
        double Seconds(CostModel m, ExpertMode mode, ExpertMissPolicy miss) =>
            PlacementSolver.Estimate(inv, m, 48, true, mode, 2000, miss, cacheHitRate: 0.9).Seconds;
        Assert.Equal(48 * 20e-6, Seconds(copies, ExpertMode.Cache, ExpertMissPolicy.Cpu) -
            Seconds(direct, ExpertMode.Cache, ExpertMissPolicy.Cpu), 9);
        Assert.Equal(Seconds(copies, ExpertMode.Cache, ExpertMissPolicy.Upload),
            Seconds(direct, ExpertMode.Cache, ExpertMissPolicy.Upload), 9);
        Assert.Equal(Seconds(copies, ExpertMode.Cpu, ExpertMissPolicy.Cpu),
            Seconds(direct, ExpertMode.Cpu, ExpertMissPolicy.Cpu), 9);
    }

    /// <summary>Decode's background uploads cost their GPU copy in line with the decode kernels, per upload, and
    /// nothing on the copy queue; admission scales how many a CPU-path layer starts, and the plan takes both from its
    /// options.</summary>
    [Fact]
    public void BackgroundUploadsCostTheirCopyInLineOnly()
    {
        ModelInventory inv = Moe30B();
        CostModel m = Machine(15.2, 32, Measured).Cost;
        double Seconds(PlacementSolver.DecodeUploads uploads) => PlacementSolver.Estimate(inv, m, 48, true,
            ExpertMode.Cache, 2000, ExpertMissPolicy.Cpu, cacheHitRate: 0.9, uploads: uploads).Seconds;
        double none = Seconds(new(0, false));
        double copy = inv.HitCurve.LayerMissRate(0.9, inv.Config.ExpertUsedCount) * 48 * inv.ExpertBytes[0] /
                      m.CopyBandwidth;
        Assert.Equal(none + copy, Seconds(PlacementSolver.DecodeUploads.InLine), 6);
        Assert.Equal(none + 0.7 * copy, Seconds(new(0.7, false)), 6);
        Assert.Equal(none, Seconds(new(1, true)), 9);

        HardwareInfo hw = Machine(15.2, 32, Measured);
        PlanOptions admit = Ctx4K, inline = Ctx4K with { Debug = Ctx4K.Debug with { DecodeCopyQueue = false } };
        Assert.Equal(PlacementSolver.CopyQueueOf(hw, admit), PlacementSolver.DecodeUploadsOf(hw, admit).CopyQueue);
        Assert.False(PlacementSolver.DecodeUploadsOf(hw, inline).CopyQueue);
        Assert.Equal(PlacementSolver.AdmittedUploadsPerCpuLayer, PlacementSolver.DecodeUploadsOf(hw, admit).PerCpuLayer);
        Assert.Equal(1, PlacementSolver.DecodeUploadsOf(hw,
            Ctx4K with { Debug = Ctx4K.Debug with { DecodeAdmitHalfLife = 0 } }).PerCpuLayer);
    }

    [Fact]
    public void PlannerComparesSmallCacheWithCpuExperts()
    {
        ModelInventory inv = Moe30B();
        // A cache of 16..47 slots is a thrashing global LRU: computing the experts on the CPU is cheaper.
        PlacementPlan capped = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured), Ctx4K with { Debug = Ctx4K.Debug with { MaxExpertSlots = 40 } });
        Assert.Equal(ExpertMode.Cpu, capped.ExpertMode);
        Assert.Equal(0, capped.ExpertSlots);
        // Forcing the cache keeps it (and its worse estimate).
        PlacementPlan forced = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured),
            Ctx4K with { Debug = Ctx4K.Debug with { MaxExpertSlots = 40, ExpertMode = ExpertMode.Cache } });
        Assert.Equal(ExpertMode.Cache, forced.ExpertMode);
        Assert.True(forced.EstimatedTokensPerSecond < capped.EstimatedTokensPerSecond);
        // A useful cache stays.
        Assert.Equal(ExpertMode.Cache, PlacementSolver.Solve(inv, Machine(8, 32, Measured), Ctx4K).ExpertMode);
    }

    [Fact]
    public void ExpertSlotCapBelowMinimumIsAnError()
    {
        ModelInventory inv = Moe30B();
        for (int slots = 1; slots < PlacementSolver.MinSlots(inv.Config); slots += 7)
        {
            var e = Assert.Throws<ArgumentOutOfRangeException>(() =>
                PlacementSolver.Solve(inv, Machine(15.2), Ctx4K with { Debug = Ctx4K.Debug with { MaxExpertSlots = slots } }));
            Assert.Contains("expert-slots=", e.Message);
        }
        // With the experts on the CPU anyway the cap does not matter.
        Assert.Equal(ExpertMode.Cpu, PlacementSolver.Solve(inv, Machine(15.2),
            Ctx4K with { Debug = Ctx4K.Debug with { MaxExpertSlots = 4, ExpertMode = ExpertMode.Cpu } }).ExpertMode);
    }

    [Fact]
    public void PlannerReservesKvPerSessionAndHonoursHeadSupport()
    {
        ModelInventory inv = Inventory(28, moe: false);
        var hw = new HardwareInfo { Adapter = "test", GpuAvailable = true, VramBudget = 64UL << 30, RamAvailable = 16UL << 30 };
        PlacementPlan one = PlacementSolver.Solve(inv, hw, new PlanOptions { ContextSize = 4096 });
        PlacementPlan three = PlacementSolver.Solve(inv, hw, new PlanOptions { ContextSize = 4096, Sessions = 3 });
        Assert.Equal(3 * one.KvBytes, three.KvBytes);
        Assert.True(one.HeadOnGpu);
        PlacementPlan noHead = PlacementSolver.Solve(inv with { HeadGpuSupported = false }, hw, new PlanOptions { ContextSize = 4096 });
        Assert.False(noHead.HeadOnGpu);
        Assert.Equal(28, noHead.GpuLayers);

        // With arena request lists the solver counts the buffers the build creates for them, not the footprint sum.
        ulong t = 600UL << 20;
        ModelInventory chunky = inv with
        {
            LayerArenaRequests = Enumerable.Range(0, 28).Select(_ => new[] { 8192UL, t }).ToArray(),
            HeadArenaRequests = [8192UL, 250UL << 20],
        };
        Assert.InRange(chunky.ArenaBytes(28, true), 28 * t + (250UL << 20), 28 * t + (253UL << 20));
        Assert.True(inv.ArenaBytes(28, true) < chunky.ArenaBytes(28, true));
        // A budget the footprint sum fits but the arena does not: fewer layers.
        var tight = hw with { VramBudget = 16UL << 30 };
        PlacementPlan p = PlacementSolver.Solve(chunky, tight, new PlanOptions { ContextSize = 4096 });
        Assert.True(p.GpuLayers < 28);
        Assert.True(p.TotalBytes <= p.AvailableBytes);
    }

    /// <summary>A machine whose device runs DirectML attention (unprobed shapes use the estimate) and whose kernel
    /// paths chose it (selector attn-prefill measured it faster, or kernel=attn-prefill:dml forced it).</summary>
    private static HardwareInfo DmlMachine(double vramGiB) =>
        (Machine(vramGiB, 32, Measured) with { DmlAttentionUnsupported = null }).WithPrefillAttention(PrefillAttentionPath.Dml);

    /// <summary>The plan reserves DirectML attention only where the kernel paths chose it, for any attention shape;
    /// with the own kernels (the prior everywhere) it reserves nothing and says why.</summary>
    [Fact]
    public void DmlAttentionOnlyWhereTheKernelPathsChoseIt()
    {
        var ctx = new PlanOptions { ContextSize = 8192, MaxBatch = 256, Debug = new DebugOptions { PrefillStream = PrefillStreamMode.Off } };
        HardwareInfo own = DmlMachine(18).WithPrefillAttention(PrefillAttentionPath.Own);
        ModelInventory grouped = Inventory(36, moe: false);
        ModelInventory pairs = grouped with { Config = grouped.Config with { HeadCountKv = 16 } };
        foreach (ModelInventory inv in new[] { grouped, pairs })
        {
            PlacementPlan ownPlan = PlacementSolver.Solve(inv, own, ctx);
            Assert.False(ownPlan.DmlAttention);
            Assert.Equal(0UL, ownPlan.DmlAttentionBytes);
            Assert.Contains("attn-prefill", ownPlan.DmlAttentionText);
            Assert.True(PlacementSolver.Solve(inv, DmlMachine(18), ctx).DmlAttention);
        }
    }

    [Fact]
    public void DmlAttentionIsReservedWhenVramIsSpare()
    {
        // Every layer and the head fit, with room to spare.
        ModelInventory inv = Inventory(36, moe: false);
        var ctx = new PlanOptions { ContextSize = 8192, MaxBatch = 256, Debug = new DebugOptions { PrefillStream = PrefillStreamMode.Off } };
        PlacementPlan off = PlacementSolver.Solve(inv, DmlMachine(18).WithPrefillAttention(PrefillAttentionPath.Own), ctx);
        PlacementPlan dml = PlacementSolver.Solve(inv, DmlMachine(18), ctx);
        Assert.False(off.DmlAttention);
        Assert.Equal(0UL, off.DmlAttentionBytes);
        Assert.True(dml.DmlAttention);
        Assert.Equal(DmlAttention.MaxRows, dml.DmlAttentionRows);
        ulong expected = DmlAttention.EstimateTemporaryBytes(32, 4, 128, 256, 8192) + DmlAttention.MaskBytes(256, 8192);
        Assert.Equal(expected, dml.DmlAttentionBytes);
        Assert.Equal(off.TotalBytes + expected, dml.TotalBytes);
        Assert.Equal(off.GpuLayers, dml.GpuLayers);
        Assert.Contains("DirectML", dml.Describe());
        Assert.Contains("DML attention", dml.ToString());

        // Measured sizes (as probed from the device) replace the estimate.
        HardwareInfo probed = DmlMachine(18) with { DmlAttentionBytes = new Dictionary<(int, int), ulong> { [(256, 8192)] = 100UL << 20 } };
        Assert.Equal((100UL << 20) + DmlAttention.MaskBytes(256, 8192), PlacementSolver.Solve(inv, probed, ctx).DmlAttentionBytes);

        // Unsupported devices, short contexts and CPU-only plans: off, with the reason.
        PlacementPlan unsupported = PlacementSolver.Solve(inv, DmlMachine(18) with { DmlAttentionUnsupported = "feature level 5.0" }, ctx);
        Assert.False(unsupported.DmlAttention);
        Assert.Contains("feature level", unsupported.DmlAttentionText);
        Assert.False(PlacementSolver.Solve(inv, DmlMachine(18), ctx with { ContextSize = 1024 }).DmlAttention);
        PlacementPlan cpu = PlacementSolver.Solve(inv, DmlMachine(18), ctx with { Debug = ctx.Debug with { GpuLayers = 0 } });
        Assert.False(cpu.DmlAttention);
        Assert.Equal(0UL, cpu.DmlAttentionBytes);
    }

    /// <summary>Weights first: where the layers fill the VRAM, DirectML attention (chosen by the kernel paths) steps
    /// down its row ladder and then gives way; it never costs a layer.</summary>
    [Fact]
    public void DmlAttentionGivesWayToWeights()
    {
        ModelInventory inv = Inventory(36, moe: false);
        var ctx = new PlanOptions { ContextSize = 8192, MaxBatch = 256, Debug = new DebugOptions { PrefillStream = PrefillStreamMode.Off } };
        ulong r64 = PlacementSolver.DmlAttentionReserve(inv.Config, DmlMachine(32), 64, 8192);
        ulong r128 = PlacementSolver.DmlAttentionReserve(inv.Config, DmlMachine(32), 128, 8192);
        // A machine whose usable VRAM is what 20 layers need plus a little less than the smallest reservation.
        PlacementPlan twenty = PlacementSolver.Solve(inv, DmlMachine(32).WithPrefillAttention(PrefillAttentionPath.Own),
            ctx with { Debug = ctx.Debug with { GpuLayers = 20 } });
        HardwareInfo Usable(ulong bytes) => DmlMachine(0) with
        {
            GpuAvailable = true, VramBudget = (ulong)Math.Ceiling(bytes / PlacementSolver.BudgetFraction) + 1,
        };
        HardwareInfo small = Usable(twenty.TotalBytes + r64 / 2);

        // Partial offload (the layers fill the VRAM): every layer stays and DirectML attention is dropped.
        PlacementPlan dml = PlacementSolver.Solve(inv, small, ctx);
        Assert.Equal(20, PlacementSolver.Solve(inv, small.WithPrefillAttention(PrefillAttentionPath.Own), ctx).GpuLayers);
        Assert.Equal(20, dml.GpuLayers);
        Assert.False(dml.DmlAttention);
        Assert.Contains("spare VRAM", dml.DmlAttentionNote);
        Assert.False(PlacementSolver.Solve(inv, small, ctx with { Debug = ctx.Debug with { GpuLayers = 20 } }).DmlAttention);

        // Slack for a smaller row cap only: the plan steps down the ladder instead of giving up.
        PlacementPlan stepped = PlacementSolver.Solve(inv, Usable(twenty.TotalBytes + (r64 + r128) / 2), ctx);
        Assert.Equal(20, stepped.GpuLayers);
        Assert.Equal(64, stepped.DmlAttentionRows);
        Assert.Equal(r64, stepped.DmlAttentionBytes);
    }

    [Fact]
    public void DmlAttentionKeepsExpertsFirst()
    {
        ModelInventory inv = Moe30B();
        var ctx = new PlanOptions { ContextSize = 8192, MaxBatch = 256 };
        foreach (double vram in new[] { 8.0, 12.0, 15.2, 40.0 })
        {
            PlacementPlan off = PlacementSolver.Solve(inv, DmlMachine(vram).WithPrefillAttention(PrefillAttentionPath.Own), ctx);
            PlacementPlan dml = PlacementSolver.Solve(inv, DmlMachine(vram), ctx);
            Assert.Equal(off.GpuLayers, dml.GpuLayers);
            Assert.Equal(off.ExpertMode, dml.ExpertMode);
            Assert.True(dml.TotalBytes <= dml.AvailableBytes);
            // An expert cache gives up at most the tolerance of its estimated decode speed.
            Assert.True(dml.EstimatedTokensPerSecond >= (1 - PlacementSolver.DmlCacheTolerance) * off.EstimatedTokensPerSecond - 1e-9,
                $"{vram} GiB: {dml.EstimatedTokensPerSecond} vs {off.EstimatedTokensPerSecond}");
        }
        // Resident experts with room to spare keep both.
        PlacementPlan big = PlacementSolver.Solve(inv, DmlMachine(40), ctx);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.True(big.DmlAttention);
    }

    /// <summary>The prefill estimate prices attention by the kernels' own rule on the paths a load of the plan runs:
    /// DirectML only where the plan reserved it and the batch reaches its rows and keys, the tiled kernel above its
    /// thresholds, the grouped kernel below.</summary>
    [Fact]
    public void ThePrefillEstimateTakesTheKernelsAttentionRule()
    {
        ModelInventory inv = Inventory(36, moe: false);
        ModelConfig c = inv.Config;
        var ctx = new PlanOptions { ContextSize = 8192, MaxBatch = 256, Debug = new DebugOptions { PrefillStream = PrefillStreamMode.Off } };
        KernelPaths Paths(PlacementPlan p) => p.WithAttention(KernelPaths.Defaults(new DeviceCaps()) with { TiledAttention = TiledAttentionMode.Auto });
        KernelPaths dml = Paths(PlacementSolver.Solve(inv, DmlMachine(18), ctx));
        KernelPaths own = Paths(PlacementSolver.Solve(inv, DmlMachine(18).WithPrefillAttention(PrefillAttentionPath.Own), ctx));
        Assert.Equal(PrefillAttentionPath.Dml, dml.PrefillAttention);
        Assert.Equal(PrefillAttentionPath.Own, own.PrefillAttention);
        Assert.Equal(PrefillAttentionKernel.DirectML, PlacementSolver.AttentionKernelOf(c, dml, 256, 4096, sparse: false));
        // Below DirectML's key threshold (and the tiled kernel's): the grouped kernel.
        Assert.Equal(PrefillAttentionKernel.Grouped,
            PlacementSolver.AttentionKernelOf(c, dml, 256, dml.DmlAttentionMinKeys - 1, sparse: false));
        Assert.Equal(PrefillAttentionKernel.Grouped, PlacementSolver.AttentionKernelOf(c, dml, 32, 4096, sparse: false));
        Assert.Equal(PrefillAttentionKernel.Tiled, PlacementSolver.AttentionKernelOf(c, own, 256, 4096, sparse: false));
        Assert.Equal(PrefillAttentionKernel.Grouped, PlacementSolver.AttentionKernelOf(c, own, 256, 1024, sparse: false));
        Assert.Equal(PrefillAttentionKernel.Sparse, PlacementSolver.AttentionKernelOf(c, own, 256, 4096, sparse: true));
        // Groups of 16: tiled from 16 rows or 2048 keys, a decoded token included.
        ModelConfig wide = c with { HeadCount = 32, HeadCountKv = 2, HeadDim = 128 };
        Assert.Equal(
            [PrefillAttentionKernel.Grouped, PrefillAttentionKernel.Tiled, PrefillAttentionKernel.Grouped, PrefillAttentionKernel.Tiled],
            new[] { (1, 2047), (1, 2048), (15, 512), (16, 512) }
                .Select(b => PlacementSolver.AttentionKernelOf(wide, own, b.Item1, b.Item2, sparse: false)));
        // attn-tile=per-head reaches attn.hlsl for the shapes the other two cover.
        KernelPaths perHead = own with { TiledAttention = TiledAttentionMode.PerHead };
        Assert.Equal(PrefillAttentionKernel.PerHead, PlacementSolver.AttentionKernelOf(wide, perHead, 1, 512, sparse: false));
        Assert.Equal(PrefillAttentionKernel.PerHead, PlacementSolver.AttentionKernelOf(wide, perHead, 256, 4096, sparse: false));
        foreach ((int n, int keys) in new[] { (16, 512), (64, 2048), (63, 4096), (256, 1500), (256, 32768) })
        {
            Assert.Equal(PrefillAttention.KernelFor(c.HeadCount, c.HeadCountKv, c.HeadDim, n, keys, dml),
                PlacementSolver.AttentionKernelOf(c, dml, n, keys, sparse: false));
        }
    }

    [Fact]
    public void LoadWarningsFlagOverBudgetUsage()
    {
        (string, ulong)[] made = [("a", 10), ("b", 20)];
        ulong[] planned = [10, 20];
        Assert.Empty(GpuModel.LoadWarnings(made, planned, 100, 100, 10, 20));
        Assert.Single(GpuModel.LoadWarnings(made, planned, 200, 100, 10, 20));
        Assert.Single(GpuModel.LoadWarnings(made, planned, 100, 100, 30, 20));
    }

    /// <summary>An upload the manifest does not list (or a size it does not expect) is named after loading.</summary>
    [Fact]
    public void LoadWarningsNameTheFirstUploadThatDiffersFromTheManifest()
    {
        string w = Assert.Single(GpuModel.LoadWarnings([("a", 10), ("b", 21)], [10, 20], 100, 100, 10, 20));
        Assert.Contains("upload 1 of 2: b (21 bytes)", w, StringComparison.Ordinal);
        Assert.Single(GpuModel.LoadWarnings([("a", 10)], [10, 20], 100, 100, 10, 20));
    }

    [Fact]
    public void PlannerKeepsMmapWhenExpertsFitInRam()
    {
        ModelInventory inv = Moe30B(); // 48 x 128 x 3 MiB = 18 GiB of experts
        PlacementPlan p = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K);
        Assert.Equal(ExpertSource.Mmap, p.ExpertSource);
        Assert.Equal(0UL, p.SsdReadPerToken);
        Assert.Equal(1.0, p.EstimatedRamHitRate);
        // Resident experts: nothing for the host tiers.
        PlacementPlan big = PlacementSolver.Solve(inv, Machine(40, 2, SataSsd), Ctx4K);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.Equal(ExpertSource.Mmap, big.ExpertSource);
        Assert.Equal(0UL, big.HostExpertBytes);
    }

    [Fact]
    public void VramLimitBoundsThePlan()
    {
        ModelInventory inv = Dense8B();
        PlacementPlan free = PlacementSolver.Solve(inv, Machine(16, 32), Ctx4K);
        HardwareInfo limited = Machine(16, 32) with { VramLimit = 3UL << 30 };
        PlacementPlan plan = PlacementSolver.Solve(inv, limited, Ctx4K);
        Assert.Equal(VramBound.Limit, plan.VramBound);
        Assert.True(plan.AvailableBytes <= 3UL << 30);
        Assert.True(plan.TotalBytes <= 3UL << 30);
        Assert.True(plan.GpuLayers < free.GpuLayers);
        Assert.Contains("the VRAM limit", limited.DescribeVram());
        // A limit above what is free changes nothing.
        Assert.Equal(free, PlacementSolver.Solve(inv, Machine(16, 32) with { VramLimit = 64UL << 30 }, Ctx4K));
    }

    [Fact]
    public void RamLimitPicksAndSizesTheArena()
    {
        ModelInventory inv = Moe30B();
        // 64 GiB free: the experts fit comfortably and the mmap is used, unless the limit says otherwise.
        PlacementPlan free = PlacementSolver.Solve(inv, Machine(4, 64, SataSsd), Ctx4K);
        Assert.Equal(ExpertSource.Mmap, free.ExpertSource);
        HardwareInfo limited = Machine(4, 64, SataSsd) with { RamLimit = 8UL << 30 };
        PlacementPlan plan = PlacementSolver.Solve(inv, limited, Ctx4K);
        Assert.Equal(ExpertSource.Arena, plan.ExpertSource);
        Assert.True(plan.ArenaBytes <= 8UL << 30, $"{plan.ArenaBytes >> 20} MiB");
        Assert.True(plan.ArenaBytes > 6UL << 30, $"{plan.ArenaBytes >> 20} MiB"); // the limit minus the other host-read weights
        Assert.Contains("weights limited to 8.00 GiB", limited.DescribeRam());
        // A dense model whose CPU layers exceed the limit: planned as before, with a warning.
        PlacementPlan dense = PlacementSolver.Solve(Dense8B(), Machine(0, 32) with { RamLimit = 1UL << 30 }, Ctx4K);
        Assert.Contains(dense.Notes, n => n.Contains("the RAM limit"));
        Assert.DoesNotContain(PlacementSolver.Solve(Dense8B(), Machine(0, 32), Ctx4K).Notes, n => n.Contains("--ram-limit"));
    }

    [Fact]
    public void PlannerUsesAnArenaForSmallRam()
    {
        ModelInventory inv = Moe30B();
        // 16 GiB free: 18 GiB of experts do not fit comfortably -> arena of free - reserve.
        PlacementPlan auto = PlacementSolver.Solve(inv, Machine(4, 16, SataSsd), Ctx4K);
        Assert.Equal(ExpertSource.Arena, auto.ExpertSource);
        Assert.InRange(auto.ArenaBytes, 10UL << 30, 12UL << 30);
        Assert.True(auto.SsdReadPerToken > 0);
        Assert.Contains("RAM arena", auto.Describe());
        Assert.Contains("SSD", auto.Describe());

        // An explicit budget on a big machine: the arena, sized by it; smaller budgets read more from the SSD and are
        // slower.
        PlacementPlan b8 = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K with { Debug = Ctx4K.Debug with { ExpertArena = 8L << 30 } });
        PlacementPlan b4 = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K with { Debug = Ctx4K.Debug with { ExpertArena = 4L << 30 } });
        Assert.Equal(ExpertSource.Arena, b4.ExpertSource);
        Assert.Equal((int)((4L << 30) / (long)b4.ArenaSlotBytes), b4.ArenaSlots);
        Assert.True(b4.SsdReadPerToken > b8.SsdReadPerToken);
        Assert.True(b4.EstimatedRamHitRate < b8.EstimatedRamHitRate);
        Assert.True(b4.EstimatedTokensPerSecond < b8.EstimatedTokensPerSecond);
        // The estimate pays for the SSD reads at the calibrated random rate.
        double ssdSeconds = b4.SsdReadPerToken / b4.CostModel.SsdRandomBandwidth;
        Assert.True(1 / b4.EstimatedTokensPerSecond > ssdSeconds);

        // Below the minimum: raised, with a note.
        PlacementPlan tiny = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K with { Debug = Ctx4K.Debug with { ExpertArena = 64L << 20 } });
        Assert.Equal(ExpertStore.MinSlots(inv.Config), tiny.ArenaSlots);
        Assert.NotEmpty(tiny.Notes);

        // Forced mmap ignores the budget.
        PlacementPlan mmap = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd),
            Ctx4K with { Debug = Ctx4K.Debug with { ExpertArena = 4L << 30, ExpertSource = ExpertSource.Mmap } });
        Assert.Equal(ExpertSource.Mmap, mmap.ExpertSource);

        // CPU only (no GPU): every expert on the host.
        PlacementPlan cpu = PlacementSolver.Solve(inv, Machine(0, 32, SataSsd), Ctx4K with { Debug = Ctx4K.Debug with { ExpertArena = 4L << 30 } });
        Assert.Equal(0, cpu.GpuLayers);
        Assert.Equal(ExpertSource.Arena, cpu.ExpertSource);
        Assert.True(cpu.SsdReadPerToken > b4.SsdReadPerToken); // no VRAM tier in front of it
    }

    [Fact]
    public void TierMissRatesAreConsistent()
    {
        (double host, double ssd) = PlacementSolver.TierMissRates(0.4, 0.05, 1);
        Assert.Equal(0.6, host, 6);
        Assert.Equal(0, ssd);
        (host, ssd) = PlacementSolver.TierMissRates(0.4, 0.05, 0.2);
        Assert.InRange(ssd, 0.001, host);
        (_, double ssdMore) = PlacementSolver.TierMissRates(0.4, 0.05, 0.4);
        Assert.True(ssdMore < ssd);
        (_, double noVram) = PlacementSolver.TierMissRates(0, 0, 0.2);
        Assert.True(noVram > ssd);
    }

    [Fact]
    public void HostHitRateIsOneAtFullCoverage()
    {
        Assert.Equal(1.0, PlacementSolver.EstimateHostHitRate(1));
        Assert.Equal(0.0, PlacementSolver.EstimateHostHitRate(0));
        double prev = 0;
        for (double f = 0.05; f < 1; f += 0.05)
        {
            double h = PlacementSolver.EstimateHostHitRate(f);
            Assert.InRange(h, prev, 1);
            prev = h;
        }
        Assert.Equal(0, PlacementSolver.TierMissRates(0.3, 0.6, 0.4).Ssd, 12);
    }

    [Fact]
    public void SizesParse()
    {
        Assert.Equal(4L << 30, ByteSize.Parse("4G"));
        Assert.Equal(512L << 20, ByteSize.Parse("512M"));
        Assert.Equal(3L << 29, ByteSize.Parse("1.5GiB"));
        Assert.Equal(0, ByteSize.Parse("0"));
        Assert.Throws<ArgumentException>(() => ByteSize.Parse("2")); // the unit is required
        Assert.Equal(0, ByteSize.Parse(null));
        Assert.Throws<ArgumentException>(() => ByteSize.Parse("lots"));
    }
}
