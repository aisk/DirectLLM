using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The weight manifest and the scratch declarations of each family (<see cref="IModelArchitecture"/>): what
/// the planner reads from them, without a device.</summary>
[Trait("Category", "Model")]
public class WeightManifestTests(ITestOutputHelper output)
{
    /// <summary>Qwen3's blocks keep the cost model's former constants (attention 8 kernels, dense FFN 5, head 2),
    /// less the two matvecs a q|k|v stack saves (Qwen3-0.6B Q8_0: all three of one type).</summary>
    [SkippableFact]
    public void Qwen3KeepsItsKernelCounts()
    {
        ModelInventory inv = Inventory(TestModels.Qwen3_06B);
        Assert.All(inv.LayerKernels!, k => Assert.Equal(PlacementSolver.AttentionKernels - 2 + PlacementSolver.DenseFfnKernels, k));
        Assert.Equal(PlacementSolver.HeadKernels, inv.HeadKernels);
        Assert.All(inv.Manifest!.Layers, l => Assert.Contains(l.Attention.Weights, w => w.Tensors.Length == 3));
    }

    /// <summary>A hybrid layer counts its own kernels (the DeltaNet projections, conv, prep, recurrent, norm-gate),
    /// more than Qwen3's attention.</summary>
    [SkippableFact]
    public void HybridLayersCountTheirOwnKernels()
    {
        ModelInventory inv = Inventory(TestModels.Qwen35_08B);
        output.WriteLine(string.Join(" ", inv.LayerKernels!));
        // DeltaNet layers (stacked q|k|v|z and beta|alpha, conv, prep, recurrent, norm-gate, out) count one more
        // than the gated attention layers (stacked q|k|v, prologue, attention and combine, gate, o).
        Assert.Equal(inv.LayerKernels!.Max(), inv.LayerKernels![0]);
        Assert.Equal(inv.LayerKernels!.Max() - 1, inv.LayerKernels![3]);
    }

    /// <summary>Qwen4's head manifest lists the output_hc_ mixer next to the output matrix, so the planner's head
    /// support check covers what the GPU head uploads; the n-gram table stays in the mmap.</summary>
    [SkippableFact]
    public void Qwen4HeadIncludesItsMixerAndTheTableStaysOnTheHost()
    {
        ModelInventory inv = Inventory(TestModels.Qwen4Wide);
        ModelManifest m = inv.Manifest!;
        Assert.Contains(m.Head.Weights, w => w.Name.StartsWith("output_hc_", StringComparison.Ordinal));
        Assert.All(m.Head.Weights, w => Assert.Equal(WeightRole.Head, w.Role));
        Assert.Equal(m.Head.ArenaRequests, inv.HeadArenaRequests!);
        WeightSpec table = Assert.Single(m.Globals, w => w.Role == WeightRole.Ngram);
        Assert.False(table.InArena);
        Assert.True(inv.PleTableBytes > 0);
        Assert.True(inv.HeadKernels > PlacementSolver.HeadKernels);
    }

    /// <summary>Every MoE layer lists its routed experts outside the arena and its router in the Router role.</summary>
    [SkippableFact]
    public void MoeLayersListTheirExpertsOutsideTheArena()
    {
        ModelInventory inv = Inventory(TestModels.Qwen4Wide);
        foreach (LayerManifest l in inv.Manifest!.Layers)
        {
            WeightSpec experts = Assert.Single(l.Ffn.Weights, w => w.Form == WeightForm.Experts);
            Assert.Equal(WeightRole.Expert, experts.Role);
            Assert.Contains(l.Ffn.Weights, w => w.Name.EndsWith("ffn_gate_inp.weight", StringComparison.Ordinal) &&
                                                w.Role == WeightRole.Router);
            Assert.True(inv.ExpertBytes[l.Layer] > 0);
        }
    }

    /// <summary>The scratch of one family is the union by name: the gated attention's [q | gate] and the DeltaNet's
    /// q|k|v|z share one buffer of the larger size.</summary>
    [SkippableFact]
    public void SharedScratchNamesTakeTheLargestSize()
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(TestModels.Qwen35_08B));
        (IModelArchitecture arch, Model.ModelConfig c) = ModelArchitectures.Resolve(f);
        ScratchBuffer[] all = arch.GpuScratch(c).Where(s => s.Name == ScratchNames.Qkvz).ToArray();
        Assert.Equal(3, all.Length); // the DeltaNet's q|k|v|z, the gated attention's [q | gate], the stacked q|k|v
        ScratchBuffer union = Assert.Single(ScratchBuffer.Union(all));
        Assert.Equal(all.Max(s => s.Bytes(16, 0)), union.Bytes(16, 0));
    }

    /// <summary>The inventory carries the family's expert hit-rate curve.</summary>
    [SkippableFact]
    public void InventoryTakesTheFamilysHitCurve()
    {
        Assert.Same(ExpertHitCurve.Qwen35, Inventory(TestModels.Qwen35_08B).HitCurve);
        Assert.Same(ExpertHitCurve.Default, Inventory(TestModels.Qwen3_06B).HitCurve);
    }

    private static ModelInventory Inventory(string path)
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(path));
        return ModelInventory.FromGguf(f);
    }
}

/// <summary>Loading on the GPU makes exactly the weight uploads the manifest lists (no load warning), for each
/// family, with every layer and with a partial offload.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class WeightManifestGpuTests(ITestOutputHelper output)
{
    public static TheoryData<string, int> Models => new()
    {
        { "qwen3", -1 },
        { "qwen35", -1 },
        { "qwen4", -1 },
        { "qwen4", 3 },
    };

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void UploadsMatchTheManifest(string family, int gpuLayers)
    {
        GpuGate.Require();
        string path = TestModels.Require(family switch
        {
            "qwen3" => TestModels.Qwen3_06B,
            "qwen35" => TestModels.Qwen35_08B,
            _ => TestModels.Qwen4Wide,
        });
        var log = new List<string>();
        var options = new EngineOptions
        {
            Context = 2048,
            Device = ComputeDevice.Gpu,
            Log = log.Add,
            Tuning = new TuningOptions { GpuLayers = gpuLayers < 0 ? null : gpuLayers, PrefillBatch = 64 },
        };
        // Fixed memory figures: with the live probe the plan depends on what other processes hold. While a big model
        // in another run held the card, the planner's margin (5% of the card below what is physically free) left
        // less than the tiny model's 3 forced layers need (37 MiB), and the load threw before uploading anything.
        using var vram = new FixedVram();
        using Engine e = Engine.Load(path, options);
        foreach (string line in log)
        {
            output.WriteLine(line);
        }
        Assert.Contains(log, l => l.StartsWith("GPU: uploaded", StringComparison.Ordinal));
        Assert.DoesNotContain(log, l => l.Contains("manifest", StringComparison.Ordinal) ||
                                        l.Contains("the plan assumed", StringComparison.Ordinal));
    }
}
