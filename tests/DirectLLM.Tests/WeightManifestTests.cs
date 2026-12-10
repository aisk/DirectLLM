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
    /// <summary>Qwen3's blocks keep the cost model's former constants: attention 8 kernels, dense FFN 5, head 2.</summary>
    [SkippableFact]
    public void Qwen3KeepsItsKernelCounts()
    {
        ModelInventory inv = Inventory(TestModels.Qwen3_06B);
        Assert.All(inv.LayerKernels!, k => Assert.Equal(PlacementSolver.AttentionKernels + PlacementSolver.DenseFfnKernels, k));
        Assert.Equal(PlacementSolver.HeadKernels, inv.HeadKernels);
    }

    /// <summary>A hybrid layer counts its own kernels (the DeltaNet projections, conv, prep, recurrent, norm-gate),
    /// more than Qwen3's attention.</summary>
    [SkippableFact]
    public void HybridLayersCountTheirOwnKernels()
    {
        ModelInventory inv = Inventory(TestModels.Qwen35_08B);
        output.WriteLine(string.Join(" ", inv.LayerKernels!));
        Assert.Contains(inv.LayerKernels!, k => k > PlacementSolver.AttentionKernels + PlacementSolver.DenseFfnKernels);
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
        Assert.Equal(2, all.Length);
        ScratchBuffer union = Assert.Single(ScratchBuffer.Union(all));
        Assert.Equal(all.Max(s => s.Bytes(16, 0)), union.Bytes(16, 0));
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
        using Engine e = Engine.Load(path, new EngineOptions
        {
            ContextSize = 2048,
            BatchSize = 64,
            Backend = ComputeBackend.Gpu,
            Log = log.Add,
            Tuning = new TuningOptions { GpuLayers = gpuLayers < 0 ? null : gpuLayers },
        });
        foreach (string line in log)
        {
            output.WriteLine(line);
        }
        Assert.Contains(log, l => l.StartsWith("GPU: uploaded", StringComparison.Ordinal));
        Assert.DoesNotContain(log, l => l.Contains("manifest", StringComparison.Ordinal) ||
                                        l.Contains("the plan assumed", StringComparison.Ordinal));
    }
}
