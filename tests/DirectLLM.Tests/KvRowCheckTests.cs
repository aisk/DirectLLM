using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>Which attention kernels a load with quantized KV rows is left with when some give a wrong result.</summary>
public class KvRowCheckTests
{
    private static readonly DeviceCaps Caps = new() { ShaderModel = Vortice.Direct3D12.ShaderModel.Model6_6, Native16BitShaderOps = true };

    private static readonly ModelConfig Dense = Dense8B().Config with { Kv = KvFormats.Q8Head };

    private static (KernelPaths Paths, bool SparseGrouped, List<string> Ran, List<string> Log) Choose(ModelConfig c,
        Func<KvAttentionForm, KernelPaths, bool> wrong, TiledAttentionMode mode = TiledAttentionMode.Auto)
    {
        List<string> ran = [], log = [];
        KernelPaths paths = (KernelPaths.Defaults(Caps) with { TiledAttention = mode, AttnTileShape = AttnTileShape.Dot2HalfTq }).WithKv(c.Kv);
        (KernelPaths chosen, bool sparse) = KvRowCheck.Choose(paths, Caps, c, (form, p) =>
        {
            ran.Add(form == KvAttentionForm.Tiled ? $"{p.AttnTileShape}" : $"{form}");
            return wrong(form, p) ? "wrong" : null;
        }, log.Add);
        return (chosen, sparse, ran, log);
    }

    [Fact]
    public void RightKernelsStay()
    {
        var r = Choose(Dense, (_, _) => false);
        Assert.Equal((AttnTileShape.Dot2HalfTq, TiledAttentionMode.Auto), (r.Paths.AttnTileShape, r.Paths.TiledAttention));
        Assert.Equal(["Dot2HalfTq", "Grouped"], r.Ran);
        Assert.Empty(r.Log);
        // Off and per-head run, and check, nothing else.
        Assert.Equal(["Grouped"], Choose(Dense, (_, _) => false, TiledAttentionMode.Off).Ran);
        Assert.Equal(["PerHead"], Choose(Dense, (_, _) => false, TiledAttentionMode.PerHead).Ran);
        Assert.Equal(["Dot2HalfTq", "PerHead"], Choose(Dense with { HeadCountKv = Dense.HeadCount / 2 }, (_, _) => false).Ran);
    }

    [Fact]
    public void AWrongKernelGivesWayToTheNext()
    {
        var shape = Choose(Dense, (f, p) => f == KvAttentionForm.Tiled && p.AttnTileShape != AttnTileShape.Dot2);
        Assert.Equal((AttnTileShape.Dot2, TiledAttentionMode.Auto), (shape.Paths.AttnTileShape, shape.Paths.TiledAttention));
        Assert.Equal(["Dot2HalfTq", "Fp32", "Fp32HalfTq", "Dot2", "Grouped"], shape.Ran);
        Assert.Equal(3, shape.Log.Count);

        var tiled = Choose(Dense, (f, _) => f == KvAttentionForm.Tiled);
        Assert.Equal(TiledAttentionMode.Off, tiled.Paths.TiledAttention);
        Assert.Equal("Grouped", tiled.Ran[^1]);

        var grouped = Choose(Dense, (f, _) => f is KvAttentionForm.Tiled or KvAttentionForm.Grouped);
        Assert.Equal(TiledAttentionMode.PerHead, grouped.Paths.TiledAttention);
        Assert.Equal("PerHead", grouped.Ran[^1]);

        Assert.Contains("fp16", Assert.Throws<InvalidOperationException>(() => Choose(Dense, (_, _) => true)).Message);
    }

    [Fact]
    public void SparseAttentionIsCheckedWhereTheModelHasIt()
    {
        ModelConfig c = Dense with
        {
            Qwen4 = new Qwen4Config { IndexerHeads = 4, IndexerDim = 64, IndexerTopK = 256, CompressRatio = 4, HcCount = 1, HcLowRank = 1, CompressRatios = [0, 4] },
        };
        Assert.True(Choose(c, (_, _) => false).SparseGrouped);
        var r = Choose(c, (f, _) => f == KvAttentionForm.SparseGrouped);
        Assert.False(r.SparseGrouped);
        Assert.Equal(TiledAttentionMode.Auto, r.Paths.TiledAttention);
        Assert.Equal(["SparseGrouped", "SparsePerHead"], r.Ran[^2..]);
        Assert.Throws<InvalidOperationException>(() => Choose(c, (f, _) => f >= KvAttentionForm.SparseGrouped));
    }
}

/// <summary>The check on a device: the kernels pass it, and a second load reads the results.</summary>
public abstract class KvRowCheckDeviceChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(32, 8, 128, false, false)]
    [InlineData(16, 8, 64, false, false)]
    [InlineData(16, 2, 256, true, false)]
    [InlineData(32, 2, 128, false, true)]
    [InlineData(4, 4, 64, false, false)]
    public void TheKernelsPassAndTheResultsAreKept(int heads, int kv, int hd, bool sparse, bool window)
    {
        GpuDevice gpu = fixture.Require();
        using var dir = new TempDir();
        ModelConfig c = Dense8B().Config with { HeadCount = heads, HeadCountKv = kv, HeadDim = hd, Kv = KvFormats.Q8Head };
        if (sparse)
        {
            c = c with { Qwen4 = new Qwen4Config { IndexerHeads = 4, IndexerDim = 64, IndexerTopK = 256, CompressRatio = 4, HcCount = 1, HcLowRank = 1, CompressRatios = [4] } };
        }
        if (window)
        {
            c = c with { SlidingWindow = 4096, SlidingLayers = new bool[c.BlockCount] };
        }
        KernelPaths paths = (KernelPaths.Defaults(gpu.Caps) with { TiledAttention = TiledAttentionMode.Auto }).WithKv(c.Kv);
        string key = KernelStore.KeyFor(gpu);
        KernelStore.Save(new KernelFile { Key = key, Selectors = { ["attn-wave"] = new SelectorRecord { Stamp = "kept", Chosen = "shared" } } }, dir.Path);
        List<string> first = [], second = [];
        Assert.Equal((paths, !sparse || GpuKernels.GroupedShape(heads, kv, hd)), KvRowCheck.Choose(gpu, paths, c, dir.Path, first.Add));
        output.WriteLine(Assert.Single(first));
        KernelFile file = KernelStore.Read(key, dir.Path)!;
        SelectorRecord stored = file.Selector(KvRowCheck.SelectorId(c.Kv))!;
        foreach (CandidateRecord r in stored.Candidates)
        {
            output.WriteLine($"{r.Name}: {r.Error:E1}");
            Assert.InRange(r.Error!.Value, 1e-9, KvRowCheck.Tolerance);
        }
        Assert.Equal((window ? 4 : 2) + (sparse ? 1 : 0), stored.Candidates.Count);
        Assert.Equal(("kept", "shared"), (file.Selector("attn-wave")!.Stamp, file.Selector("attn-wave")!.Chosen));
        KvRowCheck.Choose(gpu, paths, c, dir.Path, second.Add);
        Assert.Empty(second);

        // A stored wrong result is passed over without a run; results of other sources count for nothing.
        CandidateRecord tile = stored.Candidates.Single(r => r.Name.StartsWith("Tiled") && !r.Name.Contains("window"));
        (tile.Status, tile.Reason) = (CandidateStatus.Rejected, "wrong result");
        KernelStore.Save(file, dir.Path);
        Assert.NotEqual(paths, KvRowCheck.Choose(gpu, paths, c, dir.Path, second.Add).Paths);
        Assert.Contains("not used", second[0]);
        stored.Stamp = "old";
        KernelStore.Save(file, dir.Path);
        Assert.Equal(paths, KvRowCheck.Choose(gpu, paths, c, dir.Path, null).Paths);
    }
}

[Trait("Category", "Gpu")]
[Collection("gpu")]
public class KvRowCheckGpuTests(GpuFixture fixture, ITestOutputHelper output) : KvRowCheckDeviceChecks(fixture, output);

[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
[Collection("warp")]
public class KvRowCheckWarpTests(WarpFixture fixture, ITestOutputHelper output) : KvRowCheckDeviceChecks(fixture, output);
