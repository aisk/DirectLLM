using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Tests;

/// <summary>The debug key table (<see cref="DebugKeys"/>): every key sets its <see cref="TuningOptions"/> member,
/// later assignments win, and bad keys or values fail with a message that names the key.</summary>
public class DebugKeysTests
{
    [Fact]
    public void EveryKeyParses()
    {
        TuningOptions t = DebugKeys.Apply([
            "gpu-layers=12", "hog-vram=8G", "experts=cache", "expert-slots=900", "decode-miss=upload",
            "prefill-miss=cpu", "expert-source=arena", "expert-arena=512M", "expert-lru=global",
            "ssd-prefetch=off", "cpu-warm=off", "dml-attention=on", "dml-attention-min-keys=64", "prefill-stream=off",
            "prefill-stream-min-tokens=32", "prefill-batch=512", "super-batch=2048", "gpu-frames=4", "gpu-frame-spin-us=0",
            "gpu-layers-per-submit=2", "gpu-compute-units=72", "profile=cpu", "trace", "show-top=5",
            "memory-governor=off", "kmt=off",
        ]);
        Assert.Equal(12, t.GpuLayers);
        Assert.Equal(8L << 30, t.VramHog);
        Assert.Equal(ExpertMode.Cache, t.ExpertMode);
        Assert.Equal(900, t.MaxExpertSlots);
        Assert.Equal(ExpertMissPolicy.Upload, t.DecodeMissPolicy);
        Assert.Equal(ExpertMissPolicy.Cpu, t.PrefillMissPolicy);
        Assert.Equal(ExpertSource.Arena, t.ExpertSource);
        Assert.Equal(512L << 20, t.ExpertArena);
        Assert.False(t.ExpertPerLayer);
        Assert.Equal(PrefetchMode.Off, t.Prefetch);
        Assert.False(t.Cpu.IdlePrefetch);
        Assert.Equal(DmlAttentionMode.On, t.DmlAttention);
        Assert.Equal(64, t.DmlAttentionMinKeys);
        Assert.Equal(PrefillStreamMode.Off, t.PrefillStream);
        Assert.Equal(32, t.PrefillStreamMinTokens);
        Assert.Equal(512, t.PrefillBatch);
        Assert.Equal(2048, t.SuperBatchTokens);
        Assert.Equal(4, t.GpuFrames);
        Assert.Equal(0, t.GpuFrameSpinMicroseconds);
        Assert.Equal(2, t.GpuLayersPerSubmit);
        Assert.Equal(72, t.GpuComputeUnits);
        Assert.Equal(ProfileMode.Cpu, t.Profile);
        Assert.True(t.Trace);
        Assert.Equal(5, t.ShowTop);
        Assert.False(t.MemoryGovernor);
        Assert.False(t.Kmt);
    }

    [Fact]
    public void DefaultsLeaveEveryDecisionToThePlanner()
    {
        Assert.Equal(new TuningOptions(), DebugKeys.Apply([]));
        TuningOptions t = DebugKeys.Apply(["gpu-layers=auto", "experts=auto", "prefill-batch=auto", "expert-arena=auto",
            "gpu-compute-units=auto", "expert-lru=auto"]);
        Assert.Equal(new TuningOptions(), t);
        Assert.Equal(0, DebugKeys.Apply(["super-batch=off"]).SuperBatchTokens);
        Assert.Equal(new TuningOptions(), DebugKeys.Apply(["super-batch=auto"]));
    }

    [Fact]
    public void LaterAssignmentsWinAndFlagsMeanOn()
    {
        TuningOptions t = DebugKeys.Apply(["gpu-layers=3", "GPU-LAYERS = 5", "profile", "kmt=off", "kmt"]);
        Assert.Equal(5, t.GpuLayers);
        Assert.Equal(ProfileMode.All, t.Profile);
        Assert.True(t.Kmt);
        Assert.Equal(ProfileMode.Off, DebugKeys.Apply(["profile=off"]).Profile);
        Assert.Equal(ProfileMode.All, DebugKeys.Apply(["profile=all"]).Profile);
    }

    [Theory]
    [InlineData("no-such-key=1", "unknown debug key 'no-such-key'")]
    [InlineData("gpu-layers=-1", "gpu-layers")]
    [InlineData("gpu-layers", "needs a value")]
    [InlineData("experts=gpu", "experts")]
    [InlineData("hog-vram=8", "hog-vram")]
    [InlineData("gpu-frames=1", "gpu-frames")]
    [InlineData("trace=maybe", "trace")]
    public void BadAssignmentsNameTheKey(string assignment, string message)
    {
        var e = Assert.Throws<ArgumentException>(() => DebugKeys.Apply(new TuningOptions(), assignment));
        Assert.Contains(message, e.Message);
    }

    [Fact]
    public void EnvironmentListSplitsOnCommas()
    {
        Assert.Equal(["a=1", "b=2"], DebugKeys.Split(" a=1, ,b=2 "));
        Assert.Empty(DebugKeys.Split(null));
    }

    [Fact]
    public void NamesAreUnique()
    {
        Assert.Equal(DebugKeys.All.Count, DebugKeys.All.Select(k => k.Name).Distinct().Count());
    }
}
