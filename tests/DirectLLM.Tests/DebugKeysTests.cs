using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Storage;

namespace DirectLLM.Tests;

/// <summary>The debug key table (<see cref="DebugKeys"/>): every key sets its <see cref="DebugOptions"/> member,
/// later assignments win, and bad keys or values fail with a message that names the key.</summary>
public class DebugKeysTests
{
    [Fact]
    public void EveryKeyParses()
    {
        DebugOptions t = DebugKeys.Apply([
            "gpu-layers=12", "hog-vram=8G", "experts=cache", "expert-slots=900", "decode-miss=upload",
            "prefill-miss=cpu", "expert-source=arena", "expert-arena=512M", "expert-lru=global",
            "ssd-prefetch=off", "cpu-warm=off", "cpu-pin=off", "dml-attention-min-keys=64", "prefill-stream=off",
            "prefill-stream-min-tokens=32", "prefill-batch=512", "super-batch=2048", "gpu-frames=4", "gpu-frame-spin-us=0",
            "gpu-layers-per-submit=2", "gpu-compute-units=72", "profile=cpu", "trace", "show-top=5",
            "memory-governor=off", "prefix-hold=off", "prefix-disk-write=T5+T6", "kmt=off", "vram-budget-share=0.95",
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
        Assert.False(t.Cpu.PinCores);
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
        Assert.False(t.PrefixHold);
        Assert.Equal(DiskTriggers.Unload | DiskTriggers.Replaced, t.PrefixDiskWrite);
        Assert.False(t.Kmt);
        Assert.Equal(0.95, t.VramBudgetShare);
    }

    [Fact]
    public void KvSimulationTakesAScalePerBlock()
    {
        Assert.Equal(KvSimulation.K | KvSimulation.V | KvSimulation.Rotate, DebugKeys.Apply(["kv-sim=kv-rot"]).KvSimulation);
        Assert.Equal(KvSimulation.K | KvSimulation.V | KvSimulation.Rotate | KvSimulation.Block32,
            DebugKeys.Apply(["kv-sim=kv-rot-b32"]).KvSimulation);
        Assert.Equal(KvSimulation.K | KvSimulation.Rotate | KvSimulation.Block32, DebugKeys.Apply(["kv-sim=k-rot-b32"]).KvSimulation);
        Assert.Equal(KvSimulation.V | KvSimulation.Rotate | KvSimulation.Block32, DebugKeys.Apply(["kv-sim=v-rot-b32"]).KvSimulation);
    }

    [Fact]
    public void DefaultsLeaveEveryDecisionToThePlanner()
    {
        Assert.Equal(new DebugOptions(), DebugKeys.Apply([]));
        DebugOptions t = DebugKeys.Apply(["gpu-layers=auto", "experts=auto", "prefill-batch=auto", "expert-arena=auto",
            "gpu-compute-units=auto", "expert-lru=auto"]);
        Assert.Equal(new DebugOptions(), t);
        Assert.Equal(0, DebugKeys.Apply(["super-batch=off"]).SuperBatchTokens);
        Assert.Equal(new DebugOptions(), DebugKeys.Apply(["super-batch=auto"]));
    }

    [Fact]
    public void LaterAssignmentsWinAndFlagsMeanOn()
    {
        DebugOptions t = DebugKeys.Apply(["gpu-layers=3", "GPU-LAYERS = 5", "profile", "kmt=off", "kmt"]);
        Assert.Equal(5, t.GpuLayers);
        Assert.Equal(ProfileMode.All, t.Profile);
        Assert.True(t.Kmt);
        Assert.Equal(ProfileMode.Off, DebugKeys.Apply(["profile=off"]).Profile);
        Assert.Equal(ProfileMode.All, DebugKeys.Apply(["profile=all"]).Profile);
        Assert.Equal(ProfileMode.Queue, DebugKeys.Apply(["profile=queue"]).Profile);
    }

    [Theory]
    [InlineData("no-such-key=1", "unknown debug key 'no-such-key'")]
    [InlineData("gpu-layers=-1", "gpu-layers")]
    [InlineData("gpu-layers", "needs a value")]
    [InlineData("experts=gpu", "experts")]
    [InlineData("hog-vram=8", "hog-vram")]
    [InlineData("gpu-frames=1", "gpu-frames")]
    [InlineData("trace=maybe", "trace")]
    [InlineData("vram-budget-share=0.4", "vram-budget-share")]
    [InlineData("vram-budget-share=95", "vram-budget-share")]
    public void BadAssignmentsNameTheKey(string assignment, string message)
    {
        var e = Assert.Throws<ArgumentException>(() => DebugKeys.Apply(new DebugOptions(), assignment));
        Assert.Contains(message, e.Message);
    }

    [Fact]
    public void EnvironmentListSplitsOnCommas()
    {
        Assert.Equal(["a=1", "b=2"], DebugKeys.Split(" a=1, ,b=2 "));
        Assert.Empty(DebugKeys.Split(null));
    }

    public static TheoryData<string> KeyNames => [.. DebugKeys.All.Select(k => k.Name)];

    /// <summary>Every key of the table parses each value its <see cref="DebugKeys.Key.Values"/> documents (a
    /// placeholder such as N or size stands for sample values), a flag key parses without a value, and at least one
    /// of the values changes <see cref="DebugOptions"/> from its defaults.</summary>
    [Theory]
    [MemberData(nameof(KeyNames))]
    public void EveryDocumentedValueParsesAndOneChangesTheOptions(string name)
    {
        DebugKeys.Key key = DebugKeys.All.Single(k => k.Name == name);
        bool changed = false;
        foreach (string value in SampleValues(key.Values))
        {
            changed |= DebugKeys.Apply(new DebugOptions(), $"{name}={value}") != new DebugOptions();
        }
        if (key.IsFlag)
        {
            changed |= DebugKeys.Apply(new DebugOptions(), name) != new DebugOptions();
        }
        Assert.True(changed, $"no documented value of {name} ({key.Values}) changes DebugOptions");
    }

    /// <summary>The values a key's documented value list stands for: the listed words as they are, and sample values
    /// for the placeholders.</summary>
    private static IEnumerable<string> SampleValues(string values)
    {
        foreach (string value in values.Split(" / "))
        {
            switch (value)
            {
                case "N":
                    yield return "4096";
                    yield return "5000";
                    break;
                case "size":
                    yield return "3G";
                    yield return "8G";
                    break;
                case "path":
                    yield return @"C:\Temp\Trace.dlrt";
                    break;
                case "halflife[:prompt weight]":
                    yield return "64";
                    yield return "256:1";
                    break;
                case "first touch[:mapped]":
                    yield return "8";
                    yield return "8:2";
                    break;
                case "share":
                    yield return "0.5";
                    yield return "1";
                    break;
                case "seconds":
                    yield return "0";
                    yield return "5";
                    break;
                case "selector:candidate":
                    foreach (var selector in Runtime.Selection.KernelSelectors.All)
                    {
                        yield return $"{selector.Id}:{selector.Candidates[0]}";
                    }
                    break;
                case var _ when value.Contains('+'):
                    yield return value;
                    foreach (string part in value.Split('+'))
                    {
                        yield return part;
                    }
                    break;
                default:
                    yield return value;
                    break;
            }
        }
    }

    [Fact]
    public void PathValuesKeepTheirCase()
    {
        Assert.Equal(@"D:\Traces\Qwen4.dlrt", DebugKeys.Apply(["route-trace=D:\\Traces\\Qwen4.dlrt"]).RouteTrace);
        Assert.Null(DebugKeys.Apply(["route-trace=OFF"]).RouteTrace);
        Assert.Equal(Gpu.DecodeBound.HitNoWait, DebugKeys.Apply(["decode-bound=hit-nowait"]).DecodeBound);
        Assert.Equal((0, 128), (DebugKeys.Apply(["decode-uploads=0"]).DecodeUploads, DebugKeys.Apply(["decode-uploads-stop=128"]).DecodeUploadsStop));
        Assert.Equal((24, 8, 0), (new DebugOptions().PrefillPassExperts, DebugKeys.Apply(["prefill-pass-experts=8"]).PrefillPassExperts,
            DebugKeys.Apply(["prefill-pass-experts=0"]).PrefillPassExperts));
        Assert.Null(DebugKeys.Apply(["upload-threads=4", "upload-threads=auto"]).UploadThreads);
        Assert.Equal(new UploadThreads(6, 6), DebugKeys.Apply(["upload-threads=6"]).UploadThreads);
        Assert.Equal(new UploadThreads(8, 1), DebugKeys.Apply(["upload-threads=8:1"]).UploadThreads);
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(["upload-threads=0"]));
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(["upload-threads=8:2:1"]));
        Assert.Equal((128d, 0.25d), (new DebugOptions().DecodeAdmitHalfLife, new DebugOptions().DecodeAdmitPromptWeight));
        Assert.Equal(0d, DebugKeys.Apply(["decode-admit=off"]).DecodeAdmitHalfLife);
        Assert.Equal(128d, DebugKeys.Apply(["decode-admit=off", "decode-admit=on"]).DecodeAdmitHalfLife);
        Assert.Equal((64d, 0.25d), (DebugKeys.Apply(["decode-admit=64"]).DecodeAdmitHalfLife, DebugKeys.Apply(["decode-admit=64"]).DecodeAdmitPromptWeight));
        Assert.Equal((256d, 1d), (DebugKeys.Apply(["decode-admit=256:1"]).DecodeAdmitHalfLife, DebugKeys.Apply(["decode-admit=256:1"]).DecodeAdmitPromptWeight));
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(["decode-admit=-5"]));
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(["decode-admit=64:-1"]));
    }

    [Fact]
    public void NamesAreUnique()
    {
        Assert.Equal(DebugKeys.All.Count, DebugKeys.All.Select(k => k.Name).Distinct().Count());
    }
}
