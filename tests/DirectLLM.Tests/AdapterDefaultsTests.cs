using DirectLLM.Gpu;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The per-hardware-class defaults table: the values every adapter got before it existed, the name and
/// PCI id matching, and the debug keys winning over it.</summary>
public class AdapterDefaultsTests
{
    /// <summary>The values the RX 6800 and every adapter the table does not name got before the table: compute units
    /// 60, 8 frames, 500 us spin, 4 layers per submit, DirectML attention from 1536 keys.</summary>
    private static readonly AdapterValues Before = new(60, 8, 500, 4, 1536);

    [Theory]
    [InlineData("AMD Radeon RX 6800", "1002:73bf:0e3a1002:c3")]
    [InlineData("AMD Radeon RX 6800", null)]
    [InlineData("Some Future GPU", "abcd:1234:00000000:00")]
    [InlineData("Microsoft Basic Render Driver", "unknown")]
    [InlineData("", null)]
    [InlineData(null, null)]
    public void TheRx6800AndUnknownAdaptersKeepTodaysValues(string? name, string? id) =>
        Assert.Equal(Before, AdapterDefaults.For(name, id));

    [Fact]
    public void TheFallbackIsWhatTheOptionsDefaultTo()
    {
        Assert.Equal(Before, AdapterDefaults.Fallback);
        Assert.Equal(Before.DmlAttentionMinKeys, new DmlAttentionOptions().MinKeys);
    }

    /// <summary>The rows of the compute-unit table it replaced (GpuKernels.s_computeUnits), as its test had them.</summary>
    [Theory]
    [InlineData("AMD Radeon RX 6800", 60)]
    [InlineData("AMD Radeon RX 6800 XT", 72)]
    [InlineData("AMD Radeon RX 7900 XTX", 96)]
    [InlineData("NVIDIA GeForce RTX 4070 Ti SUPER", 66)]
    [InlineData("NVIDIA GeForce RTX 4070", 46)]
    [InlineData("NVIDIA GeForce RTX 3060 Ti", 38)]
    [InlineData("Intel(R) Arc(TM) A770 Graphics", 32)]
    [InlineData("Intel Arc A770 Graphics", 32)]
    [InlineData("Some Future GPU", 60)]
    [InlineData("", 60)]
    public void ComputeUnitsComeFromTheAdapterName(string adapter, int units) =>
        Assert.Equal(units, AdapterDefaults.For(adapter).ComputeUnits);

    /// <summary>Every value a hardware class gets from the table: one line per class with a row (a tuning pull
    /// request adds its class here; TheRx6800AndUnknownAdaptersKeepTodaysValues stays as it is).</summary>
    [Theory]
    [InlineData("AMD Radeon RX 6800 XT", "1002:73bf:0e3a1002:c1", 72, 8, 500, 4, 1536)]
    [InlineData("NVIDIA GeForce RTX 4090", "10de:2684:00000000:a1", 128, 8, 500, 4, 1536)]
    public void ClassesGetTheirRows(string name, string id, int computeUnits, int frames, long spin, int layersPerSubmit,
        int dmlMinKeys) =>
        Assert.Equal(new AdapterValues(computeUnits, frames, spin, layersPerSubmit, dmlMinKeys), AdapterDefaults.For(name, id));

    /// <summary>Each key from its most specific row: vendor:device over the longest name over the vendor; a row that
    /// leaves a key null passes it on.</summary>
    [Fact]
    public void EachKeyComesFromTheMostSpecificRowThatSetsIt()
    {
        AdapterRow[] rows =
        [
            new("RX 7900 XT") { ComputeUnits = 84, LayersPerSubmit = 8 },
            new("RX 7900") { ComputeUnits = 1, GpuFrames = 16 },
            new("pci:1002") { FrameSpinMicroseconds = 100, GpuFrames = 4 },
            new("pci:1002:744c") { LayersPerSubmit = 2 },
        ];
        Assert.Equal(new AdapterValues(84, 16, 100, 2, 1536),
            AdapterDefaults.For("AMD Radeon RX 7900 XT", "1002:744c:0e3b1002:cc", rows));
        Assert.Equal(new AdapterValues(84, 16, 100, 8, 1536),
            AdapterDefaults.For("AMD Radeon RX 7900 XT", "1002:7448:00000000:00", rows));
        // Whole words only: "RX 7900 XTX" is not "RX 7900 XT", but it is "RX 7900"; "1002:744c0" is not device 744c.
        Assert.Equal(new AdapterValues(1, 16, 100, 4, 1536), AdapterDefaults.For("AMD Radeon RX 7900 XTX", "1002:744c0", rows));
        Assert.Equal(new AdapterValues(60, 4, 100, 4, 1536), AdapterDefaults.For("AMD Radeon RX 6800", "1002:73bf", rows));
        Assert.Equal(Before, AdapterDefaults.For("NVIDIA GeForce RTX 4090", "10de:2684", rows));
    }

    [Fact]
    public void ADebugKeyWinsOverTheTable()
    {
        TuningOptions t = DebugKeys.Apply(["gpu-frames=3", "gpu-compute-units=12", "dml-attention-min-keys=auto"]);
        Assert.Equal(3, t.GpuFrames);
        Assert.Equal(12, t.GpuComputeUnits);
        Assert.Null(t.DmlAttentionMinKeys);
        Assert.Null(new TuningOptions().GpuLayersPerSubmit);
        var hw = new HardwareInfo { Adapter = "AMD Radeon RX 6800 XT", GpuAvailable = true };
        Assert.Equal(72, hw.Defaults.ComputeUnits);
        Assert.Equal(60, (hw with { GpuAvailable = false }).Defaults.ComputeUnits);
    }
}
