using DirectLLM.Gpu;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The per-hardware-class defaults table: the values every adapter got before it existed, the name and
/// PCI id matching, and the debug keys winning over it.</summary>
public class AdapterDefaultsTests
{
    /// <summary>The values the RX 6800 and every adapter the table does not name got before the table: compute units
    /// 60, 500 us spin, 4 layers per submit, DirectML attention from 1536 keys.</summary>
    private static readonly AdapterValues Before = new(60, 500, 4, 1536);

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

    /// <summary>An adapter no row names takes its compute units from the lane counts (S9); a named one keeps its row,
    /// and without plausible lane counts the fallback stays.</summary>
    [Fact]
    public void UnnamedAdaptersTakeTheirComputeUnitsFromTheLanes()
    {
        DeviceCaps Caps(uint vendor, int min, int max, int total) => new()
        {
            VendorId = vendor, WaveOps = true, WaveLaneCountMin = min, WaveLaneCountMax = max, TotalLaneCount = total,
        };
        DeviceCaps rx6800 = Caps(DeviceCaps.Amd, 32, 64, 3840);
        Assert.Equal((60, ComputeUnitsSource.Row), AdapterDefaults.ComputeUnitsOf("AMD Radeon RX 6800", null, rx6800));
        Assert.Equal((12, ComputeUnitsSource.Lanes), AdapterDefaults.ComputeUnitsOf("AMD Radeon(TM) Graphics", null,
            Caps(DeviceCaps.Amd, 32, 64, 768)));
        Assert.Equal((20, ComputeUnitsSource.Lanes), AdapterDefaults.ComputeUnitsOf("NVIDIA GeForce GTX 1080", null,
            Caps(DeviceCaps.Nvidia, 32, 32, 2560)));
        Assert.Equal((128, ComputeUnitsSource.Row), AdapterDefaults.ComputeUnitsOf("NVIDIA GeForce RTX 4090", null,
            Caps(DeviceCaps.Nvidia, 32, 32, 16384)));
        Assert.Equal((60, ComputeUnitsSource.Fallback), AdapterDefaults.ComputeUnitsOf("Some Future GPU", null, null));
        Assert.Equal((60, ComputeUnitsSource.Fallback), AdapterDefaults.ComputeUnitsOf("Some Future GPU", null,
            Caps(0x1234, 32, 32, 32)));
        Assert.Equal(12, AdapterDefaults.For("AMD Radeon(TM) Graphics", caps: Caps(DeviceCaps.Amd, 32, 64, 768)).ComputeUnits);
        Assert.Equal(12, AdapterDefaults.For("AMD Radeon(TM) 780M Graphics").ComputeUnits);
        Assert.Equal(68, AdapterDefaults.For("NVIDIA GeForce RTX 2080 Ti").ComputeUnits);
    }

    /// <summary>Every value a hardware class gets from the table: one line per class with a row (a tuning pull
    /// request adds its class here; TheRx6800AndUnknownAdaptersKeepTodaysValues stays as it is).</summary>
    [Theory]
    [InlineData("AMD Radeon RX 6800 XT", "1002:73bf:0e3a1002:c1", 72, 500, 4, 1536)]
    [InlineData("NVIDIA GeForce RTX 4090", "10de:2684:00000000:a1", 128, 500, 4, 1536)]
    public void ClassesGetTheirRows(string name, string id, int computeUnits, long spin, int layersPerSubmit,
        int dmlMinKeys) =>
        Assert.Equal(new AdapterValues(computeUnits, spin, layersPerSubmit, dmlMinKeys), AdapterDefaults.For(name, id));

    /// <summary>The copy-queue choice each class gets from the table (a tuning pull request adds a line per class whose
    /// row sets CopyQueue).</summary>
    [Theory]
    [InlineData("AMD Radeon RX 6800", "1002:73bf:0e3a1002:c3", false, true)]
    [InlineData("AMD Radeon 780M Graphics", "1002:15bf:00000000:00", true, false)]
    public void ClassesGetTheirCopyQueue(string name, string id, bool uma, bool copyQueue) =>
        Assert.Equal(copyQueue, AdapterDefaults.CopyQueueFor(name, id, new DeviceCaps { Uma = uma }));

    /// <summary>The kernel-path choice each class's row sets for a selector, null for none (the calibration and the
    /// prior decide); a tuning pull request adds a line per Kernels entry.</summary>
    [Theory]
    [InlineData("AMD Radeon RX 6800", "1002:73bf:0e3a1002:c3", "attn-prefill", null)]
    [InlineData("NVIDIA GeForce RTX 4090", "10de:2684:00000000:a1", "gemm-q4k", null)]
    [InlineData("AMD Radeon RX 6800", "1002:73bf:0e3a1002:c3", "int8-gemm-tiles", "split16-long")]
    [InlineData("AMD Radeon RX 6950 XT", "1002:73a5:00000000:c0", "int8-gemm-tiles", "split16-long")]
    [InlineData("AMD Radeon RX 6400", "1002:743f:00000000:c7", "int8-gemm-tiles", "split16-long")]
    [InlineData("AMD Radeon RX 7900 XT", "1002:744c:00000000:cc", "int8-gemm-tiles", null)]
    [InlineData("AMD Radeon RX 9070 XT", "1002:7550:00000000:c0", "int8-gemm-tiles", null)]
    [InlineData("AMD Radeon RX 5700 XT", "1002:731f:00000000:c1", "int8-gemm-tiles", null)]
    [InlineData("AMD Radeon(TM) 680M", "1002:1681:00000000:0a", "int8-gemm-tiles", null)]
    [InlineData("NVIDIA GeForce RTX 4090", "10de:2684:00000000:a1", "int8-gemm-tiles", null)]
    public void ClassesGetTheirKernels(string name, string id, string selector, string? candidate) =>
        Assert.Equal(candidate, AdapterDefaults.KernelFor(selector, name, id));

    /// <summary>Each key from its most specific row: vendor:device over the longest name over the vendor; a row that
    /// leaves a key null passes it on.</summary>
    [Fact]
    public void EachKeyComesFromTheMostSpecificRowThatSetsIt()
    {
        AdapterRow[] rows =
        [
            new("RX 7900 XT") { ComputeUnits = 84, LayersPerSubmit = 8 },
            new("RX 7900") { ComputeUnits = 1, DmlAttentionMinKeys = 2048 },
            new("pci:1002") { FrameSpinMicroseconds = 100, DmlAttentionMinKeys = 1024 },
            new("pci:1002:744c") { LayersPerSubmit = 2 },
        ];
        Assert.Equal(new AdapterValues(84, 100, 2, 2048),
            AdapterDefaults.For("AMD Radeon RX 7900 XT", "1002:744c:0e3b1002:cc", rows));
        Assert.Equal(new AdapterValues(84, 100, 8, 2048),
            AdapterDefaults.For("AMD Radeon RX 7900 XT", "1002:7448:00000000:00", rows));
        // Whole words only: "RX 7900 XTX" is not "RX 7900 XT", but it is "RX 7900"; "1002:744c0" is not device 744c.
        Assert.Equal(new AdapterValues(1, 100, 4, 2048), AdapterDefaults.For("AMD Radeon RX 7900 XTX", "1002:744c0", rows));
        Assert.Equal(new AdapterValues(60, 100, 4, 1024), AdapterDefaults.For("AMD Radeon RX 6800", "1002:73bf", rows));
        Assert.Equal(Before, AdapterDefaults.For("NVIDIA GeForce RTX 4090", "10de:2684", rows));
    }

    [Fact]
    public void ADebugKeyWinsOverTheTable()
    {
        DebugOptions t = DebugKeys.Apply(["gpu-frames=3", "gpu-compute-units=12", "dml-attention-min-keys=auto"]);
        Assert.Equal(3, t.GpuFrames);
        Assert.Equal(12, t.GpuComputeUnits);
        Assert.Null(t.DmlAttentionMinKeys);
        Assert.Null(new DebugOptions().GpuLayersPerSubmit);
        var hw = new HardwareInfo { Adapter = "AMD Radeon RX 6800 XT", GpuAvailable = true };
        Assert.Equal(72, hw.Defaults.ComputeUnits);
        Assert.Equal(60, (hw with { GpuAvailable = false }).Defaults.ComputeUnits);
    }

    /// <summary>copy-queue=auto: on for a discrete GPU, off for an integrated (UMA) or software adapter; a row
    /// overrides either way.</summary>
    [Fact]
    public void TheCopyQueueIsForDiscreteGpus()
    {
        Assert.True(AdapterDefaults.CopyQueueFor("AMD Radeon RX 6800", null, new DeviceCaps()));
        Assert.False(AdapterDefaults.CopyQueueFor("AMD Radeon 780M Graphics", null, new DeviceCaps { Uma = true }));
        Assert.False(AdapterDefaults.CopyQueueFor("Microsoft Basic Render Driver", null, new DeviceCaps { Software = true, Uma = true }));
        AdapterRow[] rows = [new("RX 6800") { CopyQueue = false }, new("Radeon 780M") { CopyQueue = true }];
        Assert.False(AdapterDefaults.CopyQueueFor("AMD Radeon RX 6800", null, new DeviceCaps(), rows));
        Assert.True(AdapterDefaults.CopyQueueFor("AMD Radeon 780M Graphics", null, new DeviceCaps { Uma = true }, rows));
    }
}
