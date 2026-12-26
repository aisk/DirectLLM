using System.Globalization;
using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>A broad hardware class derived from <see cref="DeviceCaps"/>. It orders candidates and picks priors (the
/// value used until a measurement says otherwise); it never decides by itself what a device can run: that is what
/// the feature fields are for.</summary>
internal enum GpuClass
{
    Unknown,

    /// <summary>A software adapter (WARP, the Microsoft Basic Render Driver).</summary>
    Software,

    /// <summary>AMD with selectable wave32 / wave64 (RDNA 1-4).</summary>
    AmdRdna,

    /// <summary>AMD with wave64 only (GCN, Vega and their integrated parts).</summary>
    AmdGcn,

    Nvidia,

    /// <summary>Intel with SIMD8/16/32 chosen per shader by the driver (Xe, Arc, their integrated parts).</summary>
    IntelXe,

    /// <summary>Intel parts older than Xe (Gen9 to Gen11, which emulate the packed int8 dot product), taken to be
    /// those below shader model 6.6, or that report no lane range.</summary>
    Intel,

    Qualcomm,
}

/// <summary>What a D3D12 adapter reports about itself, probed once when the device is created
/// (<see cref="GpuDevice.Caps"/>): the facts kernel-path candidates and their selection depend on. Nothing here is
/// measured; the startup calibration times the candidates these facts allow.
///
/// On the dev machine (2026-12-21): RX 6800 shader model 6.8, lanes 32..64, 3840 lanes in all (60 CUs x 64), not UMA,
/// GPU upload heap supported; WARP shader model 6.8, lanes 4..4, 64 lanes in all, UMA and cache coherent.</summary>
internal sealed record DeviceCaps
{
    public string AdapterName { get; init; } = "unknown adapter";

    public uint VendorId { get; init; }

    public uint DeviceId { get; init; }

    public string DriverVersion { get; init; } = "unknown";

    /// <summary>DXGI_ADAPTER_FLAG_SOFTWARE (WARP).</summary>
    public bool Software { get; init; }

    /// <summary>The highest shader model the device runs, asked up to 6.8 (see <see cref="ProbeShaderModel"/>).</summary>
    public ShaderModel ShaderModel { get; init; } = ShaderModel.Model6_0;

    /// <summary>Wave intrinsics are supported (D3D12_FEATURE_DATA_D3D12_OPTIONS1.WaveOps).</summary>
    public bool WaveOps { get; init; }

    /// <summary>Smallest and largest lane count a wave may have on this device; the driver picks one per shader
    /// unless the shader asks for one with <c>[WaveSize]</c>. 0 when not reported.</summary>
    public int WaveLaneCountMin { get; init; }

    public int WaveLaneCountMax { get; init; }

    /// <summary>Lanes of the whole device (Options1.TotalLaneCount): compute units x lanes per unit on the RX 6800.</summary>
    public int TotalLaneCount { get; init; }

    public bool Native16BitShaderOps { get; init; }

    public bool Int64ShaderOps { get; init; }

    /// <summary>Unified memory architecture: "VRAM" is system memory (an integrated GPU, WARP).</summary>
    public bool Uma { get; init; }

    public bool CacheCoherentUma { get; init; }

    /// <summary>D3D12_RESOURCE_HEAP_TIER (1 or 2).</summary>
    public int ResourceHeapTier { get; init; }

    /// <summary>D3D12_TILED_RESOURCES_TIER (0 = not supported). From tier 2 a read of an unmapped tile returns 0
    /// (<see cref="GpuDevice.TiledBuffers"/>).</summary>
    public int TiledResourcesTier { get; init; }

    /// <summary>The CPU can write VRAM directly through a GPU upload heap (resizable BAR, Options16).</summary>
    public bool GpuUploadHeap { get; init; }

    /// <summary>Copy queues have timestamp queries (Options3.CopyQueueTimestampQueriesSupported).</summary>
    public bool CopyQueueTimestamps { get; init; }

    /// <summary>D3D12_WAVE_MMA_TIER (Options9; 0 = not supported). Preview drivers only so far.</summary>
    public int WaveMmaTier { get; init; }

    /// <summary>File version of the DirectML.dll next to the engine, or null when there is none.</summary>
    public string? DirectMLVersion { get; init; }

    /// <summary>Highest DirectML feature level of the device's DirectML device ("6.4"), or null when the device was
    /// created without DirectML.</summary>
    public string? DirectMLFeatureLevel { get; init; }

    /// <summary>The names of the metacommands the driver offers (ID3D12Device5::EnumerateMetaCommands), comma
    /// separated, or null when not probed: the vendor-optimized operators DirectML may run, e.g. a GEMM on matrix
    /// units. Which of them a DirectML GEMM uses shows in the <c>dml-gemm</c> kernel paths' timings with and without
    /// metacommands (the candidates dml and dml-nometa).</summary>
    public string? MetaCommands { get; init; }

    /// <summary>How many metacommands <see cref="MetaCommands"/> names.</summary>
    public int MetaCommandCount => string.IsNullOrEmpty(MetaCommands) ? 0 : MetaCommands.Split(", ").Length;

    /// <summary>The shader model <c>[WaveSize]</c> needs.</summary>
    public const ShaderModel WaveSizeShaderModel = ShaderModel.Model6_6;

    /// <summary>The vendor ids DXGI reports.</summary>
    public const uint Amd = 0x1002, Nvidia = 0x10DE, Intel = 0x8086, Microsoft = 0x1414, Qualcomm = 0x5143;

    /// <summary>Whether a kernel compiled with <c>[WaveSize(lanes)]</c> runs here: shader model 6.6 or later and
    /// <paramref name="lanes"/> inside the device's lane range.</summary>
    public bool SupportsWaveSize(int lanes) =>
        WaveOps && ShaderModel >= WaveSizeShaderModel && WaveLaneCountMin > 0 &&
        WaveLaneCountMin <= lanes && lanes <= WaveLaneCountMax;

    /// <summary>Compute units derived from the lane counts: TotalLaneCount over the lanes of one unit, or null when
    /// that is not between 2 and 512. A unit has 64 lanes on AMD (a GCN or RDNA CU: 3840 / 64 = 60 on the RX 6800,
    /// verified), 128 on NVIDIA (an SM of Maxwell, Pascal and Ampere onwards; the driver reports the CUDA cores, 2560
    /// on a GTX 1080 = 20 SMs x 128; Turing's SMs have 64, so a Turing card without a table row reads half its SMs)
    /// and 128 on Intel Xe (an Xe core: 16 vector engines x 8 lanes, or 8 x 16 on Xe2; unverified); other vendors
    /// divide by the widest wave.
    /// Intel parts have at most 32 Xe cores (Arc A770), so an Intel count above 64 means the lanes are counted another
    /// way and is not used.</summary>
    public int? DerivedComputeUnits =>
        LanesPerUnit is > 0 and var lanes && TotalLaneCount / lanes is var units and >= 2 and <= 512 &&
        (VendorId != Intel || units <= 64) ? units : null;

    /// <summary>Lanes of one compute unit for <see cref="DerivedComputeUnits"/>; 0 when not known.</summary>
    private int LanesPerUnit => VendorId switch
    {
        Amd => 64,
        Nvidia or Intel => 128,
        _ => WaveLaneCountMax,
    };

    /// <summary>The hardware class of this adapter, from the vendor id, the lane range and, on Intel, the shader
    /// model.</summary>
    public GpuClass Class => Software || VendorId == Microsoft ? GpuClass.Software : VendorId switch
    {
        Amd => WaveLaneCountMin is > 0 and <= 32 ? GpuClass.AmdRdna : GpuClass.AmdGcn,
        Nvidia => GpuClass.Nvidia,
        // The lane range does not tell them apart: a UHD Graphics 630 (Gen9.5) reports 16..16 and shader model 6.5.
        Intel => WaveLaneCountMin is > 0 and <= 16 && ShaderModel >= ShaderModel.Model6_6 ? GpuClass.IntelXe : GpuClass.Intel,
        Qualcomm => GpuClass.Qualcomm,
        _ => GpuClass.Unknown,
    };

    /// <summary>"6.8" for <see cref="ShaderModel.Model6_8"/>.</summary>
    public static string ShaderModelText(ShaderModel model) =>
        string.Create(CultureInfo.InvariantCulture, $"{(int)model >> 4}.{(int)model & 0xF}");

    /// <summary>One line for <c>dllm plan</c> and logs.</summary>
    public string Describe()
    {
        var parts = new List<string>
        {
            $"{Class}",
            $"SM {ShaderModelText(ShaderModel)}",
            WaveOps ? $"lanes {WaveLaneCountMin}..{WaveLaneCountMax}" : "no wave ops",
            $"{TotalLaneCount} lanes in all" + (DerivedComputeUnits is int cu ? $" ({cu} units)" : ""),
        };
        if (Uma)
        {
            parts.Add(CacheCoherentUma ? "UMA (cache coherent)" : "UMA");
        }
        if (GpuUploadHeap)
        {
            parts.Add("GPU upload heap");
        }
        if (Native16BitShaderOps)
        {
            parts.Add("16-bit ops");
        }
        if (WaveMmaTier > 0)
        {
            parts.Add($"wave MMA tier {WaveMmaTier}");
        }
        parts.Add($"heap tier {ResourceHeapTier}");
        parts.Add(DirectMLFeatureLevel is { } level ? $"DirectML {DirectMLVersion ?? "?"} (feature level {level})"
            : $"DirectML {DirectMLVersion ?? "none"}");
        if (MetaCommands is not null)
        {
            parts.Add($"{MetaCommandCount} metacommands");
        }
        return string.Join(", ", parts);
    }

    /// <summary>The highest shader model of <paramref name="device"/>, asking for 6.8 first: a runtime that does not
    /// know a model fails the query (Vortice then answers 5.1), so the request steps down until one succeeds.</summary>
    internal static ShaderModel ProbeShaderModel(ID3D12Device device)
    {
        foreach (ShaderModel ask in (ReadOnlySpan<ShaderModel>)
                 [ShaderModel.Model6_8, ShaderModel.Model6_7, ShaderModel.Model6_6, ShaderModel.Model6_5,
                  ShaderModel.Model6_4, ShaderModel.Model6_3, ShaderModel.Model6_2, ShaderModel.Model6_1])
        {
            var data = new FeatureDataShaderModel { HighestShaderModel = ask };
            if (device.CheckFeatureSupport(Feature.ShaderModel, ref data))
            {
                return data.HighestShaderModel;
            }
        }
        return ShaderModel.Model6_0;
    }

    /// <summary>Reads the feature data of <paramref name="device"/>. Every query that fails (an older runtime that
    /// does not know a feature) leaves its fields at their defaults.</summary>
    internal static DeviceCaps Probe(ID3D12Device device, string adapterName, uint vendorId, uint deviceId,
        string driverVersion, bool software)
    {
        var options = new FeatureDataD3D12Options();
        var options1 = new FeatureDataD3D12Options1();
        var options3 = new FeatureDataD3D12Options3();
        var options4 = new FeatureDataD3D12Options4();
        var options9 = new FeatureDataD3D12Options9();
        var options16 = new FeatureDataD3D12Options16();
        var architecture = new FeatureDataArchitecture();
        bool Query<T>(Feature feature, ref T data) where T : unmanaged
        {
            try
            {
                return device.CheckFeatureSupport(feature, ref data);
            }
            catch (SharpGenException)
            {
                return false;
            }
        }
        Query(Feature.Options, ref options);
        Query(Feature.Options1, ref options1);
        Query(Feature.Options3, ref options3);
        Query(Feature.Options4, ref options4);
        Query(Feature.Options9, ref options9);
        Query(Feature.Options16, ref options16);
        Query(Feature.Architecture, ref architecture);
        return new DeviceCaps
        {
            AdapterName = adapterName,
            VendorId = vendorId,
            DeviceId = deviceId,
            DriverVersion = driverVersion,
            Software = software,
            ShaderModel = ProbeShaderModel(device),
            WaveOps = options1.WaveOps,
            WaveLaneCountMin = (int)options1.WaveLaneCountMin,
            WaveLaneCountMax = (int)options1.WaveLaneCountMax,
            TotalLaneCount = (int)options1.TotalLaneCount,
            Int64ShaderOps = options1.Int64ShaderOps,
            Native16BitShaderOps = options4.Native16BitShaderOpsSupported,
            WaveMmaTier = (int)options9.WaveMMATier,
            CopyQueueTimestamps = options3.CopyQueueTimestampQueriesSupported,
            GpuUploadHeap = options16.GPUUploadHeapSupported,
            ResourceHeapTier = (int)options.ResourceHeapTier,
            TiledResourcesTier = (int)options.TiledResourcesTier,
            Uma = architecture.Uma,
            CacheCoherentUma = architecture.CacheCoherentUMA,
            DirectMLVersion = DirectMLInfo.Version is "none" ? null : DirectMLInfo.Version,
        };
    }
}
