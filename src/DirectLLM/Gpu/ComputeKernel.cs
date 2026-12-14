using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>A compiled compute shader bound to the device's shared root
/// signature (<see cref="ComputeBinding"/>), with the binding layout it declares
/// (constant dwords, SRV and UAV slots), which <see cref="GpuDevice.Dispatch"/>
/// enforces exactly. Get shared instances from <see cref="GpuDevice.GetKernel"/>
/// (cached per file, entry point and defines, owned by the device) or create
/// private ones with <see cref="Create"/>.</summary>
internal sealed class ComputeKernel : IDisposable
{
    private readonly GpuDevice _device;
    private readonly bool _shared;

    internal ComputeKernel(GpuDevice device, string name, ID3D12PipelineState pipeline, CompiledShader shader,
        bool shared)
    {
        _device = device;
        Name = name;
        Pipeline = pipeline;
        BytecodeSize = shader.Bytecode.Length;
        ConstantCount = shader.ConstantCount;
        SrvCount = shader.SrvCount;
        UavCount = shader.UavCount;
        _shared = shared;
        if (ConstantCount > ComputeBinding.MaxConstants || SrvCount > ComputeBinding.MaxSrvs ||
            UavCount > ComputeBinding.MaxUavs)
        {
            throw new InvalidOperationException(
                $"{name} declares {ConstantCount} constants, {SrvCount} SRVs, {UavCount} UAVs; the root signature " +
                $"allows {ComputeBinding.MaxConstants}/{ComputeBinding.MaxSrvs}/{ComputeBinding.MaxUavs}");
        }
    }

    public string Name { get; }

    public ID3D12PipelineState Pipeline { get; }

    public int BytecodeSize { get; }

    /// <summary>Dwords in <c>cbuffer Constants</c>; dispatches must pass exactly this many.</summary>
    public int ConstantCount { get; }

    /// <summary>SRV slots t0..t(n-1) the shader declares.</summary>
    public int SrvCount { get; }

    /// <summary>UAV slots u0..u(n-1) the shader declares.</summary>
    public int UavCount { get; }

    /// <summary>Fence of the last submission that used the pipeline.</summary>
    internal ulong LastUseFence { get; set; }

    internal ulong Epoch { get; set; }

    /// <summary>Compile (or load from cache) an embedded shader and build a
    /// private PSO the caller disposes. Prefer <see cref="GpuDevice.GetKernel"/>.</summary>
    public static ComputeKernel Create(GpuDevice device, ShaderCompiler compiler, string file,
        IReadOnlyDictionary<string, string>? defines = null, string entryPoint = "main", string profile = "cs_6_0",
        string? name = null) =>
        device.BuildKernel(compiler, file, defines, entryPoint, profile, name, shared: false);

    internal static string DescribeName(string file, IReadOnlyDictionary<string, string>? defines) =>
        defines is null || defines.Count == 0
            ? file
            : $"{file}[{string.Join(',', defines.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => $"{p.Key}={p.Value}"))}]";

    public override string ToString() => Name;

    /// <summary>Releases a private kernel once the GPU is done with it. Kernels
    /// from <see cref="GpuDevice.GetKernel"/> belong to the device: no-op.</summary>
    public void Dispose()
    {
        if (!_shared)
        {
            _device.ReleaseLater(Pipeline, Math.Max(LastUseFence, Epoch == _device.OpenEpoch ? ulong.MaxValue : 0));
        }
    }

    internal void DisposeNow() => Pipeline.Dispose();
}
