using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>A compiled compute shader bound to the device's shared root
/// signature (<see cref="ComputeBinding"/>). Dispatch through
/// <see cref="GpuDevice.Dispatch"/>.</summary>
public sealed class ComputeKernel : IDisposable
{
    private ComputeKernel(string name, ID3D12PipelineState pipeline, int bytecodeSize)
    {
        Name = name;
        Pipeline = pipeline;
        BytecodeSize = bytecodeSize;
    }

    public string Name { get; }

    public ID3D12PipelineState Pipeline { get; }

    public int BytecodeSize { get; }

    /// <summary>Compile (or load from cache) an embedded shader and build its PSO.</summary>
    public static ComputeKernel Create(GpuDevice device, ShaderCompiler compiler, string file,
        IReadOnlyDictionary<string, string>? defines = null, string entryPoint = "main", string profile = "cs_6_0",
        string? name = null)
    {
        byte[] bytecode = compiler.Compile(file, entryPoint, profile, defines);
        name ??= defines is null || defines.Count == 0
            ? file
            : $"{file}[{string.Join(',', defines.OrderBy(p => p.Key).Select(p => $"{p.Key}={p.Value}"))}]";
        return new ComputeKernel(name, device.CreatePipeline(bytecode, name), bytecode.Length);
    }

    public override string ToString() => Name;

    public void Dispose() => Pipeline.Dispose();
}
