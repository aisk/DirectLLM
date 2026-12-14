using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

// GpuDevice: Kernel dispatch, the device-owned kernel cache and the shared compute root signature.
internal sealed unsafe partial class GpuDevice
{
    private readonly ID3D12RootSignature _rootSignature;
    private bool _rootSignatureBound;
    private ComputeKernel? _boundKernel;

    // Kernels.
    private readonly Dictionary<string, ComputeKernel> _kernels = new();
    private ShaderCompiler? _compiler;
    private readonly string? _shaderCacheDirectory;
    private readonly string? _shaderSourceDirectory;

    /// <summary>The device's shader compiler (created on first use).</summary>
    public ShaderCompiler Compiler => _compiler ??= new ShaderCompiler(_shaderCacheDirectory, _shaderSourceDirectory);

    /// <summary>Record one dispatch of a custom kernel. SRVs and UAVs are root
    /// raw-buffer descriptors at t0.. and u0..; constants go to b0. The counts
    /// must match what the kernel declares, and every range must cover what the
    /// kernel touches (callers size ranges from the kernel's contract). A buffer
    /// cannot be bound as SRV and UAV in the same dispatch. Transitions and UAV
    /// barriers are inserted automatically.</summary>
    public void Dispatch(ComputeKernel kernel, uint groupsX, uint groupsY, uint groupsZ,
        ReadOnlySpan<uint> constants, ReadOnlySpan<GpuBufferRange> srvs, ReadOnlySpan<GpuBufferRange> uavs)
    {
        ThrowIfLost();
        if (constants.Length != kernel.ConstantCount || srvs.Length != kernel.SrvCount ||
            uavs.Length != kernel.UavCount)
        {
            throw new ArgumentException(
                $"{kernel.Name}: got {constants.Length} constants, {srvs.Length} SRVs, {uavs.Length} UAVs; " +
                $"the kernel declares {kernel.ConstantCount}, {kernel.SrvCount}, {kernel.UavCount}");
        }
        const uint maxGroups = 65535;
        if (groupsX == 0 || groupsY == 0 || groupsZ == 0)
        {
            return;
        }
        if (groupsX > maxGroups || groupsY > maxGroups || groupsZ > maxGroups)
        {
            throw new ArgumentOutOfRangeException(nameof(groupsX),
                $"{kernel.Name}: {groupsX}x{groupsY}x{groupsZ} groups exceeds 65535 per dimension");
        }

        for (int i = 0; i < srvs.Length; i++)
        {
            GpuBufferRange srv = srvs[i];
            CheckBindable(srv, kernel, 't', i);
            if (srv.Buffer.Kind is GpuBufferKind.Readback)
            {
                throw new ArgumentException($"{kernel.Name}: readback buffer {srv.Buffer.Name} cannot be an SRV");
            }
            for (int j = 0; j < uavs.Length; j++)
            {
                if (ReferenceEquals(uavs[j].Buffer, srv.Buffer))
                {
                    throw new ArgumentException(
                        $"{kernel.Name}: {srv.Buffer.Name} is bound as SRV t{i} and UAV u{j}; use separate buffers");
                }
            }
        }
        for (int i = 0; i < uavs.Length; i++)
        {
            CheckBindable(uavs[i], kernel, 'u', i);
            if (uavs[i].Buffer.Kind is GpuBufferKind.Upload or GpuBufferKind.Readback)
            {
                throw new ArgumentException($"{kernel.Name}: {uavs[i].Buffer.Name} cannot be a UAV");
            }
        }

        foreach (GpuBufferRange srv in srvs)
        {
            Require(srv, ResourceStates.NonPixelShaderResource);
        }
        foreach (GpuBufferRange uav in uavs)
        {
            Require(uav, ResourceStates.UnorderedAccess);
        }
        FlushBarriers();

        if (!_rootSignatureBound)
        {
            _list.SetComputeRootSignature(_rootSignature);
            _rootSignatureBound = true;
        }
        if (!ReferenceEquals(_boundKernel, kernel))
        {
            _list.SetPipelineState(kernel.Pipeline);
            _boundKernel = kernel;
        }
        if (kernel.Epoch != _epoch)
        {
            kernel.Epoch = _epoch;
            _touchedKernels.Add(kernel);
        }
        if (constants.Length > 0)
        {
            fixed (uint* data = constants)
            {
                _list.SetComputeRoot32BitConstants(ComputeBinding.ConstantsParameter, (uint)constants.Length, data, 0);
            }
        }
        for (int i = 0; i < srvs.Length; i++)
        {
            _list.SetComputeRootShaderResourceView(ComputeBinding.FirstSrvParameter + (uint)i, srvs[i].GpuAddress);
        }
        for (int i = 0; i < uavs.Length; i++)
        {
            _list.SetComputeRootUnorderedAccessView(ComputeBinding.FirstUavParameter + (uint)i, uavs[i].GpuAddress);
        }
        _list.Dispatch(groupsX, groupsY, groupsZ);
        _recorded = true;
        CommandCount++;
        foreach (GpuBufferRange uav in uavs)
        {
            uav.Buffer.PendingWrites.Add((uav.Offset, uav.Length));
        }
    }

    private static void CheckBindable(GpuBufferRange range, ComputeKernel kernel, char kind, int index)
    {
        if (range.Buffer is not null && !range.Buffer.IsDisposed && (range.Offset & 3) == 0 && range.Length != 0)
        {
            return;
        }
        string slot = $"{kind}{index}";
        if (range.Buffer is null)
        {
            throw new ArgumentException($"{kernel.Name}: {slot} is not bound");
        }
        if (range.Buffer.IsDisposed)
        {
            throw new ObjectDisposedException(range.Buffer.Name);
        }
        if ((range.Offset & 3) != 0 || range.Length == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(range),
                $"{kernel.Name} {slot}: {range} must be 4-byte aligned and non-empty");
        }
    }

    /// <summary>Forget the bound root signature and PSO, e.g. after anything
    /// else (DirectML) recorded into the list.</summary>
    public void InvalidateComputeState()
    {
        _rootSignatureBound = false;
        _boundKernel = null;
    }

    // ---------------------------------------------------------------- kernels

    /// <summary>The device-owned kernel for (file, entry point, defines, profile), compiled
    /// and cached on first use. Do not dispose it.</summary>
    public ComputeKernel GetKernel(string file, IReadOnlyDictionary<string, string>? defines = null,
        string entryPoint = "main", string profile = "cs_6_0")
    {
        ThrowIfLost();
        string key = entryPoint + "|" + profile + "|" + ComputeKernel.DescribeName(file, defines);
        if (!_kernels.TryGetValue(key, out ComputeKernel? kernel))
        {
            kernel = BuildKernel(Compiler, file, defines, entryPoint, profile, null, shared: true);
            _kernels[key] = kernel;
        }
        return kernel;
    }

    internal ComputeKernel BuildKernel(ShaderCompiler compiler, string file,
        IReadOnlyDictionary<string, string>? defines, string entryPoint, string profile, string? name, bool shared)
    {
        ThrowIfLost();
        name ??= ComputeKernel.DescribeName(file, defines);
        CompiledShader shader = compiler.CompileShader(file, entryPoint, profile, defines);
        ID3D12PipelineState pipeline;
        try
        {
            pipeline = CreatePipeline(shader.Bytecode, name);
        }
        catch (SharpGenException exception) when (shader.FromCache)
        {
            // A cached blob the driver rejects: drop it and compile again.
            CheckDeviceRemoved(exception, name);
            ShaderCompiler.Invalidate(shader.CachePath);
            shader = compiler.CompileShader(file, entryPoint, profile, defines, bypassCache: true);
            pipeline = CreatePipeline(shader.Bytecode, name);
        }
        return new ComputeKernel(this, name, pipeline, shader, shared);
    }

    // ---------------------------------------------------------- root signature

    private ID3D12RootSignature CreateComputeRootSignature()
    {
        var parameters = new RootParameter1[1 + ComputeBinding.MaxSrvs + ComputeBinding.MaxUavs];
        parameters[ComputeBinding.ConstantsParameter] = new RootParameter1(
            new RootConstants(0, 0, ComputeBinding.MaxConstants), ShaderVisibility.All);
        for (int i = 0; i < ComputeBinding.MaxSrvs; i++)
        {
            parameters[ComputeBinding.FirstSrvParameter + i] = new RootParameter1(RootParameterType.ShaderResourceView,
                new RootDescriptor1((uint)i, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All);
        }
        for (int i = 0; i < ComputeBinding.MaxUavs; i++)
        {
            parameters[ComputeBinding.FirstUavParameter + i] = new RootParameter1(RootParameterType.UnorderedAccessView,
                new RootDescriptor1((uint)i, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All);
        }
        var description = new RootSignatureDescription1(RootSignatureFlags.None, parameters);
        return _device.CreateRootSignature(new VersionedRootSignatureDescription(description));
    }

    internal ID3D12PipelineState CreatePipeline(ReadOnlyMemory<byte> bytecode, string name)
    {
        ID3D12PipelineState pipeline = _device.CreateComputePipelineState(new ComputePipelineStateDescription
        {
            RootSignature = _rootSignature,
            ComputeShader = bytecode,
        });
        pipeline.Name = name;
        return pipeline;
    }
}

/// <summary>The fixed root signature layout shared by all custom kernels.
/// HLSL side: <c>cbuffer Constants : register(b0)</c> with at most
/// <see cref="MaxConstants"/> dwords, <c>ByteAddressBuffer</c> at t0.. and
/// <c>RWByteAddressBuffer</c> at u0.. (see Shaders/common.hlsl).</summary>
internal static class ComputeBinding
{
    public const int MaxConstants = 16;
    // 16 expert pages + X + slot table (ExpertPages.MaxPages + 2); the root signature is
    // MaxConstants + 2 (MaxSrvs + MaxUavs) = 60 of the 64 dwords D3D12 allows.
    public const int MaxSrvs = 18;
    public const int MaxUavs = 4;
    public const uint ConstantsParameter = 0;
    public const uint FirstSrvParameter = 1;
    public const uint FirstUavParameter = 1 + MaxSrvs;
}
