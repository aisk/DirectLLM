using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>Where a buffer lives and who can touch it.</summary>
public enum GpuBufferKind
{
    /// <summary>Video memory (default heap), UAV-capable. Weights, activations, KV.</summary>
    Device,

    /// <summary>System memory, write-combined, GPU-visible (custom heap, L0) and
    /// UAV-capable. Persistently mapped: the CPU writes it, shaders and copies
    /// read it straight across PCIe. The upload path NaiveDiffusion uses.</summary>
    HostVisible,

    /// <summary>Classic UPLOAD heap: persistently mapped, copy source only
    /// (cannot be a UAV, stays in GENERIC_READ).</summary>
    Upload,

    /// <summary>READBACK heap: persistently mapped, copy destination only.</summary>
    Readback,
}

/// <summary>A committed D3D12 buffer with the bookkeeping the device needs:
/// size, kind, current resource state and (for CPU-visible kinds) the
/// persistent mapping. Sizes are rounded to 16 bytes and must stay below
/// 4 GiB: raw-buffer addressing in shaders is 32-bit, and allocations near
/// 4 GiB have removed devices in NaiveDiffusion.</summary>
public sealed unsafe class GpuBuffer : IDisposable
{
    /// <summary>Largest buffer the engine creates (exclusive).</summary>
    public const ulong MaxSize = 1UL << 32;

    internal GpuBuffer(GpuDevice device, ID3D12Resource resource, ulong size, GpuBufferKind kind,
        ResourceStates state, string name)
    {
        Device = device;
        Resource = resource;
        Size = size;
        Kind = kind;
        State = state;
        Name = name;
        GpuAddress = resource.GPUVirtualAddress;
        if (kind != GpuBufferKind.Device)
        {
            MappedPointer = resource.Map<byte>(0);
        }
    }

    public GpuDevice Device { get; }

    public ID3D12Resource Resource { get; }

    /// <summary>Usable size in bytes (as requested, rounded up to 16).</summary>
    public ulong Size { get; }

    public GpuBufferKind Kind { get; }

    public string Name { get; }

    /// <summary>GPU virtual address of byte 0, for root descriptors.</summary>
    public ulong GpuAddress { get; }

    /// <summary>The state the next recorded command will find the buffer in.
    /// Maintained by <see cref="GpuDevice"/>; do not change it directly.</summary>
    public ResourceStates State { get; internal set; }

    /// <summary>The persistent CPU mapping (null for <see cref="GpuBufferKind.Device"/>).</summary>
    public byte* MappedPointer { get; private set; }

    public bool IsDisposed { get; private set; }

    /// <summary>CPU view of a mapped buffer.</summary>
    public Span<byte> AsSpan(ulong offset, int length)
    {
        if (MappedPointer is null)
        {
            throw new InvalidOperationException($"{Name} is not CPU-visible");
        }
        CheckRange(offset, (ulong)length);
        return new Span<byte>(MappedPointer + offset, length);
    }

    internal void CheckRange(ulong offset, ulong length)
    {
        if (offset > Size || length > Size - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset),
                $"range [{offset}, {offset + length}) is outside {Name} ({Size} bytes)");
        }
    }

    /// <summary>A view of this buffer starting at <paramref name="offset"/>
    /// bytes, for binding as a root SRV/UAV.</summary>
    public GpuBufferRange Slice(ulong offset) => new(this, offset);

    public override string ToString() => $"{Name} ({Kind}, {Size} bytes)";

    public void Dispose()
    {
        if (IsDisposed)
        {
            return;
        }
        IsDisposed = true;
        if (MappedPointer is not null)
        {
            Resource.Unmap(0);
            MappedPointer = null;
        }
        Device.OnBufferDisposed(this);
        Resource.Dispose();
    }
}

/// <summary>A buffer plus a byte offset: what a root SRV/UAV points at.
/// The offset must be a multiple of 4 (raw buffer addressing).</summary>
public readonly record struct GpuBufferRange(GpuBuffer Buffer, ulong Offset = 0)
{
    public static implicit operator GpuBufferRange(GpuBuffer buffer) => new(buffer, 0);
}
