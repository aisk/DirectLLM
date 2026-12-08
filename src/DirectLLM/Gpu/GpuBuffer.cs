using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>Where a buffer lives and who can touch it.</summary>
public enum GpuBufferKind
{
    /// <summary>Video memory (default heap), UAV-capable. Weights, activations, KV.</summary>
    Device,

    /// <summary>System memory, write-combined, GPU-visible (custom heap, L0) and
    /// UAV-capable. Persistently mapped: the CPU writes it, shaders and copies
    /// read it straight across PCIe. Slow to read from the CPU (uncached).</summary>
    HostVisible,

    /// <summary>Classic UPLOAD heap: persistently mapped, copy source or SRV only
    /// (cannot be a UAV, stays in GENERIC_READ).</summary>
    Upload,

    /// <summary>READBACK heap: persistently mapped, copy destination only
    /// (stays in COPY_DEST; cannot be bound to a shader).</summary>
    Readback,
}

/// <summary>A committed D3D12 buffer with the bookkeeping the device needs:
/// size, kind, per-command-list state and pending UAV writes, the fence of its
/// last use, and (for CPU-visible kinds) the persistent mapping. Sizes are
/// rounded to 16 bytes and must stay below 4 GiB.
///
/// State model: buffers decay to COMMON at the end of every
/// ExecuteCommandLists and are implicitly promoted from COMMON on first use,
/// so the tracked state only lives for one command list (see
/// <see cref="GpuDevice"/>). Not thread-safe, like the device.</summary>
public sealed unsafe class GpuBuffer : IDisposable
{
    /// <summary>Largest buffer the engine creates (exclusive). Shader addressing is
    /// relative to the bound range, so this only bounds a single allocation.</summary>
    public const ulong MaxSize = 1UL << 32;

    internal GpuBuffer(GpuDevice device, ID3D12Resource resource, ulong size, GpuBufferKind kind, string name)
    {
        Device = device;
        Resource = resource;
        Size = size;
        Kind = kind;
        Name = name;
        GpuAddress = resource.GPUVirtualAddress;
        BaseState = kind switch
        {
            GpuBufferKind.Upload => ResourceStates.GenericRead,
            GpuBufferKind.Readback => ResourceStates.CopyDest,
            _ => ResourceStates.Common,
        };
        State = BaseState;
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

    /// <summary>The persistent CPU mapping (null for <see cref="GpuBufferKind.Device"/>).</summary>
    public byte* MappedPointer { get; private set; }

    public bool IsDisposed { get; private set; }

    /// <summary>Fence value of the last submission that used this buffer (0 = never).</summary>
    public ulong LastUseFence { get; internal set; }

    // ---- per-open-list tracking, owned by GpuDevice (valid while Epoch == device epoch)

    /// <summary>The state every command list starts from (COMMON, or the fixed
    /// state of upload/readback heaps).</summary>
    internal ResourceStates BaseState { get; }

    internal ulong Epoch;
    internal ResourceStates State;

    /// <summary>Byte ranges written through a UAV (or by DirectML) in the open
    /// list since the last barrier on this buffer.</summary>
    internal readonly List<(ulong Offset, ulong Length)> PendingWrites = new();

    /// <summary>CPU view of a mapped buffer. The caller is responsible for not
    /// touching memory the GPU is still using (see <see cref="LastUseFence"/>).</summary>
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

    /// <summary>The rest of the buffer from <paramref name="offset"/>.</summary>
    public GpuBufferRange Slice(ulong offset) => new(this, offset, Size - Math.Min(offset, Size));

    /// <summary><paramref name="length"/> bytes from <paramref name="offset"/>.</summary>
    public GpuBufferRange Slice(ulong offset, ulong length) => new(this, offset, length);

    public override string ToString() => $"{Name} ({Kind}, {Size} bytes)";

    /// <summary>Release the buffer. If a submitted (or still recording) command
    /// list uses it, the native resource is released once that work completes.</summary>
    public void Dispose()
    {
        if (IsDisposed)
        {
            return;
        }
        IsDisposed = true;
        Device.ReleaseBuffer(this);
    }

    /// <summary>Called by the device when the GPU no longer uses the buffer.</summary>
    internal void ReleaseNative()
    {
        if (MappedPointer is not null)
        {
            Resource.Unmap(0);
            MappedPointer = null;
        }
        Resource.Dispose();
    }
}

/// <summary>A byte range of a buffer: what a root SRV/UAV points at, or what a
/// copy reads or writes. Ranges always carry their length, so every binding can
/// be checked against what the kernel will touch. Offsets of shader bindings
/// must be multiples of 4 (raw buffer addressing).</summary>
public readonly struct GpuBufferRange : IEquatable<GpuBufferRange>
{
    public GpuBufferRange(GpuBuffer buffer, ulong offset, ulong length)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        buffer.CheckRange(offset, length);
        Buffer = buffer;
        Offset = offset;
        Length = length;
    }

    public GpuBuffer Buffer { get; }

    public ulong Offset { get; }

    public ulong Length { get; }

    public ulong End => Offset + Length;

    public ulong GpuAddress => Buffer.GpuAddress + Offset;

    public bool IsEmpty => Buffer is null;

    /// <summary>A sub-range relative to this one.</summary>
    public GpuBufferRange Slice(ulong offset, ulong length)
    {
        if (offset > Length || length > Length - offset)
        {
            throw new ArgumentOutOfRangeException(nameof(offset),
                $"[{offset}, {offset + length}) is outside a {Length}-byte range of {Buffer.Name}");
        }
        return new GpuBufferRange(Buffer, Offset + offset, length);
    }

    /// <summary>Throws unless the range holds at least <paramref name="bytes"/> bytes.</summary>
    public GpuBufferRange Require(ulong bytes, string what)
    {
        if (Buffer is null)
        {
            throw new ArgumentException($"{what}: no buffer bound");
        }
        if (Length < bytes)
        {
            throw new ArgumentOutOfRangeException(what,
                $"{what}: needs {bytes} bytes, range of {Buffer.Name} has {Length}");
        }
        return this;
    }

    public bool Overlaps(ulong offset, ulong length) => offset < End && Offset < offset + length;

    public static implicit operator GpuBufferRange(GpuBuffer buffer) => new(buffer, 0, buffer.Size);

    public bool Equals(GpuBufferRange other) =>
        ReferenceEquals(Buffer, other.Buffer) && Offset == other.Offset && Length == other.Length;

    public override bool Equals(object? obj) => obj is GpuBufferRange other && Equals(other);

    public override int GetHashCode() => HashCode.Combine(Buffer, Offset, Length);

    public override string ToString() => Buffer is null ? "(none)" : $"{Buffer.Name}[{Offset}, +{Length})";
}

/// <summary>Bump allocator over large device buffers, for weights loaded once:
/// one committed resource per chunk instead of one per tensor. Every allocation
/// is 256-byte aligned and gets at least <see cref="TailPadding"/> zeroed-or-
/// unused bytes after it inside its range, because some kernels read a few
/// bytes past the last quant block (2-byte aligned Q8_0/Q6_K blocks read with
/// dword loads).</summary>
public sealed class GpuArena : IDisposable
{
    public const ulong Alignment = 256;
    public const ulong TailPadding = 16;

    private readonly GpuDevice _device;
    private readonly ulong _chunkSize;
    private readonly string _name;
    private readonly List<GpuBuffer> _chunks = new();
    private GpuBuffer? _current;
    private ulong _used;

    public GpuArena(GpuDevice device, string name, ulong chunkSize = 1UL << 30)
    {
        _device = device;
        _name = name;
        _chunkSize = chunkSize;
    }

    /// <summary>Bytes the caller still expects to allocate; new chunks are sized
    /// to fit them instead of a whole <c>chunkSize</c> (no waste in the last chunk).</summary>
    public ulong ExpectedBytes { get; set; }

    /// <summary>Upper bound of the arena bytes <paramref name="bytes"/> will take
    /// (padding plus worst-case alignment), for <see cref="ExpectedBytes"/>.</summary>
    public static ulong Footprint(ulong bytes) => ((bytes + TailPadding + 15) & ~15UL) + Alignment;

    /// <summary>Bytes handed out (including alignment and padding).</summary>
    public ulong AllocatedBytes { get; private set; }

    /// <summary>Bytes of device memory reserved by chunks.</summary>
    public ulong ReservedBytes => (ulong)_chunks.Sum(c => (long)c.Size);

    public IReadOnlyList<GpuBuffer> Chunks => _chunks;

    /// <summary>Reserve <paramref name="bytes"/> (plus padding). The returned
    /// range includes the padding.</summary>
    public GpuBufferRange Allocate(ulong bytes, string name)
    {
        ulong padded = (bytes + TailPadding + 15) & ~15UL;
        if (padded > _chunkSize)
        {
            // Oversized tensors get a dedicated buffer.
            GpuBuffer own = _device.CreateBuffer(padded, GpuBufferKind.Device, $"{_name}:{name}");
            _chunks.Add(own);
            AllocatedBytes += padded;
            return own.Slice(0, padded);
        }
        ulong offset = (_used + Alignment - 1) & ~(Alignment - 1);
        if (_current is null || offset + padded > _current.Size)
        {
            ulong size = ExpectedBytes > 0 ? Math.Clamp(ExpectedBytes, padded, _chunkSize) : _chunkSize;
            _current = _device.CreateBuffer(size, GpuBufferKind.Device, $"{_name}#{_chunks.Count}");
            _chunks.Add(_current);
            offset = 0;
        }
        _used = offset + padded;
        AllocatedBytes += padded;
        ExpectedBytes = ExpectedBytes > Footprint(bytes) ? ExpectedBytes - Footprint(bytes) : 0;
        return _current.Slice(offset, padded);
    }

    public void Dispose()
    {
        foreach (GpuBuffer chunk in _chunks)
        {
            chunk.Dispose();
        }
        _chunks.Clear();
        _current = null;
    }
}
