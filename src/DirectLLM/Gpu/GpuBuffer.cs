using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>Where a buffer lives and who can touch it.</summary>
internal enum GpuBufferKind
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

    /// <summary>System memory, write-back (CPU-cached), GPU-visible (custom heap, L0) and UAV-capable, persistently
    /// mapped. Only on cache-coherent UMA adapters (<see cref="DeviceCaps.CacheCoherentUma"/>), where the GPU snoops
    /// the CPU's caches: the CPU writes and reads it at full speed. The direct weight buffers of such adapters
    /// (<see cref="WeightBuffers"/>).</summary>
    HostCached,
}

/// <summary>Where a load puts its weights (the weight arena, resident experts) and how they get there: the choice of
/// the <c>weight-buffers</c> kernel-path selector (<see cref="Runtime.Selection.WeightBufferSelector"/>).</summary>
internal static class WeightBuffers
{
    /// <summary>Whether a buffer of <paramref name="kind"/> has a CPU mapping (filled in place by
    /// <see cref="GpuDevice.Upload(GpuBuffer, ReadOnlySpan{byte}, ulong)"/>, without a staging copy).</summary>
    public static bool CpuVisible(GpuBufferKind kind) => kind != GpuBufferKind.Device;

    /// <summary>Whether shaders can read and write a buffer of <paramref name="kind"/> (a UAV-capable resource).</summary>
    public static bool ShaderVisible(GpuBufferKind kind) =>
        kind is GpuBufferKind.Device or GpuBufferKind.HostVisible or GpuBufferKind.HostCached;

    /// <summary>The kind of a direct weight buffer on a UMA adapter: write-back pages where the adapter is cache
    /// coherent (the CPU fills it at cached speed, the GPU snoops), else write-combined ones (the CPU's writes stream
    /// past its caches, which the GPU does not see).</summary>
    public static GpuBufferKind DirectKind(DeviceCaps caps) =>
        caps.CacheCoherentUma ? GpuBufferKind.HostCached : GpuBufferKind.HostVisible;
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
internal sealed unsafe class GpuBuffer : IDisposable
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

    /// <summary>Copy-queue fence of the last <see cref="GpuDevice.QueueCopy"/> that read or wrote the buffer (0:
    /// none); a release waits for it too.</summary>
    internal ulong LastCopyFence { get; set; }

    /// <summary>A CPU-visible buffer whose uploads are ordered after the GPU work that uses it, as uploads into
    /// device memory are: <see cref="GpuDevice.Upload(GpuBuffer, ReadOnlySpan{byte}, ulong)"/> refuses it while the
    /// open list uses it and waits for its last submission before writing. Set on direct weight buffers; staging
    /// buffers leave the ordering to their owner.</summary>
    public bool OrderedWrites { get; internal set; }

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
internal readonly struct GpuBufferRange : IEquatable<GpuBufferRange>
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
internal sealed class GpuArena : IDisposable
{
    public const ulong Alignment = 256;
    public const ulong TailPadding = 16;
    public const ulong DefaultChunkSize = 1UL << 30;

    private readonly GpuDevice _device;
    private readonly ulong _chunkSize;
    private readonly string _name;
    private readonly List<GpuBuffer> _chunks = new();
    private GpuBuffer? _current;
    private Cursor _cursor;

    /// <param name="kind">The chunks' kind: device memory, or a direct weight buffer kind
    /// (<see cref="GpuDevice.CreateWeightBuffer"/>).</param>
    public GpuArena(GpuDevice device, string name, ulong chunkSize = DefaultChunkSize,
        GpuBufferKind kind = GpuBufferKind.Device)
    {
        _device = device;
        _name = name;
        _chunkSize = chunkSize;
        Kind = kind;
    }

    /// <summary>The kind of the chunks.</summary>
    public GpuBufferKind Kind { get; }

    /// <summary>Bytes the caller still expects to allocate; new chunks are sized
    /// to fit them instead of a whole <c>chunkSize</c> (no waste in the last chunk).</summary>
    public ulong ExpectedBytes
    {
        get => _cursor.Expected;
        set => _cursor.Expected = value;
    }

    /// <summary>Upper bound of the arena bytes <paramref name="bytes"/> will take
    /// (padding plus worst-case alignment), for <see cref="ExpectedBytes"/>.</summary>
    public static ulong Footprint(ulong bytes) => Padded(bytes) + Alignment;

    private static ulong Padded(ulong bytes) => (bytes + TailPadding + 15) & ~15UL;

    /// <summary>Bytes handed out (including alignment and padding).</summary>
    public ulong AllocatedBytes { get; private set; }

    /// <summary>Bytes of device memory reserved by chunks.</summary>
    public ulong ReservedBytes => (ulong)_chunks.Sum(c => (long)c.Size);

    public IReadOnlyList<GpuBuffer> Chunks => _chunks;

    /// <summary>Every allocation so far: its name and the bytes requested, in order (compared with the weight
    /// manifest after loading).</summary>
    public IReadOnlyList<(string Name, ulong Bytes)> Requests => _requests;

    private readonly List<(string Name, ulong Bytes)> _requests = new();

    /// <summary>Allocation state shared by <see cref="Allocate"/> and <see cref="Simulate"/>, so the planner's
    /// estimate follows exactly the same chunking: the unused tail of a chunk when the next tensor does not fit,
    /// and dedicated buffers for oversized tensors (which also count against <see cref="ExpectedBytes"/>).</summary>
    private struct Cursor
    {
        public ulong Expected;
        public ulong Used;
        public ulong ChunkBytes; // size of the current chunk, 0 = none

        /// <summary>Places a request: the bytes of a new buffer to create (0 = it fits the current chunk), whether
        /// that buffer is dedicated to the request, and the offset in the chunk.</summary>
        public (ulong NewBuffer, bool Dedicated, ulong Offset) Place(ulong bytes, ulong chunkSize)
        {
            ulong padded = Padded(bytes);
            ulong expected = Expected; // still includes this request
            Expected = Expected > Footprint(bytes) ? Expected - Footprint(bytes) : 0;
            if (padded > chunkSize)
            {
                return (padded, true, 0);
            }
            ulong offset = (Used + Alignment - 1) & ~(Alignment - 1);
            ulong created = 0;
            if (ChunkBytes == 0 || offset + padded > ChunkBytes)
            {
                ulong size = expected > 0 ? Math.Clamp(expected, padded, chunkSize) : chunkSize;
                created = (size + 15) & ~15UL; // what CreateBuffer rounds to
                ChunkBytes = created;
                offset = 0;
            }
            Used = offset + padded;
            return (created, false, offset);
        }
    }

    /// <summary>Device bytes an arena with <paramref name="chunkSize"/> reserves for these requests, made in this
    /// order with <see cref="ExpectedBytes"/> set to the sum of their <see cref="Footprint"/>s (as
    /// <see cref="GpuModel"/> does): chunks, including the unused tail of each, plus dedicated buffers.</summary>
    public static ulong Simulate(IEnumerable<ulong> requests, ulong chunkSize = DefaultChunkSize)
    {
        ulong[] list = requests as ulong[] ?? requests.ToArray();
        var cursor = new Cursor();
        foreach (ulong r in list)
        {
            cursor.Expected += Footprint(r);
        }
        ulong reserved = 0;
        foreach (ulong r in list)
        {
            (ulong created, bool dedicated, _) = cursor.Place(r, chunkSize);
            reserved += dedicated ? (created + 15) & ~15UL : created;
        }
        return reserved;
    }

    /// <summary>Reserve <paramref name="bytes"/> (plus padding). The returned
    /// range includes the padding.</summary>
    public GpuBufferRange Allocate(ulong bytes, string name)
    {
        Cursor next = _cursor;
        (ulong created, bool dedicated, ulong offset) = next.Place(bytes, _chunkSize);
        ulong padded = Padded(bytes);
        GpuBufferRange range;
        if (dedicated)
        {
            // Oversized tensors get a dedicated buffer.
            GpuBuffer own = _device.CreateWeightBuffer(padded, Kind, $"{_name}:{name}");
            _chunks.Add(own);
            range = own.Slice(0, padded);
        }
        else
        {
            if (created > 0)
            {
                _current = _device.CreateWeightBuffer(created, Kind, $"{_name}#{_chunks.Count}");
                _chunks.Add(_current);
            }
            range = _current!.Slice(offset, padded);
        }
        _cursor = next; // only once the allocation succeeded
        _requests.Add((name, bytes));
        AllocatedBytes += padded;
        return range;
    }

    public void Dispose()
    {
        foreach (GpuBuffer chunk in _chunks)
        {
            chunk.Dispose();
        }
        _chunks.Clear();
        _current = null;
        _cursor = default;
    }
}
