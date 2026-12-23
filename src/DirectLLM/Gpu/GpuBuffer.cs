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

    /// <summary>System memory, write-back (CPU-cached), GPU-visible (custom heap, L0) and UAV-capable, persistently
    /// mapped, on any adapter: the memory of a READBACK heap (ID3D12Device::GetCustomHeapProperties gives the same page
    /// property and pool for it on every architecture), but a shader may write it, which a buffer in a READBACK heap
    /// refuses. Shaders write it and the CPU reads it after the fence, at cached speed. Not for data the GPU reads
    /// often (every read crosses PCIe). No document says how fast or how well a driver runs shader writes to it, so its
    /// one user, the direct decode readback (MoeReadback), is a checked and measured choice.</summary>
    HostReadback,
}

/// <summary>Where a load puts its weights (the weight arena, resident experts) and how they get there: the choice of
/// the <c>weight-buffers</c> kernel-path selector (<see cref="Runtime.Selection.WeightBufferSelector"/>).</summary>
internal static class WeightBuffers
{
    /// <summary>Whether a buffer of <paramref name="kind"/> has a CPU mapping (filled in place by
    /// <see cref="GpuDevice.Upload(GpuBuffer, ReadOnlySpan{byte}, ulong)"/>, without a staging copy).</summary>
    public static bool CpuVisible(GpuBufferKind kind) => kind != GpuBufferKind.Device;

    /// <summary>Whether shaders can read and write weights in a buffer of <paramref name="kind"/> (a UAV-capable
    /// resource; <see cref="GpuBufferKind.HostReadback"/> is one too, but not for weights).</summary>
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

    /// <summary>Fence value of the last submission that wrote the buffer on the compute queue (0 = never): a copy-queue
    /// copy into the buffer runs after it (<see cref="GpuDevice.QueueCopy"/>).</summary>
    internal ulong LastWriteFence { get; set; }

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

    /// <summary>The device epoch of the last list that recorded a write of the buffer.</summary>
    internal ulong WriteEpoch;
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

    /// <summary>The heaps behind a tiled buffer's mapped tiles, in tile order (<see cref="GpuDevice.CreateTiledBuffer"/>);
    /// null for a committed buffer.</summary>
    internal List<(ID3D12Heap Heap, uint FirstTile, uint Tiles)>? Heaps { get; init; }

    /// <summary>Whether the buffer is a reserved resource whose tiles are mapped to heaps as it grows
    /// (<see cref="GpuDevice.MapTiles"/>): <see cref="Size"/> is its virtual size, <see cref="MappedBytes"/> what
    /// holds memory.</summary>
    public bool Tiled => Heaps is not null;

    /// <summary>Bytes of video memory behind the buffer: <see cref="Size"/>, or the mapped tiles of a tiled buffer.</summary>
    public ulong MappedBytes => Heaps is { } heaps
        ? heaps.Count == 0 ? 0 : (ulong)(heaps[^1].FirstTile + heaps[^1].Tiles) * GpuDevice.TileBytes
        : Size;

    /// <summary>Called by the device when the GPU no longer uses the buffer.</summary>
    internal void ReleaseNative()
    {
        if (MappedPointer is not null)
        {
            Resource.Unmap(0);
            MappedPointer = null;
        }
        Resource.Dispose();
        if (Heaps is { } heaps)
        {
            foreach ((ID3D12Heap heap, _, _) in heaps)
            {
                heap.Dispose();
            }
            heaps.Clear();
        }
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

    /// <summary>Most bytes of one buffer of a packed layout (<see cref="Reserve"/>): a request larger than this gets a
    /// buffer of its own. Small because Windows places a buffer in VRAM only while enough is free for its size, and
    /// otherwise puts all of it in system memory, under budget and silently: on the RX 6800 (15.95 GiB) a 1 GiB or
    /// 512 MiB buffer went to system memory with 2,089 MiB free, a 256 MiB one with 1,322, a 128 MiB one with 1,064
    /// and a 64 MiB one with 808, while a 4 MiB buffer was still placed with 628 MiB free (`dllm dev memory --step`,
    /// docs/design-memory.md 2.5). A model's weights in 1 GiB chunks next to a full card lost a whole chunk that way
    /// (Qwen3.5-0.8B beside 13 GiB: 763 MiB of weights in system memory, 17 tok/s).</summary>
    public const ulong PackedChunkSize = 64UL << 20;

    /// <summary>The buffers a packed layout of <paramref name="requests"/> (in this order) creates: consecutive requests
    /// share a buffer of at most <paramref name="chunkSize"/>, sized to exactly what it holds; a larger request gets its
    /// own. Each entry is the buffer's size and, for each request, the buffer it lands in and its offset.</summary>
    public static (List<ulong> Buffers, (int Buffer, ulong Offset)[] Places) Pack(IReadOnlyList<ulong> requests,
        ulong chunkSize = PackedChunkSize)
    {
        var buffers = new List<ulong>();
        var places = new (int, ulong)[requests.Count];
        int open = -1;
        ulong used = 0;
        for (int i = 0; i < requests.Count; i++)
        {
            ulong padded = Padded(requests[i]);
            if (padded > chunkSize)
            {
                places[i] = (buffers.Count, 0);
                buffers.Add((padded + 15) & ~15UL);
                continue;
            }
            ulong offset = (used + Alignment - 1) & ~(Alignment - 1);
            if (open < 0 || offset + padded > chunkSize)
            {
                open = buffers.Count;
                buffers.Add(0);
                offset = 0;
            }
            used = offset + padded;
            buffers[open] = (used + 15) & ~15UL;
            places[i] = (open, offset);
        }
        return (buffers, places);
    }

    /// <summary>Device bytes the packed layout of <paramref name="requests"/> reserves (<see cref="Pack"/>).</summary>
    public static ulong Packed(IReadOnlyList<ulong> requests, ulong chunkSize = PackedChunkSize) =>
        Pack(requests, chunkSize).Buffers.Aggregate(0UL, (s, b) => s + b);

    private List<GpuBuffer?>? _packed;
    private (int Buffer, ulong Offset)[]? _places;
    private IReadOnlyList<ulong>? _packedRequests;
    private int _next;

    /// <summary>Creates every buffer of the packed layout of <paramref name="requests"/> up front, the largest first,
    /// so the buffers that need the most free VRAM to be placed (see <see cref="PackedChunkSize"/>) are created while
    /// the most is free; <see cref="Allocate"/> then hands out the requests in this order. A request that does not
    /// match the layout gets a buffer of its own.</summary>
    public void Reserve(IReadOnlyList<ulong> requests, ulong chunkSize = PackedChunkSize)
    {
        (List<ulong> sizes, (int, ulong)[] places) = Pack(requests, chunkSize);
        var buffers = new GpuBuffer?[sizes.Count];
        foreach (int b in Enumerable.Range(0, sizes.Count).OrderByDescending(b => sizes[b]))
        {
            buffers[b] = _device.CreateWeightBuffer(sizes[b], Kind, $"{_name}#{b}");
            _chunks.Add(buffers[b]!);
        }
        _packed = [.. buffers];
        _places = places;
        _packedRequests = requests;
        _next = 0;
    }

    /// <summary>Reserve <paramref name="bytes"/> (plus padding). The returned
    /// range includes the padding.</summary>
    public GpuBufferRange Allocate(ulong bytes, string name)
    {
        if (_packed is not null)
        {
            return AllocatePacked(bytes, name);
        }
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

    private GpuBufferRange AllocatePacked(ulong bytes, string name)
    {
        ulong padded = Padded(bytes);
        GpuBufferRange range;
        if (_next < _places!.Length && _packedRequests![_next] == bytes)
        {
            (int b, ulong offset) = _places[_next];
            range = _packed![b]!.Slice(offset, padded);
        }
        else
        {
            // Off the layout (another request order than planned): a buffer of its own, and no more layout.
            GpuBuffer own = _device.CreateWeightBuffer(padded, Kind, $"{_name}:{name}");
            _chunks.Add(own);
            range = own.Slice(0, padded);
            _next = _places.Length;
        }
        _next++;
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
        _packed = null;
        _places = null;
        _packedRequests = null;
    }
}
