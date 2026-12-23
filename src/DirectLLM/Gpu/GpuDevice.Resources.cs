using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

// GpuDevice: Buffers (creation, deferred release, residency priority) and open-list recording: per-list buffer
// state, automatic transitions and UAV barriers, copies.
internal sealed unsafe partial class GpuDevice
{
    private readonly ID3D12Pageable[] _residencyObject = new ID3D12Pageable[1];
    private readonly ResidencyPriority[] _residencyPriority = new ResidencyPriority[1];

    // Open-list bookkeeping: buffers/kernels with Epoch == _epoch are used by it.
    private ulong _epoch = 1;
    private readonly List<GpuBuffer> _touched = new();
    private readonly List<ComputeKernel> _touchedKernels = new();
    private bool _recorded;
    private readonly List<BarrierDescription> _barriers = new();
    private ResourceBarrier[] _barrierScratch = [];

    // Deferred release: (fence, item); fence == ulong.MaxValue means "the open list".
    // Fence: the compute-queue fence (ulong.MaxValue: the open list's); CopyFence: the copy-queue fence (0: none).
    private readonly List<(ulong Fence, ulong CopyFence, IDisposable Item)> _releases = new();

    private readonly Dictionary<GpuBufferKind, ulong> _allocated = new();

    private readonly struct BarrierDescription(GpuBuffer buffer, ResourceStates before, ResourceStates after, bool uav)
    {
        public readonly GpuBuffer Buffer = buffer;
        public readonly ResourceStates Before = before;
        public readonly ResourceStates After = after;
        public readonly bool Uav = uav;
    }

    internal ulong OpenEpoch => _epoch;

    // ---------------------------------------------------------------- buffers

    /// <summary>Create a committed buffer. Throws for sizes of 4 GiB or more;
    /// <see cref="OutOfVideoMemoryException"/> when the allocation fails.</summary>
    public GpuBuffer CreateBuffer(ulong size, GpuBufferKind kind, string name = "buffer")
    {
        ThrowIfLost();
        if (size == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(size), "buffers cannot be empty");
        }
        ulong rounded = (size + 15) & ~15UL;
        if (rounded >= GpuBuffer.MaxSize)
        {
            throw new ArgumentOutOfRangeException(nameof(size),
                $"{name}: {size} bytes; buffers must stay below 4 GiB (split the tensor)");
        }

        (HeapProperties heap, ResourceFlags flags, ResourceStates state) = kind switch
        {
            GpuBufferKind.Device => (new HeapProperties(HeapType.Default), ResourceFlags.AllowUnorderedAccess,
                ResourceStates.Common),
            GpuBufferKind.HostVisible => (new HeapProperties(CpuPageProperty.WriteCombine, MemoryPool.L0),
                ResourceFlags.AllowUnorderedAccess, ResourceStates.Common),
            GpuBufferKind.Upload => (new HeapProperties(HeapType.Upload), ResourceFlags.None,
                ResourceStates.GenericRead),
            GpuBufferKind.Readback => (new HeapProperties(HeapType.Readback), ResourceFlags.None,
                ResourceStates.CopyDest),
            GpuBufferKind.HostCached when Caps.CacheCoherentUma => (new HeapProperties(CpuPageProperty.WriteBack,
                MemoryPool.L0), ResourceFlags.AllowUnorderedAccess, ResourceStates.Common),
            GpuBufferKind.HostCached => throw new NotSupportedException(
                $"{name}: write-back GPU buffers need a cache-coherent UMA adapter; {AdapterName} is not one"),
            GpuBufferKind.HostReadback => (new HeapProperties(CpuPageProperty.WriteBack, MemoryPool.L0),
                ResourceFlags.AllowUnorderedAccess, ResourceStates.Common),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };

        ID3D12Resource resource;
        try
        {
            resource = _device.CreateCommittedResource(heap, HeapFlags.None,
                ResourceDescription.Buffer(rounded, flags), state);
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception, name);
            throw new OutOfVideoMemoryException(
                $"cannot allocate {name} ({rounded >> 20} MiB, {kind}){DescribeBudget()}", exception);
        }
        resource.Name = name;
        _allocated[kind] = AllocatedBytes(kind) + rounded;
        return new GpuBuffer(this, resource, rounded, kind, name);
    }

    /// <summary>A weight buffer of <paramref name="kind"/> (<see cref="GpuBackend.WeightKind"/>): device memory filled
    /// through staging copies, or a CPU-visible buffer filled in place whose uploads are ordered after the GPU work that
    /// reads it (<see cref="GpuBuffer.OrderedWrites"/>).</summary>
    public GpuBuffer CreateWeightBuffer(ulong size, GpuBufferKind kind, string name)
    {
        if (!WeightBuffers.ShaderVisible(kind))
        {
            throw new ArgumentOutOfRangeException(nameof(kind), kind, "weights must be readable by shaders");
        }
        GpuBuffer b = CreateBuffer(size, kind, name);
        b.OrderedWrites = WeightBuffers.CpuVisible(kind);
        return b;
    }

    /// <summary>Bytes currently held in buffers of one kind created by this device.</summary>
    public ulong AllocatedBytes(GpuBufferKind kind) => _allocated.GetValueOrDefault(kind);

    /// <summary>Bytes of one tile of a reserved resource (D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES).</summary>
    public const ulong TileBytes = 64UL << 10;

    /// <summary>Most bytes of one heap behind a tiled buffer: Windows places each heap in VRAM or system memory on its
    /// own, and the room it needs grows with its size, as for a committed buffer (<see cref="GpuArena.PackedChunkSize"/>).</summary>
    public const ulong TileHeapBytes = GpuArena.PackedChunkSize;

    /// <summary>Whether this device makes tiled buffers (<see cref="CreateTiledBuffer"/>): tiled resources of tier 2 or
    /// more (a read of an unmapped tile returns 0) on an adapter with its own VRAM. Elsewhere the callers create
    /// committed buffers.</summary>
    public bool TiledBuffers => Caps.TiledResourcesTier >= 2 && !Caps.Uma;

    /// <summary>A device buffer of <paramref name="size"/> virtual bytes, a reserved resource whose first
    /// <paramref name="mapped"/> bytes are backed by heaps of at most <see cref="TileHeapBytes"/>
    /// (<see cref="MapTiles"/> grows or shrinks that later). A buffer that grows this way needs no copy and no second
    /// buffer, and each heap needs only the room of a small buffer to be placed in VRAM. Only for work on the compute
    /// queue: the mappings are ordered on it, not on the copy queue. Needs <see cref="TiledBuffers"/>.</summary>
    public GpuBuffer CreateTiledBuffer(ulong size, ulong mapped, string name)
    {
        ThrowIfLost();
        if (!TiledBuffers)
        {
            throw new NotSupportedException($"{name}: {AdapterName} has no tiled buffers");
        }
        ulong rounded = (size + TileBytes - 1) & ~(TileBytes - 1);
        if (size == 0 || rounded >= GpuBuffer.MaxSize)
        {
            throw new ArgumentOutOfRangeException(nameof(size), $"{name}: {size} bytes");
        }
        ID3D12Resource resource;
        try
        {
            resource = _device.CreateReservedResource<ID3D12Resource>(
                ResourceDescription.Buffer(rounded, ResourceFlags.AllowUnorderedAccess), ResourceStates.Common);
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception, name);
            throw new OutOfVideoMemoryException($"cannot reserve {name} ({rounded >> 20} MiB)", exception);
        }
        resource.Name = name;
        var buffer = new GpuBuffer(this, resource, rounded, GpuBufferKind.Device, name) { Heaps = new() };
        try
        {
            MapTiles(buffer, mapped);
        }
        catch
        {
            buffer.ReleaseNative();
            throw;
        }
        return buffer;
    }

    /// <summary>Maps the tiles of <paramref name="buffer"/> (<see cref="CreateTiledBuffer"/>) so that at least its first
    /// <paramref name="bytes"/> are backed: new heaps of at most <see cref="TileHeapBytes"/> for the tiles past the
    /// mapped ones, or the heaps that lie wholly past <paramref name="bytes"/> unmapped and released (once the GPU work
    /// that used them is done). Mapped tiles keep their contents. On failure (<see cref="OutOfVideoMemoryException"/>)
    /// the mapping is unchanged.</summary>
    public void MapTiles(GpuBuffer buffer, ulong bytes)
    {
        ThrowIfLost();
        List<(ID3D12Heap Heap, uint FirstTile, uint Tiles)> heaps = buffer.Heaps
            ?? throw new ArgumentException($"{buffer.Name} is not a tiled buffer");
        uint need = (uint)((Math.Min(bytes, buffer.Size) + TileBytes - 1) / TileBytes);
        uint mapped = (uint)(buffer.MappedBytes / TileBytes);
        if (need > mapped)
        {
            var added = new List<(ID3D12Heap Heap, uint FirstTile, uint Tiles)>();
            uint perHeap = (uint)(TileHeapBytes / TileBytes);
            try
            {
                for (uint first = mapped; first < need; first += perHeap)
                {
                    uint tiles = Math.Min(perHeap, need - first);
                    ID3D12Heap heap = _device.CreateHeap<ID3D12Heap>(new HeapDescription(
                        (ulong)tiles * TileBytes, new HeapProperties(HeapType.Default), 0, HeapFlags.AllowOnlyBuffers));
                    heap.Name = $"{buffer.Name}@{first}";
                    added.Add((heap, first, tiles));
                }
            }
            catch (SharpGenException exception)
            {
                foreach ((ID3D12Heap heap, _, _) in added)
                {
                    heap.Dispose();
                }
                CheckDeviceRemoved(exception, buffer.Name);
                throw new OutOfVideoMemoryException(
                    $"cannot map {buffer.Name} to {(ulong)need * TileBytes >> 20} MiB{DescribeBudget()}", exception);
            }
            foreach ((ID3D12Heap heap, uint first, uint tiles) in added)
            {
                _queue.UpdateTileMappings(buffer.Resource, [new TiledResourceCoordinate(first, 0, 0)],
                    [new TileRegionSize(tiles)], heap, [TileRangeFlags.None], [0], [(int)tiles]);
                heaps.Add((heap, first, tiles));
            }
            _allocated[GpuBufferKind.Device] = AllocatedBytes(GpuBufferKind.Device) + (ulong)(need - mapped) * TileBytes;
            return;
        }
        int keep = heaps.FindIndex(h => h.FirstTile >= need);
        if (keep < 0)
        {
            return;
        }
        // Work recorded in the open list may still read the tiles: it runs before the unmapping only once submitted.
        if (buffer.Epoch == _epoch && _recorded)
        {
            Submit("tile unmapping");
        }
        uint from = heaps[keep].FirstTile;
        _queue.UpdateTileMappings(buffer.Resource, [new TiledResourceCoordinate(from, 0, 0)],
            [new TileRegionSize(mapped - from)], null!, [TileRangeFlags.Null], [0], [(int)(mapped - from)]);
        ulong fence = buffer.LastUseFence;
        foreach ((ID3D12Heap heap, _, _) in heaps.Skip(keep))
        {
            ReleaseLater(heap, fence, PendingCopyFence(buffer));
        }
        heaps.RemoveRange(keep, heaps.Count - keep);
        _allocated[GpuBufferKind.Device] = AllocatedBytes(GpuBufferKind.Device) - (ulong)(mapped - from) * TileBytes;
    }

    internal void ReleaseBuffer(GpuBuffer buffer)
    {
        _allocated[buffer.Kind] = AllocatedBytes(buffer.Kind) - buffer.MappedBytes;
        ulong fence = buffer.Epoch == _epoch ? ulong.MaxValue : buffer.LastUseFence;
        ReleaseLater(new BufferRelease(buffer), fence, PendingCopyFence(buffer));
    }

    private sealed class BufferRelease(GpuBuffer buffer) : IDisposable
    {
        public void Dispose() => buffer.ReleaseNative();
    }

    /// <summary>Dispose <paramref name="item"/> once <paramref name="fence"/> has
    /// completed (ulong.MaxValue = after the open list's submission), and copy-queue fence
    /// <paramref name="copyFence"/> (0: none, <see cref="QueueCopy"/>).</summary>
    internal void ReleaseLater(IDisposable item, ulong fence, ulong copyFence = 0)
    {
        // A removed device runs nothing any more; a device marked lost after a hang (or a simulated loss) may still
        // be executing, so its releases wait for the fence (or Dispose) like before.
        if (_disposed || (_lost && IsRemoved()) ||
            (fence != ulong.MaxValue && fence <= CompletedFenceValue() && copyFence <= CopyCompletedValue()))
        {
            item.Dispose();
            return;
        }
        _releases.Add((fence, copyFence, item));
    }

    private void ReleaseCompleted()
    {
        if (_releases.Count == 0)
        {
            return;
        }
        ulong completed = CompletedFenceValue(), copies = CopyCompletedValue();
        for (int i = _releases.Count - 1; i >= 0; i--)
        {
            if (_releases[i].Fence <= completed && _releases[i].Fence != ulong.MaxValue && _releases[i].CopyFence <= copies)
            {
                IDisposable item = _releases[i].Item;
                _releases.RemoveAt(i);
                item.Dispose();
            }
        }
    }

    /// <summary>The residency priority of elastic buffer <paramref name="index"/> (expert-cache page i):
    /// <c>NORMAL - index</c>, below every other buffer of the engine. Committed UAV buffers default to
    /// <c>HIGH + size / 10 MB</c> (the D3D12 default algorithm), so dense weights, KV and scratch stay above every cache
    /// page and Windows demotes the highest cache page first (docs/design-memory.md 4.5).</summary>
    public static ResidencyPriority ElasticPriority(int index) =>
        (ResidencyPriority)((uint)ResidencyPriority.Normal - (uint)Math.Clamp(index, 0, 0xFFFF));

    /// <summary>Set a residency priority (e.g. high on weights).</summary>
    public void SetResidencyPriority(GpuBuffer buffer, ResidencyPriority priority)
    {
        ThrowIfLost();
        if (_device1 is null)
        {
            return;
        }
        _residencyObject[0] = buffer.Resource;
        _residencyPriority[0] = priority;
        try
        {
            _device1.SetResidencyPriority(1, _residencyObject, _residencyPriority);
        }
        finally
        {
            _residencyObject[0] = null!;
        }
    }

    // -------------------------------------------------------------- recording

    /// <summary>Note that the open list uses <paramref name="buffer"/>: resets its
    /// per-list state on first use in this list.</summary>
    private void Touch(GpuBuffer buffer)
    {
        if (buffer.IsDisposed)
        {
            throw new ObjectDisposedException(buffer.Name);
        }
        if (buffer.Device != this)
        {
            throw new ArgumentException($"{buffer.Name} belongs to another device");
        }
        if (buffer.Epoch != _epoch)
        {
            buffer.Epoch = _epoch;
            buffer.State = buffer.BaseState;
            buffer.PendingWrites.Clear();
            _touched.Add(buffer);
        }
    }

    private GpuBuffer? _disjointWrites;

    /// <summary>The dispatches recorded until the returned scope is disposed write disjoint elements of
    /// <paramref name="range"/> (and do not read them): they run without a UAV barrier between them, after the earlier
    /// writes of the range. The writes stay pending for what follows the scope.</summary>
    public DisjointWriteScope DisjointWrites(GpuBufferRange range)
    {
        if (_disjointWrites is not null)
        {
            throw new InvalidOperationException("disjoint write scopes do not nest");
        }
        Require(range, ResourceStates.UnorderedAccess);
        _disjointWrites = range.Buffer;
        return new DisjointWriteScope(this);
    }

    /// <summary>Ends <see cref="DisjointWrites"/>.</summary>
    internal readonly ref struct DisjointWriteScope(GpuDevice device)
    {
        public void Dispose() => device._disjointWrites = null;
    }

    /// <summary>Queue what <paramref name="range"/> needs before being accessed in
    /// <paramref name="state"/>: implicit promotion from COMMON, a transition, or
    /// a UAV barrier if it overlaps unordered writes.</summary>
    private void Require(GpuBufferRange range, ResourceStates state)
    {
        GpuBuffer buffer = range.Buffer;
        Touch(buffer);
        if (buffer.Kind is GpuBufferKind.Upload or GpuBufferKind.Readback)
        {
            return; // fixed state
        }
        if (state is ResourceStates.UnorderedAccess or ResourceStates.CopyDest)
        {
            OrderWriteAfterCopies(buffer);
            buffer.WriteEpoch = _epoch;
        }
        if (buffer.State == state)
        {
            if (state == ResourceStates.UnorderedAccess && !ReferenceEquals(buffer, _disjointWrites) &&
                OverlapsPending(buffer, range))
            {
                if (!HasUavBarrier(buffer))
                {
                    _barriers.Add(new BarrierDescription(buffer, state, state, uav: true));
                }
                buffer.PendingWrites.Clear();
            }
            return;
        }
        if (buffer.State == ResourceStates.Common)
        {
            // Buffers are promoted implicitly from COMMON to any state.
            buffer.State = state;
            return;
        }
        _barriers.Add(new BarrierDescription(buffer, buffer.State, state, uav: false));
        buffer.State = state;
        buffer.PendingWrites.Clear();
    }

    private bool HasUavBarrier(GpuBuffer buffer)
    {
        foreach (BarrierDescription b in _barriers)
        {
            if (b.Uav && ReferenceEquals(b.Buffer, buffer))
            {
                return true;
            }
        }
        return false;
    }

    private static bool OverlapsPending(GpuBuffer buffer, GpuBufferRange range)
    {
        foreach ((ulong offset, ulong length) in buffer.PendingWrites)
        {
            if (range.Overlaps(offset, length))
            {
                return true;
            }
        }
        return false;
    }

    private void FlushBarriers()
    {
        if (_barriers.Count == 0)
        {
            return;
        }
        if (_barrierScratch.Length < _barriers.Count)
        {
            _barrierScratch = new ResourceBarrier[Math.Max(16, _barriers.Count)];
        }
        Span<ResourceBarrier> barriers = _barrierScratch.AsSpan(0, _barriers.Count);
        for (int i = 0; i < barriers.Length; i++)
        {
            BarrierDescription b = _barriers[i];
            barriers[i] = b.Uav
                ? ResourceBarrier.BarrierUnorderedAccessView(b.Buffer.Resource)
                : ResourceBarrier.BarrierTransition(b.Buffer.Resource, b.Before, b.After);
        }
        _list.ResourceBarrier(barriers);
        _barriers.Clear();
        _recorded = true;
    }

    /// <summary>UAV barrier on one buffer, or on all UAV accesses when null.
    /// Rarely needed: dispatches insert barriers for overlapping writes.</summary>
    public void UavBarrier(GpuBuffer? buffer = null)
    {
        ThrowIfLost();
        _list.ResourceBarrier(ResourceBarrier.BarrierUnorderedAccessView(buffer?.Resource));
        _recorded = true;
        if (buffer is not null)
        {
            Touch(buffer);
            buffer.PendingWrites.Clear();
        }
        else
        {
            foreach (GpuBuffer b in _touched)
            {
                b.PendingWrites.Clear();
            }
        }
    }

    /// <summary>Record a GPU copy between buffers (same byte count on both sides).</summary>
    public void Copy(GpuBufferRange destination, GpuBufferRange source)
    {
        if (destination.Length != source.Length)
        {
            throw new ArgumentException($"copy {source} -> {destination}: lengths differ");
        }
        Copy(destination.Buffer, destination.Offset, source.Buffer, source.Offset, source.Length);
    }

    /// <summary>Record a GPU copy between buffers.</summary>
    public void Copy(GpuBuffer destination, ulong destinationOffset, GpuBuffer source, ulong sourceOffset,
        ulong bytes)
    {
        ThrowIfLost();
        if (bytes == 0)
        {
            return;
        }
        var dst = new GpuBufferRange(destination, destinationOffset, bytes);
        var src = new GpuBufferRange(source, sourceOffset, bytes);
        if (destination.Kind is GpuBufferKind.Upload)
        {
            throw new ArgumentException("an upload buffer cannot be a copy destination");
        }
        if (source.Kind is GpuBufferKind.Readback)
        {
            throw new ArgumentException("a readback buffer cannot be a copy source");
        }
        if (ReferenceEquals(destination, source))
        {
            throw new ArgumentException($"{source.Name}: copies within one buffer are not supported");
        }
        Require(src, ResourceStates.CopySource);
        Require(dst, ResourceStates.CopyDest);
        FlushBarriers();
        _list.CopyBufferRegion(destination.Resource, destinationOffset, source.Resource, sourceOffset, bytes);
        _recorded = true;
        CommandCount++;
    }
}
