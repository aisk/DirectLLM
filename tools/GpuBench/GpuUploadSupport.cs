using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using SharpGen.Runtime;
using Vortice.Direct3D12;
using Vortice.Direct3D12.Debug;

/// <summary>One way to create a buffer in the D3D12 GPU upload heap. Which of them are valid is not documented.</summary>
internal sealed record UploadForm(string Name, HeapProperties Heap, ResourceFlags Flags, ResourceStates State)
{
    /// <summary>In order of preference: the first is what the engine creates in the default heap.</summary>
    public static readonly UploadForm[] All =
    [
        new("uav-common", new HeapProperties(HeapType.GpuUpload), ResourceFlags.AllowUnorderedAccess, ResourceStates.Common),
        new("plain-common", new HeapProperties(HeapType.GpuUpload), ResourceFlags.None, ResourceStates.Common),
        new("plain-genericread", new HeapProperties(HeapType.GpuUpload), ResourceFlags.None, ResourceStates.GenericRead),
        new("custom-uav-common", new HeapProperties(CpuPageProperty.WriteCombine, MemoryPool.L1),
            ResourceFlags.AllowUnorderedAccess, ResourceStates.Common),
    ];

    public bool Uav => (Flags & ResourceFlags.AllowUnorderedAccess) != 0;
}

/// <summary>What the D3D12 debug layer said, by check. Warnings and worse are problems; the rest (object creation) is
/// only counted.</summary>
internal sealed partial class DebugLog
{
    private readonly List<string> _problems = [];
    private readonly Dictionary<string, int> _notes = [];

    /// <summary>Problems so far: pass it to <see cref="Since"/>.</summary>
    public int Mark => _problems.Count;

    public int Notes => _notes.Values.Sum();

    /// <summary>Distinct lines without addresses, with their counts.</summary>
    public IEnumerable<(string Text, int Count)> DistinctNotes => _notes.Select(n => (n.Key, n.Value));

    public (string Text, int Count)[] Since(int mark) =>
        _problems.Skip(mark).GroupBy(Normalize).Select(g => (g.Key, g.Count())).ToArray();

    /// <summary>Takes a line of <see cref="GpuDevice"/>: "D3D12 {severity}: {text}".</summary>
    public void Add(string line)
    {
        if (line.StartsWith("D3D12 Info:", StringComparison.Ordinal) ||
            line.StartsWith("D3D12 Message:", StringComparison.Ordinal))
        {
            string key = Normalize(line);
            _notes[key] = _notes.GetValueOrDefault(key) + 1;
        }
        else
        {
            _problems.Add(line);
        }
    }

    private static string Normalize(string line) => Address().Replace(line, "0x*").Trim('\0', ' ', '\n');

    [GeneratedRegex("0x[0-9A-Fa-f]{6,}")]
    private static partial Regex Address();
}

/// <summary>An engine device of its own per check, so a removed one ends only that check, plus what
/// <see cref="GpuDevice"/> does not offer: buffers in the GPU upload heap. They are wrapped in the engine's
/// <see cref="GpuBuffer"/> as <see cref="GpuBufferKind.HostVisible"/>, which is mapped, starts every list in COMMON and
/// binds to every kernel, so the engine's kernels, state tracking and copy queue run on them unchanged.</summary>
internal sealed unsafe class UploadDevice : IDisposable
{
    private const ulong MiB = 1UL << 20, GiB = 1UL << 30;

    private readonly GpuBuffer _anchor;
    private readonly ID3D12InfoQueue? _info;
    private readonly DebugLog _log;

    public GpuDevice Gpu { get; }

    public ID3D12Device Native { get; }

    public UploadDevice(int adapter, bool debugLayer, DebugLog log)
    {
        _log = log;
        Gpu = new GpuDevice(new GpuDeviceOptions
        {
            AdapterIndex = adapter, DebugLayer = debugLayer, DebugMessages = log.Add,
            WaitTimeout = TimeSpan.FromSeconds(20),
            ShaderSourceDirectory = Path.Combine(AppContext.BaseDirectory, "Shaders"),
        });
        _anchor = Gpu.CreateBuffer(16, GpuBufferKind.Device, "anchor");
        Native = _anchor.Resource.GetDevice<ID3D12Device>();
        _info = Gpu.DebugLayerActive ? Native.QueryInterfaceOrNull<ID3D12InfoQueue>() : null;
    }

    /// <summary>Moves the debug layer's stored messages into the log (submissions and waits do it too).</summary>
    public void DrainMessages()
    {
        if (_info is null)
        {
            return;
        }
        ulong count = _info.NumStoredMessages;
        for (ulong i = 0; i < count; i++)
        {
            Message message = _info.GetMessage(i);
            _log.Add($"D3D12 {message.Severity}: [{message.Id}] {message.Description}");
        }
        _info.ClearStoredMessages();
    }

    /// <summary>Creates and maps a buffer of <paramref name="form"/>; null with the failure's code otherwise.</summary>
    public UploadBuffer? TryCreate(UploadForm form, ulong bytes, string name, out string result)
    {
        Result created = Native.CreateCommittedResource(form.Heap, HeapFlags.None,
            ResourceDescription.Buffer(bytes, form.Flags), form.State, out ID3D12Resource? resource);
        if (created.Failure || resource is null)
        {
            result = $"0x{(uint)created.Code:X8}";
            return null;
        }
        try
        {
            resource.Name = name;
            result = "ok";
            return new UploadBuffer(this, new GpuBuffer(Gpu, resource, bytes, GpuBufferKind.HostVisible, name));
        }
        catch (SharpGenException e)
        {
            resource.Dispose();
            result = $"created, Map failed: 0x{(uint)e.ResultCode.Code:X8}";
            return null;
        }
    }

    public UploadBuffer Create(UploadForm form, ulong bytes, string name) =>
        TryCreate(form, bytes, name, out string result) ??
        throw new InvalidOperationException($"{name} ({bytes / MiB} MiB, {form.Name}): {result}");

    /// <summary>Bytes of VRAM the spike may still take: DXGI's budget less the usage and a margin of a tenth of the
    /// budget (at least 1 GiB), and never the last 4 GiB of the system's commit limit, which backs VRAM too.</summary>
    public ulong Room()
    {
        VideoMemoryInfo v = Gpu.QueryVideoMemory();
        // An adapter that reports no budget: half its memory.
        ulong budget = v.LocalBudget > 0 ? v.LocalBudget : Gpu.DedicatedVideoMemory / 2;
        ulong taken = v.LocalUsage + Math.Max(GiB, budget / 10);
        ulong commit = SystemMemory.Query().CommitAvailable;
        return Math.Min(budget > taken ? budget - taken : 0, commit > 4 * GiB ? commit - 4 * GiB : 0);
    }

    /// <summary>Throws when <paramref name="bytes"/> (all a check allocates) do not fit <see cref="Room"/>.</summary>
    public void Need(ulong bytes, string what)
    {
        if (Room() is var room && bytes > room)
        {
            throw new NotEnoughMemoryException($"{what} needs {bytes / MiB} MiB of VRAM; {room / MiB} MiB may be used");
        }
    }

    public void Dispose()
    {
        try
        {
            DrainMessages();
        }
        catch (SharpGenException)
        {
            // A removed device.
        }
        _info?.Dispose();
        Native.Dispose();
        _anchor.Dispose();
        Gpu.Dispose();
    }
}

/// <summary>A check was left out because the memory it needs is not free.</summary>
internal sealed class NotEnoughMemoryException(string message) : Exception(message);

/// <summary>A buffer of <see cref="UploadDevice.TryCreate"/>. Disposing it submits the open list and waits: the
/// engine's own release would subtract it from allocations the engine never counted.</summary>
internal sealed class UploadBuffer(UploadDevice device, GpuBuffer buffer) : IDisposable
{
    private bool _disposed;

    public GpuBuffer Buffer { get; } = buffer;

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        try
        {
            device.Gpu.Flush("upload buffer release");
            device.Gpu.WaitCopy(Buffer.LastCopyFence);
        }
        catch (Exception e) when (e is InvalidOperationException or TimeoutException or SharpGenException or DeviceRemovedException)
        {
            // Lost or hung, and reported where it happened: release anyway.
        }
        Buffer.ReleaseNative();
    }
}

/// <summary>Bit-for-bit comparisons on the GPU (upload_compare.hlsl), each into a result slot of its own.</summary>
internal sealed class GpuComparer : IDisposable
{
    private const ulong ChunkBytes = 64UL << 20; // 16384 thread groups

    private readonly GpuDevice _gpu;
    private readonly GpuBuffer _result;
    private readonly int _slots;

    public GpuComparer(GpuDevice gpu, int slots)
    {
        (_gpu, _slots) = (gpu, slots);
        _result = gpu.CreateBuffer((ulong)slots * 8, GpuBufferKind.Device, "compare-result");
        Reset();
    }

    public void Reset()
    {
        var zero = new uint[_slots * 2];
        for (int i = 0; i < _slots; i++)
        {
            zero[i * 2 + 1] = uint.MaxValue;
        }
        _gpu.Upload(_result, zero.AsSpan());
    }

    /// <summary>Records a comparison of two ranges of equal length, a multiple of 16 bytes. Results of one slot add up
    /// until <see cref="Reset"/>.</summary>
    public void Compare(GpuBufferRange a, GpuBufferRange b, int slot)
    {
        if (a.Length != b.Length || a.Length % 16 != 0)
        {
            throw new ArgumentException($"compare {a} with {b}");
        }
        ComputeKernel kernel = _gpu.GetKernel("upload_compare.hlsl");
        for (ulong at = 0; at < a.Length; at += ChunkBytes)
        {
            ulong n = Math.Min(ChunkBytes, a.Length - at);
            _gpu.Dispatch(kernel, (uint)((n / 16 + 255) / 256), 1, 1, [(uint)(n / 16)], [a.Slice(at, n), b.Slice(at, n)],
                [_result.Slice((ulong)slot * 8, 8)]);
        }
    }

    /// <summary>Submits, waits and returns the differing words of slots [first, first + count) in all, with the first
    /// differing word's index in its comparison.</summary>
    public (long Words, uint First) Read(int first = 0, int count = -1)
    {
        _gpu.Flush("compare");
        uint[] r = _gpu.Readback<uint>(_result, _slots * 2);
        long words = 0;
        uint at = uint.MaxValue;
        for (int i = first; i < first + (count < 0 ? _slots - first : count); i++)
        {
            words += r[i * 2];
            at = Math.Min(at, r[i * 2 + 1]);
        }
        return (words, at);
    }

    public void Dispose() => _result.Dispose();
}

/// <summary>Bytes the CPU copies from: plain memory, or a window of a file mapped read-only.</summary>
internal sealed unsafe class UploadSource : IDisposable
{
    private readonly MemoryMappedFile? _file;
    private readonly long _offset;
    private MemoryMappedViewAccessor? _view;

    public byte* Base { get; private set; }

    public ulong Bytes { get; }

    private UploadSource(ulong bytes, MemoryMappedFile? file, long offset) => (Bytes, _file, _offset) = (bytes, file, offset);

    /// <summary>Plain memory filled with <see cref="Fill"/>.</summary>
    public static UploadSource Ram(ulong bytes, CpuThreadPool pool)
    {
        var source = new UploadSource(bytes, null, 0) { Base = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, 4096) };
        const ulong piece = 1 << 20;
        pool.For((int)(bytes / piece), (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                Fill(new Span<byte>(source.Base + (ulong)i * piece, (int)piece), (ulong)i + 1);
            }
        });
        return source;
    }

    /// <summary>A window from the middle of the file at <paramref name="path"/>, opened read-only, on a view of its own.</summary>
    public static UploadSource File(string path, ulong bytes)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        long length = stream.Length;
        if ((ulong)length < bytes)
        {
            throw new IOException($"{path} has {length >> 20} MiB; the window needs {bytes >> 20}");
        }
        long offset = (length - (long)bytes) / 2 & ~((1L << 20) - 1);
        MemoryMappedFile file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        var source = new UploadSource(bytes, file, offset);
        source.Remap();
        return source;
    }

    /// <summary>Maps the window anew: its pages stay in the page cache, but the first touch of each faults again.</summary>
    public void Remap()
    {
        Unmap();
        _view = _file!.CreateViewAccessor(_offset, (long)Bytes, MemoryMappedFileAccess.Read);
        byte* p = null;
        _view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
        Base = p + _view.PointerOffset;
    }

    private void Unmap()
    {
        if (_view is not null)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
            _view = null;
        }
    }

    /// <summary>Reads every page, so all of them are mapped.</summary>
    public void Touch(CpuThreadPool pool)
    {
        long sum = 0;
        pool.For((int)(Bytes / 4096), (s, e) =>
        {
            long local = 0;
            for (int i = s; i < e; i++)
            {
                local += Base[(ulong)i * 4096];
            }
            Interlocked.Add(ref sum, local);
        });
        GC.KeepAlive(sum);
    }

    /// <summary>Random bytes whose 16-bit words are small finite fp16 values, so any of them can serve as a scale.</summary>
    public static void Fill(Span<byte> bytes, ulong seed)
    {
        ulong x = seed * 0x9E3779B97F4A7C15UL | 1;
        foreach (ref ulong word in MemoryMarshal.Cast<byte, ulong>(bytes))
        {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            word = x & 0x3FFF3FFF3FFF3FFFUL;
        }
    }

    public void Dispose()
    {
        if (_file is null)
        {
            NativeMemory.AlignedFree(Base);
        }
        Unmap();
        _file?.Dispose();
        Base = null;
    }
}
