using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using Microsoft.Win32.SafeHandles;
using SharpGen.Runtime;
using Vortice.Direct3D12;

/// <summary>The entry point a heap over existing memory is opened with.</summary>
internal enum HeapApi
{
    /// <summary>ID3D12Device3::OpenExistingHeapFromAddress.</summary>
    Address,

    /// <summary>ID3D12Device13::OpenExistingHeapFromAddress1 (an address and a size).</summary>
    AddressSize,

    /// <summary>ID3D12Device3::OpenExistingHeapFromFileMapping.</summary>
    FileMapping,
}

/// <summary>The memory under the heap.</summary>
internal enum HeapBacking
{
    Private,
    PrivateWriteWatch,
    PrivateReadOnly,
    PrivateHalfCommitted,
    PagefileSection,
    FileReadOnly,
    FileWriteCopy,
    FileReadWrite,

    /// <summary>A read-only view of a window of a read-only section of the whole file.</summary>
    ViewReadOnly,

    /// <summary>The same as a copy-on-write view: a write by the CPU or the kernel gets private pages, never the file.</summary>
    ViewCopyOnWrite,
}

/// <summary>One way to open a heap over existing memory. Which of them work is mostly undocumented.</summary>
/// <param name="Offset">Bytes from the region's start to the address given.</param>
/// <param name="Half">Pass half of the region as the size (<see cref="HeapApi.AddressSize"/>).</param>
/// <param name="Extra">Bytes added to the region (or to the size passed, with <paramref name="Half"/>).</param>
/// <param name="Twin">The form over the scratch file that must have opened no more than it was given before this one
/// may touch the model file.</param>
internal sealed record HeapForm(string Name, HeapApi Api, HeapBacking Backing, uint Offset = 0, bool Half = false, uint Extra = 0,
    string? Twin = null)
{
    public static readonly HeapForm[] All =
    [
        new("va", HeapApi.Address, HeapBacking.Private),
        new("va-size", HeapApi.AddressSize, HeapBacking.Private),
        new("va-writewatch", HeapApi.Address, HeapBacking.PrivateWriteWatch),
        new("va-readonly", HeapApi.Address, HeapBacking.PrivateReadOnly),
        new("va-odd-size", HeapApi.Address, HeapBacking.Private, Extra: 4096),
        new("va-half-committed", HeapApi.Address, HeapBacking.PrivateHalfCommitted),
        new("va-inner-address", HeapApi.Address, HeapBacking.Private, Offset: 64 << 10),
        new("va-size-part", HeapApi.AddressSize, HeapBacking.Private, Offset: 64 << 10, Half: true),
        new("va-size-part-4k", HeapApi.AddressSize, HeapBacking.Private, Offset: 4096, Half: true),
        new("va-size-odd", HeapApi.AddressSize, HeapBacking.Private, Half: true, Extra: 4096),
        new("va-size-committed", HeapApi.AddressSize, HeapBacking.PrivateHalfCommitted, Half: true),
        new("pagefile", HeapApi.FileMapping, HeapBacking.PagefileSection),
        new("file", HeapApi.FileMapping, HeapBacking.FileReadOnly),
        new("file-writecopy", HeapApi.FileMapping, HeapBacking.FileWriteCopy),
        new("file-readwrite", HeapApi.FileMapping, HeapBacking.FileReadWrite),
        new("view", HeapApi.Address, HeapBacking.ViewReadOnly),
        new("view-size", HeapApi.AddressSize, HeapBacking.ViewReadOnly),
        new("view-cow", HeapApi.Address, HeapBacking.ViewCopyOnWrite),
        new("view-cow-size", HeapApi.AddressSize, HeapBacking.ViewCopyOnWrite),
        new("model", HeapApi.FileMapping, HeapBacking.FileReadOnly, Twin: "file"),
        new("model-writecopy", HeapApi.FileMapping, HeapBacking.FileWriteCopy, Twin: "file-writecopy"),
        new("model-view", HeapApi.Address, HeapBacking.ViewReadOnly, Twin: "view"),
        new("model-view-size", HeapApi.AddressSize, HeapBacking.ViewReadOnly, Twin: "view-size"),
        new("model-view-cow", HeapApi.Address, HeapBacking.ViewCopyOnWrite, Twin: "view-cow"),
        new("model-view-cow-size", HeapApi.AddressSize, HeapBacking.ViewCopyOnWrite, Twin: "view-cow-size"),
    ];

    /// <summary>Over the user's model file, read-only.</summary>
    public bool Model => Twin is not null;

    public bool FileBacked => Backing >= HeapBacking.FileReadOnly;

    /// <summary>The arena's case: whole regions of private memory the CPU can write.</summary>
    public bool Arena => Backing is HeapBacking.Private or HeapBacking.PrivateWriteWatch && Offset == 0 && !Half && Extra == 0;

    /// <summary>Bytes to allocate for a region of <paramref name="region"/> bytes.</summary>
    public ulong Allocation(ulong region) => Half ? region : region + Extra;

    /// <summary>Bytes of a region of <paramref name="region"/> bytes that hold data from <see cref="Offset"/> on.</summary>
    public ulong DataBytes(ulong region)
    {
        ulong bytes = Backing == HeapBacking.PrivateHalfCommitted || Half ? region / 2 : region;
        return Half ? bytes + Extra : bytes + Extra - Offset;
    }
}

/// <summary>Memory a heap is opened over: a VirtualAlloc region, a section, or a view of a file. Never writes a model
/// file: those are opened with read access only, and no writable section of them is ever made.</summary>
internal sealed unsafe class HeapMemory : IDisposable
{
    private const uint Commit = 0x1000, Reserve = 0x2000, Release = 0x8000, WriteWatch = 0x200000;
    private const uint ReadOnly = 2, ReadWrite = 4, WriteCopy = 8;
    private const uint MapCopy = 1, MapWrite = 2, MapRead = 4;

    private readonly SafeFileHandle? _file;
    private readonly long _offset;
    private byte* _private, _view;

    /// <summary>Bytes of the region.</summary>
    public ulong Bytes { get; }

    /// <summary>The section (zero for private memory).</summary>
    public nint Section { get; private set; }

    /// <summary>The address to open a heap at: the private region or the view; null for a section.</summary>
    public byte* Address { get; private set; }

    /// <summary>The CPU may change the bytes.</summary>
    public bool Writable { get; }

    /// <param name="path">The file of a file-backed <paramref name="backing"/>.</param>
    public HeapMemory(HeapBacking backing, ulong bytes, string? path = null)
    {
        Bytes = bytes;
        Writable = backing is HeapBacking.Private or HeapBacking.PrivateWriteWatch or HeapBacking.PagefileSection or
            HeapBacking.FileReadWrite;
        try
        {
            switch (backing)
            {
                case HeapBacking.Private or HeapBacking.PrivateReadOnly:
                    _private = Checked(VirtualAlloc(null, (nuint)bytes, Reserve | Commit, ReadWrite), "VirtualAlloc");
                    break;
                case HeapBacking.PrivateWriteWatch:
                    _private = Checked(VirtualAlloc(null, (nuint)bytes, Reserve | Commit | WriteWatch, ReadWrite), "VirtualAlloc");
                    break;
                case HeapBacking.PrivateHalfCommitted:
                    _private = Checked(VirtualAlloc(null, (nuint)bytes, Reserve, ReadWrite), "VirtualAlloc");
                    Checked(VirtualAlloc(_private, (nuint)(bytes / 2), Commit, ReadWrite), "VirtualAlloc (commit)");
                    break;
                case HeapBacking.PagefileSection:
                    Section = CreateSection(null, ReadWrite, bytes);
                    break;
                case HeapBacking.FileReadWrite:
                    _file = File.OpenHandle(path!, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete);
                    Section = CreateSection(_file, ReadWrite, bytes);
                    break;
                default:
                    _file = File.OpenHandle(path!, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                    long length = RandomAccess.GetLength(_file);
                    if (length < (long)bytes)
                    {
                        throw new IOException($"{path} has {length >> 20} MiB; the region needs {bytes >> 20}");
                    }
                    if (backing is HeapBacking.ViewReadOnly or HeapBacking.ViewCopyOnWrite)
                    {
                        // A section of the whole file maps nothing by itself; the view is the window.
                        _offset = (length - (long)bytes) / 2 & ~((1L << 20) - 1);
                        Section = CreateSection(_file, ReadOnly, 0);
                        Address = MapView(backing == HeapBacking.ViewReadOnly ? MapRead : MapCopy);
                    }
                    else
                    {
                        // A section starts at the file's start: a prefix of the file.
                        Section = CreateSection(_file, backing == HeapBacking.FileWriteCopy ? WriteCopy : ReadOnly, bytes);
                    }
                    break;
            }
            if (_private is not null)
            {
                Address = _private;
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The bytes as the CPU sees them. For a section the first call maps a view, which is why memory is
    /// measured before it.</summary>
    public byte* Cpu => Address is not null ? Address : _view is not null ? _view : _view = MapView(Writable ? MapWrite : MapRead);

    /// <summary>A second view of the same bytes, whose pages the process has not touched yet.</summary>
    public byte* MapFresh() => MapView(MapRead);

    public static void Unmap(byte* view) => UnmapViewOfFile(view);

    private byte* MapView(uint access) =>
        Checked(MapViewOfFile(Section, access, (uint)(_offset >> 32), (uint)_offset, (nuint)Bytes), "MapViewOfFile");

    /// <summary>Fills the first <paramref name="bytes"/> with a pattern of <paramref name="seed"/>.</summary>
    public void Fill(CpuThreadPool pool, ulong bytes, ulong seed) => Fill(pool, Cpu, bytes, seed);

    public static void Fill(CpuThreadPool pool, byte* to, ulong bytes, ulong seed)
    {
        const ulong piece = 1 << 20;
        pool.For((int)((bytes + piece - 1) / piece), (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                ulong at = (ulong)i * piece;
                UploadSource.Fill(new Span<byte>(to + at, (int)Math.Min(piece, bytes - at)), seed + (ulong)i + 1);
            }
        });
    }

    public void MakeReadOnly()
    {
        if (!VirtualProtect(_private, (nuint)Bytes, ReadOnly, out _))
        {
            throw new Win32Exception();
        }
    }

    /// <summary>Takes the view's pages out of the working set. Clean file pages only: private ones would go to the
    /// page file. False when there is nothing to trim. Documented: VirtualUnlock of pages that are not locked removes
    /// them from the working set.</summary>
    public bool TrimView()
    {
        if (_private is not null || Address is null)
        {
            return false;
        }
        VirtualUnlock(Address, (nuint)Bytes); // fails with ERROR_NOT_LOCKED after trimming
        return true;
    }

    /// <summary>Of up to 256 pages spread over the region: how many the working set holds, and how many it reports
    /// locked. (-1, -1) without an address.</summary>
    public (int Valid, int Locked) SamplePages()
    {
        if (Address is null)
        {
            return (-1, -1);
        }
        const int samples = 256;
        var info = stackalloc WorkingSetEx[samples];
        ulong step = Math.Max(Bytes / samples / 4096, 1) * 4096;
        for (int i = 0; i < samples; i++)
        {
            info[i] = new WorkingSetEx { Address = Address + Math.Min((ulong)i * step, Bytes - 4096) };
        }
        if (!K32QueryWorkingSetEx(GetCurrentProcess(), info, (uint)(samples * sizeof(WorkingSetEx))))
        {
            return (-1, -1);
        }
        int valid = 0, locked = 0;
        for (int i = 0; i < samples; i++)
        {
            bool present = (info[i].Flags & 1) != 0;
            valid += present ? 1 : 0;
            locked += present && (info[i].Flags >> 22 & 1) != 0 ? 1 : 0;
        }
        return (valid, locked);
    }

    /// <summary>Tries to decommit the last 64 KiB and then to release the region, as a shrinking arena would. Nothing
    /// may use the memory afterwards.</summary>
    public (string Decommit, string Release) TryFree()
    {
        string decommit = VirtualFree(_private + Bytes - (64 << 10), 64 << 10, 0x4000) ? "succeeded" : $"error {Marshal.GetLastPInvokeError()}";
        if (!VirtualFree(_private, 0, Release))
        {
            return (decommit, $"error {Marshal.GetLastPInvokeError()}");
        }
        _private = null;
        Address = null;
        return (decommit, "succeeded");
    }

    public void Dispose()
    {
        if (_view is not null)
        {
            UnmapViewOfFile(_view);
            _view = null;
        }
        bool freed = true;
        if (_private is not null)
        {
            freed = VirtualFree(_private, 0, Release);
            _private = null;
        }
        else if (Address is not null)
        {
            freed = UnmapViewOfFile(Address);
        }
        int error = freed ? 0 : Marshal.GetLastPInvokeError();
        Address = null;
        if (Section != 0)
        {
            CloseHandle(Section);
            Section = 0;
        }
        _file?.Dispose();
        if (!freed)
        {
            Console.WriteLine($"WARNING: {Bytes >> 20} MiB could not be freed (error {error}); the check after this step decides whether to stop.");
        }
    }

    private static nint CreateSection(SafeFileHandle? file, uint protection, ulong bytes)
    {
        nint section = CreateFileMappingW(file?.DangerousGetHandle() ?? -1, null, protection, (uint)(bytes >> 32), (uint)bytes, null);
        GC.KeepAlive(file);
        return section != 0 ? section : throw new Win32Exception(Marshal.GetLastPInvokeError(), "CreateFileMapping: " +
            new Win32Exception(Marshal.GetLastPInvokeError()).Message);
    }

    private static byte* Checked(void* p, string what)
    {
        if (p is null)
        {
            int error = Marshal.GetLastPInvokeError();
            throw new Win32Exception(error, $"{what}: {new Win32Exception(error).Message}");
        }
        return (byte*)p;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WorkingSetEx
    {
        public void* Address;
        public ulong Flags;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern void* VirtualAlloc(void* address, nuint size, uint type, uint protect);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool VirtualFree(void* address, nuint size, uint type);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool VirtualProtect(void* address, nuint size, uint protect, out uint old);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool VirtualUnlock(void* address, nuint size);

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern nint CreateFileMappingW(nint file, void* security, uint protect, uint sizeHigh, uint sizeLow, string? name);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern void* MapViewOfFile(nint section, uint access, uint offsetHigh, uint offsetLow, nuint bytes);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool UnmapViewOfFile(void* view);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(nint handle);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentProcess();

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool K32QueryWorkingSetEx(nint process, void* info, uint bytes);
}

/// <summary>A file of random bytes in the scratch directory, written past the page cache so its first read comes from
/// the disk. Windows deletes it when the process ends, however it ends.</summary>
internal sealed unsafe class ScratchFile : IDisposable
{
    private readonly SafeFileHandle _owner;

    public string Path { get; }

    public ulong Bytes { get; }

    public ScratchFile(string directory, ulong bytes, ulong seed, CpuThreadPool pool)
    {
        int block = (int)Math.Min(16UL << 20, bytes);
        Bytes = bytes;
        long free = new DriveInfo(System.IO.Path.GetFullPath(directory)).AvailableFreeSpace;
        if (free < (long)bytes + (4L << 30))
        {
            throw new IOException($"{directory} has {free >> 20} MiB free; the scratch file takes {bytes >> 20} and 4 GiB stay free");
        }
        Path = System.IO.Path.Combine(directory, $"directllm-existing-heap-{Environment.ProcessId}-{seed}.tmp");
        _owner = File.OpenHandle(Path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.ReadWrite | FileShare.Delete, FileOptions.DeleteOnClose);
        byte* buffer = (byte*)NativeMemory.AlignedAlloc((nuint)block, 4096);
        try
        {
            const FileOptions noBuffering = (FileOptions)0x20000000;
            using SafeFileHandle file = File.OpenHandle(Path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete,
                noBuffering | FileOptions.WriteThrough);
            for (ulong at = 0; at < bytes; at += (ulong)block)
            {
                int n = (int)Math.Min((ulong)block, bytes - at);
                HeapMemory.Fill(pool, buffer, (ulong)n, seed * 1_000_000 + at);
                RandomAccess.Write(file, new ReadOnlySpan<byte>(buffer, n), (long)at);
            }
        }
        catch
        {
            _owner.Dispose();
            throw;
        }
        finally
        {
            NativeMemory.AlignedFree(buffer);
        }
    }

    public void Dispose() => _owner.Dispose();
}

/// <summary>The run must end: memory fell under the floor or did not come back.</summary>
internal sealed class UnsafeMemoryException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>Keeps the spike from taking the machine's memory. Every step says how much it opens; it starts only when
/// twice that (and a margin) fits above the floor and the commit limit, so a heap that locks all of its memory, even on
/// top of a copy of it, cannot reach the floor. A thread watches the floor meanwhile, and after a step the memory must
/// come back.</summary>
internal sealed class MemoryGuard : IDisposable
{
    public const ulong MiB = 1UL << 20, GiB = 1UL << 30, MinFloor = 8 * GiB, CommitFloor = 4 * GiB, Margin = 1 * GiB;
    private static readonly TimeSpan ReturnTimeout = TimeSpan.FromSeconds(40);

    private readonly Thread _watch;
    private ulong _start;
    private ulong _lowest = ulong.MaxValue;
    private volatile bool _stop, _breached;

    public ulong Floor { get; }

    public MemoryGuard(ulong floor)
    {
        Floor = Math.Max(floor, MinFloor);
        _start = Settled();
        _watch = new Thread(Watch) { IsBackground = true, Name = "memory-guard", Priority = ThreadPriority.Highest };
        _watch.Start();
    }

    /// <summary>Takes the memory available now as the start of the run: after the first device, whose libraries stay loaded.</summary>
    public void Rebase() => _start = Settled();

    /// <summary>The least physical memory available at any sample, by anybody's doing.</summary>
    public ulong Lowest => Volatile.Read(ref _lowest);

    private void Watch()
    {
        while (!_stop)
        {
            ulong now = SystemMemory.Query().Available;
            if (now < Volatile.Read(ref _lowest))
            {
                Volatile.Write(ref _lowest, now);
            }
            // 0: the query failed, and a run that cannot see its memory must end too.
            _breached |= now < Floor;
            Thread.Sleep(10);
        }
    }

    /// <summary>Called between submissions: ends the run once the floor was reached.</summary>
    public void Check()
    {
        if (_breached)
        {
            throw new UnsafeMemoryException($"available memory fell to {Lowest / MiB} MiB, under the floor of {Floor / MiB} MiB");
        }
    }

    /// <summary>What a step over <paramref name="bytes"/> must find free above the floor.</summary>
    public static ulong Demand(ulong bytes) => 2 * bytes + Margin;

    /// <summary>Throws <see cref="NotEnoughMemoryException"/> when a step over <paramref name="bytes"/> could reach a floor.</summary>
    public void Need(ulong bytes, string what)
    {
        Check();
        SystemMemory.Info m = SystemMemory.Query();
        ulong demand = Demand(bytes);
        if (m.Available < Floor + demand || m.CommitAvailable < CommitFloor + demand)
        {
            throw new NotEnoughMemoryException($"{what} may take {demand / MiB} MiB in the worst case; {m.Available / MiB} MiB of RAM are " +
                $"available and {Floor / MiB} stay free, {m.CommitAvailable / MiB} MiB of commit are available and {CommitFloor / MiB} stay free");
        }
    }

    /// <summary>Available memory, the median of samples over 100 ms.</summary>
    public static ulong Settled()
    {
        var samples = new ulong[11];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = SystemMemory.Query().Available;
            Thread.Sleep(10);
        }
        Array.Sort(samples);
        return samples[samples.Length / 2];
    }

    /// <summary>Runs <paramref name="body"/>, which must release all it opened, and waits for the memory to come back;
    /// ends the run when it does not, whether the body threw or not.</summary>
    public void Step(string name, ulong bytes, Action body)
    {
        Need(bytes, name);
        ulong before = Settled();
        ExceptionDispatchInfo? error = null;
        try
        {
            body();
        }
        catch (Exception e)
        {
            error = ExceptionDispatchInfo.Capture(e);
        }
        GC.Collect();
        GC.WaitForPendingFinalizers();
        // Other programs move this number too (70 MiB on an idle desktop): a step may miss a quarter of its bytes or
        // 192 MiB, the whole run half a GiB. Need and the watched floor protect the machine, not this check.
        ulong tolerance = Math.Max(192 * MiB, bytes / 4);
        var clock = Stopwatch.StartNew();
        ulong now = Settled();
        while (now + tolerance < before || now + 512 * MiB < _start)
        {
            if (clock.Elapsed > ReturnTimeout)
            {
                throw new UnsafeMemoryException($"{name}: {before / MiB} MiB were available before it, {now / MiB} are {ReturnTimeout.TotalSeconds:F0} s " +
                    $"after it was released ({_start / MiB} at the start). Another program may have taken them; nothing larger is tried", error?.SourceException);
            }
            Thread.Sleep(250);
            now = Settled();
        }
        Check();
        error?.Throw();
    }

    public void Dispose()
    {
        _stop = true;
        _watch.Join();
    }
}

/// <summary>A heap opened over a <see cref="HeapMemory"/>. Dispose it, and first the buffers in it, before the memory.</summary>
internal sealed unsafe class ExistingHeap : IDisposable
{
    private readonly UploadDevice _device;

    public ID3D12Heap Heap { get; }

    public HeapDescription Description { get; }

    /// <summary>Bytes both the heap and the memory's data have, in whole placement units.</summary>
    public ulong Usable { get; }

    /// <summary>Milliseconds of the call that opened it.</summary>
    public double OpenMs { get; }

    private ExistingHeap(UploadDevice device, ID3D12Heap heap, ulong data, double ms)
    {
        (_device, Heap, OpenMs) = (device, heap, ms);
        Description = heap.Description;
        Usable = Math.Min(Description.SizeInBytes, data) & ~0xFFFFUL;
    }

    /// <summary>Null, with the HRESULT or what is missing in <paramref name="result"/>, when the call fails.</summary>
    public static ExistingHeap? TryOpen(UploadDevice device, HeapForm form, HeapMemory memory, out string result)
    {
        ulong data = form.DataBytes(memory.Bytes - (form.Half ? 0 : form.Extra));
        ID3D12Heap? heap = null;
        Result hr;
        long start = 0;
        double ms;
        if (form.Api == HeapApi.AddressSize)
        {
            using ID3D12Device13? d = device.Native.QueryInterfaceOrNull<ID3D12Device13>();
            if (d is null)
            {
                result = "no ID3D12Device13 in this Windows";
                return null;
            }
            start = Stopwatch.GetTimestamp();
            try
            {
                nint native = d.OpenExistingHeapFromAddress1((nint)(memory.Address + form.Offset), new PointerUSize(data), typeof(ID3D12Heap).GUID);
                heap = native == 0 ? null : new ID3D12Heap(native);
                hr = Result.Ok;
            }
            catch (SharpGenException e)
            {
                hr = e.ResultCode;
            }
            ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        else
        {
            using ID3D12Device3? d = device.Native.QueryInterfaceOrNull<ID3D12Device3>();
            if (d is null)
            {
                result = "no ID3D12Device3 in this Windows";
                return null;
            }
            start = Stopwatch.GetTimestamp();
            hr = form.Api == HeapApi.FileMapping
                ? d.OpenExistingHeapFromFileMapping(memory.Section, out heap)
                : d.OpenExistingHeapFromAddress((nint)(memory.Address + form.Offset), out heap);
            ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        if (hr.Failure || heap is null)
        {
            result = $"0x{(uint)hr.Code:X8}";
            return null;
        }
        result = "ok";
        return new ExistingHeap(device, heap, data, ms);
    }

    /// <summary>A buffer over the usable part, never mapped: the CPU has the memory itself.</summary>
    public UploadBuffer? TryPlace(ResourceFlags flags, ResourceStates state, out string result)
    {
        Result hr = _device.Native.CreatePlacedResource(Heap, 0, ResourceDescription.Buffer(Usable, flags), state, out ID3D12Resource? resource);
        if (hr.Failure || resource is null)
        {
            result = $"0x{(uint)hr.Code:X8}";
            return null;
        }
        result = "ok";
        // "Device" is the engine's kind for a buffer without a mapping that starts every list in COMMON.
        return new UploadBuffer(_device, new GpuBuffer(_device.Gpu, resource, Usable, GpuBufferKind.Device, "existing"));
    }

    public void Dispose() => Heap.Dispose();
}
