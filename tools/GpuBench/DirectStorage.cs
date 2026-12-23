using System.Runtime.InteropServices;
using Vortice.Direct3D12;

/// <summary>What the disk-upload spike needs of DirectStorage 1.4, written by hand from the MIT-licensed dstorage.h of
/// SDK 1.4.0 (DSTORAGE_SDK_VERSION 400): Vortice.DirectStorage stops at 1.2, and CreateQueue1 (no VRAM for decompression)
/// and EnqueueRequests (requests that wait for a fence) are newer. The runtime is loaded at run time; without its DLLs
/// <see cref="TryLoad"/> says why and nothing else here may be used. Telemetry is switched off.</summary>
internal static unsafe class DirectStorage
{
    public const int RequestTooLarge = unchecked((int)0x89240008);

    private static readonly Guid FactoryId = new("1e0da17e-b6d9-4c17-91b0-e57ae9bda12e"); // IDStorageFactory1
    private static readonly Guid FileId = new("5de95e7b-955a-4868-a73c-243b29f4b8da");
    private static readonly Guid StatusId = new("82397587-7cd5-453b-a02e-31379bd64656");
    private static readonly Guid QueueId = new("deb54c52-eca8-46b3-82a7-031b72262653"); // IDStorageQueue3

    private static nint s_factory;
    private static string? s_missing;

    // IDStorageFactory1: 3 CreateQueue, 4 OpenFile, 5 CreateStatusArray, 6 SetDebugFlags, 7 SetStagingBufferSize,
    // 8 CreateQueue1.

    /// <summary>Loads the runtime and its factory once. False, with the reason, when a DLL is missing or a call fails.</summary>
    public static bool TryLoad(out string why)
    {
        if (s_factory == 0 && s_missing is null)
        {
            s_missing = Load();
        }
        why = s_missing ?? "";
        return s_factory != 0;
    }

    private static string? Load()
    {
        // dstorage.dll looks for its core beside the executable, which may be dotnet.exe: load the core first.
        if (!NativeLibrary.TryLoad(Path.Combine(AppContext.BaseDirectory, "dstoragecore.dll"), out _))
        {
            return "dstoragecore.dll is not beside the program or does not load";
        }
        if (!NativeLibrary.TryLoad(Path.Combine(AppContext.BaseDirectory, "dstorage.dll"), out nint library))
        {
            return "dstorage.dll is not beside the program or does not load";
        }
        if (!NativeLibrary.TryGetExport(library, "DStorageSetConfiguration1", out nint configure) ||
            !NativeLibrary.TryGetExport(library, "DStorageGetFactory", out nint getFactory))
        {
            return "dstorage.dll is older than 1.2";
        }
        var configuration = new Configuration1 { DisableTelemetry = 1 };
        int hr = ((delegate* unmanaged[Stdcall]<Configuration1*, int>)configure)(&configuration);
        if (hr < 0)
        {
            return $"DStorageSetConfiguration1: 0x{(uint)hr:X8}"; // never run it with telemetry
        }
        Guid id = FactoryId;
        nint factory = 0;
        hr = ((delegate* unmanaged[Stdcall]<Guid*, nint*, int>)getFactory)(&id, &factory);
        if (hr < 0)
        {
            return $"DStorageGetFactory: 0x{(uint)hr:X8}";
        }
        s_factory = factory;
        return null;
    }

    private static void** Table(nint instance) => *(void***)instance;

    private static void Check(int hr, string what)
    {
        if (hr < 0)
        {
            throw new DirectStorageException(what, hr);
        }
    }

    private static void Release(ref nint instance)
    {
        if (instance != 0)
        {
            ((delegate* unmanaged[Stdcall]<nint, uint>)Table(instance)[2])(instance);
            instance = 0;
        }
    }

    private static uint s_staging;

    /// <summary>Sets the bytes of a staging buffer, once per process and before the first queue. The runtime also takes a
    /// call later on, when it has no queue and no file (dstorageerr.h), but a queue made after such a call sometimes
    /// delivered zeros without an error on a busy machine (docs/decisions.md), so another size is refused here.</summary>
    public static void UseStaging(uint bytes)
    {
        if (s_staging == 0)
        {
            Check(SetStagingBufferSize(bytes), "SetStagingBufferSize");
            s_staging = bytes;
        }
        else if (s_staging != bytes)
        {
            throw new InvalidOperationException($"DirectStorage: the staging size is {s_staging} bytes for the life of the process");
        }
    }

    /// <summary>The bare call, for the checks that show what it does; everything else uses <see cref="UseStaging"/>.
    /// Returns the HRESULT.</summary>
    public static int SetStagingBufferSize(uint bytes) =>
        ((delegate* unmanaged[Stdcall]<nint, uint, int>)Table(s_factory)[7])(s_factory, bytes);

    /// <summary>A file opened by the runtime (read-only, unbuffered).</summary>
    public sealed class StorageFile : IDisposable
    {
        private nint _native;

        public nint Native => _native;

        public StorageFile(string path)
        {
            Guid id = FileId;
            fixed (char* p = path)
            fixed (nint* native = &_native)
            {
                Check(((delegate* unmanaged[Stdcall]<nint, char*, Guid*, nint*, int>)Table(s_factory)[4])(s_factory, p, &id, native),
                    $"OpenFile {path}");
            }
        }

        /// <summary>IDStorageFile::Close: requests that name the file afterwards fail.</summary>
        public void Close() => ((delegate* unmanaged[Stdcall]<nint, void>)Table(_native)[3])(_native);

        public void Dispose() => Release(ref _native);
    }

    /// <summary>One read, uncompressed, into a D3D12 buffer (<see cref="Resource"/>) or into memory.</summary>
    public readonly record struct Read(StorageFile File, long Offset, uint Bytes, ID3D12Resource? Resource, long To, ulong Tag = 0);

    /// <summary>A queue with a file source. <paramref name="device"/> null: only memory destinations.</summary>
    public sealed class Queue : IDisposable
    {
        // IDStorageQueue: 3 EnqueueRequest, 4 EnqueueStatus, 5 EnqueueSignal, 6 Submit, 7 CancelRequestsWithTag, 8 Close,
        // 9 GetErrorEvent, 10 RetrieveErrorRecord, 11 Query; 1: 12 EnqueueSetEvent; 2: 13 GetCompressionSupport;
        // 3: 14 EnqueueRequests.
        private nint _native;
        private nint _status;
        private uint _nextStatus;
        private readonly AutoResetEvent _event = new(false);

        /// <summary>As many entries as a queue may have.</summary>
        public const int Capacity = 0x2000;

        private const uint StatusCount = 1024;

        /// <param name="decompression">CreateQueue, the form before 1.4, which sets decompression up.</param>
        public Queue(ID3D12Device? device, bool decompression = false)
        {
            try
            {
                Guid id = QueueId;
                var desc = new QueueDesc1 { Capacity = Capacity, Device = device?.NativePointer ?? 0 };
                fixed (nint* native = &_native)
                {
                    // QueueDesc1 begins with QueueDesc; its compression format 0 is "none".
                    Check(((delegate* unmanaged[Stdcall]<nint, QueueDesc1*, Guid*, nint*, int>)Table(s_factory)[decompression ? 3 : 8])(
                        s_factory, &desc, &id, native), decompression ? "CreateQueue" : "CreateQueue1");
                }
                id = StatusId;
                fixed (nint* status = &_status)
                {
                    Check(((delegate* unmanaged[Stdcall]<nint, uint, byte*, Guid*, nint*, int>)Table(s_factory)[5])(
                        s_factory, StatusCount, null, &id, status), "CreateStatusArray");
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        private static Request ToRequest(in Read r)
        {
            var q = new Request { DestinationType = (ulong)(r.Resource is null ? 0 : 1) << 1, UncompressedSize = r.Bytes, Tag = r.Tag };
            (q.File, q.FileOffset, q.FileBytes) = (r.File.Native, (ulong)r.Offset, r.Bytes);
            if (r.Resource is null)
            {
                (q.To, q.ToOffset) = ((nint)r.To, r.Bytes); // DSTORAGE_DESTINATION_MEMORY: pointer, UINT32 size
            }
            else
            {
                (q.To, q.ToOffset, q.ToBytes) = (r.Resource.NativePointer, (ulong)r.To, r.Bytes);
            }
            return q;
        }

        public void Enqueue(in Read read)
        {
            Request q = ToRequest(read);
            ((delegate* unmanaged[Stdcall]<nint, Request*, void>)Table(_native)[3])(_native, &q);
        }

        /// <summary>The reads write their destinations only once <paramref name="fence"/> has reached
        /// <paramref name="value"/>.</summary>
        public void EnqueueAfter(ReadOnlySpan<Read> reads, ID3D12Fence fence, ulong value)
        {
            var q = new Request[reads.Length];
            for (int i = 0; i < q.Length; i++)
            {
                q[i] = ToRequest(reads[i]);
            }
            fixed (Request* p = q)
            {
                ((delegate* unmanaged[Stdcall]<nint, Request*, uint, nint, ulong, uint, void>)Table(_native)[14])(
                    _native, p, (uint)q.Length, fence.NativePointer, value, 0);
            }
        }

        /// <summary>Signals <paramref name="fence"/> when every request before it has completed.</summary>
        public void Signal(ID3D12Fence fence, ulong value) =>
            ((delegate* unmanaged[Stdcall]<nint, nint, ulong, void>)Table(_native)[5])(_native, fence.NativePointer, value);

        /// <summary>Marks the end of a batch: <see cref="Wait"/> takes the returned entry. The event comes before the status,
        /// so that nothing of the batch still uses its handle when the status says complete.</summary>
        public uint EndBatch()
        {
            uint index = _nextStatus++ % StatusCount;
            ((delegate* unmanaged[Stdcall]<nint, nint, void>)Table(_native)[12])(_native, _event.SafeWaitHandle.DangerousGetHandle());
            ((delegate* unmanaged[Stdcall]<nint, nint, uint, void>)Table(_native)[4])(_native, _status, index);
            Submit();
            return index;
        }

        public void Submit() => ((delegate* unmanaged[Stdcall]<nint, void>)Table(_native)[6])(_native);

        public void Cancel(ulong tag) =>
            ((delegate* unmanaged[Stdcall]<nint, ulong, ulong, void>)Table(_native)[7])(_native, ulong.MaxValue, tag);

        private bool IsComplete(uint status) =>
            ((delegate* unmanaged[Stdcall]<nint, uint, byte>)Table(_status)[3])(_status, status) != 0;

        /// <summary>Blocks until the batch has completed and returns the HRESULT of its first failure, or 0.</summary>
        public int Result(uint status, TimeSpan timeout)
        {
            long end = Environment.TickCount64 + (long)timeout.TotalMilliseconds;
            while (!IsComplete(status))
            {
                // The event is shared by the batches, so look at the status again now and then. The status follows it closely.
                if (_event.WaitOne(20))
                {
                    SpinWait.SpinUntil(() => IsComplete(status), 1);
                }
                if (Environment.TickCount64 > end)
                {
                    throw new TimeoutException($"DirectStorage: a batch did not finish within {timeout}");
                }
            }
            return ((delegate* unmanaged[Stdcall]<nint, uint, int>)Table(_status)[4])(_status, status);
        }

        public void Wait(uint status, TimeSpan timeout) => Check(Result(status, timeout), "DirectStorage read");

        /// <summary>Reads the error record, which clears it: the failures since the last call, the first one's HRESULT and
        /// the kind of command that failed (DSTORAGE_COMMAND_TYPE; 0 is a request).</summary>
        public (uint Failures, int First, int Command) TakeErrors()
        {
            byte* record = stackalloc byte[1024]; // DSTORAGE_ERROR_RECORD is about 700 bytes; the count comes first
            ((delegate* unmanaged[Stdcall]<nint, byte*, void>)Table(_native)[10])(_native, record);
            // The count, 4 bytes of padding (a union with pointers follows), then HRESULT and command type.
            return (*(uint*)record, *(int*)(record + 8), *(int*)(record + 12));
        }

        public void Dispose()
        {
            if (_native != 0)
            {
                ((delegate* unmanaged[Stdcall]<nint, void>)Table(_native)[8])(_native); // waits for nothing: end every batch first
            }
            Release(ref _native);
            Release(ref _status);
            _event.Dispose();
        }
    }

    /// <summary>DSTORAGE_CONFIGURATION1.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Configuration1
    {
        public uint SubmitThreads;
        public int DecompressionThreads;
        public int ForceMappingLayer, DisableBypassIO, DisableTelemetry, DisableMetacommand, DisableGpuDecompression, ForceFileBuffering;
    }

    /// <summary>DSTORAGE_QUEUE_DESC1.</summary>
    [StructLayout(LayoutKind.Explicit, Size = 40)]
    private struct QueueDesc1
    {
        [FieldOffset(0)] public ulong SourceType; // 0: file
        [FieldOffset(8)] public ushort Capacity;
        [FieldOffset(10)] public sbyte Priority;
        [FieldOffset(16)] public nint Name;
        [FieldOffset(24)] public nint Device;
        [FieldOffset(32)] public byte CompressionFormat;
        [FieldOffset(36)] public int UsesGaclShuffle;
    }

    /// <summary>DSTORAGE_REQUEST with a file source: options (16 bytes), source (24), destination (40), then the rest.</summary>
    [StructLayout(LayoutKind.Explicit, Size = 104)]
    private struct Request
    {
        [FieldOffset(0)] public ulong Compression;
        [FieldOffset(8)] public ulong DestinationType; // bit 0: source type (file), bits 1-7: destination type
        [FieldOffset(16)] public nint File;
        [FieldOffset(24)] public ulong FileOffset;
        [FieldOffset(32)] public uint FileBytes;
        [FieldOffset(40)] public nint To;
        [FieldOffset(48)] public ulong ToOffset;
        [FieldOffset(56)] public uint ToBytes;
        [FieldOffset(80)] public uint UncompressedSize;
        [FieldOffset(88)] public ulong Tag;
        [FieldOffset(96)] public nint Name;
    }
}

internal sealed class DirectStorageException(string what, int hr) : Exception($"{what}: 0x{(uint)hr:X8}")
{
    public int Code { get; } = hr;
}
