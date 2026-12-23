using System.Runtime.InteropServices;
using SharpGen.Runtime;

namespace DirectLLM.Gpu;

/// <summary>How the routing of a mapped MoE decode layer (decode over the slot cache, misses on the CPU) reaches the
/// CPU (selector <c>decode-readback</c>). Both leave the same bytes for the CPU.</summary>
internal enum DecodeReadbackPath
{
    /// <summary>Copies into a READBACK heap: one per part (ids, weights, normalized input, table, residual, status), each
    /// with the transitions of its source.</summary>
    Copies,

    /// <summary>The slot map's shader writes the parts into a write-back buffer in system memory
    /// (<see cref="GpuBufferKind.HostReadback"/>) in the dispatch that maps the ids: no copies. The sources still change to
    /// a shader-readable state for it.</summary>
    Direct,
}

/// <summary>Why decode copies although the direct readback was asked for. <paramref name="Adapter"/>: the adapter's
/// driver cannot do it, so it is not worth another try; false: this model or this moment ruled it out.</summary>
internal readonly record struct DirectRefusal(string Reason, bool Adapter);

/// <summary>What a layer's readback takes to the CPU: the routed ids and weights, the layer's status word and, unless
/// empty, the normalized input, the GPU slot table and the residual. The ranges are as long as what is read.</summary>
internal readonly record struct MoeRouteSources(int Pairs, GpuBufferRange Ids, GpuBufferRange Weights,
    GpuBufferRange Status, int StatusWord)
{
    public GpuBufferRange Norm { get; init; }
    public GpuBufferRange Table { get; init; }
    public GpuBufferRange Hidden { get; init; }
}

/// <summary>A CPU-readable buffer a MoE layer reads its routing back through, and where the parts lie in it: the
/// READBACK heap the copies go to (<see cref="RecordCopies"/>), or the write-back buffer the slot map's shader writes
/// (<see cref="GpuKernels.MoeMapReadback"/>).
///
/// Synchronization, the same for both: the writes are recorded in one command list, the list is executed, the queue
/// signals the fence, and the CPU reads (and the next layer records writes to the buffer) only after the fence. The
/// sources and the buffer get their usual transitions; no further barrier is recorded for the CPU's sake. D3D12 finishes and flushes all GPU work at the end of ExecuteCommandLists
/// (DirectX-Specs, enhanced barriers), where buffers decay to COMMON without a barrier, UAV writes as well as copies;
/// the queue's signal comes after that. The buffer stays mapped, as every CPU-visible buffer of the engine.</summary>
internal sealed unsafe class MoeReadback(GpuBuffer buffer, MoeReadbackLayout layout)
{
    public GpuBuffer Buffer { get; } = buffer;

    public MoeReadbackLayout Layout { get; } = layout;

    public int* Ids => (int*)(Buffer.MappedPointer + Layout.Ids);
    public float* Weights => (float*)(Buffer.MappedPointer + Layout.Weights);

    /// <summary>The normalized input the CPU's experts read.</summary>
    public float* Norm => (float*)(Buffer.MappedPointer + Layout.Norm);

    /// <summary>The slot per pair the GPU's experts ran from (<see cref="ExpertPages.Skip"/>: left to the CPU).</summary>
    public uint* Table => (uint*)(Buffer.MappedPointer + Layout.Table);

    /// <summary>One status word per layer.</summary>
    public uint* Status => (uint*)(Buffer.MappedPointer + Layout.Status);

    /// <summary>The residual the lookahead predicts the next layer's experts from.</summary>
    public float* Hidden => (float*)(Buffer.MappedPointer + Layout.Hidden);

    private uint _sequence;
    private int _untilStale;

    /// <summary>What the next dispatch into this buffer stores at both ends of it, another value every time and never 0,
    /// the buffer's first content.</summary>
    public uint NextSequence()
    {
        if (++_sequence == 0)
        {
            _sequence = 1;
        }
        return _sequence;
    }

    /// <summary>The last <see cref="NextSequence"/>.</summary>
    public uint Sequence => _sequence;

    /// <summary>After the fence of the last dispatch into this buffer (one with sequence words): whether the CPU sees
    /// that dispatch's sequence word at both ends of the buffer.
    ///
    /// It proves that those two cache lines arrived, and with them that the CPU does not read the buffer as an earlier
    /// submission left it, which is how a driver that treats such memory differently would fail. It does not prove the
    /// lines between them: a readback that arrives in part, both ends included, passes. <see cref="Verify"/> compares
    /// every byte, but only at calibration and load.</summary>
    public bool Arrived()
    {
        if (_untilStale > 0 && --_untilStale == 0)
        {
            new Span<byte>(Buffer.MappedPointer, checked((int)Buffer.Size)).Fill(0xEE);
        }
        return Volatile.Read(ref *(uint*)Buffer.MappedPointer) == _sequence &&
               Volatile.Read(ref *(uint*)(Buffer.MappedPointer + Layout.Tail)) == _sequence;
    }

    /// <summary>Records the copies of <paramref name="s"/> into <see cref="Buffer"/>.</summary>
    public void RecordCopies(GpuDevice device, in MoeRouteSources s)
    {
        Copy(device, Layout.Ids, s.Ids);
        Copy(device, Layout.Weights, s.Weights);
        Copy(device, Layout.Norm, s.Norm);
        Copy(device, Layout.Table, s.Table);
        Copy(device, Layout.Hidden, s.Hidden);
        ulong word = (ulong)s.StatusWord * 4;
        Copy(device, Layout.Status + word, s.Status.Slice(word, 4));
    }

    private void Copy(GpuDevice device, ulong at, GpuBufferRange source)
    {
        if (!source.IsEmpty)
        {
            device.Copy(Buffer.Slice(at, source.Length), source);
        }
    }

    /// <summary>The buffer of the direct path for batches of up to <paramref name="rows"/> tokens with
    /// <paramref name="topK"/> experts each, checked on the device (<see cref="Verify"/>). Null with the
    /// <paramref name="refusal"/> when the sizes, the driver or the check rule it out: decode then copies.</summary>
    public static MoeReadback? TryCreateDirect(GpuKernels kernels, int rows, int topK, int embedding, int layers,
        int residual, out DirectRefusal? refusal)
    {
        if (embedding % 4 != 0 || residual % 4 != 0)
        {
            refusal = new($"the shader writes rows of 4 floats, the activations have {embedding} and {residual}", false);
            return null;
        }
        GpuBuffer? buffer = null;
        try
        {
            MoeReadbackLayout layout = MoeReadbackLayout.For(rows * topK, rows, embedding, layers, residual, sequenced: true);
            buffer = CreateDirectBuffer(kernels.Device, layout.Size);
            string? wrong = Verify(kernels, DecodeReadbackPath.Direct);
            if (wrong is null)
            {
                refusal = null;
                return new MoeReadback(buffer, layout) { _untilStale = StaleAtForTest.Value };
            }
            refusal = new(wrong, true);
        }
        catch (Exception e) when (!kernels.Device.IsLost && e is not OperationCanceledException)
        {
            refusal = new(e.Message, RefusedByDriver(e));
        }
        buffer?.Dispose();
        return null;
    }

    /// <summary>Whether <paramref name="e"/> says that the driver does not take the direct path's buffer, as opposed to a
    /// failure that may not come back (no memory just now).</summary>
    public static bool RefusedByDriver(Exception e) => e is OutOfVideoMemoryException
    {
        InnerException: SharpGenException { ResultCode.Code: not (EOutOfMemory or ErrorNotEnoughMemory or ErrorCommitmentLimit) },
    };

    // E_OUTOFMEMORY, and the Win32 errors 8 and 1455 as HRESULTs.
    private const int EOutOfMemory = unchecked((int)0x8007000E), ErrorNotEnoughMemory = unchecked((int)0x80070008),
        ErrorCommitmentLimit = unchecked((int)0x800705AF);

    /// <summary>Test hook: the engine's direct readback loses the n-th batch it checks (0: none): the CPU finds garbage in
    /// the whole buffer.</summary>
    internal static readonly AsyncLocal<int> StaleAtForTest = new();

    /// <summary>Test hook: throws in place of a driver that refuses the direct path's buffer.</summary>
    internal static readonly AsyncLocal<Exception?> RefuseDirectForTest = new();

    private static GpuBuffer CreateDirectBuffer(GpuDevice device, ulong size)
    {
        if (RefuseDirectForTest.Value is { } refused)
        {
            throw refused;
        }
        GpuBuffer b = device.CreateBuffer(size, GpuBufferKind.HostReadback, "moe-readback-direct");
        new Span<byte>(b.MappedPointer, checked((int)b.Size)).Clear(); // no status word before a shader wrote it
        return b;
    }

    private const int CheckRows = 3, CheckTopK = 5, CheckExperts = 37, CheckLayers = 6, CheckEmbedding = 516,
        CheckResidual = 2048, CheckRounds = 16;

    /// <summary>Zeroed by a list behind the checked one: some tens of microseconds the GPU is busy while the CPU reads.</summary>
    private const int CheckBehindWords = 1 << 20;

    /// <summary>Known-answer check of <paramref name="path"/> with the recording decode uses: small random sources,
    /// written into one buffer over many rounds (so a CPU that still sees the last round's cached lines fails), must reach
    /// the CPU bit for bit, the bytes around them must stay as they were, and the device's slot table must hold the same
    /// slots. Every third round has no residual, as a model's last layer, and in every second one another list runs behind
    /// the readback's while the CPU reads, as the experts do. Null when all is right, else what differed. Some
    /// milliseconds.</summary>
    public static string? Verify(GpuKernels kernels, DecodeReadbackPath path)
    {
        GpuDevice d = kernels.Device;
        const int pairs = CheckRows * CheckTopK, norm = CheckRows * CheckEmbedding;
        const int mapWords = CheckLayers * CheckExperts;
        bool direct = path == DecodeReadbackPath.Direct;
        MoeReadbackLayout at = MoeReadbackLayout.For(pairs, CheckRows, CheckEmbedding, CheckLayers, CheckResidual, direct);
        var owned = new List<GpuBuffer>();
        GpuBuffer Device(int words, string name)
        {
            GpuBuffer b = d.CreateBuffer((ulong)words * 4, GpuBufferKind.Device, name);
            owned.Add(b);
            return b;
        }
        try
        {
            GpuBuffer host = direct ? CreateDirectBuffer(d, at.Size)
                : d.CreateBuffer(at.Size, GpuBufferKind.Readback, "moe-readback-check");
            owned.Add(host);
            var readback = new MoeReadback(host, at);
            GpuBuffer ids = Device(pairs, "check-ids"), weights = Device(pairs, "check-weights"),
                status = Device(CheckLayers, "check-status"), map = Device(mapWords, "check-map"),
                normed = Device(norm, "check-norm"), hidden = Device(CheckResidual, "check-hidden"),
                table = Device(pairs, "check-table"), behind = Device(CheckBehindWords, "check-behind");
            var expected = new byte[host.Size];
            expected.AsSpan().Fill(0xA5);
            Span<byte> actual = host.AsSpan(0, expected.Length);
            expected.CopyTo(actual);
            var rng = new Random(71);
            for (int round = 0; round < CheckRounds; round++)
            {
                bool residual = round % 3 != 1;
                int layer = (round * 5 + 1) % CheckLayers;
                var idWords = new uint[pairs];
                for (int p = 0; p < pairs; p++)
                {
                    idWords[p] = (uint)rng.Next(CheckExperts);
                }
                uint[] weightWords = Words(rng, pairs), statusWords = Words(rng, CheckLayers),
                    mapping = Words(rng, mapWords), normWords = Words(rng, norm), hiddenWords = Words(rng, CheckResidual);
                uint[] slots = [.. idWords.Select(e => mapping[layer * CheckExperts + (int)e])];
                d.Upload(ids, idWords.AsSpan());
                d.Upload(weights, weightWords.AsSpan());
                d.Upload(status, statusWords.AsSpan());
                d.Upload(map, mapping.AsSpan());
                d.Upload(normed, normWords.AsSpan());
                d.Upload(hidden, hiddenWords.AsSpan());
                var sources = new MoeRouteSources(pairs, ids.Slice(0, pairs * 4), weights.Slice(0, pairs * 4), status, layer)
                {
                    Norm = normed.Slice(0, norm * 4),
                    Table = table.Slice(0, pairs * 4),
                    Hidden = residual ? hidden.Slice(0, CheckResidual * 4) : default,
                };
                if (direct)
                {
                    kernels.MoeMapReadback(sources, map, layer * CheckExperts, CheckExperts, table, readback);
                }
                else
                {
                    kernels.MoeMap(ids, map, layer * CheckExperts, CheckExperts, table, pairs);
                    readback.RecordCopies(d, sources);
                }
                ulong route = d.Submit("moe readback check");
                if (round % 2 == 1)
                {
                    kernels.Zero(behind);
                    d.Submit("moe readback check, behind");
                }
                d.WaitSpin(route);
                if (direct)
                {
                    if (!readback.Arrived())
                    {
                        return $"wrong result: round {round + 1} did not reach the CPU by its fence";
                    }
                    Put(expected, 0, [readback.Sequence]);
                    Put(expected, at.Tail, [readback.Sequence]);
                }
                Put(expected, at.Ids, idWords);
                Put(expected, at.Weights, weightWords);
                Put(expected, at.Norm, normWords);
                Put(expected, at.Table, slots);
                Put(expected, at.Status + (ulong)layer * 4, [statusWords[layer]]);
                if (residual)
                {
                    Put(expected, at.Hidden, hiddenWords);
                }
                int differs = actual.CommonPrefixLength(expected);
                if (differs != expected.Length)
                {
                    return $"wrong result: byte {differs} of the readback differs in round {round + 1}";
                }
                if (!d.Readback<uint>(table, pairs).AsSpan().SequenceEqual(slots))
                {
                    return $"wrong result: the device's slot table differs in round {round + 1}";
                }
            }
            return null;
        }
        finally
        {
            foreach (GpuBuffer b in owned)
            {
                b.Dispose(); // released once the submitted work is done
            }
        }
    }

    private static uint[] Words(Random rng, int count)
    {
        var a = new uint[count];
        rng.NextBytes(MemoryMarshal.AsBytes(a.AsSpan()));
        return a;
    }

    private static void Put(byte[] to, ulong at, ReadOnlySpan<uint> words) =>
        MemoryMarshal.AsBytes(words).CopyTo(to.AsSpan((int)at));
}
