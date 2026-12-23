using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Gpu;
using Vortice.Direct3D12;

/// <summary>How a MoE decode layer hands its routing to the CPU.</summary>
internal enum ReadbackWay
{
    /// <summary>No slot map either: the experts read the ids as slots.</summary>
    NoMap,
    /// <summary>The slot map, nothing for the CPU.</summary>
    None,
    /// <summary>The engine's copies (GpuMoeBody.SubmitRouteReadback): ids, weights, normalized input, slot table,
    /// residual, status word, each from a buffer of its own with its own transition.</summary>
    Six,
    /// <summary>The same copies, all their transitions in one ResourceBarrier call before the first.</summary>
    Batched,
    /// <summary>Ids, weights and status are ranges of one buffer; the table keeps its own. The engine's shaders.</summary>
    Four,
    /// <summary>The table is in that buffer too. moe_map.hlsl then has to bind the ids as a UAV: D3D12 allows no buffer
    /// in an SRV and a UAV state at once.</summary>
    Three,
    /// <summary>The slot map kernel also writes the normalized input and the residual there: one copy.</summary>
    One,
    /// <summary>The slot map kernel writes everything into a CPU-visible buffer: no copy.</summary>
    Direct,
}

/// <summary>One arm. <paramref name="WriteBack"/> (direct arms): a write-back heap instead of the engine's
/// write-combined <see cref="GpuBufferKind.HostVisible"/>. <paramref name="Stream"/>: the CPU reads with streaming
/// loads.</summary>
internal sealed record ReadbackArm(string Name, ReadbackWay Way, bool WriteBack = false, bool Stream = false)
{
    public bool Reads => Way is not (ReadbackWay.NoMap or ReadbackWay.None);

    public bool Packed => Way is ReadbackWay.Four or ReadbackWay.Three or ReadbackWay.One;
}

/// <summary>The sizes of a model's MoE decode. <paramref name="Residual"/>: floats of the residual the CPU expert
/// warmer reads (0: none). <paramref name="RouteUs"/> and <paramref name="ExpertUs"/>: GPU time per layer before and
/// after the routing. <paramref name="StepMs"/>: the engine's decode step, for projections.</summary>
internal sealed record ReadbackModel(string Name, int Layers, int Experts, int Embedding, int Residual, double RouteUs,
    double ExpertUs, double StepMs);

/// <summary>Values the kernels write and the CPU expects (readback_spike.hlsl).</summary>
internal static class ReadbackPattern
{
    public static uint Hash(uint tag, uint i)
    {
        uint v = (tag * 0x9E3779B1u) ^ (i * 0x85EBCA6Bu);
        return v ^ (v >> 15);
    }

    public static uint Norm(uint tag, uint i) => Hash(tag, i) * 0x2545F491u + i;
}

/// <summary>The decode chain of the readback spike on an engine device, so that state tracking, barriers, submissions
/// and their CPU cost are the engine's. A layer is recorded as GpuMoeBody.RunDecodeMapped does: the previous layer's
/// combine, GPU time for the token mixer, normalized input, router logits, moe_topk, moe_map, the readback; submit; GPU
/// time for the experts; submit; spin on the first fence; read. The arms differ in the readback only.
///
/// The CPU reads what the engine does: ids, weights, table and status of every layer, the residual of all but the last
/// (ExpertWarmer.Remember), the normalized input of layers with misses. All of it goes to plain memory inside the timed
/// step and is compared with the expected values after it; a checksum the combine keeps covers what the GPU's own
/// readers saw.</summary>
internal sealed unsafe class ReadbackChain : IDisposable
{
    public const int Pairs = 8;
    private const int StateGroups = 240, MaxBatch = 1024;
    private const uint Skip = ExpertPages.Skip;

    /// <summary>Byte offsets of the packed layouts: [ids | weights | status words | table | normalized input |
    /// residual]. The status words come before the table, so that the arm that leaves the table out still copies one
    /// range.</summary>
    private readonly record struct PackLayout(int Weights, int Status, int Table, int Norm, int Hidden, int Size)
    {
        public static PackLayout For(ReadbackModel m)
        {
            int table = Pairs * 8 + ((m.Layers * 4 + 15) & ~15);
            int norm = table + Pairs * 4;
            int hidden = norm + m.Embedding * 4;
            return new PackLayout(Pairs * 4, Pairs * 8, table, norm, hidden, hidden + Math.Max(16, m.Residual * 4));
        }
    }

    private readonly GpuDevice _gpu;
    private readonly ReadbackModel _m;
    private readonly MoeReadbackLayout _engine;
    private readonly PackLayout _pack;
    private readonly ComputeKernel _burn, _expert, _residual, _norm, _logits, _topK, _map, _mapPacked, _packAll, _direct,
        _combine;
    private readonly List<GpuBuffer> _buffers = [];
    private readonly GpuBuffer _bState, _bHidden, _bNorm, _bLogits, _bIds, _bWeights, _bTable, _bStatus, _bZero, _bSlotMap,
        _bExtra, _bAcc, _bPack, _bEngineReadback, _bPackReadback, _bWriteCombined;
    private readonly UploadBuffer? _writeBack;
    private readonly uint* _logIds, _logTable, _logStatus, _logNorm, _logHidden;
    private readonly float* _logWeights;
    private readonly int[] _wantIds = new int[Pairs];
    private readonly float[] _wantWeights = new float[Pairs];
    private ReadbackArm _arm = new("", ReadbackWay.None);
    private uint _step, _acc;

    /// <summary>Burn iterations of a dispatch, and dispatches per layer.</summary>
    public (uint Iterations, int Dispatches) Route { get; set; } = (1, 10);

    public (uint Iterations, int Dispatches) Expert { get; set; } = (1, 7);

    /// <summary>CPU time of a layer with misses.</summary>
    public double CpuMicroseconds { get; set; } = 300;

    /// <summary>CPU microseconds of the last step: recording and submitting, waiting for the routing, reading it.</summary>
    public double RecordUs { get; private set; }

    public double WaitUs { get; private set; }

    public double ReadUs { get; private set; }

    /// <summary>Copies recorded by the last step.</summary>
    public int Copies { get; private set; }

    /// <summary>Wrong words the CPU read so far, and the first of them.</summary>
    public long WrongWords { get; private set; }

    public string? FirstWrong { get; private set; }

    /// <summary>What creating the write-back buffer returned; null: the direct arm has it.</summary>
    public string? WriteBackError { get; }

    public static Dictionary<string, string> Mode(int mode) => new() { ["MODE"] = mode.ToString() };

    public const string ShaderFile = "readback_spike.hlsl";

    /// <summary>A write-back heap in system memory with a UAV-capable buffer: what GetCustomHeapProperties documents as
    /// the equivalent of a readback heap, whose own buffers must stay in COPY_DEST.</summary>
    public static readonly UploadForm WriteBackForm = new("custom-writeback-uav",
        new HeapProperties(CpuPageProperty.WriteBack, MemoryPool.L0), ResourceFlags.AllowUnorderedAccess, ResourceStates.Common);

    public ReadbackChain(UploadDevice device, ReadbackModel m)
    {
        (_gpu, _m) = (device.Gpu, m);
        ComputeKernel Kernel(int mode) => _gpu.GetKernel(ShaderFile, Mode(mode));
        (_burn, _expert, _residual, _norm, _logits) = (Kernel(0), Kernel(1), Kernel(2), Kernel(3), Kernel(4));
        (_mapPacked, _packAll, _direct, _combine) = (Kernel(5), Kernel(6), Kernel(7), Kernel(8));
        (_topK, _map) = (_gpu.GetKernel("moe_topk.hlsl"), _gpu.GetKernel("moe_map.hlsl"));

        _engine = MoeReadbackLayout.For(MaxBatch * Pairs, MaxBatch, m.Embedding, m.Layers, Math.Max(4, m.Residual));
        _pack = PackLayout.For(m);
        GpuBuffer Make(ulong bytes, GpuBufferKind kind, string name)
        {
            GpuBuffer b = _gpu.CreateBuffer(bytes, kind, "readback-" + name);
            _buffers.Add(b);
            return b;
        }
        // One token's worth: only the readback buffer's offsets depend on the batch.
        int hidden = Math.Max(m.Embedding, m.Residual) * 4;
        _bState = Make(StateGroups * 64 * 4, GpuBufferKind.Device, "state");
        _bHidden = Make((ulong)hidden, GpuBufferKind.Device, "hidden");
        _bNorm = Make((ulong)m.Embedding * 4, GpuBufferKind.Device, "norm");
        _bLogits = Make((ulong)m.Experts * 4, GpuBufferKind.Device, "logits");
        _bIds = Make(Pairs * 4, GpuBufferKind.Device, "ids");
        _bWeights = Make(Pairs * 4, GpuBufferKind.Device, "weights");
        _bTable = Make(Pairs * 4, GpuBufferKind.Device, "table");
        _bStatus = Make((ulong)m.Layers * 4, GpuBufferKind.Device, "status");
        _bZero = Make((ulong)_pack.Size, GpuBufferKind.HostVisible, "zero");
        _bSlotMap = Make((ulong)(m.Layers * m.Experts) * 4, GpuBufferKind.Device, "slot-map");
        _bExtra = Make((ulong)m.Embedding * 4, GpuBufferKind.HostVisible, "extra");
        _bAcc = Make(16, GpuBufferKind.Device, "acc");
        _bPack = Make((ulong)_pack.Size, GpuBufferKind.Device, "pack");
        _bEngineReadback = Make(_engine.Size, GpuBufferKind.Readback, "copies");
        _bPackReadback = Make((ulong)_pack.Size, GpuBufferKind.Readback, "packed");
        _bWriteCombined = Make((ulong)_pack.Size, GpuBufferKind.HostVisible, "write-combined");
        _writeBack = device.TryCreate(WriteBackForm, (ulong)_pack.Size, "readback-write-back", out string result);
        WriteBackError = _writeBack is null ? result : null;

        new Span<byte>(_bZero.MappedPointer, _pack.Size).Clear();
        new Span<byte>(_bExtra.MappedPointer, m.Embedding * 4).Clear();
        _gpu.Upload(_bState, new uint[StateGroups * 64].AsSpan());
        _gpu.Upload(_bHidden, new uint[hidden / 4].AsSpan());
        var map = new uint[m.Layers * m.Experts];
        for (int i = 0; i < map.Length; i++)
        {
            map[i] = SlotOf(i);
        }
        _gpu.Upload(_bSlotMap, map.AsSpan());
        ResetStatus();
        ResetChecksum();
        _gpu.Flush("readback setup");

        static uint* Log(long words)
        {
            var p = (uint*)NativeMemory.AlignedAlloc((nuint)(words * 4 + 64), 64);
            new Span<uint>(p, (int)words).Clear(); // touched before anything is timed
            return p;
        }
        _logIds = Log(m.Layers * Pairs);
        _logTable = Log(m.Layers * Pairs);
        _logStatus = Log(m.Layers);
        _logWeights = (float*)Log(m.Layers * Pairs);
        _logNorm = Log((long)m.Layers * m.Embedding);
        _logHidden = Log((long)m.Layers * Math.Max(4, m.Residual));
    }

    /// <summary>A slot per (layer, expert); one in 16 is not cached.</summary>
    private static uint SlotOf(int mapIndex) => mapIndex % 16 == 5 ? Skip : (uint)mapIndex * 7 + 3;

    // ------------------------------------------------------------------- step

    /// <summary>Runs one step and returns its wall time in ms, from the first recorded command to the completed last
    /// combine. <paramref name="misses"/>: the layers whose experts the CPU answers. <paramref name="everything"/>: read
    /// the normalized input of every layer (a check; do not time it).</summary>
    public double Step(ReadbackArm arm, bool[] misses, bool everything = false, int poison = -1)
    {
        _arm = arm;
        _step++;
        Copies = 0;
        long record = 0, wait = 0, read = 0, start = Stopwatch.GetTimestamp();
        bool extra = false;
        for (int l = 0; l < _m.Layers; l++)
        {
            long t0 = Stopwatch.GetTimestamp();
            if (l > 0)
            {
                Combine(extra);
            }
            RecordRoute(l, l == poison);
            RecordTail(l);
            ulong fence = _gpu.Submit("moe route");
            RecordExperts();
            _gpu.Submit("moe experts");
            long t1 = Stopwatch.GetTimestamp();
            WaitSpin(fence);
            long t2 = Stopwatch.GetTimestamp();
            if (arm.Reads)
            {
                Read(l, misses[l] || everything);
            }
            long t3 = Stopwatch.GetTimestamp();
            record += t1 - t0;
            wait += t2 - t1;
            read += t3 - t2;
            extra = misses[l];
            if (extra)
            {
                AnswerMiss(l);
            }
        }
        Combine(extra);
        WaitSpin(_gpu.Submit("readback end"));
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        double us = 1e6 / Stopwatch.Frequency;
        (RecordUs, WaitUs, ReadUs) = (record * us, wait * us, read * us);
        Expect(misses, everything, poison);
        return ms;
    }

    /// <summary>GpuBackend.WaitSpin: spin up to 3 ms, then block.</summary>
    private void WaitSpin(ulong fence)
    {
        long end = Stopwatch.GetTimestamp() + 3 * Stopwatch.Frequency / 1000;
        while (!_gpu.IsComplete(fence) && Stopwatch.GetTimestamp() < end)
        {
            Thread.SpinWait(20);
        }
        _gpu.Wait(fence);
    }

    private uint Tag(int layer) => (_step << 8) | (uint)layer;

    private static uint Groups(int words) => (uint)((words + 63) / 64);

    // Where this arm's GPU readers find the routing.
    private GpuBufferRange Weights => _arm.Packed ? _bPack.Slice((ulong)_pack.Weights, Pairs * 4) : _bWeights;

    private GpuBufferRange Table => _arm.Way switch
    {
        ReadbackWay.NoMap => _bIds,
        ReadbackWay.Three or ReadbackWay.One => _bPack.Slice((ulong)_pack.Table, Pairs * 4),
        _ => _bTable,
    };

    private void Combine(bool extra)
    {
        int words = Math.Max(_m.Embedding, _m.Residual);
        _gpu.Dispatch(_combine, Groups(words), 1, 1, [Pairs, (uint)words, extra ? 1u : 0u], [Weights, Table, _bExtra],
            [_bHidden, _bAcc]);
    }

    private void RecordRoute(int l, bool poison)
    {
        for (int i = 0; i < Route.Dispatches; i++)
        {
            _gpu.Dispatch(_burn, StateGroups, 1, 1, [Route.Iterations, 0], [], [_bState]);
        }
        int hidden = Math.Max(_m.Embedding, _m.Residual);
        _gpu.Dispatch(_residual, Groups(hidden), 1, 1, [Tag(l), (uint)hidden], [], [_bHidden]);
        _gpu.Dispatch(_norm, Groups(_m.Embedding), 1, 1, [(uint)_m.Embedding], [_bHidden], [_bNorm]);
        _gpu.Dispatch(_logits, Groups(_m.Experts), 1, 1, [Tag(l), (uint)_m.Experts, poison ? 1u : 0u], [_bNorm], [_bLogits]);
    }

    private void RecordExperts()
    {
        for (int i = 0; i < Expert.Dispatches; i++)
        {
            _gpu.Dispatch(_expert, StateGroups, 1, 1, [Expert.Iterations, 0], [Table, _bNorm], [_bState]);
        }
    }

    /// <summary>What the arms differ in: top-k, slot map and readback of layer <paramref name="l"/>.</summary>
    private void RecordTail(int l)
    {
        uint mapBase = (uint)(l * _m.Experts);
        int residual = l + 1 < _m.Layers ? _m.Residual : 0; // the last layer predicts nothing
        ulong norm = (ulong)_m.Embedding * 4, hidden = (ulong)residual * 4;
        const ulong ids = Pairs * 4;
        GpuBufferRange topIds = _arm.Packed ? _bPack.Slice(0, ids) : _bIds;
        GpuBufferRange status = _arm.Packed ? _bPack.Slice((ulong)_pack.Status, (ulong)_m.Layers * 4) : _bStatus;
        _gpu.Dispatch(_topK, 1, 1, 1, [(uint)_m.Experts, Pairs, (uint)l], [_bLogits], [topIds, Weights, status]);
        switch (_arm.Way)
        {
            case ReadbackWay.NoMap:
                return;
            case ReadbackWay.Three:
                _gpu.Dispatch(_mapPacked, 1, 1, 1, [Pairs, mapBase], [_bSlotMap], [Table, topIds]);
                break;
            case ReadbackWay.One:
                _gpu.Dispatch(_packAll, Groups(Math.Max(_m.Embedding, residual) / 4), 1, 1,
                    [Pairs, mapBase, (uint)_pack.Table, (uint)_pack.Norm, (uint)_m.Embedding, (uint)_pack.Hidden, (uint)residual],
                    [_bSlotMap, _bNorm, _bHidden], [_bPack]);
                break;
            case ReadbackWay.Direct:
                _gpu.Dispatch(_direct, Groups(Math.Max(_m.Embedding, residual) / 4), 1, 1,
                    [Pairs, mapBase, (uint)_pack.Weights, (uint)(_pack.Status + l * 4), (uint)_pack.Table, (uint)_pack.Norm,
                        (uint)_m.Embedding, (uint)_pack.Hidden, (uint)residual, (uint)l],
                    [_bIds, _bWeights, _bStatus, _bSlotMap, _bNorm, _bHidden], [_bTable, HostBuffer]);
                break;
            default:
                _gpu.Dispatch(_map, 1, 1, 1, [Pairs, mapBase], [topIds, _bSlotMap], [_bTable]);
                break;
        }

        ulong statusAt = (ulong)l * 4;
        switch (_arm.Way)
        {
            case ReadbackWay.Six or ReadbackWay.Batched:
                if (_arm.Way == ReadbackWay.Batched)
                {
                    Require(_gpu, _bIds, ResourceStates.CopySource);
                    Require(_gpu, _bWeights, ResourceStates.CopySource);
                    Require(_gpu, _bNorm, ResourceStates.CopySource);
                    Require(_gpu, _bTable, ResourceStates.CopySource);
                    if (hidden > 0)
                    {
                        Require(_gpu, _bHidden, ResourceStates.CopySource);
                    }
                    Require(_gpu, _bStatus, ResourceStates.CopySource);
                }
                // The order of GpuMoeBody.SubmitRouteReadback.
                Copy(_bEngineReadback, _engine.Ids, _bIds, 0, ids);
                Copy(_bEngineReadback, _engine.Weights, _bWeights, 0, ids);
                Copy(_bEngineReadback, _engine.Norm, _bNorm, 0, norm);
                Copy(_bEngineReadback, _engine.Table, _bTable, 0, ids);
                Copy(_bEngineReadback, _engine.Hidden, _bHidden, 0, hidden);
                Copy(_bEngineReadback, _engine.Status + statusAt, _bStatus, statusAt, 4);
                break;
            case ReadbackWay.Four:
                Copy(_bPackReadback, 0, _bPack, 0, (ulong)_pack.Table);
                Copy(_bPackReadback, (ulong)_pack.Table, _bTable, 0, ids);
                Copy(_bPackReadback, (ulong)_pack.Norm, _bNorm, 0, norm);
                Copy(_bPackReadback, (ulong)_pack.Hidden, _bHidden, 0, hidden);
                break;
            case ReadbackWay.Three:
                Copy(_bPackReadback, 0, _bPack, 0, (ulong)_pack.Norm);
                Copy(_bPackReadback, (ulong)_pack.Norm, _bNorm, 0, norm);
                Copy(_bPackReadback, (ulong)_pack.Hidden, _bHidden, 0, hidden);
                break;
            case ReadbackWay.One:
                Copy(_bPackReadback, 0, _bPack, 0, (ulong)_pack.Hidden + hidden);
                break;
        }
    }

    private void Copy(GpuBuffer to, ulong toOffset, GpuBuffer from, ulong fromOffset, ulong bytes)
    {
        if (bytes > 0)
        {
            _gpu.Copy(to, toOffset, from, fromOffset, bytes);
            Copies++;
        }
    }

    /// <summary>GpuDevice's state tracking: queues the transition, and the next command flushes all that are queued in
    /// one ResourceBarrier call. Private there, and the spike must not change the engine.</summary>
    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "Require")]
    private static extern void Require(GpuDevice device, GpuBufferRange range, ResourceStates state);

    private GpuBuffer HostBuffer => _arm.WriteBack
        ? _writeBack?.Buffer ?? throw new InvalidOperationException($"no write-back buffer: {WriteBackError}") : _bWriteCombined;

    // --------------------------------------------------------------- CPU side

    private void Read(int l, bool norm)
    {
        byte* at = _arm.Way switch
        {
            ReadbackWay.Six or ReadbackWay.Batched => _bEngineReadback.MappedPointer,
            ReadbackWay.Direct => HostBuffer.MappedPointer,
            _ => _bPackReadback.MappedPointer,
        };
        bool engine = _arm.Way is ReadbackWay.Six or ReadbackWay.Batched;
        (ulong weights, ulong status, ulong table, ulong normAt, ulong hidden) = engine
            ? (_engine.Weights, _engine.Status, _engine.Table, _engine.Norm, _engine.Hidden)
            : ((ulong)_pack.Weights, (ulong)_pack.Status, (ulong)_pack.Table, (ulong)_pack.Norm, (ulong)_pack.Hidden);
        bool stream = _arm.Stream;
        if (stream)
        {
            Sse2.MemoryFence(); // no line of an earlier layer may be left in a streaming buffer
        }
        // The status word first, as the engine does.
        _logStatus[l] = *(uint*)(at + status + (ulong)l * 4);
        Load(_logIds + l * Pairs, at, Pairs * 4, stream);
        Load(_logWeights + l * Pairs, at + weights, Pairs * 4, stream);
        Load(_logTable + l * Pairs, at + table, Pairs * 4, stream);
        if (l + 1 < _m.Layers && _m.Residual > 0)
        {
            Load(_logHidden + (long)l * _m.Residual, at + hidden, _m.Residual * 4, stream);
        }
        if (norm)
        {
            Load(_logNorm + (long)l * _m.Embedding, at + normAt, _m.Embedding * 4, stream);
        }
    }

    /// <summary>Copies mapped memory to plain memory with ordinary loads, or with streaming ones (16-byte aligned, a
    /// multiple of 16 bytes), which read write-combined memory a line at a time.</summary>
    public static void Load(void* to, byte* from, int bytes, bool stream)
    {
        if (!stream)
        {
            Buffer.MemoryCopy(from, to, bytes, bytes);
            return;
        }
        var d = (byte*)to;
        for (int i = 0; i < bytes; i += 16)
        {
            Sse41.LoadAlignedVector128NonTemporal(from + i).Store(d + i);
        }
    }

    private void AnswerMiss(int l)
    {
        long end = Stopwatch.GetTimestamp() + (long)(CpuMicroseconds * Stopwatch.Frequency / 1e6);
        while (Stopwatch.GetTimestamp() < end)
        {
            Thread.SpinWait(20);
        }
        new Span<uint>(_bExtra.MappedPointer, _m.Embedding).Fill(ReadbackPattern.Hash(Tag(l), 0x20002));
    }

    // ----------------------------------------------------------- verification

    private void Expect(bool[] misses, bool everything, int poison)
    {
        for (int l = 0; l < _m.Layers; l++)
        {
            uint tag = Tag(l);
            Route8(tag);
            // The poisoned layer has a flag instead of a routing that means anything.
            bool routed = l != poison;
            if (_arm.Reads)
            {
                Check(l, "status", _logStatus[l], routed ? 0u : 1u);
                for (int p = 0; p < Pairs && routed; p++)
                {
                    Check(l, "id", _logIds[l * Pairs + p], (uint)_wantIds[p]);
                    Check(l, "table", _logTable[l * Pairs + p], SlotOf(l * _m.Experts + _wantIds[p]));
                    float w = _logWeights[l * Pairs + p];
                    if (!(Math.Abs(w - _wantWeights[p]) <= 1e-4f))
                    {
                        Check(l, "weight", BitConverter.SingleToUInt32Bits(w), BitConverter.SingleToUInt32Bits(_wantWeights[p]));
                    }
                }
                for (int i = 0; i < _m.Residual && l + 1 < _m.Layers; i++)
                {
                    Check(l, "residual", _logHidden[(long)l * _m.Residual + i], ReadbackPattern.Hash(tag, (uint)i));
                }
                for (int i = 0; i < _m.Embedding && (misses[l] || everything); i++)
                {
                    Check(l, "norm", _logNorm[(long)l * _m.Embedding + i], ReadbackPattern.Norm(tag, (uint)i));
                }
            }
            _acc = BitOperations.RotateLeft(_acc, 5) * 0x85EBCA6Bu + (misses[l] ? ReadbackPattern.Hash(tag, 0x20002) : 0);
            for (uint p = 0; p < Pairs; p++)
            {
                uint slot = _arm.Way == ReadbackWay.NoMap ? (uint)_wantIds[p] : SlotOf(l * _m.Experts + _wantIds[p]);
                _acc += (slot + p) * (2 * p + 1);
            }
        }
    }

    private void Check(int layer, string what, uint got, uint want)
    {
        if (got != want)
        {
            WrongWords++;
            FirstWrong ??= $"{_arm.Name}, step {_step}, layer {layer}: {what} 0x{got:X8} instead of 0x{want:X8}";
        }
    }

    /// <summary>The routing moe_topk must find in the logits of <paramref name="tag"/>.</summary>
    private void Route8(uint tag)
    {
        uint h = ReadbackPattern.Hash(tag, 0x10001);
        for (uint e = 0; e < _m.Experts; e++)
        {
            int below = _m.Experts - 1 - (int)((e * (h | 1) + (h >> 8)) & (uint)(_m.Experts - 1));
            if (below < Pairs)
            {
                _wantIds[below] = (int)e;
            }
        }
        double scale = 0.125 + 0.03125 * ((h >> 20) & 7), sum = 0;
        for (int p = 0; p < Pairs; p++)
        {
            sum += Math.Exp(-p * scale);
        }
        for (int p = 0; p < Pairs; p++)
        {
            _wantWeights[p] = (float)(Math.Exp(-p * scale) / sum);
        }
    }

    /// <summary>Whether the combines since the last call read the right tables, weights and CPU answers.</summary>
    public bool ChecksumIsRight()
    {
        _gpu.Flush("readback checksum");
        uint got = _gpu.Readback<uint>(_bAcc, 1)[0];
        bool same = got == _acc;
        _acc = got;
        return same;
    }

    private void ResetChecksum()
    {
        _gpu.Upload(_bAcc, new uint[4].AsSpan());
        _acc = 0;
    }

    private void ResetStatus()
    {
        ulong bytes = (ulong)_m.Layers * 4;
        _gpu.Copy(_bStatus, 0, _bZero, 0, bytes);
        _gpu.Copy(_bPack, 0, _bZero, 0, (ulong)_pack.Size);
    }

    /// <summary>One step with a non-finite router logit in one layer: that layer's status word, and no other, must reach
    /// the CPU; then the reset GpuMoeShared.CheckStatus records.</summary>
    public void Poison(ReadbackArm arm)
    {
        Step(arm, new bool[_m.Layers], poison: _m.Layers / 2);
        ResetStatus();
        _gpu.Flush("readback status");
        ResetChecksum();
        Step(arm, new bool[_m.Layers]);
    }

    // ----------------------------------------------------------------- timing

    /// <summary>GPU microseconds of one top-k, slot map and readback of <paramref name="arm"/>, from a timestamp region
    /// around many: a region is short by about one dispatch on the RX 6800. Repeated in one list each also returns its
    /// buffers to the UAV state, which the engine's list end does for free.</summary>
    public double TailUs(ReadbackArm arm, int repeats)
    {
        _arm = arm;
        RecordRoute(0, poison: false);
        using (_gpu.Time("tail"))
        {
            for (int i = 0; i < repeats; i++)
            {
                RecordTail(0);
            }
        }
        double us = _gpu.ExecuteAndWait("readback tail").Single().Milliseconds * 1000 / repeats;
        _step++;
        return us;
    }

    /// <summary>Burn iterations that make one dispatch with its barrier take about <paramref name="us"/>: a line through
    /// two timed counts. No region is longer than about 4 ms.</summary>
    public uint Calibrate(double us)
    {
        const int dispatches = 64;
        double Region(uint iterations)
        {
            var samples = new double[9];
            foreach (ref double sample in samples.AsSpan())
            {
                using (_gpu.Time("burn"))
                {
                    for (int i = 0; i < dispatches; i++)
                    {
                        _gpu.Dispatch(_burn, StateGroups, 1, 1, [iterations, 0], [], [_bState]);
                    }
                }
                sample = _gpu.ExecuteAndWait("readback calibration").Single().Milliseconds * 1000 / dispatches;
            }
            Array.Sort(samples);
            return samples[samples.Length / 2];
        }
        Region(1);
        double low = Region(1), top = low;
        uint high = 1;
        while (top * dispatches < 2000 && high < 1 << 16)
        {
            high *= 2;
            top = Region(high);
        }
        double slope = high > 1 ? (top - low) / (high - 1) : 0;
        return slope <= 0 ? 1 : (uint)Math.Clamp((us - low) / slope + 1, 1, 1 << 17);
    }

    public void Dispose()
    {
        try
        {
            _gpu.Flush("readback end");
        }
        catch (Exception e) when (e is InvalidOperationException or TimeoutException or DeviceRemovedException)
        {
            // Lost or hung, and reported where it happened: release anyway.
        }
        _writeBack?.Dispose();
        foreach (GpuBuffer b in _buffers)
        {
            b.Dispose();
        }
        foreach (nint p in new[] { (nint)_logIds, (nint)_logTable, (nint)_logStatus, (nint)_logWeights, (nint)_logNorm, (nint)_logHidden })
        {
            NativeMemory.AlignedFree((void*)p);
        }
    }
}
