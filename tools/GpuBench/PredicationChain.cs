using System.Diagnostics;
using System.Numerics;
using Vortice.Direct3D12;

/// <summary>How a chain keeps the layers after a miss from running.</summary>
internal enum ChainSkip
{
    None,
    /// <summary>SetPredication on the sticky "a layer missed" word.</summary>
    Predication,
    /// <summary>Every dispatch an ExecuteIndirect whose command count the GPU sets to 0. Copies always run.</summary>
    IndirectCount,
}

/// <summary>One way to run a decode step of the simulated MoE model. <paramref name="Group"/>: layers per submission
/// (0: the engine's scheme, two submissions per layer and a wait for the routing). <paramref name="Copies"/>: record
/// the routing readback. <paramref name="Poll"/>: find out about a layer from a marker word in the readback buffer
/// instead of the fence of its submission.</summary>
internal sealed record ChainArm(string Name, ChainSkip Skip = ChainSkip.None, int Group = 0, bool Copies = true,
    bool Wait = true, bool Event = false, bool Poll = false);

/// <summary>The work of a layer: dispatches before the routing is known and after it, their burn iterations, and the
/// CPU time of a layer with misses.</summary>
internal sealed record ChainLoad(string Name, int RouteDispatches, uint RouteIterations, int ExpertDispatches,
    uint ExpertIterations, double CpuMicroseconds);

/// <summary>The simulated decode chain of the predication spike. A layer is: the combine of the previous layer, the
/// token mixer and router, the slot map (which also decides whether the layer misses), the readback copies, and the
/// expert kernels. The combine needs the CPU's share when its layer missed, so nothing after a missing layer's expert
/// kernels may run before the CPU has answered: that is what the arms do differently.
///
/// Every dispatch changes <c>State</c> by an order-sensitive integer function of its (step, layer, index), and a
/// combine after a miss mixes in what the CPU wrote, so <see cref="Verify"/> finds any dispatch that ran when it should
/// not have, did not run, ran twice or read stale CPU data.</summary>
internal sealed unsafe class PredicationChain
{
    private const int RowWords = 2112, NormOffset = 256, NormBytes = 2048 * 4;
    private const uint WorkGroups = 240;
    private const int Samples = 64, SampleStride = 211;

    private readonly SpikeDevice _device;
    private readonly SpikeKernel _work, _map;
    private readonly SpikeBuffer _state, _stateReadback, _rows, _readback, _markers, _flags, _count, _reset, _pattern,
        _extra, _args, _argsUpload;
    private readonly uint[] _expected = new uint[Samples];
    private readonly Queue<(int First, int End, ulong Fence, uint Pass)> _inFlight = new();
    private readonly int _layers, _ahead;
    private uint _step, _pass;
    private ChainArm _arm = new("");
    private ChainLoad _load = new("", 0, 0, 0, 0, 0);

    /// <summary>Rows that were wrong when they were read, and layers that ran or did not run against the pattern.</summary>
    public int RowErrors { get; private set; }

    /// <summary>Rows not yet right when their poll ended, by the marker or after 3 ms (poll arms only; read again after
    /// the fence).</summary>
    public int LateRows { get; private set; }

    /// <summary>CPU ms spent recording in the last step.</summary>
    public double RecordMs { get; private set; }

    public PredicationChain(SpikeDevice device, SpikeKernel work, SpikeKernel map, int layers, int ahead)
    {
        (_device, _work, _map, _layers, _ahead) = (device, work, map, layers, ahead);
        _state = device.Buffer((int)WorkGroups * 64 * 4, HeapType.Default);
        _stateReadback = device.Buffer((int)WorkGroups * 64 * 4, HeapType.Readback);
        _rows = device.Buffer(layers * RowWords * 4, HeapType.Default);
        _readback = device.Buffer(layers * RowWords * 4, HeapType.Readback);
        _markers = device.Buffer(layers * 4, HeapType.Readback);
        _flags = device.Buffer(16, HeapType.Default);
        _count = device.Buffer(16, HeapType.Default);
        _reset = device.Buffer(16, HeapType.Upload);
        _pattern = device.Buffer(layers * 4, HeapType.Upload);
        _extra = device.Buffer(NormBytes, HeapType.Upload);
        _args = device.Buffer(24, HeapType.Default);
        _argsUpload = device.Buffer(24, HeapType.Upload);
        new uint[] { 0, 0, 1, 0 }.CopyTo(_reset.Words(4));
        new uint[] { WorkGroups, 1, 1, RowWords / 64, 1, 1 }.CopyTo(_argsUpload.Words(6));
        device.Copy(_args, 0, _argsUpload, 0, 24);
        device.WaitSpin(device.Submit());
        ReadState().CopyTo(_expected);
    }

    // ------------------------------------------------------------------ steps

    /// <summary>Runs one step and returns its wall time in ms, from the first recorded command to the completed last
    /// combine.</summary>
    public double Step(ChainArm arm, ChainLoad load, bool[] misses)
    {
        (_arm, _load) = (arm, load);
        _step++;
        for (int l = 0; l < _layers; l++)
        {
            _pattern.Words(_layers)[l] = misses[l] ? 1u : 0u;
        }
        RecordMs = 0;
        long start = Stopwatch.GetTimestamp();
        if (arm.Group == 0)
        {
            RunSynchronous();
        }
        else
        {
            RunGroups();
        }
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        Expect(misses);
        return ms;
    }

    /// <summary>The engine's Cache-mode decode (RunDecodeMapped): the routing in one submission, the experts in a second,
    /// then the wait for the routing while the experts run.</summary>
    private void RunSynchronous()
    {
        bool extra = false;
        for (int l = 0; l < _layers; l++)
        {
            long t = Stopwatch.GetTimestamp();
            if (l == 0)
            {
                ResetFlags();
            }
            RecordRoute(l, extra);
            ulong route = _device.Submit();
            RecordExperts(l);
            _device.Submit();
            RecordMs += Stopwatch.GetElapsedTime(t).TotalMilliseconds;
            extra = false;
            if (_arm.Wait)
            {
                if (_arm.Event)
                {
                    _device.WaitEvent(route);
                }
                else
                {
                    _device.WaitSpin(route);
                }
                if (ReadRow(l))
                {
                    AnswerMiss(l);
                    extra = true;
                }
            }
        }
        Combine(_layers - 1, extra);
        _device.WaitSpin(_device.Submit());
    }

    /// <summary>Several layers per submission. A miss makes the GPU skip the rest of what was submitted; the CPU finds
    /// it, answers it and submits the rest again. At most <c>ahead</c> groups are submitted beyond the last one whose
    /// routing the CPU has read.</summary>
    private void RunGroups()
    {
        _inFlight.Clear();
        int next = 0;
        bool resume = false, tail = false;
        while (true)
        {
            if ((next < _layers || tail) && _inFlight.Count < _ahead &&
                (_inFlight.Count == 0 || !_device.IsComplete(_inFlight.Peek().Fence)))
            {
                int end = Math.Min(_layers, next + _arm.Group);
                _inFlight.Enqueue(RecordGroup(next, end, first: next == 0 || resume, resume));
                (next, resume, tail) = (end, false, false);
                continue;
            }
            (int First, int End, ulong Fence, uint Pass) group = _inFlight.Peek();
            int miss = _arm.Copies ? FindMiss(group) : -1;
            if (miss < 0)
            {
                _inFlight.Dequeue();
                if (group.End == _layers)
                {
                    _device.WaitSpin(group.Fence);
                    return;
                }
                continue;
            }
            // What is still queued skips itself; the flags are cleared behind it, in queue order.
            AnswerMiss(miss);
            _inFlight.Clear();
            (next, resume, tail) = (miss + 1, true, miss + 1 == _layers);
        }
    }

    private (int, int, ulong, uint) RecordGroup(int from, int to, bool first, bool resume)
    {
        long t = Stopwatch.GetTimestamp();
        _pass++;
        if (first)
        {
            ResetFlags();
        }
        else if (_arm.Skip == ChainSkip.Predication)
        {
            _device.Predicate(_flags, 0);
        }
        for (int l = from; l < to; l++)
        {
            RecordRoute(l, extra: resume && l == from);
            RecordExperts(l);
            if (_arm.Skip == ChainSkip.Predication)
            {
                // Everything from here on needs every layer so far to have hit. The flags are written by this
                // layer's map, which the predicate set one layer earlier covers.
                _device.Predicate(_flags, 0);
            }
            else if (_arm.Skip == ChainSkip.IndirectCount)
            {
                // The map runs under the count buffer, so it cannot write it: flags and count are two buffers.
                _device.Copy(_count, 0, _flags, 8, 4);
            }
        }
        if (to == _layers)
        {
            Combine(_layers - 1, extra: resume && from == to);
        }
        if (_arm.Skip == ChainSkip.Predication)
        {
            _device.EndPredicate();
        }
        ulong fence = _device.Submit();
        RecordMs += Stopwatch.GetElapsedTime(t).TotalMilliseconds;
        return (from, to, fence, _pass);
    }

    // -------------------------------------------------------------- recording

    private void ResetFlags()
    {
        if (_arm.Skip == ChainSkip.Predication)
        {
            _device.EndPredicate();
        }
        _device.Copy(_flags, 0, _reset, 0, 16);
        if (_arm.Skip == ChainSkip.IndirectCount)
        {
            _device.Copy(_count, 0, _reset, 8, 4);
        }
    }

    private void Work(uint id, uint iterations, bool extra)
    {
        bool indirect = _arm.Skip == ChainSkip.IndirectCount;
        _device.Dispatch(_work, WorkGroups, [id, iterations, 0, extra ? 1u : 0u], _extra, _state,
            args: indirect ? _args : null, count: indirect ? _count : null);
    }

    private void Combine(int layer, bool extra) => Work(Id(_step, layer, 255), _load.RouteIterations, extra);

    private void RecordRoute(int l, bool extra)
    {
        if (l > 0)
        {
            Combine(l - 1, extra);
        }
        for (int i = 0; i < _load.RouteDispatches; i++)
        {
            Work(Id(_step, l, i), _load.RouteIterations, extra: false);
        }
        if (!_arm.Copies)
        {
            return;
        }
        bool indirect = _arm.Skip == ChainSkip.IndirectCount;
        _device.Dispatch(_map, RowWords / 64, [Tag(l), (uint)l, RowWords], _pattern, _flags, _rows,
            args: indirect ? _args : null, argsOffset: 12, count: indirect ? _count : null);
        // As many copies as the engine records: ids, weights, slot table, norm, then the status word.
        int row = l * RowWords * 4;
        _device.Copy(_readback, row + 32, _rows, row + 32, 32);
        _device.Copy(_readback, row + 64, _rows, row + 64, 32);
        _device.Copy(_readback, row + 96, _rows, row + 96, 32);
        _device.Copy(_readback, row + NormOffset, _rows, row + NormOffset, NormBytes);
        _device.Copy(_readback, row, _rows, row, 8);
        if (_arm.Poll)
        {
            // Not predicated (only the methods the documentation lists are), so it also marks a skipped layer.
            _device.WriteImmediate(_markers, l * 4, _pass, WriteBufferImmediateMode.MarkerOut);
        }
    }

    private void RecordExperts(int l)
    {
        for (int i = 0; i < _load.ExpertDispatches; i++)
        {
            Work(Id(_step, l, 128 + i), _load.ExpertIterations, extra: false);
        }
    }

    // --------------------------------------------------------------- CPU side

    /// <summary>The first layer of the group that missed, or -1 when all of them hit.</summary>
    private int FindMiss((int First, int End, ulong Fence, uint Pass) group)
    {
        if (!_arm.Poll)
        {
            _device.WaitSpin(group.Fence);
        }
        for (int l = group.First; l < group.End; l++)
        {
            if (_arm.Poll)
            {
                // Bounded by the fence, whose own wait has a timeout.
                long end = Stopwatch.GetTimestamp() + 3 * Stopwatch.Frequency / 1000;
                while (Volatile.Read(ref ((uint*)_markers.Mapped)[l]) != group.Pass && !_device.IsComplete(group.Fence) &&
                       Stopwatch.GetTimestamp() < end)
                {
                    Thread.SpinWait(20);
                }
                if (!RowIsRight(l))
                {
                    _device.WaitSpin(group.Fence);
                    LateRows++;
                }
            }
            if (ReadRow(l))
            {
                return l;
            }
        }
        return -1;
    }

    private bool RowIsRight(int l)
    {
        uint tag = Tag(l);
        var row = (uint*)_readback.Mapped + l * RowWords;
        if (Volatile.Read(ref row[0]) != tag || row[1] != _pattern.Words(_layers)[l])
        {
            return false;
        }
        uint value = tag * 0x9E3779B1u;
        for (int i = 8; i < 32; i++)
        {
            if (row[i] != (value ^ (uint)i))
            {
                return false;
            }
        }
        return row[RowWords - 1] == (value ^ (RowWords - 1));
    }

    /// <summary>Checks a layer's row and returns whether the layer missed.</summary>
    private bool ReadRow(int l)
    {
        if (!RowIsRight(l))
        {
            RowErrors++;
        }
        return ((uint*)_readback.Mapped)[l * RowWords + 1] != 0;
    }

    /// <summary>The CPU's experts: a spin of their time, then their sum in the upload buffer.</summary>
    private void AnswerMiss(int l)
    {
        long end = Stopwatch.GetTimestamp() + (long)(_load.CpuMicroseconds * Stopwatch.Frequency / 1e6);
        while (Stopwatch.GetTimestamp() < end)
        {
            Thread.SpinWait(20);
        }
        Span<uint> extra = _extra.Words(NormBytes / 4);
        uint seed = Tag(l);
        for (int i = 0; i < extra.Length; i++)
        {
            extra[i] = ExtraWord(seed, (uint)i);
        }
    }

    // ----------------------------------------------------------- verification

    private uint Tag(int layer) => Id(_step, layer, 200);

    private static uint Id(uint step, int layer, int index) => (step << 16) | ((uint)layer << 8) | (uint)index;

    private static uint ExtraWord(uint seed, uint i) => (seed + i) * 0x2545F491u;

    /// <summary>Applies the step to the CPU's copy of the sampled state words (in the order the engine's scheme runs
    /// it).</summary>
    private void Expect(bool[] misses)
    {
        for (int l = 0; l < _layers; l++)
        {
            for (int i = 0; i < _load.RouteDispatches; i++)
            {
                Apply(Id(_step, l, i), null);
            }
            for (int i = 0; i < _load.ExpertDispatches; i++)
            {
                Apply(Id(_step, l, 128 + i), null);
            }
            Apply(Id(_step, l, 255), misses[l] && _arm.Copies && _arm.Wait ? Tag(l) : null);
        }
    }

    private void Apply(uint id, uint? extraSeed)
    {
        for (int k = 0; k < Samples; k++)
        {
            uint i = (uint)(k * SampleStride);
            uint s = _expected[k] ^ (id * 0x9E3779B1u);
            if (extraSeed is uint seed)
            {
                s ^= ExtraWord(seed, i & 2047);
            }
            _expected[k] = BitOperations.RotateLeft(s, 13) * 0x85EBCA6Bu + i;
        }
    }

    private uint[] ReadState()
    {
        _device.Copy(_stateReadback, 0, _state, 0, (int)WorkGroups * 64 * 4);
        _device.WaitSpin(_device.Submit());
        var words = new uint[Samples];
        for (int k = 0; k < Samples; k++)
        {
            words[k] = ((uint*)_stateReadback.Mapped)[k * SampleStride];
        }
        return words;
    }

    /// <summary>Whether the state matches the CPU's after every step so far. A mismatch is counted once: the CPU's copy
    /// then continues from the GPU's.</summary>
    public bool Verify()
    {
        uint[] actual = ReadState();
        bool same = actual.AsSpan().SequenceEqual(_expected);
        actual.CopyTo(_expected, 0);
        return same;
    }

    // ------------------------------------------------------------ calibration

    /// <summary>Burn iterations that make one work dispatch (with its barrier) take about <paramref name="us"/>: a line
    /// through two timed counts. The probe stops at 2 ms per region, far from a TDR.</summary>
    public uint Calibrate(double us)
    {
        const int dispatches = 32;
        _arm = new ChainArm("calibrate");
        double Region(uint iterations)
        {
            var samples = new double[9];
            for (int r = 0; r < samples.Length; r++)
            {
                samples[r] = _device.Time(null, () =>
                {
                    for (int i = 0; i < dispatches; i++)
                    {
                        Work(0, iterations, extra: false);
                    }
                });
            }
            Array.Sort(samples);
            return samples[samples.Length / 2] * 1000 / dispatches;
        }
        Region(1);
        double low = Region(1);
        uint high = 32;
        double top = Region(high);
        while (top * dispatches < 2000 && high < 1 << 16)
        {
            high *= 2;
            top = Region(high);
        }
        ReadState().CopyTo(_expected, 0);
        double slope = (top - low) / (high - 1);
        return slope <= 0 ? 1 : (uint)Math.Clamp((us - low) / slope + 1, 1, 1 << 17);
    }
}
