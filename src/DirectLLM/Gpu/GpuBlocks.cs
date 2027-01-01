using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Gpu;

/// <summary>A weight matrix resident in the GPU weight arena (GGUF layout). One type is widened on upload, exactly:
/// Q4_0 (Qwen4's MTP layer) to Q8_0, which has the matvec, GEMM and fused mixer kernels. BF16 stays BF16: its matvec
/// and GEMM widen each value to fp32 on the way in.
///
/// <see cref="Lora"/>: the LoRA adapters' pairs of the matrix (or of the matrices of a stack), which
/// <see cref="MatMul"/> adds after the product (llama.cpp's build_lora_mm).</summary>
internal readonly unsafe record struct GpuWeight(string Name, GgmlType Type, int Cols, int Rows, GpuBufferRange Range)
{
    /// <summary>The adapters' pairs, each at the row of the stack its matrix starts at; null without any.</summary>
    public GpuLoraPart[]? Lora { get; init; }

    /// <summary>A matrix the prefill stream copies into VRAM when <see cref="MatMul"/> is about to read it;
    /// <see cref="Range"/> is then empty.</summary>
    public StreamedMatrix? Streamed { get; init; }

    /// <summary>A Q4_0 matrix stored planar (<see cref="GpuKernels.Q4PlanarBytes"/>) for DirectML's Dequantize + GEMM
    /// instead of widened to Q8_0: where the <c>dml-gemm-q4</c> kernel path chose DirectML
    /// (<see cref="GpuBackend.Q4Planar"/>). <see cref="MatMul"/> runs it through <see cref="GpuKernels.MatMulQ4Planar"/>.</summary>
    public bool Planar { get; init; }

    /// <summary>The type and range for a kernel that reads the matrix itself (a fused kernel, the draft head's
    /// matvec): never a planar matrix, which runs only through <see cref="MatMul"/> (throws, naming the matrix).</summary>
    public (GgmlType Type, GpuBufferRange Range) Direct => Planar
        ? throw new InvalidOperationException(
            $"{Name}: a planar Q4_0 matrix runs only through GpuWeight.MatMul (see GpuWeight.PlanarEligible)")
        : (Type, Range);

    /// <summary>Layer matrices (blk.N.*) a load may store planar (<see cref="GpuBackend.Q4Planar"/>): the ones
    /// uploaded alone whose every product goes through <see cref="MatMul"/>. Never the output head (its decode is a
    /// matvec of the whole vocabulary, its DirectML GEMM would dequantize the vocabulary into a temporary), the
    /// Qwen4 hyper-connection mixers (fused kernels read them), routers, indexers or stacks (uploaded as Q8_0 rows).
    /// The output projections (attn_output, ffn_down, ffn_down_shexp, ssm_out) only with
    /// <paramref name="outputs"/>: their inputs and outputs carry the largest activations, which DirectML's fp16 GEMM
    /// may overflow on some models (debug key <c>dml-gemm-outputs</c>, docs/decisions.md).</summary>
    public static bool PlanarEligible(string name, bool outputs) =>
        name.EndsWith(".weight", StringComparison.Ordinal) && LayerRole(name) switch
        {
            "attn_q" or "attn_k" or "attn_v" or "attn_qkv" or "attn_gate" or "ffn_gate" or "ffn_up" or
                "ffn_gate_shexp" or "ffn_up_shexp" => true,
            { } role when IsOutputProjection(role) => outputs,
            _ => false,
        };

    /// <summary>Whether an F16 / F32 matrix's prefill GEMMs may run through DirectML where the <c>dml-gemm</c> path
    /// chose it: a layer matrix (blk.N.*, stacks included), not the output head (whose fp16 dequant temporary and
    /// scratch would be the vocabulary's), and an output projection only with <paramref name="outputs"/>.</summary>
    public static bool DmlDenseEligible(string name, bool outputs) =>
        LayerRole(name) is { } role && (outputs || !IsOutputProjection(role));

    private static bool IsOutputProjection(string role) =>
        role is "attn_output" or "ffn_down" or "ffn_down_shexp" or "ssm_out";

    /// <summary>"ffn_up" of "blk.3.ffn_up.weight" (".weight" and a row-range suffix "[a:b]" dropped), or null for a
    /// tensor outside the layers.</summary>
    private static string? LayerRole(string name)
    {
        if (!name.StartsWith("blk.", StringComparison.Ordinal))
        {
            return null;
        }
        int dot = name.IndexOf('.', 4);
        if (dot < 0 || !int.TryParse(name.AsSpan(4, dot - 4), out _))
        {
            return null;
        }
        string role = name[(dot + 1)..];
        int bracket = role.IndexOf('[');
        if (bracket >= 0)
        {
            role = role[..bracket];
        }
        return role.EndsWith(".weight", StringComparison.Ordinal) ? role[..^".weight".Length] : role;
    }

    /// <summary>The matrix <paramref name="name"/> in the weight arena, or where the backend builds a streamed layer
    /// (<see cref="GpuBackend.Streamed"/>) the one it copies there.</summary>
    public static GpuWeight Upload(GpuBackend b, GgufFile f, string name, int cols, int rows)
    {
        if (b.Streamed is { } streamed)
        {
            return streamed.Matrix(f, new MatrixTile(name, 0, rows, 0, cols), b.Lora);
        }
        GgufTensor t = f.GetTensor(name);
        if (t.Dims.Length > 2 || t.Ne(0) != cols || t.Ne(1) != rows)
        {
            throw new InvalidDataException($"{name}: expected {cols}x{rows}, got [{string.Join(", ", t.Dims)}]");
        }
        CheckSupported(t, cols);
        GpuWeight w = t.Type switch
        {
            GgmlType.Q4_0 when b.Q4Planar && PlanarEligible(name, b.Q4PlanarOutputs) && cols % 32 == 0 =>
                UploadPlanar(b, f, t, cols, rows),
            GgmlType.Q4_0 => UploadColumns(b, f, name, 0, cols, rows),
            _ => new GpuWeight(name, t.Type, cols, rows, b.UploadTensor(f, t)),
        };
        return w with { Lora = b.Lora?.Parts(name) };
    }

    /// <summary>Columns [<paramref name="colStart"/>, colStart + <paramref name="cols"/>) of every row of the
    /// <paramref name="rows"/>-row matrix <paramref name="name"/>, stored as <see cref="StoredType"/>: a matrix that
    /// multiplies one part of a concatenated input (the MTP layer's eh_proj over [embedding; hidden]). The range
    /// must start and end on block boundaries.</summary>
    public static GpuWeight UploadColumns(GpuBackend b, GgufFile f, string name, int colStart, int cols, int rows)
    {
        GgufTensor t = f.GetTensor(name);
        int n = checked((int)t.Ne(0));
        if (t.Dims.Length > 2 || t.Ne(1) != rows || colStart < 0 || cols <= 0 || colStart + cols > n)
        {
            throw new InvalidDataException(
                $"{name}: columns [{colStart}, {colStart + cols}) of {rows} rows, got [{string.Join(", ", t.Dims)}]");
        }
        CheckSupported(t, cols);
        int block = GgmlTypeInfo.BlockSize(t.Type);
        if (colStart % block != 0 || cols % block != 0)
        {
            throw new NotSupportedException($"{name}: columns [{colStart}, {colStart + cols}) split {t.Type} blocks");
        }
        GgmlType stored = StoredType(t.Type);
        long srcRow = GgmlTypeInfo.RowSize(t.Type, n);
        long srcStart = GgmlTypeInfo.RowSize(t.Type, colStart);
        long dstRow = GgmlTypeInfo.RowSize(stored, cols);
        var data = new byte[dstRow * rows];
        byte* src = f.TensorData(t);
        fixed (byte* dst = data)
        {
            for (long r = 0; r < rows; r++)
            {
                byte* s = src + r * srcRow;
                byte* d = dst + r * dstRow;
                if (t.Type == GgmlType.Q4_0)
                {
                    Q4_0ToQ8_0(s + srcStart, d, cols / 32);
                }
                else
                {
                    Buffer.MemoryCopy(s + srcStart, d, dstRow, dstRow);
                }
            }
            string label = colStart == 0 && cols == n ? name : $"{name}[{colStart}:{colStart + cols}]";
            GpuBufferRange range = b.Weights.Allocate((ulong)data.Length, label);
            b.Device.Upload(range, dst, (ulong)data.Length);
            return new GpuWeight(label, stored, cols, rows, range);
        }
    }

    /// <summary>A Q4_0 matrix in the planar layout (<see cref="GpuKernels.Q4PlanarBytes"/>), converted on the CPU.</summary>
    private static GpuWeight UploadPlanar(GpuBackend b, GgufFile f, GgufTensor t, int cols, int rows)
    {
        if (cols % 32 != 0)
        {
            throw new NotSupportedException($"{t.Name}: row length {cols} is not a multiple of 32");
        }
        var data = new byte[GpuKernels.Q4PlanarBytes(cols, rows)];
        fixed (byte* dst = data)
        {
            GpuKernels.Q4_0ToPlanar(f.TensorData(t), dst, cols, rows, 0, rows);
            GpuBufferRange range = b.Weights.Allocate((ulong)data.Length, t.Name);
            b.Device.Upload(range, dst, (ulong)data.Length);
            return new GpuWeight(t.Name, GgmlType.Q4_0, cols, rows, range) { Planar = true };
        }
    }

    /// <summary>Arena bytes of <paramref name="t"/> as <see cref="Upload"/> stores it with <paramref name="q4Planar"/>
    /// (<see cref="GpuBackend.Q4Planar"/>) and <paramref name="outputs"/> (<see cref="GpuBackend.Q4PlanarOutputs"/>): a
    /// Q4_0 matrix <see cref="PlanarEligible"/> planar, else <see cref="UploadBytes(GgufTensor)"/>.</summary>
    public static ulong UploadBytes(GgufTensor t, bool q4Planar, bool outputs = true) =>
        q4Planar && t.Type == GgmlType.Q4_0 && t.Dims.Length <= 2 && t.Ne(0) % 32 == 0 && PlanarEligible(t.Name, outputs)
            ? GpuKernels.Q4PlanarBytes(checked((int)t.Ne(0)), checked((int)t.Ne(1)))
            : UploadBytes(t);

    /// <summary>Whether the matrices <paramref name="names"/> (each <paramref name="cols"/> wide) can be uploaded as
    /// one by <see cref="UploadRows"/>: all present, 2-D, of one type the GPU keeps as it is.</summary>
    public static bool CanStackRows(GgufFile f, int cols, params string[] names)
    {
        GgmlType? type = null;
        foreach (string name in names)
        {
            if (f.FindTensor(name) is not { } t || t.Dims.Length > 2 || t.Ne(0) != cols ||
                StoredType(t.Type) != t.Type || Problem(t, cols) is not null || (type is { } ty && ty != t.Type))
            {
                return false;
            }
            type = t.Type;
        }
        return names.Length > 0;
    }

    /// <summary>The matrices <paramref name="names"/> stacked by rows into one weight (their rows in order): one
    /// matmul computes all their outputs, each row exactly as its own matrix would (a matvec's rows are
    /// independent; see <see cref="CanStackRows"/> for what can be stacked). <paramref name="rows"/>: each matrix's
    /// row count, checked.</summary>
    public static GpuWeight UploadRows(GpuBackend b, GgufFile f, string label, int cols, string[] names, int[] rows)
    {
        if (!CanStackRows(f, cols, names) || names.Length != rows.Length)
        {
            throw new InvalidDataException($"{label}: {string.Join(", ", names)} cannot be stacked");
        }
        GgufTensor[] ts = names.Select(f.GetTensor).ToArray();
        ulong total = 0;
        for (int i = 0; i < ts.Length; i++)
        {
            if (ts[i].Ne(1) != rows[i])
            {
                throw new InvalidDataException($"{names[i]}: expected {cols}x{rows[i]}, got [{string.Join(", ", ts[i].Dims)}]");
            }
            total += (ulong)ts[i].ByteSize;
        }
        GpuBufferRange range = b.Weights.Allocate(total, label);
        ulong offset = 0;
        foreach (GgufTensor t in ts)
        {
            b.UploadFileBytes(range.Slice(offset, (ulong)t.ByteSize), f, t);
            offset += (ulong)t.ByteSize;
        }
        List<GpuLoraPart>? lora = null;
        for (int i = 0, row = 0; i < names.Length; row += rows[i], i++)
        {
            if (b.Lora?.Parts(names[i], row) is { } parts)
            {
                (lora ??= []).AddRange(parts);
            }
        }
        return new GpuWeight(label, ts[0].Type, cols, rows.Sum(), range) { Lora = lora?.ToArray() };
    }

    /// <summary>Q4_0 blocks {half d; uint8 qs[16]} to Q8_0 blocks {half d; int8 qs[32]}: the same d, element j the
    /// nibble minus 8 (exact).</summary>
    internal static void Q4_0ToQ8_0(byte* src, byte* dst, int blocks)
    {
        for (int i = 0; i < blocks; i++, src += 18, dst += 34)
        {
            dst[0] = src[0];
            dst[1] = src[1];
            for (int j = 0; j < 16; j++)
            {
                int q = src[2 + j];
                dst[2 + j] = (byte)(sbyte)((q & 0xF) - 8);
                dst[18 + j] = (byte)(sbyte)((q >> 4) - 8);
            }
        }
    }

    /// <summary>The type a GGUF type is stored as in VRAM (<see cref="Upload"/>).</summary>
    public static GgmlType StoredType(GgmlType type) => type switch
    {
        GgmlType.Q4_0 => GgmlType.Q8_0,
        _ => type,
    };

    /// <summary>Arena bytes of <paramref name="t"/> as <see cref="Upload"/> stores it (Q4_0 widened to Q8_0).</summary>
    public static ulong UploadBytes(GgufTensor t) =>
        (ulong)GgmlTypeInfo.RowSize(StoredType(t.Type), t.Ne(0)) * (ulong)(t.ElementCount / t.Ne(0));

    public static void CheckSupported(GgufTensor t, int cols)
    {
        if (Unsupported(t, cols) is { } problem)
        {
            throw problem;
        }
    }

    /// <summary><see cref="Problem"/> as the exception a load throws: a type without GPU kernels, or a row length
    /// they do not cover; null when the GPU holds the weight.</summary>
    public static UnsupportedModelException? Unsupported(GgufTensor t, int cols) =>
        Problem(t, cols) is { } problem
            ? new UnsupportedModelException(GpuKernels.SupportsMatMul(StoredType(t.Type))
                ? UnsupportedModelReason.Feature : UnsupportedModelReason.QuantType, problem) { Device = ComputeDevice.Gpu }
            : null;

    /// <summary>Why the GPU matmul kernels cannot use <paramref name="t"/> with rows of <paramref name="cols"/>, or
    /// null when they can.</summary>
    public static string? Problem(GgufTensor t, int cols)
    {
        GgmlType type = StoredType(t.Type);
        if (!GpuKernels.SupportsMatMul(type))
        {
            return $"{t.Name}: weight type {t.Type} has no GPU kernel";
        }
        return cols % GpuKernels.RowGranularity(type) != 0
            ? $"{t.Name}: row length {cols} is not a multiple of {GpuKernels.RowGranularity(type)}"
            : null;
    }

    /// <summary>Rows [<paramref name="start"/>, start + <paramref name="count"/>) of this matrix as a weight of its
    /// own (a part of a <see cref="UploadRows"/> stack). The range runs on to the end of the stack's: the kernels
    /// may read a few bytes past the last row (the arena's tail padding), which the rows after it provide.</summary>
    public GpuWeight RowRange(int start, int count)
    {
        if (Planar)
        {
            throw new NotSupportedException($"{Name}: rows of a planar Q4_0 matrix are not one range");
        }
        ulong row = (ulong)GgmlTypeInfo.RowSize(Type, Cols);
        ulong offset = (ulong)start * row;
        if (start < 0 || count <= 0 || start + count > Rows)
        {
            throw new ArgumentOutOfRangeException(nameof(start), $"rows [{start}, {start + count}) of {Rows}");
        }
        GpuLoraPart[]? lora = null;
        if (Lora is { } parts)
        {
            // A view is one matrix of the stack (or the stack): it keeps the pairs of the matrices inside it.
            lora = parts.Where(p => p.RowStart >= start && p.RowStart + p.Pair.NOut <= start + count)
                .Select(p => p with { RowStart = p.RowStart - start }).ToArray();
            if (parts.Any(p => p.RowStart < start + count && p.RowStart + p.Pair.NOut > start) &&
                lora.Length != parts.Count(p => p.RowStart < start + count && p.RowStart + p.Pair.NOut > start))
            {
                throw new ArgumentException($"{Name}: rows [{start}, {start + count}) split a LoRA target");
            }
        }
        return new GpuWeight($"{Name}[{start}:{start + count}]", Type, Cols, count,
            Range.Slice(offset, Range.Length - offset)) { Lora = lora is { Length: > 0 } ? lora : null };
    }

    /// <summary>Y (+)= X W^T for <paramref name="n"/> rows of X, then the adapters' terms (<see cref="Lora"/>) added.</summary>
    public void MatMul(GpuKernels k, GpuBufferRange x, int n, GpuBufferRange y, bool accumulate = false)
    {
        GpuBufferRange w = Streamed?.Load() ?? Range;
        if (Planar)
        {
            k.MatMulQ4Planar(w, Cols, Rows, x, n, y, accumulate);
        }
        else
        {
            k.MatMul(Type, w, Cols, Rows, x, n, y, accumulate,
                dml: k.DenseGemmPath != DmlGemmPath.Own && DmlDenseEligible(Name, k.DmlGemmOutputs));
        }
        if (Lora is { } parts)
        {
            foreach (GpuLoraPart p in parts)
            {
                k.Lora(p.Pair, x, Cols, n, y, Rows, p.RowStart);
            }
        }
    }
}

/// <summary>KV storage of one layer in VRAM: K and V rows (<see cref="ModelConfig.Kv"/>), the allocated ones of every
/// position or, with a sliding window, of the last ones (<see cref="KvWindow"/>). It starts with
/// <see cref="KvCache.InitialPositions"/> (or the capacity when that is smaller) and grows as the context fills
/// (<see cref="Resize"/>), so a long context costs its VRAM only once a conversation
/// needs it (in a full card <see cref="KvCache.HoldCapacity"/> grows it at once). Where the device has
/// tiled buffers (<see cref="GpuDevice.TiledBuffers"/>) K and V reserve the capacity and map heaps of at most 64 MiB as
/// they grow, in place; elsewhere a resize makes new buffers, copies the valid rows on the GPU and releases the old
/// ones after the GPU is done with them.</summary>
internal sealed class GpuKvLayer : IKvLayer
{
    private readonly GpuDevice _device;
    private readonly int _kRowBytes, _vRowBytes, _layer;
    private readonly GpuBackend? _owner;
    private readonly KvWindow _window;
    private readonly GpuBuffer? _move;
    private int _rows;

    // The last move: the open list it was recorded in, and Origin before it.
    private (ulong Epoch, int Origin)? _moved;

    /// <param name="owner">Counts the layer's VRAM and refuses (<see cref="OutOfVideoMemoryException"/>) what does
    /// not fit (<see cref="GpuBackend.TakeKv"/>); null: no check.</param>
    /// <param name="window">Which positions the layer keeps; null: all.</param>
    /// <param name="move">Scratch for the rows a sliding-window layer moves (<see cref="MakeRoom"/>), shared by the layers;
    /// needed when the layer can drop rows.</param>
    public GpuKvLayer(GpuDevice device, int layer, int capacity, int kRowBytes, int vRowBytes, GpuBackend? owner = null,
        KvWindow? window = null, GpuBuffer? move = null)
    {
        _device = device;
        _kRowBytes = kRowBytes;
        _vRowBytes = vRowBytes;
        _layer = layer;
        _owner = owner;
        Capacity = capacity;
        _window = window ?? new KvWindow(capacity, 0);
        _move = move;
        _rows = Math.Min(_window.Rows, KvCache.Step);
        (K, V) = Create(_rows);
        if (move is not null)
        {
            device.WorkDiscarded += OnWorkDiscarded;
        }
    }

    private ulong KBytes(int rows) => (ulong)rows * (ulong)_kRowBytes;
    private ulong VBytes(int rows) => (ulong)rows * (ulong)_vRowBytes;
    private ulong RowBytes(int rows) => KBytes(rows) + VBytes(rows);

    /// <summary>Rows the storage needs to hold the positions up to <paramref name="positions"/>.</summary>
    private int RowsAt(int positions) => Math.Clamp(positions - Origin, 1, _window.Rows);

    private (GpuBuffer K, GpuBuffer V) Create(int rows)
    {
        ulong kBytes = KBytes(rows), vBytes = VBytes(rows);
        _owner?.TakeKv(kBytes + vBytes);
        GpuBuffer? k = null;
        try
        {
            if (_device.TiledBuffers)
            {
                // Tiled: every row reserved, the first ones mapped; Resize maps more without a copy (KvTiles).
                k = _device.CreateTiledBuffer(KBytes(_window.Rows), kBytes, $"kv.{_layer}.k");
                return (k, _device.CreateTiledBuffer(VBytes(_window.Rows), vBytes, $"kv.{_layer}.v"));
            }
            k = _device.CreateBuffer(kBytes, GpuBufferKind.Device, $"kv.{_layer}.k");
            return (k, _device.CreateBuffer(vBytes, GpuBufferKind.Device, $"kv.{_layer}.v"));
        }
        catch
        {
            k?.Dispose();
            _owner?.GiveKv(kBytes + vBytes);
            throw;
        }
    }

    /// <summary>Resize of tiled K and V (<see cref="GpuDevice.MapTiles"/>): the rows stay where they are, so growing
    /// maps the new tiles (heaps of at most 64 MiB, each placed in VRAM on its own) and needs neither a copy nor old and
    /// new storage at once; shrinking releases the heaps past the rows kept.</summary>
    private void ResizeTiles(int rows)
    {
        ulong before = RowBytes(_rows), after = RowBytes(rows);
        if (after > before)
        {
            _owner?.TakeKv(after - before);
            try
            {
                _device.MapTiles(K, KBytes(rows));
                _device.MapTiles(V, VBytes(rows));
            }
            catch
            {
                _device.MapTiles(K, KBytes(_rows));
                _owner?.GiveKv(after - before);
                throw;
            }
        }
        else
        {
            _device.MapTiles(K, KBytes(rows));
            _device.MapTiles(V, VBytes(rows));
            _owner?.GiveKv(before - after);
        }
        _rows = rows;
    }

    public GpuBuffer K { get; private set; }
    public GpuBuffer V { get; private set; }
    public int Capacity { get; }
    public int Allocated => _rows == _window.Rows ? Capacity : Math.Min(Capacity, Origin + _rows);
    public int Origin => _window.Origin;
    public int MaxBatch => _window.MaxBatch;
    public string Device => "gpu";
    public long Bytes => (long)RowBytes(_rows);

    public long BytesAt(int positions) => (long)RowBytes(RowsAt(positions));

    /// <summary>The slot of <paramref name="pos0"/> for a batch of <paramref name="n"/> tokens (<see cref="KvWindow.Slot"/>).</summary>
    public int Slot(int pos0, int n) => _window.Slot(pos0, n, _rows);

    /// <summary>Records the move through the shared scratch (a buffer cannot be copied onto itself).</summary>
    public void MakeRoom(int pos0, int n)
    {
        int next = _window.Next(pos0, n);
        if (next == Origin)
        {
            return;
        }
        GpuBuffer move = _move ?? throw new InvalidOperationException($"kv.{_layer}: no scratch to move rows through");
        foreach ((GpuBuffer rows, int rowBytes) in ((GpuBuffer, int)[])[(K, _kRowBytes), (V, _vRowBytes)])
        {
            ulong from = (ulong)(next - Origin) * (ulong)rowBytes, bytes = (ulong)(pos0 - next) * (ulong)rowBytes;
            // Towards slot 0 a piece only overwrites rows that moved before it.
            for (ulong at = 0; at < bytes; at += move.Size)
            {
                ulong piece = Math.Min(move.Size, bytes - at);
                _device.Copy(move, 0, rows, from + at, piece);
                _device.Copy(rows, at, move, 0, piece);
            }
        }
        _moved = (_device.OpenEpoch, Origin);
        _window.MoveTo(next);
    }

    /// <summary>One submission takes the moves of every layer.</summary>
    public void CommitRoom()
    {
        if (_moved?.Epoch == _device.OpenEpoch)
        {
            _owner!.Submit("kv move");
        }
    }

    /// <summary>A move that never ran left the rows where they were.</summary>
    private void OnWorkDiscarded()
    {
        if (_moved is { } move && move.Epoch == _device.DiscardedEpoch)
        {
            _window.MoveTo(move.Origin);
            _moved = null;
        }
    }

    public int RestorableLength(int length) => _window.RestorableLength(length);

    public void Truncate(int length) => _window.Truncate(length);

    public long SaveBytes(int length) => (long)RowBytes(length - Origin);

    public void Resize(int positions, int length)
    {
        int rows = RowsAt(Math.Clamp(positions, Math.Max(1, length), Capacity));
        if (rows == _rows)
        {
            return;
        }
        if (K.Tiled)
        {
            ResizeTiles(rows);
            return;
        }
        (GpuBuffer k, GpuBuffer v) = Create(rows);
        int kept = Math.Max(0, length - Origin);
        try
        {
            // The copies go out before the layer takes the new buffers: work that is discarded, by this submission or a
            // failed forward later, would take the rows with it.
            _device.Copy(k, 0, K, 0, KBytes(kept));
            _device.Copy(v, 0, V, 0, VBytes(kept));
            _device.Flush("kv resize");
        }
        catch
        {
            k.Dispose();
            v.Dispose();
            _owner?.GiveKv(RowBytes(rows));
            throw;
        }
        // The old buffers go before the next layer grows: old and new storage of every layer at once would overcommit
        // the VRAM the plan holds (Windows then places buffers in system memory: decode fell 25-50% at 32K-128K).
        Release();
        (K, V, _rows) = (k, v, rows);
    }

    public static ulong BytesFor(int capacity, ModelConfig c) => (ulong)capacity * (ulong)c.KvRowBytes;

    public KvRowLayout Layout => new(KvLayerKind.Kv, _kRowBytes, _vRowBytes);

    public KvLayerState Save(int length) => SaveRows(Origin, length);

    public KvLayerState SaveRows(int first, int end, KvLayerState? reuse = null)
    {
        int slot = _window.SlotOfRange(first, end, _rows);
        byte[] k = KvLayerState.Room(reuse?.K, (long)KBytes(end - first));
        byte[] v = KvLayerState.Room(reuse?.V, (long)VBytes(end - first));
        _device.Readback(K, k, KBytes(slot));
        _device.Readback(V, v, VBytes(slot));
        return new KvLayerState { Length = end, Start = first, MinLength = _window.MinLength, K = k, V = v };
    }

    public void LoadRows(KvLayerState rows)
    {
        (byte[] k, byte[] v) = rows.Rows(_kRowBytes, _vRowBytes);
        _window.MoveTo(_window.OriginForRows(rows.Start, rows.Length));
        int skip = Math.Max(0, Origin - rows.Start);
        int slot = _window.SlotOfRange(rows.Start + skip, rows.Length, _rows);
        // Upload returns once it has read all of the source (into staging): the caller may overwrite the arrays then.
        _device.Upload<byte>(K, k.AsSpan(skip * _kRowBytes), KBytes(slot));
        _device.Upload<byte>(V, v.AsSpan(skip * _vRowBytes), VBytes(slot));
    }

    public void Load(KvLayerState state)
    {
        (ReadOnlyMemory<byte> k, ReadOnlyMemory<byte> v) = _window.Load(state, Capacity, _kRowBytes, _vRowBytes);
        if (state.Length > Allocated)
        {
            Resize(state.Length, 0);
        }
        _device.Upload(K, k.Span);
        _device.Upload(V, v.Span);
    }

    private void Release()
    {
        _owner?.GiveKv(RowBytes(_rows));
        K.Dispose();
        V.Dispose();
    }

    public void Dispose()
    {
        _device.WorkDiscarded -= OnWorkDiscarded;
        Release();
    }
}

/// <summary>The dense attention body on the GPU: Wo · attention(rope(qk_norm(Wq,Wk,Wv · input))), with the layer's KV
/// cache in VRAM. The config's <see cref="AttentionStyle"/> picks the variant of the prologue (qk_norm_rope's
/// defines) and whether the output is gated by a projection of its own (attn_gate); its layer's kind picks the rotation
/// (<see cref="ModelConfig.HasRope"/>) and the sliding window (<see cref="ModelConfig.WindowOf"/>). Qwen3, Qwen2, Llama,
/// Granite and Muse Glimmer run it under <see cref="GpuPreNormAttention"/>.</summary>
internal sealed class GpuDenseAttention : IGpuAttentionBody
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange? _qkNorm;
    private readonly GpuWeight _wq, _wk, _wv, _wo;
    private readonly GpuWeight? _wg;

    /// <summary>The projection biases: q [q_dim] and k | v [2][kv_dim]; null without them.</summary>
    private readonly (GpuBufferRange Q, GpuBufferRange Kv)? _bias;

    /// <summary>q|k (and v, and then the gate, when they have their type) stacked by rows (<see cref="StackedParts"/>): a
    /// one-token step projects them in one matvec into <see cref="ScratchNames.Qkvz"/>, each row as before; other batches
    /// use the parts (_wq, _wk, _wv, _wg are views of it).</summary>
    private readonly GpuWeight? _stack;
    private readonly int _stacked;

    public int Layer { get; }

    public GpuDenseAttention(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        CheckShapes(c);
        string p = $"blk.{layer}.";
        _qkNorm = c.Attention.QkNorm
            ? backend.UploadVectors(f, p + "attn_qk_norm", c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight")
            : default(GpuBufferRange?);
        if (c.Attention.Bias)
        {
            _bias = (backend.UploadVectors(f, p + "attn_q_bias", c.QDim, p + "attn_q.bias"),
                backend.UploadVectors(f, p + "attn_kv_bias", c.KvDim, p + "attn_k.bias", p + "attn_v.bias"));
        }
        string[] names = Projections(c, p);
        int[] rows = [c.QDim, c.KvDim, c.KvDim, c.QDim];
        _stacked = backend.Streamed is null ? StackedParts(f, c, p) : 0;
        if (_stacked > 0)
        {
            _stack = GpuWeight.UploadRows(backend, f, p + _stacked switch { 4 => "attn_q+k+v+gate", 3 => "attn_q+k+v", _ => "attn_q+k" },
                c.EmbeddingLength, names[.._stacked], rows[.._stacked]);
        }
        var parts = new GpuWeight[names.Length];
        for (int i = 0, row = 0; i < names.Length; row += rows[i], i++)
        {
            parts[i] = i < _stacked ? _stack!.Value.RowRange(row, rows[i])
                : GpuWeight.Upload(backend, f, names[i], c.EmbeddingLength, rows[i]);
        }
        (_wq, _wk, _wv, _wg) = (parts[0], parts[1], parts[2], parts.Length > 3 ? parts[3] : null);
        _wo = GpuWeight.Upload(backend, f, p + "attn_output.weight", c.QDim, c.EmbeddingLength);
    }

    /// <summary>The projections of the block's input: q, k, v and the separate gate.</summary>
    private static string[] Projections(ModelConfig c, string p) =>
        [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", .. c.Attention.SeparateGate ? [p + "attn_gate.weight"] : Array.Empty<string>()];

    /// <summary>How many of <see cref="Projections"/> are stacked into one matrix: all when they share a type, 2 when only q
    /// and k do (Q4_K_M keeps v at Q6_K in half the layers), else 0.</summary>
    private static int StackedParts(GgufFile f, ModelConfig c, string p)
    {
        string[] names = Projections(c, p);
        for (int parts = names.Length; parts >= 2; parts--)
        {
            if (GpuWeight.CanStackRows(f, c.EmbeddingLength, names[..parts]))
            {
                return parts;
            }
        }
        return 0;
    }

    /// <summary>Throws when the GPU attention kernels do not cover the config: head dims 64, 128 or 256, and
    /// qk_norm_rope rotates whole heads (a [slot][head_dim] table; only the gated attention rotates part of a
    /// head).</summary>
    public static void CheckShapes(ModelConfig c)
    {
        if (c.HeadDim is not (64 or 128 or 256))
        {
            throw new NotSupportedException($"GPU attention supports head_dim 64, 128 or 256, not {c.HeadDim}");
        }
        GpuKernels.CheckKvFormats(c.Kv);
        if (c.RopeDims != c.HeadDim)
        {
            throw new NotSupportedException($"GPU RoPE needs rope dims == head_dim ({c.RopeDims} vs {c.HeadDim})");
        }
    }

    /// <summary>The body's manifest: its weights in upload order and its decode kernels (q, k, v, qk_norm_rope,
    /// attention split and combine, o; with a separate gate its projection and sigmoid_gate).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        int parts = StackedParts(f, c, p);
        string[] names = Projections(c, p);
        WeightSpec[] projections =
        [
            .. parts > 0 ? [WeightSpec.StackedMatrix(f, names[..parts])] : Array.Empty<WeightSpec>(),
            .. names[parts..].Select(n => WeightSpec.Matrix(f, n)),
        ];
        WeightSpec[] qkNorm = c.Attention.QkNorm
            ? [WeightSpec.Vectors(c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight")]
            : [];
        WeightSpec[] bias = c.Attention.Bias
            ? [WeightSpec.Vectors(c.QDim, p + "attn_q.bias"), WeightSpec.Vectors(c.KvDim, p + "attn_k.bias", p + "attn_v.bias")]
            : [];
        return BlockManifest.Of((c.Attention.SeparateGate ? 9 : 7) - (parts > 0 ? parts - 1 : 0) + GpuKernels.KvDecodeKernels(c),
        [
            .. qkNorm,
            .. bias,
            .. projections,
            WeightSpec.Matrix(f, p + "attn_output.weight"),
        ], () => CheckShapes(c));
    }

    /// <summary>Scratch of the attention parts (this body, <see cref="GpuGatedAttention"/>): Q, K, V, the
    /// attention output, the RoPE table (<see cref="GpuBackend.RopeTable"/>, grown with the context), the separate gate,
    /// what the sliding-window layers move their rows through and the fp16 rows of a quantized cache before their
    /// pack.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
    [
        ScratchBuffer.PerToken(ScratchNames.Q, c.QDim),
        ScratchBuffer.PerToken(ScratchNames.K, c.KvDim),
        ScratchBuffer.PerToken(ScratchNames.V, c.KvDim),
        ScratchBuffer.PerToken(ScratchNames.Att, c.QDim),
        ScratchBuffer.OfContext(ScratchNames.Rope, (_, context) => (ulong)context * (ulong)c.RopeDims * 4),
        ScratchBuffer.PerToken(ScratchNames.Qkvz, c.QDim + 2 * c.KvDim + (c.Attention.SeparateGate ? c.QDim : 0)),
        .. c.Attention.SeparateGate ? [ScratchBuffer.PerToken(ScratchNames.AttGate, c.QDim)] : Array.Empty<ScratchBuffer>(),
        .. c.Kv == KvFormats.F16 ? Array.Empty<ScratchBuffer>() : [ScratchBuffer.PerToken(ScratchNames.KvPack, GpuKernels.KvPackFloats(c))],
        .. c.SlidingLayers is null ? Array.Empty<ScratchBuffer>()
            : [ScratchBuffer.OfBatch(ScratchNames.KvMove, _ => (ulong)KvWindow.Gap * (ulong)Math.Max(c.KRowBytes, c.VRowBytes))],
    ];

    /// <summary>VRAM of one session's KV cache at <paramref name="contextSize"/> positions.</summary>
    public static ulong SessionBytes(ModelConfig c, int contextSize) => GpuKvLayer.BytesFor(contextSize, c);

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.RopeTable(capacity);
        var window = new KvWindow(capacity, _b.Config.WindowOf(Layer), _b.WindowReserve);
        // Now, not when the rows first move: that is in the middle of a conversation.
        GpuBuffer? move = window.Rows < capacity ? _b.Scratch[ScratchNames.KvMove] : null;
        return new GpuKvLayer(_b.Device, Layer, capacity, _b.Config.KRowBytes, _b.Config.VRowBytes, _b, window, move);
    }

    public void Begin(int n, in BlockContext ctx)
    {
        ((GpuKvLayer)ctx.KvOf(Layer)).Slot(ctx.Pos0, n);
    }

    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        var kv = (GpuKvLayer)ctx.KvOf(Layer);
        int slot0 = kv.Slot(ctx.Pos0, n);
        if (n == 1 && _stack is { } stack)
        {
            RecordStacked(stack, input, kv, slot0, output.Range, accumulate);
            return;
        }
        GpuBackend b = _b;
        GpuKernels k = b.Kernels;
        _wq.MatMul(k, input, n, b.Q);
        _wk.MatMul(k, input, n, b.K);
        _wv.MatMul(k, input, n, b.V);
        Rotate(b.K, b.V, kv, n, slot0, qIn: null);
        Attend(kv, n, slot0, _wg is { } wg ? ProjectGate(wg, input, n) : default(GpuBufferRange?), output.Range, accumulate);
    }

    /// <summary>The body for one token with the stacked projection: [q | k (| v (| gate))] in one matvec, then
    /// qk_norm_rope reading q from it (the same values, so the same bits).</summary>
    private void RecordStacked(in GpuWeight stack, GpuBufferRange input, GpuKvLayer kv, int slot0, GpuBufferRange output,
        bool accumulate)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        GpuKernels k = b.Kernels;
        GpuBuffer qkv = b.Scratch[ScratchNames.Qkvz];
        stack.MatMul(k, input, 1, qkv);
        GpuBufferRange v = qkv.Slice((ulong)(c.QDim + c.KvDim) * 4);
        if (_stacked < 3)
        {
            _wv.MatMul(k, input, 1, b.V);
            v = b.V;
        }
        GpuBufferRange? gate = null;
        if (_wg is { } wg)
        {
            gate = _stacked == 4 ? qkv.Slice((ulong)(c.QDim + 2 * c.KvDim) * 4) : ProjectGate(wg, input, 1);
        }
        Rotate(qkv.Slice((ulong)c.QDim * 4), v, kv, 1, slot0, qIn: qkv);
        Attend(kv, 1, slot0, gate, output, accumulate);
    }

    /// <summary>The prologue after the projections (qk_norm_rope): Q in place, or from <paramref name="qIn"/>, and the K and
    /// V rows into the cache. The kernel reads the angles by slot, so its table starts at the cache's first
    /// position.</summary>
    private void Rotate(GpuBufferRange key, GpuBufferRange value, GpuKvLayer kv, int n, int slot0, GpuBufferRange? qIn)
    {
        ModelConfig c = _b.Config;
        GpuBufferRange rope = _b.RopeTable(kv.Capacity);
        rope = rope.Slice((ulong)kv.Origin * (ulong)c.RopeDims * 4);
        // Without QK norm the kernel does not read the norms, but the binding needs a buffer: any one.
        _b.Kernels.QkNormRope(_b.Q, key, value, _qkNorm ?? rope, rope, kv.K, kv.V, n, slot0, c.HeadCount, c.HeadCountKv,
            c.HeadDim, c.RmsEps, qIn: qIn, style: c.Attention, bias: _bias, rotate: c.HasRope(Layer));
    }

    /// <summary>The separate gate's projection, before its sigmoid.</summary>
    private GpuBufferRange ProjectGate(in GpuWeight wg, GpuBufferRange input, int n)
    {
        GpuBuffer gate = _b.Scratch[ScratchNames.AttGate];
        wg.MatMul(_b.Kernels, input, n, gate);
        return gate;
    }

    /// <summary>The body from the rotated queries on: attention over the cache, the separate gate if there is one, and
    /// the output projection.</summary>
    private void Attend(GpuKvLayer kv, int n, int slot0, GpuBufferRange? gate, GpuBufferRange output, bool accumulate)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        GpuKernels k = b.Kernels;
        k.Attention(b.Q, kv.K, kv.V, b.Att, b.Partials, b.AttentionSlots, n, slot0, c.HeadCount, c.HeadCountKv,
            c.HeadDim, c.WindowOf(Layer));
        if (gate is { } g)
        {
            k.SigmoidGate(g, b.Att, n, c.QDim, c.HeadDim, separate: true);
        }
        _wo.MatMul(k, b.Att, n, output, accumulate);
    }

    public void Dispose()
    {
    }
}

/// <summary>The dense SwiGLU FFN body on the GPU: W_down · (silu(W_gate · input) * (W_up · input)). In a streamed layer
/// (<see cref="GpuBackend.Streamed"/>) it runs in tiles of the hidden units, whose outputs add up.</summary>
internal sealed class GpuDenseFfnBody : IGpuBody
{
    private readonly GpuBackend _b;
    private readonly (GpuWeight Gate, GpuWeight Up, GpuWeight Down)[] _tiles;

    public int Layer { get; }

    public GpuDenseFfnBody(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        string gate = p + "ffn_gate.weight", up = p + "ffn_up.weight", down = p + "ffn_down.weight";
        int nEmbd = c.EmbeddingLength, units = c.FeedForwardLength;
        if (backend.Streamed is { } s)
        {
            _tiles = Enumerable.Range(0, (units + s.FfnTile - 1) / s.FfnTile).Select(i =>
            {
                int at = i * s.FfnTile, n = Math.Min(s.FfnTile, units - at);
                return (s.Matrix(f, new MatrixTile(gate, at, n, 0, nEmbd), backend.Lora),
                    s.Matrix(f, new MatrixTile(up, at, n, 0, nEmbd), backend.Lora),
                    s.Matrix(f, new MatrixTile(down, 0, nEmbd, at, n), backend.Lora));
            }).ToArray();
            return;
        }
        _tiles =
        [
            (GpuWeight.Upload(backend, f, gate, nEmbd, units), GpuWeight.Upload(backend, f, up, nEmbd, units),
                GpuWeight.Upload(backend, f, down, units, nEmbd)),
        ];
    }

    /// <summary>The body's manifest: its weights in upload order and its decode kernels (gate, up, silu,
    /// down).</summary>
    public static BlockManifest Manifest(GgufFile f, int layer)
    {
        string p = $"blk.{layer}.";
        return BlockManifest.Of(4,
        [
            WeightSpec.Matrix(f, p + "ffn_gate.weight"),
            WeightSpec.Matrix(f, p + "ffn_up.weight"),
            WeightSpec.Matrix(f, p + "ffn_down.weight"),
        ]);
    }

    /// <summary>Scratch: the gate and up activations.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
    [
        ScratchBuffer.PerToken(ScratchNames.Gate, c.FeedForwardLength),
        ScratchBuffer.PerToken(ScratchNames.Up, c.FeedForwardLength),
    ];

    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        GpuBackend b = _b;
        GpuKernels k = b.Kernels;
        foreach ((GpuWeight gate, GpuWeight up, GpuWeight down) in _tiles)
        {
            gate.MatMul(k, input, n, b.Gate);
            up.MatMul(k, input, n, b.Up);
            k.SiluMul(b.Gate, b.Up, n * gate.Rows);
            down.MatMul(k, b.Gate, n, output.Range, accumulate);
            accumulate = true;
        }
    }

    public void Dispose()
    {
    }
}
