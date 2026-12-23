using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

// GpuKernels: routed experts: router top-k, the pair map, the expert matvec and GEMM over paged slots, SwiGLU and
// the weighted combine.
internal sealed partial class GpuKernels
{
    /// <summary>Weight types with routed-expert kernels (matvec_expert / gemm_expert). Q4_0 has only these (Qwen4's
    /// MTP layer); its dense matrices are widened to Q8_0 on upload (<see cref="GpuWeight.Upload"/>).</summary>
    public static bool SupportsExperts(GgmlType type) =>
        type is GgmlType.Q4_0 or GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K || IsLowBit(type);

    /// <summary>Router softmax + top-k per token: ids [n x k] (uint) and renormalized weights [n x k]. A NaN or
    /// infinite logit sets the uint at word <paramref name="statusWord"/> of <paramref name="status"/> to 1 (the ids
    /// stay distinct and in range).</summary>
    public void MoeTopK(GpuBufferRange logits, GpuBufferRange ids, GpuBufferRange weights, int n, int nExp, int k,
        GpuBufferRange status, int statusWord = 0)
    {
        if (nExp <= 0 || nExp > 256 || k <= 0 || k > 32 || k > nExp || n <= 0 || n > 65535)
        {
            throw new ArgumentException($"moe_topk: {n} tokens, top-{k} of {nExp} (at most 256 experts, k <= 32)");
        }
        logits.Require((ulong)n * (ulong)nExp * 4, "router logits");
        ids.Require((ulong)n * (ulong)k * 4, "expert ids");
        weights.Require((ulong)n * (ulong)k * 4, "expert weights");
        if (statusWord < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(statusWord));
        }
        status.Require((ulong)(statusWord + 1) * 4, "top-k status");
        using GpuDevice.TimingScope region = Region("moe_topk");
        _gpu.Dispatch(Kernel(KernelId.MoeTopK), (uint)n, 1, 1, [(uint)nExp, (uint)k, (uint)statusWord], [logits],
            [ids, weights, status]);
    }

    /// <summary>T[p] = map[mapBase + ids[p]] for p in [0, pairs): the expert kernels' slot table from routed ids
    /// and a per-(layer, expert) slot map (<see cref="ExpertPages.Skip"/> = not cached).</summary>
    public void MoeMap(GpuBufferRange ids, GpuBufferRange map, int mapBase, int nExp, GpuBufferRange table, int pairs)
    {
        if (pairs <= 0 || pairs > 65535 * 64 || mapBase < 0)
        {
            throw new ArgumentException($"moe_map: {pairs} pairs, map base {mapBase}");
        }
        ids.Require((ulong)pairs * 4, "moe_map ids");
        map.Require((ulong)(mapBase + nExp) * 4, "moe_map map");
        table.Require((ulong)pairs * 4, "moe_map table");
        using GpuDevice.TimingScope region = Region("moe_map");
        _gpu.Dispatch(Kernel(KernelId.MoeMap), (uint)((pairs + 63) / 64), 1, 1, [(uint)pairs, (uint)mapBase],
            [ids, map], [table]);
    }

    /// <summary>The kernel of <see cref="MoeMapReadback"/>.</summary>
    internal static KernelSpec MoeMapReadbackSpec { get; } = new("moe_map.hlsl",
        new Dictionary<string, string> { ["READBACK"] = "1" });

    /// <summary><see cref="MoeMap"/> that also writes <paramref name="sources"/> and the table into
    /// <paramref name="to"/>, a buffer of <see cref="GpuBufferKind.HostReadback"/> the CPU reads after the submission's
    /// fence: the direct decode readback, in the bytes <see cref="MoeReadback.RecordCopies"/> writes, between the two
    /// sequence words the CPU checks (<see cref="MoeReadback.Arrived"/>).</summary>
    public void MoeMapReadback(in MoeRouteSources sources, GpuBufferRange map, int mapBase, int nExp, GpuBufferRange table,
        MoeReadback to)
    {
        int pairs = sources.Pairs;
        ulong bytes = (ulong)pairs * 4, normBytes = sources.Norm.Length, hiddenBytes = sources.Hidden.Length;
        if (pairs <= 0 || mapBase < 0 || sources.Norm.IsEmpty || normBytes % 16 != 0 || hiddenBytes % 16 != 0 ||
            normBytes > 65535UL * 1024 || hiddenBytes > 65535UL * 1024 || pairs > 65535 * 64)
        {
            throw new ArgumentException(
                $"moe_map readback: {pairs} pairs, map base {mapBase}, {normBytes} + {hiddenBytes} bytes of activations");
        }
        MoeReadbackLayout at = to.Layout;
        ulong status = (ulong)sources.StatusWord * 4;
        sources.Ids.Require(bytes, "moe_map ids");
        sources.Weights.Require(bytes, "moe_map weights");
        sources.Status.Require(status + 4, "moe_map status");
        map.Require((ulong)(mapBase + nExp) * 4, "moe_map map");
        table.Require(bytes, "moe_map table");
        // Every part must end where the next one starts (Ids, Weights, Norm, Table, Status, Hidden).
        if (at.Ids + bytes > at.Weights || at.Weights + bytes > at.Norm || at.Norm + normBytes > at.Table ||
            at.Table + bytes > at.Status || at.Status + status + 4 > at.Hidden || at.Hidden + hiddenBytes > at.Tail ||
            at.Tail + 4 > at.Size)
        {
            throw new ArgumentException($"moe_map readback: {pairs} pairs and {normBytes} + {hiddenBytes} bytes do not fit {at}");
        }
        uint normRows = (uint)(normBytes / 16), hiddenRows = (uint)(hiddenBytes / 16);
        uint threads = Math.Max((uint)pairs, Math.Max(normRows, hiddenRows));
        using GpuDevice.TimingScope region = Region("moe_map");
        _gpu.Dispatch(Kernel(KernelId.MoeMapReadback), (threads + 63) / 64, 1, 1,
            [(uint)pairs, (uint)mapBase, (uint)at.Ids, (uint)at.Weights, (uint)at.Table, (uint)(at.Status + status),
                (uint)sources.StatusWord, (uint)at.Norm, normRows, (uint)at.Hidden, hiddenRows,
                to.NextSequence(), (uint)at.Tail],
            [sources.Ids, map, sources.Weights, sources.Status, sources.Norm,
                sources.Hidden.IsEmpty ? sources.Norm : sources.Hidden],
            [table, to.Buffer]);
    }

    private static void CheckExpertMatrix(GgmlType type, ExpertPages pages, ulong offset, int nIn, int nOut, string what)
    {
        if (!SupportsExperts(type))
        {
            throw new NotSupportedException($"{what}: no expert kernel for {type}");
        }
        if (nIn <= 0 || nOut <= 0 || nIn % RowGranularity(type) != 0 || offset % 4 != 0)
        {
            throw new ArgumentException($"{what}: {type} {nIn}x{nOut} at slot offset {offset}");
        }
        if (offset + WeightBytes(type, nIn, nOut) + WeightTailPadding > pages.SlotStride)
        {
            throw new ArgumentException($"{what}: matrix at {offset} does not fit a {pages.SlotStride}-byte slot");
        }
    }

    /// <summary>One matvec per (token, expert) pair: Y[p] = W_slot(T[p]) · X[p / xDiv] for p in [0, pairs). The
    /// matrix sits at <paramref name="offset"/> inside each slot. T[p] = <see cref="ExpertPages.Skip"/> zeroes Y[p].</summary>
    public void MatVecExpert(GgmlType type, ExpertPages pages, ulong offset, int nIn, int nOut, GpuBufferRange x,
        int xDiv, GpuBufferRange table, int pairs, GpuBufferRange y)
    {
        CheckExpertMatrix(type, pages, offset, nIn, nOut, "matvec_expert");
        if (pairs <= 0 || pairs > 65535 || xDiv <= 0)
        {
            throw new ArgumentException($"matvec_expert: {pairs} pairs, x_div {xDiv}");
        }
        x.Require((ulong)((pairs + xDiv - 1) / xDiv) * (ulong)nIn * 4, "matvec_expert X");
        table.Require((ulong)pairs * 4, "matvec_expert slot table");
        y.Require((ulong)pairs * (ulong)nOut * 4, "matvec_expert Y");
        (_, int unit, int wtype) = MatVecInfo(type);
        (int tpr, int nr, int rpg) = MatVecShape(type, nIn / unit);
        if (MatVecShapeOverride?.Invoke(type, -nIn, nOut) is (int t, int n, int g))
        {
            (tpr, nr, rpg) = (t, n, g);
        }
        ComputeKernel kernel = Kernel(KernelId.MatVecExpert, wtype, tpr, nr, rpg);
        int rowsPerGroup = rpg * nr;
        uint total = (uint)((nOut + rowsPerGroup - 1) / rowsPerGroup);
        using GpuDevice.TimingScope region = Region("matvec_expert", type);
        _gpu.Dispatch(kernel, total, 1, (uint)pairs,
            [(uint)nIn, (uint)nOut, total, 0u, (uint)pages.SlotStride, (uint)offset, (uint)pages.SlotsPerPage,
                (uint)xDiv, 0u],
            ExpertSrvs(pages, x, table), [y]);
    }

    // SRVs of the expert kernels: the slot pages at t0..t(MaxPages - 1), then X and the slot table.
    private readonly GpuBufferRange[] _expertSrvs = new GpuBufferRange[ExpertPages.MaxPages + 2];

    private GpuBufferRange[] ExpertSrvs(ExpertPages pages, GpuBufferRange x, GpuBufferRange table)
    {
        for (int i = 0; i < ExpertPages.MaxPages; i++)
        {
            _expertSrvs[i] = pages.Page(i);
        }
        _expertSrvs[ExpertPages.MaxPages] = x;
        _expertSrvs[ExpertPages.MaxPages + 1] = table;
        return _expertSrvs;
    }

    /// <summary>The kernel <see cref="GemmExpert"/> compiles for a tile shape on the int8 path or the fp32 one (for
    /// <see cref="ShaderCompiler.Precompile"/>).</summary>
    internal static KernelSpec ExpertGemmSpec(GgmlType type, int bm, int bn, int nb, bool int8)
    {
        Dictionary<string, string> defines = Defines(("WTYPE", MatVecInfo(type).WType), ("BM", bm), ("BN", bn));
        if (int8)
        {
            defines["NB"] = nb.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        return int8
            ? new KernelSpec("gemm_q8_expert.hlsl", defines, Int8Profile, CompileCost: bm * bn / 8192.0)
            : new KernelSpec("gemm_expert.hlsl", defines, CompileCost: bm * bn / 4096.0);
    }

    /// <summary>Activations of routed experts quantized for the int8 GEMMs: the copy, the byte offset of its scales
    /// and the values per scale (<see cref="ActivationBlock"/>).</summary>
    internal readonly record struct QuantizedRows(GpuBufferRange Xq, uint ScaleOffset, int Block);

    /// <summary>Whether the expert GEMMs of <paramref name="type"/> over rows of <paramref name="nIn"/> run on int8 dot
    /// products (the dense choice of the type's class).</summary>
    public bool Int8Experts(GgmlType type, int nIn) =>
        SupportsInt8Gemm(type) && (Paths.Int8Classes & ClassOf(type)) != 0 && nIn % ActivationBlock(type) == 0;

    /// <summary>The place of a quantized copy of X [rows][nIn] for <paramref name="type"/> in the
    /// <see cref="QuantScratch"/> from byte <paramref name="offset"/> on, or null when it does not fit. Any GEMM that
    /// quantizes its own input overwrites the scratch.</summary>
    public QuantizedRows? QuantizedPlace(int rows, int nIn, GgmlType type, ulong offset)
    {
        ulong bytes = QuantizedActivationBytes(rows, nIn);
        if (_quantScratch is not { } scratch || offset + bytes > scratch.Length)
        {
            return null;
        }
        return new QuantizedRows(scratch.Slice(offset, bytes), (uint)((ulong)rows * (ulong)nIn), ActivationBlock(type));
    }

    /// <summary>Quantizes X [rows][nIn] into <paramref name="to"/>.</summary>
    public void Quantize(GpuBufferRange x, int rows, int nIn, QuantizedRows to)
    {
        x.Require((ulong)rows * (ulong)nIn * 4, "quantize X");
        _xqSource = null; // the shared copy at the start of the scratch may be overwritten
        RecordQuantize(x, rows, nIn, to.Block, to.Xq, to.ScaleOffset);
    }

    /// <summary>Grouped expert GEMM: for each tile {slot, start, count} of the table (12 bytes each, at the start of
    /// <paramref name="table"/>), Y[order[start + r]] = W_slot · X[order[start + r] / xDiv] for r &lt; count
    /// (count &lt;= the run's rows). order[] (uint pair ids) starts at byte <paramref name="orderOffset"/>. The runs'
    /// tiles must not share a pair. <paramref name="quantized"/>: X as int8 already (<paramref name="x"/> is then not
    /// read); null: this quantizes it where the int8 GEMM runs.</summary>
    public void GemmExpert(GgmlType type, ExpertPages pages, ulong offset, int nIn, int nOut, GpuBufferRange x,
        int xRows, int xDiv, GpuBufferRange table, ulong orderOffset, int orderCount, ReadOnlySpan<ExpertTileRun> runs,
        int pairs, GpuBufferRange y, QuantizedRows? quantized = null)
    {
        CheckExpertMatrix(type, pages, offset, nIn, nOut, "gemm_expert");
        if (xDiv <= 0 || orderOffset % 4 != 0)
        {
            throw new ArgumentException($"gemm_expert: x_div {xDiv}, order at {orderOffset}");
        }
        foreach (ExpertTileRun run in runs)
        {
            if (run.Tiles <= 0 || run.Tiles > 65535 || run.Tile0 < 0 || run.Bm is not (16 or 32 or 48 or 64) ||
                run.Bn is not (64 or 128) || run.Nb is not (1 or 2 or 4))
            {
                throw new ArgumentException($"gemm_expert: {run}");
            }
            table.Require(Math.Max((ulong)(run.Tile0 + run.Tiles) * 12, orderOffset + (ulong)orderCount * 4),
                "gemm_expert tiles");
        }
        x.Require((ulong)xRows * (ulong)nIn * 4, "gemm_expert X");
        y.Require((ulong)pairs * (ulong)nOut * 4, "gemm_expert Y");
        (_, _, int wtype) = MatVecInfo(type);
        bool int8 = quantized is not null;
        GpuBufferRange input = x;
        uint dsOff = 0;
        if (quantized is { } q)
        {
            if (!SupportsInt8Gemm(type) || q.Block != ActivationBlock(type))
            {
                throw new ArgumentException($"gemm_expert: activations quantized per {q.Block} for {type}");
            }
            (input, dsOff) = (q.Xq, q.ScaleOffset);
        }
        else if (SupportsInt8Gemm(type) && QuantizeActivations(x, xRows, nIn, type, out GpuBufferRange xq, out dsOff))
        {
            int8 = true;
            input = xq;
        }
        // One timing region for the runs: a region per dispatch would serialize them.
        using (GpuDevice.TimingScope region = Region(int8 ? "gemm_expert_q8" : "gemm_expert", type))
        using (_gpu.DisjointWrites(y))
        {
            foreach (ExpertTileRun run in runs)
            {
                uint gx = (uint)((nOut + run.Bn - 1) / run.Bn);
                if (int8)
                {
                    _gpu.Dispatch(Kernel(KernelId.GemmExpertQ8, wtype, run.Bm, run.Bn, run.Nb), gx, (uint)run.Tiles, 1,
                        [(uint)pairs, (uint)nOut, (uint)nIn, (uint)pages.SlotStride, (uint)offset,
                            (uint)pages.SlotsPerPage, (uint)xDiv, (uint)orderOffset, (uint)run.Tile0, dsOff],
                        ExpertSrvs(pages, input, table), [y]);
                }
                else
                {
                    _gpu.Dispatch(Kernel(KernelId.GemmExpert, wtype, run.Bm, run.Bn), gx, (uint)run.Tiles, 1,
                        [(uint)pairs, (uint)nOut, (uint)nIn, (uint)pages.SlotStride, (uint)offset,
                            (uint)pages.SlotsPerPage, (uint)xDiv, (uint)orderOffset, (uint)run.Tile0],
                        ExpertSrvs(pages, input, table), [y]);
                }
            }
        }
        if (int8 && quantized is null)
        {
            KeepQuantized(y);
        }
    }

    /// <summary>Whether <see cref="MoeSwigluTiles"/> covers expert rows of <paramref name="nff"/> with its output for a
    /// down projection of <paramref name="down"/> (null: fp32).</summary>
    public static bool SwigluTilesCover(int nff, GgmlType? down) =>
        nff % (down is { } t ? ActivationBlock(t) : 32) == 0;

    /// <summary><see cref="MoeSwiglu"/> for the pairs of the tile <paramref name="runs"/> only, into fp32 rows
    /// (<paramref name="a"/>) or, with <paramref name="quantized"/>, straight into the int8 rows the down GEMM reads
    /// (the bits <see cref="Quantize"/> gives).</summary>
    public void MoeSwigluTiles(GpuBufferRange gu, GpuBufferRange a, QuantizedRows? quantized, int pairs, int nff,
        GpuBufferRange table, ulong orderOffset, ReadOnlySpan<ExpertTileRun> runs, bool split, GpuBufferRange? lora)
    {
        int qk = quantized?.Block ?? 0;
        if (pairs <= 0 || nff <= 0 || nff % Math.Max(32, qk) != 0)
        {
            throw new ArgumentException($"moe_swiglu_tile: {pairs} pairs, nff {nff}, blocks of {qk}");
        }
        ulong count = (ulong)pairs * (ulong)nff;
        gu.Require(count * 8, "moe_swiglu_tile GU");
        lora?.Require(count * 8, "moe_swiglu_tile LoRA terms");
        a.Require(count * 4, "moe_swiglu_tile A");
        GpuBufferRange to = a;
        uint dsOff = 0;
        if (quantized is { } q)
        {
            (to, dsOff) = (q.Xq, q.ScaleOffset);
            _xqSource = null;
        }
        ComputeKernel kernel = Kernel(KernelId.MoeSwigluTile, split ? 1 : 0, lora is null ? 0 : 1, qk);
        using GpuDevice.TimingScope region = Region("moe_swiglu");
        using GpuDevice.DisjointWriteScope scope = _gpu.DisjointWrites(to);
        foreach (ExpertTileRun run in runs)
        {
            uint gx = (uint)((run.Bm * (nff / 32) + 63) / 64);
            _gpu.Dispatch(kernel, gx, (uint)run.Tiles, 1,
                [(uint)nff, (uint)pairs, (uint)orderOffset, (uint)run.Tile0, (uint)run.Bm, dsOff],
                [gu, lora ?? gu, table], [to]);
        }
    }

    /// <summary>A[p] = silu(GU[p][0, nff)) * GU[p][nff, 2 nff) for <paramref name="pairs"/> rows; with
    /// <paramref name="split"/>, GU holds all gate rows [pairs][nff] followed by all up rows [pairs][nff].
    /// <paramref name="lora"/>: the LoRA adapters' gate and up terms in GU's layout, added to GU first.</summary>
    public void MoeSwiglu(GpuBufferRange gu, GpuBufferRange a, int pairs, int nff, bool split = false,
        GpuBufferRange? lora = null)
    {
        if (pairs <= 0 || nff <= 0 || nff % 4 != 0)
        {
            throw new ArgumentException($"moe_swiglu: {pairs} pairs, nff {nff}");
        }
        ulong count = (ulong)pairs * (ulong)nff;
        gu.Require(count * 8, "moe_swiglu GU");
        lora?.Require(count * 8, "moe_swiglu LoRA terms");
        a.Require(count * 4, "moe_swiglu A");
        uint groups = (uint)((count / 4 + 255) / 256);
        uint gx = Math.Min(groups, 65535u);
        uint gy = (groups + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("moe_swiglu");
        _gpu.Dispatch(Kernel(KernelId.MoeSwiglu, split ? 1 : 0, lora is null ? 0 : 1), gx, gy, 1,
            [(uint)nff, (uint)count, gx], [gu, lora ?? gu], [a]);
    }

    /// <summary>H[t] += sum_j w[t k + j] D[t k + j] (+ E[t]) over pairs whose slot is not
    /// <see cref="ExpertPages.Skip"/>.</summary>
    public void MoeCombine(GpuBufferRange d, GpuBufferRange weights, GpuBufferRange table, GpuBufferRange? extra,
        GpuBufferRange hidden, int n, int nEmbd, int k)
    {
        if (n <= 0 || n > 65535 || nEmbd % 4 != 0 || k <= 0)
        {
            throw new ArgumentException($"moe_combine: n {n}, n_embd {nEmbd}, k {k}");
        }
        ulong pairs = (ulong)n * (ulong)k;
        d.Require(pairs * (ulong)nEmbd * 4, "moe_combine D");
        weights.Require(pairs * 4, "moe_combine weights");
        table.Require(pairs * 4, "moe_combine slots");
        hidden.Require((ulong)n * (ulong)nEmbd * 4, "moe_combine H");
        extra?.Require((ulong)n * (ulong)nEmbd * 4, "moe_combine E");
        using GpuDevice.TimingScope region = Region("moe_combine");
        _gpu.Dispatch(Kernel(KernelId.MoeCombine), (uint)((nEmbd / 4 + 255) / 256), (uint)n, 1,
            [(uint)nEmbd, (uint)k, extra is null ? 0u : 1u], [d, weights, table, extra ?? weights], [hidden]);
    }
}

/// <summary>Where routed experts live in VRAM for the expert kernels: up to <see cref="MaxPages"/> page buffers of
/// fixed-size slots; slot s is page s / <see cref="SlotsPerPage"/> at byte (s % SlotsPerPage) * SlotStride. Unused
/// page bindings repeat the last page.</summary>
internal readonly record struct ExpertPages
{
    /// <summary>Page bindings of the expert kernels (t0..t15). Pages stay small (<see cref="GpuMoeOptions.MaxPageBytes"/>)
    /// because Windows places each buffer whole: large ones may not find room in VRAM another process fragments, and
    /// then the whole buffer lives in system memory.</summary>
    public const int MaxPages = 16;

    /// <summary>Slot-table value of a pair the GPU skips (computed on the CPU).</summary>
    public const uint Skip = 0xFFFFFFFFu;

    private readonly GpuBufferRange[] _pages;

    public ExpertPages(IReadOnlyList<GpuBufferRange> pages, ulong slotStride, int slotsPerPage)
    {
        if (pages.Count is 0 or > MaxPages)
        {
            throw new ArgumentException($"{pages.Count} expert pages; 1 to {MaxPages} are bound", nameof(pages));
        }
        _pages = pages.ToArray();
        SlotStride = slotStride;
        SlotsPerPage = slotsPerPage;
    }

    public ulong SlotStride { get; }
    public int SlotsPerPage { get; }

    /// <summary>Pages actually backed by distinct buffers.</summary>
    public int Count => _pages.Length;

    /// <summary>One page holding every slot (resident experts of one layer).</summary>
    public static ExpertPages Single(GpuBufferRange page, ulong slotStride) => new([page], slotStride, int.MaxValue);

    /// <summary>The buffer bound at page <paramref name="i"/> (the last page past <see cref="Count"/>).</summary>
    public GpuBufferRange Page(int i) => _pages[Math.Min(i, _pages.Length - 1)];
}
