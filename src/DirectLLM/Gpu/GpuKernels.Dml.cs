namespace DirectLLM.Gpu;

// GpuKernels: the DirectML prefill attention path (DmlAttention) next to the own attention kernel.
internal sealed partial class GpuKernels
{
    /// <summary>The DirectML MultiheadAttention that prefill batches go through where <see cref="KernelPaths"/> take
    /// the <see cref="PrefillAttentionPath.Dml"/> path (<see cref="PrefillAttention.KernelFor"/>) and it
    /// <see cref="Gpu.DmlAttention.Applies"/>; null = own kernels only. Set by the model builder when the plan
    /// reserves its VRAM.</summary>
    public DmlAttention? DmlAttention { get; set; }

    /// <summary>Whether the last <see cref="Attention"/> call ran through DirectML (for tests).</summary>
    public bool LastAttentionUsedDml { get; private set; }

    /// <summary>DirectML passes recorded per submission at most, in query-key pairs over heads: twice the own
    /// kernel's budget, since DirectML runs ~2.5x faster (a 256 x 8K pass of 32 heads takes ~18 ms).</summary>
    private long DmlWorkBudget => AttentionWorkBudget > long.MaxValue / 2 ? long.MaxValue : 2 * AttentionWorkBudget;

    /// <summary>Records the batch through DirectML when it applies; false = run the own kernel (no DirectML attention,
    /// not applicable, a shape over the reserved VRAM, or DirectML failed, which disables it with one warning).
    /// Device loss, running out of video memory and failures outside DirectML (submits, own dispatches) are not
    /// caught.</summary>
    private bool TryDmlAttention(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache,
        GpuBufferRange output, int n, int pos0, int nHead, int nKv, int hd)
    {
        if (DmlAttention is not { } dml || !dml.Applies(n, pos0) || nKv <= 0 || nHead % nKv != 0 ||
            hd is not (64 or 128 or 256))
        {
            return false;
        }
        ulong qBytes = (ulong)nHead * (ulong)hd * 4, kvRow = (ulong)nKv * (ulong)hd * 2;
        int rowsAvailable = (int)Math.Min(Math.Min(q.Length, output.Length) / qBytes, int.MaxValue);
        int capacity = (int)Math.Min(Math.Min(kCache.Length, vCache.Length) / kvRow, int.MaxValue);
        int end = pos0 + n;
        if (end > capacity || n > rowsAvailable)
        {
            return false; // the own path reports the bad ranges
        }
        int rows = DmlAttention.Rows(n, DmlAttention.KeyBucket(end, capacity), dml.RowCap, rowsAvailable);
        if (rows == 0)
        {
            return false;
        }
        List<(int T0, int Keys)> passes = DmlAttention.PassPlan(n, pos0, rows, capacity);
        if (passes.Any(p => p.Keys % 4 != 0))
        {
            return false; // the mask kernel writes 4 keys per thread
        }
        try
        {
            if (!dml.Prepare(passes.Select(p => (rows, p.Keys))))
            {
                return false;
            }
            // Slots [end, keys) of the last passes are padding: masked, but MHA1 still multiplies them, and stale
            // entries there (an older, longer conversation of the session) may be NaN, Inf or huge. They hold no
            // valid position (the cache is valid up to end after this batch), so zero them.
            int maxKeys = passes.Max(p => p.Keys);
            if (maxKeys > end)
            {
                ulong from = (ulong)end * kvRow, bytes = (ulong)(maxKeys - end) * kvRow;
                using GpuDevice.TimingScope region = Region("attention.dml_pad");
                ZeroFill(kCache.Slice(from, bytes));
                ZeroFill(vCache.Slice(from, bytes));
            }
            long work = 0;
            foreach ((int t0, int keys) in passes)
            {
                long pairs = (long)rows * keys * nHead;
                if (work > 0 && work + pairs > DmlWorkBudget)
                {
                    if (Submitter is { } submit)
                    {
                        submit("attention slice");
                    }
                    else
                    {
                        _gpu.Submit("attention slice");
                    }
                    work = 0;
                }
                work += pairs;
                using GpuDevice.TimingScope region = Region("attention.dml");
                GpuBufferRange mask = dml.Mask(rows, keys).Slice(0, DmlAttention.MaskBytes(rows, keys));
                uint total = (uint)(((long)rows * keys / 4 + 255) / 256);
                uint mx = Math.Min(total, 65535u);
                _gpu.Dispatch(Kernel(KernelId.AttnMask), mx, (total + mx - 1) / mx, 1,
                    [(uint)rows, (uint)keys, (uint)(pos0 + t0), mx], [], [mask]);
                dml.Record(q.Slice((ulong)t0 * qBytes, (ulong)rows * qBytes), kCache.Slice(0, (ulong)keys * kvRow),
                    vCache.Slice(0, (ulong)keys * kvRow), output.Slice((ulong)t0 * qBytes, (ulong)rows * qBytes), mask,
                    rows, keys);
            }
        }
        catch (DmlAttentionException e) when (!_gpu.IsLost)
        {
            // Only DirectML's own failures: device loss, out of video memory and submit errors propagate. Whatever
            // was recorded is overwritten: the own kernel writes every output row.
            dml.Disable(e);
            return false;
        }
        LastAttentionUsedDml = true;
        LastAttentionPasses = passes.Count;
        return true;
    }

    /// <summary>Zeroes <paramref name="range"/> (a multiple of 16 bytes).</summary>
    private void ZeroFill(GpuBufferRange range)
    {
        if (range.Length == 0)
        {
            return;
        }
        if (range.Length % 16 != 0 || range.Length / 16 > uint.MaxValue)
        {
            throw new ArgumentException($"zero fill: {range} must be a multiple of 16 bytes");
        }
        uint count = (uint)(range.Length / 16);
        uint total = (count + 255) / 256;
        uint gx = Math.Min(total, 65535u);
        _gpu.Dispatch(Kernel(KernelId.Zero), gx, (total + gx - 1) / gx, 1, [count, gx], [], [range]);
    }
}
