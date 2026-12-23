using DirectLLM.Model;

namespace DirectLLM.Gpu;

// GpuKernels: attention: the QK norm + RoPE prologue with the KV-cache store, and causal GQA attention (per head or
// per GQA group, chunked over the keys, sliced by tokens).
internal sealed partial class GpuKernels
{
    /// <summary>Per-head QK RMSNorm + NEOX RoPE for Q (in place, optionally
    /// rounded to fp16) and K, and the fp16 KV-cache store of K and V at slots
    /// [pos0, pos0 + n). <c>norms</c> holds q_norm then k_norm
    /// (head_dim floats each); <c>rope</c> is the [slot][head_dim]
    /// cos/sin table. <c>style</c> (default Qwen3's) picks the
    /// variant: without QK norm <c>norms</c> is not read; with
    /// biases <c>bias</c> holds the q bias [q_dim] and the k | v
    /// bias [2][kv_dim]; interleaved RoPE; the query scale.</summary>
    /// <summary>Simulated int8 KV rows (debug key kv-sim): after each K/V write, the rows written are replaced by
    /// what an int8 cache with one fp16 scale per row and KV head gives back (kv_quant_sim.hlsl).</summary>
    public KvSimulation KvSimulation => Paths.KvSimulation;

    /// <summary>Applies <see cref="KvSimulation"/> to rows [pos0, pos0 + n) of the caches.</summary>
    private void SimulateKv(GpuBufferRange kCache, GpuBufferRange vCache, int n, int pos0, int nKv, int hd)
    {
        if (KvSimulation == KvSimulation.None || hd is not (64 or 128 or 256))
        {
            return;
        }
        bool rotate = KvSimulation.HasFlag(KvSimulation.Rotate);
        ComputeKernel kernel = _gpu.GetKernel("kv_quant_sim.hlsl", Defines(("HD", hd)));
        foreach ((KvSimulation part, GpuBufferRange cache, int rot) in
                 new[] { (KvSimulation.K, kCache, hd), (KvSimulation.V, vCache, 64) })
        {
            if (KvSimulation.HasFlag(part))
            {
                _gpu.Dispatch(kernel, (uint)nKv, (uint)n, 1, [(uint)(nKv * hd), (uint)pos0, rotate ? (uint)rot : 0u],
                    [], [cache]);
            }
        }
    }

    public void QkNormRope(GpuBufferRange q, GpuBufferRange k, GpuBufferRange v, GpuBufferRange norms,
        GpuBufferRange rope, GpuBufferRange kCache, GpuBufferRange vCache, int n, int pos0, int nHead, int nKv,
        int hd, float eps, bool roundQ, GpuBufferRange? qIn = null, AttentionStyle? style = null,
        (GpuBufferRange Q, GpuBufferRange Kv)? bias = null)
    {
        style ??= AttentionStyle.Qwen3;
        if (style.Bias != bias.HasValue)
        {
            throw new ArgumentException("qk_norm_rope: the biases must be given exactly when the style has them");
        }
        // HD/4 threads per head and a tree reduction over them: HD/4 must be a power of two.
        if (hd < 8 || hd > 512 || !System.Numerics.BitOperations.IsPow2(hd) || n <= 0 || n > 65535 || pos0 < 0)
        {
            throw new ArgumentException(
                $"qk_norm_rope: head_dim {hd} (a power of two from 8 to 512), n {n}, pos0 {pos0}");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        ulong slots = (ulong)(pos0 + n);
        q.Require((ulong)n * qDim * 4, "Q");
        k.Require((ulong)n * kvDim * 4, "K");
        v.Require((ulong)n * kvDim * 4, "V");
        if (style.QkNorm)
        {
            norms.Require((ulong)hd * 8, "q/k norm weights");
        }
        rope.Require(slots * (ulong)hd * 4, "rope table");
        kCache.Require(slots * kvDim * 2, "K cache");
        vCache.Require(slots * kvDim * 2, "V cache");
        qIn?.Require((ulong)n * qDim * 4, "Q in");
        bias?.Q.Require(qDim * 4, "q bias");
        bias?.Kv.Require(kvDim * 8, "k/v bias");
        int flags = (qIn is null ? 0 : QkQIn) | (style.QkNorm ? 0 : QkNoNorm) | (style.Bias ? QkBias : 0)
            | (style.Interleaved ? QkInterleaved : 0);
        ComputeKernel kernel = Kernel(KernelId.QkNormRope, hd, flags);
        using GpuDevice.TimingScope region = Region("qk_norm_rope");
        ReadOnlySpan<uint> constants =
        [
            (uint)nHead, (uint)nKv, (uint)pos0, BitConverter.SingleToUInt32Bits(eps), roundQ ? 1u : 0u,
            (uint)qDim, (uint)kvDim, BitConverter.SingleToUInt32Bits(style.QueryScale),
        ];
        (uint gx, uint gy) = ((uint)(nHead + 2 * nKv), (uint)n);
        switch (qIn, bias)
        {
            case ({ } qi, { } bb):
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope, qi, bb.Q, bb.Kv], [q, kCache, vCache]);
                break;
            case ({ } qi, null):
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope, qi], [q, kCache, vCache]);
                break;
            case (null, { } bb):
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope, bb.Q, bb.Kv], [q, kCache, vCache]);
                break;
            default:
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope], [q, kCache, vCache]);
                break;
        }
        SimulateKv(kCache, vCache, n, pos0, nKv, hd);
    }

    /// <summary>qk_norm_rope variant flags (the kernel key's second field).</summary>
    private const int QkQIn = 1, QkNoNorm = 2, QkBias = 4, QkInterleaved = 8;

    /// <summary>Chunking of the attention key range for <paramref name="n"/>
    /// queries ending at slot <paramref name="lenMax"/>: enough chunks for
    /// parallelism in decode, bounded so n * heads * chunks partial results fit
    /// <paramref name="maxSlots"/>.</summary>
    public static (int ChunkLen, int Chunks) AttentionChunks(int lenMax, int n, int nHead, int maxSlots)
    {
        // Decode has only n_head groups per chunk: one 128-key tile per chunk keeps the GPU busy (each tile is a
        // serial chain of reductions). Batches have parallelism from their tokens.
        int byLength = n < 16 ? (lenMax + AttentionTile - 1) / AttentionTile : (lenMax + 255) / 256;
        int byBudget = Math.Max(1, maxSlots / Math.Max(1, n * nHead));
        int chunks = Math.Clamp(byLength, 1, Math.Min(byBudget, 65535));
        int chunkLen = (lenMax + chunks - 1) / chunks;
        chunkLen = (chunkLen + AttentionTile - 1) / AttentionTile * AttentionTile;
        chunks = (lenMax + chunkLen - 1) / chunkLen;
        return (chunkLen, chunks);
    }

    /// <summary>Whether <see cref="Attention"/> runs the own kernel per GQA group (attn_group.hlsl: one thread group
    /// per KV head reads each K/V row once for its 4 or 8 query heads) rather than per query head (attn.hlsl, which
    /// reads every row once per head): head_dim 128 or 256 and 4 or 8 query heads per KV head.</summary>
    public bool UsesGroupedAttention(int nHead, int nKv, int hd) => GroupedAttention && GroupedShape(nHead, nKv, hd);

    /// <summary>Whether attn_group.hlsl covers the shape: head_dim 128 or 256, 4 or 8 query heads per KV head.</summary>
    public static bool GroupedShape(int nHead, int nKv, int hd) =>
        nKv > 0 && nHead % nKv == 0 && (nHead / nKv) is 4 or 8 && hd is 128 or 256;

    /// <summary>Run <see cref="Attention"/> per GQA group where the shape allows (<see cref="UsesGroupedAttention"/>);
    /// off: per query head everywhere (for tests and A/B).</summary>
    public bool GroupedAttention { get; set; } = true;

    /// <summary>attn_group.hlsl for the shape: with <see cref="KernelPaths.AttentionWave"/> null (or 32 where the wave
    /// reduction is 32 lanes too) the form of <see cref="WaveReduction"/>, else its groupshared path pinned to that
    /// size.</summary>
    private ComputeKernel GroupedKernel(int hd, int g, bool sparse)
    {
        int wave = WaveReductions.AttentionWave(WaveReduction);
        int pin = Paths.AttentionWave is int size && size != wave ? size : 0;
        return Kernel(KernelId.AttnGroup, hd, g, sparse ? 1 : 0, pin != 0 ? 0 : wave, pin);
    }

    /// <summary>Thread groups (KV heads x chunks) a grouped decode aims for: fewer leave the GPU's compute units
    /// idle while the key range is short.</summary>
    public const int GroupedDecodeGroups = 256;

    /// <summary>Keys per chunk of a grouped decode once the context is long enough for <see cref="GroupedDecodeGroups"/>.</summary>
    public const int GroupedDecodeChunk = 512;

    /// <summary>Chunking of the key range for attn_group.hlsl: chunks are multiples of its 32-key tile. Decode
    /// (under 16 tokens) has one group per KV head and chunk, so short ranges are cut finer, down to one tile per
    /// chunk, to keep <see cref="GroupedDecodeGroups"/> groups in flight; long ones use
    /// <see cref="GroupedDecodeChunk"/> keys per chunk. Batches chunk as <see cref="AttentionChunks"/>.</summary>
    public static (int ChunkLen, int Chunks) GroupedAttentionChunks(int lenMax, int n, int nHead, int nKv,
        int maxSlots)
    {
        if (n >= 16)
        {
            return AttentionChunks(lenMax, n, nHead, maxSlots);
        }
        const int tile = 32;
        int wanted = Math.Max((lenMax + GroupedDecodeChunk - 1) / GroupedDecodeChunk,
            (GroupedDecodeGroups + nKv - 1) / nKv);
        int byBudget = Math.Max(1, maxSlots / Math.Max(1, n * nHead));
        int chunks = Math.Clamp(wanted, 1, Math.Min(byBudget, 65535));
        int chunkLen = (lenMax + chunks - 1) / chunks;
        chunkLen = Math.Max(tile, (chunkLen + tile - 1) / tile * tile);
        chunks = (lenMax + chunkLen - 1) / chunkLen;
        return (chunkLen, chunks);
    }

    /// <summary>Bytes of the attention partial-result buffer for a number of
    /// (token, head, chunk) slots.</summary>
    public static ulong AttentionPartialBytes(int slots, int hd) => (ulong)slots * (ulong)(hd + 2) * 4;

    /// <summary>Default <see cref="AttentionWorkBudget"/>: query-key pairs (summed over heads) per attention
    /// submission: 2^25 pairs take about 20 ms at head_dim 128 on an RX 6800 (measured: 8.3M pairs in 5.3 ms).</summary>
    public const long DefaultAttentionWorkBudget = 1L << 25;

    /// <summary>Query-key pairs (tokens x keys x heads) one attention submission may cover. Longer causal batches
    /// (long-context prefill) are split by tokens into several dispatches with a submission in between, so no
    /// single command list runs long enough to trip TDR or stall the desktop.</summary>
    public long AttentionWorkBudget => Paths.AttentionWorkBudget;

    /// <summary>Number of attention passes the last <see cref="Attention"/> call recorded (for tests).</summary>
    public int LastAttentionPasses { get; private set; }

    /// <summary>Token slices [t0, t0 + count) of an <paramref name="n"/>-token causal batch at
    /// <paramref name="pos0"/> such that each slice covers at most <paramref name="budget"/> query-key pairs over
    /// <paramref name="nHead"/> heads (at least one token per slice).</summary>
    public static IEnumerable<(int T0, int Count)> AttentionSlices(int n, int pos0, int nHead, long budget)
    {
        for (int t0 = 0; t0 < n;)
        {
            int count = 0;
            long work = 0;
            while (t0 + count < n)
            {
                long next = (long)(pos0 + t0 + count + 1) * nHead;
                if (count > 0 && work + next > budget)
                {
                    break;
                }
                work += next;
                count++;
            }
            yield return (t0, count);
            t0 += count;
        }
    }

    /// <summary>Causal GQA attention of <paramref name="n"/> rotated queries at
    /// positions [pos0, pos0 + n) over the fp16 cache: out[t, h] =
    /// softmax(q k^T * scale) v. <paramref name="partials"/> is scratch of
    /// <see cref="AttentionPartialBytes"/> for <paramref name="maxSlots"/> slots.
    /// Batches over <see cref="AttentionWorkBudget"/> run as several token slices, each submitted on its own (the
    /// open list is submitted after every slice but the last).</summary>
    public void Attention(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
        GpuBufferRange partials, int maxSlots, int n, int pos0, int nHead, int nKv, int hd)
    {
        if (n <= 0 || nHead <= 0 || pos0 < 0)
        {
            throw new ArgumentException($"attention: n {n}, heads {nHead}, pos0 {pos0}");
        }
        LastAttentionUsedDml = false;
        PrefillAttentionKernel kernel = PrefillAttention.KernelFor(nHead, nKv, hd, n, pos0 + n, Paths);
        if (kernel == PrefillAttentionKernel.DirectML)
        {
            if (TryDmlAttention(q, kCache, vCache, output, n, pos0, nHead, nKv, hd))
            {
                return;
            }
            kernel = PrefillAttention.OwnKernelFor(nHead, nKv, hd, n, pos0 + n, TiledAttention);
        }
        ulong qBytes = (ulong)nHead * (ulong)hd * 4;
        int passes = 0;
        // The tiled kernel is chosen for the whole batch: its slices may be below the rows auto starts at.
        bool tiled = kernel == PrefillAttentionKernel.Tiled;
        foreach ((int t0, int count) in AttentionSlices(n, pos0, nHead, tiled ? TiledWorkBudget : AttentionWorkBudget))
        {
            if (passes > 0)
            {
                if (Submitter is { } submit)
                {
                    submit("attention slice");
                }
                else
                {
                    _gpu.Submit("attention slice");
                }
            }
            // A slice is the same causal problem with its queries and outputs offset by t0 tokens.
            AttentionPass(q.Slice((ulong)t0 * qBytes, (ulong)count * qBytes), kCache, vCache,
                output.Slice((ulong)t0 * qBytes, (ulong)count * qBytes), partials, maxSlots, count, pos0 + t0, nHead,
                nKv, hd, tiled);
            passes++;
        }
        LastAttentionPasses = passes;
    }

    private void AttentionPass(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
        GpuBufferRange partials, int maxSlots, int n, int pos0, int nHead, int nKv, int hd, bool tiled)
    {
        if (hd is not (64 or 128 or 256) || nHead % nKv != 0 || n <= 0 || n > 65535 || pos0 < 0)
        {
            throw new ArgumentException($"attention: head_dim {hd} (64/128/256), heads {nHead}/{nKv}, n {n}");
        }
        if ((long)n * nHead > maxSlots)
        {
            throw new ArgumentException($"attention: {n} tokens x {nHead} heads exceed {maxSlots} partial slots");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        int lenMax = pos0 + n;
        if (tiled)
        {
            TiledAttentionPass(q, kCache, vCache, output, partials, maxSlots, n, pos0, nHead, nKv, hd);
            return;
        }
        bool grouped = UsesGroupedAttention(nHead, nKv, hd);
        (int chunkLen, int chunks) = grouped
            ? GroupedAttentionChunks(lenMax, n, nHead, nKv, maxSlots)
            : AttentionChunks(lenMax, n, nHead, maxSlots);
        q.Require((ulong)n * qDim * 4, "attention Q");
        kCache.Require((ulong)lenMax * kvDim * 2, "K cache");
        vCache.Require((ulong)lenMax * kvDim * 2, "V cache");
        output.Require((ulong)n * qDim * 4, "attention out");
        GpuBufferRange part = partials.Require(AttentionPartialBytes(n * nHead * chunks, hd), "attention partials")
            .Slice(0, AttentionPartialBytes(n * nHead * chunks, hd));
        float scale = 1.0f / MathF.Sqrt(hd);
        using GpuDevice.TimingScope region = Region("attention");
        if (grouped)
        {
            _gpu.Dispatch(GroupedKernel(hd, nHead / nKv, sparse: false), (uint)nKv, (uint)chunks, (uint)n,
                [(uint)nHead, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
                    BitConverter.SingleToUInt32Bits(scale), 0u, (uint)pos0],
                [q, kCache, vCache], [part]);
        }
        else
        {
            _gpu.Dispatch(Kernel(KernelId.Attn, hd), (uint)nHead, (uint)chunks, (uint)n,
                [(uint)nHead, (uint)(nHead / nKv), (uint)pos0, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
                    BitConverter.SingleToUInt32Bits(scale), 0u],
                [q, kCache, vCache], [part]);
        }
        _gpu.Dispatch(Kernel(KernelId.AttnCombine, hd), (uint)nHead, (uint)n, 1,
            [(uint)nHead, (uint)chunks, (uint)qDim], [part], [output]);
    }
}

/// <summary>Which KV rows <see cref="GpuKernels.KvSimulation"/> replaces by their int8 round trip.</summary>
[Flags]
internal enum KvSimulation
{
    None = 0,
    K = 1,
    V = 2,
    /// <summary>Rotate by the Walsh-Hadamard matrix before quantizing (K over the head, V over blocks of 64).</summary>
    Rotate = 4,
}
