using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Qwen4's n-gram table (per_layer_token_embd) as both n-gram embeddings (<see cref="CpuPle"/> and
/// <see cref="Gpu.GpuPle"/>) read it: checked against the config once, rows hashed from a batch's tokens and the
/// tokens before it (the KV cache's token log), and gathered from the memory-mapped file on the CPU pool. A token
/// touches (ngram_size - 1) x heads_per_ngram rows of a table that can be far larger than RAM, so only those pages are
/// ever read.</summary>
internal sealed unsafe class PleTable
{
    private readonly Qwen4Config _q;
    private readonly GgmlType _type;
    private readonly byte* _data;
    private readonly long _rowBytes;
    private readonly float _scale;

    public PleTable(GgufFile f, Qwen4Config q)
    {
        _q = q;
        GgufTensor table = f.GetTensor("per_layer_token_embd.weight");
        if (table.Ne(0) != q.PleHeadDim || !Dequant.IsSupported(table.Type))
        {
            throw new NotSupportedException($"per_layer_token_embd: {table} (expected rows of {q.PleHeadDim})");
        }
        long rows = table.Ne(1);
        for (int h = 0; h < q.PleHeads; h++)
        {
            if (q.PleHeadOffsets[h] + q.PleHeadVocab[h] > (ulong)rows)
            {
                throw new InvalidDataException($"PLE head {h} reaches past the {rows} table rows");
            }
        }
        _type = table.Type;
        _data = f.TensorData(table);
        _rowBytes = table.ByteSize / rows;
        _scale = f.FindTensor("per_layer_token_embd.scale") is { } scale ? *CpuBlockUtil.F32Vector(f, scale.Name, 1) : 1.0f;
    }

    /// <summary>Table rows of <paramref name="tokens"/> [n] given the earlier tokens <paramref name="prev"/> (oldest
    /// first, ngram_size - 1 entries, -1 = none): [n x heads] row indices.</summary>
    public static void HashRows(Qwen4Config q, ReadOnlySpan<int> tokens, ReadOnlySpan<int> prev, Span<int> rows)
    {
        int nGram = q.PleNgramSize, nPrev = nGram - 1, heads = q.PleHeads, perGram = q.PleHeadsPerNgram;
        long eos = q.PleEosToken;
        Span<long> ctx = stackalloc long[nGram];
        for (int t = 0; t < tokens.Length; t++)
        {
            ctx[0] = tokens[t];
            bool cut = false;
            for (int s = 1; s < nGram; s++)
            {
                int back = t - s;
                long tok = back >= 0 ? tokens[back] : prev[nPrev + back];
                cut = cut || tok < 0 || tok == eos;
                ctx[s] = cut ? eos : tok;
            }
            for (int ng = 2; ng <= nGram; ng++)
            {
                ulong mixed = (ulong)ctx[0] * q.PleMultipliers[0];
                for (int j = 1; j < ng; j++)
                {
                    mixed ^= (ulong)ctx[j] * q.PleMultipliers[j];
                }
                int b = (ng - 2) * perGram;
                for (int g = 0; g < perGram; g++)
                {
                    int h = b + g;
                    rows[t * heads + h] = checked((int)(mixed % q.PleHeadVocab[h] + q.PleHeadOffsets[h]));
                }
            }
        }
    }

    /// <summary>The [n x heads] table rows of the batch <paramref name="tokens"/> after <paramref name="history"/>
    /// (the tokens before it; its last ngram_size - 1 are the predecessors, missing ones read as none).</summary>
    public int[] Rows(ReadOnlySpan<int> tokens, ReadOnlySpan<int> history)
    {
        int nPrev = _q.PleNgramSize - 1;
        Span<int> prev = stackalloc int[nPrev];
        for (int i = 0; i < nPrev; i++)
        {
            int at = history.Length - nPrev + i;
            prev[i] = at >= 0 ? history[at] : -1;
        }
        int[] rows = new int[tokens.Length * _q.PleHeads];
        HashRows(_q, tokens, prev, rows);
        return rows;
    }

    /// <summary>Starts reading the table pages of the rows <paramref name="tokens"/> will gather (after
    /// <paramref name="history"/>, the tokens before them) into the page cache in the background, so the next
    /// <see cref="Gather"/> finds them in RAM: a cold row is a random 4 KiB read from the disk, and a long prompt's
    /// chunks spend most of their gather waiting for them (Qwen4-35B-A3B on a SATA SSD at 128K: about 0.8 ms a token,
    /// a fifth of the prefill). One prefetch runs at a time; a call while one runs does nothing.</summary>
    public void Prefetch(ReadOnlySpan<int> tokens, ReadOnlySpan<int> history)
    {
        if (tokens.Length == 0 || !OperatingSystem.IsWindows() || _prefetch is { IsCompleted: false })
        {
            return;
        }
        int[] rows = Rows(tokens, history);
        nint data = (nint)_data;
        long rowBytes = _rowBytes;
        _prefetch = Task.Run(() =>
        {
            const long page = 4096;
            var pages = new long[rows.Length * 2];
            for (int i = 0; i < rows.Length; i++)
            {
                long start = data + rows[i] * rowBytes;
                pages[2 * i] = start / page;
                pages[2 * i + 1] = (start + rowBytes - 1) / page; // a row may cross into the next page
            }
            Array.Sort(pages);
            var ranges = new MemoryRange[pages.Length];
            int count = 0;
            long last = -2;
            foreach (long pg in pages)
            {
                if (pg == last)
                {
                    continue;
                }
                if (pg == last + 1)
                {
                    ranges[count - 1].Bytes += (nuint)page;
                }
                else
                {
                    ranges[count++] = new MemoryRange { Address = (nint)(pg * page), Bytes = (nuint)page };
                }
                last = pg;
            }
            fixed (MemoryRange* r = ranges)
            {
                // Best effort: a failure only means the gather reads the pages itself.
                PrefetchVirtualMemory(-1, (nuint)count, r, 0);
            }
        });
    }

    private Task? _prefetch;

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct MemoryRange
    {
        public nint Address;
        public nuint Bytes;
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool PrefetchVirtualMemory(nint process, nuint entries, MemoryRange* ranges, uint flags);

    /// <summary>Dequantizes (and scales) the table rows <paramref name="rows"/> into <paramref name="dst"/>
    /// [rows x head_dim] on <paramref name="pool"/>. <paramref name="dst"/> is only written, so it may be
    /// write-combined memory (an upload staging buffer).</summary>
    public void Gather(int[] rows, float* dst, CpuThreadPool pool)
    {
        int headDim = _q.PleHeadDim;
        byte* table = _data;
        long rowBytes = _rowBytes;
        GgmlType type = _type;
        float scale = _scale;
        pool.For(rows.Length, (s, e) =>
        {
            float* tmp = stackalloc float[headDim];
            for (int i = s; i < e; i++)
            {
                float* d = dst + (long)i * headDim;
                if (scale == 1.0f)
                {
                    Dequant.Row(type, table + rows[i] * rowBytes, d, headDim);
                    continue;
                }
                Dequant.Row(type, table + rows[i] * rowBytes, tmp, headDim);
                for (int k = 0; k < headDim; k++)
                {
                    d[k] = tmp[k] * scale;
                }
            }
        });
    }
}
