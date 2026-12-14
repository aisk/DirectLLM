using DirectLLM.Gguf;

namespace DirectLLM.Model;

/// <summary>What a Qwen4 (GGUF arch <c>qwen4exp</c>) model adds to the Qwen3.5 hybrid, read as llama.cpp's
/// llama_model_qwen4exp reads it (src/models/qwen4exp.cpp):
/// <list type="bullet">
/// <item>Hyper-connections: the residual is <see cref="HcCount"/> parallel streams of n_embd ([n_tokens x hc x n_embd]
/// in the hidden state) and every layer norm is replaced by a low-rank gated mixer (rank <see cref="HcLowRank"/>).</item>
/// <item>QSA on the full-attention layers: an indexer keeps the top <see cref="IndexerTopK"/> cells, in pools of
/// <see cref="CompressRatio"/>, plus the incomplete tail pool. Below about <see cref="IndexerTopK"/> tokens every pool
/// is kept, so it equals dense attention.</item>
/// <item>PLE: an n-gram hash embedding added to the residual before one recurrent layer (<see cref="PleLayer"/>).</item>
/// </list></summary>
internal sealed record Qwen4Config
{
    /// <summary>hyper_connection.count: residual streams (4).</summary>
    public required int HcCount { get; init; }

    /// <summary>hyper_connection.low_rank: rank of the mixer gate (256).</summary>
    public required int HcLowRank { get; init; }

    /// <summary>attention.indexer.head_count: indexer query heads (0: no indexer, dense attention).</summary>
    public int IndexerHeads { get; init; }

    /// <summary>attention.indexer.key_length: indexer head dim.</summary>
    public int IndexerDim { get; init; }

    /// <summary>attention.indexer.top_k: cells kept per token (a multiple of <see cref="CompressRatio"/>).</summary>
    public int IndexerTopK { get; init; }

    /// <summary>attention.compress_ratios per layer (trunk and MTP layers): the pool size on QSA layers, 0 elsewhere.</summary>
    public required int[] CompressRatios { get; init; }

    /// <summary>The pool size shared by the QSA layers (0: none).</summary>
    public int CompressRatio { get; init; }

    /// <summary>0-based layer that adds the n-gram embedding before its first mixer; -1 when the file has none.</summary>
    public int PleLayer { get; init; } = -1;

    public int PleNgramSize { get; init; }
    public int PleHeadsPerNgram { get; init; }
    public int PleConvKernel { get; init; }
    public int PleEosToken { get; init; }

    /// <summary>embedding_length_per_layer_input: width of one table row.</summary>
    public int PleHeadDim { get; init; }

    public ulong[] PleMultipliers { get; init; } = [];
    public ulong[] PleHeadOffsets { get; init; } = [];
    public ulong[] PleHeadVocab { get; init; } = [];

    public bool HasPle => PleLayer >= 0;

    /// <summary>Table rows gathered per token: (ngram_size - 1) x heads_per_ngram.</summary>
    public int PleHeads => (PleNgramSize - 1) * PleHeadsPerNgram;

    /// <summary>Width of the gathered n-gram embedding: heads x row width.</summary>
    public int PleEmbedDim => PleHeads * PleHeadDim;

    /// <summary>Inputs the dilated PLE conv keeps per channel: (kernel - 1) x ngram_size.</summary>
    public int PleConvHistory => (PleConvKernel - 1) * PleNgramSize;

    public bool IsQsa(int layer) => IndexerHeads > 0 && CompressRatios[layer] > 0;

    /// <summary>Pools kept by the indexer per token.</summary>
    public int TopPools => CompressRatio > 0 ? IndexerTopK / CompressRatio : 0;

    /// <summary>First position whose token can drop a pool (it sees <see cref="TopPools"/> + 1 complete pools):
    /// below it QSA keeps every cell and equals dense attention: 2051 for Qwen4-35B-A3B (the top 2048 cells in pools of
    /// 4), so a batch that ends at position 2050 still runs dense.</summary>
    public int SparseFrom => (TopPools + 1) * CompressRatio - 1;

    /// <summary>Reads the Qwen4 settings for <paramref name="layers"/> trunk layers and <paramref name="nextn"/> MTP
    /// layers after them (the per-layer compress ratios cover both).</summary>
    public static Qwen4Config FromGguf(GgufFile f, string arch, int layers, int nextn = 0)
    {
        string p = arch + ".";
        int[] ratios = new int[layers + nextn];
        if (IntArray(f, p + "attention.compress_ratios") is { } r)
        {
            for (int i = 0; i < ratios.Length && i < r.Length; i++)
            {
                ratios[i] = checked((int)r[i]);
            }
        }
        int kpool = 0;
        foreach (int x in ratios)
        {
            if (x > 0 && kpool != 0 && x != kpool)
            {
                throw new NotSupportedException($"QSA layers must share one compress ratio, got {kpool} and {x}");
            }
            kpool = x > 0 ? x : kpool;
        }
        var c = new Qwen4Config
        {
            HcCount = f.GetInt32(p + "hyper_connection.count"),
            HcLowRank = f.GetInt32(p + "hyper_connection.low_rank"),
            IndexerHeads = f.GetInt32OrDefault(p + "attention.indexer.head_count", 0),
            IndexerDim = f.GetInt32OrDefault(p + "attention.indexer.key_length", 0),
            IndexerTopK = f.GetInt32OrDefault(p + "attention.indexer.top_k", 0),
            CompressRatios = ratios,
            CompressRatio = kpool,
        };
        if (c.HcCount < 2 || c.HcLowRank <= 0)
        {
            throw new InvalidDataException($"Invalid hyper-connections: count {c.HcCount}, low rank {c.HcLowRank}");
        }
        if (kpool > 0 && (kpool == 1 || c.IndexerHeads <= 0 || c.IndexerDim <= 0 || c.IndexerTopK <= 0 ||
                          c.IndexerTopK % kpool != 0))
        {
            throw new InvalidDataException(
                $"Invalid QSA indexer: ratio {kpool}, heads {c.IndexerHeads}, dim {c.IndexerDim}, top_k {c.IndexerTopK}");
        }
        if (IntArray(f, p + "ple.layers") is { Length: > 0 } pleLayers)
        {
            if (pleLayers.Length != 1)
            {
                throw new NotSupportedException($"{pleLayers.Length} PLE layers (only one is supported)");
            }
            c = c with
            {
                PleLayer = checked((int)pleLayers[0]),
                PleNgramSize = f.GetInt32(p + "ple.ngram_size"),
                PleHeadsPerNgram = f.GetInt32(p + "ple.heads_per_ngram"),
                PleConvKernel = f.GetInt32(p + "ple.conv_kernel"),
                PleEosToken = f.GetInt32(p + "ple.eos_token_id"),
                PleHeadDim = f.GetInt32(p + "embedding_length_per_layer_input"),
                PleMultipliers = UInt64Array(f, p + "ple.layer_multipliers"),
                PleHeadOffsets = UInt64Array(f, p + "ple.head_offsets"),
                PleHeadVocab = UInt64Array(f, p + "ple.head_vocab_sizes"),
            };
            if (c.PleLayer < 0 || c.PleLayer >= layers || c.PleNgramSize < 2 || c.PleNgramSize > 8 ||
                c.PleHeadsPerNgram <= 0 || c.PleConvKernel < 1 || c.PleHeadDim <= 0 ||
                c.PleMultipliers.Length < c.PleNgramSize || c.PleHeadOffsets.Length < c.PleHeads ||
                c.PleHeadVocab.Length < c.PleHeads || c.PleHeadVocab.Take(c.PleHeads).Any(v => v == 0))
            {
                throw new InvalidDataException("Invalid PLE n-gram hash parameters");
            }
        }
        return c;
    }

    /// <summary>An integer array of any element type as longs, or null when absent.</summary>
    private static long[]? IntArray(GgufFile f, string key) => f.Find(key)?.Value switch
    {
        null => null,
        int[] a => Array.ConvertAll(a, x => (long)x),
        uint[] a => Array.ConvertAll(a, x => (long)x),
        long[] a => a,
        ulong[] a => Array.ConvertAll(a, x => checked((long)x)),
        short[] a => Array.ConvertAll(a, x => (long)x),
        ushort[] a => Array.ConvertAll(a, x => (long)x),
        sbyte[] a => Array.ConvertAll(a, x => (long)x),
        byte[] a => Array.ConvertAll(a, x => (long)x),
        _ => throw new InvalidDataException($"{key} must be an integer array"),
    };

    private static ulong[] UInt64Array(GgufFile f, string key) => f.Find(key)?.Value switch
    {
        ulong[] a => a,
        long[] a => Array.ConvertAll(a, x => checked((ulong)x)),
        uint[] a => Array.ConvertAll(a, x => (ulong)x),
        int[] a => Array.ConvertAll(a, x => checked((ulong)x)),
        null => throw new InvalidDataException($"{key} is missing"),
        _ => throw new InvalidDataException($"{key} must be an integer array"),
    };
}
