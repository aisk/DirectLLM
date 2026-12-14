using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime;

/// <summary>Reference log-probabilities saved by <c>llama-perplexity --kl-divergence-base FILE</c>.
/// Layout (tools/perplexity/perplexity.cpp): "_logits_", i32 n_ctx, i32 n_vocab, i32 n_chunk, i32 tokens[n_chunk*n_ctx],
/// then per chunk, for positions [n_ctx/2, n_ctx-1): u16 record[nv] with nv = 2*((n_vocab+1)/2)+4:
/// f32 scale, f32 min_log_prob, u16 q[n_vocab] where log_prob = min_log_prob + scale*q (q = 0 means "at or below min").
/// The records stay in the file and are read one position at a time (0.5 MB each at a 248K vocabulary, 760 MB for
/// one 3072-token chunk).</summary>
internal sealed class LlamaLogitsFile
{
    public int NCtx { get; }
    public int NVocab { get; }
    public int NChunk { get; }
    public int[] Tokens { get; }

    /// <summary>The file the records are read from.</summary>
    public string Path { get; }

    private readonly long _recordsOffset;
    private readonly int _nv;
    private byte[]? _record;

    public int First => NCtx / 2;
    public int PositionsPerChunk => NCtx - 1 - First;

    public LlamaLogitsFile(string path)
    {
        Path = path;
        using var br = new BinaryReader(File.OpenRead(path));
        string magic = new(br.ReadChars(8));
        if (magic != "_logits_")
        {
            throw new InvalidDataException($"{path}: not a llama-perplexity logits file");
        }
        NCtx = br.ReadInt32();
        NVocab = br.ReadInt32();
        NChunk = br.ReadInt32();
        Tokens = new int[NChunk * NCtx];
        for (int i = 0; i < Tokens.Length; i++)
        {
            Tokens[i] = br.ReadInt32();
        }
        _nv = 2 * ((NVocab + 1) / 2) + 4;
        _recordsOffset = br.BaseStream.Position;
        long bytes = (long)NChunk * PositionsPerChunk * _nv * 2;
        long have = br.BaseStream.Length - _recordsOffset;
        if (have < bytes)
        {
            throw new InvalidDataException($"{path}: truncated ({have} of {bytes} record bytes)");
        }
    }

    /// <summary>Writes the header of a file in this layout (the tokens of every chunk); the records follow with
    /// <see cref="WriteRecord"/>, so our own logits can serve as a reference (e.g. one build against another).</summary>
    public static void WriteHeader(BinaryWriter w, int nCtx, int nVocab, int nChunk, ReadOnlySpan<int> tokens)
    {
        w.Write("_logits_"u8);
        w.Write(nCtx);
        w.Write(nVocab);
        w.Write(nChunk);
        foreach (int t in tokens.Slice(0, nChunk * nCtx))
        {
            w.Write(t);
        }
    }

    /// <summary>Writes one position's record as llama-perplexity quantizes it (log_softmax in perplexity.cpp): scale,
    /// min log-prob at most 16 nats below the top, u16 steps.</summary>
    public static void WriteRecord(BinaryWriter w, ReadOnlySpan<float> logits)
    {
        float max = logits[0], min = logits[0];
        foreach (float l in logits)
        {
            max = MathF.Max(max, l);
            min = MathF.Min(min, l);
        }
        min = MathF.Max(min, max - 16);
        double sumExp = 0;
        foreach (float l in logits)
        {
            sumExp += MathF.Exp(l - max);
        }
        float lse = (float)Math.Log(sumExp);
        float scale = (max - min) / 65535f;
        w.Write(scale);
        w.Write(min - max - lse);
        var q = new ushort[2 * ((logits.Length + 1) / 2)];
        if (scale != 0)
        {
            float inv = 1 / scale;
            for (int i = 0; i < logits.Length; i++)
            {
                q[i] = logits[i] > min ? (ushort)MathF.Round(inv * (logits[i] - min), MidpointRounding.ToEven) : (ushort)0;
            }
        }
        w.Write(MemoryMarshal.AsBytes(q.AsSpan()));
    }

    /// <summary>Reference log-probs for chunk c at position First + j. Entries at or below the stored minimum are NaN.</summary>
    public float[] LogProbs(int chunk, int j)
    {
        var lp = new float[NVocab];
        LogProbs(chunk, j, lp);
        return lp;
    }

    /// <summary><see cref="LogProbs(int, int)"/> into <paramref name="lp"/> (<see cref="NVocab"/> entries). Not
    /// thread-safe: it reuses one record buffer.</summary>
    public void LogProbs(int chunk, int j, Span<float> lp)
    {
        byte[] record = _record ??= new byte[_nv * 2];
        long offset = _recordsOffset + ((long)chunk * PositionsPerChunk + j) * _nv * 2;
        using (SafeFileHandle h = File.OpenHandle(Path))
        {
            for (int read = 0; read < record.Length;)
            {
                int n = RandomAccess.Read(h, record.AsSpan(read), offset + read);
                if (n == 0)
                {
                    throw new InvalidDataException($"{Path}: truncated record at chunk {chunk}, position {j}");
                }
                read += n;
            }
        }
        ReadOnlySpan<ushort> rec = MemoryMarshal.Cast<byte, ushort>(record);
        float scale = BitConverter.Int32BitsToSingle(rec[0] | (rec[1] << 16));
        float min = BitConverter.Int32BitsToSingle(rec[2] | (rec[3] << 16));
        for (int i = 0; i < NVocab; i++)
        {
            ushort q = rec[4 + i];
            lp[i] = q == 0 ? float.NaN : min + scale * q;
        }
    }
}

internal sealed record ParityReport(int Positions, double MaxAbsLogProbError, double MeanAbsLogProbError, double Top1Agreement,
    double MeanKl, double MedianKl, double MaxKl)
{
    public override string ToString() =>
        $"positions {Positions}: max |dlogp| {MaxAbsLogProbError:F4}, mean |dlogp| {MeanAbsLogProbError:F5}, " +
        $"top-1 agreement {Top1Agreement:P2}, KL mean {MeanKl:E3} median {MedianKl:E3} max {MaxKl:E3}";
}

internal static class LogitsParity
{
    /// <summary>Most bytes of logits one evaluation call of <see cref="Compare"/> returns.</summary>
    public const long LogitsBudget = 512L << 20;

    /// <summary>Teacher-forced comparison: evaluates each chunk's tokens in a fresh cache and compares our log-softmax
    /// at every scored position with the reference. Errors are over tokens within the reference's stored range
    /// (16 nats below the top), which is where the quantized reference is meaningful.
    /// A chunk is evaluated in pieces of whole prefill batches, so the engine splits its batches where one call
    /// would, and only one piece of logits is alive (at most <see cref="LogitsBudget"/>, where a whole 3072-token
    /// chunk at a 248K vocabulary is 3 GB); pieces before the scored half return only their last row.</summary>
    /// <paramref name="save"/>: also write our log-probs in the reference's layout there.
    public static ParityReport Compare(Engine engine, LlamaLogitsFile reference, int maxChunks = int.MaxValue,
        string? save = null)
    {
        int vocab = engine.Config.VocabSize;
        if (reference.NVocab != vocab)
        {
            throw new InvalidDataException($"Vocab mismatch: reference {reference.NVocab}, model {vocab}");
        }
        double maxErr = 0, sumErr = 0, sumKl = 0, maxKl = 0;
        var kls = new List<double>();
        long nErr = 0;
        int positions = 0, agree = 0;
        using Session s = engine.CreateSession();
        int nChunk = Math.Min(reference.NChunk, maxChunks);
        using BinaryWriter? writer = save is null ? null : new BinaryWriter(File.Create(save));
        if (writer is not null)
        {
            LlamaLogitsFile.WriteHeader(writer, reference.NCtx, vocab, nChunk, reference.Tokens);
        }
        var refLp = new float[vocab];
        var ours = new double[vocab];
        int batch = engine.Model.MaxBatch;
        int piece = (int)Math.Max(batch, LogitsBudget / ((long)vocab * sizeof(float)) / batch * batch);
        int first = reference.First, end = first + reference.PositionsPerChunk;
        for (int c = 0; c < nChunk; c++)
        {
            s.Clear();
            int[] tokens = reference.Tokens.AsSpan(c * reference.NCtx, reference.NCtx).ToArray();
            // llama-perplexity saves the text's tokens but evaluates each chunk with its first token replaced by BOS
            // when the vocabulary adds one (Llama 3).
            if (engine.Tokenizer.AddBos && engine.Tokenizer.BosId >= 0)
            {
                tokens[0] = engine.Tokenizer.BosId;
            }
            for (int start = 0; start < tokens.Length; start += piece)
            {
                int n = Math.Min(piece, tokens.Length - start);
                if (start + n <= first || start >= end)
                {
                    s.Eval(tokens.AsSpan(start, n));
                    continue;
                }
                float[] logits = s.EvalAll(tokens.AsSpan(start, n));
                for (int pos = Math.Max(start, first); pos < Math.Min(start + n, end); pos++)
                {
                    ReadOnlySpan<float> row = logits.AsSpan((pos - start) * vocab, vocab);
                    if (writer is not null)
                    {
                        LlamaLogitsFile.WriteRecord(writer, row);
                    }
                    reference.LogProbs(c, pos - first, refLp);
                    LogSoftmax(row, ours);
                    int refTop = 0, ourTop = 0;
                    for (int i = 0; i < vocab; i++)
                    {
                        if (!float.IsNaN(refLp[i]) && (float.IsNaN(refLp[refTop]) || refLp[i] > refLp[refTop]))
                        {
                            refTop = i;
                        }
                        if (ours[i] > ours[ourTop])
                        {
                            ourTop = i;
                        }
                    }
                    double kl = 0;
                    for (int i = 0; i < vocab; i++)
                    {
                        if (float.IsNaN(refLp[i]))
                        {
                            continue;
                        }
                        double e = Math.Abs(refLp[i] - ours[i]);
                        maxErr = Math.Max(maxErr, e);
                        sumErr += e;
                        nErr++;
                        double p = Math.Exp(refLp[i]);
                        kl += p * (refLp[i] - ours[i]);
                    }
                    sumKl += kl;
                    kls.Add(kl);
                    maxKl = Math.Max(maxKl, kl);
                    positions++;
                    if (refTop == ourTop)
                    {
                        agree++;
                    }
                }
            }
        }
        return new ParityReport(positions, maxErr, nErr > 0 ? sumErr / nErr : 0, positions > 0 ? (double)agree / positions : 0,
            positions > 0 ? sumKl / positions : 0, kls.Count > 0 ? kls.Order().ElementAt(kls.Count / 2) : 0, maxKl);
    }

    public static double[] LogSoftmax(ReadOnlySpan<float> logits)
    {
        var r = new double[logits.Length];
        LogSoftmax(logits, r);
        return r;
    }

    /// <summary><see cref="LogSoftmax(ReadOnlySpan{float})"/> into <paramref name="into"/>.</summary>
    public static void LogSoftmax(ReadOnlySpan<float> logits, Span<double> into)
    {
        float max = float.NegativeInfinity;
        foreach (float l in logits)
        {
            max = MathF.Max(max, l);
        }
        double sum = 0;
        foreach (float l in logits)
        {
            sum += Math.Exp(l - max);
        }
        double lse = max + Math.Log(sum);
        for (int i = 0; i < logits.Length; i++)
        {
            into[i] = logits[i] - lse;
        }
    }
}
