namespace DirectLLM.Runtime;

/// <summary>Reference log-probabilities saved by <c>llama-perplexity --kl-divergence-base FILE</c>.
/// Layout (tools/perplexity/perplexity.cpp): "_logits_", i32 n_ctx, i32 n_vocab, i32 n_chunk, i32 tokens[n_chunk*n_ctx],
/// then per chunk, for positions [n_ctx/2, n_ctx-1): u16 record[nv] with nv = 2*((n_vocab+1)/2)+4:
/// f32 scale, f32 min_log_prob, u16 q[n_vocab] where log_prob = min_log_prob + scale*q (q = 0 means "at or below min").</summary>
public sealed class LlamaLogitsFile
{
    public int NCtx { get; }
    public int NVocab { get; }
    public int NChunk { get; }
    public int[] Tokens { get; }
    private readonly ushort[] _records;
    private readonly int _nv;

    public int First => NCtx / 2;
    public int PositionsPerChunk => NCtx - 1 - First;

    public LlamaLogitsFile(string path)
    {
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
        long count = (long)NChunk * PositionsPerChunk * _nv;
        _records = new ushort[count];
        byte[] bytes = br.ReadBytes(checked((int)(count * 2)));
        if (bytes.Length != count * 2)
        {
            throw new InvalidDataException($"{path}: truncated ({bytes.Length} of {count * 2} record bytes)");
        }
        Buffer.BlockCopy(bytes, 0, _records, 0, bytes.Length);
    }

    /// <summary>Reference log-probs for chunk c at position First + j. Entries at or below the stored minimum are NaN.</summary>
    public float[] LogProbs(int chunk, int j)
    {
        int offset = (chunk * PositionsPerChunk + j) * _nv;
        ReadOnlySpan<ushort> rec = _records.AsSpan(offset, _nv);
        float scale = BitConverter.Int32BitsToSingle(rec[0] | (rec[1] << 16));
        float min = BitConverter.Int32BitsToSingle(rec[2] | (rec[3] << 16));
        var lp = new float[NVocab];
        for (int i = 0; i < NVocab; i++)
        {
            ushort q = rec[4 + i];
            lp[i] = q == 0 ? float.NaN : min + scale * q;
        }
        return lp;
    }
}

public sealed record ParityReport(int Positions, double MaxAbsLogProbError, double MeanAbsLogProbError, double Top1Agreement,
    double MeanKl, double MedianKl, double MaxKl)
{
    public override string ToString() =>
        $"positions {Positions}: max |dlogp| {MaxAbsLogProbError:F4}, mean |dlogp| {MeanAbsLogProbError:F5}, " +
        $"top-1 agreement {Top1Agreement:P2}, KL mean {MeanKl:E3} median {MedianKl:E3} max {MaxKl:E3}";
}

public static class LogitsParity
{
    /// <summary>Teacher-forced comparison: evaluates each chunk's tokens in a fresh cache and compares our log-softmax
    /// at every scored position with the reference. Errors are over tokens within the reference's stored range
    /// (16 nats below the top), which is where the quantized reference is meaningful.</summary>
    public static ParityReport Compare(Engine engine, LlamaLogitsFile reference, int maxChunks = int.MaxValue)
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
        for (int c = 0; c < Math.Min(reference.NChunk, maxChunks); c++)
        {
            s.Clear();
            int[] tokens = reference.Tokens.AsSpan(c * reference.NCtx, reference.NCtx).ToArray();
            float[] logits = s.EvalAll(tokens);
            for (int j = 0; j < reference.PositionsPerChunk; j++)
            {
                int pos = reference.First + j;
                float[] refLp = reference.LogProbs(c, j);
                double[] ours = LogSoftmax(logits.AsSpan(pos * vocab, vocab));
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
        return new ParityReport(positions, maxErr, nErr > 0 ? sumErr / nErr : 0, positions > 0 ? (double)agree / positions : 0,
            positions > 0 ? sumKl / positions : 0, kls.Count > 0 ? kls.Order().ElementAt(kls.Count / 2) : 0, maxKl);
    }

    public static double[] LogSoftmax(ReadOnlySpan<float> logits)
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
        var r = new double[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            r[i] = logits[i] - lse;
        }
        return r;
    }
}
