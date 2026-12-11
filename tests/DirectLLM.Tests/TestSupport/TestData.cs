using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>Random test data shared by the test classes.</summary>
internal static class TestData
{
    /// <summary>A hidden state of <paramref name="n"/> tokens with values uniform in [-1, 1), optionally with a NaN
    /// at flat index <paramref name="nanAt"/>.</summary>
    public static HiddenState RandomHidden(int n, int nEmbd, int seed, int nanAt = -1)
    {
        var h = new HiddenState(n, nEmbd);
        h.Resize(n);
        var rng = new Random(seed);
        Span<float> s = h.Span;
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        if (nanAt >= 0)
        {
            s[nanAt] = float.NaN;
        }
        return h;
    }

    /// <summary>The byte at offset <paramref name="i"/> of a <see cref="PatternFile"/>.</summary>
    public static byte Pattern(long i) => (byte)((i * 2654435761L) >> 13);

    /// <summary>A temp file of <paramref name="length"/> bytes of <see cref="Pattern"/>; the caller deletes it.</summary>
    public static string PatternFile(long length)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dllm-reader-{Guid.NewGuid():N}.bin");
        var data = new byte[length];
        for (long i = 0; i < length; i++)
        {
            data[i] = Pattern(i);
        }
        File.WriteAllBytes(path, data);
        return path;
    }

    private static readonly object LongCorpusLock = new();

    /// <summary>A corpus long enough for 3072 tokens (the parity corpus five times), written once to the temp
    /// directory: the llama.cpp parity tests take a file.</summary>
    public static string LongCorpusFile()
    {
        string path = Path.Combine(Path.GetTempPath(), "dllm-parity", "parity_corpus_x5.txt");
        string all = string.Concat(Enumerable.Repeat(File.ReadAllText(TestModels.DataFile("parity_corpus.txt")), 5));
        lock (LongCorpusLock)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            if (!File.Exists(path) || File.ReadAllText(path) != all)
            {
                File.WriteAllText(path, all);
            }
        }
        return path;
    }

    /// <summary>The first <paramref name="count"/> tokens of <see cref="LongCorpusFile"/>.</summary>
    public static int[] LongTokens(Engine engine, int count)
    {
        int[] tokens = engine.Tokenizer.Encode(File.ReadAllText(LongCorpusFile())).Take(count).ToArray();
        Assert.Equal(count, tokens.Length);
        return tokens;
    }

    /// <summary>max |a[i] - b[i]| over <paramref name="a"/>'s length.</summary>
    public static double MaxAbs(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            m = Math.Max(m, Math.Abs(a[i] - b[i]));
        }
        return m;
    }

    /// <summary>max |a[i] - b[i]| over the shorter sequence.</summary>
    public static double MaxAbs(IEnumerable<double> a, IEnumerable<double> b) => a.Zip(b).Max(p => Math.Abs(p.First - p.Second));
}
