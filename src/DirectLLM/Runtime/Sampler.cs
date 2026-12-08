namespace DirectLLM.Runtime;

/// <summary>Sampling parameters; defaults follow llama.cpp common_params_sampling.</summary>
public sealed record SamplingOptions
{
    /// <summary>&lt;= 0 means greedy (argmax after penalties).</summary>
    public float Temperature { get; init; } = 0.8f;

    /// <summary>&lt;= 0 disables.</summary>
    public int TopK { get; init; } = 40;

    /// <summary>&gt;= 1 disables.</summary>
    public float TopP { get; init; } = 0.95f;

    /// <summary>&lt;= 0 disables.</summary>
    public float MinP { get; init; } = 0.05f;

    /// <summary>How many recent tokens the penalties look at (0 disables, -1 = whole context).</summary>
    public int PenaltyLastN { get; init; } = 64;

    public float RepeatPenalty { get; init; } = 1.0f;
    public float FrequencyPenalty { get; init; }
    public float PresencePenalty { get; init; }

    /// <summary>RNG seed; null picks a random one.</summary>
    public int? Seed { get; init; }

    public static SamplingOptions Greedy => new() { Temperature = 0 };

    /// <summary>Qwen3's recommended settings for thinking mode.</summary>
    public static SamplingOptions Qwen3Thinking => new() { Temperature = 0.6f, TopK = 20, TopP = 0.95f, MinP = 0 };

    /// <summary>Qwen3's recommended settings with thinking disabled.</summary>
    public static SamplingOptions Qwen3NoThinking => new() { Temperature = 0.7f, TopK = 20, TopP = 0.8f, MinP = 0 };
}

/// <summary>Token sampler in llama.cpp's order: penalties, top-k, top-p, min-p, temperature, then a random draw
/// (or argmax when the temperature is &lt;= 0).</summary>
public sealed class Sampler
{
    private readonly SamplingOptions _o;
    private readonly Random _rng;
    private readonly List<int> _recent = new();
    private (int Id, float Logit)[] _cand = [];

    public SamplingOptions Options => _o;

    public Sampler(SamplingOptions options)
    {
        _o = options;
        _rng = options.Seed is int seed ? new Random(seed) : new Random();
    }

    /// <summary>Records a token for the penalties (prompt tokens and generated ones).</summary>
    public void Accept(int token)
    {
        _recent.Add(token);
        int keep = _o.PenaltyLastN < 0 ? int.MaxValue : _o.PenaltyLastN;
        if (_recent.Count > Math.Max(keep, 0) + 1024)
        {
            _recent.RemoveRange(0, _recent.Count - keep);
        }
    }

    public void Reset() => _recent.Clear();

    public int Sample(ReadOnlySpan<float> logits)
    {
        int n = logits.Length;
        if (_cand.Length < n)
        {
            _cand = new (int, float)[n];
        }
        for (int i = 0; i < n; i++)
        {
            _cand[i] = (i, logits[i]);
        }
        ApplyPenalties(_cand.AsSpan(0, n));

        if (_o.Temperature <= 0)
        {
            int best = 0;
            for (int i = 1; i < n; i++)
            {
                if (_cand[i].Logit > _cand[best].Logit)
                {
                    best = i;
                }
            }
            return _cand[best].Id;
        }

        // top-k (also sorts descending, which top-p and min-p rely on)
        int count = n;
        int k = _o.TopK > 0 ? Math.Min(_o.TopK, n) : n;
        Span<(int Id, float Logit)> c = _cand.AsSpan(0, n);
        if (k < n)
        {
            PartialTopK(c, k);
            count = k;
        }
        c = c[..count];
        c.Sort((a, b) => b.Logit.CompareTo(a.Logit));

        // top-p over the softmax of the current logits
        if (_o.TopP < 1.0f)
        {
            Span<float> p = Softmax(c);
            double cum = 0;
            int keep = c.Length;
            for (int i = 0; i < c.Length; i++)
            {
                cum += p[i];
                if (cum >= _o.TopP)
                {
                    keep = i + 1;
                    break;
                }
            }
            c = c[..keep];
        }

        // min-p relative to the top logit
        if (_o.MinP > 0 && c.Length > 1)
        {
            float threshold = c[0].Logit + MathF.Log(_o.MinP);
            int keep = 1;
            while (keep < c.Length && c[keep].Logit >= threshold)
            {
                keep++;
            }
            c = c[..keep];
        }

        // temperature and draw
        for (int i = 0; i < c.Length; i++)
        {
            c[i].Logit /= _o.Temperature;
        }
        Span<float> probs = Softmax(c);
        double r = _rng.NextDouble();
        double acc = 0;
        for (int i = 0; i < c.Length; i++)
        {
            acc += probs[i];
            if (r < acc)
            {
                return c[i].Id;
            }
        }
        return c[^1].Id;
    }

    private void ApplyPenalties(Span<(int Id, float Logit)> c)
    {
        bool any = _o.RepeatPenalty != 1.0f || _o.FrequencyPenalty != 0 || _o.PresencePenalty != 0;
        if (!any || _o.PenaltyLastN == 0 || _recent.Count == 0)
        {
            return;
        }
        int lastN = _o.PenaltyLastN < 0 ? _recent.Count : Math.Min(_o.PenaltyLastN, _recent.Count);
        var counts = new Dictionary<int, int>();
        for (int i = _recent.Count - lastN; i < _recent.Count; i++)
        {
            counts[_recent[i]] = counts.GetValueOrDefault(_recent[i]) + 1;
        }
        foreach ((int id, int cnt) in counts)
        {
            if ((uint)id >= (uint)c.Length)
            {
                continue;
            }
            ref float l = ref c[id].Logit;
            if (l <= 0)
            {
                l *= _o.RepeatPenalty;
            }
            else
            {
                l /= _o.RepeatPenalty;
            }
            l -= cnt * _o.FrequencyPenalty + (cnt > 0 ? 1 : 0) * _o.PresencePenalty;
        }
    }

    private float[] _probs = [];

    private Span<float> Softmax(Span<(int Id, float Logit)> c)
    {
        if (_probs.Length < c.Length)
        {
            _probs = new float[c.Length];
        }
        float max = float.NegativeInfinity;
        foreach (var x in c)
        {
            max = MathF.Max(max, x.Logit);
        }
        double sum = 0;
        for (int i = 0; i < c.Length; i++)
        {
            float e = MathF.Exp(c[i].Logit - max);
            _probs[i] = e;
            sum += e;
        }
        for (int i = 0; i < c.Length; i++)
        {
            _probs[i] = (float)(_probs[i] / sum);
        }
        return _probs.AsSpan(0, c.Length);
    }

    /// <summary>Moves the k largest logits to the front (unordered), quickselect.</summary>
    private static void PartialTopK(Span<(int Id, float Logit)> c, int k)
    {
        int lo = 0, hi = c.Length - 1;
        var rng = new Random(12345);
        while (lo < hi)
        {
            float pivot = c[lo + rng.Next(hi - lo + 1)].Logit;
            int i = lo, j = hi;
            while (i <= j)
            {
                while (c[i].Logit > pivot) i++;
                while (c[j].Logit < pivot) j--;
                if (i <= j)
                {
                    (c[i], c[j]) = (c[j], c[i]);
                    i++;
                    j--;
                }
            }
            if (k - 1 <= j)
            {
                hi = j;
            }
            else if (k - 1 >= i)
            {
                lo = i;
            }
            else
            {
                break;
            }
        }
    }
}
