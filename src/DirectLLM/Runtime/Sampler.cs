using DirectLLM.Runtime.Constraints;

namespace DirectLLM.Runtime;

/// <summary>Sampling parameters. The record's own defaults are neutral (every filter and penalty off, temperature 1);
/// the recommended settings come from the model architecture (<see cref="IModelArchitecture.DefaultSampling"/>).</summary>
public sealed record SamplingOptions
{
    /// <summary>&lt;= 0 means greedy (argmax after penalties).</summary>
    public float Temperature { get; init; } = 1.0f;

    /// <summary>&lt;= 0 disables.</summary>
    public int TopK { get; init; }

    /// <summary>&gt;= 1 disables.</summary>
    public float TopP { get; init; } = 1.0f;

    /// <summary>&lt;= 0 disables.</summary>
    public float MinP { get; init; }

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

    /// <summary>Qwen3.5's recommended settings for thinking mode (general tasks).</summary>
    public static SamplingOptions Qwen35Thinking => new() { Temperature = 1.0f, TopK = 20, TopP = 0.95f, MinP = 0, PresencePenalty = 1.5f };

    /// <summary>Qwen3.5's recommended settings with thinking disabled (general tasks).</summary>
    public static SamplingOptions Qwen35NoThinking => new() { Temperature = 0.7f, TopK = 20, TopP = 0.8f, MinP = 0, PresencePenalty = 1.5f };

    /// <summary>Qwen4's recommended settings for thinking mode.</summary>
    public static SamplingOptions Qwen4Thinking => new() { Temperature = 1.0f, TopK = 20, TopP = 0.95f, MinP = 0 };

    /// <summary>Qwen4's recommended settings with thinking disabled (reasoning effort off).</summary>
    public static SamplingOptions Qwen4NoThinking => new() { Temperature = 0.7f, TopK = 20, TopP = 0.8f, MinP = 0, PresencePenalty = 1.5f };

    /// <summary>Qwen2.5's generation_config.json.</summary>
    public static SamplingOptions Qwen25 => new() { Temperature = 0.7f, TopK = 20, TopP = 0.8f, RepeatPenalty = 1.05f };

    /// <summary>Llama 3.x's generation_config.json.</summary>
    public static SamplingOptions Llama3 => new() { Temperature = 0.6f, TopP = 0.9f };

    /// <summary>Granite 4.2's (the GGUF's general.sampling.temp and top_p).</summary>
    public static SamplingOptions Granite => new() { Temperature = 1.0f, TopP = 0.95f };
}

/// <summary>Sampling fields set by the user (CLI flags, <c>dllm serve</c> defaults); null fields keep the value of the
/// preset they are applied to (<see cref="Apply"/>), so a preset chosen later (e.g. per request by thinking mode) still
/// supplies the rest.</summary>
internal sealed record SamplingOverrides
{
    public float? Temperature { get; init; }
    public int? TopK { get; init; }
    public float? TopP { get; init; }
    public float? MinP { get; init; }
    public float? RepeatPenalty { get; init; }
    public float? FrequencyPenalty { get; init; }
    public float? PresencePenalty { get; init; }
    public int? Seed { get; init; }

    /// <summary><paramref name="preset"/> with the fields set here replaced.</summary>
    public SamplingOptions Apply(SamplingOptions preset) => preset with
    {
        Temperature = Temperature ?? preset.Temperature,
        TopK = TopK ?? preset.TopK,
        TopP = TopP ?? preset.TopP,
        MinP = MinP ?? preset.MinP,
        RepeatPenalty = RepeatPenalty ?? preset.RepeatPenalty,
        FrequencyPenalty = FrequencyPenalty ?? preset.FrequencyPenalty,
        PresencePenalty = PresencePenalty ?? preset.PresencePenalty,
        Seed = Seed ?? preset.Seed,
    };
}

/// <summary>Token sampler in llama.cpp's order: penalties, top-k, top-p, min-p, temperature, then a random draw
/// (or argmax when the temperature is &lt;= 0).</summary>
internal sealed class Sampler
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
        // -1 keeps the whole history; otherwise trim in batches so Accept stays amortized O(1).
        int keep = _o.PenaltyLastN;
        if (keep >= 0 && _recent.Count > keep + 1024L)
        {
            _recent.RemoveRange(0, _recent.Count - keep);
        }
    }

    public void Reset() => _recent.Clear();

    /// <summary>A grammar the sampled tokens must follow while it is active, or null. <see cref="Sample"/> first samples
    /// as usual and keeps the token if the grammar allows it; otherwise it masks the logits and samples again. Without
    /// top-k/top-p/min-p cuts that is exactly sampling from the masked distribution (an allowed token is drawn first
    /// with probability p and by the redraw with (1 - Z) p / Z, where Z is the allowed mass: p / Z in all); with them
    /// the redraw applies the cuts after the mask, as llama.cpp does. The mask is computed only when the model's own
    /// choice is refused. <see cref="SampleSpeculative"/> ignores it (constrained generations do not speculate).</summary>
    public TokenConstraint? Constraint { get; set; }

    private float[] _masked = [];

    public int Sample(ReadOnlySpan<float> logits)
    {
        if (Constraint is not { Active: true } constraint)
        {
            return SampleCore(logits);
        }
        int token = SampleCore(logits);
        if (constraint.Allows(token))
        {
            return token;
        }
        if (_masked.Length < logits.Length)
        {
            _masked = new float[logits.Length];
        }
        Span<float> masked = _masked.AsSpan(0, logits.Length);
        logits.CopyTo(masked);
        constraint.Mask(masked);
        return SampleCore(masked);
    }

    private int SampleCore(ReadOnlySpan<float> logits)
    {
        int count = Filter(logits, out int greedy);
        if (count == 0)
        {
            return greedy;
        }
        Span<(int Id, float Logit)> c = _cand.AsSpan(0, count);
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

    /// <summary>Speculative sampling (Leviathan et al.) of the token after an accepted prefix, given the drafter's
    /// proposal <paramref name="draft"/> for it. The drafter proposes greedily, so its distribution q is a point mass
    /// on the draft: the draft is accepted with probability min(1, p(draft) / q(draft)) = p(draft), where p is this
    /// sampler's distribution (penalties, filters and temperature applied), and a rejection draws from the residual
    /// max(0, p - q) normalized, which is p without the draft. The token returned is distributed exactly as
    /// <see cref="Sample"/>'s. Greedy sampling (temperature &lt;= 0) accepts exactly when the draft is the argmax.
    /// <paramref name="accepted"/>: the token is the draft.</summary>
    public int SampleSpeculative(ReadOnlySpan<float> logits, int draft, out bool accepted)
    {
        int count = Filter(logits, out int greedy);
        if (count == 0)
        {
            accepted = greedy == draft;
            return greedy;
        }
        Span<(int Id, float Logit)> c = _cand.AsSpan(0, count);
        Span<float> probs = Softmax(c);
        int at = -1;
        for (int i = 0; i < c.Length; i++)
        {
            if (c[i].Id == draft)
            {
                at = i;
                break;
            }
        }
        double pDraft = at >= 0 ? probs[at] : 0;
        if (at >= 0 && _rng.NextDouble() < pDraft)
        {
            accepted = true;
            return draft;
        }
        accepted = false;
        double rest = 1 - pDraft;
        double r = _rng.NextDouble() * rest;
        double acc = 0;
        int last = -1;
        for (int i = 0; i < c.Length; i++)
        {
            if (i == at)
            {
                continue;
            }
            last = i;
            acc += probs[i];
            if (r < acc)
            {
                return c[i].Id;
            }
        }
        // Rounding left r past the sum: the last token that is not the draft (the draft alone when nothing else is
        // left, which only happens when p(draft) rounds to 1 and the draw above missed it).
        accepted = last < 0;
        return last >= 0 ? c[last].Id : draft;
    }

    /// <summary>Penalties, top-k, top-p, min-p and temperature over <paramref name="logits"/>: returns the number of
    /// candidates left at the start of <c>_cand</c> (their logits divided by the temperature), or 0 with the argmax in
    /// <paramref name="greedy"/> when the temperature is &lt;= 0.</summary>
    private int Filter(ReadOnlySpan<float> logits, out int greedy)
    {
        greedy = -1;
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
            greedy = _cand[best].Id;
            return 0;
        }

        // top-k: select and sort only k candidates. With top-k off the candidates stay unsorted, and each later step
        // sorts no more than it needs.
        Span<(int Id, float Logit)> c = _cand.AsSpan(0, n);
        bool sorted = false;
        if (_o.TopK > 0 && _o.TopK < n)
        {
            PartialTopK(c, _o.TopK);
            c = c[.._o.TopK];
            SortDescending(c);
            sorted = true;
        }

        // top-p over the softmax of the current candidates: sort a growing prefix until it holds the mass.
        if (_o.TopP < 1.0f)
        {
            float max = float.NegativeInfinity;
            foreach (var x in c)
            {
                max = MathF.Max(max, x.Logit);
            }
            double sum = 0;
            foreach (var x in c)
            {
                sum += MathF.Exp(x.Logit - max);
            }
            int keep = c.Length;
            for (int m = Math.Min(64, c.Length); ; m = Math.Min(m * 2, c.Length))
            {
                if (!sorted)
                {
                    PartialTopK(c, m);
                    SortDescending(c[..m]);
                }
                double cum = 0;
                int found = -1;
                for (int i = 0; i < m; i++)
                {
                    cum += (float)(MathF.Exp(c[i].Logit - max) / sum);
                    if (cum >= _o.TopP)
                    {
                        found = i + 1;
                        break;
                    }
                }
                if (found > 0 || m == c.Length)
                {
                    keep = found > 0 ? found : c.Length;
                    break;
                }
            }
            // c[..keep] lies within the sorted prefix.
            c = c[..keep];
            sorted = true;
        }

        // min-p relative to the top logit
        if (_o.MinP > 0 && c.Length > 1)
        {
            if (sorted)
            {
                float threshold = c[0].Logit + MathF.Log(_o.MinP);
                int keep = 1;
                while (keep < c.Length && c[keep].Logit >= threshold)
                {
                    keep++;
                }
                c = c[..keep];
            }
            else
            {
                // Unsorted (top-k and top-p off): move the survivors to the front, then sort only them.
                float max = float.NegativeInfinity;
                foreach (var x in c)
                {
                    max = MathF.Max(max, x.Logit);
                }
                float threshold = max + MathF.Log(_o.MinP);
                int keep = 0;
                for (int i = 0; i < c.Length; i++)
                {
                    if (c[i].Logit >= threshold)
                    {
                        (c[keep], c[i]) = (c[i], c[keep]);
                        keep++;
                    }
                }
                c = c[..keep];
                SortDescending(c);
            }
        }

        // temperature
        for (int i = 0; i < c.Length; i++)
        {
            c[i].Logit /= _o.Temperature;
        }
        return c.Length;
    }

    private static void SortDescending(Span<(int Id, float Logit)> c) => c.Sort(static (a, b) => b.Logit.CompareTo(a.Logit));

    private int[] _counts = [];
    private readonly List<int> _touched = new();

    private void ApplyPenalties(Span<(int Id, float Logit)> c)
    {
        bool any = _o.RepeatPenalty != 1.0f || _o.FrequencyPenalty != 0 || _o.PresencePenalty != 0;
        if (!any || _o.PenaltyLastN == 0 || _recent.Count == 0)
        {
            return;
        }
        int lastN = _o.PenaltyLastN < 0 ? _recent.Count : Math.Min(_o.PenaltyLastN, _recent.Count);
        // Token counts in a reusable vocab-sized array; only the touched entries are visited and cleared.
        if (_counts.Length < c.Length)
        {
            _counts = new int[c.Length];
        }
        _touched.Clear();
        for (int i = _recent.Count - lastN; i < _recent.Count; i++)
        {
            int id = _recent[i];
            if ((uint)id < (uint)c.Length && _counts[id]++ == 0)
            {
                _touched.Add(id);
            }
        }
        foreach (int id in _touched)
        {
            int cnt = _counts[id];
            _counts[id] = 0;
            ref float l = ref c[id].Logit;
            if (l <= 0)
            {
                l *= _o.RepeatPenalty;
            }
            else
            {
                l /= _o.RepeatPenalty;
            }
            l -= cnt * _o.FrequencyPenalty + _o.PresencePenalty;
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

    /// <summary>Moves the k largest logits to the front (unordered), quickselect with a fixed pivot sequence.</summary>
    private static void PartialTopK(Span<(int Id, float Logit)> c, int k)
    {
        if (k >= c.Length)
        {
            return;
        }
        int lo = 0, hi = c.Length - 1;
        uint state = 12345;
        while (lo < hi)
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            float pivot = c[lo + (int)(state % (uint)(hi - lo + 1))].Logit;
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
