using DirectLLM.Runtime;

namespace DirectLLM.Tests;

public class SamplerTests
{
    private static float[] Logits(params float[] v) => v;

    [Fact]
    public void GreedyPicksArgmax()
    {
        var s = new Sampler(SamplingOptions.Greedy);
        Assert.Equal(2, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
    }

    /// <summary>Speculative sampling keeps the distribution: accepting a draft with probability p(draft) and
    /// otherwise drawing from p without it gives the tokens <see cref="Sampler.Sample"/> gives, for a likely, an
    /// unlikely and a filtered-out draft; greedy accepts exactly the argmax.</summary>
    [Fact]
    public void SpeculativeSamplingKeepsTheDistribution()
    {
        float[] l = Logits(0.5f, 2f, 1.5f, -1f, 0f);
        var options = new SamplingOptions { Temperature = 0.8f, TopK = 4, TopP = 1, MinP = 0, Seed = 7 };
        const int draws = 200_000;
        double[] expected = new double[l.Length];
        var plain = new Sampler(options);
        for (int i = 0; i < draws; i++)
        {
            expected[plain.Sample(l)]++;
        }
        foreach (int draft in new[] { 1, 0, 3 })
        {
            var s = new Sampler(options with { Seed = 11 + draft });
            double[] actual = new double[l.Length];
            int accepted = 0;
            for (int i = 0; i < draws; i++)
            {
                int t = s.SampleSpeculative(l, draft, out bool ok);
                Assert.Equal(t == draft, ok);
                accepted += ok ? 1 : 0;
                actual[t]++;
            }
            for (int t = 0; t < l.Length; t++)
            {
                Assert.True(Math.Abs(actual[t] - expected[t]) / draws < 0.006,
                    $"draft {draft}: token {t} drawn {actual[t]} times, plain sampling {expected[t]}");
            }
            Assert.Equal(expected[draft] / draws, (double)accepted / draws, 2);
        }
        Assert.Equal(0d, expected[3]); // top-k 4 drops the lowest logit, so its draft is never accepted
        var greedy = new Sampler(SamplingOptions.Greedy);
        Assert.Equal(1, greedy.SampleSpeculative(l, 1, out bool hit));
        Assert.True(hit);
        Assert.Equal(1, greedy.SampleSpeculative(l, 2, out hit));
        Assert.False(hit);
    }

    /// <summary>Auto speculation keeps the faster kind of step: with Qwen4-35B's measured costs (a speculative step
    /// 1.57 times a plain one) it speculates at 92% acceptance and decodes plainly at 50%, probes the other kind every
    /// interval, and follows a change of text both ways.</summary>
    [Fact]
    public void SpeculationControllerKeepsTheFasterStep()
    {
        const double plain = 0.025, spec = plain * 1.57;
        // Runs n steps of a text whose drafts are accepted at rate a (as a fraction of steps that gain a token).
        (int Spec, int Plain) Steps(SpeculationController c, double a, int n)
        {
            int s = 0, p = 0;
            double credit = 0;
            for (int i = 0; i < n; i++)
            {
                if (c.Next())
                {
                    s++;
                    credit += a;
                    int tokens = 1;
                    if (credit >= 1)
                    {
                        credit -= 1;
                        tokens = 2;
                    }
                    if (c.Measures)
                    {
                        c.Record(true, spec, tokens);
                    }
                }
                else
                {
                    p++;
                    if (c.Measures)
                    {
                        c.Record(false, plain, 1);
                    }
                }
            }
            return (s, p);
        }
        var code = new SpeculationController(16);
        (_, int p1) = Steps(code, 0.92, 200);
        Assert.True(code.On);
        Assert.True(code.Gain > 1.15, $"gain {code.Gain:F2}");
        Assert.InRange(p1, SpeculationController.PlainWarmup,
            SpeculationController.PlainWarmup + 200 / (16 * SpeculationController.PlainProbeFactor) + 1);
        (int s2, _) = Steps(code, 0.50, 400);
        Assert.False(code.On);
        Assert.True(s2 < 400 / 4, $"{s2} speculative steps of 400 on a 50% text");
        Steps(code, 0.92, 400);
        Assert.True(code.On);
        var never = new SpeculationController(0);
        Steps(never, 0.0, 50);
        Assert.True(never.On);
    }

    /// <summary>Where speculation loses by far (Qwen4-35B-A3B at a 127K context: a verify about twice a plain step
    /// and more right after the prompt), the probes come ever less often, and a generation starts with plain steps it does not measure, more after a long prompt; a new generation probes at
    /// the base interval again.</summary>
    [Fact]
    public void SpeculationControllerBacksOffWhereItLoses()
    {
        var c = new SpeculationController(8);
        c.BeginGeneration(prefilled: 130048);
        Assert.Equal(1 + SpeculationController.MaxColdSteps, SpeculationController.ColdSteps(130048));
        Assert.Equal(9, SpeculationController.ColdSteps(4096));
        Assert.Equal(1, SpeculationController.ColdSteps(497));
        for (int i = 0; i < 1 + SpeculationController.MaxColdSteps; i++)
        {
            Assert.False(c.Next());
            Assert.False(c.Measures);
        }
        // The first speculative step sets speculation up (not measured), then the warm-up: speculative, plain,
        // speculative, plain, speculative.
        Assert.True(c.Next());
        Assert.False(c.Measures);
        foreach (bool spec in new[] { true, false, true, false, true })
        {
            Assert.Equal(spec, c.Next());
            Assert.True(c.Measures);
            c.Record(spec, spec ? 0.055 : 0.025, spec ? 2 : 1);
        }
        Assert.False(c.On);
        var probes = new List<int>();
        for (int i = 0; i < 400; i++)
        {
            if (c.Next())
            {
                probes.Add(i);
                c.Record(true, 0.055, 2);
            }
            else
            {
                c.Record(false, 0.025, 1);
            }
        }
        Assert.False(c.On);
        // 8, 16, then every 32 steps.
        Assert.Equal([7, 23, 55, 87, 119, 151, 183, 215, 247, 279, 311, 343, 375], probes);
        Assert.Equal(8 * SpeculationController.MaxProbeFactor, c.SpeculativeProbeInterval);
        c.BeginGeneration();
        Assert.Equal(8, c.SpeculativeProbeInterval);
    }

    [Fact]
    public void RepeatPenaltyFollowsLlamaCpp()
    {
        var s = new Sampler(SamplingOptions.Greedy with { RepeatPenalty = 2f, PenaltyLastN = 64 });
        s.Accept(2);
        // logit 3 -> 1.5 (divided), so token 3 (2.0) wins.
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        var t = new Sampler(SamplingOptions.Greedy with { PresencePenalty = 2.5f });
        t.Accept(2);
        Assert.Equal(3, t.Sample(Logits(0.1f, 1f, 3f, 2f)));
    }

    [Fact]
    public void TopKOneIsGreedy()
    {
        var s = new Sampler(new SamplingOptions { Temperature = 1.5f, TopK = 1, Seed = 1 });
        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(2, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        }
    }

    [Fact]
    public void SeedIsReproducibleAndMinPFilters()
    {
        float[] l = Enumerable.Range(0, 100).Select(i => (float)Math.Sin(i)).ToArray();
        var a = new Sampler(new SamplingOptions { Temperature = 1f, Seed = 42, TopK = 0, TopP = 1, MinP = 0 });
        var b = new Sampler(new SamplingOptions { Temperature = 1f, Seed = 42, TopK = 0, TopP = 1, MinP = 0 });
        for (int i = 0; i < 50; i++)
        {
            Assert.Equal(a.Sample(l), b.Sample(l));
        }
        // min-p 0.9: only logits within log(0.9) of the max survive.
        var c = new Sampler(new SamplingOptions { Temperature = 1f, Seed = 3, TopK = 0, TopP = 1, MinP = 0.9f });
        float max = l.Max();
        for (int i = 0; i < 50; i++)
        {
            Assert.True(l[c.Sample(l)] >= max + MathF.Log(0.9f));
        }
    }

    [Fact]
    public void PenaltyLastNMinusOneCoversWholeHistory()
    {
        var s = new Sampler(SamplingOptions.Greedy with { RepeatPenalty = 4f, PenaltyLastN = -1 });
        s.Accept(2);
        for (int i = 0; i < 5000; i++)
        {
            s.Accept(0);
        }
        // Token 2 was seen 5000 tokens ago and is still penalized: 3 / 4 < 2.
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));

        var w = new Sampler(SamplingOptions.Greedy with { RepeatPenalty = 4f, PenaltyLastN = 64 });
        w.Accept(2);
        for (int i = 0; i < 5000; i++)
        {
            w.Accept(0);
        }
        Assert.Equal(2, w.Sample(Logits(0.1f, 1f, 3f, 2f)));
    }

    [Fact]
    public void FrequencyPenaltyCountsRepeats()
    {
        var s = new Sampler(SamplingOptions.Greedy with { FrequencyPenalty = 0.6f, PenaltyLastN = -1 });
        s.Accept(2);
        s.Accept(2);
        s.Accept(1);
        // 3 - 2*0.6 = 1.8 < 2.0; 1 - 0.6 = 0.4
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        // Counts are cleared between samples.
        Assert.Equal(3, s.Sample(Logits(0.1f, 1f, 3f, 2f)));
        Assert.Equal(2, s.Sample(Logits(0.1f, 1f, 3.3f, 2f)));
    }

    /// <summary>Top-p without top-k must keep exactly the nucleus of a full sort.</summary>
    [Theory]
    [InlineData(0.5f, 0f)]
    [InlineData(0.9f, 0f)]
    [InlineData(0.99f, 0.01f)]
    [InlineData(1f, 0.2f)]
    public void TopPWithoutTopKKeepsNucleus(float topP, float minP)
    {
        var rnd = new Random(7);
        float[] l = Enumerable.Range(0, 5000).Select(_ => (float)(rnd.NextDouble() * 8)).ToArray();
        // Reference nucleus from a full sort.
        int[] order = Enumerable.Range(0, l.Length).OrderByDescending(i => l[i]).ToArray();
        double max = l.Max(), sum = l.Sum(x => Math.Exp(x - max));
        var allowed = new HashSet<int>();
        double cum = 0;
        foreach (int i in order)
        {
            allowed.Add(i);
            cum += Math.Exp(l[i] - max) / sum;
            if (cum >= topP - 1e-6)
            {
                break;
            }
        }
        var s = new Sampler(new SamplingOptions { Temperature = 1f, TopK = 0, TopP = topP, MinP = minP, Seed = 5 });
        var seen = new HashSet<int>();
        for (int i = 0; i < 2000; i++)
        {
            int id = s.Sample(l);
            Assert.Contains(id, allowed);
            Assert.True(l[id] >= max + Math.Log(minP) - 1e-5);
            seen.Add(id);
        }
        Assert.True(seen.Count > 10);
    }
}
