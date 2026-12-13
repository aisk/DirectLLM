namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A cached object's use statistics in one tier (docs/design-prefix-cache-tiers.md 5.2): the decayed use
/// count <see cref="F"/> as of <see cref="Last"/>, the time of the last use.</summary>
internal readonly record struct UseCount(double F, DateTimeOffset Last)
{
    /// <summary>A new object, used once now.</summary>
    public static UseCount First(DateTimeOffset now) => new(1, now);
}

/// <summary>An object as the eviction order sees it (R10): numbers only. <see cref="Saved"/> is the seconds the tier
/// saves by holding it (the cost of getting it without the tier minus the cost of serving it from the tier);
/// <see cref="Parent"/> the index of the object it extends (-1: none), which may not leave before it
/// (<see cref="PrefixScore.EvictionOrder"/>); <see cref="Pinned"/>: never evicted.</summary>
internal readonly record struct ScoreView(UseCount Uses, double Saved, long Bytes, int Parent = -1, bool Pinned = false);

/// <summary>The one policy of every tier (docs/design-prefix-cache-tiers.md 5.2): <c>score = F x saved / bytes</c>,
/// the lowest first, with <c>F</c> the use count decayed exponentially by the tier's half-life (LRFU's count in place of
/// GDSF's eviction clock, so an idle cache still ages, across restarts). Frequency, recency, size and recompute cost
/// enter one number: an object used often, recently, that costs a long prefill and few bytes stays. Pure.</summary>
internal static class PrefixScore
{
    /// <summary>Half-lives of the use count per tier: a tier that is cheap to refill forgets fast.</summary>
    public static readonly TimeSpan VramHalfLife = TimeSpan.FromMinutes(5), RamHalfLife = TimeSpan.FromHours(1),
        DiskHalfLife = TimeSpan.FromDays(7);

    /// <summary><paramref name="u"/>'s count decayed to <paramref name="now"/>.</summary>
    public static double Decayed(UseCount u, DateTimeOffset now, TimeSpan halfLife)
    {
        double age = Math.Max(0, (now - u.Last).TotalSeconds);
        return u.F * Math.Pow(2, -age / halfLife.TotalSeconds);
    }

    /// <summary>A use at <paramref name="now"/>: <c>F &lt;- 1 + F x 2^-(age / H)</c>.</summary>
    public static UseCount Use(UseCount u, DateTimeOffset now, TimeSpan halfLife) =>
        new(1 + Decayed(u, now, halfLife), now > u.Last ? now : u.Last);

    /// <summary><c>F x saved / bytes</c> at <paramref name="now"/>; 0 or less for an object that saves nothing.</summary>
    public static double Score(in ScoreView v, DateTimeOffset now, TimeSpan halfLife) =>
        v.Saved <= 0 ? v.Saved : Decayed(v.Uses, now, halfLife) * v.Saved / Math.Max(1, v.Bytes);

    /// <summary>The order in which <paramref name="views"/> leave the tier until <paramref name="bytes"/> are freed
    /// (all evictable ones for <see cref="long.MaxValue"/>): the lowest score first among those no other remaining
    /// object extends (leaf first: a shared head outlives its tails), never a pinned one. Ties go to the older last use,
    /// then to the lower index.</summary>
    public static List<int> EvictionOrder(IReadOnlyList<ScoreView> views, DateTimeOffset now, TimeSpan halfLife,
        long bytes = long.MaxValue)
    {
        int n = views.Count;
        int[] children = new int[n];
        for (int i = 0; i < n; i++)
        {
            if (views[i].Parent is int p and >= 0 && p < n)
            {
                children[p]++;
            }
        }
        double[] scores = new double[n];
        for (int i = 0; i < n; i++)
        {
            scores[i] = Score(views[i], now, halfLife);
        }
        var gone = new bool[n];
        var order = new List<int>();
        long freed = 0;
        while (freed < bytes)
        {
            int best = -1;
            for (int i = 0; i < n; i++)
            {
                if (gone[i] || views[i].Pinned || children[i] > 0)
                {
                    continue;
                }
                if (best < 0 || scores[i] < scores[best] ||
                    (scores[i] == scores[best] && views[i].Uses.Last < views[best].Uses.Last))
                {
                    best = i;
                }
            }
            if (best < 0)
            {
                break;
            }
            gone[best] = true;
            order.Add(best);
            freed += views[best].Bytes;
            if (views[best].Parent is int parent and >= 0 && parent < n)
            {
                children[parent]--;
            }
        }
        return order;
    }

    /// <summary>Seconds to prefill <paramref name="tokens"/> at <paramref name="tokensPerSecond"/>.</summary>
    public static double Prefill(long tokens, double tokensPerSecond) => tokens / Math.Max(1, tokensPerSecond);

    /// <summary>Seconds to move <paramref name="bytes"/> at <paramref name="bytesPerSecond"/>, plus a latency.</summary>
    public static double Transfer(long bytes, double bytesPerSecond, double latency = 0) =>
        bytes / Math.Max(1, bytesPerSecond) + latency;
}

/// <summary>The measured rates the score and the restore plans use (docs/design-prefix-cache-tiers.md 5.2): this
/// model's prefill rate (a moving average of prefills of 1024 tokens or more), the upload rate to the device, and the
/// disk's read rate and latency (null without a disk tier).</summary>
internal sealed record PrefixRates(double PrefillTokensPerSecond, double UploadBytesPerSecond,
    double? DiskBytesPerSecond = null, double DiskLatencySeconds = 0.005)
{
    /// <summary>Before any measurement: a GPU prefill of a few hundred tokens per second, PCIe 4 uploads.</summary>
    public static PrefixRates Default { get; } = new(500, 5e9);
}
