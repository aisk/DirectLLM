namespace DirectLLM.Runtime;

/// <summary>Decode hit rate of the VRAM expert cache against the fraction f of a layer's experts it holds: miss rate
/// exp(-<see cref="Scale"/> f^<see cref="Exponent"/>). Routing is skewed and consecutive tokens share experts, so hits
/// beat the uniform estimate f; how much depends on the family's router (Qwen3's 128 experts concentrate more than
/// Qwen3.5's 256), so each architecture has its own fit (<see cref="IModelArchitecture.ExpertHitCurve"/>).</summary>
internal sealed record ExpertHitCurve(double Scale, double Exponent, double Clustering = ExpertHitCurve.DefaultClustering)
{
    /// <summary>Measured on Qwen3-30B-A3B and Qwen3.5-35B-A3B (top-8): the share of MoE layers with a miss is that of
    /// independent misses over 0.6 k experts (91% hits: 34% of the layers, not 1 - 0.91^8 = 53%).</summary>
    public const double DefaultClustering = 0.6;

    public double HitRate(double f) => f <= 0 ? 0 : 1 - Math.Exp(-Scale * Math.Pow(Math.Min(1, f), Exponent));

    /// <summary>The share of a token's MoE layers that miss at least one of their <paramref name="k"/> experts at hit
    /// rate <paramref name="hit"/>. Misses cluster: a token off the cached distribution misses several experts in the
    /// same layer, so fewer layers take the CPU path than independent misses (1 - hit^k) would.</summary>
    public double LayerMissRate(double hit, int k) => 1 - Math.Pow(hit, k * Clustering);

    /// <summary>Qwen3-30B-A3B (128 experts, top-8) decode with the CPU miss policy, the global LRU over 900 to 4174
    /// slots of 6144 (f 0.15 -> 57%, 0.24 -> 72%, 0.41 -> 88%, 0.57 -> 96%, 0.68 -> 98%; dllm dev ctxbench at 1K to 8K
    /// on the docs). The curve of a family without its own fit.</summary>
    public static ExpertHitCurve Default { get; } = new(5.9, 1.04);

    /// <summary>Per-layer partitions (a few slots per layer, <see cref="PlacementSolver.EstimateHitRate(int, int,
    /// DirectLLM.Model.ModelConfig, bool?, ExpertHitCurve?)"/>): consecutive tokens' reuse dominates there, which the
    /// global fits above do not reach down to. Fitted on Qwen3-30B-A3B with the global points of its time (f 0.041 ->
    /// 36.8%; global 0.26 -> 89.6%, 0.68 -> 98.6%).</summary>
    public static ExpertHitCurve PerLayer { get; } = new(5.7, 0.75);

    /// <summary>Qwen3.5-35B-A3B (256 experts, top-8), the same way over 1500 to 5961 slots of 10240: flatter routing
    /// than Qwen3's (f 0.15 -> 61%, 0.24 -> 72%, 0.34 -> 82%, 0.44 -> 88%, 0.58 -> 93%).</summary>
    public static ExpertHitCurve Qwen35 { get; } = new(4.0, 0.77);

    /// <summary>Qwen4-35B-A3B (256 experts, top-8, routed from the hyper-connection streams' mean), over 1000 to 3382
    /// slots of 10240: more concentrated than Qwen3.5's (f 0.10 -> 56%, 0.18 -> 70%, 0.24 -> 79%, 0.33 -> 88%).</summary>
    public static ExpertHitCurve Qwen4 { get; } = new(5.2, 0.81);
}
