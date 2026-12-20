using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>The prefill estimate of a plan (docs/design-agent-context.md 3.4).</summary>
internal static partial class PlacementSolver
{
    /// <summary>Share of the calibrated GEMM rate the prefill attention reaches (Q.K and P.V over the cached keys):
    /// about 3.1 TFLOP/s beside a calibrated 8.9 on the RX 6800, fitted to the growth of Qwen3-8B's ctxbench segment
    /// rates from 8K to 32K keys (649, 324 and 180 tok/s).</summary>
    public const double PrefillAttentionShare = 0.35;

    /// <summary>The rate of a layer's prefill matmuls against the calibrated GEMM (one Q4_K matmul of 256 tokens):
    /// the model's own batches and weight types run about twice as fast, fitted to the 0-8K ctxbench segments of
    /// Qwen3-8B and Qwen3.5-9B (649 and 1051 tok/s, RX 6800), where the plain calibrated rate gave 429 and 580.</summary>
    public const double PrefillGemmScale = 2.0;

    /// <summary>Bits per weight assumed for a layer without known element counts (synthetic inventories): Q4_K.</summary>
    private const double AssumedBitsPerWeight = 4.5;

    /// <summary>Weights a token multiplies in layer <paramref name="i"/> outside its routed experts, and in one routed
    /// expert.</summary>
    private static (double Dense, double Expert) LayerParams(ModelInventory inv, int i)
    {
        ModelConfig c = inv.Config;
        double dense = inv.LayerParams?[i] ??
                       (inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i]) * 8 / AssumedBitsPerWeight;
        double expert = c.IsMoe && inv.ExpertBytes[i] > 0 ? 3.0 * c.EmbeddingLength * c.ExpertFeedForwardLength : 0;
        return (dense, expert);
    }

    /// <summary>Keys a token of layer <paramref name="i"/> attends to with <paramref name="keys"/> positions cached:
    /// what the family's decode reads (all, none in a recurrent layer, the selected window of a sparse one).</summary>
    private static double AttendedKeys(ModelConfig c, int i, double keys)
    {
        const double row = 1 << 20; // large, so a sparse layer's indexer bytes do not count as keys
        return ModelArchitectures.Of(c).DecodeAttentionBytes(c, i, (int)Math.Min(int.MaxValue, keys), row) / row;
    }

    /// <summary>The prefill estimate of a placement: per batch of the plan's size, each GPU layer's matmuls at the
    /// calibrated GEMM rate times <see cref="PrefillGemmScale"/> and its attention at
    /// <see cref="PrefillAttentionShare"/> of the calibrated rate; the routed experts of a
    /// GPU layer not resident in VRAM uploaded once per batch (the distinct experts its tokens pick, missing the
    /// cache's share; Upload policy), or computed on the CPU without prefill slots; each CPU layer streamed through
    /// the GPU or computed on the CPU as the stream model decides (reading its weights and the experts its tokens
    /// pick at the CPU's bandwidth).</summary>
    private static PrefillEstimator PrefillOf(ModelInventory inv, CostModel m, PlanOptions o, int count,
        bool headOnGpu, ExpertMode mode, int slots, int prefillSlots, StreamCostModel? stream)
    {
        ModelConfig c = inv.Config;
        double calibrated = m.GpuGemmFlops > 0 ? m.GpuGemmFlops : CostModel.DefaultGpuGemmFlops;
        double gemm = m.GpuMatmulFlops * PrefillGemmScale, attention = calibrated * PrefillAttentionShare;
        double cpuFlops = m.CpuPrefillFlops > 0 ? m.CpuPrefillFlops : CostModel.DefaultCpuPrefillFlops;
        int maxBatch = Math.Max(1, o.MaxBatch);
        int layers = c.LayerCount, k = Math.Max(1, c.ExpertUsedCount), experts = Math.Max(1, c.ExpertCount);
        double qFlopsPerKey = 4.0 * c.QDim;
        double cached = !c.IsMoe || count == 0 ? 0
            : mode == ExpertMode.Resident ? 1
            : Math.Min(1, (double)(mode == ExpertMode.Cache ? slots : prefillSlots) / ((double)count * experts));
        bool gpuExperts = mode is ExpertMode.Resident or ExpertMode.Cache || prefillSlots > 0;
        double Seconds(int tokens, int position)
        {
            double t = 0;
            for (int p = position; p < position + tokens; p += maxBatch)
            {
                int n = Math.Min(maxBatch, position + tokens - p);
                double mid = p + (n + 1) / 2.0;
                // Distinct experts a layer's n tokens pick (each k of E, independently).
                double touched = experts * (1 - Math.Pow(1 - (double)k / experts, n));
                for (int i = 0; i < layers; i++)
                {
                    (double dense, double expert) = LayerParams(inv, i);
                    double attn = n * qFlopsPerKey * AttendedKeys(c, i, mid);
                    double matmul = n * 2 * dense, expertFlops = n * 2 * k * expert;
                    if (i < count)
                    {
                        t += (matmul + (gpuExperts ? expertFlops : 0)) / gemm + attn / attention;
                        if (expert > 0)
                        {
                            t += gpuExperts
                                ? touched * (1 - cached) * inv.ExpertBytes[i] / m.UploadBandwidth
                                : expertFlops / cpuFlops + touched * inv.ExpertBytes[i] / m.CpuBandwidth;
                        }
                        continue;
                    }
                    if (stream is { } s && inv.StreamBytes(i) > 0 && s.Streams(n, p))
                    {
                        t += s.StreamSeconds(n, p);
                        continue;
                    }
                    double bytes = inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i] +
                                   touched * inv.ExpertBytes[i];
                    t += bytes / m.CpuBandwidth + (matmul + expertFlops + attn) / cpuFlops;
                }
            }
            return t;
        }
        return new PrefillEstimator(Seconds);
    }
}
