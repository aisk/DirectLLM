using DirectLLM.Gpu;

namespace DirectLLM.Runtime;

/// <summary>The prefill batch: the candidates, the upload-bound batch and the submission time cap.</summary>
internal static partial class PlacementSolver
{
    /// <summary>Prefill batches the planner chooses from, largest first (<see cref="ChooseBatch"/>).</summary>
    public static readonly int[] BatchCandidates = [512, 256, 128];

    /// <summary>Share of the decode estimate a larger prefill batch may cost (its scratch takes VRAM).</summary>
    public const double BatchTolerance = 0.02;

    /// <summary>The prefill batch of a GPU plan when none is forced: the largest of <see cref="BatchCandidates"/>
    /// whose plan keeps the GPU layers, the output head, the expert mode, the prefill stream and
    /// the sliding layers' reserve of the plan at the smallest one and
    /// whose decode estimate is within <see cref="BatchTolerance"/> of it. Larger batches prefill faster on the GPU
    /// (fewer passes over the weights) but take scratch VRAM.</summary>
    internal static int ChooseBatch(ModelInventory inv, HardwareInfo hw, PlanOptions o)
    {
        o = o with { KvFirst = false }; // the RAM split does not move the batch
        // A batch whose heaviest layer would run longer than a submission should (SubmissionLimits) is not a candidate;
        // below the smallest candidate the batch shrinks to fit (not on a software adapter, which has no TDR).
        int cap = hw.Caps?.Software == true ? int.MaxValue
            : SubmissionLimits.MaxPrefillBatch(MaxLayerFlopsPerToken(inv), hw.Cost);
        if (cap < BatchCandidates[^1])
        {
            int floor = (int)(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, cap) + 1) / 2);
            return Math.Max(MinTimedBatch, floor);
        }
        int smallest = BatchCandidates[^1];
        PlacementPlan at;
        try
        {
            at = Solve(inv, hw, o with { MaxBatch = smallest });
        }
        catch (OutOfVideoMemoryException)
        {
            return smallest;
        }
        if (UploadBound(at))
        {
            return ChooseUploadBoundBatch(inv, hw, o, at, cap);
        }
        foreach (int batch in BatchCandidates[..^1].Where(b => b <= cap))
        {
            try
            {
                PlacementPlan p = Solve(inv, hw, o with { MaxBatch = batch });
                if (p.GpuLayers == at.GpuLayers && p.HeadOnGpu == at.HeadOnGpu && p.ExpertMode == at.ExpertMode &&
                    p.WindowReserve == at.WindowReserve && (p.StreamBytes > 0 || at.StreamBytes == 0) &&
                    p.EstimatedTokensPerSecond >= (1 - BatchTolerance) * at.EstimatedTokensPerSecond)
                {
                    return batch;
                }
            }
            catch (OutOfVideoMemoryException)
            {
                // Try a smaller batch.
            }
        }
        return smallest;
    }

    /// <summary>Whether a plan's prefill uploads the routed experts per batch: a MoE plan with GPU layers whose
    /// experts are not resident (a slot cache, or CPU experts with prefill slots). Each batch copies the distinct
    /// experts its tokens pick, so a larger batch copies far fewer bytes per token.</summary>
    internal static bool UploadBound(PlacementPlan p) =>
        p.IsMoe && p.GpuLayers > 0 && (p.ExpertMode == ExpertMode.Cache || p.PrefillExpertSlots > 0);

    /// <summary>Prefill batches an upload-bound plan also chooses from (<see cref="ChooseUploadBoundBatch"/>).</summary>
    public static readonly int[] UploadBoundBatchCandidates = [4096, 2048, 1024];

    /// <summary>The reference turn of the batch choice of an upload-bound plan: a cold request of
    /// <see cref="AgentTurn.ColdPromptTokens"/> from position 0 and the tokens decoded after it.</summary>
    public const int BatchTurnDecodeTokens = 256;

    /// <summary>Share of the decode estimate an upload-bound plan's larger batch may cost (its scratch takes expert
    /// slots). Measured decode lost more than the estimate (Qwen3.5-35B-A3B at 4096: estimate -7%, measured -10%;
    /// docs/decisions.md, "Prefill batch chosen by the planner").</summary>
    public const double UploadBoundBatchTolerance = 0.03;

    /// <summary>The prefill batch of an upload-bound plan (<see cref="UploadBound"/>): of
    /// <see cref="UploadBoundBatchCandidates"/> and <see cref="BatchCandidates"/>, among those whose plan keeps the
    /// GPU layers, the output head and the expert mode of <paramref name="at"/> (the plan at the smallest batch) and
    /// whose decode estimate is within <see cref="UploadBoundBatchTolerance"/> of the best of these plans', the one
    /// with the shortest estimated turn: <see cref="AgentTurn.ColdPromptTokens"/> prefilled (at most the context;
    /// the estimate costs the uploads per batch) plus <see cref="BatchTurnDecodeTokens"/> decoded with the context
    /// half full. The best estimate, not the smallest batch's, is the reference: what else the plan places (the MTP
    /// head) can make the smallest batch's estimate the lower one. Batches above <paramref name="cap"/> (the
    /// submission time cap) are not candidates.</summary>
    private static int ChooseUploadBoundBatch(ModelInventory inv, HardwareInfo hw, PlanOptions o, PlacementPlan at,
        int cap)
    {
        var plans = new List<(int Batch, PlacementPlan Plan)> { (BatchCandidates[^1], at) };
        foreach (int batch in UploadBoundBatchCandidates.Concat(BatchCandidates[..^1]).Where(b => b <= cap))
        {
            try
            {
                PlacementPlan p = Solve(inv, hw, o with { MaxBatch = batch });
                if (p.GpuLayers == at.GpuLayers && p.HeadOnGpu == at.HeadOnGpu && p.ExpertMode == at.ExpertMode &&
                    UploadBound(p))
                {
                    plans.Add((batch, p));
                }
            }
            catch (OutOfVideoMemoryException)
            {
                // Try a smaller batch.
            }
        }
        int prompt = Math.Min(AgentTurn.ColdPromptTokens, o.ContextSize - 1);
        double Turn(PlacementPlan p) =>
            p.Prefill is null || p.EstimatedTokensPerSecond <= 0 ? double.PositiveInfinity
                : p.Prefill.Seconds(prompt, 0) + BatchTurnDecodeTokens / p.EstimatedTokensPerSecond;
        double floor = (1 - UploadBoundBatchTolerance) * plans.Max(x => x.Plan.EstimatedTokensPerSecond);
        return plans.Where(x => x.Plan.EstimatedTokensPerSecond >= floor)
            .MinBy(x => Turn(x.Plan)).Batch;
    }

    /// <summary>The smallest prefill batch the submission time cap (<see cref="SubmissionLimits.MaxPrefillBatch"/>) picks.</summary>
    public const int MinTimedBatch = 16;

    /// <summary>Matmul FLOPs per token of the heaviest layer (its dense weights and the experts a token uses).</summary>
    internal static double MaxLayerFlopsPerToken(ModelInventory inv)
    {
        int k = Math.Max(1, inv.Config.ExpertUsedCount);
        double max = 0;
        for (int i = 0; i < inv.Config.LayerCount; i++)
        {
            (double dense, double expert) = LayerParams(inv, i);
            max = Math.Max(max, 2 * (dense + k * expert));
        }
        return max;
    }
}
