using System.Text;
using DirectLLM.Gpu;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>The solver's decision. Dense: the first <see cref="GpuLayers"/> layers on the GPU (like -ngl), the head
/// too when all are. MoE: GPU layers keep attention, norms and router resident; their routed experts are resident,
/// cached in <see cref="ExpertSlots"/> VRAM slots, or computed on the CPU (<see cref="ExpertMode"/>).</summary>
public sealed record PlacementPlan
{
    public required int GpuLayers { get; init; }
    public required int LayerCount { get; init; }
    public required bool HeadOnGpu { get; init; }
    public required bool IsMoe { get; init; }
    public required ExpertMode ExpertMode { get; init; }
    public required int ExpertSlots { get; init; }
    public required ulong ExpertSlotBytes { get; init; }

    /// <summary>Cpu expert mode: VRAM slots that only prefill batches use, uploading their experts for the grouped
    /// GEMM (<see cref="GpuMoeOptions.PrefillCacheSlots"/>); counted in <see cref="ExpertVramBytes"/>.</summary>
    public int PrefillExpertSlots { get; init; }

    /// <summary>VRAM: resident non-expert weights (incl. head), experts, KV, scratch, and what was available.</summary>
    public required ulong WeightBytes { get; init; }
    public required ulong ExpertVramBytes { get; init; }
    public required ulong KvBytes { get; init; }
    public required ulong ScratchBytes { get; init; }
    public required ulong AvailableBytes { get; init; }

    /// <summary>Bytes of the model the CPU reads from RAM (page cache of the mmap): CPU layers, embeddings, head when
    /// on the CPU, and the experts not in VRAM.</summary>
    public required ulong RamBytes { get; init; }

    public required string Adapter { get; init; }

    /// <summary>Estimated decode hit rate of the expert cache (<see cref="PlacementSolver.EstimateHitRate"/>).</summary>
    public required double EstimatedHitRate { get; init; }

    /// <summary>Estimated bytes per decoded token: read from VRAM, uploaded over PCIe, read by the CPU from RAM.</summary>
    public required ulong VramReadPerToken { get; init; }
    public required ulong PcieBytesPerToken { get; init; }
    public required ulong RamReadPerToken { get; init; }

    /// <summary>Cost-model decode estimates (tokens/s) for this plan and for running everything on the CPU.</summary>
    public required double EstimatedTokensPerSecond { get; init; }
    public required double EstimatedCpuTokensPerSecond { get; init; }

    /// <summary>The cost model inputs the estimates used (calibrated or defaults).</summary>
    public CostModel CostModel { get; init; } = CostModel.Default;

    /// <summary>Where the host copy of the routed experts lives (Mmap for dense models).</summary>
    public ExpertSource ExpertSource { get; init; } = ExpertSource.Mmap;

    /// <summary>Host expert arena slots and slot size (Arena source).</summary>
    public int ArenaSlots { get; init; }
    public ulong ArenaSlotBytes { get; init; }
    public ulong ArenaBytes => (ulong)ArenaSlots * ArenaSlotBytes;

    /// <summary>Routed expert bytes the host tiers back (every expert not resident in VRAM).</summary>
    public ulong HostExpertBytes { get; init; }

    /// <summary>Estimated share of the decode expert lookups that reach the host and are served from RAM (arena or
    /// page cache) rather than the SSD.</summary>
    public double EstimatedRamHitRate { get; init; } = 1;

    /// <summary>Estimated bytes read from the SSD per decoded token (expert misses of every tier).</summary>
    public ulong SsdReadPerToken { get; init; }

    /// <summary>Remarks of the solver (e.g. a RAM budget raised to the minimum).</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];

    /// <summary>DirectML prefill attention: rows per pass (0 = off, the own kernel only), the VRAM reserved for its
    /// temporary and mask, the batches it applies to (pos0 + n keys at least), and why it is off.</summary>
    public int DmlAttentionRows { get; init; }
    public ulong DmlAttentionBytes { get; init; }
    public int DmlAttentionMinKeys { get; init; } = Gpu.DmlAttention.DefaultMinKeys;
    public string? DmlAttentionNote { get; init; }

    public bool DmlAttention => DmlAttentionRows > 0;

    /// <summary>VRAM of the prefill stream (<see cref="GpuLayerStream"/>): prefill batches of the CPU layers run on
    /// the GPU with their weights streamed in. 0 = the CPU layers prefill on the CPU.</summary>
    public ulong StreamBytes { get; init; }

    public string DmlAttentionText => DmlAttention
        ? $"DirectML for prefill batches over {DmlAttentionMinKeys}+ keys, {DmlAttentionRows} rows per pass, " +
          $"{DmlAttentionBytes / (1024.0 * 1024):F0} MiB reserved"
        : $"own kernel (DirectML: {DmlAttentionNote ?? "off"})";

    public bool GpuBeatsCpu => GpuLayers > 0 && EstimatedTokensPerSecond > EstimatedCpuTokensPerSecond;

    public ulong TotalBytes => WeightBytes + ExpertVramBytes + KvBytes + ScratchBytes + DmlAttentionBytes + StreamBytes;

    /// <summary>The old one-line summary.</summary>
    public override string ToString() =>
        $"{GpuLayers}/{LayerCount} layers on {Adapter}{(HeadOnGpu ? " + output head" : "")}" +
        (IsMoe && GpuLayers > 0 ? $", experts {ExpertModeText}" : "") +
        $": weights {WeightBytes >> 20} MiB, {(ExpertVramBytes > 0 ? $"experts {ExpertVramBytes >> 20} MiB, " : "")}" +
        $"KV {KvBytes >> 20} MiB, scratch {ScratchBytes >> 20} MiB" +
        (DmlAttention ? $", DML attention {DmlAttentionBytes >> 20} MiB" : "") +
        (StreamBytes > 0 ? $", prefill stream {StreamBytes >> 20} MiB" : "") + $" of {AvailableBytes >> 20} MiB available";

    public string ExpertModeText => ExpertMode switch
    {
        ExpertMode.Resident => "resident",
        ExpertMode.Cache => $"cached ({ExpertSlots} slots)",
        _ when PrefillExpertSlots > 0 => $"on CPU (prefill: {PrefillExpertSlots} VRAM slots)",
        _ => "on CPU",
    };

    public string Describe()
    {
        static string M(ulong b) => $"{b / (1024.0 * 1024):F0} MiB";
        var s = new StringBuilder();
        s.AppendLine($"GPU: {Adapter}, {M(AvailableBytes)} usable VRAM");
        s.AppendLine($"Layers: {GpuLayers}/{LayerCount} on GPU{(HeadOnGpu ? ", output head on GPU" : ", output head on CPU")}");
        if (IsMoe)
        {
            s.AppendLine($"Experts: {ExpertModeText}" + (ExpertMode == ExpertMode.Cache
                ? $", slot {ExpertSlotBytes / 1024} KiB, est. decode hit rate {EstimatedHitRate:P0}" : ""));
        }
        s.AppendLine($"VRAM: weights {M(WeightBytes)}, experts {M(ExpertVramBytes)}, KV {M(KvBytes)}, scratch {M(ScratchBytes)}, " +
                     $"DML attention {M(DmlAttentionBytes)}" + (StreamBytes > 0 ? $", prefill stream {M(StreamBytes)}" : "") +
                     $" = {M(TotalBytes)}");
        if (GpuLayers > 0)
        {
            s.AppendLine($"Prefill attention: {DmlAttentionText}");
        }
        if (StreamBytes > 0)
        {
            s.AppendLine($"Prefill of the CPU layers: on the GPU, weights streamed per layer, for batches of " +
                         $"{GpuLayerStream.DefaultMinTokens}+ tokens");
        }
        s.AppendLine($"RAM (mmap page cache): {M(RamBytes - (ExpertSource == ExpertSource.Arena ? HostExpertBytes : 0))} " +
                     "read by the CPU or copied on demand");
        if (IsMoe && HostExpertBytes > 0)
        {
            s.AppendLine(ExpertSource == ExpertSource.Arena
                ? $"RAM arena: {ArenaSlots} slots of {ArenaSlotBytes / 1024} KiB = {M(ArenaBytes)} for {M(HostExpertBytes)} of experts, " +
                  $"est. hit rate {EstimatedRamHitRate:P0} of the host lookups"
                : $"Experts on the host: {M(HostExpertBytes)} through the mmap (page cache), est. hit rate {EstimatedRamHitRate:P0}");
            s.AppendLine($"SSD: est. {M(SsdReadPerToken)} per decoded token at {CostModel.SsdRandomBandwidth / 1e6:F0} MB/s " +
                         $"= {SsdReadPerToken / CostModel.SsdRandomBandwidth * 1e3:F1} ms" +
                         (ExpertSource == ExpertSource.Arena ? " (unbuffered reads)" : ""));
        }
        foreach (string note in Notes)
        {
            s.AppendLine("Note: " + note);
        }
        s.AppendLine($"Per decoded token: VRAM read {M(VramReadPerToken)}, PCIe upload {M(PcieBytesPerToken)}, RAM read {M(RamReadPerToken)}");
        s.AppendLine($"Cost model: {CostModel}");
        s.Append($"Estimated decode: {EstimatedTokensPerSecond:F1} tok/s (CPU only: {EstimatedCpuTokensPerSecond:F1} tok/s) -> " +
                 (GpuBeatsCpu ? "GPU" : "CPU") + (CostModel.Calibrated ? "" : " (uncalibrated estimate)"));
        return s.ToString();
    }
}
