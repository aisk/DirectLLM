using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Byte layout of one expert in a VRAM slot: [gate | up | down] in GGUF layout. When gate and up have the
/// same type they form one [2 nff x n_embd] matrix (one kernel); otherwise they run as two.</summary>
internal readonly record struct ExpertSlotLayout(GgmlType GateType, GgmlType UpType, GgmlType DownType, ulong GateBytes,
    ulong UpBytes, ulong DownBytes)
{
    /// <summary>Gate and up share a type: one fused matrix.</summary>
    public bool FusedGateUp => GateType == UpType;

    public ulong UpOffset => GateBytes;
    public ulong DownOffset => GateBytes + UpBytes;

    /// <summary>Bytes the expert occupies (without padding).</summary>
    public ulong Bytes => GateBytes + UpBytes + DownBytes;

    /// <summary>Slot stride: room for the kernels' tail reads, 256-byte aligned.</summary>
    public ulong SlotBytes => (Bytes + GpuKernels.WeightTailPadding + 255) & ~255UL;

    public static ExpertSlotLayout Of(GgufFile f, int layer, ModelConfig c)
    {
        string p = $"blk.{layer}.";
        GgufTensor gate = f.GetTensor(p + "ffn_gate_exps.weight");
        GgufTensor up = f.GetTensor(p + "ffn_up_exps.weight");
        GgufTensor down = f.GetTensor(p + "ffn_down_exps.weight");
        MmapExpertWeights.CheckExperts(gate, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        MmapExpertWeights.CheckExperts(up, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        MmapExpertWeights.CheckExperts(down, c.ExpertFeedForwardLength, c.EmbeddingLength, c.ExpertCount);
        return new ExpertSlotLayout(gate.Type, up.Type, down.Type,
            GpuKernels.WeightBytes(gate.Type, c.EmbeddingLength, c.ExpertFeedForwardLength),
            GpuKernels.WeightBytes(up.Type, c.EmbeddingLength, c.ExpertFeedForwardLength),
            GpuKernels.WeightBytes(down.Type, c.ExpertFeedForwardLength, c.EmbeddingLength));
    }

    /// <summary>Whether the GPU expert kernels support this layer.</summary>
    public bool GpuSupported(ModelConfig c) =>
        GpuKernels.SupportsExperts(GateType) && GpuKernels.SupportsExperts(UpType) &&
        GpuKernels.SupportsExperts(DownType) &&
        c.EmbeddingLength % GpuKernels.RowGranularity(GateType) == 0 &&
        c.EmbeddingLength % GpuKernels.RowGranularity(UpType) == 0 && UpOffset % 4 == 0 && DownOffset % 4 == 0 &&
        c.ExpertFeedForwardLength % GpuKernels.RowGranularity(DownType) == 0 &&
        c.ExpertFeedForwardLength % 4 == 0 && c.ExpertCount <= 256 && c.ExpertUsedCount <= 32;
}
