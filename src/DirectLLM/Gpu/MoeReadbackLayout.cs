namespace DirectLLM.Gpu;

/// <summary>Byte offsets in <see cref="GpuMoeShared.Readback"/>, the buffer a MoE layer reads its routing back
/// through: [ids | weights | normalized input | GPU slot table | status words | residual]. Ids, weights and the
/// table hold up to MaxPairs entries, the normalized input up to the largest batch, the residual one decode token's
/// lookahead input. A buffer a shader writes has a sequence word before the first part, at byte 0, and one after the
/// last, at <paramref name="Tail"/> (0: none; <see cref="MoeReadback.Arrived"/>).</summary>
internal readonly record struct MoeReadbackLayout(ulong Ids, ulong Weights, ulong Norm, ulong Table, ulong Status,
    ulong Hidden, ulong Size, ulong Tail)
{
    /// <param name="maxPairs">Largest batch times the experts used per token.</param>
    /// <param name="maxBatch">Largest batch (tokens).</param>
    /// <param name="embedding">Embedding length.</param>
    /// <param name="layers">Layer count (one status word each).</param>
    /// <param name="residual">Floats of the residual the decode lookahead reads (<see cref="Cpu.IRouterInput.Width"/>).</param>
    /// <param name="sequenced">With the sequence words of the direct readback.</param>
    public static MoeReadbackLayout For(int maxPairs, int maxBatch, int embedding, int layers, int residual,
        bool sequenced = false)
    {
        ulong pairs = (ulong)maxPairs;
        ulong ids = sequenced ? 16UL : 0; // the word, padded
        ulong table = ids + pairs * 8 + (ulong)maxBatch * (ulong)embedding * 4;
        ulong status = table + pairs * 4;
        ulong hidden = (status + (ulong)layers * 4 + 15) & ~15UL;
        ulong end = hidden + (ulong)residual * 4;
        return new MoeReadbackLayout(Ids: ids, Weights: ids + pairs * 4, Norm: ids + pairs * 8, Table: table,
            Status: status, Hidden: hidden, Size: sequenced ? end + 16 : end, Tail: sequenced ? end : 0);
    }
}
