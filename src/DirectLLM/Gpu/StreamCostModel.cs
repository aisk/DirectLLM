namespace DirectLLM.Gpu;

/// <summary>Per-batch cost model of <see cref="GpuLayerStream"/>: whether a prefill batch of <c>n</c> tokens at
/// <c>pos0</c> runs the CPU layers on the GPU (weights and KV prefix streamed in) or on the CPU. Pure, built by the
/// planner from the calibrated rates (<c>PlacementSolver.StreamCost</c>), so <c>dllm plan</c> prints the same
/// decisions the runtime makes.
///
/// Per streamed layer and batch:
/// <list type="bullet">
/// <item>GPU: (layer weights + KV prefix) / <see cref="UploadBandwidth"/> (the staging path: parallel memcpy into
/// write-combined memory, then the GPU copy) + fixed submit costs + n x FLOPs / <see cref="GpuFlops"/>.</item>
/// <item>CPU: layer weights / <see cref="CpuBandwidth"/> (each batch reads them from RAM once, which dominates
/// small batches) + n x FLOPs / <see cref="CpuFlops"/>.</item>
/// </list>
/// FLOPs per token are the layer's matmuls plus its attention over pos0 + n/2 keys. A batch streams when the GPU time
/// times <see cref="Margin"/> is below the CPU time.</summary>
internal sealed record StreamCostModel
{
    /// <summary>Host -> VRAM rate of the staging path (bytes/s).</summary>
    public required double UploadBandwidth { get; init; }

    /// <summary>Prefill GEMM rate of the GPU (FLOP/s).</summary>
    public required double GpuFlops { get; init; }

    /// <summary>Prefill matmul rate of the CPU (FLOP/s).</summary>
    public required double CpuFlops { get; init; }

    /// <summary>Weight read rate of the CPU matmuls (bytes/s).</summary>
    public required double CpuBandwidth { get; init; }

    /// <summary>Fixed cost per submission (closing and executing a command list, s).</summary>
    public double SubmitSeconds { get; init; } = 30e-6;

    /// <summary>The GPU time is multiplied by this before the comparison: 2 with uncalibrated rates (an unknown
    /// machine streams only batches the defaults say are twice as fast), 1.2 with measured ones.</summary>
    public double Margin { get; init; } = 2;

    /// <summary>Mean weight bytes of a streamed layer (all four parts).</summary>
    public required double LayerBytes { get; init; }

    /// <summary>Matmul FLOPs per token of a layer (2 x weights).</summary>
    public required double LayerFlopsPerToken { get; init; }

    /// <summary>Attention FLOPs per token and key (Q.K and P.V: 4 x q dim).</summary>
    public required double AttentionFlopsPerKey { get; init; }

    /// <summary>Bytes of one KV position of a layer (K and V, fp16).</summary>
    public required double KvBytesPerPosition { get; init; }

    /// <summary>When &gt; 0: stream exactly the batches of at least this many tokens (debug key prefill-stream-min-tokens
    /// or tests), ignoring the costs.</summary>
    public int MinTokensOverride { get; init; }

    /// <summary>Debug key prefill-stream=on: every multi-token batch the stream can take is streamed.</summary>
    public bool Force { get; init; }

    /// <summary>Whether the rates were measured (for the plan's text).</summary>
    public bool Calibrated { get; init; }

    /// <summary>Staging chunk size (a submission per chunk).</summary>
    private const double ChunkBytes = 16 << 20;

    private double Flops(int n, int pos0) => n * (LayerFlopsPerToken + AttentionFlopsPerKey * (pos0 + (n + 1) / 2.0));

    /// <summary>Seconds of one streamed layer for the batch.</summary>
    public double StreamSeconds(int n, int pos0)
    {
        double bytes = LayerBytes + pos0 * KvBytesPerPosition;
        double submits = Math.Ceiling(bytes / ChunkBytes) + 6; // a chunk each, the four parts, the KV and the layer
        return bytes / UploadBandwidth + submits * SubmitSeconds + Flops(n, pos0) / GpuFlops;
    }

    /// <summary>Seconds of one resident GPU layer for the batch (no weight copy).</summary>
    public double GpuSeconds(int n, int pos0) => Flops(n, pos0) / GpuFlops;

    /// <summary>Seconds of one layer on the CPU for the batch.</summary>
    public double CpuSeconds(int n, int pos0) => LayerBytes / CpuBandwidth + Flops(n, pos0) / CpuFlops;

    /// <summary>Whether a batch of <paramref name="n"/> tokens at <paramref name="pos0"/> streams.</summary>
    public bool Streams(int n, int pos0) =>
        n >= 2 && (MinTokensOverride > 0 ? n >= MinTokensOverride
            : Force || StreamSeconds(n, pos0) * Margin < CpuSeconds(n, pos0));

    /// <summary>Seconds of one CPU layer for the batch under this model's decision.</summary>
    public double LayerSeconds(int n, int pos0) =>
        Streams(n, pos0) ? StreamSeconds(n, pos0) : CpuSeconds(n, pos0);

    /// <summary>Smallest batch that streams at <paramref name="pos0"/>, up to <paramref name="maxBatch"/> (0 = none).</summary>
    public int MinStreamedTokens(int pos0, int maxBatch)
    {
        for (int n = 2; n <= maxBatch; n++)
        {
            if (Streams(n, pos0))
            {
                return n;
            }
        }
        return 0;
    }

    public override string ToString() =>
        $"upload {UploadBandwidth / 1e9:F1} GB/s, GPU {GpuFlops / 1e12:F1} TFLOP/s, CPU {CpuFlops / 1e9:F0} GFLOP/s + {CpuBandwidth / 1e9:F0} GB/s, " +
        $"{LayerBytes / (1 << 20):F0} MiB/layer, margin {Margin:F1}" + (Calibrated ? "" : " (uncalibrated)");
}
