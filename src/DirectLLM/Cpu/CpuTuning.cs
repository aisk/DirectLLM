namespace DirectLLM.Cpu;

/// <summary>Per-backend switches of the CPU kernels (one instance per <see cref="CpuBackend"/>, defaulted from
/// <see cref="EnvKnobs"/>). Each fast path has a reference path that tests compare it with bit for bit. ISA gates
/// (<see cref="VecDot.UseAvx2"/>) stay process-wide.</summary>
public sealed record CpuTuning
{
    public static CpuTuning Default { get; } = new();

    /// <summary>One-token attention handles the query heads of a KV head together (head_dim 128): each K and V row
    /// is converted from fp16 once per group of heads instead of once per head. The arithmetic per head is the same
    /// as the per-head path (false: per head).</summary>
    public bool GroupedDecode { get; init; } = true;

    /// <summary>One-token steps merge into single parallel regions: q, k and v (<see cref="CpuMatMul.ComputeOne"/>),
    /// and gate, up, SiLU and the down activations (<see cref="CpuMatMul.GateUpSilu"/>). False: one region per
    /// weight.</summary>
    public bool FusedDecode { get; init; } = true;

    /// <summary>One-token expert calls take the single-region decode path of <see cref="CpuExpertCompute"/> (false:
    /// the batched path).</summary>
    public bool ExpertDecodePath { get; init; } = true;

    /// <summary>Idle threads prefetch the weights of the next decode step (<see cref="CpuBackend.PrefetchNext"/>,
    /// <see cref="ExpertWarmer"/>; DLLM_CPU_PREFETCH=0 turns it off).</summary>
    public bool IdlePrefetch { get; init; } = EnvKnobs.CpuPrefetch;
}
