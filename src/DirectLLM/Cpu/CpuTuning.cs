namespace DirectLLM.Cpu;

/// <summary>Per-backend switches of the CPU kernels (one instance per <see cref="CpuBackend"/>). The fast paths'
/// reference paths are switched where tests compare them bit for bit (<see cref="CpuAttention.Run"/>'s
/// groupedDecode, <see cref="CpuExpertCompute.UseDecodePath"/>). ISA gates (<see cref="VecDot.UseAvx2"/>) stay
/// process-wide.</summary>
internal sealed record CpuTuning
{
    public static CpuTuning Default { get; } = new();

    /// <summary>Idle threads prefetch the weights of the next decode step (<see cref="CpuBackend.PrefetchNext"/>,
    /// <see cref="ExpertWarmer"/>; debug key cpu-warm).</summary>
    public bool IdlePrefetch { get; init; } = true;

    /// <summary>Bind the workers to physical cores and the caller to core 0 for a forward pass (<see cref="CpuThreadPool"/>;
    /// debug key cpu-pin). CPU-only models: a GPU build's pool stays with the scheduler, where Qwen3-30B-A3B under
    /// hog-vram=8G and 12G prefilled 3-8% slower pinned and decoded at the same speed.</summary>
    public bool PinCores { get; init; } = true;
}
