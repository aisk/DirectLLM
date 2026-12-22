namespace DirectLLM.Gpu;

/// <summary>Admission of the expert cache's background uploads (Cache-mode decode with CPU misses): a decayed use
/// count per (layer, expert), kept across evictions, and the rule that a missed expert is uploaded only when its count
/// exceeds the count of the slot it would evict (TinyLFU's rule; llama.cpp's <c>moe_cache_lru</c> keeps its
/// lowest-count misses on the CPU the same way). An expert used once stays on the CPU and costs neither a copy nor an
/// eviction; one that keeps being used gains count and enters the cache. A free slot admits everything.
///
/// The count halves every <see cref="HalfLife"/> uses of its layer's clock: a decode or verify row advances it by 1, a
/// prompt token by <see cref="PromptWeight"/> (the prompt's experts predict its decode, at a lower weight; 0: prompts
/// neither count nor age anything). The engine (<see cref="GpuMoeBody"/>) and <c>dllm dev expert-sim</c>
/// (<see cref="ExpertCacheSim"/>, policy <c>+admit</c>) both run this class, so the simulator models the engine.</summary>
internal sealed class ExpertAdmission
{
    /// <summary>Decode tokens in which a use count halves.</summary>
    public const double DefaultHalfLife = 128;

    /// <summary>A prompt token's use against a decode token's.</summary>
    public const double DefaultPromptWeight = 0.25;

    private readonly int _experts;
    private readonly double[] _count;
    private readonly double[] _last;
    private readonly double[] _clock;

    public ExpertAdmission(int layers, int experts, double halfLife = DefaultHalfLife,
        double promptWeight = DefaultPromptWeight)
    {
        if (layers <= 0 || experts <= 0 || !(halfLife > 0) || promptWeight < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(halfLife),
                $"{layers} layers, {experts} experts, half-life {halfLife}, prompt weight {promptWeight}");
        }
        _experts = experts;
        HalfLife = halfLife;
        PromptWeight = promptWeight;
        _count = new double[layers * experts];
        _last = new double[layers * experts];
        _clock = new double[layers];
    }

    public double HalfLife { get; }
    public double PromptWeight { get; }
    public int Layers => _clock.Length;

    /// <summary>A batch of <paramref name="layer"/> used <paramref name="expert"/> (once per batch, whatever its
    /// rows), hit or miss.</summary>
    public void Use(int layer, int expert, SlotUse use)
    {
        double w = Weight(use);
        if (w <= 0)
        {
            return;
        }
        int key = layer * _experts + expert;
        _count[key] = Count(layer, expert) + w;
        _last[key] = _clock[layer];
    }

    /// <summary>A batch of <paramref name="rows"/> rows of <paramref name="layer"/> is over: its clock advances.</summary>
    public void Advance(int layer, int rows, SlotUse use)
    {
        double w = Weight(use);
        if (w > 0)
        {
            _clock[layer] += rows * w;
        }
    }

    /// <summary>The decayed use count of (<paramref name="layer"/>, <paramref name="expert"/>) now.</summary>
    public double Count(int layer, int expert)
    {
        int key = layer * _experts + expert;
        return _count[key] * Math.Pow(2, -(_clock[layer] - _last[key]) / HalfLife);
    }

    /// <summary>Whether a background upload of the uncached (<paramref name="layer"/>, <paramref name="expert"/>)
    /// should start, given the key its slot would evict: <paramref name="victimLayer"/> -1 for a free slot (admitted),
    /// -2 when nothing is evictable (refused).</summary>
    public bool Admits(int layer, int expert, int victimLayer, int victimExpert) => victimLayer switch
    {
        -1 => true,
        < 0 => false,
        _ => Count(layer, expert) > Count(victimLayer, victimExpert),
    };

    private double Weight(SlotUse use) => use switch
    {
        SlotUse.Decode => 1,
        SlotUse.Commit => 0,
        _ => PromptWeight,
    };
}
