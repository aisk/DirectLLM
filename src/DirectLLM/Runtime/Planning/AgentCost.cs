using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime;

/// <summary>Where a MoE plan's experts are: the mode, the slots of the VRAM cache, and the slots that only the prefill
/// uses. <see cref="ToString"/> is the English text of the plan; the app has its own strings.</summary>
internal readonly record struct ExpertPlacement(ExpertMode Mode, int Slots, int PrefillSlots)
{
    public override string ToString() => Mode switch
    {
        ExpertMode.Resident => "resident",
        ExpertMode.Cache => $"cached ({Slots} slots)",
        _ when PrefillSlots > 0 => $"on CPU (prefill: {PrefillSlots} VRAM slots)",
        _ => "on CPU",
    };
}

/// <summary>What an <c>auto:N</c> plan pays from the first token against the plan of plain auto.
/// <see cref="ToString"/> is the English text; the app has its own strings.</summary>
internal sealed record AgentCost
{
    /// <summary>The layers that moved to the CPU.</summary>
    public int Layers { get; init; }

    /// <summary>The output head moved to the CPU.</summary>
    public bool Head { get; init; }

    /// <summary>The expert placement of both plans, when the mode changed.</summary>
    public (ExpertPlacement Now, ExpertPlacement Auto)? Experts { get; init; }

    /// <summary>The MTP draft head moved to the CPU.</summary>
    public bool Mtp { get; init; }

    /// <summary>The MTP draft head is not loaded (<see cref="PlacementPlan.NoMtp"/>).</summary>
    public bool NoMtp { get; init; }

    /// <summary>Decode estimates, tok/s: this plan with the context empty and full, and plain auto's empty.</summary>
    public double EmptyTokensPerSecond { get; init; }
    public double FullTokensPerSecond { get; init; }
    public double AutoEmptyTokensPerSecond { get; init; }

    /// <summary>What <paramref name="p"/> pays against <paramref name="auto"/>; null when it pays nothing.</summary>
    public static AgentCost? Of(PlacementPlan p, PlacementPlan auto)
    {
        var cost = new AgentCost
        {
            Layers = Math.Max(0, auto.GpuLayers - p.GpuLayers),
            Head = auto.HeadOnGpu && !p.HeadOnGpu,
            Experts = p.ExpertMode != auto.ExpertMode ? (p.Experts, auto.Experts) : null,
            Mtp = auto.MtpOnGpu && !p.MtpOnGpu && !p.NoMtp,
            NoMtp = p.NoMtp && !auto.NoMtp,
            EmptyTokensPerSecond = p.EstimatedEmptyTokensPerSecond,
            FullTokensPerSecond = p.EstimatedFullTokensPerSecond,
            AutoEmptyTokensPerSecond = auto.EstimatedEmptyTokensPerSecond,
        };
        return cost is { Layers: 0, Head: false, Experts: null, Mtp: false, NoMtp: false } ? null : cost;
    }

    /// <summary>"3 layers and the output head on the CPU: est. 27.3 tok/s for a short chat instead of 76.1 (16.8 with the context full)".</summary>
    public override string ToString()
    {
        string?[] moved = [Layers > 0 ? $"{Layers} layer{(Layers == 1 ? "" : "s")}" : null, Head ? "the output head" : null];
        string?[] parts =
        [
            Layers > 0 || Head ? string.Join(" and ", moved.OfType<string>()) + " on the CPU" : null,
            Experts is { } e ? $"experts {e.Now} instead of {e.Auto}" : null,
            Mtp ? "the MTP draft head on the CPU" : null,
            NoMtp ? "no speculative decoding" : null,
        ];
        return string.Create(CultureInfo.InvariantCulture,
            $"{string.Join(", ", parts.OfType<string>())}: est. {EmptyTokensPerSecond:F1} tok/s for a short chat instead of " +
            $"{AutoEmptyTokensPerSecond:F1} ({FullTokensPerSecond:F1} with the context full)");
    }
}
