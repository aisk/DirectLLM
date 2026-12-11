namespace DirectLLM.Runtime;

/// <summary>Which memory a model did not fit in (<see cref="ModelOutOfMemoryException.Memory"/>).</summary>
public enum MemoryKind
{
    /// <summary>Video memory: the plan's GPU part did not fit, even after the smaller builds a load retries with.</summary>
    Video,

    /// <summary>System memory: a host buffer the plan needs (the expert arena) could not be committed.</summary>
    System,
}

/// <summary>Loading ran out of memory for the plan: a forced placement that does not fit, or a build that still ran
/// out after giving up what it could (see <see cref="ModelBuilder.MaxLoadRetries"/>). A smaller VRAM or RAM limit,
/// context, or fewer GPU layers may fit; hosts word that advice themselves. The allocation's own error is the inner
/// exception.</summary>
public sealed class ModelOutOfMemoryException(MemoryKind memory, string message, Exception? inner = null)
    : OutOfMemoryException(message, inner)
{
    public MemoryKind Memory { get; } = memory;
}
