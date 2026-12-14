namespace DirectLLM.Storage;

/// <summary>Where the host copy of the routed experts comes from.</summary>
internal enum ExpertSource
{
    /// <summary>The planner decides (arena when the experts do not fit comfortably in free RAM or a RAM budget is
    /// set, else the mmap).</summary>
    Auto,

    /// <summary>The memory-mapped GGUF: the OS page cache is the RAM tier (implicit, unbounded), the file the SSD
    /// tier.</summary>
    Mmap,

    /// <summary>The host expert arena: fixed RAM budget, filled by unbuffered reads of the file.</summary>
    Arena,
}
