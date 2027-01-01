namespace DirectLLM.Runtime.PrefixCache;

/// <summary>What a restore read from disk.</summary>
internal sealed class DiskReadResult
{
    /// <summary>The end of the rows that were read, from 0 on without a gap.</summary>
    public int Rows { get; set; }

    /// <summary>Whether the draft head's rows came with all of them.</summary>
    public bool HasDraft { get; set; }

    /// <summary>The position the rows and states restore to (0: nothing).</summary>
    public int Position { get; set; }

    /// <summary>The recurrent states at <see cref="Position"/> (hybrid models).</summary>
    public float[]?[]? States { get; set; }

    public DiskNode? Anchor { get; set; }

    public long Bytes { get; set; }

    /// <summary>Reading, without the time the rows took to load.</summary>
    public double Seconds { get; set; }

    public bool Deadline { get; set; }

    public string? Problem { get; set; }
}
