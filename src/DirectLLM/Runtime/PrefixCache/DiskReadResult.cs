namespace DirectLLM.Runtime.PrefixCache;

/// <summary>What a restore read from disk.</summary>
internal sealed class DiskReadResult
{
    public required DiskFormat.Assembly Main { get; init; }

    public DiskFormat.Assembly? Draft { get; set; }

    public bool HasDraft { get; set; }

    /// <summary>The position the rows and states restore to (0: nothing).</summary>
    public int Position { get; set; }

    /// <summary>The recurrent states at <see cref="Position"/> (hybrid models).</summary>
    public float[]?[]? States { get; set; }

    public DiskNode? Anchor { get; set; }

    public long Bytes { get; set; }

    public double Seconds { get; set; }

    public bool Deadline { get; set; }

    public string? Problem { get; set; }
}
