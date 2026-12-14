namespace DirectLLM.Runtime;

/// <summary>How much an <see cref="EngineEvent"/> matters.</summary>
internal enum EngineLogLevel
{
    Info,
    Warning,
    Error,
}

/// <summary>One line of the engine's log, typed: the level, the part of the engine that wrote it ("engine",
/// "memory", "vision", ...) and the text. The engine writes lines as <c>"[warning: |error: ][source: ]message"</c>
/// (<see cref="EngineOptions.Log"/> receives them as they are); <see cref="EngineOptions.Events"/> receives them
/// parsed into this form.</summary>
internal readonly record struct EngineEvent(EngineLogLevel Level, string Source, string Message)
{
    /// <summary>The source of a line that names none.</summary>
    public const string DefaultSource = "engine";

    /// <summary>Splits a log line into level, source and message. A leading <c>warning: </c> or <c>error: </c> sets
    /// the level (otherwise <see cref="EngineLogLevel.Info"/>); a following single lowercase word (hyphens allowed)
    /// and colon (<c>memory: </c>, <c>prefix-cache: </c>) is the source.</summary>
    public static EngineEvent Parse(string line)
    {
        ArgumentNullException.ThrowIfNull(line);
        EngineLogLevel level = EngineLogLevel.Info;
        string rest = line;
        if (rest.StartsWith("warning: ", StringComparison.Ordinal))
        {
            level = EngineLogLevel.Warning;
            rest = rest["warning: ".Length..];
        }
        else if (rest.StartsWith("error: ", StringComparison.Ordinal))
        {
            level = EngineLogLevel.Error;
            rest = rest["error: ".Length..];
        }
        int colon = rest.IndexOf(": ", StringComparison.Ordinal);
        if (colon > 0 && IsSourceWord(rest.AsSpan(0, colon)))
        {
            return new EngineEvent(level, rest[..colon], rest[(colon + 2)..]);
        }
        return new EngineEvent(level, DefaultSource, rest);
    }

    private static bool IsSourceWord(ReadOnlySpan<char> word)
    {
        foreach (char c in word)
        {
            if (c is not (>= 'a' and <= 'z' or '-'))
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>The line in the engine's string form (the inverse of <see cref="Parse"/>).</summary>
    public override string ToString()
    {
        string level = Level switch
        {
            EngineLogLevel.Warning => "warning: ",
            EngineLogLevel.Error => "error: ",
            _ => "",
        };
        return Source == DefaultSource ? level + Message : $"{level}{Source}: {Message}";
    }
}
