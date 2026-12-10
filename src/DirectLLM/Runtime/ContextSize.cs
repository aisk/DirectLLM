using System.Globalization;

namespace DirectLLM.Runtime;

/// <summary>The context a load asks for: <see cref="Auto"/> (the planner picks), <see cref="Max"/> (the model's
/// trained length) or a token count (a requirement the plan must hold). An <c>int</c> converts to a token count.</summary>
public readonly record struct ContextSize
{
    private readonly int _tokens; // 0 = auto, -1 = max, > 0 = tokens

    private ContextSize(int tokens) => _tokens = tokens;

    /// <summary>The largest context, from <see cref="AutoFloor"/> up to the model's trained length and at most
    /// <see cref="AutoCeiling"/>, whose plan keeps the GPU layers, the output head, the expert mode and DirectML
    /// attention of the plan at <see cref="AutoFloor"/> and whose estimated decode speed with the context half full
    /// (attention reads every cached key) stays within <see cref="AutoTolerance"/> of it
    /// (docs/reviews/options-review.md section 7, docs/research/long-context.md).</summary>
    public static ContextSize Auto => default;

    /// <summary>The model's trained context length.</summary>
    public static ContextSize Max => new(-1);

    /// <summary>Exactly <paramref name="tokens"/> tokens (clamped to the model's trained length, with a warning).</summary>
    public static ContextSize Tokens(int tokens) =>
        tokens > 0 ? new(tokens) : throw new ArgumentOutOfRangeException(nameof(tokens), tokens, "a context needs at least 1 token");

    public static implicit operator ContextSize(int tokens) => Tokens(tokens);

    /// <summary>Smallest context <see cref="Auto"/> picks (unless the model is trained for less).</summary>
    public const int AutoFloor = 4096;

    /// <summary>Largest context <see cref="Auto"/> picks; <see cref="Max"/> or a token count go beyond it.</summary>
    public const int AutoCeiling = 32768;

    /// <summary>Share of the estimated decode speed at <see cref="AutoFloor"/> a larger automatic context may cost.</summary>
    public const double AutoTolerance = 0.10;

    public bool IsAuto => _tokens == 0;

    public bool IsMax => _tokens < 0;

    /// <summary>The token count, or null for <see cref="Auto"/> and <see cref="Max"/>.</summary>
    public int? Value => _tokens > 0 ? _tokens : null;

    /// <summary>"auto", "max", a token count, or a count with a K suffix (32K = 32768).</summary>
    public static ContextSize Parse(string s)
    {
        string v = s.Trim().ToLowerInvariant();
        if (v == "auto")
        {
            return Auto;
        }
        if (v == "max")
        {
            return Max;
        }
        int scale = v.EndsWith('k') ? 1024 : 1;
        if (scale > 1)
        {
            v = v[..^1];
        }
        return int.TryParse(v, NumberStyles.None, CultureInfo.InvariantCulture, out int n) && n > 0 && n <= int.MaxValue / scale
            ? Tokens(n * scale)
            : throw new ArgumentException($"expected auto, max or a token count (e.g. 8192 or 32K), got '{s}'");
    }

    public override string ToString() => IsAuto ? "auto" : IsMax ? "max" : _tokens.ToString(CultureInfo.InvariantCulture);
}
