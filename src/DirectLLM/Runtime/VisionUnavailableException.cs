namespace DirectLLM.Runtime;

/// <summary>Why an engine takes no images (<see cref="VisionUnavailableException.Reason"/>).</summary>
public enum VisionUnavailableReason
{
    /// <summary>The model takes images, but no vision encoder (an mmproj GGUF) was loaded with it.</summary>
    NeedsMmproj,

    /// <summary>The model is text-only: no vision encoder fits it.</summary>
    TextOnlyModel,

    /// <summary>The vision encoder given does not fit the model or cannot be read.</summary>
    InvalidMmproj,
}

/// <summary>An image was given to, or a vision encoder asked of, an engine that cannot take one. Hosts word the advice
/// (how to load an mmproj) from <see cref="Reason"/>; the message names no command-line flag.</summary>
public sealed class VisionUnavailableException(VisionUnavailableReason reason, string message, Exception? inner = null)
    : NotSupportedException(message, inner)
{
    public VisionUnavailableReason Reason { get; } = reason;

    /// <summary>Loading the model's mmproj would make it take images.</summary>
    public bool NeedsMmproj => Reason == VisionUnavailableReason.NeedsMmproj;
}
