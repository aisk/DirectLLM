namespace DirectLLM.Runtime;

/// <summary>What about a model the engine cannot run (<see cref="UnsupportedModelException.Reason"/>).</summary>
public enum UnsupportedModelReason
{
    /// <summary>The file is not a GGUF model the engine can read: a bad or truncated header, a missing key or tensor,
    /// a tensor of the wrong shape.</summary>
    File,

    /// <summary><c>general.architecture</c> names a family the engine does not implement
    /// (<see cref="ModelArchitectures.SupportedNames"/> lists those it does).</summary>
    Architecture,

    /// <summary>The tokenizer model or pre-tokenizer is not one the engine implements.</summary>
    Tokenizer,

    /// <summary>A weight's quantization type has no kernel on the device (<see cref="UnsupportedModelException.Device"/>).</summary>
    QuantType,

    /// <summary>A shape, layout or feature of the model that the kernels do not cover (on
    /// <see cref="UnsupportedModelException.Device"/> when only that device lacks it).</summary>
    Feature,

    /// <summary>The CPU lacks an instruction set the engine needs (AVX2, FMA).</summary>
    Cpu,
}

/// <summary>The engine cannot run this model: <see cref="Reason"/> says why, the message names what (the
/// architecture, the tensor and its type, the key). Hosts word their own advice from <see cref="Reason"/> and
/// <see cref="Device"/>; the message names no command-line flag. Thrown by <see cref="Engine.Load"/> and by the checks
/// it runs (the architecture lookup, the GPU kernel check of the weights).</summary>
public sealed class UnsupportedModelException : NotSupportedException
{
    public UnsupportedModelException(UnsupportedModelReason reason, string message, Exception? inner = null)
        : base(message, inner)
    {
        Reason = reason;
    }

    public UnsupportedModelReason Reason { get; }

    /// <summary>The device that cannot run the model when another one may (a weight type or shape without GPU
    /// kernels: the CPU still runs it); null when the reason holds everywhere.</summary>
    public ComputeDevice? Device { get; init; }

    /// <summary>Whether <paramref name="e"/> is what reading or checking a model throws when the model is not one the
    /// engine runs: <see cref="NotSupportedException"/> (this type included), <see cref="InvalidDataException"/> (a
    /// header or tensor that is not what the reader expects) or <see cref="KeyNotFoundException"/> (a missing key or
    /// tensor).</summary>
    internal static bool Describes(Exception e) => e is NotSupportedException or InvalidDataException or KeyNotFoundException;

    /// <summary><paramref name="e"/> (one that <see cref="Describes"/> a model) as this type: itself when it is one,
    /// else <paramref name="reason"/> for a <see cref="NotSupportedException"/> and <see cref="UnsupportedModelReason.File"/>
    /// for a file the reader rejected.</summary>
    internal static UnsupportedModelException From(Exception e, UnsupportedModelReason reason) =>
        e as UnsupportedModelException
        ?? new UnsupportedModelException(e is NotSupportedException ? reason : UnsupportedModelReason.File, e.Message, e);
}
