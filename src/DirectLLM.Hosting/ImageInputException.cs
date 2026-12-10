namespace DirectLLM.Hosting;

/// <summary>A chat turn with images for a model that cannot take them now. <see cref="NeedsMmproj"/>: the model can
/// see images but its vision file (an mmproj GGUF) was not found next to it or given; otherwise the model takes no
/// image input at all.</summary>
public sealed class ImageInputException(string message, string? modelPath, bool needsMmproj) : NotSupportedException(message)
{
    public string? ModelPath { get; } = modelPath;
    public bool NeedsMmproj { get; } = needsMmproj;
}
