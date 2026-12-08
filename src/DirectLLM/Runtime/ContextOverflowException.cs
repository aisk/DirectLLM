namespace DirectLLM.Runtime;

/// <summary>A prompt or generation does not fit in the context (KV cache) size.</summary>
public sealed class ContextOverflowException(string message) : InvalidOperationException(message);
