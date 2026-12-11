namespace DirectLLM.Runtime;

/// <summary>The engine replaced its model (device-loss recovery or a layer rebuild) and every build failed, the CPU
/// fallback included, so it has no model. Every call that needs one throws this until
/// <see cref="Engine.RecoverDevice"/> builds one again; dispose the engine otherwise. The first build's error is the
/// inner exception.</summary>
public sealed class EngineFaultedException(string message, Exception? inner = null)
    : InvalidOperationException(message, inner);
