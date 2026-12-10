namespace DirectLLM.Runtime;

/// <summary>What a model load is doing.</summary>
public enum LoadStage
{
    /// <summary>Reading the header, the tokenizer and planning the placement.</summary>
    Planning,

    /// <summary>Building the layers (reading their weights, uploading GPU layers).</summary>
    Layers,

    /// <summary>Waiting for the GPU uploads to finish.</summary>
    Uploading,

    /// <summary>Loading the vision encoder (an mmproj).</summary>
    Vision,

    Done,
}

/// <summary>A model load's progress (<see cref="EngineOptions.LoadProgress"/>): <see cref="Fraction"/> runs from 0
/// to 1 and never goes back, even when a GPU build is retried or falls back to the CPU.</summary>
public sealed record LoadProgress(LoadStage Stage, double Fraction, string Text);

/// <summary>Reports <see cref="LoadProgress"/> to an <see cref="IProgress{T}"/> with the fraction held monotonic.
/// Thread-safe; a null target reports nothing.</summary>
internal sealed class LoadReporter(IProgress<LoadProgress>? target)
{
    private readonly Lock _lock = new();
    private double _last;

    /// <summary>The fraction of the whole load the layers span (after planning, before the upload wait).</summary>
    public const double LayersStart = 0.05, LayersEnd = 0.9;

    public void Report(LoadStage stage, double fraction, string text)
    {
        if (target is null)
        {
            return;
        }
        LoadProgress p;
        lock (_lock)
        {
            _last = Math.Max(_last, Math.Clamp(fraction, 0, 1));
            p = new LoadProgress(stage, _last, text);
        }
        target.Report(p);
    }

    /// <summary>Layer <paramref name="done"/> of <paramref name="total"/> is built.</summary>
    public void Layer(int done, int total) =>
        Report(LoadStage.Layers, LayersStart + (LayersEnd - LayersStart) * done / Math.Max(1, total), $"Layer {done} of {total}");
}
