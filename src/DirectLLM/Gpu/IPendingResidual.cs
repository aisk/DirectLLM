namespace DirectLLM.Gpu;

/// <summary>An update of the residual (<see cref="GpuBackend.Hidden"/>) that a GPU block deferred so that the next
/// block can fuse it into its own work (<see cref="GpuBackend.PendingResidual"/>). Whatever else reads the residual
/// first applies it on its own.</summary>
internal interface IPendingResidual
{
    /// <summary>Records the update on its own into <paramref name="b"/>'s residual.</summary>
    void Apply(GpuBackend b);
}
