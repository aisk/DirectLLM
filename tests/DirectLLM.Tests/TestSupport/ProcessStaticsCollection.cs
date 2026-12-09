namespace DirectLLM.TestSupport;

/// <summary>Test classes that flip a process-wide static (<c>CpuQsaAttention.ForceDense</c>,
/// <c>CpuAttention.GroupedDecode</c>, <c>CpuExpertCompute.UseDecodePath</c>, <c>HardwareCalibration.Directory</c>):
/// every engine in the process reads them, so these classes run alone, after the parallel collections.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class ProcessStaticsCollection
{
    public const string Name = "process statics";
}
