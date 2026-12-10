namespace DirectLLM.TestSupport;

/// <summary>Test classes that flip a process-wide static (<c>HardwareCalibration.Directory</c>; the CPU and
/// attention switches are per engine, <c>CpuTuning</c> and <c>AttentionTuning</c>):
/// every engine in the process reads them, so these classes run alone, after the parallel collections.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class ProcessStaticsCollection
{
    public const string Name = "process statics";
}
