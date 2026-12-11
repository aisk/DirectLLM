namespace DirectLLM.TestSupport;

/// <summary>Test classes that flip process-wide state (<c>HardwareCalibration.Directory</c>, an environment variable
/// such as <c>DLLM_DEBUG</c>; the CPU and attention switches are per engine, <c>CpuTuning</c> and
/// <c>AttentionTuning</c>): every engine or parse in the process reads them, so these classes run alone, after the
/// parallel collections. Linked into the CLI tests too.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class ProcessStaticsCollection
{
    public const string Name = "process statics";
}
