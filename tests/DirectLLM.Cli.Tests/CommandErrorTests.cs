using DirectLLM.Cli.Commands;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Tests;

/// <summary>dllm's failures: an expected one is one "error:" line with the flag to change, a bug keeps its stack
/// trace, Ctrl+C exits with 130.</summary>
public class CommandErrorTests
{
    private static (int Code, string Error) Run(Func<int> command)
    {
        var error = new StringWriter();
        int code = CommandSupport.Run(command, error);
        return (code, error.ToString());
    }

    [Fact]
    public void AnExpectedFailureIsOneErrorLine()
    {
        (int code, string error) = Run(() => throw new FileNotFoundException("Could not find file 'missing.gguf'."));
        Assert.Equal(CommandSupport.ErrorExitCode, code);
        Assert.Equal("error: Could not find file 'missing.gguf'." + Environment.NewLine, error);
    }

    [Fact]
    public void ALoadFailureGetsTheCliAdvice()
    {
        (_, string error) = Run(() => throw new VisionUnavailableException(VisionUnavailableReason.NeedsMmproj, "The model needs its vision encoder."));
        Assert.Equal("error: The model needs its vision encoder. Pass the model's mmproj GGUF with --mmproj." + Environment.NewLine, error);
        (_, error) = Run(() => throw new UnsupportedModelException(UnsupportedModelReason.QuantType, "IQ1_S has no GPU kernel.") { Device = ComputeDevice.Gpu });
        Assert.EndsWith("--device cpu runs it on the CPU." + Environment.NewLine, error);
        Assert.Contains("--vram-limit", CommandSupport.ErrorMessage(new ModelOutOfMemoryException(MemoryKind.Video, "Too big.")));
        Assert.Equal("Context full", CommandSupport.ErrorMessage(new ContextOverflowException("Context full")));
    }

    [Fact]
    public void ABugKeepsItsStackTrace()
    {
        (int code, string error) = Run(() => throw new InvalidOperationException("broken"));
        Assert.Equal(CommandSupport.ErrorExitCode, code);
        Assert.StartsWith("Unhandled exception: System.InvalidOperationException: broken", error);
        Assert.Contains(" at ", error);
    }

    [Fact]
    public void ACancelledCommandExitsWith130()
    {
        (int code, string error) = Run(() => throw new OperationCanceledException());
        Assert.Equal(130, code);
        Assert.Empty(error);
    }
}
