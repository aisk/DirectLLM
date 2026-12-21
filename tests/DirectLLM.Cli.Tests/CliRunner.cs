using System.CommandLine;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Tests;

/// <summary>Runs a <c>dllm</c> command line in the test process, as <see cref="Program.Main"/> would, with stdout and
/// stderr captured. The commands write to <see cref="Console"/>, so the callers are in the
/// <see cref="ProcessStaticsCollection"/>.</summary>
internal static class CliRunner
{
    public sealed record Result(int Exit, string Out, string Err)
    {
        public string[] OutLines => Out.Split('\n', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);

        public override string ToString() => $"exit {Exit}\n--- stdout\n{Out}\n--- stderr\n{Err}";
    }

    private static readonly SemaphoreSlim Lock = new(1, 1);

    public static async Task<Result> RunAsync(params string[] args)
    {
        await Lock.WaitAsync();
        TextWriter savedOut = Console.Out, savedErr = Console.Error;
        var output = new StringWriter();
        var error = new StringWriter();
        try
        {
            Console.SetOut(output);
            Console.SetError(error);
            ParseResult parsed = Program.BuildRoot().Parse(args);
            int exit = await parsed.InvokeAsync(new InvocationConfiguration
            {
                Output = output,
                Error = error,
                ProcessTerminationTimeout = null,
            });
            return new Result(exit, output.ToString().Replace("\r\n", "\n"), error.ToString().Replace("\r\n", "\n"));
        }
        finally
        {
            Console.SetOut(savedOut);
            Console.SetError(savedErr);
            Lock.Release();
        }
    }

    /// <summary>A temporary folder, deleted on dispose.</summary>
    public sealed class TempFolder : IDisposable
    {
        public string Path { get; } = Directory.CreateTempSubdirectory("dllm-cli-test-").FullName;

        public void Dispose()
        {
            try
            {
                Directory.Delete(Path, recursive: true);
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        }
    }

    /// <summary>Points the process's calibration folder (<see cref="CachePaths.Default"/>) at a temporary folder holding
    /// a calibrated (default) CPU cost model for <paramref name="threads"/> threads, so a command's first-use calibration finds it and
    /// measures nothing; restores the folder on dispose.</summary>
    public sealed class CalibratedCpu : IDisposable
    {
        private readonly CachePaths _saved = CachePaths.Default;
        private readonly TempFolder _folder = new();

        public CalibratedCpu(int threads)
        {
            CachePaths.Default = CachePaths.Default with { Calibration = _folder.Path };
            HardwareCalibration.Save(CostModel.Default with
            {
                Calibrated = true,
                Key = HardwareCalibration.KeyFor(null, threads),
                MeasuredUtc = DateTime.UtcNow,
            });
        }

        public void Dispose()
        {
            CachePaths.Default = _saved;
            _folder.Dispose();
        }
    }
}
