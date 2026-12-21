using DirectLLM.Cli.Commands;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Tests;

/// <summary>Calibration on first use: measured once per configuration, then read from the cache.</summary>
[Collection(ProcessStaticsCollection.Name)] // swaps the calibration folder (CachePaths.Default)
public class AutoCalibrationTests
{
    [Fact]
    public void MeasuresOnceThenUsesTheCache()
    {
        CachePaths saved = CachePaths.Default;
        string dir = Path.Combine(Path.GetTempPath(), "dllm-autocal-" + Guid.NewGuid().ToString("N"));
        CachePaths.Default = CachePaths.Default with { Calibration = dir };
        try
        {
            var options = new EngineOptions { Device = ComputeDevice.Cpu, Threads = 3 };
            int measured = 0;
            var log = new List<string>();
            CostModel Fake(Gpu.GpuDevice? device, int threads, string? path)
            {
                measured++;
                Assert.Null(device);
                Assert.Equal(3, threads);
                Assert.Equal("model.gguf", path);
                CostModel m = CostModel.Default with
                {
                    Calibrated = true,
                    Key = HardwareCalibration.KeyFor(device, threads),
                    MeasuredUtc = DateTime.UtcNow,
                };
                HardwareCalibration.Save(m);
                return m;
            }
            Assert.True(AutoCalibration.Ensure(options, "model.gguf", log.Add, Fake));
            Assert.Contains(log, l => l.StartsWith("Calibrating", StringComparison.Ordinal));
            Assert.False(AutoCalibration.Ensure(options, "model.gguf", log.Add, Fake));
            Assert.Equal(1, measured);
            // Another thread count is another configuration.
            Assert.True(AutoCalibration.Ensure(options with { Threads = 5 }, "model.gguf", log.Add,
                (d, t, p) => { measured++; return CostModel.Default; }));
            Assert.Equal(2, measured);
            // A failed measurement is a warning, not an error.
            Assert.True(AutoCalibration.Ensure(options with { Threads = 6 }, null, log.Add,
                (d, t, p) => throw new InvalidOperationException("no timer")));
            Assert.Contains(log, l => l.Contains("calibration failed (no timer)"));
        }
        finally
        {
            CachePaths.Default = saved;
            try
            {
                Directory.Delete(dir, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    [Fact]
    public void AChosenCacheFolderHoldsTheCostModelThePlannerReads()
    {
        CachePaths saved = CachePaths.Default;
        string root = Path.Combine(Path.GetTempPath(), "dllm-autocal-" + Guid.NewGuid().ToString("N"));
        CachePaths.Default = CachePaths.Default with { Calibration = Path.Combine(root, "process") };
        try
        {
            var options = new EngineOptions
            {
                Device = ComputeDevice.Cpu,
                Threads = 2,
                CacheDirectory = Path.Combine(root, "chosen"),
            };
            Assert.True(AutoCalibration.Ensure(options, null, _ => { }));
            Assert.True(HardwareCalibration.LoadOrDefault(null, 2, options.CalibrationDirectory).Calibrated);
            Assert.Null(HardwareCalibration.TryLoad(null, 2)); // not the process's folder
            Assert.False(AutoCalibration.Ensure(options, null, _ => { }));
        }
        finally
        {
            CachePaths.Default = saved;
            try
            {
                Directory.Delete(root, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }
}
