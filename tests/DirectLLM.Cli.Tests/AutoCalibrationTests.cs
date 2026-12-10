using DirectLLM.Cli.Commands;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Tests;

/// <summary>Calibration on first use: measured once per configuration, then read from the cache.</summary>
public class AutoCalibrationTests
{
    [Fact]
    public void MeasuresOnceThenUsesTheCache()
    {
        string? saved = HardwareCalibration.Directory;
        string dir = Path.Combine(Path.GetTempPath(), "dllm-autocal-" + Guid.NewGuid().ToString("N"));
        HardwareCalibration.Directory = dir;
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
            HardwareCalibration.Directory = saved;
            try
            {
                Directory.Delete(dir, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    [Theory]
    [InlineData("AMD Radeon RX 6800", 60)]
    [InlineData("AMD Radeon RX 6800 XT", 72)]
    [InlineData("AMD Radeon RX 7900 XTX", 96)]
    [InlineData("NVIDIA GeForce RTX 4070 Ti SUPER", 66)]
    [InlineData("NVIDIA GeForce RTX 4070", 46)]
    [InlineData("NVIDIA GeForce RTX 3060 Ti", 38)]
    [InlineData("Intel(R) Arc(TM) A770 Graphics", 32)]
    [InlineData("Intel Arc A770 Graphics", 32)]
    [InlineData("Some Future GPU", 60)]
    [InlineData("", 60)]
    public void ComputeUnitsComeFromTheAdapterName(string adapter, int units) =>
        Assert.Equal(units, Gpu.GpuKernels.ComputeUnitsOf(adapter));
}
