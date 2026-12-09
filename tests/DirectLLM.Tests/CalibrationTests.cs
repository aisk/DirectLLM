using DirectLLM.Runtime;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The cost-model calibration: the cache per adapter / driver / CPU / threads key, the CPU measurement, and
/// the SSD measurement cached per volume. The tests swap HardwareCalibration.Directory, which every engine load reads,
/// so the class runs in the non-parallel <see cref="ProcessStaticsCollection"/>.</summary>
[Collection(ProcessStaticsCollection.Name)]
public class CalibrationTests(ITestOutputHelper output)
{
    [Fact]
    public void CalibrationIsCachedPerKey()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-calib-" + Guid.NewGuid().ToString("N"));
        string? old = HardwareCalibration.Directory;
        HardwareCalibration.Directory = dir;
        try
        {
            Assert.Null(HardwareCalibration.TryLoad(null, 3));
            Assert.Same(CostModel.Default, HardwareCalibration.LoadOrDefault(null, 3));
            CostModel m = Measured with { Key = HardwareCalibration.KeyFor(null, 3), MeasuredUtc = DateTime.UtcNow };
            HardwareCalibration.Save(m);
            Assert.Equal(m, HardwareCalibration.TryLoad(null, 3));
            Assert.Null(HardwareCalibration.TryLoad(null, 4)); // another thread count is another key
            // A corrupt file falls back to the defaults.
            foreach (string f in Directory.GetFiles(dir))
            {
                File.WriteAllText(f, "{ not json");
            }
            Assert.Same(CostModel.Default, HardwareCalibration.LoadOrDefault(null, 3));
        }
        finally
        {
            HardwareCalibration.Directory = old;
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void CpuCalibrationMeasuresSomething()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-calib-" + Guid.NewGuid().ToString("N"));
        string? old = HardwareCalibration.Directory;
        HardwareCalibration.Directory = dir;
        try
        {
            CostModel m = HardwareCalibration.Measure(null, 2);
            Assert.True(m.Calibrated);
            Assert.InRange(m.CpuBandwidth, 1e9, 1e12);
            Assert.Equal(m, HardwareCalibration.TryLoad(null, 2));
        }
        finally
        {
            HardwareCalibration.Directory = old;
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void MeasureSsdWorksOnSmallFiles()
    {
        foreach (long length in new long[] { 1, 5000, 100_000, (3 << 20) - 1, 5 << 20 })
        {
            string path = PatternFile(length);
            try
            {
                (double seq, double rnd, bool unbuffered) = HardwareCalibration.MeasureSsd(path);
                output.WriteLine($"{length} bytes: seq {seq / 1e6:F0} MB/s, random {rnd / 1e6:F0} MB/s, unbuffered {unbuffered}");
                Assert.True(double.IsFinite(seq) && seq > 0, $"{length}: seq {seq}");
                Assert.True(double.IsFinite(rnd) && rnd > 0, $"{length}: random {rnd}");
            }
            finally
            {
                File.Delete(path);
            }
        }
        string empty = Path.Combine(Path.GetTempPath(), $"dllm-empty-{Guid.NewGuid():N}.bin");
        File.WriteAllBytes(empty, []);
        try
        {
            Assert.True(double.IsNaN(HardwareCalibration.MeasureSsd(empty).Sequential));
        }
        finally
        {
            File.Delete(empty);
        }
    }

    [Fact]
    public void SsdCalibrationIsCachedPerVolumeForEveryConfiguration()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"dllm-cal-{Guid.NewGuid():N}");
        string? old = HardwareCalibration.Directory;
        HardwareCalibration.Directory = dir;
        string file = PatternFile(4096);
        try
        {
            string volume = CostModel.VolumeOf(file);
            string root = CostModel.VolumeRoot(file);
            output.WriteLine($"{file}: volume {volume}, root {root}");
            Assert.StartsWith(@"\\?\VOLUME{", volume);
            Assert.Equal(Path.GetPathRoot(Path.GetFullPath(file))!.ToUpperInvariant(), root);
            Assert.False(HardwareCalibration.WithSsdOf(CostModel.Default, file).SsdCalibrated);
            HardwareCalibration.SaveSsd(new SsdCalibration(volume, root, 3e9, 2.5e9, true, DateTime.UtcNow));
            CostModel m = HardwareCalibration.WithSsdOf(CostModel.Default, file);
            Assert.True(m.SsdCalibrated);
            Assert.Equal(2.5e9, m.SsdRandomBandwidth);
            Assert.Contains(root.TrimEnd('\\'), m.ToString());
            // The CPU-only probe (another calibration key) sees the same SSD numbers.
            Assert.Equal(2.5e9, HardwareInfo.Probe(null, 3, file).Cost.SsdRandomBandwidth);
            // Older caches stored the drive root: still recognized.
            CostModel legacy = CostModel.Default with { SsdRandomBandwidth = 1e8, SsdVolume = root };
            Assert.Equal(1e8, legacy.ForFile(file).SsdRandomBandwidth);
        }
        finally
        {
            HardwareCalibration.Directory = old;
            File.Delete(file);
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    [Fact]
    public void CpuOnlyProbeUsesThisCpusGpuCalibration()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"dllm-cal-{Guid.NewGuid():N}");
        string? old = HardwareCalibration.Directory;
        HardwareCalibration.Directory = dir;
        string file = PatternFile(4096);
        try
        {
            string cpu = HardwareCalibration.CpuName();
            static DateTime At(int month) => new(2026, month, 1, 0, 0, 0, DateTimeKind.Utc);
            // What `dllm calibrate` writes on a machine with a GPU (older caches kept the SSD rates in it).
            CostModel gpu = Measured with
            {
                Key = $"Some GPU [1002:73bf] driver 1 | {cpu} | 3 threads",
                MeasuredUtc = At(6),
                SsdRandomBandwidth = 0.56e9,
                SsdVolume = CostModel.VolumeRoot(file),
            };
            HardwareCalibration.Save(gpu);
            HardwareCalibration.Save(Measured with { Key = $"Older GPU [1] driver 0 | {cpu} | 3 threads", MeasuredUtc = At(1) });
            HardwareCalibration.Save(Measured with { Key = $"Newer GPU [2] driver 2 | {cpu} | 4 threads", MeasuredUtc = At(9) });
            HardwareCalibration.Save(Measured with { Key = "Newer GPU [2] driver 2 | Another CPU | 3 threads", MeasuredUtc = At(9) });
            // An older no-GPU calibration does not shadow the newer one of the same CPU.
            HardwareCalibration.Save(Measured with { Key = HardwareCalibration.KeyFor(null, 3), MeasuredUtc = At(2) });

            Assert.Equal(gpu, HardwareCalibration.TryLoad(null, 3));
            CostModel probed = HardwareInfo.Probe(null, 3, file).Cost;
            Assert.True(probed.Calibrated);
            Assert.True(probed.SsdCalibrated);
            Assert.Equal(0.56e9, probed.SsdRandomBandwidth);
            Assert.Null(HardwareCalibration.TryLoad(null, 5)); // another thread count still needs its own run

            CostModel noGpu = Measured with { Key = HardwareCalibration.KeyFor(null, 3), MeasuredUtc = At(12) };
            HardwareCalibration.Save(noGpu);
            Assert.Equal(noGpu, HardwareCalibration.TryLoad(null, 3)); // the most recent one wins
        }
        finally
        {
            HardwareCalibration.Directory = old;
            File.Delete(file);
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
    }

    [Fact]
    public void SsdCalibrationAppliesToItsVolumeOnly()
    {
        CostModel m = CostModel.Default with { SsdRandomBandwidth = 123e6, SsdVolume = "D:\\" };
        Assert.Equal(123e6, m.ForFile(@"d:\downloads\x.gguf").SsdRandomBandwidth);
        Assert.Equal(CostModel.Default.SsdRandomBandwidth, m.ForFile(@"c:\models\x.gguf").SsdRandomBandwidth);
    }
}
