using DirectLLM.Runtime;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The cost-model calibration: the cache per adapter / driver / CPU / threads key, the CPU measurement, and
/// the SSD measurement cached per volume. The tests swap the process's calibration folder
/// (<see cref="CachePaths.Default"/>), which every engine load without a cache folder reads, so the class runs in the
/// non-parallel <see cref="ProcessStaticsCollection"/>.</summary>
[Collection(ProcessStaticsCollection.Name)]
public class CalibrationTests(ITestOutputHelper output)
{
    [Fact]
    public void CalibrationIsCachedPerKey()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-calib-" + Guid.NewGuid().ToString("N"));
        CachePaths old = CachePaths.Default;
        CachePaths.Default = CachePaths.Default with { Calibration = dir };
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
            CachePaths.Default = old;
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void SlowRatesRoundTripAsMeasured()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-calib-" + Guid.NewGuid().ToString("N"));
        CachePaths old = CachePaths.Default;
        CachePaths.Default = CachePaths.Default with { Calibration = dir };
        try
        {
            // WARP-like rates (3 GB/s matvec, 10 GFLOP/s) and a slower iGPU's: stored and loaded as they are, not
            // replaced by the RX 6800 defaults; a field that could not be measured is named.
            CostModel slow = Measured with
            {
                Key = HardwareCalibration.KeyFor(null, 3),
                MeasuredUtc = DateTime.UtcNow,
                VramBandwidth = 1e9,
                UploadBandwidth = 0.05e9,
                CopyBandwidth = 0.05e9,
                GpuGemmFlops = 10e9,
                SyncSeconds = 0.2,
                DispatchSeconds = 5e-3,
                Unmeasured = "SubmitSeconds",
                SubmitSeconds = 0,
            };
            HardwareCalibration.Save(slow);
            CostModel? loaded = HardwareCalibration.TryLoad(null, 3);
            Assert.Equal(slow, loaded);
            Assert.Contains("defaults for SubmitSeconds", loaded!.ToString());
            // Only non-positive rates make a cache unusable.
            HardwareCalibration.Save(slow with { UploadBandwidth = 0 });
            Assert.Null(HardwareCalibration.TryLoad(null, 3));
        }
        finally
        {
            CachePaths.Default = old;
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void KeyHoldsEngineAndSchema()
    {
        string key = HardwareCalibration.KeyFor(null, 3);
        Assert.StartsWith("no-gpu | engine ", key);
        Assert.EndsWith(" | " + HardwareCalibration.CpuKeyFor(3), key);
        Assert.Contains(HardwareCalibration.Schema, key);
        Assert.Contains(DirectLLM.BuildInfo.Version, key);
        Assert.False(string.IsNullOrEmpty(DirectLLM.Gpu.DirectMLInfo.Version));
    }

    [Fact]
    public void CpuCalibrationMeasuresSomething()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-calib-" + Guid.NewGuid().ToString("N"));
        CachePaths old = CachePaths.Default;
        CachePaths.Default = CachePaths.Default with { Calibration = dir };
        try
        {
            CostModel m = HardwareCalibration.Measure(null, 2);
            Assert.True(m.Calibrated);
            Assert.InRange(m.CpuBandwidth, 1e9, 1e12);
            Assert.Equal(m, HardwareCalibration.TryLoad(null, 2));
        }
        finally
        {
            CachePaths.Default = old;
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
        CachePaths old = CachePaths.Default;
        CachePaths.Default = CachePaths.Default with { Calibration = dir };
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
            CachePaths.Default = old;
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
        CachePaths old = CachePaths.Default;
        CachePaths.Default = CachePaths.Default with { Calibration = dir };
        string file = PatternFile(4096);
        try
        {
            static string Cpu(int threads) => HardwareCalibration.CpuKeyFor(threads);
            static DateTime At(int month) => new(2026, month, 1, 0, 0, 0, DateTimeKind.Utc);
            // What `dllm calibrate` writes on a machine with a GPU (older caches kept the SSD rates in it).
            CostModel gpu = Measured with
            {
                Key = $"Some GPU [1002:73bf] driver 1, DirectML 1.15.4.0 | {Cpu(3)}",
                MeasuredUtc = At(6),
                SsdRandomBandwidth = 0.56e9,
                SsdVolume = CostModel.VolumeRoot(file),
            };
            HardwareCalibration.Save(gpu);
            HardwareCalibration.Save(Measured with { Key = $"Older GPU [1] driver 0, DirectML 1.15.4.0 | {Cpu(3)}", MeasuredUtc = At(1) });
            HardwareCalibration.Save(Measured with { Key = $"Newer GPU [2] driver 2, DirectML 1.15.4.0 | {Cpu(4)}", MeasuredUtc = At(9) });
            HardwareCalibration.Save(Measured with
            {
                Key = $"Newer GPU [2] driver 2, DirectML 1.15.4.0 | {Cpu(3).Replace(HardwareCalibration.CpuName(), "Another CPU")}",
                MeasuredUtc = At(9),
            });
            // Another engine version's calibration of this CPU is not taken, however recent.
            HardwareCalibration.Save(Measured with
            {
                Key = $"Newer GPU [2] driver 2, DirectML 1.15.4.0 | engine 0.0.1-old, {HardwareCalibration.Schema} | " +
                      $"{HardwareCalibration.CpuName()} | 3 threads",
                MeasuredUtc = At(10),
            });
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
            CachePaths.Default = old;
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

    [Fact]
    public unsafe void FillRandomIsDeterministicMaskedAndFillsTheTail()
    {
        const int n = (1 << 20) * 2 + 13; // two whole blocks and a tail that is not a multiple of 8
        byte[] a = new byte[n], b = new byte[n], c = new byte[n];
        fixed (byte* pa = a)
        fixed (byte* pb = b)
        fixed (byte* pc = c)
        {
            HardwareCalibration.FillRandom(pa, n, 7);
            HardwareCalibration.FillRandom(pb, n, 7);
            HardwareCalibration.FillRandom(pc, n, 8, 0x3FFF_3FFF_3FFF_3FFFUL);
        }
        Assert.Equal(a, b);
        Assert.NotEqual(a, c);
        Assert.Contains(a[^5..], x => x != 0);
        // Every byte value appears, about equally often.
        int[] counts = new int[256];
        foreach (byte x in a)
        {
            counts[x]++;
        }
        Assert.InRange(counts.Min(), n / 256 * 0.9, n / 256);
        // The mask clears the sign and top exponent bits of every 16-bit word (finite fp16 values).
        for (int i = 1; i < n - 13; i += 2)
        {
            Assert.Equal(0, c[i] & 0xC0);
        }
        // The two blocks differ (each block has its own stream).
        Assert.NotEqual(a.AsSpan(0, 1 << 20).ToArray(), a.AsSpan(1 << 20, 1 << 20).ToArray());
    }
}
