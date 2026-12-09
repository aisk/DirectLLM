using System.Diagnostics;
using System.Globalization;
using DirectLLM.Gpu;

namespace GpuSpike;

internal sealed partial class Spike
{
    private const double PeakGBs = 512;       // RX 6800: 256-bit GDDR6 @ 16 Gbps
    private const double PeakTflops = 16.2;   // RX 6800 fp32 boost
    private const ulong ColdWorkingSet = 384UL << 20; // > 128 MiB Infinity Cache

    private readonly GpuDevice _gpu;
    private readonly Report _report;
    private readonly Settings _settings;
    // Spike-only shaders (gemm_q4_k.hlsl) live next to the spike; their includes resolve to the library's
    // embedded shaders.
    private static readonly string ShaderDirectory = Path.Combine(AppContext.BaseDirectory, "Shaders");
    private readonly ShaderCompiler _compiler = new(sourceDirectory: ShaderDirectory);
    private readonly Dictionary<string, ComputeKernel> _kernels = new();
    private double _longestDispatchMs;
    private string _longestDispatch = "";

    public Spike(GpuDevice gpu, Report report, Settings settings)
    {
        _gpu = gpu;
        _report = report;
        _settings = settings;
    }

    public void Run()
    {
        CompileInfo();
        if (_settings.Enabled("hog"))
        {
            Hog();
        }
        if (_settings.Enabled("upload"))
        {
            Upload();
        }
        if (_settings.Enabled("matvec"))
        {
            Matvec();
        }
        if (_settings.Enabled("stream"))
        {
            Stream();
        }
        if (_settings.Enabled("gemm"))
        {
            Gemm();
        }
        if (_settings.Only?.Contains("timing") == true)
        {
            TimingTest();
        }
        _report.Heading("TDR");
        _report.Line($"Longest single dispatch measured: {_longestDispatchMs:F2} ms ({_longestDispatch}).");
        _report.Line($"Shader cache: {_compiler.CacheHits} hits, {_compiler.CacheMisses} misses ({_compiler.CacheDirectory}).");
    }

    private static string F(double value, string format = "F1") => value.ToString(format, CultureInfo.InvariantCulture);

    private void NoteDispatch(string what, double ms)
    {
        if (ms > _longestDispatchMs)
        {
            _longestDispatchMs = ms;
            _longestDispatch = what;
        }
    }

    private ComputeKernel Kernel(string file, params (string Name, object Value)[] defines)
    {
        var map = defines.ToDictionary(d => d.Name, d => Convert.ToString(d.Value, CultureInfo.InvariantCulture)!);
        string key = file + "|" + string.Join(",", map.OrderBy(p => p.Key).Select(p => $"{p.Key}={p.Value}"));
        if (!_kernels.TryGetValue(key, out ComputeKernel? kernel))
        {
            kernel = ComputeKernel.Create(_gpu, _compiler, file, map);
            _kernels[key] = kernel;
        }
        return kernel;
    }

    /// <summary>Submit what is recorded, then read a buffer back (transfers
    /// never submit the open list themselves).</summary>
    private T[] ReadBack<T>(GpuBuffer buffer, int count) where T : unmanaged
    {
        _gpu.Flush();
        return _gpu.Readback<T>(buffer, count);
    }

    /// <summary>Upload host bytes into a new device buffer (16 bytes of
    /// zero padding at the end for kernels that over-read).</summary>
    private GpuBuffer DeviceBuffer(ReadOnlySpan<byte> data, string name, GpuBufferKind kind = GpuBufferKind.Device)
    {
        GpuBuffer buffer = _gpu.CreateBuffer((ulong)data.Length + 16, kind, name);
        _gpu.Upload(buffer, data);
        return buffer;
    }

    private GpuBuffer DeviceBuffer<T>(T[] data, string name, GpuBufferKind kind = GpuBufferKind.Device)
        where T : unmanaged =>
        DeviceBuffer(System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()), name, kind);

    /// <summary>Record <paramref name="record"/> once to size the run, then
    /// enough times for ~<paramref name="targetMs"/> of GPU time in one
    /// submission. Returns GPU milliseconds per call.</summary>
    private double Measure(string label, Action<int> record, double targetMs = 120, int maxIterations = 400)
    {
        using (_gpu.Time(label))
        {
            record(0);
        }
        double first = _gpu.ExecuteAndWait(label)[0].Milliseconds;
        int iterations = (int)Math.Clamp(targetMs / Math.Max(first, 1e-3), 3, maxIterations);
        using (_gpu.Time(label))
        {
            for (int i = 0; i < iterations; i++)
            {
                record(i);
            }
        }
        double perCall = _gpu.ExecuteAndWait(label)[0].Milliseconds / iterations;
        NoteDispatch(label, perCall);
        return perCall;
    }

    // ------------------------------------------------------------ compile

    private void CompileInfo()
    {
        _report.Heading("Shader compiler");
        var uncached = new ShaderCompiler(cacheDirectory: "", sourceDirectory: ShaderDirectory);
        var watch = Stopwatch.StartNew();
        uncached.Compile("matvec_q4_k.hlsl", defines: new Dictionary<string, string> { ["TPR"] = "64" });
        double first = watch.Elapsed.TotalMilliseconds;
        watch.Restart();
        byte[] bytecode = uncached.Compile("gemm_q4_k.hlsl");
        double second = watch.Elapsed.TotalMilliseconds;
        _report.Line($"- dxcompiler {uncached.CompilerVersion}; uncached compile: first {F(first, "F0")} ms " +
                     $"(includes dxcompiler load), gemm_q4_k {F(second, "F0")} ms ({bytecode.Length} bytes DXIL)");
        watch.Restart();
        _compiler.Compile("gemm_q4_k.hlsl");
        _compiler.Compile("gemm_q4_k.hlsl");
        _report.Line($"- disk cache round trip (compile-or-load + load): {F(watch.Elapsed.TotalMilliseconds, "F1")} ms");
    }

    // ---------------------------------------------------------------- hog

    private void Hog()
    {
        _report.Heading("VRAM hog");
        ulong bytes = (ulong)(_settings.HogGiB * (1UL << 30));
        (ulong usage0, ulong budget0, _) = _gpu.VideoMemory();
        using (_gpu.HoldVideoMemory(bytes))
        {
            (ulong usage1, ulong budget1, _) = _gpu.VideoMemory();
            _report.Line($"- before: {usage0 >> 20} / {budget0 >> 20} MiB; holding {bytes >> 20} MiB: " +
                         $"{usage1 >> 20} / {budget1 >> 20} MiB (usage / budget)");
        }
        (ulong usage2, ulong budget2, _) = _gpu.VideoMemory();
        _report.Line($"- released: {usage2 >> 20} / {budget2 >> 20} MiB");
    }

    // ------------------------------------------------------------- upload

    private void Upload()
    {
        _report.Heading("Host -> VRAM upload (PCIe)");
        _report.Line("CPU = memcpy into the mapped staging buffer (write-combined), GPU = CopyBufferRegion " +
                     "staging -> default heap on the compute queue (timestamps), total = wall time of both incl. submit. " +
                     "Best of 3.");
        _report.Line();
        var rows = new List<string[]>();
        foreach (int mib in new[] { 64, 256 })
        {
            ulong size = (ulong)mib << 20;
            var host = new byte[size];
            new Random(1).NextBytes(host);
            using GpuBuffer destination = _gpu.CreateBuffer(size, GpuBufferKind.Device, "upload-dst");
            foreach (GpuBufferKind kind in new[] { GpuBufferKind.HostVisible, GpuBufferKind.Upload })
            {
                using GpuBuffer staging = _gpu.CreateBuffer(size, kind, "upload-staging");
                double bestCpu = double.MaxValue, bestGpu = double.MaxValue, bestTotal = double.MaxValue;
                for (int run = 0; run < 3; run++)
                {
                    var watch = Stopwatch.StartNew();
                    host.AsSpan().CopyTo(staging.AsSpan(0, host.Length));
                    double cpu = watch.Elapsed.TotalMilliseconds;
                    using (_gpu.Time("copy"))
                    {
                        _gpu.Copy(destination, 0, staging, 0, size);
                    }
                    double gpuMs = _gpu.ExecuteAndWait("upload")[0].Milliseconds;
                    double total = watch.Elapsed.TotalMilliseconds;
                    bestCpu = Math.Min(bestCpu, cpu);
                    bestGpu = Math.Min(bestGpu, gpuMs);
                    bestTotal = Math.Min(bestTotal, total);
                }
                double gb = size / 1e9;
                string method = kind == GpuBufferKind.HostVisible ? "custom heap WC/L0 (UAV-capable)" : "UPLOAD heap";
                rows.Add([$"{mib} MiB", method, F(gb / (bestCpu / 1e3)), F(gb / (bestGpu / 1e3)), F(gb / (bestTotal / 1e3))]);
            }

            // Readback for completeness.
            using GpuBuffer readback = _gpu.CreateBuffer(size, GpuBufferKind.Readback, "readback");
            double bestCopy = double.MaxValue, bestRead = double.MaxValue;
            for (int run = 0; run < 3; run++)
            {
                using (_gpu.Time("copy"))
                {
                    _gpu.Copy(readback, 0, destination, 0, size);
                }
                double gpuMs = _gpu.ExecuteAndWait("readback")[0].Milliseconds;
                var watch = Stopwatch.StartNew();
                readback.AsSpan(0, host.Length).CopyTo(host);
                bestRead = Math.Min(bestRead, watch.Elapsed.TotalMilliseconds);
                bestCopy = Math.Min(bestCopy, gpuMs);
            }
            rows.Add([$"{mib} MiB", "readback (VRAM -> READBACK heap -> host)", F(size / 1e9 / (bestRead / 1e3)),
                F(size / 1e9 / (bestCopy / 1e3)), "-"]);
        }
        _report.Table(["size", "method", "CPU GB/s", "GPU copy GB/s", "total GB/s"], rows);
    }

    /// <summary>Checks whether a lone dispatch inside a timing region is
    /// measured correctly at different positions in a command list.</summary>
    private void TimingTest()
    {
        _report.Heading("Timestamp sanity");
        foreach (int m in new[] { 64, 512 })
        {
            const int n = 4096, k = 4096;
            byte[] w = QuantRef.RandomQ4_K(n, k, 3);
            using GpuBuffer wBuffer = DeviceBuffer(w, "w");
            using GpuBuffer xBuffer = DeviceBuffer(QuantRef.RandomFloats((long)m * k, 4), "x");
            using GpuBuffer yBuffer = _gpu.CreateBuffer((ulong)m * n * 4, GpuBufferKind.Device, "y");
            ComputeKernel kernel = Kernel("gemm_q4_k.hlsl", ("BM", 64), ("BN", 64));
            uint[] constants = [(uint)m, n, k];
            foreach (int regions in new[] { 1, 3, 5, 1, 3, 5 })
            {
                int round = regions;
                for (int region = 0; region < regions; region++)
                {
                    using (_gpu.Time($"r{region}"))
                    {
                        _gpu.Dispatch(kernel, n / 64, (uint)(m / 64), 1, constants, [wBuffer, xBuffer], [yBuffer]);
                    }
                }
                if (round >= 3)
                {
                    // Untimed trailing work.
                    _gpu.Dispatch(kernel, n / 64, (uint)(m / 64), 1, constants, [wBuffer, xBuffer], [yBuffer]);
                }
                var watch = System.Diagnostics.Stopwatch.StartNew();
                IReadOnlyList<GpuTiming> t = _gpu.ExecuteAndWait("timing");
                _report.Line($"- M={m} round {round}: {string.Join(" / ", t.Select(x => F(x.Milliseconds, "F3")))} ms " +
                             $"(wall {F(watch.Elapsed.TotalMilliseconds, "F2")} ms)");
            }
        }
    }
}
