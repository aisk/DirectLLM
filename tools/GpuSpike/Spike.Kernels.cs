using DirectLLM.Gpu;
using Vortice.DirectML;

namespace GpuSpike;

internal sealed partial class Spike
{
    /// <summary>TPR threads share NR rows (each thread accumulates all NR,
    /// reusing every x load NR times); RPG such row groups per thread group.</summary>
    private sealed record MatvecVariant(int Tpr, int Nr, int Rpg, bool Wave)
    {
        public int RowsPerGroup => Nr * Rpg;

        public string Label => Tpr == 1
            ? $"TPR 1 (thread/row) NR {Nr}, {Rpg * Nr} rows/group"
            : $"TPR {Tpr} NR {Nr} x{Rpg} ({Tpr * Rpg} thr), {(Wave ? "wave sum" : "LDS tree")}";
    }

    private sealed record MatvecResult(string Section, MatvecVariant Variant, string Size, double ColdUs, double ColdGBs,
        double HotGBs, double MaxAbs, double Rel);

    private static readonly MatvecVariant[] AllMatvecVariants =
    [
        new(1, 1, 64, false),
        new(1, 2, 64, false),
        new(16, 1, 8, false),
        new(32, 1, 4, false),
        new(32, 2, 4, false),
        new(32, 4, 4, false),
        new(64, 1, 1, false),
        new(64, 1, 4, false),
        new(64, 2, 1, false),
        new(64, 2, 4, false),
        new(64, 4, 1, false),
        new(64, 4, 4, false),
        new(128, 1, 1, false),
        new(128, 2, 1, false),
        new(128, 4, 1, false),
        new(256, 1, 1, false),
        new(256, 2, 1, false),
        new(256, 4, 1, false),
        new(64, 1, 1, true),
        new(64, 2, 4, true),
        new(64, 4, 1, true),
        new(256, 1, 1, true),
        new(256, 4, 1, true),
    ];

    private static readonly (int NOut, int NIn)[] MatvecSizes =
        [(4096, 4096), (12288, 4096), (4096, 12288), (151936, 1024)];

    private readonly List<MatvecResult> _matvec = new();

    private void Matvec()
    {
        _report.Heading("Matvec (decode, n_tokens = 1): y[o] = sum_i W[o,i] x[i], fp32 x/y");
        _report.Line($"Cells: effective GB/s cold / hot, and µs per call (cold). Cold = rotating over weight copies " +
                     $"totalling >= {ColdWorkingSet >> 20} MiB so the 128 MiB Infinity Cache cannot hold them (the decode case); " +
                     $"hot = same copy every call. Peak DRAM ~{PeakGBs} GB/s. Sizes are n_out x n_in. " +
                     "Bytes counted = weight bytes + x + y. UAV barrier between calls.");
        _report.Line();

        MatvecVariant[] variants = _settings.Quick
            ? AllMatvecVariants.Where(v => v is { Tpr: 1, Nr: 1 } or { Tpr: 64, Nr: 1, Rpg: 1, Wave: false } or { Tpr: 64, Nr: 4, Rpg: 1, Wave: false } or { Tpr: 256, Nr: 4, Wave: false }).ToArray()
            : AllMatvecVariants;
        (int NOut, int NIn)[] sizes = _settings.Quick ? MatvecSizes[..2] : MatvecSizes;

        foreach (string type in new[] { "Q8_0", "Q4_K" })
        {
            foreach ((int nOut, int nIn) in sizes)
            {
                bool q8 = type == "Q8_0";
                int rowBytes = q8 ? nIn / 32 * QuantRef.Q8_0BlockBytes : nIn / 256 * QuantRef.Q4_KBlockBytes;
                byte[] weights = q8 ? QuantRef.RandomQ8_0(nOut, nIn, 11) : QuantRef.RandomQ4_K(nOut, nIn, 11);
                QuantRef.RowDequant dequant = q8 ? QuantRef.DequantRowQ8_0 : QuantRef.DequantRowQ4_K;
                float[] x = QuantRef.RandomFloats(nIn, 7);
                double[] reference = QuantRef.MatVec(weights, nOut, nIn, rowBytes, dequant, x);
                string size = $"{nOut}x{nIn}";

                using GpuBuffer xBuffer = DeviceBuffer(x, "x");
                using GpuBuffer yBuffer = _gpu.CreateBuffer((ulong)nOut * 4, GpuBufferKind.Device, "y");
                foreach (int layout in q8 ? new[] { 0, 1 } : new[] { 0 })
                {
                    uint aux = 0;
                    byte[] data = layout == 1 ? QuantRef.RepackQ8_0(weights, out aux) : weights;
                    string section = q8 ? (layout == 0 ? "Q8_0, GGUF 34-byte blocks" : "Q8_0, repacked (qs | scales)") : "Q4_K, GGUF 144-byte blocks";
                    int copies = (int)Math.Clamp((ColdWorkingSet + (ulong)data.Length - 1) / (ulong)data.Length, 1, 16);
                    var buffers = new GpuBuffer[copies];
                    try
                    {
                        for (int c = 0; c < copies; c++)
                        {
                            buffers[c] = DeviceBuffer(data, $"w{c}");
                        }
                        double bytes = data.Length + nIn * 4.0 + nOut * 4.0;
                        foreach (MatvecVariant variant in variants)
                        {
                            ComputeKernel kernel = Kernel(q8 ? "matvec_q8_0.hlsl" : "matvec_q4_k.hlsl",
                                ("TPR", variant.Tpr), ("NR", variant.Nr), ("RPG", variant.Rpg),
                                ("USE_WAVE", variant.Wave ? 1 : 0), ("LAYOUT", layout));
                            (uint gx, uint gy) = Grid((uint)nOut, (uint)variant.RowsPerGroup);
                            uint[] constants = [(uint)nIn, (uint)nOut, gx, aux];
                            void Record(GpuBuffer w)
                            {
                                _gpu.Dispatch(kernel, gx, gy, 1, constants, [w, xBuffer], [yBuffer]);
                                _gpu.UavBarrier(yBuffer);
                            }
                            string label = $"{section} {variant.Label} {size}";
                            double cold = Measure(label, i => Record(buffers[i % copies]));
                            double hot = Measure(label, _ => Record(buffers[0]));
                            float[] y = _gpu.Readback<float>(yBuffer, nOut);
                            (double maxAbs, double rel) = QuantRef.Compare(y, reference);
                            _matvec.Add(new MatvecResult(section, variant, size, cold * 1e3, bytes / (cold * 1e6),
                                bytes / (hot * 1e6), maxAbs, rel));
                        }
                    }
                    finally
                    {
                        foreach (GpuBuffer? buffer in buffers)
                        {
                            buffer?.Dispose();
                        }
                    }
                }
            }
        }

        foreach (IGrouping<string, MatvecResult> section in _matvec.GroupBy(r => r.Section))
        {
            _report.Line($"### {section.Key}");
            _report.Line();
            string[] sizeNames = section.Select(r => r.Size).Distinct().ToArray();
            var rows = new List<string[]>();
            foreach (IGrouping<MatvecVariant, MatvecResult> byVariant in section.GroupBy(r => r.Variant))
            {
                var row = new List<string> { byVariant.Key.Label };
                foreach (string sizeName in sizeNames)
                {
                    MatvecResult? r = byVariant.FirstOrDefault(v => v.Size == sizeName);
                    row.Add(r is null ? "-" : $"{F(r.ColdGBs, "F0")} / {F(r.HotGBs, "F0")} · {F(r.ColdUs, "F0")} µs");
                }
                MatvecResult worst = byVariant.MaxBy(r => double.IsNaN(r.Rel) ? double.MaxValue : r.Rel)!;
                row.Add($"{worst.MaxAbs:E1} / {worst.Rel:E1}");
                rows.Add(row.ToArray());
            }
            _report.Table(["variant", .. sizeNames, "max abs / rel err"], rows);
        }
    }

    private static (uint X, uint Y) Grid(uint rows, uint rowsPerGroup)
    {
        uint groups = (rows + rowsPerGroup - 1) / rowsPerGroup;
        uint x = Math.Min(groups, 65535u);
        return (x, (groups + x - 1) / x);
    }

    // -------------------------------------------------------------- stream

    /// <summary>Q4_K matvec with weights in system memory: read directly by
    /// the shader across PCIe, vs copied into VRAM first in the same list.</summary>
    private void Stream()
    {
        _report.Heading("Matvec with weights in system memory (streaming tier)");
        const int nOut = 12288, nIn = 4096;
        MatvecVariant variant = BestVariant("Q4_K, GGUF 144-byte blocks", $"{nOut}x{nIn}") ?? new MatvecVariant(64, 1, 1, false);
        byte[] weights = QuantRef.RandomQ4_K(nOut, nIn, 5);
        float[] x = QuantRef.RandomFloats(nIn, 6);
        double[] reference = QuantRef.MatVec(weights, nOut, nIn, nIn / 256 * 144, QuantRef.DequantRowQ4_K, x);
        using GpuBuffer xBuffer = DeviceBuffer(x, "x");
        using GpuBuffer yBuffer = _gpu.CreateBuffer(nOut * 4, GpuBufferKind.Device, "y");
        using GpuBuffer host0 = DeviceBuffer(weights, "w-host0", GpuBufferKind.HostVisible);
        using GpuBuffer host1 = DeviceBuffer(weights, "w-host1", GpuBufferKind.HostVisible);
        using GpuBuffer window = _gpu.CreateBuffer(host0.Size, GpuBufferKind.Device, "w-window");
        GpuBuffer[] hosts = [host0, host1];
        ComputeKernel kernel = Kernel("matvec_q4_k.hlsl", ("TPR", variant.Tpr), ("NR", variant.Nr),
            ("RPG", variant.Rpg), ("USE_WAVE", variant.Wave ? 1 : 0), ("LAYOUT", 0));
        (uint gx, uint gy) = Grid(nOut, (uint)variant.RowsPerGroup);
        uint[] constants = [nIn, nOut, gx, 0];
        double gb = weights.Length / 1e9;

        double direct = Measure("matvec from host memory", i =>
        {
            _gpu.Dispatch(kernel, gx, gy, 1, constants, [hosts[i % 2], xBuffer], [yBuffer]);
            _gpu.UavBarrier(yBuffer);
        }, targetMs: 200, maxIterations: 50);
        (double absDirect, double relDirect) = QuantRef.Compare(_gpu.Readback<float>(yBuffer, nOut), reference);

        double copied = Measure("copy to VRAM + matvec", i =>
        {
            _gpu.Copy(window, 0, hosts[i % 2], 0, (ulong)weights.Length);
            _gpu.Dispatch(kernel, gx, gy, 1, constants, [window, xBuffer], [yBuffer]);
            _gpu.UavBarrier(yBuffer);
        }, targetMs: 200, maxIterations: 50);
        (double absCopied, double relCopied) = QuantRef.Compare(_gpu.Readback<float>(yBuffer, nOut), reference);

        _report.Line($"Q4_K {nOut}x{nIn} ({weights.Length >> 20} MiB), kernel {variant.Label}:");
        _report.Line();
        _report.Table(["path", "ms per call", "weight GB/s", "max rel err"],
        [
            ["shader reads custom-heap (WC, L0) buffer directly", F(direct, "F2"), F(gb / (direct / 1e3)), $"{relDirect:E1}"],
            ["CopyBufferRegion into VRAM window, then matvec", F(copied, "F2"), F(gb / (copied / 1e3)), $"{relCopied:E1}"],
        ]);
    }

    private MatvecVariant? BestVariant(string section, string size) =>
        _matvec.Where(r => r.Section == section && r.Size == size && r.Rel < 1e-3)
            .MaxBy(r => r.ColdGBs)?.Variant;

    // ---------------------------------------------------------------- gemm

    private void Gemm()
    {
        _report.Heading("Prefill GEMM: Y[M,N] = X[M,K] W[N,K]^T");
        _report.Line($"Own kernel: fp32 X/Y, Q4_K W dequantized into LDS per 32-wide K step, fp32 accumulate. " +
                     $"DirectML: GeneralMatrixMultiply, fp16 X/W/Y (W = the same Q4_K weights dequantized to fp16), " +
                     $"recorded in the same command list right after the own kernel, followed by the own kernel again " +
                     $"(checks that re-binding root signature + PSO after the DML dispatch works). Peak fp32 ~{PeakTflops} TFLOPS. " +
                     "Errors vs fp64 reference on 3 sampled tokens.");
        _report.Line();

        (int N, int K)[] shapes = _settings.Quick ? [(4096, 4096)] : [(4096, 4096), (12288, 4096), (4096, 12288)];
        int[] tokenCounts = [64, 512];
        (int Bm, int Bn)[] tiles = [(64, 64), (64, 128), (128, 128)];
        var rows = new List<string[]>();

        foreach ((int n, int k) in shapes)
        {
            byte[] w = QuantRef.RandomQ4_K(n, k, 21);
            float[] wf = QuantRef.Dequantize(w, n, k, k / 256 * 144, QuantRef.DequantRowQ4_K);
            var w16 = new Half[wf.Length];
            Parallel.For(0, n, row =>
            {
                for (int i = row * k; i < (row + 1) * k; i++)
                {
                    w16[i] = (Half)wf[i];
                }
            });
            using GpuBuffer wBuffer = DeviceBuffer(w, "w-q4k");
            using GpuBuffer w16Buffer = DeviceBuffer(w16, "w-f16");

            foreach (int m in tokenCounts)
            {
                float[] x = QuantRef.RandomFloats((long)m * k, 31);
                var x16 = new Half[x.Length];
                for (int i = 0; i < x.Length; i++)
                {
                    x16[i] = (Half)x[i];
                }
                int[] tokens = [0, m / 2, m - 1];
                double[] reference = new double[tokens.Length * n];
                Parallel.For(0, tokens.Length * n, index =>
                {
                    int t = tokens[index / n], o = index % n;
                    double sum = 0;
                    for (int i = 0; i < k; i++)
                    {
                        sum += (double)x[(long)t * k + i] * wf[(long)o * k + i];
                    }
                    reference[index] = sum;
                });
                double flops = 2.0 * m * n * k;
                string shape = $"M={m} N={n} K={k}";

                using GpuBuffer xBuffer = DeviceBuffer(x, "x");
                using GpuBuffer x16Buffer = DeviceBuffer(x16, "x-f16");
                using GpuBuffer yBuffer = _gpu.CreateBuffer((ulong)m * (ulong)n * 4, GpuBufferKind.Device, "y");
                using GpuBuffer y2Buffer = _gpu.CreateBuffer((ulong)m * (ulong)n * 4, GpuBufferKind.Device, "y2");
                using GpuBuffer y16Buffer = _gpu.CreateBuffer((ulong)m * (ulong)n * 2, GpuBufferKind.Device, "y-f16");

                (double Ms, int Bm, int Bn) best = (double.MaxValue, 0, 0);
                foreach ((int bm, int bn) in tiles)
                {
                    ComputeKernel kernel = Kernel("gemm_q4_k.hlsl", ("BM", bm), ("BN", bn));
                    uint[] constants = [(uint)m, (uint)n, (uint)k];
                    uint gx = (uint)((n + bn - 1) / bn), gy = (uint)((m + bm - 1) / bm);
                    double ms = Measure($"gemm {bm}x{bn} {shape}", _ =>
                    {
                        _gpu.Dispatch(kernel, gx, gy, 1, constants, [wBuffer, xBuffer], [yBuffer]);
                        _gpu.UavBarrier(yBuffer);
                    }, targetMs: 250, maxIterations: 100);
                    (double abs, double rel) = CompareTokens(_gpu.Readback<float>(yBuffer, m * n), reference, tokens, n);
                    rows.Add([shape, $"own Q4_K tile {bm}x{bn}", F(ms, "F2"), F(flops / (ms * 1e9), "F2"), $"{abs:E1} / {rel:E1}"]);
                    if (ms < best.Ms)
                    {
                        best = (ms, bm, bn);
                    }
                }

                if (!_gpu.HasDml)
                {
                    continue;
                }
                using (var half = new DmlGemm(_gpu, (uint)m, (uint)n, (uint)k, TensorDataType.Float16,
                           ExecutionFlags.AllowHalfPrecisionComputation))
                {
                    double halfMs = Measure($"dml gemm half {shape}", _ =>
                    {
                        half.Record(x16Buffer, w16Buffer, y16Buffer);
                        _gpu.UavBarrier(y16Buffer);
                    }, targetMs: 250, maxIterations: 100);
                    Half[] h16 = _gpu.Readback<Half>(y16Buffer, m * n);
                    (double hAbs, double hRel) = CompareTokens(h16.Select(h => (float)h).ToArray(), reference, tokens, n);
                    rows.Add([shape, "DirectML GEMM fp16, AllowHalfPrecisionComputation", F(halfMs, "F2"),
                        F(flops / (halfMs * 1e9), "F2"), $"{hAbs:E1} / {hRel:E1}"]);
                }

                using var dml = new DmlGemm(_gpu, (uint)m, (uint)n, (uint)k, TensorDataType.Float16);
                double dmlMs = Measure($"dml gemm {shape}", _ =>
                {
                    dml.Record(x16Buffer, w16Buffer, y16Buffer);
                    _gpu.UavBarrier(y16Buffer);
                }, targetMs: 250, maxIterations: 100);

                // One list: own kernel -> DML -> own kernel again.
                ComputeKernel bestKernel = Kernel("gemm_q4_k.hlsl", ("BM", best.Bm), ("BN", best.Bn));
                uint bgx = (uint)((n + best.Bn - 1) / best.Bn), bgy = (uint)((m + best.Bm - 1) / best.Bm);
                uint[] bestConstants = [(uint)m, (uint)n, (uint)k];
                var zeros = new float[m * n];
                _gpu.Upload<float>(yBuffer, zeros);
                _gpu.Upload<float>(y2Buffer, zeros);
                // Three calls per region and trailing untimed work: a lone
                // short dispatch at the end of a list mis-times (see TimingTest).
                const int calls = 3;
                using (_gpu.Time("own"))
                {
                    for (int c = 0; c < calls; c++)
                    {
                        _gpu.Dispatch(bestKernel, bgx, bgy, 1, bestConstants, [wBuffer, xBuffer], [yBuffer]);
                        _gpu.UavBarrier();
                    }
                }
                using (_gpu.Time("dml"))
                {
                    for (int c = 0; c < calls; c++)
                    {
                        dml.Record(x16Buffer, w16Buffer, y16Buffer);
                        _gpu.UavBarrier();
                    }
                }
                using (_gpu.Time("own-after-dml"))
                {
                    for (int c = 0; c < calls; c++)
                    {
                        _gpu.Dispatch(bestKernel, bgx, bgy, 1, bestConstants, [wBuffer, xBuffer], [y2Buffer]);
                        _gpu.UavBarrier();
                    }
                }
                _gpu.Dispatch(bestKernel, bgx, bgy, 1, bestConstants, [wBuffer, xBuffer], [y2Buffer]);
                IReadOnlyList<GpuTiming> mixed = _gpu.ExecuteAndWait("mixed list").Select(t => t with { Milliseconds = t.Milliseconds / calls }).ToList();
                float[] y1 = _gpu.Readback<float>(yBuffer, m * n);
                float[] y2 = _gpu.Readback<float>(y2Buffer, m * n);
                bool identical = y1.AsSpan().SequenceEqual(y2) && CompareTokens(y1, reference, tokens, n).Rel < 1e-4;
                Half[] y16 = _gpu.Readback<Half>(y16Buffer, m * n);
                (double dAbs, double dRel) = CompareTokens(y16.Select(h => (float)h).ToArray(), reference, tokens, n);
                rows.Add([shape, "DirectML GEMM fp16", F(dmlMs, "F2"), F(flops / (dmlMs * 1e9), "F2"), $"{dAbs:E1} / {dRel:E1}"]);
                rows.Add([shape, "mixed list: own / DML / own again (ms per call)",
                    $"{F(mixed[0].Milliseconds, "F2")} / {F(mixed[1].Milliseconds, "F2")} / {F(mixed[2].Milliseconds, "F2")}",
                    "-", identical ? "both own results correct and bit-identical" : "OWN RESULTS WRONG OR DIFFER"]);
                _report.Line($"- {shape}: DML temp {dml.TemporaryBytes >> 10} KiB, persistent {dml.PersistentBytes >> 10} KiB");
            }
        }
        _report.Line();
        _report.Table(["shape", "kernel", "ms", "TFLOPS", "max abs / rel err"], rows);
    }

    private static (double MaxAbs, double Rel) CompareTokens(float[] y, double[] reference, int[] tokens, int n)
    {
        var actual = new float[tokens.Length * n];
        for (int t = 0; t < tokens.Length; t++)
        {
            Array.Copy(y, (long)tokens[t] * n, actual, (long)t * n, n);
        }
        return QuantRef.Compare(actual, reference);
    }
}
