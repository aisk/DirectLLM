using System.Diagnostics;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using SharpGen.Runtime;
using Vortice.DirectML;

/// <summary>DirectML vs own kernels on Qwen3 shapes: operator inventory (dmlinfo), decode matvec with cold weights
/// (dmlmv), prefill GEMM (dmlgemm), causal GQA attention for prefill (dmlmha) and the CPU cost of recording
/// (dmlrecord). DML linear layers are one graph (Cast, block Dequantize, fp16 GEMM, Cast); see DmlLinear.</summary>
internal sealed class DmlBench(GpuDevice gpu, GpuKernels kernels, Func<Action, int, double> timeRegion)
{
    private readonly Random _rng = new(3);

    // (n_in, n_out, what) per model.
    public static readonly (string Model, (int NIn, int NOut, string What)[] Shapes)[] Models =
    [
        ("0.6B", [(1024, 2048, "q 2048x1024"), (1024, 1024, "k/v 1024x1024"), (2048, 1024, "o 1024x2048"),
            (1024, 3072, "gate/up 3072x1024"), (3072, 1024, "down 1024x3072"), (1024, 151936, "head 151936x1024")]),
        ("8B", [(4096, 4096, "q/o 4096x4096"), (4096, 1024, "k/v 1024x4096"), (4096, 12288, "gate/up 12288x4096"),
            (12288, 4096, "down 4096x12288")]),
        ("30B-A3B", [(2048, 4096, "q 4096x2048"), (2048, 512, "k/v 512x2048"), (4096, 2048, "o 2048x4096"),
            (2048, 1536, "expert gate+up 1536x2048"), (768, 2048, "expert down 2048x768"),
            (2048, 151936, "head 151936x2048")]),
        // Qwen4-35B-A3B's hyper-connection mixers (Q8_0): the down + inject and the up projection.
        ("Q4-35B-A3B", [(8192, 260, "hc down+inject 260x8192"), (256, 8192, "hc up 8192x256")]),
    ];

    // ------------------------------------------------------------------ inventory

    public void Info()
    {
        IDMLDevice1 dml = gpu.Dml;
        Console.WriteLine($"DirectML.dll {FileVersionInfo.GetVersionInfo(Path.Combine(AppContext.BaseDirectory, "DirectML.dll")).FileVersion}");
        Console.WriteLine($"highest feature level: {dml.HighestFeatureLevel}");
        Console.Write("tensor data types:");
        foreach (TensorDataType t in Enum.GetValues<TensorDataType>())
        {
            if (t == TensorDataType.Unknown)
            {
                continue;
            }
            bool ok;
            try
            {
                ok = dml.CheckTensorDataTypeSupport(t);
            }
            catch (SharpGenException)
            {
                ok = false;
            }
            Console.Write($" {t}={(ok ? "y" : "n")}");
        }
        Console.WriteLine();
        Console.WriteLine();
        Console.WriteLine("| operator probe | result |");
        Console.WriteLine("|---|---|");
        const uint n = 256, k = 512, m = 16;
        BufferTensorDescription T(TensorDataType t, params uint[] sizes) => new()
        {
            DataType = t,
            Sizes = sizes,
            TotalTensorSizeInBytes = t is TensorDataType.Int4 or TensorDataType.Uint4
                ? (sizes.Aggregate(1UL, (a, b) => a * b) + 1) / 2 + 3 & ~3UL
                : BufferTensorDescription.CalculateMinimumImpliedSize(t, sizes),
        };
        void Probe(string what, Func<OperatorDescription> desc)
        {
            string result;
            try
            {
                using IDMLOperator op = dml.CreateOperator(desc());
                using IDMLCompiledOperator c = dml.CompileOperator(op, ExecutionFlags.None);
                BindingProperties p = c.GetBindingProperties();
                result = $"ok (temp {p.TemporaryResourceSize / 1024} KiB, persistent {p.PersistentResourceSize / 1024} KiB)";
            }
            catch (Exception e)
            {
                result = $"FAILS: {e.GetType().Name} {(e as SharpGenException)?.ResultCode.ToString() ?? e.Message}";
            }
            Console.WriteLine($"| {what} | {result} |");
        }
        foreach (TensorDataType dt in new[] { TensorDataType.Float16, TensorDataType.Float32 })
        {
            Probe($"GEMM {dt} [{m}x{k}]x[{n}x{k}]^T", () => new GeneralMatrixMultiplyOperatorDescription
            {
                ATensor = T(dt, 1, 1, m, k), BTensor = T(dt, 1, 1, n, k), OutputTensor = T(dt, 1, 1, m, n),
                TransformB = MatrixTransform.Transpose, Alpha = 1, Beta = 0,
            });
        }
        foreach (TensorDataType q in new[] { TensorDataType.Int8, TensorDataType.Uint8, TensorDataType.Int4, TensorDataType.Uint4 })
        {
            Probe($"Dequantize {q} [{n}x{k}], fp16 scale per 32 (block-wise)", () => new DequantizeOperatorDescription
            {
                InputTensor = T(q, 1, 1, n, k), QuantizationType = QuantizationType.Scale,
                QuantizationTensors = [T(TensorDataType.Float16, 1, 1, n, k / 32)],
                OutputTensor = T(TensorDataType.Float16, 1, 1, n, k),
            });
            Probe($"Dequantize {q}, fp16 scale + {q} zero point per 32", () => new DequantizeOperatorDescription
            {
                InputTensor = T(q, 1, 1, n, k), QuantizationType = QuantizationType.ScaleZeroPoint,
                QuantizationTensors = [T(TensorDataType.Float16, 1, 1, n, k / 32), T(q, 1, 1, n, k / 32)],
                OutputTensor = T(TensorDataType.Float16, 1, 1, n, k),
            });
        }
        Probe("Dequantize Uint4, fp16 scale + fp16 zero point per 32 (Q4_K-style min)", () => new DequantizeOperatorDescription
        {
            InputTensor = T(TensorDataType.Uint4, 1, 1, n, k), QuantizationType = QuantizationType.ScaleZeroPoint,
            QuantizationTensors = [T(TensorDataType.Float16, 1, 1, n, k / 32), T(TensorDataType.Float16, 1, 1, n, k / 32)],
            OutputTensor = T(TensorDataType.Float16, 1, 1, n, k),
        });
        Probe("ElementWiseDequantizeLinear Int8, fp16 scale per 32 (broadcast strides)", () => new ElementWiseDequantizeLinearOperatorDescription
        {
            InputTensor = T(TensorDataType.Int8, 1, n, k / 32, 32),
            ScaleTensor = new BufferTensorDescription
            {
                DataType = TensorDataType.Float16, Sizes = [1, n, k / 32, 32], Strides = [0, k / 32, 1, 0],
                TotalTensorSizeInBytes = n * k / 32 * 2,
            },
            ZeroPointTensor = new BufferTensorDescription
            {
                DataType = TensorDataType.Int8, Sizes = [1, n, k / 32, 32], Strides = [0, 0, 0, 0],
                TotalTensorSizeInBytes = 4,
            },
            OutputTensor = T(TensorDataType.Float16, 1, n, k / 32, 32),
        });
        Probe($"MatrixMultiplyInteger Int8 x Int8 -> Int32", () => new MatrixMultiplyIntegerOperatorDescription
        {
            ATensor = T(TensorDataType.Int8, 1, 1, m, k), BTensor = T(TensorDataType.Int8, 1, 1, k, n),
            OutputTensor = T(TensorDataType.Int32, 1, 1, m, n),
        });
        Probe("MultiheadAttention1 fp16, GQA 32/8 heads x128, causal Boolean mask", () => Mha(64, 64, 32, 8, 128));
        Probe("MeanVarianceNormalization2 fp32 (UseMean=false: RMSNorm)", () => new MeanVarianceNormalization2OperatorDescription
        {
            InputTensor = T(TensorDataType.Float32, 1, 1, m, k), ScaleTensor = T(TensorDataType.Float32, 1, 1, 1, k),
            OutputTensor = T(TensorDataType.Float32, 1, 1, m, k), Axes = [3], UseMean = false, UseVariance = true,
            Epsilon = 1e-6f,
        });
        Probe("ActivationSwish fp32 (SiLU)", () => new ActivationSwishOperatorDescription
        {
            InputTensor = T(TensorDataType.Float32, 1, 1, m, k), OutputTensor = T(TensorDataType.Float32, 1, 1, m, k),
            SigmoidInputScale = 1,
        });
        Console.WriteLine();
        Console.WriteLine("Not in the Vortice binding (no managed description): MatrixMultiplyIntegerToFloat (FL 6.2), " +
                          "Quantize (FL 6.3), Resample2/3, Fold/Unfold, ActivationHardSwish, QuantizedLinearAveragePooling. " +
                          "No RotaryEmbedding operator exists in DirectML 1.15.");
    }

    /// <summary>Dequantize a tiny Int4 tensor with known nibbles to learn DML's packing.</summary>
    public void Int4Layout()
    {
        IDMLDevice1 dml = gpu.Dml;
        const uint rows = 2, cols = 64;
        var packed = new byte[rows * cols / 2];
        for (int i = 0; i < packed.Length; i++)
        {
            packed[i] = (byte)((i & 7) | (((i + 3) & 7) << 4)); // low = i&7, high = (i+3)&7
        }
        var scales = new Half[rows * cols / 32];
        for (int i = 0; i < scales.Length; i++)
        {
            scales[i] = (Half)(1 << i);
        }
        using GpuBuffer q = Buffer(packed, "q");
        using GpuBuffer sc = Buffer(MemoryMarshalBytes(scales), "s");
        using GpuBuffer o = gpu.CreateBuffer(rows * cols * 2, GpuBufferKind.Device, "o");
        using IDMLOperator op = dml.CreateOperator(new DequantizeOperatorDescription
        {
            InputTensor = new BufferTensorDescription { DataType = TensorDataType.Int4, Sizes = [1, 1, rows, cols], TotalTensorSizeInBytes = 64 },
            QuantizationType = QuantizationType.Scale,
            QuantizationTensors = [new BufferTensorDescription { DataType = TensorDataType.Float16, Sizes = [1, 1, rows, cols / 32], TotalTensorSizeInBytes = 8 }],
            OutputTensor = new BufferTensorDescription { DataType = TensorDataType.Float16, Sizes = [1, 1, rows, cols], TotalTensorSizeInBytes = rows * cols * 2 },
        });
        using var d = new DmlOperator(gpu, dml.CompileOperator(op, ExecutionFlags.None), 2);
        GpuBufferRange[] ins = [q.Slice(0, 64), sc.Slice(0, 16)];
        d.Bind(0, ins, [o.Slice(0, rows * cols * 2)]);
        d.Record(0, [.. ins, o.Slice(0, rows * cols * 2)]);
        gpu.Flush();
        Half[] r = gpu.Readback<Half>(o, (int)(rows * cols));
        Console.WriteLine("int4 dequant output: " + string.Join(" ", r.Select(v => ((float)v).ToString())));

        // The same weights through the dequant+GEMM graph with X = identity: Y[m, o] = W[o, m].
        foreach ((int nn, int kk, int mm) in new[] { (64, 64, 64), (64, 1024, 64), (64, 1024, 1), (64, 128, 1), (64, 64, 1), (64, 64, 2), (64, 64, 8), (64, 64, 16), (64, 64, 32), (2048, 1024, 16) })
        {
            var wq = new byte[nn * kk / 2];
            for (int i = 0; i < wq.Length; i++)
            {
                wq[i] = (byte)((i * 37 + 11) & 0xFF);
            }
            var ws = new Half[nn * kk / 32];
            for (int i = 0; i < ws.Length; i++)
            {
                ws[i] = (Half)(1 + (i % 4));
            }
            var eye = new float[mm * kk];
            for (int i = 0; i < mm; i++)
            {
                eye[i * kk + i * 13 % kk] = 1;
            }
            using GpuBuffer wb = Buffer(wq, "w");
            using GpuBuffer sb = Buffer(MemoryMarshalBytes(ws), "s");
            using GpuBuffer xb = gpu.CreateBuffer((ulong)(mm * kk * 4), GpuBufferKind.Device, "x");
            using GpuBuffer yb = gpu.CreateBuffer((ulong)(mm * nn * 4), GpuBufferKind.Device, "y");
            gpu.Upload(xb, eye.AsSpan());
            var zpBytes = new byte[DmlLinear.ZeroPointBytes(DmlWeightFormat.Uint4Block32, nn, kk)];
            Array.Fill(zpBytes, (byte)0x88);
            using GpuBuffer zb = Buffer(zpBytes, "zp");
            foreach (DmlWeightFormat fmt in new[] { DmlWeightFormat.Int4Block32, DmlWeightFormat.Uint4Block32 })
            {
                bool f32 = true;
                bool u = fmt == DmlWeightFormat.Uint4Block32;
                using DmlOperator lin = DmlLinear.Create(gpu, mm, nn, kk, fmt, f32);
                GpuBufferRange[] li = u
                    ? [xb.Slice(0, (ulong)(mm * kk * 4)), wb.Slice(0, (ulong)wq.Length), sb.Slice(0, (ulong)ws.Length * 2), zb.Slice(0, (ulong)zpBytes.Length)]
                    : [xb.Slice(0, (ulong)(mm * kk * 4)), wb.Slice(0, (ulong)wq.Length), sb.Slice(0, (ulong)ws.Length * 2)];
                lin.Bind(0, li, [yb.Slice(0, (ulong)(mm * nn * 4))]);
                lin.Record(0, [.. li, yb.Slice(0, (ulong)(mm * nn * 4))]);
                gpu.Flush();
                float[] y = gpu.Readback<float>(yb, mm * nn);
                int bad = 0;
                for (int m = 0; m < mm; m++)
                {
                    for (int oo = 0; oo < nn; oo++)
                    {
                        int col = m * 13 % kk;
                        long e = (long)oo * kk + col;
                        int nib = (wq[e >> 1] >> (int)((e & 1) * 4)) & 15;
                        float want = (u ? nib - 8 : nib >= 8 ? nib - 16 : nib) * (float)ws[oo * (kk / 32) + col / 32];
                        if (Math.Abs(y[m * nn + oo] - want) > 1e-3 && bad++ < 2)
                        {
                            Console.WriteLine($"N={nn} m={m} o={oo}: got {y[m * nn + oo]} want {want}");
                        }
                    }
                }
                Console.WriteLine($"{fmt} graph N={nn} K={kk} M={mm}: {bad} mismatches of {mm * nn}; first row: " + string.Join(" ", y.Take(16)));
            }
        }
    }

    private static byte[] MemoryMarshalBytes(Half[] h) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(h.AsSpan()).ToArray();

    private static MultiheadAttention1OperatorDescription Mha(int n, int l, int nHead, int nKv, int hd)
    {
        uint qd = (uint)(nHead * hd), kvd = (uint)(nKv * hd);
        BufferTensorDescription F(uint rows, uint cols) => new()
        {
            DataType = TensorDataType.Float16, Sizes = [1, (uint)rows, cols],
            TotalTensorSizeInBytes = (ulong)rows * cols * 2,
        };
        return new MultiheadAttention1OperatorDescription
        {
            QueryTensor = F((uint)n, qd),
            KeyTensor = F((uint)l, kvd),
            ValueTensor = F((uint)l, kvd),
            MaskTensor = new BufferTensorDescription
            {
                DataType = TensorDataType.Int32, Sizes = [1, (uint)nHead, (uint)n, (uint)l],
                Strides = [0, 0, (uint)l, 1], TotalTensorSizeInBytes = (ulong)n * (ulong)l * 4,
            },
            OutputTensor = F((uint)n, qd),
            Scale = 1.0f / MathF.Sqrt(hd),
            MaskFilterValue = -10000f,
            QueryHeadCount = nHead,
            KeyValueHeadCount = nKv,
            MaskType = MultiheadAttentionMaskType.Boolean,
        };
    }

    // ------------------------------------------------------------------ data

    /// <summary>One random weight matrix in every representation: int8 quants + fp16 scales (Q8_0 planes and the
    /// GGUF Q8_0 blocks), int4 quants (low nibble first) + the same scales, fp16 values = q8 * s.</summary>
    private sealed class Weights
    {
        public required sbyte[] Q8;
        public required byte[] Q4Packed;
        public required Half[] Scales;
        public int N, K;

        public float W8(int o, int i) => Q8[(long)o * K + i] * (float)Scales[(long)o * (K / 32) + i / 32];

        public float W4(int o, int i)
        {
            long e = (long)o * K + i;
            int nib = (Q4Packed[e >> 1] >> (int)((e & 1) * 4)) & 15;
            int v = nib >= 8 ? nib - 16 : nib;
            return v * (float)Scales[(long)o * (K / 32) + i / 32];
        }

        /// <summary>The same nibbles read as Q4_0 (uint4 with zero point 8).</summary>
        public float W4u(int o, int i)
        {
            long e = (long)o * K + i;
            int nib = (Q4Packed[e >> 1] >> (int)((e & 1) * 4)) & 15;
            return (nib - 8) * (float)Scales[(long)o * (K / 32) + i / 32];
        }
    }

    private Weights MakeWeights(int n, int k)
    {
        long count = (long)n * k;
        var q8 = new sbyte[count];
        var q4 = new byte[(count + 1) / 2];
        var s = new Half[count / 32];
        var bytes = new byte[count];
        _rng.NextBytes(bytes);
        for (long i = 0; i < count; i++)
        {
            q8[i] = (sbyte)Math.Max((sbyte)bytes[i], (sbyte)-127);
        }
        _rng.NextBytes(q4);
        for (long i = 0; i < s.Length; i++)
        {
            s[i] = (Half)(0.002 + 0.008 * _rng.NextDouble());
        }
        return new Weights { Q8 = q8, Q4Packed = q4, Scales = s, N = n, K = k };
    }

    private static byte[] F16Bytes(Weights w)
    {
        var b = new byte[(long)w.N * w.K * 2];
        Span<Half> h = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(b.AsSpan());
        for (int o = 0; o < w.N; o++)
        {
            for (int i = 0; i < w.K; i++)
            {
                h[o * w.K + i] = (Half)w.W8(o, i);
            }
        }
        return b;
    }

    private static byte[] Q8_0Gguf(Weights w)
    {
        int blocks = w.N * (w.K / 32);
        var b = new byte[(long)blocks * 34];
        for (int bl = 0; bl < blocks; bl++)
        {
            BitConverter.TryWriteBytes(b.AsSpan(bl * 34, 2), w.Scales[bl]);
            for (int j = 0; j < 32; j++)
            {
                b[bl * 34 + 2 + j] = (byte)w.Q8[(long)bl * 32 + j];
            }
        }
        return b;
    }

    private static byte[] ScaleBytes(Weights w)
    {
        var b = new byte[w.Scales.Length * 2];
        System.Runtime.InteropServices.MemoryMarshal.AsBytes(w.Scales.AsSpan()).CopyTo(b);
        return b;
    }

    private GpuBuffer Buffer(ReadOnlySpan<byte> data, string name)
    {
        GpuBuffer b = gpu.CreateBuffer((ulong)data.Length + GpuKernels.WeightTailPadding, GpuBufferKind.Device, name);
        gpu.Upload(b, data);
        return b;
    }

    private GpuBuffer RandomBytes(ulong bytes, string name)
    {
        var data = new byte[bytes + GpuKernels.WeightTailPadding];
        _rng.NextBytes(data);
        for (int i = 1; i < data.Length; i += 2)
        {
            data[i] &= 0x3F;
        }
        GpuBuffer b = gpu.CreateBuffer((ulong)data.Length, GpuBufferKind.Device, name);
        gpu.Upload(b, data);
        return b;
    }

    private float[] RandomFloats(int count)
    {
        var f = new float[count];
        for (int i = 0; i < count; i++)
        {
            f[i] = (float)(_rng.NextDouble() * 2 - 1);
        }
        return f;
    }

    private static byte[] ToHalfBytes(float[] f)
    {
        var b = new byte[f.Length * 2];
        Span<Half> h = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(b.AsSpan());
        for (int i = 0; i < f.Length; i++)
        {
            h[i] = (Half)f[i];
        }
        return b;
    }

    /// <summary>Max |y - ref| / max |ref| over rows <paramref name="rows"/> of Y (fp32 or fp16).</summary>
    private double Check(GpuBuffer y, bool fp32, int m, int n, int k, float[] x, Func<int, int, float> w, int[] rows)
    {
        float[] yv;
        if (fp32)
        {
            yv = gpu.Readback<float>(y, m * n);
        }
        else
        {
            Half[] h = gpu.Readback<Half>(y, m * n);
            yv = h.Select(v => (float)v).ToArray();
        }
        double maxErr = 0, maxRef = 0;
        foreach (int r in rows)
        {
            var refs = new double[n];
            Parallel.For(0, n, o =>
            {
                double acc = 0;
                for (int i = 0; i < k; i++)
                {
                    acc += (double)(float)(Half)x[r * k + i] * w(o, i);
                }
                refs[o] = acc;
            });
            for (int o = 0; o < n; o++)
            {
                maxErr = Math.Max(maxErr, Math.Abs(yv[r * n + o] - refs[o]));
                maxRef = Math.Max(maxRef, Math.Abs(refs[o]));
            }
        }
        return maxErr / maxRef;
    }

    // ------------------------------------------------------------------ linear layers

    private enum Kind { OwnF16, OwnQ8_0, OwnQ4_K, DmlF16, DmlInt8, DmlInt4, DmlUint4, DmlInt8Zp, DmlInt8Ew }

    private static string Label(Kind kind, bool fp32Io) => kind switch
    {
        Kind.OwnF16 => "own F16",
        Kind.OwnQ8_0 => "own Q8_0",
        Kind.OwnQ4_K => "own Q4_K",
        Kind.DmlF16 => $"DML F16 GEMM ({(fp32Io ? "fp32" : "fp16")} io)",
        Kind.DmlInt8 => $"DML int8/32 dequant+GEMM ({(fp32Io ? "fp32" : "fp16")} io)",
        Kind.DmlInt4 => $"DML int4/32 dequant+GEMM ({(fp32Io ? "fp32" : "fp16")} io)",
        Kind.DmlInt8Zp => $"DML int8/32+zp dequant+GEMM ({(fp32Io ? "fp32" : "fp16")} io)",
        Kind.DmlInt8Ew => $"DML int8/32 elementwise dequant+GEMM ({(fp32Io ? "fp32" : "fp16")} io)",
        _ => $"DML uint4/32+zp (Q4_0) dequant+GEMM ({(fp32Io ? "fp32" : "fp16")} io)",
    };

    private static ulong FormatBytes(Kind kind, int nIn, int nOut) => kind switch
    {
        Kind.OwnF16 => GpuKernels.WeightBytes(GgmlType.F16, nIn, nOut),
        Kind.OwnQ8_0 => GpuKernels.WeightBytes(GgmlType.Q8_0, nIn, nOut),
        Kind.OwnQ4_K => GpuKernels.WeightBytes(GgmlType.Q4_K, nIn, nOut),
        Kind.DmlF16 => DmlLinear.WeightBytes(DmlWeightFormat.F16, nOut, nIn),
        Kind.DmlInt8 => DmlLinear.WeightBytes(DmlWeightFormat.Int8Block32, nOut, nIn) + DmlLinear.ScaleBytes(DmlWeightFormat.Int8Block32, nOut, nIn),
        Kind.DmlInt4 => DmlLinear.WeightBytes(DmlWeightFormat.Int4Block32, nOut, nIn) + DmlLinear.ScaleBytes(DmlWeightFormat.Int4Block32, nOut, nIn),
        Kind.DmlInt8Ew => DmlLinear.WeightBytes(DmlWeightFormat.Int8Block32, nOut, nIn) + DmlLinear.ScaleBytes(DmlWeightFormat.Int8Block32, nOut, nIn),
        Kind.DmlInt8Zp => DmlLinear.WeightBytes(DmlWeightFormat.Int8Block32Zp, nOut, nIn) + DmlLinear.ScaleBytes(DmlWeightFormat.Int8Block32Zp, nOut, nIn)
             + DmlLinear.ZeroPointBytes(DmlWeightFormat.Int8Block32Zp, nOut, nIn),
        _ => DmlLinear.WeightBytes(DmlWeightFormat.Uint4Block32, nOut, nIn) + DmlLinear.ScaleBytes(DmlWeightFormat.Uint4Block32, nOut, nIn)
             + DmlLinear.ZeroPointBytes(DmlWeightFormat.Uint4Block32, nOut, nIn),
    };

    /// <summary>Time one (kind, shape, M): µs per call, max relative error (DML only, else NaN), DML temporary
    /// bytes. M = 1 rotates over weight copies larger than the Infinity Cache.</summary>
    private (double Us, double Err, ulong Temp) RunLinear(Kind kind, bool fp32Io, int nIn, int nOut, int m, Weights? wsrc)
    {
        ulong bytes = FormatBytes(kind, nIn, nOut);
        int copies = m == 1 ? (int)Math.Clamp((512UL << 20) / bytes + 1, 2, 64) : 1;
        var owned = new List<GpuBuffer>();
        try
        {
            bool dml = kind >= Kind.DmlF16;
            bool f32 = !dml || fp32Io;
            float[] xf = RandomFloats(m * nIn);
            GpuBuffer x = gpu.CreateBuffer((ulong)m * (ulong)nIn * (f32 ? 4UL : 2UL) + 16, GpuBufferKind.Device, "x");
            GpuBuffer y = gpu.CreateBuffer((ulong)m * (ulong)nOut * (f32 ? 4UL : 2UL) + 16, GpuBufferKind.Device, "y");
            owned.Add(x);
            owned.Add(y);
            if (f32)
            {
                gpu.Upload(x, xf.AsSpan());
            }
            else
            {
                gpu.Upload(x, ToHalfBytes(xf).AsSpan());
            }
            var w = new GpuBuffer[copies];
            var s = new GpuBuffer?[copies];
            GpuBuffer? zp = null;
            if (kind is Kind.DmlUint4 or Kind.DmlInt8Zp or Kind.DmlInt8Ew)
            {
                var zpBytes = new byte[DmlLinear.ZeroPointBytes(kind switch
                {
                    Kind.DmlUint4 => DmlWeightFormat.Uint4Block32, Kind.DmlInt8Zp => DmlWeightFormat.Int8Block32Zp,
                    _ => DmlWeightFormat.Int8Block32Ew,
                }, nOut, nIn)];
                Array.Fill(zpBytes, kind == Kind.DmlUint4 ? (byte)0x88 : (byte)0);
                zp = Buffer(zpBytes, "zp");
                owned.Add(zp);
            }
            byte[]? data = null;
            byte[]? scales = null;
            if (wsrc is not null)
            {
                data = kind switch
                {
                    Kind.OwnF16 or Kind.DmlF16 => F16Bytes(wsrc),
                    Kind.OwnQ8_0 => Q8_0Gguf(wsrc),
                    Kind.DmlInt8 or Kind.DmlInt8Zp or Kind.DmlInt8Ew => (byte[])(Array)wsrc.Q8,
                    Kind.DmlInt4 or Kind.DmlUint4 => wsrc.Q4Packed,
                    _ => null,
                };
                scales = kind is Kind.DmlInt8 or Kind.DmlInt4 or Kind.DmlUint4 or Kind.DmlInt8Zp or Kind.DmlInt8Ew ? ScaleBytes(wsrc) : null;
            }
            for (int c = 0; c < copies; c++)
            {
                w[c] = data is null ? RandomBytes(bytes, "w") : Buffer(data, "w");
                owned.Add(w[c]);
                if (kind is Kind.DmlInt8 or Kind.DmlInt4 or Kind.DmlUint4 or Kind.DmlInt8Zp or Kind.DmlInt8Ew)
                {
                    s[c] = scales is not null
                        ? Buffer(scales, "s")
                        : RandomBytes(DmlLinear.ScaleBytes(DmlWeightFormat.Int8Block32, nOut, nIn), "s");
                    owned.Add(s[c]!);
                }
            }
            int iters = m == 1 ? (int)Math.Min(2000, Math.Max(2L * copies, (2L << 30) / (long)bytes)) : 4;
            Action record;
            DmlOperator? op = null;
            if (!dml)
            {
                GgmlType t = kind switch { Kind.OwnF16 => GgmlType.F16, Kind.OwnQ8_0 => GgmlType.Q8_0, _ => GgmlType.Q4_K };
                record = () =>
                {
                    for (int i = 0; i < iters; i++)
                    {
                        kernels.MatMul(t, w[i % copies], nIn, nOut, x, m, y);
                    }
                };
            }
            else
            {
                DmlWeightFormat f = kind switch
                {
                    Kind.DmlF16 => DmlWeightFormat.F16, Kind.DmlInt8 => DmlWeightFormat.Int8Block32,
                    Kind.DmlInt4 => DmlWeightFormat.Int4Block32, Kind.DmlInt8Zp => DmlWeightFormat.Int8Block32Zp,
                    Kind.DmlInt8Ew => DmlWeightFormat.Int8Block32Ew,
                    _ => DmlWeightFormat.Uint4Block32,
                };
                op = DmlLinear.Create(gpu, m, nOut, nIn, f, fp32Io, copies);
                ulong xb = (ulong)m * (ulong)nIn * (fp32Io ? 4UL : 2UL), yb = (ulong)m * (ulong)nOut * (fp32Io ? 4UL : 2UL);
                ulong wb = DmlLinear.WeightBytes(f, nOut, nIn), sb = DmlLinear.ScaleBytes(f, nOut, nIn);
                var touched = new GpuBufferRange[copies][];
                for (int c = 0; c < copies; c++)
                {
                    GpuBufferRange[] ins = f switch
                    {
                        DmlWeightFormat.F16 => [x.Slice(0, xb), w[c].Slice(0, wb)],
                        DmlWeightFormat.Uint4Block32 or DmlWeightFormat.Int8Block32Zp or DmlWeightFormat.Int8Block32Ew => [x.Slice(0, xb), w[c].Slice(0, wb), s[c]!.Slice(0, sb),
                            zp!.Slice(0, DmlLinear.ZeroPointBytes(f, nOut, nIn))],
                        _ => [x.Slice(0, xb), w[c].Slice(0, wb), s[c]!.Slice(0, sb)],
                    };
                    op.Bind(c, ins, [y.Slice(0, yb)]);
                    touched[c] = [.. ins, y.Slice(0, yb)];
                }
                DmlOperator o = op;
                record = () =>
                {
                    for (int i = 0; i < iters; i++)
                    {
                        o.Record(i % copies, touched[i % copies]);
                    }
                };
            }
            try
            {
                timeRegion(record, 1);
                double ms = timeRegion(record, 5);
                double err = double.NaN;
                if (dml && wsrc is not null)
                {
                    Func<int, int, float> wf = kind switch { Kind.DmlInt4 => wsrc.W4, Kind.DmlUint4 => wsrc.W4u, _ => wsrc.W8 };
                    err = Check(y, fp32Io, m, nOut, nIn, xf, wf, m == 1 ? [0] : [0, m - 1]);
                }
                return (ms * 1000 / iters, err, op?.TemporaryBytes ?? 0);
            }
            finally
            {
                op?.Dispose();
            }
        }
        finally
        {
            gpu.Flush();
            foreach (GpuBuffer b in owned)
            {
                b.Dispose();
            }
            gpu.Flush();
        }
    }

    public void Linear(int[] ms, string[] models, bool fp16Io, bool all)
    {
        foreach (int m in ms)
        {
            Console.WriteLine();
            Console.WriteLine(m == 1
                ? "### Decode matvec (M = 1), cold weights: µs per call / effective GB/s of the format's bytes"
                : $"### Prefill GEMM M = {m}: ms per call / TFLOPS");
            Console.WriteLine();
            Console.WriteLine("| model | shape | kernel | weight MiB | time | rate | max rel err | DML temp MiB |");
            Console.WriteLine("|---|---|---|---|---|---|---|---|");
            foreach ((string model, var shapes) in Models)
            {
                if (!models.Contains(model))
                {
                    continue;
                }
                foreach ((int nIn, int nOut, string what) in shapes)
                {
                    if (m > 1 && nOut > 100000)
                    {
                        continue; // the head runs for the last token only
                    }
                    Weights? wsrc = (long)nIn * nOut <= 64L << 20 ? MakeWeights(nOut, nIn) : null;
                    var kinds = new List<(Kind, bool)>
                    {
                        (Kind.OwnF16, true), (Kind.OwnQ8_0, true), (Kind.OwnQ4_K, true),
                        (Kind.DmlF16, true), (Kind.DmlInt8, true), (Kind.DmlUint4, true),
                    };
                    if (all)
                    {
                        kinds.Add((Kind.DmlInt8Zp, true));
                        kinds.Add((Kind.DmlInt8Ew, true));
                        if (m > 8)
                        {
                            kinds.Add((Kind.DmlInt4, true)); // wrong results at M <= 8 (see dmlint4)
                        }
                    }
                    if (fp16Io)
                    {
                        kinds.Add((Kind.DmlF16, false));
                        kinds.Add((Kind.DmlUint4, false));
                    }
                    foreach ((Kind kind, bool io32) in kinds)
                    {
                        ulong bytes = FormatBytes(kind, nIn, nOut);
                        if (bytes > (900UL << 20))
                        {
                            continue;
                        }
                        string label = Label(kind, io32);
                        try
                        {
                            (double us, double err, ulong temp) = RunLinear(kind, io32, nIn, nOut, m, wsrc);
                            string time = m == 1 ? $"{us:F1} µs" : $"{us / 1000:F3} ms";
                            string rate = m == 1 ? $"{bytes / (us * 1e3):F0} GB/s" : $"{2.0 * m * nIn * nOut / (us * 1e6):F2} TF";
                            Console.WriteLine($"| {model} | {what} | {label} | {bytes / 1048576.0:F1} | {time} | {rate} | " +
                                              $"{(double.IsNaN(err) ? "-" : err.ToString("E1"))} | {(kind >= Kind.DmlF16 ? (temp / 1048576.0).ToString("F1") : "-")} |");
                        }
                        catch (Exception e) when (e is SharpGenException or ArgumentException or InvalidOperationException)
                        {
                            Console.WriteLine($"| {model} | {what} | {label} | - | FAILS: {e.Message.Split('\n')[0]} | | | |");
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ attention

    public void Attention(int n, int pos0, string[] models)
    {
        Console.WriteLine();
        Console.WriteLine($"### Causal GQA attention, {n} queries at positions {pos0}..{pos0 + n - 1} (ms per call)");
        Console.WriteLine();
        Console.WriteLine("| model | heads q/kv x dim | own attn (fp32 Q, fp16 KV cache) | DML MHA1 fp16 (Boolean mask) | DML max rel err vs own |");
        Console.WriteLine("|---|---|---|---|---|");
        kernels = kernels.With(kernels.Paths with { AttentionWorkBudget = long.MaxValue });
        foreach ((string model, int nHead, int nKv, int hd) in new[] { ("0.6B", 16, 8, 128), ("8B", 32, 8, 128), ("30B-A3B", 32, 4, 128) })
        {
            if (!models.Contains(model))
            {
                continue;
            }
            int l = pos0 + n;
            int qd = nHead * hd, kvd = nKv * hd;
            float[] qf = RandomFloats(n * qd);
            float[] kf = RandomFloats(l * kvd);
            float[] vf = RandomFloats(l * kvd);
            using GpuBuffer q32 = gpu.CreateBuffer((ulong)n * (ulong)qd * 4, GpuBufferKind.Device, "q");
            using GpuBuffer q16 = Buffer(ToHalfBytes(qf), "q16");
            using GpuBuffer kc = Buffer(ToHalfBytes(kf), "k");
            using GpuBuffer vc = Buffer(ToHalfBytes(vf), "v");
            using GpuBuffer out32 = gpu.CreateBuffer((ulong)n * (ulong)qd * 4, GpuBufferKind.Device, "o");
            using GpuBuffer out16 = gpu.CreateBuffer((ulong)n * (ulong)qd * 2 + 16, GpuBufferKind.Device, "o16");
            int slots = Math.Max(65536, n * nHead);
            using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "p");
            // Own kernel reads Q as fp32 already rounded to fp16 (as the engine does below 64 tokens).
            gpu.Upload(q32, qf.Select(v => (float)(Half)v).ToArray().AsSpan());
            var mask = new int[n * l];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j <= pos0 + i; j++)
                {
                    mask[i * l + j] = 1;
                }
            }
            using GpuBuffer maskBuf = gpu.CreateBuffer((ulong)mask.Length * 4, GpuBufferKind.Device, "mask");
            gpu.Upload(maskBuf, mask.AsSpan());
            const int iters = 10;
            void Own()
            {
                for (int i = 0; i < iters; i++)
                {
                    kernels.Attention(q32, kc, vc, out32, part, slots, n, pos0, nHead, nKv, hd);
                }
            }
            timeRegion(Own, 1);
            double ownMs = timeRegion(Own, 5) / iters;
            // The engine prototype (GpuKernels.DmlAttention: fp32 Q cast in the graph, bucketed shapes, mask kernel).
            string protoCell;
            {
                float[] ownOut = gpu.Readback<float>(out32, n * qd);
                using GpuBuffer outP = gpu.CreateBuffer((ulong)n * (ulong)qd * 4 + (64UL * (ulong)qd * 4), GpuBufferKind.Device, "op");
                using GpuBuffer qP = gpu.CreateBuffer((ulong)n * (ulong)qd * 4 + (64UL * (ulong)qd * 4), GpuBufferKind.Device, "qp");
                gpu.Copy(qP, 0, q32, 0, (ulong)n * (ulong)qd * 4);
                using var proto = new DmlAttention(gpu, nHead, nKv, hd, new DmlAttentionOptions { MinKeys = 1 });
                GpuKernels viaDml = kernels.With(kernels.Paths with
                {
                    PrefillAttention = PrefillAttentionPath.Dml, DmlAttentionMinKeys = 1,
                });
                viaDml.DmlAttention = proto;
                void P()
                {
                    for (int i = 0; i < iters; i++)
                    {
                        viaDml.Attention(qP, kc, vc, outP, part, slots, n, pos0, nHead, nKv, hd);
                    }
                }
                timeRegion(P, 1);
                double pMs = timeRegion(P, 5) / iters;
                float[] pOut = gpu.Readback<float>(outP, n * qd);
                double e = 0, r = 0;
                for (int i = 0; i < pOut.Length; i++)
                {
                    e = Math.Max(e, Math.Abs(pOut[i] - ownOut[i]));
                    r = Math.Max(r, Math.Abs(ownOut[i]));
                }
                protoCell = $"{pMs:F3} ms, err {e / r:E1}";
            }
            Console.WriteLine($"engine DmlAttention: {protoCell}");
            string dmlCell, errCell = "-";
            try
            {
                IDMLDevice1 dml = gpu.Dml;
                long c0 = Stopwatch.GetTimestamp();
                using IDMLOperator mha = dml.CreateOperator(Mha(n, l, nHead, nKv, hd));
                using var op = new DmlOperator(gpu, dml.CompileOperator(mha, ExecutionFlags.None), 12);
                double compileMs = Stopwatch.GetElapsedTime(c0).TotalMilliseconds;
                GpuBufferRange none = default;
                GpuBufferRange[] ins =
                [
                    q16.Slice(0, (ulong)n * (ulong)qd * 2), kc.Slice(0, (ulong)l * (ulong)kvd * 2),
                    vc.Slice(0, (ulong)l * (ulong)kvd * 2), none, none, none, none,
                    maskBuf.Slice(0, (ulong)n * (ulong)l * 4), none, none, none, none,
                ];
                GpuBufferRange o16 = out16.Slice(0, (ulong)n * (ulong)qd * 2);
                op.Bind(0, ins, [o16, none, none]);
                GpuBufferRange[] touched = [ins[0], ins[1], ins[2], ins[7], o16];
                void Dml()
                {
                    for (int i = 0; i < iters; i++)
                    {
                        op.Record(0, touched);
                    }
                }
                timeRegion(Dml, 1);
                double dmlMs = timeRegion(Dml, 5) / iters;
                dmlCell = $"{dmlMs:F3} (compile+init {compileMs:F0} ms, temp {op.TemporaryBytes >> 20} MiB)";
                float[] a = gpu.Readback<float>(out32, n * qd);
                Half[] b = gpu.Readback<Half>(out16, n * qd);
                double maxErr = 0, maxRef = 0;
                for (int i = 0; i < a.Length; i++)
                {
                    maxErr = Math.Max(maxErr, Math.Abs(a[i] - (float)b[i]));
                    maxRef = Math.Max(maxRef, Math.Abs(a[i]));
                }
                errCell = (maxErr / maxRef).ToString("E1");
            }
            catch (Exception e) when (e is SharpGenException or ArgumentException or InvalidOperationException)
            {
                dmlCell = "FAILS: " + e.Message.Split('\n')[0];
            }
            Console.WriteLine($"| {model} | {nHead}/{nKv} x{hd} | {ownMs:F3} | {dmlCell} | {errCell} |");
            gpu.Flush();
        }
    }

    /// <summary>MHA1 per (rows, keys): compile ms, temporary and persistent bytes (every head config), and for
    /// <paramref name="timeModels"/> the time against the own kernels at the causal position pos0 = keys - rows: the
    /// grouped or per-head kernel (own) and the tiled one (attn_tile.hlsl).</summary>
    public void AttentionSweep(int[] rowsList, int[] keysList, string[] timeModels)
    {
        Console.WriteLine();
        Console.WriteLine("| model | rows | keys | compile ms | temp MiB | temp B/(rows*keys*heads) | persist | own ms | tile ms | own/tile | dml ms |");
        Console.WriteLine("|---|---|---|---|---|---|---|---|---|---|---|");
        kernels = kernels.With(kernels.Paths with { AttentionWorkBudget = long.MaxValue });
        IDMLDevice1 dml = gpu.Dml;
        foreach ((string model, int nHead, int nKv, int hd) in new[] { ("0.6B", 16, 8, 128), ("8B", 32, 8, 128), ("30B-A3B", 32, 4, 128) })
        {
            bool time = timeModels.Contains(model);
            int qd = nHead * hd, kvd = nKv * hd;
            int maxRows = rowsList.Max(), maxKeys = keysList.Max();
            float[] qf = RandomFloats(maxRows * qd);
            using GpuBuffer q32 = gpu.CreateBuffer((ulong)maxRows * (ulong)qd * 4, GpuBufferKind.Device, "q32");
            gpu.Upload(q32, qf.AsSpan());
            using GpuBuffer q16 = Buffer(ToHalfBytes(qf), "q16");
            using GpuBuffer kc = Buffer(ToHalfBytes(RandomFloats(maxKeys * kvd)), "k");
            using GpuBuffer vc = Buffer(ToHalfBytes(RandomFloats(maxKeys * kvd)), "v");
            using GpuBuffer out32 = gpu.CreateBuffer((ulong)maxRows * (ulong)qd * 4, GpuBufferKind.Device, "o");
            using GpuBuffer out16 = gpu.CreateBuffer((ulong)maxRows * (ulong)qd * 2, GpuBufferKind.Device, "o16");
            using GpuBuffer maskBuf = gpu.CreateBuffer((ulong)maxRows * (ulong)maxKeys * 4, GpuBufferKind.Device, "mask");
            int slots = Math.Max(65536, maxRows * nHead);
            using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "p");
            foreach (int n in rowsList)
            {
                foreach (int l in keysList)
                {
                    if (l < n)
                    {
                        continue;
                    }
                    long c0 = Stopwatch.GetTimestamp();
                    IDMLCompiledOperator compiled;
                    using (IDMLOperator mha = dml.CreateOperator(Mha(n, l, nHead, nKv, hd)))
                    {
                        compiled = dml.CompileOperator(mha, ExecutionFlags.None);
                    }
                    double compileMs = Stopwatch.GetElapsedTime(c0).TotalMilliseconds;
                    BindingProperties p = compiled.GetBindingProperties();
                    double per = (double)p.TemporaryResourceSize / ((double)n * l * nHead);
                    string own = "-", tile = "-", ratio = "-", dm = "-";
                    if (time)
                    {
                        using var op = new DmlOperator(gpu, compiled, 12);
                        int pos0 = l - n;
                        const int iters = 3;
                        GpuKernels k = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.Off });
                        void Own()
                        {
                            for (int i = 0; i < iters; i++)
                            {
                                k.Attention(q32, kc, vc, out32, part, slots, n, pos0, nHead, nKv, hd);
                            }
                        }
                        timeRegion(Own, 1);
                        double ownMs = timeRegion(Own, 3) / iters;
                        own = ownMs.ToString("F2");
                        k = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.On });
                        timeRegion(Own, 1);
                        double tileMs = timeRegion(Own, 3) / iters;
                        tile = tileMs.ToString("F2");
                        ratio = (ownMs / tileMs).ToString("F2") + "x";
                        GpuBufferRange none = default;
                        GpuBufferRange[] ins =
                        [
                            q16.Slice(0, (ulong)n * (ulong)qd * 2), kc.Slice(0, (ulong)l * (ulong)kvd * 2),
                            vc.Slice(0, (ulong)l * (ulong)kvd * 2), none, none, none, none,
                            maskBuf.Slice(0, (ulong)n * (ulong)l * 4), none, none, none, none,
                        ];
                        GpuBufferRange o16 = out16.Slice(0, (ulong)n * (ulong)qd * 2);
                        op.Bind(0, ins, [o16, none, none]);
                        GpuBufferRange[] touched = [ins[0], ins[1], ins[2], ins[7], o16];
                        void Dml()
                        {
                            for (int i = 0; i < iters; i++)
                            {
                                op.Record(0, touched);
                            }
                        }
                        timeRegion(Dml, 1);
                        dm = (timeRegion(Dml, 3) / iters).ToString("F2");
                        gpu.Flush();
                    }
                    else
                    {
                        compiled.Dispose();
                    }
                    Console.WriteLine($"| {model} | {n} | {l} | {compileMs:F0} | {p.TemporaryResourceSize / 1048576.0:F1} | {per:F2} | {p.PersistentResourceSize} | {own} | {tile} | {ratio} | {dm} |");
                }
            }
        }
    }

    // ------------------------------------------------------------------ CPU recording cost

    public void RecordCost()
    {
        const int nIn = 4096, nOut = 4096, iters = 2000;
        using GpuBuffer w = RandomBytes(GpuKernels.WeightBytes(GgmlType.Q8_0, nIn, nOut), "w");
        using GpuBuffer x = gpu.CreateBuffer(nIn * 4, GpuBufferKind.Device, "x");
        using GpuBuffer y = gpu.CreateBuffer(nOut * 4, GpuBufferKind.Device, "y");
        using GpuBuffer s = RandomBytes(DmlLinear.ScaleBytes(DmlWeightFormat.Int8Block32, nOut, nIn), "s");
        double Cpu(Action a)
        {
            var t = new List<double>();
            for (int r = 0; r < 5; r++)
            {
                long t0 = Stopwatch.GetTimestamp();
                a();
                t.Add(Stopwatch.GetElapsedTime(t0).TotalMicroseconds / iters);
                gpu.Flush();
            }
            t.Sort();
            return t[2];
        }
        kernels.MatVec(GgmlType.Q8_0, w, nIn, nOut, x, y);
        gpu.Flush();
        double own = Cpu(() =>
        {
            for (int i = 0; i < iters; i++)
            {
                kernels.MatVec(GgmlType.Q8_0, w, nIn, nOut, x, y);
            }
        });
        using DmlOperator op = DmlLinear.Create(gpu, 1, nOut, nIn, DmlWeightFormat.Int8Block32, fp32Io: true);
        ulong wb = DmlLinear.WeightBytes(DmlWeightFormat.Int8Block32, nOut, nIn);
        GpuBufferRange[] ins = [x.Slice(0, nIn * 4), w.Slice(0, wb), s.Slice(0, DmlLinear.ScaleBytes(DmlWeightFormat.Int8Block32, nOut, nIn))];
        GpuBufferRange[] outs = [y.Slice(0, nOut * 4)];
        GpuBufferRange[] touched = [.. ins, .. outs];
        op.Bind(0, ins, outs);
        double rec = Cpu(() =>
        {
            for (int i = 0; i < iters; i++)
            {
                op.Record(0, touched);
            }
        });
        double bindRec = Cpu(() =>
        {
            for (int i = 0; i < iters; i++)
            {
                op.Bind(0, ins, outs);
                op.Record(0, touched);
            }
        });
        Console.WriteLine();
        Console.WriteLine($"CPU record cost per call (4096x4096): own matvec dispatch {own:F2} µs, DML graph record {rec:F2} µs, " +
                          $"DML bind + record {bindRec:F2} µs; DML descriptors per binding set {op.DescriptorsPerSet}");
    }
}
