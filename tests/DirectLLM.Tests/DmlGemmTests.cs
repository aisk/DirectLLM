using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Vortice.Direct3D12;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The DirectML GEMM path without a device: the row passes and chunks, the planar Q4_0 layout, the
/// <c>dml-gemm</c> selectors' gates and resolution, the device options and the plan's weight sizes.</summary>
public class DmlGemmTests
{
    private static readonly DeviceCaps Rx6800 = new()
    {
        AdapterName = "AMD Radeon RX 6800",
        VendorId = DeviceCaps.Amd,
        WaveOps = true,
        WaveLaneCountMin = 32,
        WaveLaneCountMax = 64,
        TotalLaneCount = 3840,
        ShaderModel = ShaderModel.Model6_8,
        DirectMLFeatureLevel = "6.4",
    };

    [Theory]
    [InlineData(8, new[] { 0, 8 })]
    [InlineData(9, new[] { 0, 8, 1, 8 })]
    [InlineData(96, new[] { 0, 64, 64, 32 })]
    [InlineData(300, new[] { 0, 256, 236, 64 })]
    [InlineData(512, new[] { 0, 512 })]
    public void PassesAreAtMostTwoRungsEndingAtTheLastRow(int m, int[] expected)
    {
        int[] flat = DmlGemm.PassPlan(m).SelectMany(p => new[] { p.Row0, p.Rows }).ToArray();
        Assert.Equal(expected, flat);
    }

    [Fact]
    public void PassesCoverEveryRowWithRungs()
    {
        for (int m = DmlGemm.MinRows; m <= DmlGemm.MaxRows; m++)
        {
            IReadOnlyList<(int Row0, int Rows)> passes = DmlGemm.PassPlan(m);
            Assert.InRange(passes.Count, 1, 2);
            var covered = new bool[m];
            foreach ((int row0, int rows) in passes)
            {
                Assert.Contains(rows, DmlGemm.RowLadder);
                Assert.True(row0 >= 0 && row0 + rows <= m, $"m {m}: pass ({row0}, {rows})");
                for (int r = row0; r < row0 + rows; r++)
                {
                    covered[r] = true;
                }
            }
            Assert.All(covered, Assert.True);
        }
    }

    [Theory]
    [InlineData(8, new[] { 0, 8 })]
    [InlineData(512, new[] { 0, 512 })]
    [InlineData(515, new[] { 0, 256, 256, 259 })]
    [InlineData(1024, new[] { 0, 512, 512, 512 })]
    [InlineData(1030, new[] { 0, 512, 512, 256, 768, 262 })]
    public void ChunksSplitWithoutOverlapIntoPassableSizes(int m, int[] expected)
    {
        IReadOnlyList<(int Row0, int Rows)> chunks = DmlGemm.Chunks(m);
        Assert.Equal(expected, chunks.SelectMany(c => new[] { c.Row0, c.Rows }).ToArray());
        Assert.All(chunks, c => Assert.InRange(c.Rows, DmlGemm.MinRows, DmlGemm.MaxRows));
        Assert.Equal(m, chunks.Sum(c => c.Rows));
    }

    [Fact]
    public unsafe void PlanarQ4_0HoldsExactlyTheBlocksValues()
    {
        const int nIn = 96, nOut = 7;
        byte[] q = Int8GemmSelector.Weights(GgmlType.Q4_0, nIn, nOut, new Random(5));
        var planar = new byte[GpuKernels.Q4PlanarBytes(nIn, nOut)];
        var expected = new float[nIn * nOut];
        fixed (byte* src = q)
        fixed (byte* dst = planar)
        fixed (float* e = expected)
        {
            GpuKernels.Q4_0ToPlanar(src, dst, nIn, nOut, 0, nOut);
            for (int r = 0; r < nOut; r++)
            {
                Dequant.Row(GgmlType.Q4_0, src + r * GgmlTypeInfo.RowSize(GgmlType.Q4_0, nIn), e + r * nIn, nIn);
            }
        }
        ulong scales = GpuKernels.Q4PlanarScaleOffset(nIn, nOut);
        Assert.Equal(0UL, scales % 256);
        for (int r = 0; r < nOut; r++)
        {
            for (int c = 0; c < nIn; c++)
            {
                int i = r * nIn + c;
                int nibble = (planar[i / 2] >> (i % 2 * 4)) & 0xF;
                int block = r * (nIn / 32) + c / 32;
                float d = (float)BitConverter.UInt16BitsToHalf(BitConverter.ToUInt16(planar, (int)scales + block * 2));
                Assert.Equal(expected[i], (nibble - 8) * d);
            }
        }
    }

    [Fact]
    public void PlanarQ4_0IsTheSizeOfItsBlocksNotOfQ8_0()
    {
        // 9/16 byte per element (rounded up to 256 between the planes), against 17/16 for the widened Q8_0.
        Assert.Equal(4096UL * 4096 * 9 / 16, GpuKernels.Q4PlanarBytes(4096, 4096));
        Assert.True(GpuKernels.Q4PlanarBytes(4096, 12288) < (ulong)GgmlTypeInfo.RowSize(GgmlType.Q8_0, 4096) * 12288 * 6 / 10);
    }

    [Fact]
    public void DirectMLCandidatesNeedADirectMLDeviceAndTheFormatsFeatureLevel()
    {
        foreach (DmlGemmSelector s in DmlGemmSelector.All)
        {
            Assert.Null(s.Gate(Rx6800, DmlGemmSelector.Own));
            Assert.Null(s.Gate(Rx6800, DmlGemmSelector.Dml));
            Assert.Null(s.Gate(Rx6800, DmlGemmSelector.DmlNoMeta));
            Assert.Contains("no DirectML device", s.Gate(Rx6800 with { DirectMLFeatureLevel = null }, DmlGemmSelector.Dml));
            Assert.Equal(DmlGemmSelector.Own, s.Prior(Rx6800));
            Assert.Equal(DmlGemmSelector.Own, s.Default(Rx6800));
            Assert.Equal(DmlGemmSelector.Own, s.Safe);
            Assert.Equal(1.3, s.Margin);
        }
        // Dequantize and uint4 are feature level 6.3; a plain GEMM is 1.0.
        DeviceCaps old = Rx6800 with { DirectMLFeatureLevel = "6.2" };
        Assert.Null(DmlGemmSelector.Dense.Gate(old, DmlGemmSelector.Dml));
        Assert.Contains("6.3", DmlGemmSelector.Q4.Gate(old, DmlGemmSelector.Dml));
        Assert.Null(DmlGemmSelector.Q4.Gate(Rx6800 with { DirectMLFeatureLevel = "10.0" }, DmlGemmSelector.Dml));
    }

    private static KernelTuning Resolve(TuningOptions tuning, DeviceCaps? caps = null) =>
        KernelTuning.Resolve(caps ?? Rx6800, Rx6800.AdapterName, "1002:73bf", tuning, null, s => "stamp",
            DmlGemmSelector.All);

    [Fact]
    public void WithoutAMeasurementEveryGemmStaysOwnAndQ4_0IsWidened()
    {
        KernelTuning t = Resolve(new TuningOptions());
        Assert.Equal(DmlGemmPath.Own, t.Paths.DenseGemm);
        Assert.Equal(DmlGemmPath.Own, t.Paths.Q4Gemm);
        Assert.False(t.Paths.Q4Planar);
        Assert.False(t.Paths.UsesDmlGemm);
        Assert.All(t.Choices, c => Assert.Equal(ChoiceSource.Prior, c.Source));
        // Unresolved (no GPU): own.
        Assert.Equal(DmlGemmPath.Own, KernelTuning.None.Paths.DenseGemm);
        Assert.False(KernelTuning.None.Paths.Q4Planar);
    }

    [Fact]
    public void AForcedCandidateSetsThePath()
    {
        KernelTuning t = Resolve(new TuningOptions
        {
            Kernels = [new KernelForce(DmlGemmSelector.Q4Id, DmlGemmSelector.Dml),
                new KernelForce(DmlGemmSelector.DenseId, DmlGemmSelector.DmlNoMeta)],
        });
        Assert.Equal(DmlGemmPath.Dml, t.Paths.Q4Gemm);
        Assert.Equal(DmlGemmPath.DmlNoMetaCommands, t.Paths.DenseGemm);
        Assert.True(t.Paths.Q4Planar);
        Assert.True(t.Paths.UsesDmlGemm);
        // Forcing DirectML on a device without it names what is missing.
        var e = Assert.Throws<ArgumentException>(() => Resolve(new TuningOptions
        {
            Kernels = [new KernelForce(DmlGemmSelector.DenseId, DmlGemmSelector.Dml)],
        }, Rx6800 with { DirectMLFeatureLevel = null }));
        Assert.Contains("DirectML", e.Message);
        Assert.Equal(new KernelForce("dml-gemm-q4", "dml-nometa"), KernelSelectors.Parse("dml-gemm-q4:dml-nometa"));
    }

    [Fact]
    public void ALoadCreatesADirectMLDeviceForAForcedDirectMLGemmEvenWithDirectMLAttentionOff()
    {
        ModelConfig config = PlannerInputs.Dense8B().Config;
        var off = new ModelBuilder.Options
        {
            Tuning = new TuningOptions { Kernels = [new KernelForce(AttnPrefillSelector.SelectorId, AttnPrefillSelector.Own)] },
        };
        Assert.False(off.DeviceOptions(config).EnableDirectML);
        var forced = off with
        {
            Tuning = off.Tuning with { Kernels = [.. off.Tuning.Kernels, new KernelForce(DmlGemmSelector.DenseId, DmlGemmSelector.Dml)] },
        };
        GpuDeviceOptions o = forced.DeviceOptions(config);
        Assert.True(o.EnableDirectML);
        Assert.True(o.DirectMLOptional);
        Assert.True(o.DmlDescriptorCapacity >= DmlGemm.DescriptorCapacity);
        Assert.Null(o.DmlExtraDescriptors);
    }

    /// <summary>Without a key forcing a DirectML GEMM, its descriptors (4 MiB of VRAM on the RX 6800) are reserved
    /// only when the adapter's calibration chose one.</summary>
    [Fact]
    public void TheDirectMLGemmDescriptorsAreReservedOnlyWhereTheCalibrationChoseDirectML()
    {
        ModelConfig config = PlannerInputs.Dense8B().Config;
        string dir = Path.Combine(Path.GetTempPath(), "dllm-dmlgemm-" + Guid.NewGuid().ToString("N"));
        try
        {
            var options = new ModelBuilder.Options { CalibrationDirectory = dir };
            GpuDeviceOptions o = options.DeviceOptions(config);
            Assert.Equal(options.AttentionOptions(config, config.LayerCount, null).DescriptorCapacity, o.DmlDescriptorCapacity);
            (string Name, string Id, string Driver) adapter = ("Some GPU", "1234:5678:00000000:00", "1.2.3.4");
            Assert.Equal(0, o.DmlExtraDescriptors!(adapter));
            var calibration = new GpuCalibration
            {
                Key = KernelStore.KeyFor(adapter.Name, adapter.Id, adapter.Driver, DirectMLInfo.Version),
            };
            calibration.Selectors[DmlGemmSelector.Q4Id] = new SelectorRecord { Chosen = DmlGemmSelector.Own };
            KernelStore.Save(calibration, dir);
            Assert.Equal(0, o.DmlExtraDescriptors!(adapter));
            calibration.Selectors[DmlGemmSelector.DenseId] = new SelectorRecord { Chosen = DmlGemmSelector.DmlNoMeta };
            KernelStore.Save(calibration, dir);
            Assert.Equal(DmlGemm.DescriptorCapacity, o.DmlExtraDescriptors!(adapter));
            // Another adapter and a key forcing own reserve none; kernel=default (own GEMMs and own attention)
            // creates no DirectML device at all.
            Assert.Equal(0, o.DmlExtraDescriptors!(adapter with { Driver = "1.2.3.5" }));
            GpuDeviceOptions defaults = (options with { Tuning = new TuningOptions { KernelDefaults = true } })
                .DeviceOptions(config);
            Assert.False(defaults.EnableDirectML);
            Assert.Null(defaults.DmlExtraDescriptors);
            Assert.Equal(0, (options with
            {
                Tuning = new TuningOptions { Kernels = [new KernelForce(DmlGemmSelector.DenseId, DmlGemmSelector.Own)] },
            }).DeviceOptions(config).DmlExtraDescriptors!(adapter));
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }

    [Fact]
    public void ThePlanSizesQ4_0MatricesPlanarWhereDirectMLRunsThem()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3QuantMix);
        ModelInventory widened = ModelInventory.FromGguf(f), planar = ModelInventory.FromGguf(f, q4Planar: true);
        ulong saved = 0;
        foreach (GgufTensor t in f.Tensors.Where(t => t.Type == GgmlType.Q4_0 && t.Dims.Length == 2))
        {
            saved += GpuArena.Footprint(GpuWeight.UploadBytes(t)) - GpuArena.Footprint(GpuWeight.UploadBytes(t, q4Planar: true));
        }
        Assert.True(saved > 0, "the quant mix has Q4_0 matrices");
        ulong Total(ModelInventory i) => i.AttentionBytes.Concat(i.FfnBytes).Aggregate(0UL, (s, b) => s + b);
        Assert.Equal(Total(widened) - saved, Total(planar));
        Assert.Equal(GpuWeight.UploadBytes(f.Tensors.First(t => t.Type == GgmlType.F16)),
            GpuWeight.UploadBytes(f.Tensors.First(t => t.Type == GgmlType.F16), q4Planar: true));
        // dml-gemm-outputs=off keeps the output projections Q8_0.
        ulong outputs = 0;
        foreach (GgufTensor t in f.Tensors.Where(t => t.Type == GgmlType.Q4_0 && t.Dims.Length == 2 &&
                                                      GpuWeight.PlanarEligible(t.Name, true) && !GpuWeight.PlanarEligible(t.Name, false)))
        {
            outputs += GpuArena.Footprint(GpuWeight.UploadBytes(t)) - GpuArena.Footprint(GpuWeight.UploadBytes(t, q4Planar: true));
        }
        Assert.Equal(Total(widened) - saved + outputs, Total(ModelInventory.FromGguf(f, q4Planar: true, q4PlanarOutputs: false)));
    }

    [Theory]
    [InlineData("blk.0.ffn_up.weight", true, true, true)]
    [InlineData("blk.12.attn_q.weight", true, true, true)]
    [InlineData("blk.3.ffn_down.weight", true, true, true)]
    [InlineData("blk.3.ffn_down.weight", false, false, false)]
    [InlineData("blk.3.attn_output.weight", false, false, false)]
    [InlineData("blk.3.ssm_out.weight", false, false, false)]
    [InlineData("output.weight", true, false, false)]
    [InlineData("token_embd.weight", true, false, false)]
    [InlineData("blk.2.ffn_gate_inp.weight", true, false, true)]
    [InlineData("blk.4.hc_attn.down_inject.weight", true, false, true)]
    [InlineData("blk.0.attn_q+k+v[0:4096]", true, false, true)]
    [InlineData("blk.0.attn_q+k+v[0:4096]", false, false, true)]
    [InlineData("blk.x.ffn_up.weight", true, false, false)]
    public void OnlyLayerMatricesTakeTheDirectMLPaths(string name, bool outputs, bool planar, bool dense)
    {
        Assert.Equal(planar, GpuWeight.PlanarEligible(name, outputs));
        Assert.Equal(dense, GpuWeight.DmlDenseEligible(name, outputs));
    }

    [Fact]
    public void APlanarMatrixRefusesDirectUse()
    {
        var w = new GpuWeight("blk.0.ffn_up.weight", GgmlType.Q4_0, 64, 8, default) { Planar = true };
        Assert.Contains("GpuWeight.MatMul", Assert.Throws<InvalidOperationException>(() => w.Direct).Message);
        Assert.Throws<NotSupportedException>(() => w.RowRange(0, 4));
        Assert.Equal(GgmlType.Q8_0, (w with { Type = GgmlType.Q8_0, Planar = false }).Direct.Type);
    }

    [Fact]
    public void ALoadFailureRejectsTheMeasuredDirectMLChoice()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-dmlgemm-" + Guid.NewGuid().ToString("N"));
        try
        {
            const string key = "Fake GPU [1002:73bf] driver 1, DirectML 1.15.2";
            var rec = new SelectorRecord { Stamp = "s", State = SelectorState.Measured, Chosen = "dml", Prior = "own" };
            rec.Get("own").Status = CandidateStatus.Measured;
            rec.Get("dml").Status = CandidateStatus.Chosen;
            var file = new GpuCalibration { Key = key };
            file.Selectors[DmlGemmSelector.Q4Id] = rec;
            KernelStore.Save(file, dir);
            KernelStore.RecordLoadFailure(key, dir, DmlGemmSelector.Q4Id, "dml", "E_FAIL");
            SelectorRecord after = KernelStore.Read(key, dir)!.Selector(DmlGemmSelector.Q4Id)!;
            Assert.Equal("own", after.Chosen);
            Assert.Equal(CandidateStatus.Rejected, after.Candidate("dml")!.Status);
            Assert.Contains("E_FAIL", after.Candidate("dml")!.Reason);
            Assert.Equal(CandidateStatus.Chosen, after.Candidate("own")!.Status);
            // Without a record of the selector nothing is written.
            KernelStore.RecordLoadFailure(key, dir, DmlGemmSelector.DenseId, "dml", "E_FAIL");
            Assert.Null(KernelStore.Read(key, dir)!.Selector(DmlGemmSelector.DenseId));
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }

    [Fact]
    public void TheDirectMLGemmReservationComesOffTheUsableVram()
    {
        var hw = new HardwareInfo { GpuAvailable = true, VramBudget = 16UL << 30, DedicatedVram = 16UL << 30 };
        ulong reserve = DmlGemm.EstimateBytes(12288, 4096L * 12288, dequantize: true);
        Assert.Equal(hw.UsableVram - reserve, (hw with { DmlGemmBytes = reserve }).UsableVram);
        Assert.Contains("DirectML GEMMs", (hw with { DmlGemmBytes = reserve }).DescribeVram());
        // Without a DirectML GEMM path nothing is reserved.
        Assert.Equal(0UL, ModelBuilder.DmlGemmBytes(PlannerInputs.Dense8B().Config, KernelTuning.None));
    }
}

/// <summary>The planar Q4_0 kernels and the DirectML GEMM path on a device: the planar matvec against the widened
/// Q8_0 one, the matvec fallback of planar GEMMs without DirectML, and DirectML GEMMs of every format against the own
/// GEMM (the selectors' known-answer checks run in <see cref="KernelSelectorParityGpuTests"/>).</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class DmlGemmGpuTests(GpuFixture gpu, ITestOutputHelper output)
{
    private static unsafe (GpuBuffer Planar, GpuBuffer Q8, float[] X) Case(GpuDevice d, int nIn, int nOut, int m, int seed)
    {
        var rng = new Random(seed);
        byte[] q = Int8GemmSelector.Weights(GgmlType.Q4_0, nIn, nOut, rng);
        var planar = new byte[GpuKernels.Q4PlanarBytes(nIn, nOut) + 16];
        var q8 = new byte[GgmlTypeInfo.RowSize(GgmlType.Q8_0, nIn) * nOut + 16];
        fixed (byte* src = q)
        fixed (byte* p = planar)
        fixed (byte* w8 = q8)
        {
            GpuKernels.Q4_0ToPlanar(src, p, nIn, nOut, 0, nOut);
            GpuWeight.Q4_0ToQ8_0(src, w8, nOut * (nIn / 32));
        }
        float[] x = CheckData.Floats(m * nIn, rng);
        return (CheckData.Buffer<byte>(d, planar, "planar"), CheckData.Buffer<byte>(d, q8, "q8"), x);
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(37)]
    public void PlanarQ4_0MatchesTheWidenedQ8_0(int m)
    {
        GpuDevice d = gpu.Require();
        const int nIn = 4096, nOut = 301;
        (GpuBuffer planar, GpuBuffer q8, float[] x) = Case(d, nIn, nOut, m, 7 + m);
        using (planar)
        using (q8)
        using (GpuBuffer xb = CheckData.Buffer<float>(d, x, "x"))
        using (GpuBuffer y1 = d.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y1"))
        using (GpuBuffer y2 = d.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y2"))
        {
            var k = new GpuKernels(d, KernelPaths.Defaults(d.Caps) with { Int8Gemm = false });
            // Without DirectML a planar GEMM runs as matvecs over every row.
            k.MatMulQ4Planar(planar, nIn, nOut, xb, m, y1);
            Assert.False(k.LastGemmUsedDml);
            k.MatVec(GgmlType.Q8_0, q8, nIn, nOut, xb, y2, m: m);
            float[] a = CheckData.Read(d, y1, m * nOut), b = CheckData.Read(d, y2, m * nOut);
            double err = ErrorMetrics.L2Rel(a, b);
            output.WriteLine($"m {m}: planar vs Q8_0 rms rel err {err:E2}");
            Assert.True(err < 1e-5, $"rms rel err {err}");
        }
    }

    [SkippableTheory]
    [InlineData(64, false)]
    [InlineData(300, true)]
    [InlineData(600, true)]
    public void DirectMLQ4_0GemmMatchesTheOwnGemm(int m, bool accumulate)
    {
        GpuDevice d = gpu.Require();
        string? why = DmlGemm.Unsupported(d.Caps, DmlWeightFormat.Uint4Block32);
        Skip.If(why is not null, why);
        const int nIn = 2048, nOut = 1024;
        (GpuBuffer planar, GpuBuffer q8, float[] x) = Case(d, nIn, nOut, m, 11 + m);
        float[] y0 = CheckData.Floats(m * nOut, new Random(3));
        using var dml = new DmlGemm(d, output.WriteLine);
        using (planar)
        using (q8)
        using (GpuBuffer xb = CheckData.Buffer<float>(d, x, "x"))
        using (GpuBuffer y1 = CheckData.Buffer<float>(d, y0, "y1"))
        using (GpuBuffer y2 = CheckData.Buffer<float>(d, y0, "y2"))
        using (GpuBuffer scratch = d.CreateBuffer(32UL << 20, GpuBufferKind.Device, "scratch"))
        {
            var k = new GpuKernels(d, KernelPaths.Defaults(d.Caps) with { Int8Gemm = false, Q4Gemm = DmlGemmPath.Dml })
            {
                GemmScratch = scratch,
                DmlGemm = dml,
            };
            k.MatMulQ4Planar(planar, nIn, nOut, xb, m, y1, accumulate);
            Assert.True(k.LastGemmUsedDml, dml.DisabledReason);
            k.Gemm(GgmlType.Q8_0, q8, nIn, nOut, xb, m, y2, accumulate);
            float[] a = CheckData.Read(d, y1, m * nOut), b = CheckData.Read(d, y2, m * nOut);
            double err = ErrorMetrics.L2Rel(a, b);
            output.WriteLine($"m {m}: DirectML Q4_0 vs own Q8_0 rms rel err {err:E2} ({dml.ShapesBuilt} shapes, {dml.Passes} passes)");
            Assert.True(err < 2e-3, $"rms rel err {err}");
        }
    }

    [SkippableTheory]
    [InlineData("F16", 64)]
    [InlineData("F16", 257)]
    [InlineData("F32", 128)]
    public void DirectMLDenseGemmMatchesTheOwnGemm(string typeName, int m)
    {
        GgmlType type = Enum.Parse<GgmlType>(typeName);
        GpuDevice d = gpu.Require();
        string? why = DmlGemm.Unsupported(d.Caps, DmlWeightFormat.F16);
        Skip.If(why is not null, why);
        const int nIn = 1024, nOut = 768;
        var rng = new Random(13);
        float[] wf = CheckData.Floats(nIn * nOut, rng, 0.05f);
        float[] x = CheckData.Floats(m * nIn, rng);
        GpuBuffer w = type == GgmlType.F32
            ? CheckData.Buffer<float>(d, wf, "w")
            : CheckData.Buffer<Half>(d, wf.Select(v => (Half)v).ToArray(), "w");
        using var dml = new DmlGemm(d, output.WriteLine);
        using (w)
        using (GpuBuffer xb = CheckData.Buffer<float>(d, x, "x"))
        using (GpuBuffer y1 = d.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y1"))
        using (GpuBuffer y2 = d.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y2"))
        using (GpuBuffer scratch = d.CreateBuffer(32UL << 20, GpuBufferKind.Device, "scratch"))
        {
            var own = new GpuKernels(d) { GemmScratch = scratch };
            var viaDml = new GpuKernels(d, KernelPaths.Defaults(d.Caps) with { DenseGemm = DmlGemmPath.Dml })
            {
                GemmScratch = scratch,
                DmlGemm = dml,
            };
            viaDml.Gemm(type, w, nIn, nOut, xb, m, y1, dml: true);
            Assert.True(viaDml.LastGemmUsedDml, dml.DisabledReason);
            own.Gemm(type, w, nIn, nOut, xb, m, y2);
            float[] a = CheckData.Read(d, y1, m * nOut), b = CheckData.Read(d, y2, m * nOut);
            double err = ErrorMetrics.L2Rel(a, b);
            output.WriteLine($"{type} m {m}: DirectML vs own rms rel err {err:E2}");
            Assert.True(err < 2e-3, $"rms rel err {err}");
        }
    }
}
