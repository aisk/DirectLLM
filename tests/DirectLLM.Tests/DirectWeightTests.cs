using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Direct weight buffers (the <c>weight-buffers</c> selector's <c>direct</c> candidate, hw-paths plan S10):
/// on a UMA adapter the weights live in CPU-visible system memory filled in place, and a load with them computes the
/// logits of a staged load bit for bit (same bytes, same kernels), for a dense model and for resident experts. The
/// in-place uploads wait for the GPU work that reads the buffer, as staged uploads are ordered after it. WARP is UMA
/// and cache coherent, so it runs the whole path; the RX 6800 runs the uploader checks on write-combined buffers.</summary>
public abstract unsafe class DirectWeightChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private GpuDevice RequireUma()
    {
        GpuDevice device = fixture.Require();
        string? gate = new WeightBufferSelector().ForceGate(device.Caps, WeightBufferSelector.Direct);
        Skip.If(gate is not null, gate);
        return device;
    }

    /// <summary>A direct weight buffer kind the device can create: the UMA one, else write-combined.</summary>
    private static GpuBufferKind DirectKind(GpuDevice device) =>
        device.Caps.Uma ? WeightBuffers.DirectKind(device.Caps) : GpuBufferKind.HostVisible;

    [SkippableTheory]
    [InlineData("dense", false)]
    [InlineData("dense", true)]
    [InlineData("moe", false)]
    [InlineData("moe", true)]
    public void DirectWeightsGiveTheLogitsOfStagedOnesBitForBit(string model, bool unbuffered)
    {
        RequireUma();
        // Filled from the memory map, or by unbuffered reads of the file as with RAM too tight to cache it.
        ModelBuilder.UnbufferedWeightsForTest.Value = unbuffered;
        string path = model == "dense" ? SyntheticModels.Qwen3 : SyntheticModels.Qwen3Moe;
        var rng = new Random(81);
        int[] tokens = Enumerable.Range(0, 200).Select(_ => rng.Next(256)).ToArray();
        (float[] Logits, List<string> Log) Run(string candidate)
        {
            var log = new List<string>();
            using Engine engine = Engine.Load(path, new EngineOptions
            {
                Context = 512,
                Device = ComputeDevice.Gpu,
                AdapterIndex = fixture.AdapterIndex,
                Log = log.Add,
                Tuning = new TuningOptions
                {
                    Kernels =
                    [
                        new KernelForce(WeightBufferSelector.SelectorId, candidate),
                        new KernelForce(AttnPrefillSelector.SelectorId, AttnPrefillSelector.Own),
                    ],
                    PrefillBatch = 64,
                    // Resident experts: the expert buffers take the direct path too.
                    ExpertMode = model == "moe" ? ExpertMode.Resident : null,
                },
            });
            Assert.Equal(ComputeDevice.Gpu, engine.Backend);
            using Session s = engine.CreateSession();
            var logits = new List<float>(s.EvalAll(tokens.AsSpan(0, 180)));
            for (int i = 180; i < tokens.Length; i++)
            {
                logits.AddRange(s.Eval(tokens.AsSpan(i, 1)));
            }
            return ([.. logits], log);
        }
        (float[] staged, List<string> stagedLog) = Run(WeightBufferSelector.Staging);
        (float[] direct, List<string> directLog) = Run(WeightBufferSelector.Direct);
        Assert.DoesNotContain(stagedLog, l => l.Contains("filled in place"));
        string line = Assert.Single(directLog, l => l.Contains("filled in place"));
        output.WriteLine(line);
        Assert.Equal(unbuffered, line.Contains("reads of the file"));
        Assert.Equal(staged.Length, direct.Length);
        int differ = staged.Zip(direct).Count(p => BitConverter.SingleToInt32Bits(p.First) != BitConverter.SingleToInt32Bits(p.Second));
        Assert.True(differ == 0, $"{differ} of {staged.Length} logits differ");
    }

    [SkippableFact]
    public void TheExpertUploaderFillsADirectBufferInPlaceAfterTheGpuIsDone()
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        GpuBufferKind kind = DirectKind(device);
        using var gpu = new GpuBackend(device, c, 4, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false,
            paths: KernelPaths.Defaults(device.Caps) with { WeightKind = kind });
        Assert.True(gpu.DirectWeights);
        const int cols = 1024, rows = 16, experts = 3;
        long matrix = GgmlTypeInfo.RowSize(GgmlType.Q8_0, cols) * rows;
        ulong slot = (ulong)(3 * matrix + 256);
        using var pool = new CpuThreadPool(2);
        using var uploader = new ExpertUploader(gpu, pool, slot, 4, 2);
        using GpuBuffer dst = gpu.CreateWeightBuffer(slot * experts, "test-direct-experts");
        Assert.Equal(kind, dst.Kind);
        Assert.True(dst.OrderedWrites);
        using GpuBuffer copy = device.CreateBuffer(slot * experts, GpuBufferKind.Device, "test-direct-copy");
        byte* host = (byte*)NativeMemory.AlignedAlloc((nuint)(experts * 3 * matrix), 64);
        try
        {
            var rng = new Random(82);
            byte[] Fill()
            {
                var bytes = new byte[experts * 3 * matrix];
                rng.NextBytes(bytes);
                bytes.CopyTo(new Span<byte>(host, bytes.Length));
                return bytes;
            }
            ExpertWeights Expert(int e)
            {
                byte* p = host + e * 3 * matrix;
                return new ExpertWeights(new WeightRef("g", GgmlType.Q8_0, cols, rows, p),
                    new WeightRef("u", GgmlType.Q8_0, cols, rows, p + matrix),
                    new WeightRef("d", GgmlType.Q8_0, cols, rows, p + 2 * matrix));
            }
            byte[] Slots()
            {
                device.Flush("test");
                byte[] back = device.Readback<byte>(dst, (int)(slot * experts));
                var packed = new byte[experts * 3 * matrix];
                for (int e = 0; e < experts; e++)
                {
                    back.AsSpan((int)(e * (long)slot), (int)(3 * matrix)).CopyTo(packed.AsSpan((int)(e * 3 * matrix)));
                }
                return packed;
            }
            byte[] first = Fill();
            for (int e = 0; e < experts; e++)
            {
                uploader.Upload(dst.Slice((ulong)e * slot, slot), Expert(e));
            }
            Assert.Equal(first, Slots());

            // The open list reads the buffer: a plain upload refuses, the uploader submits and waits first.
            device.Copy(copy, 0, dst, 0, slot * experts);
            Assert.Throws<InvalidOperationException>(() => device.Upload(dst, new byte[16].AsSpan()));
            byte[] second = Fill();
            for (int e = 0; e < experts; e++)
            {
                uploader.Upload(dst.Slice((ulong)e * slot, slot), Expert(e));
            }
            Assert.Equal(second, Slots());
            // The copy recorded before the second upload saw the first contents.
            device.Flush("test");
            byte[] copied = device.Readback<byte>(copy, (int)(3 * matrix));
            Assert.Equal(first.AsSpan(0, (int)(3 * matrix)).ToArray(), copied);
        }
        finally
        {
            NativeMemory.AlignedFree(host);
        }
    }

    [SkippableFact]
    public void TheDirectCandidatePassesItsCheck()
    {
        GpuDevice device = RequireUma();
        CheckResult r = new WeightBufferSelector().Check(new CalibrationContext(device), WeightBufferSelector.Direct);
        output.WriteLine($"{WeightBuffers.DirectKind(device.Caps)} on {device.AdapterName}: error {r.Error:E2} {r.Reason}");
        Assert.True(r.Passed, r.Reason);
    }
}

/// <summary><see cref="DirectWeightChecks"/> on the hardware GPU (the RX 6800 is not UMA: the uploader checks only).</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class DirectWeightGpuTests(GpuFixture gpu, ITestOutputHelper output) : DirectWeightChecks(gpu, output);

/// <summary><see cref="DirectWeightChecks"/> on WARP (UMA, cache coherent; <see cref="TestSupport.WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class DirectWeightWarpTests(WarpFixture gpu, ITestOutputHelper output) : DirectWeightChecks(gpu, output);
