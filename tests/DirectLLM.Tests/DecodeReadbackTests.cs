using System.Collections.Concurrent;
using DirectLLM.Adapters;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using SharpGen.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>How a mapped MoE decode layer's routing reaches the CPU (selector <c>decode-readback</c>), without a device:
/// the choice, the debug key and the layout.</summary>
public class DecodeReadbackSelectionTests
{
    private static readonly DeviceCaps Discrete = new() { AdapterName = "x", VendorId = 0x1002, DeviceId = 0x73BF };
    private static readonly DeviceCaps Software = Discrete with { Software = true, Uma = true, CacheCoherentUma = true };

    private static KernelChoice Resolve(DeviceCaps caps, DebugOptions debug, KernelFile? cache = null) =>
        KernelChoices.Resolve(caps, "x", "x", debug, cache, s => KernelSelectors.Stamp(s), [new DecodeReadbackSelector()])
            .Choices[0];

    private static KernelFile Measured(string chosen)
    {
        var s = new DecodeReadbackSelector();
        var rec = new SelectorRecord
        {
            Stamp = KernelSelectors.Stamp(s), State = SelectorState.Measured, Prior = DecodeReadbackSelector.Copies, Chosen = chosen,
        };
        foreach (string c in s.Candidates)
        {
            rec.Get(c).Status = c == chosen ? CandidateStatus.Chosen : CandidateStatus.Measured;
        }
        var file = new KernelFile { Key = "x" };
        file.Selectors[s.Id] = rec;
        return file;
    }

    [Fact]
    public void CopiesUntilTheDirectPathIsMeasured()
    {
        foreach (DeviceCaps caps in new[] { Discrete, Software, Discrete with { VendorId = 0x10DE }, Discrete with { VendorId = 0x8086, Uma = true } })
        {
            Assert.Equal(DecodeReadbackSelector.Copies, Resolve(caps, new DebugOptions()).Candidate);
        }
        KernelChoice measured = Resolve(Discrete, new DebugOptions(), Measured(DecodeReadbackSelector.Direct));
        Assert.Equal((DecodeReadbackSelector.Direct, ChoiceSource.Measured), (measured.Candidate, measured.Source));
        // kernel=default is what the engine did before; a software adapter never takes the direct path by itself.
        Assert.Equal(DecodeReadbackSelector.Copies,
            Resolve(Discrete, DebugKeys.Apply(["kernel=default"]), Measured(DecodeReadbackSelector.Direct)).Candidate);
        Assert.Equal(DecodeReadbackSelector.Copies,
            Resolve(Software, new DebugOptions(), Measured(DecodeReadbackSelector.Direct)).Candidate);
        // Nor does an integrated GPU that does not snoop the CPU's caches; one that does may.
        DeviceCaps integrated = Discrete with { Uma = true };
        Assert.Equal(DecodeReadbackSelector.Copies,
            Resolve(integrated, new DebugOptions(), Measured(DecodeReadbackSelector.Direct)).Candidate);
        Assert.Equal(DecodeReadbackSelector.Direct, Resolve(integrated with { CacheCoherentUma = true }, new DebugOptions(),
            Measured(DecodeReadbackSelector.Direct)).Candidate);
    }

    [Fact]
    public void ARejectedDirectPathLeavesTheCopies()
    {
        KernelFile f = Measured(DecodeReadbackSelector.Direct);
        f.Selectors[DecodeReadbackSelector.SelectorId].Get(DecodeReadbackSelector.Direct).Status = CandidateStatus.Rejected;
        Assert.Equal(DecodeReadbackSelector.Copies, Resolve(Discrete, new DebugOptions(), f).Candidate);
    }

    [Fact]
    public void TheDebugKeyForcesAPathOnAnyAdapter()
    {
        Assert.Empty(DebugKeys.Apply(["decode-readback=auto"]).Kernels);
        Assert.Equal([new KernelForce("decode-readback", "direct")], DebugKeys.Apply(["decode-readback=direct"]).Kernels);
        // The last one wins, and auto takes a force back without touching the other selectors'.
        Assert.Equal([new KernelForce("gdn-lanes", "lanes8"), new KernelForce("decode-readback", "copies")],
            DebugKeys.Apply(["decode-readback=direct", "kernel=gdn-lanes:lanes8", "decode-readback=copies"]).Kernels);
        Assert.Equal([new KernelForce("gdn-lanes", "lanes8")],
            DebugKeys.Apply(["kernel=decode-readback:direct", "kernel=gdn-lanes:lanes8", "decode-readback=auto"]).Kernels);
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(["decode-readback=packed"]));
        foreach (DeviceCaps caps in new[] { Discrete, Software, Discrete with { Uma = true } })
        {
            KernelChoice c = Resolve(caps, DebugKeys.Apply(["decode-readback=direct"]));
            Assert.Equal((DecodeReadbackSelector.Direct, ChoiceSource.Forced), (c.Candidate, c.Source));
        }
        KernelPaths paths = KernelPaths.Defaults(Discrete);
        Assert.Equal(DecodeReadbackPath.Copies, paths.DecodeReadback);
        Assert.Equal(DecodeReadbackPath.Direct,
            new DecodeReadbackSelector().Apply(paths, Discrete, DecodeReadbackSelector.Direct).DecodeReadback);
    }

    /// <summary>A safe candidate that fails its check takes the GPU away, so the copies, which decode always used, have
    /// nothing that can fail: not even a device is touched.</summary>
    [Fact]
    public void TheCopiesCannotFailTheirCheck() =>
        Assert.True(new DecodeReadbackSelector().Check(new CalibrationContext(null), DecodeReadbackSelector.Copies).Passed);

    /// <summary>Only a driver that does not take the buffer is worth remembering for the adapter; memory that is short now
    /// is not.</summary>
    [Fact]
    public void OnlyARefusalOfTheDriverIsRememberedForTheAdapter()
    {
        static Exception Failed(int hresult) => new OutOfVideoMemoryException("x", new SharpGenException(new Result(hresult)));
        Assert.True(MoeReadback.RefusedByDriver(Failed(unchecked((int)0x80070057)))); // E_INVALIDARG
        Assert.False(MoeReadback.RefusedByDriver(Failed(unchecked((int)0x8007000E)))); // E_OUTOFMEMORY
        Assert.False(MoeReadback.RefusedByDriver(Failed(unchecked((int)0x800705AF)))); // the commit limit
        Assert.False(MoeReadback.RefusedByDriver(new OutOfVideoMemoryException("x")));
        Assert.False(MoeReadback.RefusedByDriver(new InvalidOperationException("x")));
    }

    /// <summary>Only decode that maps the ids on the GPU and leaves the misses to the CPU has the readback.</summary>
    [Fact]
    public void OnlyMappedDecodeReadsBackDirectly()
    {
        var mapped = new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 };
        Assert.True(mapped.MapsDecode);
        Assert.False((mapped with { Mode = ExpertMode.Resident }).MapsDecode);
        Assert.False((mapped with { Mode = ExpertMode.Cpu, PrefillCacheSlots = 64 }).MapsDecode);
        Assert.False((mapped with { DecodeMissPolicy = ExpertMissPolicy.Upload }).MapsDecode);
        Assert.False((mapped with { DecodeBound = DecodeBound.Hit }).MapsDecode);
    }

    /// <summary>Both forms of the slot map's shader compile to the bindings their dispatches give them.</summary>
    [Fact]
    public void TheShadersBindingsAreTheDispatches()
    {
        var compiler = new ShaderCompiler(cacheDirectory: "");
        CompiledShader map = compiler.CompileShader("moe_map.hlsl");
        Assert.Equal((2, 2, 1), (map.ConstantCount, map.SrvCount, map.UavCount));
        KernelSpec spec = GpuKernels.MoeMapReadbackSpec;
        CompiledShader readback = compiler.CompileShader(spec.File, spec.EntryPoint, spec.Profile, spec.Defines);
        Assert.Equal((13, 6, 2), (readback.ConstantCount, readback.SrvCount, readback.UavCount));
    }

    /// <summary>The parts of the layout do not overlap, for the batches of the direct path (up to 4 rows) and the copies'
    /// largest.</summary>
    [Theory]
    [InlineData(1, 8, 2048, 48, 2048)]
    [InlineData(4, 8, 2048, 40, 8192)]
    [InlineData(3, 5, 516, 6, 2048)]
    [InlineData(512, 8, 2048, 48, 2048)]
    public void TheLayoutsPartsAreApart(int rows, int k, int embedding, int layers, int residual)
    {
        PartsAreApart(MoeReadbackLayout.For(rows * k, rows, embedding, layers, residual), rows, k, embedding, layers, residual);
        MoeReadbackLayout sequenced = MoeReadbackLayout.For(rows * k, rows, embedding, layers, residual, sequenced: true);
        PartsAreApart(sequenced, rows, k, embedding, layers, residual);
        // The sequence words: byte 0 and the tail, outside every part.
        Assert.True(sequenced.Ids >= 4);
        Assert.Equal(0ul, sequenced.Tail % 4);
        Assert.True(sequenced.Hidden + (ulong)residual * 4 <= sequenced.Tail && sequenced.Tail + 4 <= sequenced.Size);
    }

    private static void PartsAreApart(MoeReadbackLayout at, int rows, int k, int embedding, int layers, int residual)
    {
        ulong pairs = (ulong)(rows * k) * 4;
        (ulong From, ulong Bytes)[] parts =
        [
            (at.Ids, pairs), (at.Weights, pairs), (at.Norm, (ulong)rows * (ulong)embedding * 4), (at.Table, pairs),
            (at.Status, (ulong)layers * 4), (at.Hidden, (ulong)residual * 4),
        ];
        for (int i = 0; i < parts.Length; i++)
        {
            Assert.Equal(0ul, parts[i].From % 4);
            Assert.True(parts[i].From + parts[i].Bytes <= (i + 1 < parts.Length ? parts[i + 1].From : at.Size));
        }
    }
}

/// <summary>The direct decode readback against the copies on a device: the known-answer check, the engine's logits and
/// routing bit for bit over decode and verify batches, LoRA experts, non-finite router logits, and a driver that refuses
/// the buffer. No background uploads, so which experts the CPU computes does not depend on when an upload lands.</summary>
public abstract class DecodeReadbackChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private static KernelForce Force(string candidate) => new(DecodeReadbackSelector.SelectorId, candidate);

    [SkippableTheory]
    [InlineData(DecodeReadbackSelector.Copies)]
    [InlineData(DecodeReadbackSelector.Direct)]
    public void ThePathsBringEveryByte(string candidate)
    {
        GpuDevice device = fixture.Require();
        Assert.Null(MoeReadback.Verify(new GpuKernels(device), DecodeReadbackSelector.ToPath(candidate)));
    }

    private sealed record Run(float[] Logits, List<RouteBatchEvent> Batches, List<string> Log, bool Direct);

    /// <summary>A prompt, decode steps, verify batches of 2 to 4 rows and decode steps again, through the model as a
    /// session runs it, with an expert cache too small for the experts.</summary>
    private Run Decode(string model, string candidate, int slots, LoraSpec? adapter = null)
    {
        using var dir = new TempDir();
        string path = dir["engine.dlrt"];
        var log = new List<string>();
        var all = new List<float>();
        bool direct;
        using (Engine engine = Engine.Load(model, new EngineOptions
        {
            Context = 256,
            Device = ComputeDevice.Gpu,
            AdapterIndex = fixture.AdapterIndex,
            Log = log.Add,
            PrefixCacheBytes = 0,
            PreloadHotExperts = false,
            Adapters = adapter is { } a ? [a] : [],
            Debug = new DebugOptions
            {
                RouteTrace = path, PrefillBatch = 32, ExpertMode = ExpertMode.Cache, MaxExpertSlots = slots, DecodeUploads = 0,
                Kernels = [Force(candidate)], MemoryGovernor = false,
            },
        }))
        {
            using EngineGate.Releaser held = engine.Gate.Enter();
            Transformer m = engine.Model;
            direct = log.Any(l => l.Contains("(decode-readback direct)"));
            using KvCache kv = m.CreateKvCache(256);
            var rng = new Random(19);
            int vocab = engine.Config.VocabSize;
            void Forward(int tokens, bool decode)
            {
                int[] ids = Enumerable.Range(0, tokens).Select(_ => rng.Next(0, 256)).ToArray();
                var logits = new float[(decode ? tokens : 1) * vocab];
                m.ForwardInto(ids, kv, logits, allLogits: decode, decode: decode);
                all.AddRange(logits);
            }
            Forward(40, decode: false);
            for (int i = 0; i < 12; i++)
            {
                Forward(1, decode: true);
            }
            for (int i = 0; i < 6; i++)
            {
                Forward(2 + i % 3, decode: true);
            }
            for (int i = 0; i < 6; i++)
            {
                Forward(1, decode: true);
            }
        }
        return new Run([.. all], RouteTraceReader.Read(path).Events.OfType<RouteBatchEvent>().ToList(), log, direct);
    }

    private static readonly ConcurrentDictionary<(Type, string, int), Run> CopiesRuns = new();

    /// <summary>The reference run with the copies, once per device, model and cache size (a run takes WARP most of a
    /// minute).</summary>
    private Run Copies(string model, int slots) =>
        CopiesRuns.GetOrAdd((GetType(), model, slots), _ => Decode(model, DecodeReadbackSelector.Copies, slots));

    private void AssertSame(Run copies, Run other)
    {
        Assert.Equal(copies.Logits.Length, other.Logits.Length);
        int differ = copies.Logits.Zip(other.Logits).Count(p =>
            BitConverter.SingleToInt32Bits(p.First) != BitConverter.SingleToInt32Bits(p.Second));
        Assert.True(differ == 0, $"{differ} of {copies.Logits.Length} logits differ");
        // The routing, what the GPU computed of it, and what the warmer predicted from the residual read back.
        Assert.Equal(copies.Batches.Count, other.Batches.Count);
        foreach ((RouteBatchEvent a, RouteBatchEvent b) in copies.Batches.Zip(other.Batches))
        {
            Assert.Equal((a.Phase, a.Layer, a.Rows, a.Flags), (b.Phase, b.Layer, b.Rows, b.Flags));
            Assert.Equal(a.Ids, b.Ids);
            Assert.Equal(a.Weights, b.Weights);
            Assert.Equal(a.Decisions, b.Decisions);
            Assert.Equal(a.Predicted, b.Predicted);
        }
        List<RouteBatchEvent> mapped = copies.Batches.Where(b => b.Has(RouteBatchFlags.Mapped)).ToList();
        output.WriteLine($"{copies.Batches.Count} batches, {mapped.Count} mapped, " +
            $"{mapped.Sum(b => b.Decisions!.Count(d => d == RouteDecision.Cpu))} pairs on the CPU, " +
            $"{mapped.Sum(b => b.Predicted.Length)} predictions");
        Assert.Equal([1, 2, 3, 4], mapped.Select(b => b.Rows).Distinct().Order());
        Assert.Contains(mapped, b => b.Decisions!.Contains(RouteDecision.Cpu));
        Assert.Contains(mapped, b => b.Decisions!.Contains(RouteDecision.Hit));
        Assert.True(mapped.Sum(b => b.Predicted.Length) > 0, "the warmer predicted nothing: the residual was not compared");
    }

    /// <summary>"qwen4" is the tiny random Qwen4 (four residual streams read back), which needs the test models.</summary>
    [SkippableTheory]
    [InlineData("qwen3moe", 200)]
    [InlineData("qwen3moe", 72)]
    [InlineData("qwen35moe", 40)]
    [InlineData("qwen4", 16)]
    public void DirectGivesTheLogitsAndRoutingOfCopies(string name, int slots)
    {
        GpuDevice device = fixture.Require();
        Skip.If(device.Caps.Software && slots == 200, "the larger cache takes WARP two minutes and adds hits only");
        string model = name switch
        {
            "qwen3moe" => SyntheticModels.Qwen3Moe,
            "qwen35moe" => SyntheticModels.Qwen35Moe,
            _ => TestModels.Require(TestModels.Qwen4Wide),
        };
        Run copies = Copies(model, slots);
        Run direct = Decode(model, DecodeReadbackSelector.Direct, slots);
        Assert.Equal((false, true), (copies.Direct, direct.Direct));
        AssertSame(copies, direct);
    }

    [SkippableFact]
    public void DirectGivesTheLogitsOfCopiesWithLoraExperts()
    {
        fixture.Require();
        LoraCase c = LoraCase.Get("qwen35moe", lattice: true);
        var adapter = new LoraSpec(c.Adapter, c.Scale);
        Run copies = Decode(c.Model, DecodeReadbackSelector.Copies, 40, adapter);
        Run direct = Decode(c.Model, DecodeReadbackSelector.Direct, 40, adapter);
        Assert.True(direct.Direct);
        AssertSame(copies, direct);
        Assert.NotEqual(copies.Logits, Copies(c.Model, 40).Logits); // the adapter acts
    }

    /// <summary>A driver that refuses the buffer: the load says so once, and decode copies.</summary>
    [SkippableFact]
    public void ARefusedBufferFallsBackToCopies()
    {
        fixture.Require();
        Run copies = Copies(SyntheticModels.Qwen35Moe, 40);
        MoeReadback.RefuseDirectForTest.Value =
            new OutOfVideoMemoryException("refused for the test", new SharpGenException(Result.InvalidArg));
        try
        {
            Run refused = Decode(SyntheticModels.Qwen35Moe, DecodeReadbackSelector.Direct, 40);
            Assert.False(refused.Direct);
            AssertSame(copies, refused);
            Assert.Contains("refused for the test", Assert.Single(refused.Log, l => l.Contains("copies the routing back")));
            // The calibration's check rejects the candidate instead of failing.
            CheckResult r = new DecodeReadbackSelector().Check(new CalibrationContext(fixture.Require()), DecodeReadbackSelector.Direct);
            Assert.False(r.Passed);
            Assert.Contains("refused for the test", r.Reason);
            // No memory just now is no verdict on the adapter: the check throws, and a later load tries again.
            MoeReadback.RefuseDirectForTest.Value = new OutOfVideoMemoryException("short of memory");
            Assert.Throws<OutOfVideoMemoryException>(() => new DecodeReadbackSelector().Check(
                new CalibrationContext(fixture.Require()), DecodeReadbackSelector.Direct));
        }
        finally
        {
            MoeReadback.RefuseDirectForTest.Value = null;
        }
        Assert.DoesNotContain(copies.Log, l => l.Contains("decode-readback direct"));
    }

    /// <summary>A readback that does not reach the CPU, in a decode step and in a verify step: the batch is read again
    /// through copies, so the output is right, the session says so once and copies from there on.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(4 * 13 + 2)] // the second verify step, of 3 rows, of a model with 4 layers
    public void ALostReadbackIsReadAgainAndTheSessionCopies(int batch)
    {
        fixture.Require();
        Run copies = Copies(SyntheticModels.Qwen35Moe, 40);
        MoeReadback.StaleAtForTest.Value = batch;
        try
        {
            Run lost = Decode(SyntheticModels.Qwen35Moe, DecodeReadbackSelector.Direct, 40);
            Assert.True(lost.Direct);
            Assert.Single(lost.Log, l => l.Contains("copies the routing back from here on"));
            AssertSame(copies, lost);
        }
        finally
        {
            MoeReadback.StaleAtForTest.Value = 0;
        }
    }

    /// <summary>The key on a load whose decode maps nothing: said once.</summary>
    [SkippableFact]
    public void AForcedDirectPathWithoutMappedDecodeSaysSo()
    {
        fixture.Require();
        var log = new List<string>();
        using Engine engine = Engine.Load(SyntheticModels.Qwen3Moe, new EngineOptions
        {
            Context = 256, Device = ComputeDevice.Gpu, AdapterIndex = fixture.AdapterIndex, Log = log.Add, PrefixCacheBytes = 0,
            PreloadHotExperts = false,
            Debug = new DebugOptions
            {
                ExpertMode = ExpertMode.Cache, MaxExpertSlots = 72, DecodeMissPolicy = ExpertMissPolicy.Upload,
                Kernels = [Force(DecodeReadbackSelector.Direct)], MemoryGovernor = false,
            },
        });
        Assert.Single(log, l => l.Contains("decode-readback=direct has no effect here"));
    }

    /// <summary>A NaN router logit fails the forward through the status word the shader wrote, and the next forward of the
    /// same layer works.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    public void NonFiniteRouterLogitsFailTheForwardOnce(int rows)
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 4);
        KernelPaths paths = KernelPaths.Defaults(device.Caps) with { DecodeReadback = DecodeReadbackPath.Direct };
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false, paths: paths);
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 }, gpuLayers: 2);
        Assert.NotNull(shared.Direct);
        using var block = GpuPreNormBlock.Moe(gpu, shared, f, 1);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default, Decode: true);
        for (int round = 0; round < 2; round++)
        {
            var e = Assert.Throws<NonFiniteRouterLogitsException>(() =>
                block.Run(RandomHidden(rows, c.EmbeddingLength, 1, nanAt: 5), ctx));
            Assert.Equal(1, e.Layer);
            gpu.AbortForward();
            HiddenState good = RandomHidden(rows, c.EmbeddingLength, 2);
            block.Run(good, ctx);
            gpu.CompleteBatch();
            Assert.All(good.Span.ToArray(), v => Assert.True(float.IsFinite(v)));
        }
    }

    /// <summary>Both paths on a device of its own: the check, the calibration's workload, and decode and verify steps over
    /// the slot cache. Under DLLM_D3D12_DEBUG=1 the debug layer must not object to any of it.</summary>
    [SkippableTheory]
    [InlineData(DecodeReadbackSelector.Copies)]
    [InlineData(DecodeReadbackSelector.Direct)]
    public void TheDebugLayerHasNothingToSay(string candidate)
    {
        fixture.RequireAdapter();
        var messages = new List<string>();
        using (var device = new GpuDevice(new GpuDeviceOptions
        {
            AdapterIndex = fixture.AdapterIndex ?? -1, DebugLayer = TestEnvironment.D3D12Debug, DebugMessages = messages.Add,
        }))
        {
            Assert.True(device.DebugLayerActive || !TestEnvironment.D3D12Debug,
                "the D3D12 debug layer is not installed (Windows optional feature Graphics Tools)");
            var selector = new DecodeReadbackSelector();
            var context = new CalibrationContext(device);
            Assert.True(selector.Check(context, candidate).Passed);
            Assert.Null(MoeReadback.Verify(new GpuKernels(device), DecodeReadbackSelector.ToPath(candidate)));
            double seconds = selector.Measure(context, candidate);
            context.ReleaseShared();
            output.WriteLine($"{candidate} on {device.AdapterName}: {seconds * 1e6:F1} us a layer");
            Assert.True(seconds > 0);

            using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
            ModelConfig c = ModelArchitectures.ReadConfig(f);
            using var cpu = new CpuBackend(c, 4);
            KernelPaths paths = KernelPaths.Defaults(device.Caps) with { DecodeReadback = DecodeReadbackSelector.ToPath(candidate) };
            using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false, paths: paths);
            using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 }, gpuLayers: 3);
            Assert.Equal(candidate == DecodeReadbackSelector.Direct, shared.Direct is not null);
            GpuPreNormBlock[] blocks = [.. Enumerable.Range(0, 3).Select(l => GpuPreNormBlock.Moe(gpu, shared, f, l))];
            using var kv = new KvCache([], 0);
            for (int step = 0; step < 12; step++)
            {
                HiddenState h = RandomHidden(1 + step % 4, c.EmbeddingLength, step);
                foreach (GpuPreNormBlock b in blocks)
                {
                    b.Run(h, new BlockContext(0, kv, default, Decode: true));
                }
                gpu.CompleteBatch();
                Assert.All(h.Span.ToArray(), v => Assert.True(float.IsFinite(v)));
            }
            device.Flush();
            foreach (GpuPreNormBlock b in blocks)
            {
                b.Dispose();
            }
        }
        messages.ForEach(output.WriteLine);
        Assert.DoesNotContain(messages, m => m.StartsWith("D3D12 Error", StringComparison.Ordinal) ||
            m.StartsWith("D3D12 Corruption", StringComparison.Ordinal));
    }
}

/// <summary><see cref="DecodeReadbackChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class DecodeReadbackGpuTests(GpuFixture fixture, ITestOutputHelper output) : DecodeReadbackChecks(fixture, output);

/// <summary><see cref="DecodeReadbackChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class DecodeReadbackWarpTests(WarpFixture fixture, ITestOutputHelper output) : DecodeReadbackChecks(fixture, output);
