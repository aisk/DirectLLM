using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Vortice.Direct3D12;

namespace DirectLLM.Tests;

/// <summary>Compiling the candidates' kernels ahead (in parallel, longest first, only what has work left) and the
/// lifetime of a selector's timed workload.</summary>
[Collection(KernelSelectionHarness.Collection)]
public class KernelPrecompileTests : KernelSelectionHarness
{
    [Fact]
    public void EveryCandidatesKernelsCompileInParallelIntoTheCache()
    {
        var compiler = new ShaderCompiler(cacheDirectory: _dir);
        KernelSpec[] specs = KernelSelectors.All
            .SelectMany(s => s.Candidates.SelectMany(c => s.Kernels(Rx6800, c))).ToArray();
        Assert.NotEmpty(specs);
        int compiled = compiler.Precompile(specs, threads: 4);
        Assert.Equal(specs.Distinct().Count(), compiled);
        Assert.Equal(0, compiler.Precompile(specs, threads: 4)); // all cached now
        foreach (KernelSpec k in specs)
        {
            Assert.True(compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines).FromCache);
        }
    }

    [Fact]
    public void APrecompileSkipsKernelsThatCannotCompile()
    {
        var compiler = new ShaderCompiler(cacheDirectory: _dir);
        KernelSpec good = KernelSelectors.All.SelectMany(s => s.Candidates.SelectMany(c => s.Kernels(Rx6800, c)))
            .OrderBy(k => k.CompileCost).First();
        Assert.Equal(1, compiler.Precompile([new KernelSpec("no-such-kernel.hlsl"), good], threads: 2));
        Assert.True(compiler.CompileShader(good.File, good.EntryPoint, good.Profile, good.Defines).FromCache);
        Assert.Throws<FileNotFoundException>(() => compiler.CompileShader("no-such-kernel.hlsl"));
    }

    [Fact]
    public void PrecompileStartsWithTheLongestKernels()
    {
        // The 128 x 128 fp32 GEMM tiles compile about 3x longer than a 64 x 64 one, the attention tiles about 2x.
        KernelSpec[] specs = KernelSelectors.All.SelectMany(s => s.Candidates.SelectMany(c => s.Kernels(Rx6800, c)))
            .Distinct().OrderByDescending(k => k.CompileCost).ToArray();
        Assert.Equal("gemm.hlsl", specs[0].File);
        Assert.Equal("128", specs[0].Defines!["BM"]);
        Assert.True(specs[^1].CompileCost <= 1);
        // The cost is not part of a kernel's identity.
        Assert.Equal(new KernelSpec("x.hlsl"), new KernelSpec("x.hlsl", CompileCost: 4));
    }

    [Fact]
    public void OnlySelectorsWithWorkLeftAreCompiledAhead()
    {
        static KernelSpec Spec(string id, string c) => new($"{id}.hlsl", new Dictionary<string, string> { ["C"] = c });
        Fake Make(string id, string version = "1") => new(id, ["a", "b", "c"])
        {
            KernelsFn = c => [Spec(id, c)],
            GateFn = c => c == "c" ? "no" : null,
            CheckFn = c => c == "b" && id == "s1" ? CheckResult.Within(1, 1e-5, "x") : new CheckResult(true, 0, null),
            VersionText = version,
        };
        Fake s1 = Make("s1"), s2 = Make("s2");
        // Nothing measured yet: every runnable candidate (c is gated).
        Assert.Equal([Spec("s1", "a"), Spec("s1", "b"), Spec("s2", "a"), Spec("s2", "b")],
            KernelCalibration.KernelsToCompile(Rx6800, [s1, s2], null, StampOf));
        GpuCalibration f = Run(new KernelCalibration.Request(), s1, s2);
        Assert.Empty(KernelCalibration.KernelsToCompile(Rx6800, [s1, s2], f, StampOf));
        // A changed selector compiles again, without its rejected candidates; a pending one too.
        Fake s1Changed = Make("s1", "2");
        f.Selector("s2")!.State = SelectorState.Checked;
        Assert.Equal([Spec("s1", "a"), Spec("s2", "a"), Spec("s2", "b")],
            KernelCalibration.KernelsToCompile(Rx6800, [s1Changed, s2], f, StampOf).ToArray()
                .Where(k => k.File != "s1.hlsl" || k.Defines!["C"] != "b"));
        Assert.Contains(Spec("s1", "b"), KernelCalibration.KernelsToCompile(Rx6800, [s1Changed], null, StampOf));
        Assert.DoesNotContain(Spec("s1", "b"), KernelCalibration.KernelsToCompile(Rx6800, [s1Changed], f, StampOf));
    }

    /// <summary>Records when it is made and disposed.</summary>
    private sealed class Tracked(string name, List<string> log) : IDisposable
    {
        public string Name { get; } = Track(name, log);

        private static string Track(string name, List<string> log)
        {
            log.Add("make " + name);
            return name;
        }

        public void Dispose() => log.Add("dispose " + Name);
    }

    [Fact]
    public void AWorkloadIsBuiltOncePerSelectorAndReleasedBeforeTheNext()
    {
        var log = new List<string>();
        Fake Make(string id) => new(id, ["a", "b", "c"])
        {
            OnMeasure = context => Assert.Equal(id, context.Shared(id, () => new Tracked(id, log)).Name),
        };
        Fake s1 = Make("s1"), s2 = Make("s2");
        Run(new KernelCalibration.Request(), s1, s2);
        // a, b, c, then the prior (b) again and the safe candidate (a) again: one workload for the five.
        Assert.Equal(5, s1.Timed.Count);
        Assert.Equal(["make s1", "dispose s1", "make s2", "dispose s2"], log);
    }
}
