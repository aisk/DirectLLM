using System.Text;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The typed exceptions a load and a forward pass throw for what a host should explain rather than print as a
/// crash: an unsupported model (and why), a vision encoder the model cannot take, a plan that does not fit, a full
/// context. Their messages name no command-line flag.</summary>
[Collection("gpu")]
public class EngineErrorTests(GpuFixture gpu)
{
    private static EngineOptions Cpu => new() { Device = ComputeDevice.Cpu, Context = 64, Threads = 2, Log = _ => { } };

    private static string TempFile(byte[] bytes)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dllm-error-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static void NamesNoFlag(Exception e) => Assert.DoesNotContain("--", e.Message, StringComparison.Ordinal);

    [Fact]
    public void AFileThatIsNotAModelIsUnsupported()
    {
        string path = TempFile(Encoding.ASCII.GetBytes("this is not a GGUF file, just some text long enough to read"));
        try
        {
            var e = Assert.Throws<UnsupportedModelException>(() => Engine.Load(path, Cpu));
            Assert.Equal(UnsupportedModelReason.File, e.Reason);
            Assert.IsType<InvalidDataException>(e.InnerException);
            Assert.StartsWith(Path.GetFileName(path), e.Message, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void AnUnknownArchitectureIsUnsupported()
    {
        // The synthetic Qwen3 renamed: general.architecture and every qwen3.* key become gemm9.
        byte[] bytes = File.ReadAllBytes(SyntheticModels.Qwen3);
        byte[] from = Encoding.ASCII.GetBytes("qwen3"), to = Encoding.ASCII.GetBytes("gemm9");
        for (int i = bytes.AsSpan().IndexOf(from); i >= 0;)
        {
            to.CopyTo(bytes, i);
            int next = bytes.AsSpan(i + 1).IndexOf(from);
            i = next < 0 ? -1 : i + 1 + next;
        }
        string path = TempFile(bytes);
        try
        {
            var e = Assert.Throws<UnsupportedModelException>(() => Engine.Load(path, Cpu));
            Assert.Equal(UnsupportedModelReason.Architecture, e.Reason);
            Assert.Null(e.Device);
            Assert.Contains("'gemm9'", e.Message, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void AVisionEncoderForATextModelIsRefused()
    {
        var e = Assert.Throws<VisionUnavailableException>(() =>
            Engine.Load(SyntheticModels.Qwen3, Cpu with { Mmproj = "mmproj.gguf" }));
        Assert.Equal(VisionUnavailableReason.TextOnlyModel, e.Reason);
        Assert.False(e.NeedsMmproj);
        NamesNoFlag(e);
    }

    [Fact]
    public void AFullContextIsAContextOverflow()
    {
        using Engine engine = Engine.Load(SyntheticModels.Qwen3, Cpu with { Context = 16 });
        using Session s = engine.CreateSession();
        s.Eval(Enumerable.Repeat(1, 12).ToArray());
        Assert.Throws<ContextOverflowException>(() => s.Eval(Enumerable.Repeat(1, 8).ToArray()));
    }

    /// <summary>A library load writes no prefix cache to disk unless it names the folder.</summary>
    [Fact]
    public void WithoutAFolderThereIsNoDiskTier()
    {
        using Engine engine = Engine.Load(SyntheticModels.Qwen3, Cpu with { PrefixCacheBytes = 64L << 20 });
        Assert.NotNull(engine.PrefixCacheStatus);
        Assert.Null(engine.PrefixDiskStatus);
    }

    /// <summary>A forced placement that cannot fit the VRAM limit: the plan's out-of-memory error, typed.</summary>
    [Trait("Category", "Gpu")]
    [SkippableFact]
    public void AForcedPlanThatDoesNotFitIsOutOfMemory()
    {
        gpu.Require();
        var e = Assert.Throws<ModelOutOfMemoryException>(() => Engine.Load(SyntheticModels.Qwen3, Cpu with
        {
            Device = ComputeDevice.Gpu,
            VramLimit = 1 << 20,
            Tuning = new TuningOptions { GpuLayers = 2 },
        }));
        Assert.Equal(MemoryKind.Video, e.Memory);
        Assert.IsType<Gpu.OutOfVideoMemoryException>(e.InnerException);
        NamesNoFlag(e);
    }
}
