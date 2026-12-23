using System.Diagnostics;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Teacher-forced per-position comparison with llama.cpp: llama-perplexity saves its log-probs
/// (--kl-divergence-base) for the second half of each chunk; we evaluate the same tokens and compare.
/// The reference file is generated on first use and cached in the temp directory.</summary>
[Trait("Category", "Model")]
public class ParityTests(ITestOutputHelper output)
{
    private static readonly object ReferenceLock = new();

    /// <summary>Serialized: CPU and GPU parity tests may ask for the same file concurrently. <paramref name="lora"/>:
    /// llama.cpp's <c>--lora-scaled</c> adapters (run from the adapter's folder, as llama.cpp splits FILE:SCALE at
    /// every colon and a drive letter would break it).</summary>
    internal static string ReferenceFile(string model, int ctx, int chunks, string? corpus = null,
        IReadOnlyList<(string Path, float Scale)>? lora = null)
    {
        lock (ReferenceLock)
        {
            return ReferenceFileLocked(model, ctx, chunks, corpus, lora ?? []);
        }
    }

    private static string ReferenceFileLocked(string model, int ctx, int chunks, string? corpus,
        IReadOnlyList<(string Path, float Scale)> lora)
    {
        string perplexity = TestModels.RequireTool("llama-perplexity.exe");
        corpus ??= TestModels.DataFile("parity_corpus.txt"); // excerpt of the llama.cpp README
        string dir = Path.Combine(Path.GetTempPath(), "dllm-parity");
        Directory.CreateDirectory(dir);
        // The model's size and write time in the key: a regenerated model (tools\gen-test-models.ps1) gets new references.
        var m = new FileInfo(model);
        string adapters = string.Concat(lora.Select(l =>
            $"-lora-{Path.GetFileNameWithoutExtension(l.Path)}-{new FileInfo(l.Path).Length:x}-{l.Scale.ToString(System.Globalization.CultureInfo.InvariantCulture)}"));
        string file = Path.Combine(dir, $"{Path.GetFileNameWithoutExtension(model)}-{m.Length:x}-{m.LastWriteTimeUtc.Ticks:x}" +
            $"-c{ctx}-n{chunks}-{new FileInfo(corpus).Length}{adapters}.bin");
        if (!File.Exists(file))
        {
            var psi = new ProcessStartInfo(perplexity)
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
            };
            foreach (string a in new[] { "-m", model, "-f", corpus, "-c", ctx.ToString(), "-b", ctx.ToString(), "--chunks", chunks.ToString(), "--kl-divergence-base", file + ".tmp" })
            {
                psi.ArgumentList.Add(a);
            }
            if (lora.Count > 0)
            {
                Assert.True(lora.Select(l => Path.GetDirectoryName(Path.GetFullPath(l.Path))).Distinct().Count() == 1,
                    "the adapters must share a folder");
                psi.WorkingDirectory = Path.GetDirectoryName(Path.GetFullPath(lora[0].Path))!;
                psi.ArgumentList.Add("--lora-scaled");
                psi.ArgumentList.Add(string.Join(",", lora.Select(l =>
                    $"{Path.GetFileName(l.Path)}:{l.Scale.ToString(System.Globalization.CultureInfo.InvariantCulture)}")));
            }
            using Process p = Process.Start(psi)!;
            Task<string> err = p.StandardError.ReadToEndAsync();
            p.StandardOutput.ReadToEnd();
            p.WaitForExit();
            Assert.True(p.ExitCode == 0, $"llama-perplexity failed: {err.Result}");
            // Too short a text: it writes the header, logs an error and still exits with 0.
            Assert.True(new FileInfo(file + ".tmp").Length > 16, $"llama-perplexity wrote no logits: {err.Result}");
            File.Move(file + ".tmp", file, overwrite: true);
        }
        return file;
    }

    internal static ParityReport Run(ITestOutputHelper output, string model, int ctx, int chunks,
        ComputeDevice backend = ComputeDevice.Cpu, int gpuLayers = -1, Func<EngineOptions, EngineOptions>? configure = null,
        string? corpus = null)
    {
        TestModels.Require(model);
        var reference = new LlamaLogitsFile(ReferenceFile(model, ctx, chunks, corpus));
        var options = new EngineOptions
        {
            Context = ctx,
            Device = backend,
            Log = output.WriteLine,
            Debug = new DebugOptions { GpuLayers = gpuLayers < 0 ? null : gpuLayers, PrefillBatch = ctx },
        };
        using Engine engine = BigEngines.Load(model, configure?.Invoke(options) ?? options);
        if (backend == ComputeDevice.Gpu)
        {
            Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        }
        ParityReport r = LogitsParity.Compare(engine, reference);
        output.WriteLine($"{Path.GetFileName(model)} [{engine.DeviceSummary}]: {r}");
        return r;
    }

    /// <summary><see cref="Run(ITestOutputHelper, string, int, int, ComputeDevice, int, Func{EngineOptions, EngineOptions}?, string?)"/>
    /// on the shared engine of a big model (<see cref="BigEngines.Shared"/>): its context covers <paramref name="ctx"/>,
    /// its prefill batch is 64 where a load of its own would use <paramref name="ctx"/>.</summary>
    internal static ParityReport RunShared(ITestOutputHelper output, string model, int ctx, int chunks, ComputeDevice backend,
        string? corpus = null)
    {
        TestModels.Require(model);
        var reference = new LlamaLogitsFile(ReferenceFile(model, ctx, chunks, corpus));
        Engine engine = BigEngines.Shared(model, backend);
        Assert.Equal(backend, engine.Backend);
        Assert.True(engine.ContextSize >= ctx, $"shared context {engine.ContextSize} < {ctx}");
        ParityReport r = LogitsParity.Compare(engine, reference);
        output.WriteLine($"{Path.GetFileName(model)} [{engine.DeviceSummary}]: {r}");
        return r;
    }

    private ParityReport Run(string model, int ctx, int chunks) => Run(output, model, ctx, chunks);

    /// <summary>Thresholds sit well above the spread llama.cpp shows against itself with flash attention on vs off
    /// (0.6B: mean KL 2e-3, median 3e-4, top-1 99.6%). The CPU path's true top-1 rate is about 97.8% (6120 positions
    /// of another text), and the last bit of one activation function flips near-ties: over 254 positions that alone
    /// moved it between 97.6% and 99.2%. Hence all 7 chunks of the corpus (889 positions, standard deviation 0.5%) and
    /// a bound three standard deviations below the rate; the KL bounds are the tight ones.</summary>
    [SkippableFact]
    public void Qwen3_06B_TeacherForcedLogits()
    {
        ParityReport r = Run(TestModels.Qwen3_06B, 256, 7);
        new ParityBounds(MinTop1: 0.963, MaxMeanKl: 5e-3, MaxMedianKl: 1e-3).Check(r);
    }
}

/// <summary>The slow CPU parity test on the 8B model (the 35B ones run on their shared engine, in
/// BigModelTests.cs). In the gpu collection although it needs no GPU: that collection runs one class at a
/// time, so at most one big model is mapped in the test process.</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Model")]
public class SlowCpuParityTests(ITestOutputHelper output)
{
    /// <summary>About a minute.</summary>
    [SkippableFact]
    public void Qwen3_8B_TeacherForcedLogits()
    {
        Slow.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_8B, 256, 1);
        new ParityBounds(MinTop1: 0.97, MaxMedianKl: 1e-3).Check(r);
    }
}

/// <summary>Teacher-forced parity of the GPU path against llama.cpp: every layer on the GPU, and a GPU prefix with a
/// CPU suffix (the hidden state crosses devices once per forward). The GPU path uses fp32 activations where
/// llama.cpp's CPU path quantizes them (Q8_0/Q8_K), so it is not bit-identical, but stays within the same bounds as
/// the CPU path.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuParityTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(-1)]
    [InlineData(14)]
    public void Qwen3_06B_TeacherForcedLogits(int gpuLayers)
    {
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_06B, 256, 2, ComputeDevice.Gpu, gpuLayers);
        // Top-1 over 254 positions moves by 2 near-ties (97.6-98.4%) with the GEMM's split-K summation order
        // alone, while the KL stays put; the KL bounds are the tight ones.
        new ParityBounds(MinTop1: 0.97, MaxMeanKl: 5e-3, MaxMedianKl: 1e-3).Check(r);
    }

    /// <summary>Slow (generates the llama.cpp reference on first use): set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [SkippableTheory]
    [InlineData(-1)]
    [InlineData(18)]
    public void Qwen3_8B_TeacherForcedLogits(int gpuLayers)
    {
        Slow.Require();
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_8B, 256, 1, ComputeDevice.Gpu, gpuLayers);
        new ParityBounds(MinTop1: 0.97, MaxMedianKl: 1e-3).Check(r);
    }

    /// <summary>Qwen3.5-0.8B (Gated DeltaNet hybrid): every layer on the GPU, and 14 (a mix of DeltaNet and
    /// attention layers) with a CPU suffix. Thresholds of the CPU path (<see cref="Qwen35ModelTests.TeacherForcedLogits"/>).</summary>
    [SkippableTheory]
    [InlineData(-1)]
    [InlineData(14)]
    public void Qwen35_08B_TeacherForcedLogits(int gpuLayers)
    {
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen35_08B, 256, 2, ComputeDevice.Gpu, gpuLayers);
        new ParityBounds(MinTop1: 0.97, MaxMeanKl: 5e-3, MaxMedianKl: 1e-3).Check(r);
    }

    /// <summary>Qwen3.5-9B Q4_K_M (Q5_K matrices, separate attn_qkv / attn_gate, 32 value heads over 16 key
    /// heads). Slow: set DLLM_SLOW_TESTS=1. The top-1 bound is lower than Qwen3-8B's: the CPU path agrees with
    /// llama.cpp on the same 127 positions only to about the same degree (see docs/model-reference.md, "Qwen3.5 parity
    /// against llama.cpp").</summary>
    [Trait("Category", "Slow")]
    [SkippableTheory]
    [InlineData(-1)]
    [InlineData(18)]
    public void Qwen35_9B_TeacherForcedLogits(int gpuLayers)
    {
        Slow.Require();
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen35_9B, 256, 1, ComputeDevice.Gpu, gpuLayers);
        new ParityBounds(MinTop1: 0.94, MaxMedianKl: 1e-3).Check(r);
    }

    /// <summary>Qwen3.5-35B-A3B Q4_K_M (qwen35moe: routed experts plus the gated shared expert) with 20 GPU layers and
    /// a CPU suffix (the planner's placement runs on the shared engine, <see cref="Qwen35BigGpuSessionTests"/>).
    /// Slow: set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [Trait("Category", "Huge")]
    [Trait(HugeModel.Trait, HugeModel.Qwen35)]
    [SkippableFact]
    public void Qwen35_35B_A3B_PartialOffloadTeacherForcedLogits()
    {
        Slow.Require();
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen35_35B_A3B, 256, 1, ComputeDevice.Gpu, 20);
        new ParityBounds(MinTop1: 0.95, MaxMedianKl: 1e-3).Check(r);
    }
}
