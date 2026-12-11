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

    /// <summary>Serialized: CPU and GPU parity tests may ask for the same file concurrently.</summary>
    internal static string ReferenceFile(string model, int ctx, int chunks, string? corpus = null)
    {
        lock (ReferenceLock)
        {
            return ReferenceFileLocked(model, ctx, chunks, corpus);
        }
    }

    private static string ReferenceFileLocked(string model, int ctx, int chunks, string? corpus)
    {
        string perplexity = TestModels.RequireTool("llama-perplexity.exe");
        corpus ??= TestModels.DataFile("parity_corpus.txt"); // excerpt of the llama.cpp README
        string dir = Path.Combine(Path.GetTempPath(), "dllm-parity");
        Directory.CreateDirectory(dir);
        // The model's size and write time in the key: a regenerated model (tools\gen-test-models.ps1) gets new references.
        var m = new FileInfo(model);
        string file = Path.Combine(dir, $"{Path.GetFileNameWithoutExtension(model)}-{m.Length:x}-{m.LastWriteTimeUtc.Ticks:x}" +
            $"-c{ctx}-n{chunks}-{new FileInfo(corpus).Length}.bin");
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
            Tuning = new TuningOptions { GpuLayers = gpuLayers < 0 ? null : gpuLayers, PrefillBatch = ctx },
        };
        using Engine engine = Engine.Load(model, configure?.Invoke(options) ?? options);
        if (backend == ComputeDevice.Gpu)
        {
            Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        }
        ParityReport r = LogitsParity.Compare(engine, reference);
        output.WriteLine($"{Path.GetFileName(model)} [{engine.DeviceSummary}]: {r}");
        return r;
    }

    private ParityReport Run(string model, int ctx, int chunks) => Run(output, model, ctx, chunks);

    /// <summary>Thresholds sit well above the spread llama.cpp shows against itself with flash attention on vs off
    /// (0.6B: mean KL 2e-3, median 3e-4, top-1 99.6%).</summary>
    [SkippableFact]
    public void Qwen3_06B_TeacherForcedLogits()
    {
        ParityReport r = Run(TestModels.Qwen3_06B, 256, 2);
        Assert.True(r.Top1Agreement >= 0.98, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
        Assert.True(r.MeanKl < 5e-3, r.ToString());
    }
}

/// <summary>The slow CPU parity tests on 8B and 35B models. In the gpu collection although they need no GPU: that
/// collection runs one class at a time, so at most one big model is mapped in the test process.</summary>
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
        Assert.True(r.Top1Agreement >= 0.97, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
    }

    /// <summary>Qwen3.5-35B-A3B (qwen35moe) on the CPU: routed experts plus the gated shared expert.</summary>
    [Trait("Category", "Huge")]
    [SkippableFact]
    public void Qwen35_35B_A3B_TeacherForcedLogits()
    {
        Slow.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen35_35B_A3B, 256, 1);
        Assert.True(r.Top1Agreement >= 0.95, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
    }

    /// <summary>Qwen4-35B-A3B Q4_K_M (bartowski) on the CPU against llama.cpp on the CPU (the file is 37 GB and is
    /// read through mmap). Measured against llama.cpp on the CPU: KL mean 3.4e-2, median 2.7e-4, top-1 94.5%;
    /// llama.cpp against itself with another micro-batch: mean 1.6e-2, median 3.2e-4, top-1 95.3%.</summary>
    [Trait("Category", "Huge")]
    [SkippableFact]
    public void Qwen4_35B_A3B_TeacherForcedLogits()
    {
        Slow.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4_35B_A3B, 256, 1);
        new ParityBounds(MinTop1: 0.92, MaxMeanKl: 0.1, MaxMedianKl: 1e-3).Check(r);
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
        Assert.True(r.Top1Agreement >= 0.97, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
        Assert.True(r.MeanKl < 5e-3, r.ToString());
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
        Assert.True(r.Top1Agreement >= 0.97, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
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
        Assert.True(r.Top1Agreement >= 0.97, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
        Assert.True(r.MeanKl < 5e-3, r.ToString());
    }

    /// <summary>Qwen3.5-9B Q4_K_M (Q5_K matrices, separate attn_qkv / attn_gate, 32 value heads over 16 key
    /// heads). Slow: set DLLM_SLOW_TESTS=1. The top-1 bound is lower than Qwen3-8B's: the CPU path agrees with
    /// llama.cpp on the same 127 positions only to about the same degree (see docs/research/qwen35.md).</summary>
    [Trait("Category", "Slow")]
    [SkippableTheory]
    [InlineData(-1)]
    [InlineData(18)]
    public void Qwen35_9B_TeacherForcedLogits(int gpuLayers)
    {
        Slow.Require();
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen35_9B, 256, 1, ComputeDevice.Gpu, gpuLayers);
        Assert.True(r.Top1Agreement >= 0.94, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
    }

    /// <summary>Qwen3.5-35B-A3B Q4_K_M (qwen35moe: routed experts plus the gated shared expert) on the GPU with the
    /// planner's expert placement, and with 20 GPU layers and a CPU suffix. Slow: set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [Trait("Category", "Huge")]
    [SkippableTheory]
    [InlineData(-1)]
    [InlineData(20)]
    public void Qwen35_35B_A3B_TeacherForcedLogits(int gpuLayers)
    {
        Slow.Require();
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen35_35B_A3B, 256, 1, ComputeDevice.Gpu, gpuLayers);
        Assert.True(r.Top1Agreement >= 0.95, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
    }
}
