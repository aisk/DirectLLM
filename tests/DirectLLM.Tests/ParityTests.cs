using System.Diagnostics;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Teacher-forced per-position comparison with llama.cpp: llama-perplexity saves its log-probs
/// (--kl-divergence-base) for the second half of each chunk; we evaluate the same tokens and compare.
/// The reference file is generated on first use and cached in the temp directory.</summary>
public class ParityTests(ITestOutputHelper output)
{
    private static string ReferenceFile(string model, int ctx, int chunks)
    {
        string perplexity = TestModels.RequireTool("llama-perplexity.exe");
        string corpus = TestModels.DataFile("parity_corpus.txt"); // excerpt of the llama.cpp README
        string dir = Path.Combine(Path.GetTempPath(), "dllm-parity");
        Directory.CreateDirectory(dir);
        string file = Path.Combine(dir, $"{Path.GetFileNameWithoutExtension(model)}-c{ctx}-n{chunks}-{new FileInfo(corpus).Length}.bin");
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
            File.Move(file + ".tmp", file, overwrite: true);
        }
        return file;
    }

    private ParityReport Run(string model, int ctx, int chunks)
    {
        TestModels.Require(model);
        var reference = new LlamaLogitsFile(ReferenceFile(model, ctx, chunks));
        using Engine engine = Engine.Load(model, new EngineOptions { ContextSize = ctx, BatchSize = ctx, Backend = ComputeBackend.Cpu });
        ParityReport r = LogitsParity.Compare(engine, reference);
        output.WriteLine($"{Path.GetFileName(model)}: {r}");
        return r;
    }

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

    /// <summary>Slow (about a minute): set DLLM_SLOW_TESTS=1.</summary>
    [SkippableFact]
    public void Qwen3_8B_TeacherForcedLogits()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DLLM_SLOW_TESTS") == "1", "set DLLM_SLOW_TESTS=1");
        ParityReport r = Run(TestModels.Qwen3_8B, 256, 1);
        Assert.True(r.Top1Agreement >= 0.97, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
    }
}
