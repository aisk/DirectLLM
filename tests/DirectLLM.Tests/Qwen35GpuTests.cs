using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Qwen3.5-0.8B with every layer on the GPU: the session's handling of the recurrent state in VRAM
/// (<see cref="Qwen35SessionTests"/>: checkpoints, rewinds, cancelled prefill), the plan's per-layer state, and
/// device loss.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class Qwen35GpuModelTests(Qwen35GpuFixture fixture, ITestOutputHelper output)
    : Qwen35SessionTests(fixture, output), IClassFixture<Qwen35GpuFixture>
{
    /// <summary>The plan reserves KV only for the full-attention layers and the recurrent state with its
    /// checkpoints for the Gated DeltaNet layers.</summary>
    [SkippableFact]
    public void PlanReservesKvOnlyForAttentionLayers()
    {
        Fixture.Require();
        PlacementPlan plan = Engine.Plan(TestModels.Qwen35_08B,
            new EngineOptions { ContextSize = 4096, Backend = ComputeBackend.Gpu, Log = _ => { } }).Plan;
        using var f = Gguf.GgufFile.Open(TestModels.Qwen35_08B);
        ModelConfig c = ModelConfig.FromGguf(f);
        LinearAttentionConfig lc = c.Linear!;
        int recurrent = lc.RecurrentLayers.Count(r => r);
        ulong kv = (ulong)(c.LayerCount - recurrent) * 2UL * 4096 * (ulong)c.KvDim * 2;
        ulong state = (ulong)recurrent * (ulong)(lc.ConvStateFloats + lc.StateFloats) * 4 *
                      (1 + (ulong)Cpu.DeltaNetStateLayer.MaxCheckpoints);
        Output.WriteLine(plan.ToString());
        Assert.Equal(c.LayerCount, plan.GpuLayers);
        Assert.Equal(kv + state, plan.KvBytes);
    }

    /// <summary>A partial offload (GPU prefix with DeltaNet and attention layers, CPU suffix) generates like the
    /// full GPU model: the same greedy tokens for a short answer.</summary>
    [SkippableFact]
    public void PartialOffloadAgreesWithFullGpu()
    {
        Engine full = Fixture.Require();
        using Engine partial = Engine.Load(TestModels.Qwen35_08B,
            new EngineOptions { ContextSize = 512, BatchSize = 64, Backend = ComputeBackend.Gpu, GpuLayers = 10, Log = _ => { } });
        Assert.Equal(10, partial.Placement!.GpuLayers);
        string Answer(Engine e)
        {
            using Session s = e.CreateSession();
            List<int> prompt = s.BuildChatPrompt([ChatMessage.User("List the first five prime numbers.")], enableThinking: false);
            return string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = 16, RenderSpecial = false }).Select(p => p.Text));
        }
        string a = Answer(full), b = Answer(partial);
        Output.WriteLine($"full: {a}\npartial: {b}");
        Assert.Contains("2", b);
        Assert.Equal(a[..Math.Min(8, a.Length)], b[..Math.Min(8, b.Length)]);
    }

    /// <summary>After device loss the sessions are reset (the VRAM state is gone) and the rebuilt model gives the
    /// same logits.</summary>
    [SkippableFact]
    public void DeviceLossResetsTheRecurrentState()
    {
        Fixture.Require();
        using Engine engine = Engine.Load(TestModels.Qwen35_08B,
            new EngineOptions { ContextSize = 256, BatchSize = 32, Backend = ComputeBackend.Gpu, Log = _ => { } });
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The capital of France is Paris. ", 6)));
        float[] before = s.Sync(prompt, out _);
        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Sync([.. prompt, 12095], out _));
        Assert.Empty(s.Tokens);
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(ComputeBackend.Gpu, engine.Backend);
        float diff = before.Zip(after).Max(p => MathF.Abs(p.First - p.Second));
        Output.WriteLine($"max |logit diff| before/after recovery: {diff}");
        Assert.True(diff < 1e-3f, $"{diff}");
    }
}
