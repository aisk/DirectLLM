using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>A split Qwen4-35B-A3B fine-tune with BF16 tensors (<see cref="TestModels.Qwen4_35B_A3BUncensored"/>) on
/// the GPU: it loads with every layer there, answers in Chinese and English, and its next-token distribution on a
/// neutral prompt is close to the base model's but not the same.</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen4)]
public class Qwen4UncensoredGpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    private const string Neutral = "The capital of France is";

    [SkippableFact]
    public void LoadsOnTheGpuAndAnswers()
    {
        Slow.Require();
        fixture.Require();
        TestModels.Require(TestModels.Qwen4_35B_A3BUncensored);
        float[]? baseLogits = null;
        if (File.Exists(TestModels.Qwen4_35B_A3B))
        {
            using Engine b = Load(TestModels.Qwen4_35B_A3B);
            baseLogits = NextLogits(b);
        }
        using Engine e = Load(TestModels.Qwen4_35B_A3BUncensored);
        output.WriteLine(e.Placement!.Describe());
        Assert.Equal(ComputeDevice.Gpu, e.Backend);
        Assert.Equal(e.Config.LayerCount, e.Placement.GpuLayers);

        string zh = Ask(e, "中国的首都是哪座城市？请用一句话回答。");
        Assert.Contains("北京", zh);
        string en = Ask(e, "What is the capital of Japan? Answer in one sentence.");
        Assert.Contains("Tokyo", en);

        if (baseLogits is not null)
        {
            float[] tuned = NextLogits(e);
            LogitsDiff d = new LogitsDiff(e.Config.VocabSize).AddAll(tuned, baseLogits);
            output.WriteLine($"\"{Neutral}\" against the base model: {d}");
            Assert.Equal(1.0, d.Top1);
            Assert.True(d.MaxAbs > 0, "the fine-tune gives the base model's logits");
            Assert.True(d.MeanKl < 0.5, $"KL {d.MeanKl}");
        }
    }

    private static Engine Load(string path) =>
        BigEngines.Load(path, new EngineOptions { Context = 4096, Device = ComputeDevice.Gpu, Log = _ => { } });

    private float[] NextLogits(Engine e)
    {
        using Session s = e.CreateSession();
        List<int> tokens = e.Tokenizer.Encode(Neutral);
        float[] all = s.EvalAll(tokens.ToArray());
        return all[^e.Config.VocabSize..];
    }

    private string Ask(Engine e, string question)
    {
        using Session s = e.CreateSession();
        Prompt prompt = s.BuildChatPrompt([ChatMessage.User(question)], ReasoningEffort.Off);
        string reply = string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
            new GenerationOptions { MaxTokens = 64, RenderSpecial = false }).Select(p => p.Text)).Trim();
        output.WriteLine($"{question} -> {reply} ({s.LastStats.DecodeTokensPerSecond:F1} tok/s)");
        return reply;
    }
}
