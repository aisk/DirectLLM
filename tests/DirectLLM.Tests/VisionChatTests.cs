using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using DirectLLM.Vision;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Image tokens in the prompt: M-RoPE positions, the template's image tags and the prefix keys, no model.</summary>
public class ImagePromptTests
{
    [Fact]
    public unsafe void MRopeOfATextPositionIsPlainRope()
    {
        int[] sections = [11, 11, 10, 0];
        float* a = stackalloc float[64];
        float* b = stackalloc float[64];
        foreach (int p in new[] { 0, 1, 37, 5000 })
        {
            CpuOps.RopeCache(p, 64, 1e7f, a);
            CpuOps.MRopeCache(p, p, p, 64, 1e7f, sections, b);
            Assert.Equal(new Span<float>(a, 64).ToArray(), new Span<float>(b, 64).ToArray());
        }
        // Pair 1 turns by h, pair 2 by w, pair 3 by t (interleaved sections).
        CpuOps.MRopeCache(10, 20, 30, 64, 1e7f, sections, b);
        float scale = MathF.Pow(1e7f, -2.0f / 64);
        Assert.Equal(MathF.Cos(10f), b[0], 5);
        Assert.Equal(MathF.Cos(20f * scale), b[2], 5);
        Assert.Equal(MathF.Cos(30f * scale * scale), b[4], 5);
        Assert.Equal(MathF.Cos(10f * scale * scale * scale), b[6], 5);
    }

    [Fact]
    public void StagesImagePositionsLikeMtmd()
    {
        using var kv = new KvCache([], 64);
        // 3 text tokens, a 4 x 2 image (8 tokens), 2 text tokens.
        var media = new PromptMedia([new MediaSpan(3, 4, 2, 7, () => [])]);
        ReadOnlyMemory<int> p = kv.StagePositions(13, media, 0);
        int[] expected =
        [
            0, 0, 0, 1, 1, 1, 2, 2, 2,
            3, 3, 3, 3, 3, 4, 3, 3, 5, 3, 3, 6,
            3, 4, 3, 3, 4, 4, 3, 4, 5, 3, 4, 6,
            7, 7, 7, 8, 8, 8,
        ];
        Assert.Equal(expected, p.ToArray());
        kv.Stage(new int[13]);
        kv.Advance(13);
        Assert.Equal(9, kv.NextPosition);
        Assert.Equal(7UL, kv.MediaKey(5));
        Assert.Equal(0UL, kv.MediaKey(11));
        // Text after: continues at 9.
        Assert.Equal(new[] { 9, 9, 9 }, kv.StagePositions(1, null, 0).ToArray());
        // A rerun from the middle of the image takes the span's base position from the cache.
        kv.Truncate(6);
        Assert.Equal(new[] { 3, 3, 6, 3, 4, 3 }, kv.StagePositions(2, media, 6).ToArray());
        kv.Clear();
        Assert.True(kv.StagePositions(4, null, 0).IsEmpty);
    }

    [Fact]
    public void RendersImageTagsWhereThePartsAre()
    {
        ImageData image = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        ChatMessage m = ChatMessage.User(image, "  What is this?");
        foreach (ChatTemplateKind kind in new[] { ChatTemplateKind.Qwen35, ChatTemplateKind.Qwen4 })
        {
            var options = new ChatTemplateOptions { Kind = kind, EnableThinking = false };
            List<ChatSegment> segments = ChatTemplate.RenderSegments([m], options);
            string text = string.Concat(segments.Select(s => s.Text));
            Assert.Contains("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>  What is this?<|im_end|>", text);
            ChatSegment pad = Assert.Single(segments, s => s.Image is not null);
            Assert.Same(image, pad.Image);
            Assert.True(pad.IsTag);
        }
        Assert.Throws<NotSupportedException>(() =>
            ChatTemplate.RenderSegments([m], new ChatTemplateOptions { Kind = ChatTemplateKind.Qwen3 }));
        // Text that looks like an image part stays text.
        List<ChatSegment> plain = ChatTemplate.RenderSegments([ChatMessage.User("<|vision_start|><|image_pad|><|vision_end|>")],
            new ChatTemplateOptions { Kind = ChatTemplateKind.Qwen35 });
        Assert.DoesNotContain(plain, s => s.IsTag && s.Text == ChatTemplate.ImagePad);
    }
}

/// <summary>Image questions answered by Qwen3.5-0.8B with its Q8_0 mmproj, on the CPU and the GPU.</summary>
[Trait("Category", "Model")]
public class VisionChatTests(ITestOutputHelper output)
{
    internal static Engine Load(ComputeDevice device) =>
        Engine.Load(TestModels.Require(TestModels.Qwen35_08B), new EngineOptions
        {
            Context = 2048,
            Device = device,
            Mmproj = TestModels.Require(TestModels.Qwen35_08BMmproj),
            Log = _ => { },
        });

    internal static string Ask(Session s, ImageData image, string question, ITestOutputHelper output)
    {
        Prompt prompt = s.BuildChatPrompt([ChatMessage.User(image, question)], ReasoningEffort.Off);
        string answer = string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
            new GenerationOptions { MaxTokens = 24, RenderSpecial = false }).Select(p => p.Text)).Trim();
        output.WriteLine($"{question} -> {answer} ({s.LastStats.PromptTokens} prompt tokens, {s.LastStats.ReusedTokens} reused)");
        return answer;
    }

    internal static void AnswersImageQuestions(Engine engine, ITestOutputHelper output)
    {
        using Session s = engine.CreateSession();
        ImageData hello = ImageData.Load(TestModels.DataFile("vision_hello.png"));
        ImageData shapes = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        Assert.Contains("HELLO 123", Ask(s, hello, "What text is in the image? Answer with the text only.", output));
        string colours = Ask(s, shapes, "Which shapes are in the image, and what colour is each? Answer briefly.", output);
        Assert.Contains("red", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("blue", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("circle", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("square", colours, StringComparison.OrdinalIgnoreCase);
    }

    [SkippableFact]
    public void AnswersImageQuestionsOnTheCpu()
    {
        using Engine engine = Load(ComputeDevice.Cpu);
        AnswersImageQuestions(engine, output);
    }

    /// <summary>The plan counts the encoder's host memory: the mmproj and the activations of the largest image.</summary>
    [SkippableFact]
    public void PlanCountsTheEncoder()
    {
        string model = TestModels.Require(TestModels.Qwen35_08B), mmproj = TestModels.Require(TestModels.Qwen35_08BMmproj);
        var options = new EngineOptions { Device = ComputeDevice.Cpu, Context = 2048, Mmproj = mmproj, Log = _ => { } };
        PlacementPlan with = Engine.Plan(model, options).Plan;
        PlacementPlan without = Engine.Plan(model, options with { Mmproj = EngineOptions.NoMmproj }).Plan;
        Assert.Equal(0UL, without.VisionBytes);
        Assert.InRange(with.VisionBytes, (ulong)new FileInfo(mmproj).Length, (ulong)new FileInfo(mmproj).Length + (2UL << 30));
        Assert.Contains("vision encoder:", with.Describe());
        // Fewer image tokens, less scratch.
        PlacementPlan small = Engine.Plan(model, options with { ImageTokens = new ImageTokenLimits { MinTokens = 64, MaxTokens = 256 } }).Plan;
        Assert.True(small.VisionBytes < with.VisionBytes);
    }

    /// <summary>The prefix cache keeps an image only when the next prompt has the same image there: the placeholder
    /// ids are the same for every image of a size.</summary>
    [SkippableFact]
    public void PrefixCacheKeysOnTheImage()
    {
        using Engine engine = Load(ComputeDevice.Cpu);
        using Session s = engine.CreateSession();
        // Two images of the same size: the same placeholder tokens.
        ImageData shapes = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        byte[] flipped = shapes.Rgb.ToArray();
        int row = shapes.Width * 3;
        for (int y = 0; y < shapes.Height / 2; y++)
        {
            Span<byte> a = flipped.AsSpan(y * row, row), b = flipped.AsSpan((shapes.Height - 1 - y) * row, row);
            byte[] t = a.ToArray();
            b.CopyTo(a);
            t.CopyTo(b);
        }
        ImageData other = ImageData.FromRgb(shapes.Width, shapes.Height, flipped);
        Prompt p1 = s.BuildChatPrompt([ChatMessage.User(shapes, "Describe the image.")], ReasoningEffort.Off);
        Prompt p2 = s.BuildChatPrompt([ChatMessage.User(other, "Describe the image.")], ReasoningEffort.Off);
        Assert.Equal(p1.ToArray(), p2.ToArray());
        int start = p1.Media!.Spans[0].Start;

        s.Sync(p1, out _);
        s.Sync(p1, out int same);
        Assert.Equal(p1.Count, same);
        s.Sync(p2, out int changed);
        Assert.True(changed <= start, $"reused {changed} tokens, the image starts at {start}");
        // A follow-up turn keeps the image.
        Prompt p3 = s.BuildChatPrompt([ChatMessage.User(other, "Describe the image."), ChatMessage.Assistant("A shape."),
            ChatMessage.User("And the colours?")], ReasoningEffort.Off);
        s.Sync(p3, out int follow);
        Assert.True(follow > p2.Media!.Spans[0].End, $"reused {follow} tokens, the image ends at {p2.Media!.Spans[0].End}");
    }
}

/// <summary><see cref="VisionChatTests"/> with every layer on the GPU (M-RoPE angles from the host-visible table).</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class VisionGpuChatTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableFact]
    public void AnswersImageQuestionsOnTheGpu()
    {
        gpu.Require();
        using Engine engine = VisionChatTests.Load(ComputeDevice.Gpu);
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        Assert.True(engine.Placement!.VisionOnGpu, engine.Placement.Describe());
        Assert.Equal(ComputeDevice.Gpu, engine.VisionDevice);
        VisionChatTests.AnswersImageQuestions(engine, output);
    }

    /// <summary>Qwen4-35B-A3B Q4_K_M with its Q8_0 mmproj, default placement (trunk and encoder on the GPU, expert
    /// cache): the same encoder as Qwen3.5's, spliced into every hyper-connection stream at M-RoPE positions, with
    /// the QSA pooled keys and the n-gram embedding at the image positions. Slow: DLLM_SLOW_TESTS=1, run it alone.</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    [Trait("Category", "Huge")]
    public void Qwen4AnswersImageQuestions()
    {
        Slow.Require();
        gpu.Require();
        string model = TestModels.Require(TestModels.Qwen4_35B_A3B), mmproj = TestModels.Require(TestModels.Qwen4Mmproj);
        using Engine engine = Engine.Load(model, new EngineOptions
        {
            Context = 4096,
            Device = ComputeDevice.Gpu,
            Mmproj = mmproj,
            Log = output.WriteLine,
        });
        output.WriteLine(engine.Placement!.Describe());
        Assert.Equal(ComputeDevice.Gpu, engine.VisionDevice);
        using Session s = engine.CreateSession();
        ImageData hello = ImageData.Load(TestModels.DataFile("vision_hello.png"));
        ImageData shapes = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        ImageData stripes = ImageData.Load(TestModels.DataFile("vision_stripes.png"));
        Assert.Contains("HELLO 123", VisionChatTests.Ask(s, hello, "What text is in the image? Answer with the text only.", output));
        string colours = VisionChatTests.Ask(s, shapes, "Which shapes are in the image, and what colour is each? Answer briefly.", output);
        Assert.Contains("red", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("blue", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("circle", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("square", colours, StringComparison.OrdinalIgnoreCase);
        string top = VisionChatTests.Ask(s, stripes, "What colour is the top stripe? Answer with one word.", output);
        Assert.Contains("red", top, StringComparison.OrdinalIgnoreCase);
        // A follow-up turn about the same image reuses its KV (the recurrent layers return to the end of the last
        // prompt, so a different question in a fresh conversation re-runs from the start).
        Prompt follow = s.BuildChatPrompt([ChatMessage.User(stripes, "What colour is the top stripe? Answer with one word."),
            ChatMessage.Assistant(top), ChatMessage.User("What colour is the diagonal line? Answer with one word.")], ReasoningEffort.Off);
        string line = string.Concat(s.Generate(follow, SamplingOptions.Greedy,
            new GenerationOptions { MaxTokens = 24, RenderSpecial = false }).Select(p => p.Text)).Trim();
        int reused = s.LastStats.ReusedTokens;
        output.WriteLine($"follow-up: diagonal line -> {line} ({s.LastStats.PromptTokens} prompt tokens, {reused} reused)");
        Assert.Contains("green", line, StringComparison.OrdinalIgnoreCase);
        Assert.True(reused > 280, $"the second stripes question reuses the image's KV (reused {reused})");
    }

    /// <summary>The plan puts the encoder on the GPU next to a GPU trunk (its VRAM counted), and on the CPU when the
    /// trunk is there.</summary>
    [SkippableFact]
    public void PlanPutsTheEncoderWithTheTrunk()
    {
        gpu.Require();
        string model = TestModels.Require(TestModels.Qwen35_08B), mmproj = TestModels.Require(TestModels.Qwen35_08BMmproj);
        var options = new EngineOptions { Device = ComputeDevice.Gpu, Context = 2048, Mmproj = mmproj, Log = _ => { } };
        PlacementPlan plan = Engine.Plan(model, options).Plan;
        Assert.True(plan.VisionOnGpu, plan.Describe());
        Assert.InRange(plan.VisionVramBytes, (ulong)new FileInfo(mmproj).Length, (ulong)new FileInfo(mmproj).Length + (1UL << 30));
        PlacementPlan without = Engine.Plan(model, options with { Mmproj = EngineOptions.NoMmproj }).Plan;
        Assert.Equal(without.TotalBytes + plan.VisionVramBytes, plan.TotalBytes);
        Assert.Contains("vision encoder: on GPU", plan.Describe());
        PlacementPlan cpu = Engine.Plan(model, options with { Device = ComputeDevice.Cpu }).Plan;
        Assert.False(cpu.VisionOnGpu);
    }

    /// <summary>Re-asking about the same image reuses its KV and does not run the encoder again; a different image
    /// of the same size (the same placeholder tokens) is encoded and prefilled from its first token.</summary>
    [SkippableFact]
    public void PrefixCacheReusesTheSameImageOnly()
    {
        gpu.Require();
        using Engine engine = VisionChatTests.Load(ComputeDevice.Gpu);
        using Session s = engine.CreateSession();
        ImageData shapes = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        ImageData other = ImageData.FromRgb(shapes.Width, shapes.Height, shapes.Rgb.Select(b => (byte)(255 - b)).ToArray());
        const string question = "What colour is the circle? Answer with one word.";
        string Answer(Prompt prompt)
        {
            string answer = string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = 8, RenderSpecial = false }).Select(p => p.Text)).Trim();
            output.WriteLine($"{answer} ({s.LastStats.PromptTokens} prompt tokens, {s.LastStats.ReusedTokens} reused)");
            return answer;
        }
        Prompt first = s.BuildChatPrompt([ChatMessage.User(shapes, question)], ReasoningEffort.Off);
        string a1 = Answer(first);
        Assert.True(first.Media!.Spans[0].IsEncoded);

        Prompt again = s.BuildChatPrompt([ChatMessage.User(shapes, question)], ReasoningEffort.Off);
        MediaSpan span = again.Media!.Spans[0];
        Assert.Equal(a1, Answer(again));
        Assert.True(s.LastStats.ReusedTokens >= span.End, $"reused {s.LastStats.ReusedTokens}, the image ends at {span.End}");
        Assert.False(span.IsEncoded, "the cached image ran through the encoder again");

        Prompt changed = s.BuildChatPrompt([ChatMessage.User(other, question)], ReasoningEffort.Off);
        Assert.Equal(again.ToArray(), changed.ToArray());
        Answer(changed);
        Assert.True(s.LastStats.ReusedTokens <= span.Start, $"reused {s.LastStats.ReusedTokens}, the image starts at {span.Start}");
        Assert.True(changed.Media!.Spans[0].IsEncoded);
    }
}
