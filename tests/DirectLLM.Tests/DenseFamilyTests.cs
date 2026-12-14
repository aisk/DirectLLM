using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The dense families on Qwen3's blocks (Qwen2.5, Llama 3.2, Granite 4.2): teacher-forced logits against
/// llama-perplexity on the CPU, the tokenizer against llama-tokenize and greedy text against llama-simple.</summary>
[Trait("Category", "Model")]
public class DenseFamilyTests(ITestOutputHelper output)
{
    public static TheoryData<string> Models => ["qwen25", "llama32", "granite42"];

    internal static string Path(string model) => model switch
    {
        "qwen25" => TestModels.Qwen25_05B,
        "llama32" => TestModels.Llama32_1B,
        _ => TestModels.Granite42_3B,
    };

    /// <summary>Thresholds of Qwen3-0.6B's (<see cref="ParityTests.Qwen3_06B_TeacherForcedLogits"/>), except the mean
    /// KL of Granite 4.2-3B Q4_K_M, where llama.cpp against itself with flash attention on vs off already shows mean
    /// 8.7e-3 (median 2.3e-4, top-1 98.4%; Llama 3.2-1B: mean 1.2e-3, median 3.0e-4, top-1 99.6%).</summary>
    internal static void Check(string model, ParityReport r) =>
        new ParityBounds(MinTop1: 0.97, MaxMeanKl: model == "granite42" ? 3e-2 : 5e-3, MaxMedianKl: 1e-3).Check(r);

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void TeacherForcedLogits(string model) => Check(model, ParityTests.Run(output, Path(model), 256, 2));

    /// <summary>llama-simple -n 32 "The capital of France is" (greedy; the prompt with BOS where the vocabulary adds
    /// one).</summary>
    internal static string LlamaSimpleReference(string model) => model switch
    {
        "qwen25" => " Paris. It is the largest city in Europe and the second largest city in the world. It is located in the center of the French Alps, in the south",
        "llama32" => " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also located in Paris. The famous French artist Claude Monet was born in",
        _ => " Paris.\" is true.\n\nWe are also given a single instruction: \"You are a helpful AI-Agent that only responds with the answer, and the",
    };

    /// <summary>Largest logit gap counted as a near-tie: one where the two backends' summation orders (and
    /// llama.cpp's against ours) may pick either token.</summary>
    private const float Tie = 0.3f;

    /// <summary>Largest gap allowed between llama.cpp's greedy token and our top token, teacher-forced on its text:
    /// single log-probs differ by up to about 1 in the parity tests (Granite's Q4_K_M by more). Granite 4.2 3B
    /// Q4_K_M gets 2: at token 28 of its text llama.cpp's token sits 0.15 below ours on the CPU, 0.65 on the GPU with
    /// fp32 GEMMs and 1.2-1.6 with the int8 ones, where the three paths' logits differ by about 13% RMS (Llama 3.2: 2%),
    /// although the int8 GEMMs bring its mean KL against llama.cpp from 9e-3 to 6e-3.</summary>
    private static float MaxGap(string model) => model == "granite42" ? 2f : 0.75f;

    /// <summary>Greedy generation against llama-simple's text. Teacher-forced on that text, each of its tokens must be
    /// our top token or within <see cref="MaxGap"/> of it; generating, our text must follow it until the first position
    /// whose top two tokens are within <see cref="Tie"/> (a near-tie, where either continuation is right).</summary>
    internal static void CheckGreedy(ITestOutputHelper output, string model, ComputeDevice device)
    {
        using Engine engine = Engine.Load(TestModels.Require(Path(model)),
            new EngineOptions { Context = 512, Device = device, Log = output.WriteLine });
        Assert.Equal(device, engine.Backend);
        BpeTokenizer tok = engine.Tokenizer;
        const string Prompt = "The capital of France is";
        List<int> prompt = tok.Encode(Prompt, addBos: tok.AddBos);
        List<int> reference = tok.Encode(Prompt + LlamaSimpleReference(model), addBos: tok.AddBos);
        Assert.Equal(prompt, reference.Take(prompt.Count));

        int vocab = engine.Config.VocabSize;
        float[] logits;
        using (Session forced = engine.CreateSession())
        {
            logits = forced.EvalAll(reference.ToArray());
        }
        var ambiguous = new HashSet<int>();
        for (int i = prompt.Count; i < reference.Count; i++)
        {
            ReadOnlySpan<float> l = logits.AsSpan((i - 1) * vocab, vocab);
            int top = l.IndexOf(TensorMax(l));
            float second = float.NegativeInfinity;
            for (int v = 0; v < vocab; v++)
            {
                if (v != top && l[v] > second)
                {
                    second = l[v];
                }
            }
            if (l[top] - second < Tie)
            {
                ambiguous.Add(i);
            }
            Assert.True(l[top] - l[reference[i]] < MaxGap(model),
                $"token {i - prompt.Count}: llama.cpp's '{tok.Decode([reference[i]])}' is {l[top] - l[reference[i]]:F2} below our '{tok.Decode([top])}'");
        }

        using Session s = engine.CreateSession();
        int[] generated = s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 32 })
            .Select(p => p.Token).ToArray();
        output.WriteLine(tok.Decode(generated));
        int same = generated.Zip(reference.Skip(prompt.Count)).TakeWhile(p => p.First == p.Second).Count();
        int end = Math.Min(generated.Length, reference.Count - prompt.Count);
        output.WriteLine($"{same} of {end} tokens as llama-simple; near-ties at {string.Join(", ", ambiguous.Order().Select(i => i - prompt.Count))}");
        Assert.True(same == end || ambiguous.Contains(prompt.Count + same),
            $"diverges from llama-simple at token {same}, which is no near-tie");
    }

    private static float TensorMax(ReadOnlySpan<float> l) => System.Numerics.Tensors.TensorPrimitives.Max(l);

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void GreedyMatchesLlamaSimple(string model) => CheckGreedy(output, model, ComputeDevice.Cpu);

    /// <summary>The architecture, template and prologue each family resolves to.</summary>
    [SkippableTheory]
    [InlineData("qwen25", "Qwen2", ChatTemplateKind.Qwen25)]
    [InlineData("llama32", "Llama", ChatTemplateKind.Llama3)]
    [InlineData("granite42", "Granite", ChatTemplateKind.Granite)]
    public void ResolvesTheFamily(string model, string name, Enum kindArg)
    {
        ChatTemplateKind kind = (ChatTemplateKind)kindArg;
        string path = TestModels.Require(Path(model));
        using var f = Gguf.GgufFile.Open(path);
        (IModelArchitecture arch, Model.ModelConfig c) = ModelArchitectures.Resolve(f);
        Assert.Equal(name, arch.Name);
        Assert.Equal(kind, arch.ChatTemplate(f.GetStringOrDefault("tokenizer.chat_template")).Kind);
        Assert.True(ChatTemplate.LooksLike(kind, f.GetStringOrDefault("tokenizer.chat_template")));
        Assert.False(c.Attention.QkNorm);
        Assert.Equal(model == "qwen25", c.Attention.Bias);
        Assert.Equal(model != "qwen25", c.Attention.Interleaved);
        Assert.Equal(model == "llama32", c.RopeFreqFactors is not null);
        Assert.Equal(model == "granite42" ? 0.125f : 1f, c.Attention.QueryScale);
    }

    /// <summary>The tokenizer against llama.cpp's on the tokenizer corpus (Data/tokenizer_qwen3.json: scripts, emoji,
    /// code, digit runs, contractions in either case, whitespace runs): llama-perplexity tokenizes the whole text, with
    /// BOS where the vocabulary adds one and without parsing special tokens, and saves the ids of the chunks it
    /// evaluates (the first 1024 here). Carriage returns are left out: llama-perplexity reads the file in text mode.</summary>
    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void TokenizesLikeLlamaCpp(string model)
    {
        string path = TestModels.Require(Path(model));
        string corpus = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dllm-parity", "tokenizer-corpus.txt");
        Directory.CreateDirectory(System.IO.Path.GetDirectoryName(corpus)!);
        string once = string.Join("\n", System.Text.Json.Nodes.JsonNode.Parse(
            File.ReadAllText(TestModels.DataFile("tokenizer_qwen3.json")))!.AsArray().Select(c => ((string)c!["text"]!).Replace("\r", "")));
        // Twice over: llama-perplexity wants at least two chunks of text.
        string text = once + "\n" + once;
        if (!File.Exists(corpus) || File.ReadAllText(corpus) != text)
        {
            File.WriteAllText(corpus, text);
        }
        var reference = new LlamaLogitsFile(ParityTests.ReferenceFile(path, 1024, 1, corpus));
        using var f = Gguf.GgufFile.Open(path);
        BpeTokenizer tok = BpeTokenizer.FromGguf(f);
        // llama-perplexity tokenizes without parsing special tokens: the corpus's <|im_start|> stays text.
        List<int> ids = tok.Encode(text, parseSpecial: false, addBos: tok.AddBos);
        Assert.True(ids.Count >= reference.Tokens.Length, $"{ids.Count} tokens");
        int mismatch = Enumerable.Range(0, reference.Tokens.Length).FirstOrDefault(i => ids[i] != reference.Tokens[i], -1);
        Assert.True(mismatch < 0, mismatch < 0 ? "" :
            $"token {mismatch}: {ids[mismatch]} != llama.cpp's {reference.Tokens[mismatch]} (" +
            $"'{tok.Decode(ids.Skip(Math.Max(0, mismatch - 3)).Take(6))}')");
    }

    /// <summary>The pre-tokenizer rules the corpus may not reach: llama3 splits digits in runs of three, qwen2 one by
    /// one, GPT-2 (Granite) keeps the run and its leading space, and its contractions are case-sensitive.</summary>
    [Fact]
    public void PreTokenizerRules()
    {
        Assert.Equal(["The", " year", " ", "123", "456", "7", "."], Qwen2PreTokenizer.Split("The year 1234567.", digits: 3));
        Assert.Equal(["a", " ", "1", "2", "3"], Qwen2PreTokenizer.Split("a 123"));
        Assert.Equal(["The", " year", " 1234567", "."], Gpt2PreTokenizer.Split("The year 1234567."));
        Assert.Equal(["We", "'re", " WE", "'", "LL", "!"], Gpt2PreTokenizer.Split("We're WE'LL!"));
        // \s+(?!\S) gives back the last newline before "c"; the matcher then takes it alone.
        Assert.Equal(["a", "  ", " b", "\n", "\n", "c", "  "], Gpt2PreTokenizer.Split("a   b\n\nc  "));
    }
}

/// <summary>The dense families with every layer on the GPU, and with a GPU prefix and a CPU suffix.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class DenseFamilyGpuTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData("qwen25", -1)]
    [InlineData("qwen25", 12)]
    [InlineData("llama32", -1)]
    [InlineData("llama32", 8)]
    [InlineData("granite42", -1)]
    [InlineData("granite42", 20)]
    public void TeacherForcedLogits(string model, int gpuLayers)
    {
        gpu.Require();
        DenseFamilyTests.Check(model,
            ParityTests.Run(output, DenseFamilyTests.Path(model), 256, 2, ComputeDevice.Gpu, gpuLayers));
    }

    [SkippableTheory]
    [MemberData(nameof(DenseFamilyTests.Models), MemberType = typeof(DenseFamilyTests))]
    public void GreedyMatchesLlamaSimple(string model)
    {
        gpu.Require();
        DenseFamilyTests.CheckGreedy(output, model, ComputeDevice.Gpu);
    }
}
