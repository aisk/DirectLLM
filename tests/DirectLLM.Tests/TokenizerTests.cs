using System.Text;
using System.Text.Json;
using DirectLLM.Gguf;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

public sealed class TokenizerFixture : IDisposable
{
    public BpeTokenizer? Tokenizer { get; }

    public TokenizerFixture()
    {
        if (File.Exists(TestModels.Qwen3_06B))
        {
            using GgufFile f = GgufFile.Open(TestModels.Qwen3_06B);
            Tokenizer = BpeTokenizer.FromGguf(f);
        }
    }

    public BpeTokenizer Require()
    {
        Skip.If(Tokenizer == null, $"{TestModels.Qwen3_06B} not found");
        return Tokenizer!;
    }

    public void Dispose()
    {
    }
}

public class TokenizerTests(TokenizerFixture fixture) : IClassFixture<TokenizerFixture>
{
    private sealed record Case(string Text, int[] Ids);

    private static List<Case> LoadCases()
    {
        using FileStream s = File.OpenRead(TestModels.DataFile("tokenizer_qwen3.json"));
        var doc = JsonDocument.Parse(s);
        return doc.RootElement.EnumerateArray()
            .Select(e => new Case(e.GetProperty("text").GetString()!, e.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray()))
            .ToList();
    }

    /// <summary>Expected ids were produced once by llama-tokenize (see Data/gen_tokenizer_data.py).</summary>
    [SkippableFact]
    public void MatchesLlamaTokenizeOnCorpus()
    {
        BpeTokenizer tok = fixture.Require();
        var failures = new List<string>();
        foreach (Case c in LoadCases())
        {
            int[] ids = tok.Encode(c.Text, parseSpecial: true).ToArray();
            if (!ids.SequenceEqual(c.Ids))
            {
                failures.Add($"{JsonSerializer.Serialize(c.Text)}\n  expected [{string.Join(", ", c.Ids)}]\n  actual   [{string.Join(", ", ids)}]");
            }
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    [SkippableFact]
    public void DecodeRoundTripsCorpus()
    {
        BpeTokenizer tok = fixture.Require();
        foreach (Case c in LoadCases())
        {
            Assert.Equal(c.Text, tok.Decode(c.Ids, special: true));
        }
    }

    [SkippableFact]
    public void SpecialTokens()
    {
        BpeTokenizer tok = fixture.Require();
        Assert.Equal(151644, tok.Find("<|im_start|>"));
        Assert.Equal(151645, tok.EosId);
        Assert.True(tok.IsEog(151645));
        Assert.True(tok.IsEog(151643));
        Assert.False(tok.IsEog(151644));
        // Without special parsing, control tokens are plain text.
        List<int> plain = tok.Encode("<|im_start|>", parseSpecial: false);
        Assert.True(plain.Count > 1);
        Assert.Equal([151644], tok.Encode("<|im_start|>", parseSpecial: true));
        // Control tokens render only when asked.
        Assert.Empty(tok.TokenBytes(151644, special: false));
        Assert.Equal("<|im_start|>", Encoding.UTF8.GetString(tok.TokenBytes(151644, special: true)));
    }

    [SkippableFact]
    public void StreamingDetokenizerHoldsPartialUtf8()
    {
        BpeTokenizer tok = fixture.Require();
        string text = "猫🐱 é 👨‍👩‍👧‍👦!";
        List<int> ids = tok.Encode(text);
        var detok = new StreamingDetokenizer(tok, renderSpecial: true);
        var sb = new StringBuilder();
        foreach (int id in ids)
        {
            string piece = detok.Push(id);
            Assert.DoesNotContain('�', piece);
            sb.Append(piece);
        }
        sb.Append(detok.Flush());
        Assert.Equal(text, sb.ToString());
    }

    [Fact]
    public void ByteLevelMapping()
    {
        Assert.Equal('Ġ', ByteLevel.Encode((byte)' '));
        Assert.Equal('Ċ', ByteLevel.Encode((byte)'\n'));
        Assert.Equal('A', ByteLevel.Encode((byte)'A'));
        byte[] all = Enumerable.Range(0, 256).Select(i => (byte)i).ToArray();
        Assert.Equal(all, ByteLevel.Decode(ByteLevel.Encode(all)));
    }

    [Fact]
    public void PreTokenizerSplits()
    {
        Assert.Equal(["Hello", ",", " world", "'s", " ", "1", "2", "3", "   ", " x", "\n\n", "  "],
            Qwen2PreTokenizer.Split("Hello, world's 123    x\n\n  "));
        // One leading non-letter, non-newline character may join a letter run, as in the GPT-4 style regex.
        Assert.Equal(["你好", "，世界"], Qwen2PreTokenizer.Split("你好，世界"));
    }
}

public class ChatTemplateTests
{
    [Fact]
    public void RendersChatMl()
    {
        string s = ChatTemplate.Render([ChatMessage.System("Be brief."), ChatMessage.User("Hi"), ChatMessage.Assistant("<think>\nhmm\n</think>\n\nHello!"), ChatMessage.User("Bye")]);
        Assert.Equal(
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n" +
            "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n", s);
    }

    [Fact]
    public void NoThinkAddsEmptyThinkBlock()
    {
        string s = ChatTemplate.Render([ChatMessage.User("Hi")], enableThinking: false);
        Assert.Equal("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", s);
    }

    [SkippableFact]
    public void GgufTemplateLooksLikeChatMl()
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        Assert.True(ChatTemplate.LooksLikeChatMl(f.GetStringOrDefault("tokenizer.chat_template")));
        Assert.False(ChatTemplate.LooksLikeChatMl("{{ bos_token }}[INST] {{ content }} [/INST]"));
    }
}
