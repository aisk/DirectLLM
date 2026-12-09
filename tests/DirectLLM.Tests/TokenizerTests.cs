using System.Globalization;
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

[Trait("Category", "Model")]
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

    /// <summary>Code points that .NET classifies as letters/numbers but llama.cpp's tables leave UNDEFINED
    /// (Unicode 16 additions). The ids for text using them are in the corpus (tokenizer_qwen3.json).</summary>
    [Theory]
    [InlineData(0x1C89, UnicodeCategory.UppercaseLetter)]
    [InlineData(0x105C0, UnicodeCategory.OtherLetter)]
    [InlineData(0x10D40, UnicodeCategory.DecimalDigitNumber)]
    public void UsesLlamaCppUnicodeClasses(int cpt, UnicodeCategory dotnet)
    {
        Assert.Equal(dotnet, CharUnicodeInfo.GetUnicodeCategory(cpt));
        Assert.Equal(UnicodeFlags.Valid, UnicodeFlags.Get(cpt));
        // Undefined code points are not letters: "ab!cd" style split (with .NET classes it would be one word).
        Assert.Equal(["ab", "Ᲊcd"], Qwen2PreTokenizer.Split("abᲉcd"));
    }

    [Fact]
    public void UnicodeFlagsKnownValues()
    {
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Letter, UnicodeFlags.Get('a'));
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Letter, UnicodeFlags.Get('猫'));
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Number, UnicodeFlags.Get('7'));
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Number, UnicodeFlags.Get(0x00B2)); // superscript two
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Whitespace, UnicodeFlags.Get(' '));
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Whitespace, UnicodeFlags.Get(0x3000));
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Whitespace, UnicodeFlags.Get('\n'));
        Assert.Equal(UnicodeFlags.Valid, UnicodeFlags.Get(0x200B)); // zero width space is not \s
        Assert.Equal(UnicodeFlags.Valid | UnicodeFlags.Letter, UnicodeFlags.Get(0x20000)); // CJK ext B
        Assert.Equal(UnicodeFlags.Valid, UnicodeFlags.Get(0x1F600));
        Assert.Equal(UnicodeFlags.Valid, UnicodeFlags.Get(0x10FFFF));
    }

    [Fact]
    public void TokenTypesAcceptAnyIntegerArray()
    {
        Assert.Equal([1, 3], BpeTokenizer.ReadTokenTypes(new GgufValue(GgufValueType.Array, new ushort[] { 1, 3 }, GgufValueType.UInt16), 2));
        Assert.Equal([1, 6], BpeTokenizer.ReadTokenTypes(new GgufValue(GgufValueType.Array, new byte[] { 1, 6 }, GgufValueType.UInt8), 2));
        Assert.Equal([4, 5], BpeTokenizer.ReadTokenTypes(new GgufValue(GgufValueType.Array, new long[] { 4, 5 }, GgufValueType.Int64), 2));
        Assert.Equal([1, 1, 1], BpeTokenizer.ReadTokenTypes(null, 3));
        Assert.Throws<InvalidDataException>(() =>
            BpeTokenizer.ReadTokenTypes(new GgufValue(GgufValueType.Array, new float[] { 1, 3 }, GgufValueType.Float32), 2));
        Assert.Throws<InvalidDataException>(() =>
            BpeTokenizer.ReadTokenTypes(new GgufValue(GgufValueType.Array, new int[] { 1 }, GgufValueType.Int32), 2));
        Assert.Throws<InvalidDataException>(() =>
            BpeTokenizer.ReadTokenTypes(new GgufValue(GgufValueType.Array, new ulong[] { ulong.MaxValue, 1 }, GgufValueType.UInt64), 2));
    }

    [Fact]
    public void RejectsUnsupportedPreTokenizer()
    {
        BpeTokenizer.EnsurePreTokenizerSupported("qwen2");
        BpeTokenizer.EnsurePreTokenizerSupported("deepseek-r1-qwen");
        var e = Assert.Throws<NotSupportedException>(() => BpeTokenizer.EnsurePreTokenizerSupported("default"));
        Assert.Contains("'default'", e.Message);
        Assert.Throws<NotSupportedException>(() => BpeTokenizer.EnsurePreTokenizerSupported("llama-bpe"));
        Assert.Throws<NotSupportedException>(() => new BpeTokenizer(["a"], [1], [], -1, -1, -1, false, "gpt-2"));
    }

    /// <summary>Long single words (one \p{L}+ run) must tokenize in linear-ish time (llama.cpp's priority-queue BPE).</summary>
    [SkippableTheory]
    [InlineData("a", 20000)]
    [InlineData("天地玄黄宇宙洪荒", 500)]
    public void LongWordsAreFast(string unit, int repeat)
    {
        BpeTokenizer tok = fixture.Require();
        string text = string.Concat(Enumerable.Repeat(unit, repeat));
        string quarter = string.Concat(Enumerable.Repeat(unit, repeat / 4));
        tok.Encode("warm up");
        // Guards against a quadratic merge by how the time scales, not by a wall-clock bound (other test classes
        // and builds run in parallel and stall single attempts): 4x the text takes ~4x as long when the merge is
        // n log n, 16x when quadratic. The two lengths are timed alternately (so a stall hits both alike), best of
        // seven each; the small length runs in a batch of four calls so both cover the same amount of text. A
        // failing ratio is re-measured up to three times before the test fails.
        List<int> ids = [];
        TimeSpan full = TimeSpan.MaxValue, quarters = TimeSpan.MaxValue;
        double ratio = double.MaxValue;
        for (int round = 0; round < 3 && ratio >= 3.0; round++)
        {
            full = quarters = TimeSpan.MaxValue;
            for (int attempt = 0; attempt < 7; attempt++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                ids = tok.Encode(text);
                sw.Stop();
                full = sw.Elapsed < full ? sw.Elapsed : full;
                sw.Restart();
                for (int i = 0; i < 4; i++)
                {
                    tok.Encode(quarter);
                }
                sw.Stop();
                quarters = sw.Elapsed < quarters ? sw.Elapsed : quarters;
            }
            // Linear: ratio ~1; quadratic: ~4. Short absolute times are timer noise, so they always pass.
            ratio = full < TimeSpan.FromMilliseconds(50) ? 0 : full.TotalMilliseconds / Math.Max(quarters.TotalMilliseconds, 1.0);
        }
        Assert.True(ratio < 3.0,
            $"{text.Length} chars took {full.TotalMilliseconds:F1} ms, 4 x {quarter.Length} took {quarters.TotalMilliseconds:F1} ms");
        Assert.True(full < TimeSpan.FromSeconds(10), $"{text.Length} chars took {full}");
        Assert.Equal(text, tok.Decode(ids));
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

    [Trait("Category", "Model")]
    [SkippableFact]
    public void GgufTemplateLooksLikeChatMl()
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        Assert.True(ChatTemplate.LooksLikeChatMl(f.GetStringOrDefault("tokenizer.chat_template")));
        Assert.False(ChatTemplate.LooksLikeChatMl("{{ bos_token }}[INST] {{ content }} [/INST]"));
    }
}
