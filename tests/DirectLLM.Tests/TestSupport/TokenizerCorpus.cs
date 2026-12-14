using System.Text.Json;
using DirectLLM.Tokenizer;

namespace DirectLLM.TestSupport;

/// <summary>The tokenizer corpora of Data/gen_tokenizer_data.py: texts and the ids llama-tokenize gave them.</summary>
internal static class TokenizerCorpus
{
    public sealed record Case(string Text, int[] Ids);

    /// <summary>The cases of Data/<paramref name="file"/> (tokenizer_qwen3.json, tokenizer_qwen35.json, ...).</summary>
    public static List<Case> Load(string file)
    {
        using FileStream s = File.OpenRead(TestModels.DataFile(file));
        return JsonDocument.Parse(s).RootElement.EnumerateArray()
            .Select(e => new Case(e.GetProperty("text").GetString()!,
                e.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray()))
            .ToList();
    }

    /// <summary><paramref name="tokenizer"/> encodes every text of Data/<paramref name="file"/> (special tokens
    /// parsed) to llama-tokenize's ids; the failure lists every case that differs.</summary>
    public static void AssertMatches(BpeTokenizer tokenizer, string file)
    {
        var failures = new List<string>();
        foreach (Case c in Load(file))
        {
            int[] ids = tokenizer.Encode(c.Text, parseSpecial: true).ToArray();
            if (!ids.SequenceEqual(c.Ids))
            {
                failures.Add($"{JsonSerializer.Serialize(c.Text)}\n  expected [{string.Join(", ", c.Ids)}]\n" +
                    $"  actual   [{string.Join(", ", ids)}]");
            }
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }
}
