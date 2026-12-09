using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

[Trait("Category", "Model")]
public class GgufTests
{
    [SkippableFact]
    public void ParsesQwen3_06B()
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        Assert.Equal(3u, f.Version);
        Assert.Equal("qwen3", f.GetString("general.architecture"));
        Assert.Equal(28 * 11 + 2, f.Tensors.Count); // tied output: no output.weight
        Assert.Null(f.FindTensor("output.weight"));

        GgufTensor embd = f.GetTensor("token_embd.weight");
        Assert.Equal(GgmlType.Q8_0, embd.Type);
        Assert.Equal(new long[] { 1024, 151936 }, embd.Dims);
        Assert.Equal(151936L * 1024 / 32 * 34, embd.ByteSize);
        Assert.True(embd.FileOffset >= f.DataOffset && embd.FileOffset + embd.ByteSize <= f.FileLength);

        Assert.Equal(151936, f.GetArray<string>("tokenizer.ggml.tokens").Length);
        Assert.Equal(151645, f.GetInt32("tokenizer.ggml.eos_token_id"));

        ModelConfig c = ModelArchitectures.ReadConfig(f);
        Assert.Equal(28, c.LayerCount);
        Assert.Equal(1024, c.EmbeddingLength);
        Assert.Equal(16, c.HeadCount);
        Assert.Equal(8, c.HeadCountKv);
        Assert.Equal(128, c.HeadDim);
        Assert.Equal(3072, c.FeedForwardLength);
        Assert.Equal(1e6f, c.RopeFreqBase);
        Assert.False(c.IsMoe);
    }

    [SkippableFact]
    public void ParsesQwen3MoeConfig()
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(TestModels.Qwen3_30B_A3B));
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        Assert.True(c.IsMoe);
        Assert.Equal(128, c.ExpertCount);
        Assert.Equal(8, c.ExpertUsedCount);
        Assert.Equal(768, c.ExpertFeedForwardLength);
        Assert.Equal(48, c.LayerCount);
    }

    [Fact]
    public void RejectsGarbage()
    {
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, new byte[64]);
            Assert.Throws<InvalidDataException>(() => GgufFile.Open(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void RejectsTruncatedHeader()
    {
        string path = Path.GetTempFileName();
        try
        {
            using (var w = new BinaryWriter(File.Create(path)))
            {
                w.Write(0x46554747u); // GGUF
                w.Write(3u);
                w.Write(1L); // one tensor
                w.Write(1L); // one kv
                w.Write(100UL); // key length past the end
                w.Write(new byte[8]);
            }
            Assert.Throws<InvalidDataException>(() => GgufFile.Open(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void BlockGeometry()
    {
        Assert.Equal(34, GgmlTypeInfo.TypeSize(GgmlType.Q8_0));
        Assert.Equal(144, GgmlTypeInfo.TypeSize(GgmlType.Q4_K));
        Assert.Equal(210, GgmlTypeInfo.TypeSize(GgmlType.Q6_K));
        Assert.Equal(176, GgmlTypeInfo.TypeSize(GgmlType.Q5_K));
        Assert.Equal(256, GgmlTypeInfo.BlockSize(GgmlType.Q4_K));
        Assert.Equal(4096 / 256 * 144, GgmlTypeInfo.RowSize(GgmlType.Q4_K, 4096));
        Assert.Throws<InvalidDataException>(() => GgmlTypeInfo.RowSize(GgmlType.Q4_K, 100));
    }
}
