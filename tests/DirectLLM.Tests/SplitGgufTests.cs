using System.Runtime.InteropServices;
using DirectLLM.Gguf;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Tests;

/// <summary>Models split with gguf-split (<see cref="GgufSplitter"/> writes the same layout) load as one model from
/// any shard, with the logits of the unsplit file: the mmap path (Qwen3-0.6B) and the unbuffered expert arena whose
/// experts live in several shards (tiny Qwen4 MoE).</summary>
[Trait("Category", "Model")]
public sealed class SplitGgufTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dllm-split-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    [SkippableFact]
    public void ShardsOpenAsOneModelFromAnyShard()
    {
        string source = TestModels.Require(TestModels.Qwen3_06B);
        string[] shards = GgufSplitter.Split(source, _dir, 3);
        using GgufFile whole = GgufFile.Open(source);
        foreach (string shard in shards)
        {
            using GgufFile split = GgufFile.Open(shard);
            Assert.Equal(shards[0], split.Path);
            Assert.Equal(3, split.Shards.Count);
            Assert.Equal(shards.Sum(s => new FileInfo(s).Length), split.FileLength);
            Assert.Equal(whole.Tensors.Count, split.Tensors.Count);
            Assert.Equal(whole.Metadata.Count + 3, split.Metadata.Count);
            Assert.Equal([0, 1, 2], split.Tensors.Select(t => t.Shard).Distinct().Order());
            foreach (GgufTensor t in whole.Tensors.Where((_, i) => i % 50 == 0))
            {
                Assert.True(whole.TensorSpan(t).SequenceEqual(split.TensorSpan(split.GetTensor(t.Name))), t.Name);
            }
            Assert.Equal("Qwen3-0.6B-Q8_0", GgufFile.ModelName(shard));
        }
    }

    [SkippableFact]
    public void SplitQwen3LogitsMatchTheUnsplitFile()
    {
        string source = TestModels.Require(TestModels.Qwen3_06B);
        string[] shards = GgufSplitter.Split(source, _dir, 3);
        var options = new EngineOptions { Context = 512, Device = ComputeDevice.Cpu };
        using Engine whole = Engine.Load(source, options);
        using Engine split = Engine.Load(shards[2], options); // the last shard opens the whole model
        List<int> prompt = whole.Tokenizer.Encode("The capital of France is").ToList();
        using Session a = whole.CreateSession(), b = split.CreateSession();
        float[] x = a.Sync(prompt, out _), y = b.Sync(prompt, out _);
        Assert.Equal(0f, LogitsDiff.MaxAbsDiff(x, y));
    }

    [SkippableFact]
    public void SplitMoeReadsExpertsFromEveryShardThroughTheArena()
    {
        string source = TestModels.Require(TestModels.Qwen4Tiny);
        string[] shards = GgufSplitter.Split(source, _dir, 3);
        using (GgufFile f = GgufFile.Open(shards[0]))
        {
            Assert.True(f.Tensors.Where(t => t.Name.Contains("_exps.")).Select(t => t.Shard).Distinct().Count() > 1);
        }
        var options = new EngineOptions
        {
            Context = 1024,
            Device = ComputeDevice.Cpu,
            Tuning = new TuningOptions { ExpertSource = ExpertSource.Arena, PrefillBatch = 64 },
        };
        using Engine whole = Engine.Load(source, options);
        using Engine split = Engine.Load(shards[1], options);
        Assert.NotNull(split.ArenaSummary);
        List<int> prompt = whole.Tokenizer.Encode("Split files load as one model, experts and all.").ToList();
        using Session a = whole.CreateSession(), b = split.CreateSession();
        float[] x = a.Sync(prompt, out _), y = b.Sync(prompt, out _);
        Assert.Equal(0f, LogitsDiff.MaxAbsDiff(x, y));
        Assert.True(split.ExpertStats!.Value.ArenaMisses > 0);
    }

    [SkippableFact]
    public void MissingOrRenamedShardsAreReported()
    {
        string source = TestModels.Require(TestModels.Qwen4Tiny);
        string[] shards = GgufSplitter.Split(source, _dir, 3);
        File.Move(shards[1], shards[1] + ".bak");
        Assert.Throws<FileNotFoundException>(() => GgufFile.Open(shards[0]).Dispose());
        File.Move(shards[1] + ".bak", shards[1]);
        string renamed = Path.Combine(_dir, "renamed.gguf");
        File.Copy(shards[0], renamed);
        Assert.Throws<InvalidDataException>(() => GgufFile.Open(renamed).Dispose());
        // A shard of another split count is refused.
        string other = Path.Combine(_dir, GgufFile.ShardName("tiny", 0, 2));
        File.Copy(shards[0], other);
        Assert.Throws<InvalidDataException>(() => GgufFile.Open(other).Dispose());
    }

    /// <summary>A header-only model (the first bytes of each shard) has the opened model's tensor table.</summary>
    [SkippableFact]
    public void HeadersAloneGiveTheTensorTable()
    {
        string source = TestModels.Require(TestModels.Qwen4Tiny);
        string[] shards = GgufSplitter.Split(source, _dir, 3);
        using GgufFile opened = GgufFile.Open(shards[0]);
        var headers = shards.Select(p =>
        {
            byte[] all = File.ReadAllBytes(p);
            long n = GgufFile.HeaderLength(p, all, all.Length);
            return (Path.GetFileName(p), all[..(int)n], (long)all.Length);
        }).ToList();
        Assert.Throws<InvalidDataException>(() => GgufFile.HeaderLength("x", headers[0].Item2[..100], headers[0].Item3));
        using GgufFile header = GgufFile.FromHeaders(headers);
        Assert.False(header.HasData);
        Assert.Equal(opened.FileLength, header.FileLength);
        Assert.Equal(opened.Tensors.Select(t => (t.Name, t.Shard, t.FileOffset, t.ByteSize)),
            header.Tensors.Select(t => (t.Name, t.Shard, t.FileOffset, t.ByteSize)));
        Assert.Throws<InvalidOperationException>(() => header.TensorSpan(header.Tensors[0]).Length);
    }

    [Fact]
    public void ReadPlanNeverMergesAcrossFiles()
    {
        (FileReadOp[] ops, FileExtent[] pieces) = ExpertFileReader.Plan(
            [new(4096, 100, 0, File: 1), new(4196, 100, 100, File: 0), new(4196, 100, 200, File: 1)], 4096, 3 * 4096);
        Assert.Equal(2, ops.Length);
        Assert.Equal([0, 1], ops.Select(o => o.File));
        Assert.Equal(2, ops[1].PieceCount);
        Assert.All(pieces, p => Assert.Equal(p.File, ops.Single(o => p.Offset >= o.Offset && p.Offset < o.Offset + o.Length &&
            o.File == p.File).File));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public unsafe void ReaderReadsEachExtentFromItsFile(bool unbuffered)
    {
        Directory.CreateDirectory(_dir);
        string[] paths = [Path.Combine(_dir, "a.bin"), Path.Combine(_dir, "b.bin")];
        File.WriteAllBytes(paths[0], Enumerable.Range(0, 100_000).Select(i => (byte)i).ToArray());
        File.WriteAllBytes(paths[1], Enumerable.Range(0, 70_001).Select(i => (byte)(255 - i % 251)).ToArray());
        using var reader = new ExpertFileReader(paths, queueDepth: 2, maxReadBytes: 1 << 20, unbuffered);
        byte* buffer = (byte*)NativeMemory.Alloc(3000);
        try
        {
            reader.Read([new(5000, 1000, (nint)buffer, 1), new(5000, 1000, (nint)(buffer + 1000)),
                new(69_001, 1000, (nint)(buffer + 2000), 1)]);
            for (int i = 0; i < 1000; i++)
            {
                Assert.Equal((byte)(255 - (5000 + i) % 251), buffer[i]);
                Assert.Equal((byte)(5000 + i), buffer[1000 + i]);
                Assert.Equal((byte)(255 - (69_001 + i) % 251), buffer[2000 + i]);
            }
            Assert.Throws<ArgumentOutOfRangeException>(() => reader.Submit([new(70_000, 2, (nint)buffer, 1)]));
            Assert.Throws<ArgumentOutOfRangeException>(() => reader.Submit([new(0, 2, (nint)buffer, 2)]));
        }
        finally
        {
            NativeMemory.Free(buffer);
        }
    }
}
