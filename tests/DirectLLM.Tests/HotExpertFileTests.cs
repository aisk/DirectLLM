using DirectLLM.Gpu;

namespace DirectLLM.Tests;

/// <summary>The hot-expert list (<see cref="HotExpertFile"/>): a round trip, and every file a load must not use
/// (another model identity or shape, a truncated or damaged file) is refused with a reason.</summary>
public class HotExpertFileTests
{
    private const string Id = "0123456789abcdef0123456789abcdef";
    private const string OtherId = "fedcba9876543210fedcba9876543210";
    private static readonly HotExpert[] List = [new(3, 7), new(0, 127), new(47, 0), new(12, 64)];

    [Fact]
    public void RoundTripKeepsTheOrder()
    {
        byte[] data = HotExpertFile.Encode(Id, 48, 128, List);
        Assert.Equal(List, HotExpertFile.Decode(data, Id, 48, 128, out string? problem));
        Assert.Null(problem);
        Assert.Empty(HotExpertFile.Decode(HotExpertFile.Encode(Id, 48, 128, []), Id, 48, 128, out _)!);
    }

    [Fact]
    public void AnotherModelsListIsNotUsed()
    {
        byte[] data = HotExpertFile.Encode(OtherId, 48, 128, List);
        Assert.Null(HotExpertFile.Decode(data, Id, 48, 128, out string? problem));
        Assert.Contains("another model", problem);
        // Same identity, another shape (a header that changed without the identity: refused all the same).
        Assert.Null(HotExpertFile.Decode(HotExpertFile.Encode(Id, 48, 128, List), Id, 40, 128, out problem));
        Assert.Contains("40", problem);
        Assert.Null(HotExpertFile.Decode(HotExpertFile.Encode(Id, 48, 128, List), Id, 48, 256, out problem));
        Assert.NotNull(problem);
    }

    [Fact]
    public void TruncatedOrDamagedFilesAreNotUsed()
    {
        byte[] data = HotExpertFile.Encode(Id, 48, 128, List);
        for (int length = 0; length < data.Length; length++)
        {
            Assert.Null(HotExpertFile.Decode(data.AsSpan(0, length), Id, 48, 128, out string? problem));
            Assert.NotNull(problem);
        }
        for (int i = 0; i < data.Length; i++)
        {
            byte[] bad = (byte[])data.Clone();
            bad[i] ^= 0x20;
            Assert.Null(HotExpertFile.Decode(bad, Id, 48, 128, out string? problem));
            Assert.NotNull(problem);
        }
        Assert.Null(HotExpertFile.Decode([.. data, 0], Id, 48, 128, out _));
        Assert.Null(HotExpertFile.Decode("not a list at all"u8.ToArray(), Id, 48, 128, out _));
    }

    [Fact]
    public void RepeatedEntriesAreDroppedAndOutOfRangeOnesRefused()
    {
        byte[] data = HotExpertFile.Encode(Id, 48, 128, [new(1, 2), new(1, 2), new(5, 6)]);
        Assert.Equal([new HotExpert(1, 2), new HotExpert(5, 6)], HotExpertFile.Decode(data, Id, 48, 128, out _));
        Assert.Throws<ArgumentOutOfRangeException>(() => HotExpertFile.Encode(Id, 48, 128, [new(48, 0)]));
        Assert.Throws<ArgumentOutOfRangeException>(() => HotExpertFile.Encode(Id, 48, 128, [new(0, 128)]));
        Assert.Throws<ArgumentException>(() => HotExpertFile.Encode("short", 48, 128, List));
    }

    [Fact]
    public void WriteAndReadAFile()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-hot-" + Guid.NewGuid().ToString("N"));
        try
        {
            string path = HotExpertFile.PathFor(dir, Id);
            Assert.Null(HotExpertFile.TryRead(path, Id, 48, 128, out string? problem));
            Assert.Null(problem); // no file yet: nothing to report
            HotExpertFile.Write(path, Id, 48, 128, List);
            HotExpertFile.Write(path, Id, 48, 128, List.Reverse().ToArray()); // replaces it
            Assert.Equal(List.Reverse(), HotExpertFile.TryRead(path, Id, 48, 128, out problem));
            Assert.Equal([Path.GetFileName(path)], Directory.GetFiles(Path.GetDirectoryName(path)!).Select(Path.GetFileName));
            File.WriteAllBytes(path, File.ReadAllBytes(path)[..^3]);
            Assert.Null(HotExpertFile.TryRead(path, Id, 48, 128, out problem));
            Assert.NotNull(problem);
            Assert.Null(HotExpertFile.TryRead(HotExpertFile.PathFor(dir, OtherId), OtherId, 48, 128, out problem));
            Assert.Null(problem);
        }
        finally
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
    }

    [Fact]
    public void MergePutsTheCacheFirstAndKeepsTheRestOfTheLastList()
    {
        HotExpert[] cache = [new(1, 1), new(2, 2)];
        HotExpert[] last = [new(2, 2), new(3, 3), new(4, 4), new(5, 5)];
        Assert.Equal([new(1, 1), new(2, 2), new(3, 3), new(4, 4)], HotExpertFile.Merge(cache, last, 4));
        Assert.Equal(cache, HotExpertFile.Merge(cache, last, 2));
        Assert.Equal(last, HotExpertFile.Merge([], last, 100));
    }
}
