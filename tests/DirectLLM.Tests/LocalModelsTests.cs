using System.Security.Cryptography;
using DirectLLM.Gguf;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>Finding catalog entries among the files on this PC: by name and size, by SHA-256 under another name, by
/// tensors for merged shards; untracked models keep their architecture; installed entries win ties.</summary>
public sealed class LocalModelsTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dllm-local-{Guid.NewGuid():N}");

    public LocalModelsTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private static CatalogEntry Entry(string id, string name, int rank, params CatalogFile[] files) => new()
    {
        Id = id,
        Name = name,
        Arch = "qwen3",
        Quant = "Q4_K_M",
        Rank = rank,
        Repo = "o/" + name,
        Revision = new string('a', 40),
        Files = files.Length > 0 ? files : [File(id + ".gguf", 1L << 30)],
    };

    private static CatalogFile File(string path, long size, string? sha = null, string header = "x") =>
        new() { Path = path, Size = size, Sha256 = sha ?? new string('0', 64), Header = header };

    private string Write(string name, byte[] bytes)
    {
        string path = Path.Combine(_dir, name);
        System.IO.File.WriteAllBytes(path, bytes);
        return path;
    }

    [Fact]
    public void NameAndSizeOrSha256FindAnEntryWithoutReadingTheHeader()
    {
        byte[] bytes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        string sha = Convert.ToHexStringLower(SHA256.HashData(bytes));
        CatalogEntry entry = Entry("m", "M", 1, File("M-Q4_K_M.gguf", bytes.Length, sha));
        Write("M-Q4_K_M.gguf", bytes);
        Directory.CreateDirectory(Path.Combine(_dir, "sub"));
        Write(Path.Combine("sub", "renamed.gguf"), bytes);
        Write("other.gguf", [1, 2, 3]); // not a GGUF: left out

        IReadOnlyList<LocalModel> found = LocalModels.Scan([_dir, _dir, Path.Combine(_dir, "missing")], [entry]);
        Assert.Equal(2, found.Count); // found once each, though the folder is given twice
        Assert.Equal(LocalMatch.NameAndSize, found.Single(m => m.Name == "M-Q4_K_M").Match);
        LocalModel renamed = found.Single(m => m.Name == "renamed");
        Assert.Equal(LocalMatch.Sha256, renamed.Match);
        Assert.Same(entry, renamed.Entry);

        // Same size, other bytes: no match, and not a model either.
        Write("sub/renamed.gguf", [9, 9, 9, 9, 9, 9, 9, 9, 9, 9]);
        Assert.Null(LocalModels.Inspect(Path.Combine(_dir, "sub", "renamed.gguf"), [entry]));
    }

    /// <summary>A split catalog entry, found both as its shards and as one merged file; an untracked model of the same
    /// name with other tensors is listed with its architecture and the entry it is not.</summary>
    [Trait("Category", "Model")]
    [SkippableFact]
    public void ShardsAndAMergedFileAreTheEntry()
    {
        string source = TestModels.Require(TestModels.Qwen4Tiny);
        string shardDir = Path.Combine(_dir, "shards");
        string[] shards = GgufSplitter.Split(source, shardDir, 3);
        IReadOnlyList<byte[]> reduced;
        using (GgufFile real = GgufFile.Open(shards[0]))
        {
            reduced = GgufHeader.ReduceAll(real);
        }
        CatalogEntry entry = Entry("tiny", "tiny", 1, shards.Select((s, i) =>
            File(Path.GetFileName(s), new FileInfo(s).Length, header: Convert.ToBase64String(reduced[i]))).ToArray()) with
        {
            Arch = "qwen4exp",
        };

        LocalModel split = Assert.Single(LocalModels.Scan([shardDir], [entry]));
        Assert.Equal(LocalMatch.NameAndSize, split.Match);
        Assert.Equal(shards[0], split.Path);

        string merged = Path.Combine(_dir, GgufFile.ModelName(shards[0]) + ".gguf");
        System.IO.File.Copy(source, merged);
        LocalModel one = LocalModels.Inspect(merged, [entry])!;
        Assert.Equal(LocalMatch.MergedShards, one.Match);

        string other = Path.Combine(_dir, "other", GgufFile.ModelName(shards[0]) + ".gguf");
        Directory.CreateDirectory(Path.GetDirectoryName(other)!);
        System.IO.File.Copy(TestModels.Require(TestModels.Qwen4Wide), other);
        LocalModel untracked = LocalModels.Inspect(other, [entry])!;
        Assert.Null(untracked.Entry);
        Assert.Same(entry, untracked.NameTwin);
        Assert.Equal("qwen4exp", untracked.Arch);
        Assert.True(LocalModels.Supported(untracked));
    }

    [Fact]
    public void AnInstalledQuantizationWinsATie()
    {
        CatalogEntry q4 = Entry("m-q4", "M", 2), q8 = Entry("m-q8", "M", 1), n = Entry("n", "N", 0);
        var survey = new MachineSurvey
        {
            Hardware = new HardwareInfo { GpuAvailable = true, DedicatedVram = 16UL << 30, RamTotal = 32UL << 30 },
            Calibrated = true, Folder = "x", FreeDisk = 1L << 40,
        };
        Func<CatalogEntry, HardwareInfo, Estimate> plan = (e, _) => new Estimate { Entry = e, TokensPerSecond = 100, Fit = FitKind.Vram };
        Recommendation r = Recommender.Recommend([q4, q8, n], survey, e => e.Id == "m-q8", plan);
        Assert.Equal("m-q8", r.MostCapable!.Entry.Id);
        // Another model installed is no tie: the higher rank stays.
        r = Recommender.Recommend([q4, q8, n], survey, e => e.Id == "n", plan);
        Assert.Equal("m-q4", r.MostCapable!.Entry.Id);
        // An installed quantization too slow for the pick does not take it.
        plan = (e, _) => new Estimate { Entry = e, TokensPerSecond = e.Id == "m-q8" ? 1 : 100, Fit = FitKind.Vram };
        r = Recommender.Recommend([q4, q8, n], survey, e => e.Id == "m-q8", plan);
        Assert.Equal("m-q4", r.MostCapable!.Entry.Id);
    }
}
