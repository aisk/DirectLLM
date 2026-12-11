using DirectLLM.Models;

namespace DirectLLM.Tests;

/// <summary>What <c>dllm pull</c> and <c>-m</c> accept, the choice of files in a repository, and the resolution of
/// <c>-m</c> against the download folder.</summary>
public sealed class ModelReferenceTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dllm-lib-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    [Theory]
    [InlineData("qwen3-0.6b-q8_0", "qwen3-0.6b-q8_0", null, null, null, null)]
    [InlineData("Qwen/Qwen3-8B-GGUF", null, "Qwen/Qwen3-8B-GGUF", null, null, null)]
    [InlineData("unsloth/Qwen3.5-9B-GGUF:Q4_K_M", null, "unsloth/Qwen3.5-9B-GGUF", "Q4_K_M", null, null)]
    [InlineData("https://huggingface.co/Qwen/Qwen3-8B-GGUF", null, "Qwen/Qwen3-8B-GGUF", null, null, null)]
    [InlineData("https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/v1", null, "Qwen/Qwen3-8B-GGUF", null, "v1", null)]
    [InlineData("hf.co/Qwen/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q8_0.gguf", null, "Qwen/Qwen3-8B-GGUF", null, "main", "Qwen3-8B-Q8_0.gguf")]
    [InlineData("https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf?download=true",
        null, "unsloth/Qwen4-35B-A3B-GGUF", null, "main", "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf")]
    public void ParsesEveryForm(string text, string? id, string? repo, string? quant, string? revision, string? file)
    {
        ModelReference r = ModelReference.Parse(text)!;
        Assert.Equal((id, repo, quant, revision, file), (r.CatalogId, r.Repo, r.Quant, r.Revision, r.File));
    }

    [Theory]
    [InlineData("")]
    [InlineData("C:\\models\\x")]
    [InlineData("https://huggingface.co/Qwen")]
    public void RejectsWhatIsNoReference(string text) => Assert.Null(ModelReference.Parse(text));

    [Theory]
    [InlineData("Qwen3-8B-Q4_K_M.gguf", "Q4_K_M")]
    [InlineData("Qwen3-0.6B-Q8_0.gguf", "Q8_0")]
    [InlineData("Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL")]
    [InlineData("Qwen3.5-9B-IQ4_XS.gguf", "IQ4_XS")]
    [InlineData("Qwen3.5-0.8B-BF16.gguf", "BF16")]
    [InlineData("qwen3-30b-a3b-q4_k_m-00002-of-00003.gguf", "Q4_K_M")]
    [InlineData("model.gguf", null)]
    public void QuantFromTheFileName(string name, string? quant) => Assert.Equal(quant, RepoFiles.QuantOf(name));

    private static HfFile F(string path, long size = 100) => new(path, size, new string('0', 64));

    [Fact]
    public void GroupsShardsAndLeavesAddOnsOut()
    {
        IReadOnlyList<GgufChoice> choices = RepoFiles.Choices(
        [
            F("README.md"), F("mmproj-F16.gguf"), F("MTP/mtp-Q8_0.gguf"), F("m-imatrix.gguf"), F("m-Q8_0.gguf", 50),
            F("Q4_K_M/m-Q4_K_M-00002-of-00002.gguf", 30), F("Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", 20),
            F("BF16/m-BF16-00001-of-00002.gguf"), // incomplete set
        ]);
        Assert.Equal(["m-Q4_K_M", "m-Q8_0"], choices.Select(c => c.Name));
        GgufChoice split = choices[0];
        Assert.Equal(["Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", "Q4_K_M/m-Q4_K_M-00002-of-00002.gguf"], split.Files.Select(f => f.Path));
        Assert.Equal(50, split.Size);
        Assert.Equal("Q4_K_M", split.Quant);
    }

    [Fact]
    public void SelectsByQuantFileOrDefault()
    {
        IReadOnlyList<GgufChoice> choices = RepoFiles.Choices([F("m-Q8_0.gguf"), F("m-Q4_K_M.gguf"), F("m-Q6_K.gguf")]);
        Assert.Equal("m-Q4_K_M", RepoFiles.Select(choices, "o/r", null, null).Name);
        Assert.Equal("m-Q8_0", RepoFiles.Select(choices, "o/r", "q8_0", null).Name);
        Assert.Equal("m-Q6_K", RepoFiles.Select(choices, "o/r", null, "m-Q6_K.gguf").Name);
        DownloadException e = Assert.Throws<DownloadException>(() => RepoFiles.Select(choices, "o/r", "Q2_K", null));
        Assert.Contains("Q8_0", e.Message);
        IReadOnlyList<GgufChoice> one = RepoFiles.Choices([F("only-Q8_0.gguf")]);
        Assert.Equal("only-Q8_0", RepoFiles.Select(one, "o/r", null, null).Name);
        Assert.Throws<DownloadException>(() => RepoFiles.Select(RepoFiles.Choices([F("a-Q8_0.gguf"), F("b-Q6_K.gguf")]), "o/r", null, null));
    }

    [Fact]
    public void ResolvesCatalogIdsAndRepositoriesInTheLibrary()
    {
        var locations = new ModelLocations(_dir);
        ModelLibrary library = locations.Library;
        Catalog catalog = Catalog.Embedded();
        Assert.Equal(("model.gguf", null), ModelResolver.Resolve("model.gguf", catalog, locations));
        Assert.Equal(("unknown-id", null), ModelResolver.Resolve("unknown-id", catalog, locations));
        (string _, string? error) = ModelResolver.Resolve("qwen3-0.6b-q8_0", catalog, locations);
        Assert.Contains("dllm pull qwen3-0.6b-q8_0", error);
        // A downloaded catalog file (the size is what counts as complete).
        CatalogEntry entry = catalog.Find("qwen3-0.6b-q8_0")!;
        string path = entry.Request(library).LocalPaths[0];
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using (var f = File.Create(path))
        {
            f.SetLength(entry.Size);
        }
        Assert.Equal((path, null), ModelResolver.Resolve("qwen3-0.6b-q8_0", catalog, locations));
        Assert.Equal((path, null), ModelResolver.Resolve("Qwen/Qwen3-0.6B-GGUF", catalog, locations));
        Assert.Equal((path, null), ModelResolver.Resolve("Qwen/Qwen3-0.6B-GGUF:Q8_0", catalog, locations));
        Assert.NotNull(ModelResolver.Resolve("Qwen/Qwen3-0.6B-GGUF:Q4_K_M", catalog, locations).Error);
        Assert.Equal([path], library.Models());
        Assert.Equal(Path.Combine(_dir, "Qwen", "Qwen3-0.6B-GGUF"), Path.GetDirectoryName(path));
    }

    [Fact]
    public void ResolvesNamesInTheOtherFolders()
    {
        // A flat folder of the user's (as d:\downloads) and an earlier download folder, beside an empty download folder.
        string flat = Path.Combine(_dir, "flat");
        string earlier = Path.Combine(_dir, "earlier");
        var locations = new ModelLocations(Path.Combine(_dir, "root"), [flat, earlier, flat]);
        Assert.Equal([flat, earlier], locations.Folders);
        Catalog catalog = Catalog.Embedded();
        CatalogEntry entry = catalog.Find("qwen3-0.6b-q8_0")!;
        string copy = Create(Path.Combine(flat, Path.GetFileName(entry.Files[0].Path)), entry.Size);
        string other = Create(Path.Combine(flat, "sub", "My-Model-Q4_K_M.gguf"), 10);
        string pulled = Create(new ModelLibrary(earlier).Request("Qwen/Qwen3-8B-GGUF", "main",
            [new DownloadFile("Qwen3-8B-Q8_0.gguf", 10, "")]).LocalPaths[0], 10);

        Assert.Equal((copy, null), ModelResolver.Resolve("qwen3-0.6b-q8_0", catalog, locations)); // by name and size
        Assert.Equal((copy, null), ModelResolver.Resolve(Path.GetFileName(copy), catalog, locations));
        Assert.Equal((other, null), ModelResolver.Resolve("My-Model-Q4_K_M.gguf", catalog, locations));
        Assert.Equal((other, null), ModelResolver.Resolve("my-model-q4_k_m", catalog, locations));
        Assert.Equal((pulled, null), ModelResolver.Resolve("Qwen/Qwen3-8B-GGUF:Q8_0", catalog, locations));
        Assert.Equal(("missing.gguf", null), ModelResolver.Resolve("missing.gguf", catalog, locations));

        // Another size under the catalog's name is not the entry.
        File.Delete(copy);
        Create(copy, entry.Size - 1);
        Assert.NotNull(ModelResolver.Resolve("qwen3-0.6b-q8_0", catalog, locations).Error);
    }

    [Fact]
    public void LocationsComeFromTheFlagTheSharedFileAndTheEnvironment()
    {
        string file = Path.Combine(_dir, "models.json");
        Assert.Null(ModelFoldersFile.Read(file));
        ModelLocations none = ModelLocations.Load(configFile: file, environment: false);
        Assert.Equal(Path.GetFullPath(ModelLocations.DefaultRoot), none.Root);
        Assert.Empty(none.Folders);

        new ModelFoldersFile { DownloadFolder = Path.Combine(_dir, "dl") }.WithFolder(@"D:\downloads").WithFolder(@"d:\Downloads")
            .Write(file);
        ModelLocations shared = ModelLocations.Load(configFile: file, environment: false);
        Assert.Equal(Path.Combine(_dir, "dl"), shared.Root);
        Assert.Equal([@"D:\downloads"], shared.Folders);
        Assert.Equal([Path.Combine(_dir, "dl"), @"D:\downloads"], shared.All);

        ModelLocations flag = ModelLocations.Load(Path.Combine(_dir, "flag"), [@"E:\models", @"D:\downloads\"], configFile: file, environment: false);
        Assert.Equal(Path.Combine(_dir, "flag"), flag.Root);
        Assert.Equal([@"E:\models", @"D:\downloads\"], flag.Folders);

        Assert.Empty(ModelFoldersFile.Read(file)!.WithoutFolder(@"d:\downloads").Folders);
        File.WriteAllText(file, "{ not json");
        Assert.Null(ModelFoldersFile.Read(file));
    }

    private static string Create(string path, long size)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using var f = File.Create(path);
        f.SetLength(size);
        return path;
    }
}
