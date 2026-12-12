using System.Text.Json.Nodes;
using DirectLLM.Gguf;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The shipped catalog (schema, validation, every entry plannable from its header) and the reduced
/// headers it stores: the inventory and plan from a stored header equal those from the real file.</summary>
public sealed class CatalogTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dllm-catalog-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_dir))
        {
            Directory.Delete(_dir, recursive: true);
        }
    }

    private static readonly HardwareInfo Gpu16Ram32 = new()
    {
        Adapter = "test GPU",
        GpuAvailable = true,
        VramBudget = 16UL << 30,
        DedicatedVram = 16UL << 30,
        AdapterDedicatedUsed = 0,
        RamTotal = 32UL << 30,
        RamAvailable = 24UL << 30,
    };

    [Fact]
    public void EmbeddedCatalogIsValidAndEveryEntryPlans()
    {
        Catalog catalog = Catalog.Embedded();
        Assert.NotEmpty(catalog.Entries);
        Assert.Equal("qwen3-0.6b-q8_0", catalog.Starter?.Id);
        Assert.Equal(catalog.Entries.OrderByDescending(e => e.Rank).Select(e => e.Id), catalog.Entries.Select(e => e.Id));
        foreach (CatalogEntry e in catalog.Entries)
        {
            using GgufFile header = e.OpenHeader();
            Assert.False(header.HasData);
            Assert.Equal(e.Arch, header.GetString("general.architecture"));
            Assert.Equal(e.Size, header.FileLength);
            Assert.Equal(e.Files.Count, header.Shards.Count);
            Assert.Equal(e.Quant, RepoFiles.QuantOf(GgufFile.ModelName(e.Files[0].Path)));
            Estimate estimate = Recommender.Plan(e, Gpu16Ram32);
            Assert.True(estimate.Error is null, $"{e.Id}: {estimate.Error}");
            Assert.True(estimate.TokensPerSecond > 0, e.Id);
        }
        // The Qwen4 GGUFs of ggml-org are split in three: one entry, three files.
        Assert.Contains(catalog.Entries, e => e.Arch == "qwen4exp" && e.Files.Count == 3);
        Assert.Contains(catalog.Entries, e => e.Arch == "qwen35moe");
        Assert.Contains(catalog.Entries, e => e.Arch == "qwen3moe");
    }

    private static JsonObject Doc() => JsonNode.Parse(File.ReadAllText(Path.Combine(TestModels.RepoRoot(),
        "src", "DirectLLM.Models", "catalog.json")))!.AsObject();

    private static JsonObject FirstEntry(JsonObject doc) => doc["entries"]![0]!.AsObject();

    [Fact]
    public void ParseRejectsInvalidEntries()
    {
        Assert.NotEmpty(Catalog.Parse(Doc().ToJsonString()).Entries);
        void Rejects(Action<JsonObject> change)
        {
            JsonObject doc = Doc();
            change(doc);
            Assert.Throws<InvalidDataException>(() => Catalog.Parse(doc.ToJsonString()));
        }
        Rejects(d => d["schema"] = 2);
        Rejects(d => FirstEntry(d)["revision"] = "main");
        Rejects(d => FirstEntry(d)["files"]![0]!["sha256"] = "abc");
        Rejects(d => FirstEntry(d)["files"]![0]!["size"] = 0);
        Rejects(d => FirstEntry(d)["id"] = "a/b");
        Rejects(d => d["entries"]![1]!["id"] = FirstEntry(d)["id"]!.GetValue<string>());
        Rejects(d => FirstEntry(d)["files"] = new JsonArray());
        // Shards out of order.
        Rejects(d =>
        {
            JsonArray files = d["entries"]!.AsArray().Select(e => e!.AsObject())
                .First(e => e["files"]!.AsArray().Count == 3)["files"]!.AsArray();
            JsonNode first = files[0]!.DeepClone();
            files[0] = files[1]!.DeepClone();
            files[1] = first;
        });
    }

    [Fact]
    public void UnknownArchitecturesAndNewerEntriesAreLeftOut()
    {
        JsonObject doc = Doc();
        int all = doc["entries"]!.AsArray().Count;
        FirstEntry(doc)["arch"] = "gemma4";
        doc["entries"]![1]!["minAppVersion"] = "999.0.0";
        Catalog c = Catalog.Parse(doc.ToJsonString());
        Assert.Equal(all - 2, c.Entries.Count);
    }

    [Fact]
    public void OverrideFileWinsWhenValid()
    {
        Directory.CreateDirectory(_dir);
        string path = Path.Combine(_dir, "catalog.json");
        JsonObject doc = Doc();
        doc["entries"] = new JsonArray(FirstEntry(doc).DeepClone());
        File.WriteAllText(path, doc.ToJsonString());
        Assert.Single(Catalog.Load(path).Entries);
        File.WriteAllText(path, "{ not json");
        var log = new List<string>();
        Assert.Equal("embedded", Catalog.Load(path, log.Add).Source);
        Assert.Single(log);
    }

    /// <summary>The Qwen3.5 and Qwen4 entries come with their vision encoder, the text-only Qwen3 ones without; pull
    /// appends it after the model's files, into the same folder (where the engine looks for it), only when asked.</summary>
    [Fact]
    public void ImageModelsComeWithTheirMmproj()
    {
        Catalog c = Catalog.Embedded();
        foreach (CatalogEntry e in c.Entries)
        {
            bool vision = e.Arch is "qwen35" or "qwen35moe" or "qwen4exp";
            Assert.True(vision == e.Mmproj is not null, e.Id);
        }
        CatalogEntry q4 = c.Find("qwen4-35b-a3b-q4_k_m")!;
        Assert.Equal("mmproj-Qwen4-35B-A3B-Q8_0.gguf", q4.Mmproj!.Path);
        var library = new ModelLibrary(_dir);
        DownloadRequest without = q4.Request(library), with = q4.Request(library, withMmproj: true);
        Assert.Equal(q4.Files.Count, without.Files.Count);
        Assert.Equal(q4.Files.Count + 1, with.Files.Count);
        Assert.Equal(without.LocalPaths[0], with.LocalPaths[0]);
        Assert.Equal(Path.Combine(with.Directory, q4.Mmproj.Path), with.LocalPaths[^1]);
        Assert.Equal(without.TotalBytes + q4.Mmproj.Size, with.TotalBytes);

        JsonObject doc = Doc();
        JsonObject entry = doc["entries"]!.AsArray().Select(n => n!.AsObject()).First(n => n["mmproj"] is not null);
        entry["mmproj"]!["path"] = "vision.gguf";
        Assert.Throws<InvalidDataException>(() => Catalog.Parse(doc.ToJsonString()));
    }

    [Fact]
    public void FindsEntriesByIdAndRepository()
    {
        Catalog c = Catalog.Embedded();
        Assert.Equal("qwen3-8b-q4_k_m", c.Find("Qwen3-8B-Q4_K_M")?.Id);
        Assert.Equal("qwen3-8b-q4_k_m", c.Find("Qwen/Qwen3-8B-GGUF", null)?.Id);
        Assert.Equal("qwen3-8b-q8_0", c.Find("qwen/qwen3-8b-gguf", "q8_0")?.Id);
        Assert.Null(c.Find("Qwen/Qwen3-8B-GGUF", "Q6_K"));
        Assert.Equal("qwen3-0.6b-q8_0", c.Find("Qwen/Qwen3-0.6B-GGUF", null)?.Id);
    }

    /// <summary>The open question of docs/design-app.md 4.4 (does a stored inventory plan like the file?), settled: the
    /// catalog stores reduced headers, and the inventory and plan computed from one equal the real file's.</summary>
    [Trait("Category", "Model")]
    [SkippableTheory]
    [InlineData("qwen3-0.6b-q8_0", "Qwen3-0.6B-Q8_0.gguf")]
    [InlineData("qwen3.5-0.8b-q8_0", "Qwen3.5-0.8B-Q8_0.gguf")]
    public void CatalogHeaderPlansLikeTheFile(string id, string file)
    {
        string path = TestModels.Require(Path.Combine(TestModels.ModelsDir, file));
        CatalogEntry entry = Catalog.Embedded().Find(id)!;
        Skip.If(new FileInfo(path).Length != entry.Size, $"{path} is not the catalog's file");
        using GgufFile real = GgufFile.Open(path);
        using GgufFile header = entry.OpenHeader();
        AssertSamePlan(real, header);
    }

    /// <summary>The reduction keeps a split model's tensor table and shard keys.</summary>
    [Trait("Category", "Model")]
    [SkippableFact]
    public void ReducedHeadersOfASplitModelPlanLikeTheFile()
    {
        string[] shards = GgufSplitter.Split(TestModels.Require(TestModels.Qwen4Tiny), _dir, 3);
        using GgufFile real = GgufFile.Open(shards[0]);
        IReadOnlyList<byte[]> reduced = GgufHeader.ReduceAll(real);
        Assert.All(reduced, r => Assert.InRange(r.Length, 1, 1 << 20));
        using GgufFile header = GgufHeader.Open(GgufFile.ModelName(shards[0]), reduced, real.Shards.Select(s => s.Length).ToArray());
        Assert.Equal(real.Tensors.Select(t => (t.Name, t.Shard, t.Type, t.ByteSize)),
            header.Tensors.Select(t => (t.Name, t.Shard, t.Type, t.ByteSize)));
        AssertSamePlan(real, header);
    }

    private static void AssertSamePlan(GgufFile real, GgufFile header)
    {
        ModelInventory a = ModelInventory.FromGguf(real), b = ModelInventory.FromGguf(header);
        Assert.Equal((a.Config.Architecture, a.Config.LayerCount, a.Config.EmbeddingLength, a.Config.VocabSize,
                a.Config.ExpertCount, a.Config.ContextLength, a.Config.NextnLayers),
            (b.Config.Architecture, b.Config.LayerCount, b.Config.EmbeddingLength, b.Config.VocabSize,
                b.Config.ExpertCount, b.Config.ContextLength, b.Config.NextnLayers));
        Assert.Equal(a.AttentionBytes, b.AttentionBytes);
        Assert.Equal(a.FfnBytes, b.FfnBytes);
        Assert.Equal(a.MoeSharedBytes, b.MoeSharedBytes);
        Assert.Equal(a.ExpertBytes, b.ExpertBytes);
        Assert.Equal(a.ExpertSlotBytes, b.ExpertSlotBytes);
        Assert.Equal(a.ExpertGpuSupported, b.ExpertGpuSupported);
        Assert.Equal(a.HeadTensorBytes, b.HeadTensorBytes);
        Assert.Equal(a.HeadRows, b.HeadRows);
        Assert.Equal(a.EmbeddingBytes, b.EmbeddingBytes);
        Assert.Equal(a.FileBytes, b.FileBytes);
        Assert.Equal(a.LayerArenaRequests!.SelectMany(x => x), b.LayerArenaRequests!.SelectMany(x => x));
        Assert.Equal(a.HeadArenaRequests, b.HeadArenaRequests);
        Assert.Equal(a.StreamLayerBytes, b.StreamLayerBytes);
        Assert.Equal(a.LayerKernels, b.LayerKernels);
        Assert.Equal(a.HeadKernels, b.HeadKernels);
        Assert.Equal(a.PleTableBytes, b.PleTableBytes);
        Assert.Equal(a.MtpArenaRequests, b.MtpArenaRequests);
        foreach (HardwareInfo hw in new[] { Gpu16Ram32, Gpu16Ram32 with { VramBudget = 2UL << 30, DedicatedVram = 2UL << 30 },
                     new HardwareInfo { RamTotal = 8UL << 30, RamAvailable = 4UL << 30 } })
        {
            PlacementPlan x = Engine.Plan(real, hw).Plan, y = Engine.Plan(header, hw).Plan;
            Assert.Equal(x.Describe(), y.Describe());
            Assert.Equal(x.EstimatedTokensPerSecond, y.EstimatedTokensPerSecond);
        }
    }
}
