using System.CommandLine;
using System.Text.Json;
using System.Text.Json.Serialization;
using DirectLLM.Models;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev catalog</c>: builds <c>catalog.json</c> from a list of sources (repository, quant, id, rank)
/// with the live Hub (each entry's commit, sizes, SHA-256 and reduced GGUF headers, a few MiB read per file), or
/// verifies an existing catalog against it.</summary>
internal static class CatalogCommand
{
    /// <summary>One line of the sources file.</summary>
    internal sealed record Source(
        [property: JsonPropertyName("id")] string Id,
        [property: JsonPropertyName("name")] string Name,
        [property: JsonPropertyName("repo")] string Repo,
        [property: JsonPropertyName("quant")] string? Quant,
        [property: JsonPropertyName("file")] string? File,
        [property: JsonPropertyName("rank")] int Rank,
        [property: JsonPropertyName("starter")] bool Starter = false,
        [property: JsonPropertyName("revision")] string? Revision = null,
        [property: JsonPropertyName("mmproj")] string? Mmproj = null);

    public static Command Create()
    {
        var sources = new Argument<string>("sources") { Description = "Sources file (src/DirectLLM.Models/catalog-sources.json), or with --verify a catalog file" };
        var output = new Option<string?>("--out") { Description = "Catalog file to write (default: print)" };
        var verify = new Option<bool>("--verify") { Description = "Check the catalog's files (name, size, SHA-256) against the Hub instead" };
        var endpoint = new Option<string?>("--endpoint") { Description = "Hugging Face endpoint (default: HF_ENDPOINT, else huggingface.co)" };
        var cmd = new Command("catalog", "Build catalog.json from the Hugging Face API, or verify one") { sources, output, verify, endpoint };
        cmd.SetAction(async (r, ct) =>
        {
            using var client = new HuggingFaceClient(r.GetValue(endpoint),
                Environment.GetEnvironmentVariable(HuggingFaceClient.TokenVariable));
            string path = r.GetValue(sources)!;
            if (r.GetValue(verify))
            {
                Catalog catalog = Catalog.Parse(File.ReadAllText(path), path);
                IReadOnlyList<string> problems = await CatalogVerifier.VerifyAsync(client, catalog.Entries, ct);
                foreach (string p in problems)
                {
                    Console.WriteLine(p);
                }
                Console.WriteLine(problems.Count == 0
                    ? $"{catalog.Entries.Count} entries match the Hub"
                    : $"{problems.Count} problem(s) in {catalog.Entries.Count} entries");
                return problems.Count == 0 ? 0 : 1;
            }
            Source[] list = JsonSerializer.Deserialize<Source[]>(File.ReadAllText(path)) ?? [];
            var entries = new List<CatalogEntry>();
            foreach (Source s in list)
            {
                Console.Error.WriteLine($"{s.Id}: {s.Repo} {s.Quant ?? s.File}");
                using RemoteModel remote = await RemoteModel.ResolveAsync(client, s.Repo, s.Revision, s.Quant, s.File, ct);
                if (remote.Unsupported is { } why)
                {
                    Console.Error.WriteLine($"  skipped: {why}");
                    continue;
                }
                CatalogEntry entry = remote.ToEntry(s.Id, s.Name, s.Rank, s.Starter);
                if (s.Mmproj is { } mmproj)
                {
                    HfFile f = (await client.ListFilesAsync(s.Repo, remote.Commit, ct))
                        .FirstOrDefault(f => f.Path.Equals(mmproj, StringComparison.Ordinal))
                        ?? throw new InvalidDataException($"{s.Repo}@{remote.Commit} has no {mmproj}");
                    entry = entry with
                    {
                        Mmproj = new CatalogCompanion
                        {
                            Path = f.Path,
                            Size = f.Size,
                            Sha256 = f.Sha256 ?? throw new InvalidDataException($"{s.Repo}/{f.Path} is not an LFS file: no SHA-256"),
                        },
                    };
                    Console.Error.WriteLine($"  vision encoder {f.Path}, {Format.Bytes(f.Size)}");
                }
                entries.Add(entry);
                Console.Error.WriteLine($"  {remote.Architecture}, {remote.Choice.Files.Count} file(s), {Format.Bytes(remote.Choice.Size)}, commit {remote.Commit}, {remote.License ?? "no licence tag"}");
            }
            string json = Catalog.Serialize(new CatalogDocument
            {
                Schema = Catalog.Schema,
                Updated = DateTime.UtcNow.ToString("yyyy-MM-dd"),
                Entries = entries,
            });
            Catalog.Parse(json); // validate before writing
            if (r.GetValue(output) is { } outPath)
            {
                File.WriteAllText(outPath, json + "\n");
                Console.Error.WriteLine($"Wrote {entries.Count} entries to {outPath}");
            }
            else
            {
                Console.WriteLine(json);
            }
            return 0;
        });
        return cmd;
    }
}
