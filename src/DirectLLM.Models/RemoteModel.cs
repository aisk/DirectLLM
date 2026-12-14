using DirectLLM.Gguf;
using DirectLLM.Runtime;

namespace DirectLLM.Models;

/// <summary>A model in a Hugging Face repository, resolved to a commit and a set of files, with its GGUF header read
/// from the start of each file (a few MiB, no weights). It is what <c>dllm pull</c> downloads for a repository that is
/// not in the catalog, and what <c>dllm dev catalog</c> turns into a catalog entry.</summary>
public sealed class RemoteModel : IDisposable
{
    private RemoteModel(string repo, string commit, string? license, GgufChoice choice, GgufFile header)
    {
        Repo = repo;
        License = license;
        Commit = commit;
        Choice = choice;
        Header = header;
    }

    public string Repo { get; }

    /// <summary>The commit every request of this model uses.</summary>
    public string Commit { get; }

    public GgufChoice Choice { get; }

    /// <summary>The repository's licence tag (e.g. apache-2.0), or null.</summary>
    public string? License { get; }

    /// <summary>The header-only model (every shard's tensor table).</summary>
    internal GgufFile Header { get; }

    /// <summary>The architecture from the header.</summary>
    public string Architecture => Header.GetStringOrDefault("general.architecture") ?? "?";

    /// <summary>Why this build cannot run the model, or null.</summary>
    public string? Unsupported
    {
        get
        {
            if (!ModelArchitectures.SupportedNames.Contains(Architecture))
            {
                return $"architecture '{Architecture}' is not supported (supported: {string.Join(", ", ModelArchitectures.SupportedNames)})";
            }
            try
            {
                ModelArchitectures.Resolve(Header);
                return null;
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException or KeyNotFoundException)
            {
                return e.Message;
            }
        }
    }

    /// <summary>Resolves <paramref name="revision"/> to a commit, picks the files for <paramref name="quant"/> /
    /// <paramref name="file"/> (<see cref="RepoFiles.Select"/>) and reads their headers.</summary>
    public static async Task<RemoteModel> ResolveAsync(HuggingFaceClient client, string repo, string? revision,
        string? quant, string? file, CancellationToken ct = default)
    {
        (string commit, string? license) = await client.GetRevisionAsync(repo, revision ?? "main", ct).ConfigureAwait(false);
        IReadOnlyList<HfFile> files = await client.ListFilesAsync(repo, commit, ct).ConfigureAwait(false);
        GgufChoice choice = RepoFiles.Select(RepoFiles.Choices(files), repo, quant, file);
        return await FromChoiceAsync(client, repo, commit, license, choice, ct).ConfigureAwait(false);
    }

    /// <summary>Reads the headers of <paramref name="choice"/>, a model of <paramref name="repo"/> at
    /// <paramref name="commit"/> from a listing the caller already made (the app lists a repository first and reads
    /// the header of the file the user picks).</summary>
    public static async Task<RemoteModel> FromChoiceAsync(HuggingFaceClient client, string repo, string commit,
        string? license, GgufChoice choice, CancellationToken ct = default)
    {
        var headers = new List<(string, byte[], long)>();
        foreach (HfFile f in choice.Files)
        {
            byte[] bytes = await GgufHeader.FetchAsync(client, repo, commit, f, ct).ConfigureAwait(false);
            headers.Add((Path.GetFileName(f.Path), bytes, f.Size));
        }
        return new RemoteModel(repo, commit, license, choice, GgufFile.FromHeaders(headers));
    }

    /// <summary>The download of this model into <paramref name="library"/>.</summary>
    public DownloadRequest Request(ModelLibrary library) =>
        library.Request(Repo, Commit, Choice.Files.Select(f => new DownloadFile(f.Path, f.Size, f.Sha256)).ToArray());

    /// <summary>A catalog entry for this model (id, rank and the rest of the hand-set fields from the caller).</summary>
    public CatalogEntry ToEntry(string id, string name, int rank, bool starter = false)
    {
        IReadOnlyList<byte[]> headers = GgufHeader.ReduceAll(Header);
        return new CatalogEntry
        {
            Id = id,
            Name = name,
            Arch = Architecture,
            Quant = Choice.Quant ?? "?",
            Rank = rank,
            Starter = starter,
            License = License,
            Repo = Repo,
            Revision = Commit,
            Files = Choice.Files.Select((f, i) => new CatalogFile
            {
                Path = f.Path,
                Size = f.Size,
                Sha256 = f.Sha256 ?? throw new InvalidDataException($"{Repo}/{f.Path} is not an LFS file: no SHA-256"),
                Header = Convert.ToBase64String(headers[i]),
            }).ToArray(),
        };
    }

    public void Dispose() => Header.Dispose();
}
