using System.Text;
using DirectLLM.Models;

namespace DirectLLM.Tests;

/// <summary>Against the real Hugging Face Hub: metadata and a few bytes only, never a model. Category Network, so
/// offline runs can leave them out (<c>--filter "Category!=Network"</c>).</summary>
[Trait("Category", "Network")]
public class HubNetworkTests
{
    /// <summary>Every catalog entry's commit still has its files with the same sizes and SHA-256.</summary>
    [Fact]
    public async Task CatalogMatchesTheHub()
    {
        using var client = new HuggingFaceClient();
        IReadOnlyList<string> problems = await CatalogVerifier.VerifyAsync(client, Catalog.Embedded().Entries, CancellationToken.None);
        Assert.Empty(problems);
    }

    /// <summary>A range read through the CDN redirect: the first 4 bytes of a GGUF are its magic.</summary>
    [Fact]
    public async Task ReadsTheMagicOfTheStarterModel()
    {
        using var client = new HuggingFaceClient();
        CatalogEntry starter = Catalog.Embedded().Starter!;
        byte[] magic = await client.ReadRangeAsync(starter.Repo, starter.Revision, starter.Files[0].Path, 0, 4);
        Assert.Equal("GGUF", Encoding.ASCII.GetString(magic));
    }
}
