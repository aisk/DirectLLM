using System.Text;
using DirectLLM.Models;

namespace DirectLLM.Tests;

/// <summary>Against the real Hugging Face Hub: metadata and a few bytes only, never a model. They skip unless
/// DLLM_NETWORK_TESTS=1, and carry Category Network so a filter can leave them out (<c>Category!=Network</c>).</summary>
[Trait("Category", "Network")]
public class HubNetworkTests
{
    /// <summary>Every catalog entry's commit still has its files with the same sizes and SHA-256.</summary>
    [SkippableFact]
    public async Task CatalogMatchesTheHub()
    {
        NetworkTests.Require();
        using var client = new HuggingFaceClient();
        IReadOnlyList<string> problems = await CatalogVerifier.VerifyAsync(client, Catalog.Embedded().Entries, CancellationToken.None);
        Assert.Empty(problems);
    }

    /// <summary>A range read through the CDN redirect: the first 4 bytes of a GGUF are its magic.</summary>
    [SkippableFact]
    public async Task ReadsTheMagicOfTheStarterModel()
    {
        NetworkTests.Require();
        using var client = new HuggingFaceClient();
        CatalogEntry starter = Catalog.Embedded().Starter!;
        byte[] magic = await client.ReadRangeAsync(starter.Repo, starter.Revision, starter.Files[0].Path, 0, 4);
        Assert.Equal("GGUF", Encoding.ASCII.GetString(magic));
    }
}
