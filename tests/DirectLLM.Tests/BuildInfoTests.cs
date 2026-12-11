using DirectLLM.Models;

namespace DirectLLM.Tests;

/// <summary>The one version of Directory.Build.props reaches the engine and the Hugging Face user agent.</summary>
public class BuildInfoTests
{
    [Fact]
    public void VersionComesFromDirectoryBuildProps()
    {
        Assert.Matches(@"^\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$", BuildInfo.Version);
        Assert.Equal(BuildInfo.Version.Split('-')[0], BuildInfo.NumericVersion.ToString(3));
        Assert.True(BuildInfo.NumericVersion >= new Version(0, 1, 0));
        Assert.Equal(BuildInfo.Version, HuggingFaceClient.Version);
    }
}
