using System.Globalization;
using System.Text.Json.Nodes;
using DirectLLM.Cli.Commands;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Tests;

/// <summary>The statistics of dllm run -p: the text lines read the same in every culture, and --json carries the
/// numbers bench.ps1 reads.</summary>
public class StatsOutputTests
{
    private static GenerationStats Stats() => new()
    {
        PromptTokens = 480, ReusedTokens = 0, PrefillSeconds = 0.25, GeneratedTokens = 128, DecodeEvals = 127,
        DecodeSeconds = 0.5, FinishReason = FinishReason.Length, DraftedTokens = 10, AcceptedDrafts = 7, SpeculativeSteps = 5,
        DecodeExperts = new ExpertStatsSnapshot(750, 250, 3L << 20, 0, 0, 127),
    };

    [Theory]
    [InlineData("de-DE")]
    [InlineData("fr-FR")]
    [InlineData("zh-CN")]
    public void TheTextLinesAreCultureInvariant(string culture)
    {
        CultureInfo saved = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo(culture);
            string[] lines = CommandSupport.StatsLines(Stats()).ToArray();
            Assert.Equal("prompt: 480 tokens (0 reused) in 0.25s = 1920.0 tok/s | decode: 128 tokens, 254.00 tok/s | finish: length", lines[0]);
            Assert.StartsWith("speculative: 5 steps (115 plain), 7/10 drafts accepted (70", lines[1]);
            Assert.StartsWith("decode experts: hit 75.0", lines[2]);
            Assert.Contains("0.0 MiB uploaded/token", lines[2]);
        }
        finally
        {
            CultureInfo.CurrentCulture = saved;
        }
    }

    /// <summary>dllm plan: the disk cache has its own switch, whatever the RAM for parked conversations.</summary>
    [Theory]
    [InlineData(0L, 1L << 30, false)]
    [InlineData(1L << 30, 0L, true)]
    public void ThePlanShowsTheDiskCacheByItsOwnSetting(long ram, long disk, bool off)
    {
        string line = PlanCommand.DiskLine(new EngineOptions
        {
            PrefixCacheBytes = ram, PrefixCacheDiskBytes = disk, PrefixCacheDirectory = Path.GetTempPath(),
        });
        Assert.Equal(off, line == "Prefix cache on disk: off");
    }

    [Fact]
    public void TheJsonCarriesTheRatesAndCounts()
    {
        JsonObject o = CommandSupport.StatsJson(Stats());
        Assert.Equal(480, (int)o["promptTokens"]!);
        Assert.Equal(128, (int)o["generatedTokens"]!);
        Assert.Equal(1920.0, (double)o["prefillTokensPerSecond"]!);
        Assert.Equal(254.0, (double)o["decodeTokensPerSecond"]!);
        Assert.Equal("length", (string?)o["finish"]);
        Assert.Equal(7, (int)o["speculative"]!["accepted"]!);
        Assert.Equal(0.75, (double)o["decodeExperts"]!["hitRate"]!);
        Assert.DoesNotContain('\n', o.ToJsonString()); // one line on stderr
    }
}
