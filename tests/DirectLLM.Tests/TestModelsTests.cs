using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>What this machine lacks to run every test: one place to see why model tests skip, instead of a third of
/// the suite skipping one reason at a time. Not a Model test, so it runs in every filter.</summary>
public class TestModelsTests(ITestOutputHelper output)
{
    /// <summary>Fails when DLLM_REQUIRE is not a tier or a model of its tier is missing; skips, listing them, when
    /// anything else is missing; passes when nothing is.</summary>
    [SkippableFact]
    public void TestModelsArePresent()
    {
        Assert.True(TestEnvironment.RequiredTier is not null,
            $"DLLM_REQUIRE={TestEnvironment.Require}: expected generated, small or all");
        var missing = TestModels.All.Where(p => !File.Exists(p))
            .Select(p => (Tier: TestModels.TierOf(p), Reason: TestModels.MissingReason(p)!))
            .Concat(TestModels.Tools.Select(t => (Tier: ModelTier.All, Reason: TestModels.ToolMissingReason(t)))
                .Where(t => t.Reason != null).Select(t => (t.Tier, Reason: t.Reason!)).Distinct())
            .OrderBy(m => m.Tier).ToList();
        foreach ((ModelTier tier, string reason) in missing)
        {
            output.WriteLine($"{tier,-9} {reason}");
        }
        string[] required = missing.Where(m => m.Tier <= TestEnvironment.RequiredTier).Select(m => m.Reason).ToArray();
        Assert.True(required.Length == 0,
            $"DLLM_REQUIRE={TestEnvironment.RequiredTier.ToString()!.ToLowerInvariant()}, missing:\n{string.Join("\n", required)}");
        Skip.If(missing.Count > 0, $"{missing.Count} test files missing, their tests skip (DLLM_REQUIRE=generated|small|all " +
            $"fails instead):\n{string.Join("\n", missing.Select(m => $"{m.Tier,-9} {m.Reason}"))}");
    }
}
