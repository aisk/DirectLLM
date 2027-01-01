using System.Text.Json.Nodes;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Server.Tests;

/// <summary>The memory object of /health: the governor's grow counters, the item tiers and its events.</summary>
public class MemoryJsonTests
{
    [Fact]
    public void HealthMemoryListsTheGovernorEvents()
    {
        var status = new MemoryStatus
        {
            Snapshot = new MemorySnapshot { KmtDemoted = 1UL << 30, KmtDemotedCritical = 0 },
            Sources = "fake",
            Enabled = true,
            Items = [new ElasticStatus("expert cache", MemoryTier.Vram, 3UL << 30, 4UL << 30, 3, 4, null)],
            UnitsReleased = 2,
            UnitsGrown = 1,
            BytesGrown = 1UL << 30,
            Events =
            [
                new MemoryEvent(1, DateTime.Now, MemoryEventKind.Shrink, "expert cache", MemoryTier.Vram, 2UL << 30, 2, 4, "dropped"),
                new MemoryEvent(2, DateTime.Now, MemoryEventKind.Grow, "expert cache", MemoryTier.Vram, 1UL << 30, 3, 4, "grew"),
            ],
        };
        JsonObject json = DirectLlmServer.MemoryJson(status)!;
        Assert.Equal(1, json["units_grown"]!.GetValue<int>());
        Assert.Equal(0UL, json["demoted_critical"]!.GetValue<ulong>());
        Assert.Equal("vram", json["elastic"]![0]!["tier"]!.GetValue<string>());
        JsonArray events = json["events"]!.AsArray();
        Assert.Equal(2, events.Count);
        Assert.Equal("shrink", events[0]!["kind"]!.GetValue<string>());
        Assert.Equal(2L, events[1]!["seq"]!.GetValue<long>());
        Assert.Equal(3, events[1]!["live_units"]!.GetValue<int>());
        Assert.Null(DirectLlmServer.MemoryJson(null));
    }

    /// <summary>The disk tier is reported without a RAM budget too.</summary>
    [Fact]
    public void HealthReportsADiskTierWithoutRam()
    {
        var disk = new Runtime.PrefixCache.PrefixDiskStatus("cache", 0, 0, 7, null, 0, 0, 0, true);
        JsonObject json = DirectLlmServer.PrefixCacheJson(new Runtime.PrefixCacheStatus(0, 0, 0) { Disk = true }, disk)!;
        Assert.Equal(0L, json["budget"]!.GetValue<long>());
        Assert.Equal(7L, json["disk"]!["budget"]!.GetValue<long>());
    }
}
