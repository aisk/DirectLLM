using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Tests;

/// <summary>The prefix cache of a model whose sliding-window layers drop rows (<see cref="KvWindow"/>), on the synthetic
/// Muse Glimmer: what a chat's next turn, another conversation and the next start find.</summary>
public sealed class WindowedKvPrefixTests : IDisposable
{
    private const int Reserve = 24, Gap = 8;

    private readonly PrefixDiskDir _dir = new(nameof(WindowedKvPrefixTests), WriteCap);

    private const long WriteCap = 2L << 20;

    public void Dispose()
    {
        KvWindow.ForTest.Value = null;
        _dir.Dispose();
    }

    private Engine Load(DiskTriggers triggers, bool trimmed)
    {
        KvWindow.ForTest.Value = trimmed ? (Reserve, Gap) : null;
        Engine engine = Engine.Load(SyntheticModels.MuseGlimmer, new EngineOptions
        {
            Context = 4096,
            Device = ComputeDevice.Cpu,
            Log = _ => { },
            PrefixCacheBytes = 1L << 30,
            PrefixCacheDiskBytes = 64L << 20,
            PrefixCacheDirectory = _dir.Path,
            Debug = new DebugOptions { PrefillBatch = 28, PrefixDiskWrite = triggers, PrefixDiskCap = WriteCap },
        });
        PrefixAnchorTests.SmallThresholds(engine);
        engine.PrefixStore!.Chain = engine.DiskStore!.Chain;
        _dir.Watch(engine.DiskStore);
        Assert.True(engine.DiskStore.WaitReady(TimeSpan.FromSeconds(120)));
        engine.DiskStore.Options = new DiskTierOptions
        {
            MinDiskTokens = 256, MinDiskGainSeconds = 0, MinDiskRestoreSeconds = 0, FreeSpaceFloor = 0, FreeSpaceShare = 0,
            MaxWriteBytesPerDay = WriteCap, HardWriteCap = true,
        };
        engine.DiskStore.ReadBytesPerSecond = 2e9;
        return engine;
    }

    private static void Turn(Session s, int[] prompt) =>
        _ = s.Generate(prompt, new SamplingOptions { Temperature = 0 }, new GenerationOptions { MaxTokens = 1 }).ToList();

    /// <summary>A prompt that differs from the last one near its end resumes in the reserve; one that differs further back is
    /// read again. A parked conversation resumes the same way.</summary>
    [Fact]
    public void ATurnResumesInTheReserve()
    {
        using Engine engine = Load(DiskTriggers.None, trimmed: true);
        int[] prompt = LongPrompts.Random(engine, 1, 600), other = LongPrompts.Random(engine, 2, 100);
        float[] Fresh(int[] tokens)
        {
            using Session f = engine.CreateSession();
            return f.Sync(tokens, out _);
        }
        using Session s = engine.CreateSession();
        s.Sync(prompt, out _);
        int[] near = [.. prompt[..590], .. other[..5]];
        Assert.Equal(Fresh(near), s.Sync(near, out int reused));
        Assert.Equal(590, reused);
        int[] far = [.. prompt[..500], .. other[..5]];
        Assert.Equal(Fresh(far), s.Sync(far, out reused));
        Assert.Equal(0, reused);
        // The first conversation was parked, with the rows its layers held.
        int[] back = [.. near, .. other[5..30]];
        Assert.Equal(Fresh(back), s.Sync(back, out reused));
        Assert.Equal((PrefixSource.Restored, near.Length), (s.LastPrefixSource, reused));
    }

    /// <summary>The disk tier's blocks start at position 0: what a conversation wrote before its layers dropped rows is
    /// restored, and once they did nothing is written.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ThePrefixGoesToDiskWhileItIsWhole(bool trimmed)
    {
        float[] expected;
        int[] second;
        using (Engine first = Load(DiskTriggers.SeenTwice | DiskTriggers.Unload, trimmed))
        {
            int[] prompt = LongPrompts.Random(first, 1, 400);
            second = [.. prompt[..256], .. LongPrompts.Random(first, 3, 200)];
            using Session s = first.CreateSession();
            Turn(s, prompt);
            Turn(s, [.. prompt[..262], .. LongPrompts.Random(first, 2, 138)]); // the prefix's second conversation
            Assert.True(first.DiskStore!.Drain(TimeSpan.FromSeconds(60), now: true));
            Assert.Equal(!trimmed, first.DiskStore.Nodes.Any(n => n.End == 256));
            // Without time to write, so that only the reason is asked for.
            DiskWriteResult unload = Assert.Single(s.UnloadSaves(first.DiskStore)).Write(new DiskWriteLimits { Seconds = 0, AtUnload = true });
            Assert.Equal(trimmed, unload.Refusal!.Contains("sliding window"));
            using Session fresh = first.CreateSession();
            expected = fresh.Sync(second, out _);
            first.DiskStore.Options = first.DiskStore.Options with { MaxWriteBytesPerDay = 0 }; // the unload writes nothing
        }
        using Engine again = Load(DiskTriggers.None, trimmed: true);
        using Session x = again.CreateSession();
        Assert.Equal(expected, x.Sync(second, out int reused));
        Assert.Equal(trimmed ? 0 : 256, reused);
        Assert.True(x.Kv.Origin > 0);
    }
}
