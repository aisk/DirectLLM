using System.Text.Json;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Tests;

/// <summary>The one mapping from the user's options to the engine's: the CLI's flags and the app's settings
/// (<see cref="LoadSettings"/>, as settings.json stores it) give the same <see cref="EngineOptions"/>.</summary>
[Collection(ProcessStaticsCollection.Name)] // clears DLLM_DEBUG, which every parse reads
public class LoadSettingsTests
{
    [Fact]
    public void LoraAdaptersMapFromTheFlagsAndTheSettings()
    {
        string? old = Environment.GetEnvironmentVariable("DLLM_DEBUG");
        Environment.SetEnvironmentVariable("DLLM_DEBUG", null);
        try
        {
            IReadOnlyList<LoraSetting> l = LoadSettings.ParseLoraFlags(["a.gguf,b.gguf"], [@"C:\c.gguf:0.5", "d.gguf:2"]);
            Assert.Equal(["a.gguf", "b.gguf", @"C:\c.gguf", "d.gguf"], l.Select(x => x.Path));
            Assert.Equal([1f, 1f, 0.5f, 2f], l.Select(x => x.Scale));
            var settings = new LoadSettings { Lora = l };
            Assert.Empty(settings.Validate());
            Assert.Equal(l.Select(x => new Adapters.LoraSpec(x.Path, x.Scale)), settings.ToEngineOptions().Adapters);
            Assert.Contains(new LoadSettings { Lora = [new LoraSetting { Path = " " }] }.Validate(), e => e.Field == "Lora");
            Assert.Contains(new LoadSettings { Lora = [new LoraSetting { Path = "a", Scale = float.NaN }] }.Validate(),
                e => e.Field == "Lora");
            Assert.Equal(l, JsonSerializer.Deserialize<LoadSettings>(JsonSerializer.Serialize(settings))!.Lora);
            Assert.Equal(l, CliOptions.ToLoadSettings(Program.BuildRoot().Parse(
                @"run -m model.gguf -p hi --lora a.gguf,b.gguf --lora-scaled C:\c.gguf:0.5 --lora-scaled d.gguf:2")).Lora);
            Assert.NotEmpty(Program.BuildRoot().Parse("run -m model.gguf -p hi --lora-scaled a.gguf").Errors);
            Assert.Empty(CliOptions.ToEngineOptions(Program.BuildRoot().Parse("run -m model.gguf -p hi")).Adapters);
            Assert.Empty(Program.BuildRoot().Parse("serve -m model.gguf --lora a.gguf").Errors);
            Assert.Empty(Program.BuildRoot().Parse("plan -m model.gguf --lora-scaled a.gguf:1.8").Errors);
        }
        finally
        {
            Environment.SetEnvironmentVariable("DLLM_DEBUG", old);
        }
    }

    [Fact]
    public void TheFlagsAndTheSettingsMapAlike()
    {
        string? old = Environment.GetEnvironmentVariable("DLLM_DEBUG");
        Environment.SetEnvironmentVariable("DLLM_DEBUG", null);
        try
        {
            EngineOptions cli = CliOptions.ToEngineOptions(Program.BuildRoot().Parse(
                "run -m model.gguf -p hi -c 32K -t 6 --device gpu:1 --vram-limit 6G --ram-limit 12G --speculative off " +
                "--speculative-depth 2 --debug gpu-layers=3 --debug experts=cpu --image-max-tokens 1000"));
            var app = JsonSerializer.Deserialize<LoadSettings>("""
                { "context": "32768", "threads": 6, "device": "GPU:1", "vramLimit": "6g", "ramLimit": "12G",
                  "speculative": "Off", "speculativeDepth": 2, "debug": ["gpu-layers=3, experts=cpu"], "imageMaxTokens": 1000 }
                """)!;
            Assert.Empty(app.Validate());
            EngineOptions fromApp = app.ToEngineOptions();
            Assert.Equal(cli, fromApp with { Debug = cli.Debug, Speculative = cli.Speculative, ImageTokens = cli.ImageTokens });
            Assert.Equal(cli.Debug, fromApp.Debug);
            Assert.Equal(cli.Speculative, fromApp.Speculative);
            Assert.Equal(cli.ImageTokens, fromApp.ImageTokens);
            Assert.Equal(32768, cli.Context.Value);
            Assert.Equal((ComputeDevice.Gpu, 1), (cli.Device, cli.AdapterIndex));
            Assert.Equal(6, cli.Threads);
            Assert.Equal(3, cli.Debug.GpuLayers);
            Assert.Equal(new SpeculativeOptions { Mode = SpeculativeMode.Off, Depth = 2 }, cli.Speculative);
        }
        finally
        {
            Environment.SetEnvironmentVariable("DLLM_DEBUG", old);
        }
    }

    [Fact]
    public void DefaultsAreTheEngines()
    {
        EngineOptions o = LoadSettings.Default.ToEngineOptions();
        // The difference: the hosts give the engine the prefix cache's folder (the engine opens no disk tier without
        // one), marked as their default. The other caches are the process's, as without options.
        Assert.Equal(new EngineOptions() with
        {
            Debug = o.Debug, Speculative = o.Speculative, ImageTokens = o.ImageTokens,
            PrefixCacheDirectory = o.PrefixCacheDirectory, PrefixCacheDefaultFolder = o.PrefixCacheDefaultFolder,
        }, o);
        Assert.Equal((CachePaths.Default.PrefixCache, true), (o.PrefixCacheDirectory, o.PrefixCacheDefaultFolder));
        Assert.Null(o.CacheDirectory);
        Assert.Equal(CachePaths.Default, o.Cache);
        Assert.True(o.PreloadHotExperts);
        Assert.Equal(new DebugOptions(), o.Debug);
        Assert.Equal(new SpeculativeOptions(), o.Speculative);
        Assert.Equal(new Vision.ImageTokenLimits(), o.ImageTokens);
        Assert.Equal(ReasoningEffort.Default, LoadSettings.Default.Effort());
        Assert.Equal(new SamplingOverrides(), LoadSettings.Default.ToSampling());
    }

    [Fact]
    public void TheHotExpertPreloadMapsFromTheFlagAndTheSettings()
    {
        Assert.False(CliOptions.ToEngineOptions(Program.BuildRoot().Parse("run -m model.gguf -p hi --hot-experts off")).PreloadHotExperts);
        Assert.True(CliOptions.ToEngineOptions(Program.BuildRoot().Parse("run -m model.gguf -p hi --hot-experts on")).PreloadHotExperts);
        Assert.Null(CliOptions.ToLoadSettings(Program.BuildRoot().Parse("run -m model.gguf -p hi")).HotExperts);
        Assert.NotEmpty(Program.BuildRoot().Parse("run -m model.gguf -p hi --hot-experts maybe").Errors);
        Assert.Empty(Program.BuildRoot().Parse("serve -m model.gguf --hot-experts off").Errors);
        var app = JsonSerializer.Deserialize<LoadSettings>("""{ "hotExperts": false }""")!;
        Assert.False(app.ToEngineOptions().PreloadHotExperts);
        Assert.Contains("\"hotExperts\":false", JsonSerializer.Serialize(app));
        Assert.Throws<ArgumentException>(() => LoadSettings.ParseSwitch("yes"));
        // The dev measurement commands are off unless asked: their numbers must not depend on an earlier run's list.
        var ctxbench = Program.BuildRoot().Parse("dev ctxbench -m model.gguf --text docs --hot-experts on");
        Assert.Empty(ctxbench.Errors);
        Assert.True(CliOptions.ToEngineOptions(ctxbench, measurement: true).PreloadHotExperts);
        EngineOptions measured = CliOptions.ToEngineOptions(Program.BuildRoot().Parse("dev ctxbench -m model.gguf --text docs"), measurement: true);
        Assert.Equal((false, false), (measured.PreloadHotExperts, measured.Debug.PrefixHold));
        Assert.True(CliOptions.ToEngineOptions(Program.BuildRoot().Parse("dev ctxbench -m model.gguf --text docs --debug prefix-hold=on"),
            measurement: true).Debug.PrefixHold);
        Assert.True(CliOptions.ToEngineOptions(Program.BuildRoot().Parse("run -m model.gguf -p hi")).Debug.PrefixHold);
        Assert.True(CliOptions.ToEngineOptions(Program.BuildRoot().Parse("run -m model.gguf -p hi")).PreloadHotExperts);
    }

    [Fact]
    public void KvFirstMapsFromTheFlagAndTheSettings()
    {
        foreach (string command in new[] { "run -m model.gguf -p hi", "serve -m model.gguf", "plan -m model.gguf" })
        {
            Assert.True(CliOptions.ToEngineOptions(Program.BuildRoot().Parse(command)).KvFirst);
            Assert.True(CliOptions.ToEngineOptions(Program.BuildRoot().Parse(command + " --kv-first on")).KvFirst);
            Assert.False(CliOptions.ToEngineOptions(Program.BuildRoot().Parse(command + " --kv-first off")).KvFirst);
        }
        Assert.NotEmpty(Program.BuildRoot().Parse("serve -m model.gguf --kv-first maybe").Errors);
        Assert.Empty(Program.BuildRoot().Parse("recommend --kv-first off").Errors);
        // The dev measurement commands are off unless asked, so that their numbers compare with older ones.
        const string bench = "dev ctxbench -m model.gguf --text docs";
        Assert.False(CliOptions.ToEngineOptions(Program.BuildRoot().Parse(bench), measurement: true).KvFirst);
        Assert.True(CliOptions.ToEngineOptions(Program.BuildRoot().Parse(bench + " --kv-first on"), measurement: true).KvFirst);
        Assert.False(JsonSerializer.Deserialize<LoadSettings>("""{ "kvFirst": false }""")!.ToEngineOptions().KvFirst);
    }

    [Fact]
    public void TheDailyDiskWriteCapMapsFromTheFlagAndTheSettings()
    {
        EngineOptions cli = CliOptions.ToEngineOptions(Program.BuildRoot().Parse("serve -m model.gguf --prefix-cache-disk-writes 32G"));
        Assert.Equal(32L << 30, cli.PrefixCacheDiskWriteBytes);
        Assert.Null(CliOptions.ToEngineOptions(Program.BuildRoot().Parse("serve -m model.gguf --prefix-cache-disk-writes auto")).PrefixCacheDiskWriteBytes);
        Assert.Null(LoadSettings.Default.ToEngineOptions().PrefixCacheDiskWriteBytes);
        foreach (string bad in new[] { "off", "0", "lots" })
        {
            Assert.NotEmpty(Program.BuildRoot().Parse($"serve -m model.gguf --prefix-cache-disk-writes {bad}").Errors);
        }
        var app = JsonSerializer.Deserialize<LoadSettings>("""{ "prefixCacheDiskWrites": "64m" }""")!;
        Assert.Equal(64L << 20, app.ToEngineOptions().PrefixCacheDiskWriteBytes);
        Assert.Equal(256L << 20, LoadSettings.ParseDebugOptions(["prefix-disk-cap=256M"]).PrefixDiskCap);
        Assert.Equal(0, LoadSettings.ParseDebugOptions(["prefix-disk-cap=0"]).PrefixDiskCap);
    }

    [Fact]
    public void TheKvTypeMapsFromTheFlagAndTheSettings()
    {
        foreach (string command in new[] { "run -m model.gguf -p hi", "serve -m model.gguf", "plan -m model.gguf" })
        {
            Assert.Equal(KvType.F16, CliOptions.ToEngineOptions(Program.BuildRoot().Parse(command)).KvType);
            Assert.Equal(KvType.F16, CliOptions.ToEngineOptions(Program.BuildRoot().Parse(command + " --kv-type f16")).KvType);
            Assert.Equal(KvType.Q8, CliOptions.ToEngineOptions(Program.BuildRoot().Parse(command + " --kv-type q8")).KvType);
        }
        Assert.NotEmpty(Program.BuildRoot().Parse("serve -m model.gguf --kv-type q4").Errors);
        Assert.Empty(Program.BuildRoot().Parse("recommend --kv-type q8").Errors);
        Assert.Equal(KvType.Q8, JsonSerializer.Deserialize<LoadSettings>("""{ "kvType": "Q8" }""")!.ToEngineOptions().KvType);
        Assert.Equal([nameof(LoadSettings.KvType)], (LoadSettings.Default with { KvType = "q4" }).Validate().Select(e => e.Field));
    }

    /// <summary>The simulation rewrites fp16 rows: together with q8 rows it is an error.</summary>
    [Fact]
    public void KvSimWithQ8IsAnError()
    {
        LoadSettings both = LoadSettings.Default with { KvType = "q8", Debug = ["kv-sim=kv-rot"] };
        Assert.Equal([nameof(LoadSettings.KvType)], both.Validate().Select(e => e.Field));
        Assert.Contains("kv-sim", Assert.Throws<ArgumentException>(() => both.ToEngineOptions()).Message);
        Assert.Empty((both with { KvType = "f16" }).Validate());
        Assert.Empty((both with { Debug = ["kv-sim=off"] }).Validate());
        // An entry that does not parse is reported once, as its own field.
        Assert.Equal([nameof(LoadSettings.Debug)], (both with { Debug = ["no-such-key=1"] }).Validate().Select(e => e.Field));
    }

    [Fact]
    public void ValidateNamesEveryBadField()
    {
        var bad = new LoadSettings
        {
            Context = "lots", Threads = -1, Device = "npu", VramLimit = "0", RamLimit = "6", Speculative = "maybe",
            SpeculativeDepth = 99, Debug = ["no-such-key=1"], ImageMinTokens = 0, ReasoningEffort = "extreme",
        };
        Assert.Equal(
            [nameof(LoadSettings.Context), nameof(LoadSettings.Threads), nameof(LoadSettings.Device), nameof(LoadSettings.VramLimit),
             nameof(LoadSettings.RamLimit), nameof(LoadSettings.Speculative), nameof(LoadSettings.SpeculativeDepth),
             nameof(LoadSettings.Debug), nameof(LoadSettings.ImageMinTokens), nameof(LoadSettings.ReasoningEffort)],
            bad.Validate().Select(e => e.Field));
        Assert.Throws<ArgumentException>(() => bad.ToEngineOptions());
        Assert.Equal("8G", LoadSettings.NormalizeSize(" 8g "));
        Assert.Null(LoadSettings.NormalizeSize(" "));
    }

    [Fact]
    public void SamplingAndEffortMapAlike()
    {
        var r = Program.BuildRoot().Parse("serve -m model.gguf --temperature 0.3 --top-k 20 --seed 1 --reasoning-effort low");
        Assert.Empty(r.Errors);
        var settings = new LoadSettings { Temperature = 0.3f, TopK = 20, Seed = 1, ReasoningEffort = "LOW" };
        Assert.Equal(settings.ToSampling(), CliOptions.ToSampling(r));
        Assert.Equal(ReasoningEffort.Low, settings.Effort());
        Assert.Equal(settings.Effort(), CliOptions.Effort(r));
    }
}
