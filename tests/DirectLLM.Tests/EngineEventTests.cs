using DirectLLM.Runtime;
using Microsoft.Extensions.Logging;

namespace DirectLLM.Tests;

/// <summary>The engine's log lines, typed.</summary>
public class EngineEventTests
{
    [Theory]
    [InlineData("warning: GPU initialization failed (x); running on the CPU", EngineLogLevel.Warning, "engine", "GPU initialization failed (x); running on the CPU")]
    [InlineData("warning: memory: planning a layer rebuild failed (x)", EngineLogLevel.Warning, "memory", "planning a layer rebuild failed (x)")]
    [InlineData("error: the device is gone", EngineLogLevel.Error, "engine", "the device is gone")]
    [InlineData("memory: no layer rebuild: none", EngineLogLevel.Info, "memory", "no layer rebuild: none")]
    [InlineData("vision: mmproj.gguf (27 blocks of 1152)", EngineLogLevel.Info, "vision", "mmproj.gguf (27 blocks of 1152)")]
    [InlineData("recovered from device loss: now GPU", EngineLogLevel.Info, "engine", "recovered from device loss: now GPU")]
    [InlineData("loaded", EngineLogLevel.Info, "engine", "loaded")]
    public void ParsesLevelAndSource(string line, Enum levelArg, string source, string message)
    {
        EngineLogLevel level = (EngineLogLevel)levelArg;
        EngineEvent e = EngineEvent.Parse(line);
        Assert.Equal(new EngineEvent(level, source, message), e);
        Assert.Equal(line, e.ToString());
    }

    [Fact]
    public void EventsAndLogBothReceiveTheLines()
    {
        var lines = new List<string>();
        var events = new List<EngineEvent>();
        Action<string>? sink = new EngineOptions { Log = lines.Add, Events = events.Add }.LogSink;
        Assert.NotNull(sink);
        sink("warning: memory: low");
        Assert.Equal(["warning: memory: low"], lines);
        Assert.Equal([new EngineEvent(EngineLogLevel.Warning, "memory", "low")], events);
        Assert.Null(new EngineOptions().LogSink);
    }
    [Fact]
    public void LoggerGetsTheLevelAndTheSourceAsTheEventName()
    {
        var logger = new ListLogger();
        Action<string> sink = new EngineOptions { Logger = logger }.LogSink!;
        sink("warning: memory: low");
        sink("error: the device is gone");
        sink("loaded");
        Assert.Equal([(LogLevel.Warning, "memory", "low"), (LogLevel.Error, "engine", "the device is gone"),
            (LogLevel.Information, "engine", "loaded")], logger.Entries);
    }

    [Fact]
    public void CacheDirectoryHoldsTheEnginesCaches()
    {
        var options = new EngineOptions { CacheDirectory = @"D:\cache" };
        Assert.Equal(@"D:\cache\shaders", options.ShaderCacheDirectory);
        Assert.Equal(@"D:\cache\calibration", options.CalibrationDirectory);
        Assert.Equal(@"D:\cache\hot-experts", options.Cache.HotExperts);
        // Without one, the process's folders: %LOCALAPPDATA%\DirectLLM, which the tests move.
        Assert.Equal(CachePaths.Default, new EngineOptions().Cache);
        Assert.Equal(CachePaths.Default.Calibration, new EngineOptions().CalibrationDirectory);
        Assert.Equal(CachePaths.Default.Shaders, new EngineOptions().ShaderCacheDirectory);
        Assert.Equal(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM"),
            CachePaths.UserRoot);
        // The folders the installed engines' caches are in: a new name would recalibrate and recompile on every PC.
        var user = new CachePaths(CachePaths.UserRoot);
        Assert.Equal(["shaders", "calibration", "hot-experts", "prefix-cache", "catalog.json"],
            new[] { user.Shaders, user.Calibration, user.HotExperts, user.PrefixCache, user.Catalog }
                .Select(p => Path.GetRelativePath(CachePaths.UserRoot, p)));
    }

    private sealed class ListLogger : ILogger
    {
        public List<(LogLevel, string?, string)> Entries { get; } = [];
        public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
        public bool IsEnabled(LogLevel logLevel) => true;
        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception,
            Func<TState, Exception?, string> formatter) => Entries.Add((logLevel, eventId.Name, formatter(state, exception)));
    }
}
