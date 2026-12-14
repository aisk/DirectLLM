using DirectLLM.Runtime;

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
}
