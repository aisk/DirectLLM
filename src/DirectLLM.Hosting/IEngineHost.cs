using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting;

/// <summary>Where the host's model stands (docs/design-app.md, "Loading on first use"). The status bar, the input box
/// and the landing screen bind to it.</summary>
public enum HostState
{
    /// <summary>No model is in use.</summary>
    NoModel,

    /// <summary>A model is in use but not in memory: the first thing that needs it loads it.</summary>
    Unloaded,

    /// <summary>Measuring the cost model: before the first load on this machine, or before the first recommendation
    /// (<see cref="IEngineHost.CalibrateAsync"/>).</summary>
    Calibrating,

    Loading,
    Ready,

    /// <summary>Loaded, and a chat turn is running (HTTP requests do not show here yet).</summary>
    Generating,

    /// <summary>The last load of the model in use failed (<see cref="IEngineHost.LoadError"/>); the next use tries again.</summary>
    Failed,
}

/// <summary>One chat turn of the app: the conversation so far (ending with the user's message; earlier answers with
/// their reasoning, which the template keeps or drops), how much to think, and sampling fields over the model card's
/// preset for the thinking mode (null: the preset). <see cref="EngineHost"/> runs it through the chat pipeline
/// (<see cref="Chat.ChatTurnBuilder"/>, <see cref="Chat.ChatRunner"/>) as the server and the CLI do, in the tool loop
/// (<see cref="Chat.Tools.ToolLoop"/>) when <paramref name="Tools"/> are given.</summary>
internal sealed record ChatTurnRequest(IReadOnlyList<ChatMessage> Messages, ReasoningEffort ReasoningEffort = ReasoningEffort.Default,
    SamplingOverrides? Sampling = null, IReadOnlyList<Chat.Tools.ChatTool>? Tools = null);

/// <summary>What a chat turn reports while it runs, in order: <see cref="Waiting"/> (when jobs are ahead),
/// <see cref="Loading"/> (when the turn loads the model), <see cref="Started"/>, the <see cref="Piece"/>s, then
/// <see cref="Finished"/>. A failure ends the sequence with its exception instead.</summary>
public abstract record ChatEvent
{
    /// <summary>The turn is queued behind <paramref name="Ahead"/> jobs (HTTP requests or another turn).</summary>
    public sealed record Waiting(int Ahead) : ChatEvent;

    /// <summary>The turn loads the model first.</summary>
    public sealed record Loading(string Model) : ChatEvent;

    /// <summary>The model is loaded and the prompt is being read.</summary>
    public sealed record Started : ChatEvent;

    /// <summary>Generated text; <paramref name="IsReasoning"/> marks the thinking part.</summary>
    public sealed record Piece(string Text, bool IsReasoning) : ChatEvent;

    /// <summary>A tool call starts (<see cref="Chat.Tools.ToolRun.Result"/> null) or ends; the model goes on after
    /// it.</summary>
    public sealed record Tool(Chat.Tools.ToolRun Run) : ChatEvent;

    /// <summary>The turn ended: at the end of the answer, at the token limit, or <paramref name="Stopped"/> by its
    /// token.</summary>
    public sealed record Finished(GenerationStats Stats, bool Stopped) : ChatEvent
    {
        /// <summary>The reply: answer, reasoning and tool calls (null from fakes).</summary>
        public Chat.ChatReply? Reply { get; init; }

        /// <summary>The tool calls and results before <see cref="Reply"/> (<see cref="Chat.Tools.ToolLoopResult.ToolTurns"/>).</summary>
        public IReadOnlyList<ChatMessage> ToolTurns { get; init; } = [];
    }
}

/// <summary>What the app's view models see of the engine: the model in use, loading on demand, and chat turns run
/// through the one job queue that the HTTP server shares. <see cref="EngineHost"/> implements it; view-model tests
/// fake it.</summary>
internal interface IEngineHost
{
    /// <summary>The GGUF in use (not necessarily loaded), or null.</summary>
    string? ModelPath { get; }

    HostState State { get; }

    /// <summary>The last line the load reported ("GPU: uploaded 600 MiB of weights"), while calibrating or loading.</summary>
    string? Status { get; }

    /// <summary>What a model that is being unloaded saves first ("saving a conversation of 200000 tokens to disk, about
    /// 10 s"), or null. The next model waits for it.</summary>
    string? Saving => null;

    /// <summary>How far the load is, 0 to 1 (<see cref="LoadProgress"/>), or null when not loading.</summary>
    double? LoadFraction { get; }

    /// <summary>Why the last load of the model in use failed.</summary>
    string? LoadError { get; }

    /// <summary>The loaded model's summary, or null.</summary>
    LoadSummary? Loaded { get; }

    /// <summary>Raised, on any thread, when <see cref="State"/>, <see cref="Status"/> or the model changes.</summary>
    event Action? Changed;

    /// <summary>Makes <paramref name="path"/> the model in use (null: none). Loads nothing; a different model that is
    /// loaded is unloaded once the running job has finished. Completes when it is.</summary>
    Task UseAsync(string? path);

    /// <summary>Loads the model in use (Load now), through the queue. Completes when it is loaded; throws when there is
    /// no model or the load fails.</summary>
    Task LoadAsync(CancellationToken ct = default);

    /// <summary>Unloads the model, after the running job.</summary>
    Task UnloadAsync();

    /// <summary>The plan of <paramref name="path"/> on this machine, without loading it.</summary>
    Task<PlanSummary> PlanAsync(string path, CancellationToken ct = default);

    /// <summary>Runs one chat turn through the queue, loading the model first when needed.</summary>
    IAsyncEnumerable<ChatEvent> ChatAsync(ChatTurnRequest request, CancellationToken ct = default);

    /// <summary>The load options of a model file (the app's settings: context, limits, the model's mmproj); null: the
    /// host's own. Read at each load and plan, so a change applies at the next load.</summary>
    Func<string, EngineOptions>? OptionsFor { get; set; }

    /// <summary>Jobs waiting or running in the queue (chat turns and HTTP requests).</summary>
    int Pending { get; }

    /// <summary>Video memory and RAM now (a fresh sample; call it off the UI thread).</summary>
    MemoryReading ReadMemory();

    /// <summary>Raised for each action of the loaded model's memory governor, on the engine's thread.</summary>
    event Action<Runtime.Memory.MemoryEvent>? MemoryEvent;

    /// <summary>Measures this PC's cost model through the queue (the GPU to itself) unless it is cached; the state is
    /// <see cref="HostState.Calibrating"/> meanwhile and <see cref="Status"/> has its progress lines. Returns whether
    /// it measured.</summary>
    Task<bool> CalibrateAsync(CancellationToken ct = default);
}
