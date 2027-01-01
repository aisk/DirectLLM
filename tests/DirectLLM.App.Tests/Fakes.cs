using System.Runtime.CompilerServices;
using DirectLLM.App.Services;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.App.Tests;

/// <summary>An engine host without an engine: loads succeed (or fail) at once, and chat turns replay a script.</summary>
internal sealed class FakeEngineHost : IEngineHost
{
    public string? ModelPath { get; private set; }
    public HostState State { get; set; } = HostState.NoModel;
    public string? Status { get; set; }
    public string? Saving { get; set; }
    public double? LoadFraction { get; set; }
    public string? LoadError { get; set; }
    public LoadSummary? Loaded { get; set; }
    public event Action? Changed;

    /// <summary>The load fails with this message.</summary>
    public string? FailLoad { get; set; }

    public int Loads { get; private set; }
    public List<ChatTurnRequest> Turns { get; } = [];

    /// <summary>The pieces a turn replays: (text, reasoning).</summary>
    public List<(string Text, bool Reasoning)> Script { get; set; } = [("Hello", false), ("!", false)];

    /// <summary>A tool step played before <see cref="Script"/>: its pieces, then the call's start and end; the turns go
    /// into <see cref="ChatEvent.Finished.ToolTurns"/>, and <see cref="FinalReply"/> is the reply.</summary>
    public (List<(string Text, bool Reasoning)> Pieces, Hosting.Chat.Tools.ToolRun Run, IReadOnlyList<Tokenizer.ChatMessage> Turns)? ToolStep { get; set; }

    public Hosting.Chat.ChatReply? FinalReply { get; set; }

    /// <summary>After this many pieces a turn holds until it is cancelled (lets tests stop a turn at a known point,
    /// where a delay per piece raced with the test's own delay on a busy machine).</summary>
    public int? HoldAfter { get; set; }

    /// <summary>Completed when a turn holds (<see cref="HoldAfter"/>).</summary>
    public TaskCompletionSource Holding { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    /// <summary>A turn throws this after its pieces.</summary>
    public Exception? FailTurn { get; set; }

    public PlanSummary? Plan { get; set; }

    /// <summary>The context a load gets when the options ask for a goal (auto or max).</summary>
    public int LoadContext { get; set; } = 4096;

    /// <summary>The model's trained length: a fixed context above it is clamped, as the planner does.</summary>
    public int TrainedContext { get; set; } = int.MaxValue;

    /// <summary>What <see cref="PlanAsync"/> waits for before it answers (null: answers at once).</summary>
    public TaskCompletionSource? PlanGate { get; set; }

    public int Plans { get; private set; }

    /// <summary>The options' fixed context (the settings' or a promise's), clamped to <see cref="TrainedContext"/>, or
    /// null for a goal.</summary>
    public int? FixedContext(string path) => OptionsFor?.Invoke(path).Context switch
    {
        { Value: { } n } => Math.Min(n, TrainedContext),
        { IsAuto: true, IsPlainAuto: false } when AgentContext is { } c => Math.Min(c, TrainedContext),
        _ => null,
    };

    /// <summary>What an agent goal (<c>auto:N</c>) gives before the trained-length clamp; null: <see cref="Plan"/>'s
    /// context, as for any goal.</summary>
    public int? AgentContext { get; set; }

    /// <summary>The agent fit of a plan or load with an agent goal (<c>auto:N</c>); null for other goals.</summary>
    public AgentFit AgentGoalFit { get; set; } = AgentFit.Ok;

    private AgentFit? FitFor(string path) => OptionsFor?.Invoke(path).Context is { IsAuto: true, IsPlainAuto: false } ? AgentGoalFit : null;

    public void Raise() => Changed?.Invoke();

    public Func<string, EngineOptions>? OptionsFor { get; set; }

    public int Pending { get; set; }

    public MemoryReading Memory { get; set; } = new() { RamAvailable = 8UL << 30, RamTotal = 32UL << 30 };

    public MemoryReading ReadMemory() => Memory;

    public event Action<Runtime.Memory.MemoryEvent>? MemoryEvent;

    public void RaiseMemoryEvent(Runtime.Memory.MemoryEvent e) => MemoryEvent?.Invoke(e);

    public int Calibrations { get; private set; }

    /// <summary>What <see cref="CalibrateAsync"/> waits for before it completes (null: completes at once).</summary>
    public TaskCompletionSource<bool>? Calibration { get; set; }

    public async Task<bool> CalibrateAsync(CancellationToken ct = default)
    {
        Calibrations++;
        State = HostState.Calibrating;
        Raise();
        try
        {
            return Calibration is { } c ? await c.Task : true;
        }
        finally
        {
            State = ModelPath is null ? HostState.NoModel : HostState.Unloaded;
            Raise();
        }
    }

    public Task UseAsync(string? path)
    {
        ModelPath = path;
        State = path is null ? HostState.NoModel : HostState.Unloaded;
        Loaded = null;
        LoadError = null;
        Raise();
        return Task.CompletedTask;
    }

    public Task LoadAsync(CancellationToken ct = default)
    {
        if (ModelPath is null)
        {
            throw new ModelUnavailableException("no_model", "No model");
        }
        Loads++;
        if (FailLoad is not null)
        {
            State = HostState.Failed;
            LoadError = FailLoad;
            Raise();
            throw new ModelUnavailableException("model_load_failed", FailLoad);
        }
        State = HostState.Ready;
        Loaded = new LoadSummary
        {
            Model = "Fake", ContextSize = FixedContext(ModelPath) ?? LoadContext, LoadTime = TimeSpan.FromSeconds(1.5), Placement = "GPU 28/28 layers",
            Where = "gpu: 28/28 layers on Fake GPU", Memory = "VRAM 0.8 GiB, RAM 0.8 GiB",
            AgentFit = FitFor(ModelPath), FullTokensPerSecond = 30,
        };
        Raise();
        return Task.CompletedTask;
    }

    public Task UnloadAsync()
    {
        State = ModelPath is null ? HostState.NoModel : HostState.Unloaded;
        Loaded = null;
        Raise();
        return Task.CompletedTask;
    }

    public async Task<PlanSummary> PlanAsync(string path, CancellationToken ct = default)
    {
        Plans++;
        if (PlanGate is { } gate)
        {
            await gate.Task;
        }
        return Plan is null ? throw new InvalidDataException("not a GGUF file")
            : FixedContext(path) is { } n ? Plan with { ContextSize = n, AgentFit = FitFor(path) } : Plan;
    }

    public async IAsyncEnumerable<ChatEvent> ChatAsync(ChatTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
    {
        Turns.Add(request);
        if (State != HostState.Ready)
        {
            yield return new ChatEvent.Loading(ModelPath ?? "");
            await LoadAsync(ct);
        }
        if (request.Messages.Any(m => m.Images.Count > 0) && OptionsFor?.Invoke(ModelPath ?? "").Mmproj is null)
        {
            throw new ImageInputException("Fake can see images with its vision file.", ModelPath, needsMmproj: true);
        }
        yield return new ChatEvent.Started();
        if (ToolStep is { } step)
        {
            foreach ((string text, bool reasoning) in step.Pieces)
            {
                yield return new ChatEvent.Piece(text, reasoning);
            }
            yield return new ChatEvent.Tool(step.Run);
            yield return new ChatEvent.Tool(step.Run with { Result = "result of " + step.Run.Name });
        }
        int n = 0;
        bool stopped = false;
        foreach ((string text, bool reasoning) in Script)
        {
            if (n == HoldAfter)
            {
                Holding.TrySetResult();
                try
                {
                    await Task.Delay(Timeout.Infinite, ct);
                }
                catch (OperationCanceledException)
                {
                    stopped = true;
                    break;
                }
            }
            n++;
            yield return new ChatEvent.Piece(text, reasoning);
        }
        if (FailTurn is not null)
        {
            throw FailTurn;
        }
        yield return new ChatEvent.Finished(new GenerationStats { GeneratedTokens = n, DecodeEvals = n, DecodeSeconds = n / 42.5,
            FinishReason = FinalReply?.FinishReason == "length" ? FinishReason.Length : FinishReason.Stop }, stopped)
        {
            Reply = FinalReply, ToolTurns = ToolStep?.Turns ?? [],
        };
    }
}

internal sealed class FakeDialogs : IDialogs
{
    public string? PickedFile { get; set; }
    public PlanChoice PlanChoice { get; set; } = PlanChoice.Use;
    public bool Confirm { get; set; } = true;
    public string? Prompt { get; set; }
    public List<PlanViewModel> Plans { get; } = [];

    public Task<string?> PickModelFileAsync() => Task.FromResult(PickedFile);

    public Task<PlanChoice> ShowPlanAsync(PlanViewModel plan)
    {
        Plans.Add(plan);
        return Task.FromResult(PlanChoice);
    }

    public Task<bool> ConfirmAsync(string title, string message, string primary)
    {
        Confirms.Add(title);
        return Task.FromResult(Confirm);
    }

    public Task<string?> PromptAsync(string title, string initial) => Task.FromResult(Prompt);

    /// <summary>The answer to questions with three buttons.</summary>
    public DialogAnswer Answer { get; set; } = DialogAnswer.Primary;

    public Task<DialogAnswer> ChooseAsync(string title, string message, string primary, string secondary)
    {
        Confirms.Add(title);
        return Task.FromResult(Answer);
    }

    /// <summary>Where a new file is saved.</summary>
    public string? SavedFile { get; set; }

    public Task<string?> PickSaveFileAsync(string suggestedName) => Task.FromResult(SavedFile);

    public string? PickedFolder { get; set; }

    public Task<string?> PickFolderAsync() => Task.FromResult(PickedFolder);

    public List<string[]> FilePicks { get; } = [];

    public Task<string?> PickFileAsync(params string[] extensions)
    {
        FilePicks.Add(extensions);
        return Task.FromResult(PickedFile);
    }

    public List<string> OpenedFolders { get; } = [];

    public void OpenFolder(string path) => OpenedFolders.Add(path);

    public List<string> OpenedFiles { get; } = [];

    public void OpenFile(string path) => OpenedFiles.Add(path);

    /// <summary>Runs while the catalog browser is "open" (the test drives it), then it closes.</summary>
    public Func<CatalogBrowserViewModel, Task>? OnCatalog { get; set; }

    public Task ShowCatalogAsync(CatalogBrowserViewModel catalog) => OnCatalog?.Invoke(catalog) ?? Task.CompletedTask;

    /// <summary>Runs while the Add dialog is "open" (the test drives it), then it closes.</summary>
    public Func<AddModelViewModel, Task>? OnAddModel { get; set; }

    public Task ShowAddModelAsync(AddModelViewModel add) => OnAddModel?.Invoke(add) ?? Task.CompletedTask;

    public List<(string Title, string Caption, string Text)> Texts { get; } = [];

    public Task ShowTextAsync(string title, string caption, string text)
    {
        Texts.Add((title, caption, text));
        return Task.CompletedTask;
    }

    public List<Agents.Config.ConfigPreview> Previews { get; } = [];

    /// <summary>The answer to configuration previews.</summary>
    public ConfigChoice ConfigChoice { get; set; } = ConfigChoice.Apply;

    public List<string> Confirms { get; } = [];

    public Task<ConfigChoice> ShowConfigPreviewAsync(Agents.Config.ConfigPreview preview)
    {
        Previews.Add(preview);
        return Task.FromResult(ConfigChoice);
    }
}

/// <summary>Records notifications.</summary>
internal sealed class FakeNotifier : INotifier
{
    public List<(string Title, string Message)> Shown { get; } = [];

    public void Show(string title, string message) => Shown.Add((title, message));
}

/// <summary>Reversible "encryption" for tests.</summary>
internal sealed class FakeSecrets : ISecrets
{
    public string Protect(string secret) => "p:" + secret;

    public string? Unprotect(string protectedText) => protectedText.StartsWith("p:", StringComparison.Ordinal) ? protectedText[2..] : null;
}

internal sealed class FakeClipboard : IClipboard
{
    public string? Text { get; private set; }

    public void SetText(string text) => Text = text;
}

internal sealed class FakeServer : IServerControl
{
    public bool IsRunning { get; private set; }
    public int Port { get; private set; }
    public string? Endpoint => IsRunning ? IServerControl.EndpointFor(Port) : null;
    public string? Error { get; set; }
    public string? ApiKey { get; private set; }
    public event Action? Changed;

    /// <summary>A start on this port fails as if it were in use.</summary>
    public int? BusyPort { get; set; }

    public int Starts { get; private set; }

    /// <summary>The port a start on port 0 binds.</summary>
    public const int BoundForAny = 49152;

    /// <summary>The host of the last start (null: loopback).</summary>
    public string? Host { get; private set; }

    public Task<bool> StartAsync(int port, string? apiKey, Action<string>? log = null, string? address = null)
    {
        Starts++;
        Host = address;
        if (port == BusyPort)
        {
            IsRunning = false;
            Error = $"Port {port} is in use.";
            Changed?.Invoke();
            return Task.FromResult(false);
        }
        IsRunning = true;
        Port = port == 0 ? BoundForAny : port; // like Kestrel, port 0 binds a free port the system picks
        ApiKey = apiKey;
        Error = null;
        Changed?.Invoke();
        return Task.FromResult(true);
    }

    public Task StopAsync()
    {
        IsRunning = false;
        Changed?.Invoke();
        return Task.CompletedTask;
    }
}
