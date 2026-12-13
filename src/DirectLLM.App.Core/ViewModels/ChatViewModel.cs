using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using DirectLLM.Vision;

namespace DirectLLM.App.ViewModels;

/// <summary>An image of a message, or one attached to the input box.</summary>
public sealed partial class ImageViewModel(string name, string path, Action<ImageViewModel>? remove = null)
{
    /// <summary>The file name in the store (<see cref="StoredMessage.Images"/>).</summary>
    public string Name { get; } = name;

    public string Path { get; } = path;

    public Uri Uri { get; } = new(System.IO.Path.GetFullPath(path));

    public bool CanRemove => remove is not null;

    [RelayCommand]
    private void Remove() => remove?.Invoke(this);
}

/// <summary>A tool call in an answer: one collapsed line ("Used fetch_url: example.com") that expands to the arguments
/// and the result.</summary>
public sealed partial class ToolLineViewModel : ObservableObject
{
    /// <summary>The most characters of a result the transcript shows (the model gets all of it).</summary>
    public const int MaxShown = 4000;

    public ToolLineViewModel(string id, string line, string arguments, string? result)
    {
        Id = id;
        _line = line;
        _arguments = arguments;
        Update(result);
    }

    private readonly string _line;
    private readonly string _arguments;

    /// <summary>The call's id, which its result answers.</summary>
    public string Id { get; }

    /// <summary>"Using fetch_url: example.com…" while it runs, then "Used fetch_url: example.com".</summary>
    [ObservableProperty]
    public partial string Header { get; private set; } = "";

    [ObservableProperty]
    public partial string Detail { get; private set; } = "";

    /// <summary>Shows the result (null: the call is running).</summary>
    public void Update(string? result)
    {
        // The line is the host's English "Used <tool>: <what>"; the verb is the UI's.
        string? what = _line.StartsWith("Used ", StringComparison.Ordinal) ? _line[5..] : null;
        Header = what is null ? (result is null ? string.Concat("Using", _line.AsSpan(4), "…") : _line)
            : result is null ? Loc.Format("Chat_ToolUsing", what) : Loc.Format("Chat_ToolUsed", what);
        string shown = result is null ? "" : result.Length <= MaxShown ? result : result[..MaxShown] + "…";
        Detail = result is null ? Loc.Format("Chat_ToolArguments", _arguments) : Loc.Format("Chat_ToolArgumentsResult", _arguments, shown);
    }
}

/// <summary>One message in the transcript. An answer streams into <see cref="Text"/> and <see cref="Reasoning"/>;
/// the thinking part shows collapsed under "Thought for N s", and each tool call as a collapsed line
/// (<see cref="Tools"/>). An answer that used tools shows the text and the reasoning of all its steps.</summary>
public sealed partial class MessageViewModel : ObservableObject
{
    public MessageViewModel(StoredMessage stored, Func<string, string>? imagePath = null)
    {
        Stored = stored;
        Images = stored.Images?.Select(n => new ImageViewModel(n, imagePath?.Invoke(n) ?? n)).ToArray() ?? [];
        Text = stored.Content;
        Reasoning = stored.Reasoning ?? "";
        Stats = stored.Stats;
        Error = stored.Error;
        Notice = stored.Notice;
        ThoughtSeconds = stored.ThoughtSeconds;
        if (stored.ToolTurns is { Count: > 0 } turns)
        {
            IEnumerable<StoredToolTurn> steps = turns.Where(t => t.Role == "assistant");
            Text = Join(steps.Select(t => t.Content).Append(stored.Content));
            Reasoning = Join(steps.Select(t => t.Reasoning ?? "").Append(stored.Reasoning ?? ""));
            var results = turns.Where(t => t.Role == "tool" && t.ToolCallId is not null)
                .GroupBy(t => t.ToolCallId!).ToDictionary(g => g.Key, g => g.First().Content);
            foreach (StoredToolCall call in steps.SelectMany(t => t.ToolCalls ?? []))
            {
                string id = call.Id ?? "";
                Tools.Add(new ToolLineViewModel(id, Hosting.Chat.Tools.ChatTool.Line(Hosting.Chat.Tools.BuiltInTools.Find(call.Name), call.Name, call.Arguments),
                    call.Arguments, results.GetValueOrDefault(id) ?? ""));
            }
        }
        Tools.CollectionChanged += (_, _) => OnPropertyChanged(nameof(HasTools));
    }

    /// <summary>The non-empty parts, a blank line between them.</summary>
    internal static string Join(IEnumerable<string> parts) => string.Join("\n\n", parts.Select(p => p.Trim()).Where(p => p.Length > 0));

    /// <summary>The tool calls of the answer, in order.</summary>
    public ObservableCollection<ToolLineViewModel> Tools { get; } = [];

    public bool HasTools => Tools.Count > 0;

    public StoredMessage Stored { get; }
    public bool IsUser => Stored.Role == "user";
    public bool IsAssistant => !IsUser;

    public IReadOnlyList<ImageViewModel> Images { get; }
    public bool HasImages => Images.Count > 0;
    public bool HasUserText => IsUser && Text.Length > 0;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasText))]
    public partial string Text { get; set; }

    public bool HasText => Text.Length > 0;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasReasoning))]
    public partial string Reasoning { get; set; }

    public bool HasReasoning => Reasoning.Length > 0;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ReasoningHeader))]
    public partial bool IsThinking { get; set; }

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ReasoningHeader))]
    public partial double? ThoughtSeconds { get; set; }

    /// <summary>"Thinking…" while it thinks, then "Thought for 4 s".</summary>
    public string ReasoningHeader => IsThinking || ThoughtSeconds is null
        ? Loc.Get("Chat_Thinking")
        : Loc.Format("Chat_ThoughtFor", Math.Max(1, Math.Round(ThoughtSeconds.Value)).ToString(CultureInfo.InvariantCulture));

    /// <summary>"Waiting for 1 request", "Loading Qwen3-0.6B-Q8_0…", "Reading the prompt…" before the first token.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasProgress))]
    public partial string? Progress { get; set; }

    public bool HasProgress => Progress is not null;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasStats))]
    public partial string? Stats { get; set; }

    public bool HasStats => Stats is not null;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    public partial string? Error { get; set; }

    public bool HasError => Error is not null;

    /// <summary>Why the answer stopped short without failing: "The reply stopped: the context is full (N tokens)…".</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasNotice))]
    public partial string? Notice { get; set; }

    public bool HasNotice => Notice is not null;

    /// <summary>The answer failed for want of the model's mmproj: offer to choose one.</summary>
    [ObservableProperty]
    public partial bool CanChooseMmproj { get; set; }

    /// <summary>The catalog's download of the missing mmproj, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanDownloadMmproj), nameof(MmprojDownloadText))]
    public partial Models.DownloadRequest? MmprojDownload { get; set; }

    public bool CanDownloadMmproj => MmprojDownload is not null;

    public string MmprojDownloadText => MmprojDownload is { } d ? Loc.Format("Chat_MmprojDownload", Models.Format.Bytes(d.TotalBytes)) : "";

    [ObservableProperty]
    public partial bool IsStreaming { get; set; }

    /// <summary>Copies the streamed state into <see cref="Stored"/>.</summary>
    internal void Commit()
    {
        Stored.Content = Text;
        Stored.Reasoning = Reasoning.Length > 0 ? Reasoning : null;
        Stored.ThoughtSeconds = ThoughtSeconds;
        Stored.Stats = Stats;
        Stored.Error = Error;
        Stored.Notice = Notice;
    }
}

/// <summary>The reasoning-effort choices the input row offers.</summary>
public sealed record EffortChoice(ReasoningEffort Effort, string Label)
{
    public static IReadOnlyList<EffortChoice> All { get; } =
    [
        new(ReasoningEffort.Default, Loc.Get("Chat_EffortDefault")),
        new(ReasoningEffort.Off, Loc.Get("Chat_EffortOff")),
        new(ReasoningEffort.High, Loc.Get("Chat_EffortHigh")),
    ];

    public static EffortChoice From(string? stored) =>
        All.FirstOrDefault(c => string.Equals(c.Effort.ToString(), stored, StringComparison.OrdinalIgnoreCase)) ?? All[0];

    public override string ToString() => Label;
}

/// <summary>A conversation (docs/design-app.md 3.3): the transcript, the input box, Send, Stop and
/// Regenerate. A turn goes through the host's queue and loads the model in use when needed; the answer streams in
/// batches of about 30 ms.</summary>
public sealed partial class ChatViewModel : ObservableObject
{
    /// <summary>How often streamed text is pushed to the transcript.</summary>
    public static readonly TimeSpan FlushInterval = TimeSpan.FromMilliseconds(30);

    private readonly IEngineHost _host;
    private readonly ShellViewModel _shell;
    private readonly IClock _clock;
    private readonly ConversationStore? _store;
    private readonly IDialogs? _dialogs;
    private readonly IModelService? _models;
    private CancellationTokenSource? _turn;

    /// <summary>The most images one message takes.</summary>
    public const int MaxImages = 8;

    /// <summary>The image files Attach offers.</summary>
    public static readonly string[] ImageExtensions = [".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"];

    public ChatViewModel(Conversation conversation, IEngineHost host, ShellViewModel shell, IClock? clock = null,
        ConversationStore? store = null, IDialogs? dialogs = null, IModelService? models = null)
    {
        _models = models;
        Conversation = conversation;
        _host = host;
        _shell = shell;
        _clock = clock ?? SystemClock.Instance;
        _store = store;
        _dialogs = dialogs;
        foreach (StoredMessage m in conversation.Messages)
        {
            Messages.Add(new MessageViewModel(m, ImagePath));
        }
        Attachments.CollectionChanged += (_, _) =>
        {
            OnPropertyChanged(nameof(HasAttachments));
            SendCommand.NotifyCanExecuteChanged();
        };
        Effort = EffortChoice.From(conversation.Reasoning);
        _shell.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName is nameof(ShellViewModel.HasModel))
            {
                SendCommand.NotifyCanExecuteChanged();
                OnPropertyChanged(nameof(Placeholder));
            }
        };
    }

    public Conversation Conversation { get; }
    public ObservableCollection<MessageViewModel> Messages { get; } = [];
    public IReadOnlyList<EffortChoice> Efforts => EffortChoice.All;

    /// <summary>Raised after each message or answer, to save the conversation.</summary>
    public event Action<ChatViewModel>? Changed;

    [ObservableProperty]
    public partial EffortChoice Effort { get; set; }

    /// <summary><see cref="Effort"/> as an index into <see cref="Efforts"/> (the combo box).</summary>
    public int EffortIndex
    {
        get => EffortChoice.All.ToList().IndexOf(Effort);
        set
        {
            if (value >= 0 && value < EffortChoice.All.Count)
            {
                Effort = EffortChoice.All[value];
            }
        }
    }

    partial void OnEffortChanged(EffortChoice value)
    {
        OnPropertyChanged(nameof(EffortIndex));
        string stored = value.Effort.ToString().ToLowerInvariant();
        if (Conversation.Reasoning != stored)
        {
            Conversation.Reasoning = stored;
            Changed?.Invoke(this);
        }
    }

    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SendCommand))]
    public partial string Input { get; set; } = "";

    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SendCommand), nameof(StopCommand), nameof(RegenerateCommand))]
    [NotifyPropertyChangedFor(nameof(IsIdle))]
    public partial bool IsBusy { get; private set; }

    public bool IsIdle => !IsBusy;

    public string Placeholder => _shell.HasModel ? Loc.Format("Chat_PlaceholderModel", _shell.ModelName) : Loc.Get("Chat_PlaceholderNoModel");

    public string Title => Conversation.Title;

    /// <summary>How long after an agent's last request the chat warns that chatting slows the agent down.</summary>
    public static readonly TimeSpan AgentActiveWindow = TimeSpan.FromMinutes(5);

    /// <summary>"An agent is using the model…" while the last HTTP request is less than five minutes old
    /// (docs/design-app.md 6.8): a chat turn replaces the agent's cached prompt.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasAgentNotice))]
    public partial string? AgentNotice { get; private set; }

    public bool HasAgentNotice => AgentNotice is not null;

    /// <summary>Reads the request log again (the window's timer).</summary>
    public void RefreshAgentNotice() =>
        AgentNotice = _shell.Requests.LastAgentActivity is { } t && _clock.Now - t < AgentActiveWindow
            ? Loc.Get("Chat_AgentNotice")
            : null;

    private string ImagePath(string name) => _store?.ImagePath(name) ?? name;

    /// <summary>Images attached to the next message.</summary>
    public ObservableCollection<ImageViewModel> Attachments { get; } = [];

    public bool HasAttachments => Attachments.Count > 0;

    /// <summary>The store names of <see cref="Attachments"/> (kept when other conversations' images are pruned).</summary>
    public IEnumerable<string> PendingImages => Attachments.Select(a => a.Name);

    /// <summary>Why the last image could not be attached, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasAttachError))]
    public partial string? AttachError { get; set; }

    public bool HasAttachError => AttachError is not null;

    public bool CanAttach => _store is not null;

    /// <summary>Attaches an image file chosen in the file picker.</summary>
    [RelayCommand]
    private async Task AttachAsync()
    {
        if (_dialogs is null || await _dialogs.PickFileAsync(ImageExtensions) is not { } path)
        {
            return;
        }
        byte[] bytes;
        try
        {
            bytes = await File.ReadAllBytesAsync(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            AttachError = Loc.Format("Chat_CannotRead", System.IO.Path.GetFileName(path), e.Message);
            return;
        }
        AddImage(bytes, System.IO.Path.GetExtension(path));
    }

    /// <summary>Attaches an image from its file bytes (a pasted bitmap comes as PNG). False, with
    /// <see cref="AttachError"/> set, when it does not decode or the message has <see cref="MaxImages"/> already.</summary>
    public bool AddImage(byte[] bytes, string extension)
    {
        if (_store is null)
        {
            return false;
        }
        if (Attachments.Count >= MaxImages)
        {
            AttachError = Loc.Format("Chat_TooManyImages", MaxImages);
            return false;
        }
        try
        {
            _ = ImageData.Decode(bytes);
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or ArgumentException)
        {
            AttachError = Loc.Format("Chat_NotAnImage", e.Message);
            return false;
        }
        string name;
        try
        {
            name = _store.SaveImage(bytes, extension.Length > 0 ? extension : ".png");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            AttachError = Loc.Format("Chat_CannotStoreImage", e.Message);
            return false;
        }
        AttachError = null;
        Attachments.Add(new ImageViewModel(name, _store.ImagePath(name), a => Attachments.Remove(a)));
        return true;
    }

    private bool CanSend() => !IsBusy && _shell.HasModel && (!string.IsNullOrWhiteSpace(Input) || Attachments.Count > 0);

    [RelayCommand(CanExecute = nameof(CanSend))]
    private async Task SendAsync()
    {
        string text = Input.Trim();
        Input = "";
        List<string>? images = Attachments.Count > 0 ? [.. Attachments.Select(a => a.Name)] : null;
        Attachments.Clear();
        AttachError = null;
        var user = new StoredMessage { Role = "user", Content = text, Images = images, Time = _clock.Now };
        Conversation.Messages.Add(user);
        Messages.Add(new MessageViewModel(user, ImagePath));
        if (!Conversation.TitleSet && Conversation.Messages.Count(m => m.Role == "user") == 1)
        {
            Conversation.Title = Conversation.TitleFrom(text.Length > 0 ? text : Loc.Get("Chat_ImageTitle"));
            OnPropertyChanged(nameof(Title));
        }
        Touch();
        await AnswerAsync();
    }

    private bool CanStop() => IsBusy;

    [RelayCommand(CanExecute = nameof(CanStop))]
    private void Stop() => _turn?.Cancel();

    private bool CanRegenerate() => !IsBusy && _shell.HasModel && Messages.Count > 0 && Messages[^1].IsAssistant;

    /// <summary>Replaces the last answer with a new one.</summary>
    [RelayCommand(CanExecute = nameof(CanRegenerate))]
    private async Task RegenerateAsync()
    {
        Conversation.Messages.RemoveAt(Conversation.Messages.Count - 1);
        Messages.RemoveAt(Messages.Count - 1);
        await AnswerAsync();
    }

    /// <summary>Chooses the mmproj file for the model in use after an answer failed for want of one, then answers
    /// again with it.</summary>
    [RelayCommand]
    private async Task ChooseMmprojAsync(MessageViewModel? failed)
    {
        if (_dialogs is null || _shell.ModelPath is not { } model || IsBusy)
        {
            return;
        }
        if (await _dialogs.PickFileAsync(".gguf") is not { } mmproj)
        {
            return;
        }
        if (MmprojCheck.Problem(model, mmproj) is { } problem)
        {
            if (failed is not null)
            {
                failed.Error = problem;
            }
            return;
        }
        await UseMmprojAsync(model, mmproj, failed);
    }

    /// <summary>Downloads the mmproj the catalog pins for the model in use next to it, then answers again.</summary>
    [RelayCommand]
    private async Task DownloadMmprojAsync(MessageViewModel? failed)
    {
        if (_models is null || failed?.MmprojDownload is not { } request || _shell.ModelPath is not { } model || IsBusy)
        {
            return;
        }
        IsBusy = true;
        failed.CanChooseMmproj = false;
        failed.MmprojDownload = null;
        failed.Error = null;
        failed.Progress = Loc.Get("Chat_MmprojDownloading");
        string? path = null;
        try
        {
            var progress = new Progress<Models.DownloadProgress>(p => failed.Progress = p.BytesTotal > 0
                ? Loc.Format("Chat_MmprojDownloadingPercent", (100.0 * p.BytesDone / p.BytesTotal).ToString("F0", CultureInfo.InvariantCulture))
                : Loc.Get("Chat_MmprojDownloading"));
            path = (await _models.DownloadAsync(request, progress, CancellationToken.None))[0];
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            failed.Error = Loc.Format("Chat_MmprojDownloadFailed", e.Message);
            failed.MmprojDownload = request;
            failed.CanChooseMmproj = _dialogs is not null;
        }
        finally
        {
            failed.Progress = null;
            IsBusy = false;
        }
        if (path is not null)
        {
            await UseMmprojAsync(model, path, failed);
        }
    }

    /// <summary>Keeps <paramref name="mmproj"/> for <paramref name="model"/>, unloads the model so the next turn loads
    /// it with the mmproj, and answers again when <paramref name="failed"/> is the last message.</summary>
    private async Task UseMmprojAsync(string model, string mmproj, MessageViewModel? failed)
    {
        _shell.Settings.Mmproj[model] = mmproj;
        _shell.Save();
        await _host.UnloadAsync();
        if (failed is not null && Messages.Count > 0 && Messages[^1] == failed)
        {
            await RegenerateAsync();
        }
    }

    private void Touch()
    {
        Conversation.Updated = _clock.Now;
        Changed?.Invoke(this);
    }

    /// <summary>Streams an answer to the conversation so far.</summary>
    private async Task AnswerAsync()
    {
        var stored = new StoredMessage
        {
            Role = "assistant", Time = _clock.Now,
            Model = _shell.ModelPath is { } p ? Gguf.GgufFile.ModelName(p) : null,
        };
        var answer = new MessageViewModel(stored) { IsStreaming = true, Progress = Loc.Get("Chat_Starting") };
        Messages.Add(answer);
        IsBusy = true;
        _turn = new CancellationTokenSource();
        var text = new StringBuilder();
        var reasoning = new StringBuilder();
        var sinceFlush = Stopwatch.StartNew();
        long? thinkStart = null;
        double thoughtBefore = 0;
        long? firstPiece = null;
        int pieces = 0;
        bool finished = false;
        // After a tool call the next step's text and reasoning start a new paragraph.
        bool newText = false, newReasoning = false;
        ChatEvent.Finished? done = null;
        long logId = _shell.Requests.ChatStarted();
        void EndThinking()
        {
            if (answer.IsThinking && thinkStart is { } t)
            {
                answer.IsThinking = false;
                thoughtBefore += Stopwatch.GetElapsedTime(t).TotalSeconds;
                answer.ThoughtSeconds = thoughtBefore;
                thinkStart = null;
            }
        }
        void Flush()
        {
            answer.Text = text.ToString();
            answer.Reasoning = reasoning.ToString();
            sinceFlush.Restart();
            if (!finished && firstPiece is { } t0 && pieces > 1 && Stopwatch.GetElapsedTime(t0).TotalSeconds is > 0.25 and var s)
            {
                // A piece is about one token; the finished answer reports the exact figure.
                _shell.Status.ReportSpeed((pieces - 1) / s, live: true);
            }
        }
        try
        {
            IReadOnlyList<ChatMessage> history = History();
            AppSettings settings = _shell.Settings;
            IReadOnlyList<Hosting.Chat.Tools.ChatTool>? tools = settings.ToolsEnabled ? Hosting.Chat.Tools.BuiltInTools.Create(settings.WebFetchEnabled) : null;
            await foreach (ChatEvent e in _host.ChatAsync(new ChatTurnRequest(history, Effort.Effort, Tools: tools), _turn.Token))
            {
                switch (e)
                {
                    case ChatEvent.Waiting w:
                        answer.Progress = w.Ahead == 1 ? Loc.Get("Chat_WaitingOne") : Loc.Format("Chat_WaitingMany", w.Ahead);
                        break;
                    case ChatEvent.Loading l:
                        answer.Progress = Loc.Format("Chat_Loading", l.Model);
                        break;
                    case ChatEvent.Started:
                        answer.Progress = Loc.Get("Chat_ReadingPrompt");
                        break;
                    case ChatEvent.Piece piece:
                        answer.Progress = null;
                        firstPiece ??= Stopwatch.GetTimestamp();
                        pieces++;
                        if (piece.IsReasoning)
                        {
                            if (thinkStart is null)
                            {
                                thinkStart = Stopwatch.GetTimestamp();
                                answer.IsThinking = true;
                            }
                            if (newReasoning && piece.Text.Trim().Length > 0)
                            {
                                newReasoning = false;
                                reasoning.Length = reasoning.ToString().TrimEnd().Length;
                                reasoning.Append(reasoning.Length > 0 ? "\n\n" + piece.Text.TrimStart() : piece.Text.TrimStart());
                            }
                            else if (!newReasoning)
                            {
                                reasoning.Append(piece.Text);
                            }
                        }
                        else
                        {
                            EndThinking();
                            if (newText && piece.Text.Trim().Length > 0)
                            {
                                newText = false;
                                text.Length = text.ToString().TrimEnd().Length;
                                text.Append(text.Length > 0 ? "\n\n" : "");
                                text.Append(piece.Text.TrimStart());
                            }
                            else if (!newText)
                            {
                                // The template's blank lines between the thinking and the answer.
                                text.Append(text.Length == 0 ? piece.Text.TrimStart() : piece.Text);
                            }
                        }
                        if (sinceFlush.Elapsed >= FlushInterval)
                        {
                            Flush();
                        }
                        break;
                    case ChatEvent.Tool { Run: var run }:
                        EndThinking();
                        newText = newReasoning = true;
                        if (answer.Tools.FirstOrDefault(l => l.Id == run.Id) is { } line)
                        {
                            line.Update(run.Result);
                        }
                        else
                        {
                            answer.Tools.Add(new ToolLineViewModel(run.Id, run.Line, run.Arguments, run.Result));
                        }
                        Flush();
                        break;
                    case ChatEvent.Finished f:
                        finished = true;
                        done = f;
                        answer.Stats = StatsText.Line(f.Stats, f.Stopped, prompt: false, separator: "  ·  ", contextFull: f.Reply?.ContextFull == true);
                        if (!f.Stopped && f.Reply is { ContextFull: true } full)
                        {
                            answer.Notice = Loc.Format("Chat_ContextFull", full.ContextSize);
                        }
                        _shell.Status.ReportSpeed(f.Stats.DecodeTokensPerSecond, live: false);
                        if (!f.Stopped && _shell.ModelPath is { } path)
                        {
                            _shell.RecordSpeed(path, f.Stats.DecodeTokensPerSecond);
                        }
                        break;
                }
            }
        }
        catch (OperationCanceledException) when (_turn.IsCancellationRequested)
        {
            answer.Stats ??= Loc.Get("Chat_Stopped");
        }
        catch (ImageInputException ex)
        {
            answer.MmprojDownload = ex.NeedsMmproj && ex.ModelPath is { } m ? _models?.MmprojRequest(m) : null;
            answer.Error = !ex.NeedsMmproj ? ex.Message
                : answer.MmprojDownload is not null ? Loc.Format("Chat_MmprojMissingDownload", ex.Message)
                : Loc.Format("Chat_MmprojMissingChoose", ex.Message);
            answer.CanChooseMmproj = ex.NeedsMmproj && _dialogs is not null;
        }
        catch (Exception ex)
        {
            answer.Error = ex.Message;
        }
        finally
        {
            _shell.Requests.ChatFinished(logId, done?.Stats, answer.Error, stopped: done?.Stopped ?? answer.Error is null,
                contextFull: done?.Reply is { ContextFull: true } full ? full.ContextSize : 0);
            EndThinking();
            Flush();
            text.Clear();
            answer.Progress = null;
            answer.IsStreaming = false;
            answer.Commit();
            if (done is { ToolTurns.Count: > 0, Reply: { } last })
            {
                // The text shown is every step's; the history keeps the steps and the last answer apart.
                stored.ToolTurns = [.. done.ToolTurns.Select(StoredToolTurn.From)];
                stored.Content = last.Content.Trim();
                stored.Reasoning = last.Reasoning.Trim() is { Length: > 0 } r ? r : null;
            }
            Conversation.Messages.Add(stored);
            _turn.Dispose();
            _turn = null;
            IsBusy = false;
            Touch();
        }
    }

    /// <summary>The conversation for the model: answers that failed or stopped before any text left out, answers with
    /// their reasoning (the template keeps or drops it, as for the server's and the CLI's history), images read from
    /// the store, and the tool calls and results of an answer that used tools before it.</summary>
    private ChatMessage[] History() => Conversation.Messages
        .Where(m => m.Role == "user" || m.Content.Length > 0)
        .SelectMany(m =>
        {
            if (m.Role != "user")
            {
                var answer = new ChatMessage(m.Role, m.Content, string.IsNullOrEmpty(m.Reasoning) ? null : m.Reasoning);
                return m.ToolTurns is { Count: > 0 } turns ? [.. turns.Select(t => t.ToMessage()), answer] : [answer];
            }
            if (m.Images is not { Count: > 0 } images)
            {
                return new[] { new ChatMessage(m.Role, m.Content) };
            }
            var parts = new List<ChatPart>();
            foreach (string name in images)
            {
                parts.Add(ImageData.Load(ImagePath(name)));
            }
            if (m.Content.Length > 0)
            {
                parts.Add(m.Content);
            }
            return new[] { ChatMessage.User(parts) };
        })
        .ToArray();
}
