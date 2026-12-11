using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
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

/// <summary>One message in the transcript. An answer streams into <see cref="Text"/> and <see cref="Reasoning"/>;
/// the thinking part shows collapsed under "Thought for N s".</summary>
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
        ThoughtSeconds = stored.ThoughtSeconds;
    }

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
        ? "Thinking…"
        : $"Thought for {Math.Max(1, Math.Round(ThoughtSeconds.Value)).ToString(CultureInfo.InvariantCulture)} s";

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

    /// <summary>The answer failed for want of the model's mmproj: offer to choose one.</summary>
    [ObservableProperty]
    public partial bool CanChooseMmproj { get; set; }

    /// <summary>The catalog's download of the missing mmproj, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanDownloadMmproj), nameof(MmprojDownloadText))]
    public partial Models.DownloadRequest? MmprojDownload { get; set; }

    public bool CanDownloadMmproj => MmprojDownload is not null;

    public string MmprojDownloadText => MmprojDownload is { } d ? $"Download it ({Models.Format.Bytes(d.TotalBytes)})" : "";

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
    }
}

/// <summary>The reasoning-effort choices the input row offers.</summary>
public sealed record EffortChoice(ReasoningEffort Effort, string Label)
{
    public static IReadOnlyList<EffortChoice> All { get; } =
    [
        new(ReasoningEffort.Default, "Think"),
        new(ReasoningEffort.Off, "Don't think"),
        new(ReasoningEffort.High, "Think hard"),
    ];

    public static EffortChoice From(string? stored) =>
        All.FirstOrDefault(c => string.Equals(c.Effort.ToString(), stored, StringComparison.OrdinalIgnoreCase)) ?? All[0];

    public override string ToString() => Label;
}

/// <summary>A conversation (docs/research/gui-design.md 3.3): the transcript, the input box, Send, Stop and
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

    public string Placeholder => _shell.HasModel ? "Message " + _shell.ModelName : "Choose a model to start";

    public string Title => Conversation.Title;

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
            AttachError = $"Cannot read {System.IO.Path.GetFileName(path)}: {e.Message}";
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
            AttachError = $"A message takes at most {MaxImages} images.";
            return false;
        }
        try
        {
            _ = ImageData.Decode(bytes);
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or ArgumentException)
        {
            AttachError = $"Not an image DirectLLM can read: {e.Message}";
            return false;
        }
        string name;
        try
        {
            name = _store.SaveImage(bytes, extension.Length > 0 ? extension : ".png");
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            AttachError = $"Cannot store the image: {e.Message}";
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
            Conversation.Title = Conversation.TitleFrom(text.Length > 0 ? text : "Image");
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
        failed.Progress = "Downloading the mmproj…";
        string? path = null;
        try
        {
            var progress = new Progress<Models.DownloadProgress>(p => failed.Progress = p.BytesTotal > 0
                ? string.Create(CultureInfo.InvariantCulture, $"Downloading the mmproj… {100.0 * p.BytesDone / p.BytesTotal:F0}%")
                : "Downloading the mmproj…");
            path = (await _models.DownloadAsync(request, progress, CancellationToken.None))[0];
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            failed.Error = "The mmproj download failed: " + e.Message;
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
        var answer = new MessageViewModel(stored) { IsStreaming = true, Progress = "Starting…" };
        Messages.Add(answer);
        IsBusy = true;
        _turn = new CancellationTokenSource();
        var text = new StringBuilder();
        var reasoning = new StringBuilder();
        var sinceFlush = Stopwatch.StartNew();
        long? thinkStart = null;
        long? firstPiece = null;
        int pieces = 0;
        bool finished = false;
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
            await foreach (ChatEvent e in _host.ChatAsync(new ChatTurnRequest(history, Effort.Effort), _turn.Token))
            {
                switch (e)
                {
                    case ChatEvent.Waiting w:
                        answer.Progress = w.Ahead == 1 ? "Waiting for 1 request" : $"Waiting for {w.Ahead} requests";
                        break;
                    case ChatEvent.Loading l:
                        answer.Progress = $"Loading {l.Model}…";
                        break;
                    case ChatEvent.Started:
                        answer.Progress = "Reading the prompt…";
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
                            reasoning.Append(piece.Text);
                        }
                        else
                        {
                            if (answer.IsThinking)
                            {
                                answer.IsThinking = false;
                                answer.ThoughtSeconds = Stopwatch.GetElapsedTime(thinkStart!.Value).TotalSeconds;
                            }
                            // The template's blank lines between the thinking and the answer.
                            text.Append(text.Length == 0 ? piece.Text.TrimStart() : piece.Text);
                        }
                        if (sinceFlush.Elapsed >= FlushInterval)
                        {
                            Flush();
                        }
                        break;
                    case ChatEvent.Finished f:
                        finished = true;
                        answer.Stats = StatsText(f.Stats, f.Stopped);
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
            answer.Stats ??= "stopped";
        }
        catch (ImageInputException ex)
        {
            answer.MmprojDownload = ex.NeedsMmproj && ex.ModelPath is { } m ? _models?.MmprojRequest(m) : null;
            answer.Error = !ex.NeedsMmproj ? ex.Message
                : answer.MmprojDownload is not null ? ex.Message + " Download it from the model's catalog repository, or choose the file."
                : ex.Message + " Choose the mmproj file for it (from the model's Hugging Face repository: mmproj-*.gguf).";
            answer.CanChooseMmproj = ex.NeedsMmproj && _dialogs is not null;
        }
        catch (Exception ex)
        {
            answer.Error = ex.Message;
        }
        finally
        {
            if (answer.IsThinking && thinkStart is { } t)
            {
                answer.IsThinking = false;
                answer.ThoughtSeconds = Stopwatch.GetElapsedTime(t).TotalSeconds;
            }
            Flush();
            text.Clear();
            answer.Progress = null;
            answer.IsStreaming = false;
            answer.Commit();
            Conversation.Messages.Add(stored);
            _turn.Dispose();
            _turn = null;
            IsBusy = false;
            Touch();
        }
    }

    /// <summary>The conversation for the model: answers that failed or stopped before any text left out, answers with
    /// their reasoning (the template keeps or drops it, as for the server's and the CLI's history), images read from
    /// the store.</summary>
    private ChatMessage[] History() => Conversation.Messages
        .Where(m => m.Role == "user" || m.Content.Length > 0)
        .Select(m =>
        {
            if (m.Role != "user")
            {
                return new ChatMessage(m.Role, m.Content, string.IsNullOrEmpty(m.Reasoning) ? null : m.Reasoning);
            }
            if (m.Images is not { Count: > 0 } images)
            {
                return new ChatMessage(m.Role, m.Content);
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
            return ChatMessage.User(parts);
        })
        .ToArray();

    internal static string StatsText(GenerationStats s, bool stopped)
    {
        string text = string.Create(CultureInfo.InvariantCulture,
            $"{s.GeneratedTokens} tokens  ·  {s.DecodeTokensPerSecond:F1} tok/s");
        if (stopped)
        {
            text += "  ·  stopped";
        }
        else if (s.FinishReason == FinishReason.Length)
        {
            text += "  ·  length limit";
        }
        return text;
    }
}
