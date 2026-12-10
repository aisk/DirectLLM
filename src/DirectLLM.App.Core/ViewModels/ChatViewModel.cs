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

namespace DirectLLM.App.ViewModels;

/// <summary>One message in the transcript. An answer streams into <see cref="Text"/> and <see cref="Reasoning"/>;
/// the thinking part shows collapsed under "Thought for N s".</summary>
public sealed partial class MessageViewModel : ObservableObject
{
    public MessageViewModel(StoredMessage stored)
    {
        Stored = stored;
        Text = stored.Content;
        Reasoning = stored.Reasoning ?? "";
        Stats = stored.Stats;
        Error = stored.Error;
        ThoughtSeconds = stored.ThoughtSeconds;
    }

    public StoredMessage Stored { get; }
    public bool IsUser => Stored.Role == "user";
    public bool IsAssistant => !IsUser;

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
    private CancellationTokenSource? _turn;

    public ChatViewModel(Conversation conversation, IEngineHost host, ShellViewModel shell, IClock? clock = null)
    {
        Conversation = conversation;
        _host = host;
        _shell = shell;
        _clock = clock ?? SystemClock.Instance;
        foreach (StoredMessage m in conversation.Messages)
        {
            Messages.Add(new MessageViewModel(m));
        }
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

    private bool CanSend() => !IsBusy && _shell.HasModel && !string.IsNullOrWhiteSpace(Input);

    [RelayCommand(CanExecute = nameof(CanSend))]
    private async Task SendAsync()
    {
        string text = Input.Trim();
        Input = "";
        var user = new StoredMessage { Role = "user", Content = text, Time = _clock.Now };
        Conversation.Messages.Add(user);
        Messages.Add(new MessageViewModel(user));
        if (!Conversation.TitleSet && Conversation.Messages.Count(m => m.Role == "user") == 1)
        {
            Conversation.Title = Conversation.TitleFrom(text);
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

    private void Touch()
    {
        Conversation.Updated = _clock.Now;
        Changed?.Invoke(this);
    }

    /// <summary>Streams an answer to the conversation so far.</summary>
    private async Task AnswerAsync()
    {
        IReadOnlyList<ChatMessage> history = Conversation.Messages
            .Where(m => m.Role == "user" || m.Content.Length > 0) // not an answer that failed or stopped before any text
            .Select(m => new ChatMessage(m.Role, m.Content))
            .ToArray();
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
        void Flush()
        {
            answer.Text = text.ToString();
            answer.Reasoning = reasoning.ToString();
            sinceFlush.Restart();
            if (firstPiece is { } t0 && pieces > 1 && Stopwatch.GetElapsedTime(t0).TotalSeconds is > 0.25 and var s)
            {
                // A piece is about one token; the finished answer reports the exact figure.
                _shell.Status.ReportSpeed((pieces - 1) / s, live: true);
            }
        }
        try
        {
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
