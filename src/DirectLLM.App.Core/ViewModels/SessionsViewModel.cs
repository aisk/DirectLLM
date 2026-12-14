using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>A conversation in the session list.</summary>
public sealed partial class SessionItemViewModel(SessionsViewModel owner, Conversation conversation) : ObservableObject
{
    public Conversation Conversation { get; } = conversation;
    public string Id => Conversation.Id;

    public string Title => Conversation.Title;

    /// <summary>"Today", "Yesterday", "Earlier" on the first item of each group, else null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasGroup))]
    public partial string? Group { get; internal set; }

    public bool HasGroup => Group is not null;

    internal void TitleChanged() => OnPropertyChanged(nameof(Title));

    [RelayCommand]
    private Task RenameAsync() => owner.RenameAsync(this);

    [RelayCommand]
    private Task DeleteAsync() => owner.DeleteAsync(this);
}

/// <summary>The session list (docs/design-app.md 3.2): the conversations, newest first in Today, Yesterday
/// and Earlier; New chat, switch, rename and delete. A conversation is saved after each message and answer; a new
/// chat is not saved until its first message.</summary>
public sealed partial class SessionsViewModel : ObservableObject
{
    private readonly ConversationStore _store;
    private readonly IEngineHost _host;
    private readonly ShellViewModel _shell;
    private readonly IDialogs _dialogs;
    private readonly IClock _clock;
    private readonly IModelService? _models;
    private readonly Dictionary<string, ChatViewModel> _chats = [];

    internal SessionsViewModel(ConversationStore store, IEngineHost host, ShellViewModel shell, IDialogs dialogs, IClock? clock = null,
        IModelService? models = null)
    {
        _models = models;
        _store = store;
        _host = host;
        _shell = shell;
        _dialogs = dialogs;
        _clock = clock ?? SystemClock.Instance;
    }

    public ObservableCollection<SessionItemViewModel> Items { get; } = [];

    /// <summary>The conversation shown; null shows the models screen.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CurrentItem))]
    public partial ChatViewModel? Current { get; private set; }

    /// <summary>The list item of <see cref="Current"/> (null for a new chat not saved yet).</summary>
    public SessionItemViewModel? CurrentItem => Current is { } c ? Items.FirstOrDefault(i => i.Id == c.Conversation.Id) : null;

    /// <summary>Why some conversation files were skipped, or null.</summary>
    [ObservableProperty]
    public partial string? Error { get; private set; }

    public bool IsEmpty => Items.Count == 0;

    /// <summary>Reads the conversations from disk.</summary>
    public void Load()
    {
        Items.Clear();
        foreach (Conversation c in _store.LoadAll())
        {
            Items.Add(new SessionItemViewModel(this, c));
        }
        Error = _store.Skipped.Count > 0
            ? Loc.Format("Sessions_Skipped", _store.Skipped.Count)
            : null;
        Regroup();
    }

    /// <summary>A new, empty conversation (saved with its first message).</summary>
    public ChatViewModel NewChat()
    {
        // An empty new chat that is already open is reused.
        if (Current is { } open && open.Conversation.Messages.Count == 0)
        {
            return open;
        }
        DateTimeOffset now = _clock.Now;
        var conversation = new Conversation { Created = now, Updated = now };
        Current = Attach(conversation);
        return Current;
    }

    public void ShowModels() => Current = null;

    public void Open(SessionItemViewModel item) => Current = _chats.GetValueOrDefault(item.Id) ?? Attach(item.Conversation);

    private ChatViewModel Attach(Conversation conversation)
    {
        var chat = new ChatViewModel(conversation, _host, _shell, _clock, _store, _dialogs, _models);
        chat.Changed += Save;
        _chats[conversation.Id] = chat;
        return chat;
    }

    private void Save(ChatViewModel chat)
    {
        Conversation c = chat.Conversation;
        if (c.Messages.Count == 0)
        {
            return;
        }
        try
        {
            _store.Save(c);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Error = Loc.Format("Sessions_SaveFailed", e.Message);
            return;
        }
        SessionItemViewModel? item = Items.FirstOrDefault(i => i.Id == c.Id);
        if (item is null)
        {
            item = new SessionItemViewModel(this, c);
            Items.Insert(0, item);
            OnPropertyChanged(nameof(IsEmpty));
        }
        else
        {
            item.TitleChanged();
            int index = Items.IndexOf(item);
            if (index > 0)
            {
                Items.Move(index, 0);
            }
        }
        Regroup();
        OnPropertyChanged(nameof(CurrentItem));
    }

    internal async Task RenameAsync(SessionItemViewModel item)
    {
        string? title = await _dialogs.PromptAsync(Loc.Get("Sessions_RenameTitle"), item.Title);
        if (string.IsNullOrWhiteSpace(title))
        {
            return;
        }
        item.Conversation.Title = title.Trim();
        item.Conversation.TitleSet = true;
        item.TitleChanged();
        try
        {
            _store.Save(item.Conversation);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Error = Loc.Format("Sessions_SaveFailed", e.Message);
        }
    }

    internal async Task DeleteAsync(SessionItemViewModel item)
    {
        if (!await _dialogs.ConfirmAsync(Loc.Get("Sessions_DeleteTitle"), Loc.Format("Sessions_DeleteMessage", item.Title), Loc.Get("Sessions_DeleteButton")))
        {
            return;
        }
        if (_chats.Remove(item.Id, out ChatViewModel? chat))
        {
            chat.Changed -= Save;
            if (chat.IsBusy)
            {
                chat.StopCommand.Execute(null);
            }
        }
        try
        {
            _store.Delete(item.Id);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Error = Loc.Format("Sessions_DeleteFailed", e.Message);
            return;
        }
        Items.Remove(item);
        if (Current?.Conversation.Id == item.Id)
        {
            Current = null;
        }
        // Images still attached to an open, unsent chat are kept too.
        _store.PruneImages(Items.Select(i => i.Conversation).Concat(_chats.Values.Select(c => c.Conversation))
            .SelectMany(c => c.Messages).SelectMany(m => m.Images ?? []).Concat(_chats.Values.SelectMany(c => c.PendingImages)));
        Regroup();
        OnPropertyChanged(nameof(IsEmpty));
    }

    /// <summary>Puts the group header on the first item of Today, Yesterday and Earlier.</summary>
    private void Regroup()
    {
        DateTime today = _clock.Now.LocalDateTime.Date;
        string? last = null;
        foreach (SessionItemViewModel item in Items)
        {
            DateTime day = item.Conversation.Updated.LocalDateTime.Date;
            string group = day >= today ? Loc.Get("Sessions_Today") : day == today.AddDays(-1) ? Loc.Get("Sessions_Yesterday") : Loc.Get("Sessions_Earlier");
            item.Group = group == last ? null : group;
            last = group;
        }
        OnPropertyChanged(nameof(IsEmpty));
    }
}
