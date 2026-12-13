using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;

namespace DirectLLM.App.Tests;

internal sealed class ManualClock(DateTimeOffset now) : IClock
{
    public DateTimeOffset Now { get; set; } = now;

    public void Advance(TimeSpan by) => Now += by;
}

public class SessionsViewModelTests
{
    private static readonly DateTimeOffset Noon = new(2026, 12, 11, 12, 0, 0, TimeZoneInfo.Local.GetUtcOffset(new DateTime(2026, 12, 11, 12, 0, 0)));

    private static async Task<(SessionsViewModel Sessions, ConversationStore Store, FakeDialogs Dialogs, FakeEngineHost Host)> Make(
        TempDir dir, IClock? clock = null)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        await shell.UseAsync(dir.File("m.gguf"));
        var store = new ConversationStore(Path.Combine(dir.Path, "conversations"));
        var sessions = new SessionsViewModel(store, host, shell, dialogs, clock ?? new ManualClock(Noon));
        sessions.Load();
        return (sessions, store, dialogs, host);
    }

    private static async Task Say(ChatViewModel chat, string text)
    {
        chat.Input = text;
        await chat.SendCommand.ExecuteAsync(null);
    }

    [Fact]
    public async Task ANewChatIsSavedWithItsFirstMessageAndSurvivesARestart()
    {
        using var dir = new TempDir();
        var (sessions, store, _, _) = await Make(dir);
        Assert.True(sessions.IsEmpty);
        ChatViewModel chat = sessions.NewChat();
        Assert.Same(chat, sessions.NewChat()); // an empty new chat is reused
        Assert.Empty(store.LoadAll());

        await Say(chat, "你好，世界");
        SessionItemViewModel item = Assert.Single(sessions.Items);
        Assert.Equal("你好，世界", item.Title);
        Assert.Equal("Today", item.Group);
        Assert.Same(item, sessions.CurrentItem);

        var (again, _, _, _) = await Make(dir);
        Conversation saved = Assert.Single(again.Items).Conversation;
        Assert.Equal(["你好，世界", "Hello!"], saved.Messages.Select(m => m.Content));
        again.Open(again.Items[0]);
        Assert.Equal(2, again.Current!.Messages.Count);
    }

    [Fact]
    public async Task TheLatestConversationComesFirstAndGroupsAreMarked()
    {
        using var dir = new TempDir();
        var clock = new ManualClock(Noon.AddDays(-3));
        var (sessions, _, _, _) = await Make(dir, clock);
        await Say(sessions.NewChat(), "old");
        clock.Now = Noon.AddDays(-1);
        await Say(sessions.NewChat(), "yesterday");
        clock.Now = Noon;
        await Say(sessions.NewChat(), "today");
        Assert.Equal(["today", "yesterday", "old"], sessions.Items.Select(i => i.Title));
        Assert.Equal(["Today", "Yesterday", "Earlier"], sessions.Items.Select(i => i.Group));

        clock.Now = Noon.AddMinutes(5);
        sessions.Open(sessions.Items[2]);
        await Say(sessions.Current!, "more");
        Assert.Equal(["old", "today", "yesterday"], sessions.Items.Select(i => i.Title));
        Assert.Equal(["Today", null, "Yesterday"], sessions.Items.Select(i => i.Group));
    }

    [Fact]
    public async Task RenameAndDelete()
    {
        using var dir = new TempDir();
        var (sessions, store, dialogs, _) = await Make(dir);
        await Say(sessions.NewChat(), "first");
        SessionItemViewModel item = sessions.Items[0];

        dialogs.Prompt = "  My chat ";
        await item.RenameCommand.ExecuteAsync(null);
        Assert.Equal("My chat", item.Title);
        Assert.True(store.LoadAll()[0].TitleSet);
        await Say(sessions.Current!, "second"); // a typed title stays
        Assert.Equal("My chat", item.Title);

        dialogs.Confirm = false;
        await item.DeleteCommand.ExecuteAsync(null);
        Assert.Single(sessions.Items);

        dialogs.Confirm = true;
        await item.DeleteCommand.ExecuteAsync(null);
        Assert.Empty(sessions.Items);
        Assert.Empty(store.LoadAll());
        Assert.Null(sessions.Current); // back to the models screen
    }

    [Fact]
    public async Task ACorruptFileIsSkipped()
    {
        using var dir = new TempDir();
        var (sessions, store, _, _) = await Make(dir);
        await Say(sessions.NewChat(), "kept");
        Directory.CreateDirectory(store.Directory);
        File.WriteAllText(Path.Combine(store.Directory, "broken.json"), "{ not json");
        var (again, _, _, _) = await Make(dir);
        Assert.Equal("kept", Assert.Single(again.Items).Title);
        Assert.Contains("1 conversation file", again.Error);
        Assert.True(File.Exists(Path.Combine(store.Directory, "broken.json"))); // left for the user
    }

    [Fact]
    public void SaveIsAtomic()
    {
        using var dir = new TempDir();
        var store = new ConversationStore(dir.Path);
        var c = new Conversation { Title = "a", Messages = [new StoredMessage { Role = "user", Content = "x" }] };
        store.Save(c);
        c.Title = "b";
        store.Save(c);
        Assert.Equal("b", Assert.Single(store.LoadAll()).Title);
        Assert.Empty(Directory.GetFiles(dir.Path, "*.tmp"));
    }
}
