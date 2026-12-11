using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.App.Tests;

public class ChatViewModelTests
{
    private static async Task<(ChatViewModel Chat, FakeEngineHost Host, ShellViewModel Shell)> Make(TempDir dir, bool model = true)
    {
        var host = new FakeEngineHost();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, new FakeDialogs(),
            new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        if (model)
        {
            await shell.UseAsync(dir.File("Qwen3-0.6B-Q8_0.gguf"));
        }
        return (new ChatViewModel(new Conversation(), host, shell), host, shell);
    }

    [Fact]
    public async Task SendLoadsThenStreamsTheAnswer()
    {
        using var dir = new TempDir();
        var (chat, host, shell) = await Make(dir);
        int saves = 0;
        chat.Changed += _ => saves++;
        host.Script = [("Let me think.", true), ("\n\n", false), ("Hello", false), (" there!", false)];
        chat.Input = "  Hi\nsecond line ";
        await chat.SendCommand.ExecuteAsync(null);

        Assert.Equal(1, host.Loads); // the first message loads the model
        Assert.Equal("Hi\nsecond line", host.Turns.Single().Messages.Single().Content);
        Assert.Equal(2, chat.Messages.Count);
        MessageViewModel answer = chat.Messages[1];
        Assert.Equal("Hello there!", answer.Text); // the blank lines after the thinking are dropped
        Assert.Equal("Let me think.", answer.Reasoning);
        Assert.False(answer.IsThinking);
        Assert.StartsWith("Thought for", answer.ReasoningHeader);
        Assert.Equal("4 tokens  ·  42.5 tok/s", answer.Stats);
        Assert.False(answer.IsStreaming);
        Assert.Null(answer.Progress);
        Assert.False(chat.IsBusy);
        Assert.Equal("", chat.Input);

        Assert.Equal("Hi", chat.Conversation.Title);
        Assert.Equal(["user", "assistant"], chat.Conversation.Messages.Select(m => m.Role));
        Assert.Equal("Hello there!", chat.Conversation.Messages[1].Content);
        Assert.Equal("Qwen3-0.6B-Q8_0", chat.Conversation.Messages[1].Model);
        Assert.True(saves >= 2);
        Assert.Equal(42.5, shell.Settings.MeasuredSpeed.Values.Single(), 1);
    }

    [Fact]
    public async Task NoModelNoSend()
    {
        using var dir = new TempDir();
        var (chat, _, _) = await Make(dir, model: false);
        chat.Input = "Hi";
        Assert.False(chat.SendCommand.CanExecute(null));
        Assert.Equal("Choose a model to start", chat.Placeholder);
    }

    [Fact]
    public async Task StopKeepsWhatWasWritten()
    {
        using var dir = new TempDir();
        var (chat, host, _) = await Make(dir);
        host.HoldAfter = 2;
        host.Script = [("One", false), (" two", false), (" three", false), (" four", false)];
        chat.Input = "Count";
        Task send = chat.SendCommand.ExecuteAsync(null);
        await host.Holding.Task.WaitAsync(TimeSpan.FromSeconds(30)); // a guard against a hang only
        Assert.True(chat.IsBusy);
        Assert.True(chat.StopCommand.CanExecute(null));
        chat.StopCommand.Execute(null);
        await send;
        MessageViewModel answer = chat.Messages[1];
        Assert.False(chat.IsBusy);
        Assert.EndsWith("stopped", answer.Stats);
        Assert.StartsWith("One", answer.Text);
        Assert.DoesNotContain("four", answer.Text);
    }

    [Fact]
    public async Task AFailureIsShownAndTheNextTurnSkipsAnEmptyAnswer()
    {
        using var dir = new TempDir();
        var (chat, host, _) = await Make(dir);
        host.FailLoad = "out of memory";
        chat.Input = "Hi";
        await chat.SendCommand.ExecuteAsync(null);
        MessageViewModel answer = chat.Messages[1];
        Assert.True(answer.HasError);
        Assert.Contains("out of memory", answer.Error);
        Assert.Equal("out of memory", chat.Conversation.Messages[1].Error);

        host.FailLoad = null;
        chat.Input = "Again";
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Equal(["Hi", "Again"], host.Turns[^1].Messages.Select(m => m.Content));
    }

    [Fact]
    public async Task RegenerateReplacesTheLastAnswer()
    {
        using var dir = new TempDir();
        var (chat, host, _) = await Make(dir);
        chat.Input = "Hi";
        await chat.SendCommand.ExecuteAsync(null);
        host.Script = [("Another", false)];
        Assert.True(chat.RegenerateCommand.CanExecute(null));
        await chat.RegenerateCommand.ExecuteAsync(null);
        Assert.Equal(2, chat.Messages.Count);
        Assert.Equal("Another", chat.Messages[1].Text);
        Assert.Equal(2, chat.Conversation.Messages.Count);
        Assert.Equal(["Hi"], host.Turns[^1].Messages.Select(m => m.Content));
    }

    /// <summary>Earlier answers go back to the model with their reasoning, as the server's and the CLI's history do; the
    /// template keeps or drops it.</summary>
    [Fact]
    public async Task TheHistoryKeepsTheReasoningOfEarlierAnswers()
    {
        using var dir = new TempDir();
        var (chat, host, _) = await Make(dir);
        host.Script = [("Add them.", true), ("4", false)];
        chat.Input = "2 + 2?";
        await chat.SendCommand.ExecuteAsync(null);
        chat.Input = "And 3 + 3?";
        await chat.SendCommand.ExecuteAsync(null);
        Tokenizer.ChatMessage previous = host.Turns[^1].Messages[1];
        Assert.Equal(("assistant", "4", "Add them."), (previous.Role, previous.Content, previous.ReasoningContent));
        Assert.Null(host.Turns[^1].Messages[0].ReasoningContent);
    }

    [Fact]
    public async Task TheEffortIsPassedAndStored()
    {
        using var dir = new TempDir();
        var (chat, host, _) = await Make(dir);
        chat.EffortIndex = 1;
        Assert.Equal(ReasoningEffort.Off, chat.Effort.Effort);
        Assert.Equal("off", chat.Conversation.Reasoning);
        chat.Input = "Hi";
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Equal(ReasoningEffort.Off, host.Turns.Single().ReasoningEffort);
    }

    [Fact]
    public void LongTitlesAreCut()
    {
        Assert.Equal("New chat", Conversation.TitleFrom("   "));
        Assert.Equal("你好", Conversation.TitleFrom("你好\n世界"));
        string t = Conversation.TitleFrom(new string('a', 100));
        Assert.Equal(48, t.Length);
        Assert.EndsWith("…", t);
    }
}
