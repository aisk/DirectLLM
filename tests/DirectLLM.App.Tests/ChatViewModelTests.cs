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

    /// <summary>A reply that filled the context: a notice under it (kept with the conversation), "stopped: the
    /// context is full" in its statistics, and the request log's row marked.</summary>
    [Fact]
    public async Task AReplyThatFillsTheContextShowsANotice()
    {
        using var dir = new TempDir();
        var (chat, host, shell) = await Make(dir);
        host.Script = [("A long", false), (" answer", false)];
        host.FinalReply = new Hosting.Chat.ChatReply("A long answer", "", "length", new GenerationStats { FinishReason = FinishReason.Length })
        {
            ContextFull = true, ContextSize = 4096,
        };
        chat.Input = "Tell me everything.";
        await chat.SendCommand.ExecuteAsync(null);

        MessageViewModel answer = chat.Messages[1];
        Assert.Equal("The reply stopped: the context is full (4096 tokens). Start a new conversation, or load the model with a larger context.", answer.Notice);
        Assert.True(answer.HasNotice);
        Assert.False(answer.HasError);
        Assert.EndsWith("stopped: the context is full", answer.Stats);
        Assert.Equal(answer.Notice, chat.Conversation.Messages[1].Notice);
        RequestRow row = shell.Requests.Rows.First(r => r.Endpoint == "chat");
        Assert.True(row.ContextFull);
        Assert.False(row.Failed);
        Assert.Equal("length (the context is full: 4096 tokens)", row.End);
    }

    /// <summary>A turn that fails part-way (the KV cache could not grow): the text so far stays, the error shows
    /// under it, and the log's row is a failure.</summary>
    [Fact]
    public async Task ATurnThatFailsPartWayKeepsItsTextAndShowsTheError()
    {
        using var dir = new TempDir();
        var (chat, host, shell) = await Make(dir);
        host.Script = [("Half", false), (" an answer", false)];
        host.FailTurn = new ContextOverflowException("The reply stopped after 2 tokens, with the conversation at 40 of 4096 tokens: The KV cache cannot grow.");
        chat.Input = "Hi";
        await chat.SendCommand.ExecuteAsync(null);

        MessageViewModel answer = chat.Messages[1];
        Assert.Equal("Half an answer", answer.Text);
        Assert.StartsWith("The reply stopped after 2 tokens", answer.Error);
        Assert.Null(answer.Notice);
        RequestRow row = shell.Requests.Rows.First(r => r.Endpoint == "chat");
        Assert.True(row.Failed);
        Assert.StartsWith("The reply stopped after 2 tokens", row.ErrorMessage);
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

    /// <summary>An answer that used a tool shows the call as a line, stores the call and its result, comes back the
    /// same from the file, and sends them back to the model before the answer in the next turn.</summary>
    [Fact]
    public async Task ToolTurnsAreShownStoredAndSentBack()
    {
        using var dir = new TempDir();
        var (chat, host, shell) = await Make(dir);
        const string Args = "{\"expression\": \"6*7\"}";
        Tokenizer.ChatMessage[] turns =
        [
            new("assistant", "Let me compute.", "Use the tool.") { ToolCalls = [new Tokenizer.ToolCall("calculate", Args, "c1")] },
            Tokenizer.ChatMessage.Tool("42", "c1"),
        ];
        host.ToolStep = ([("Use the tool.", true), ("Let me compute.", false)], new Hosting.Chat.Tools.ToolRun("c1", "calculate", Args, "Used calculate: 6*7"), turns);
        host.Script = [("It is 42.", false)];
        host.FinalReply = new Hosting.Chat.ChatReply("It is 42.", "", "stop", new GenerationStats());
        chat.Input = "6 times 7?";
        await chat.SendCommand.ExecuteAsync(null);

        Assert.NotNull(host.Turns[0].Tools);
        Assert.Contains(host.Turns[0].Tools!, t => t.Name == "fetch_url");
        MessageViewModel answer = chat.Messages[^1];
        Assert.Equal("Let me compute.\n\nIt is 42.", answer.Text);
        Assert.Equal("Use the tool.", answer.Reasoning);
        ToolLineViewModel line = Assert.Single(answer.Tools);
        Assert.Equal("Used calculate: 6*7", line.Header);
        Assert.Contains("result of calculate", line.Detail);

        StoredMessage stored = chat.Conversation.Messages[^1];
        Assert.Equal("It is 42.", stored.Content);
        Assert.Null(stored.Reasoning);
        Assert.Equal(2, stored.ToolTurns!.Count);

        // Through the file and back.
        string json = System.Text.Json.JsonSerializer.Serialize(chat.Conversation);
        Conversation reloaded = System.Text.Json.JsonSerializer.Deserialize<Conversation>(json)!;
        var again = new ChatViewModel(reloaded, host, shell);
        MessageViewModel shown = again.Messages[^1];
        Assert.Equal("Let me compute.\n\nIt is 42.", shown.Text);
        Assert.Equal("Used calculate: 6*7", Assert.Single(shown.Tools).Header);
        Assert.Contains("Result:\n42", shown.Tools[0].Detail);

        host.ToolStep = null;
        again.Input = "Thanks";
        await again.SendCommand.ExecuteAsync(null);
        IReadOnlyList<Tokenizer.ChatMessage> history = host.Turns[^1].Messages;
        Assert.Equal(["user", "assistant", "tool", "assistant", "user"], history.Select(m => m.Role));
        Assert.Equal(("calculate", Args, "c1"), (history[1].ToolCalls[0].Name, history[1].ToolCalls[0].Arguments, history[1].ToolCalls[0].Id));
        Assert.Equal(("42", "c1"), (history[2].Content, history[2].ToolCallId));
        Assert.Equal("It is 42.", history[3].Content);

        // The settings switch tools off, or only the web fetch.
        shell.Settings.WebFetchEnabled = false;
        again.Input = "More";
        await again.SendCommand.ExecuteAsync(null);
        Assert.DoesNotContain(host.Turns[^1].Tools!, t => t.Name == "fetch_url");
        shell.Settings.ToolsEnabled = false;
        again.Input = "Done";
        await again.SendCommand.ExecuteAsync(null);
        Assert.Null(host.Turns[^1].Tools);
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
