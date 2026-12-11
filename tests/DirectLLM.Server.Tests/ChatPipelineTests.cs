using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests;

/// <summary>The chat pipeline that the server, the CLI and the app share (<see cref="ChatTurnBuilder"/>,
/// <see cref="ChatRunner"/>), outside the HTTP layer: the host's defaults under the turn's fields, the field names of
/// errors, a cancelled turn that keeps what came before, and the app's turns on the tiny model.</summary>
public class ChatPipelineTests
{
    private static Engine Engine => TinyModel.Qwen3;

    private static readonly ChatMessage[] Hi = [ChatMessage.User("hi")];

    [Fact]
    public void TheHostsDefaultsApplyUnderTheTurnsFields()
    {
        var defaults = new ChatDefaults { ReasoningEffort = ReasoningEffort.Off, Sampling = new SamplingOverrides { TopK = 5 } };
        GenerationRequest off = ChatTurnBuilder.Build(new ChatTurn { Messages = Hi }, Engine, defaults);
        Assert.False(off.Thinking);
        Assert.Equal(SamplingOptions.Qwen3NoThinking with { TopK = 5 }, off.Sampling);
        Assert.Equal(TinyModel.Context - off.Prompt.Count, off.MaxTokens);

        GenerationRequest on = ChatTurnBuilder.Build(
            new ChatTurn { Messages = Hi, EnableThinking = true, Knobs = new GenerationKnobs { TopK = 9, MaxTokens = 7 } }, Engine, defaults);
        Assert.True(on.Thinking);
        Assert.Equal(SamplingOptions.Qwen3Thinking with { TopK = 9 }, on.Sampling);
        Assert.Equal(7, on.MaxTokens);

        // Without defaults a turn thinks with the family's preset.
        GenerationRequest plain = ChatTurnBuilder.Build(new ChatTurn { Messages = Hi }, Engine);
        Assert.True(plain.Thinking);
        Assert.Equal(SamplingOptions.Qwen3Thinking, plain.Sampling);
    }

    [Fact]
    public void ErrorsNameTheFieldsOfTheTurnsApi()
    {
        var names = new ChatFieldNames { Effort = "reasoning.effort", MaxTokens = "max_output_tokens" };
        var e = Assert.Throws<ChatTurnException>(() => ChatTurnBuilder.Build(
            new ChatTurn { Messages = Hi, Knobs = new GenerationKnobs { MaxTokens = 0 } }, Engine, names: names));
        Assert.Equal("max_output_tokens", e.Field);
        Assert.Equal("'max_output_tokens' must be at least 1", e.Message);
        e = Assert.Throws<ChatTurnException>(() => ChatTurnBuilder.Build(
            new ChatTurn { Messages = Hi, ReasoningEffort = "medium" }, Engine, names: names));
        Assert.Equal("reasoning.effort", e.Field);
        e = Assert.Throws<ChatTurnException>(() => ChatTurnBuilder.Build(
            new ChatTurn { Messages = [ChatMessage.User(new string('x', TinyModel.Context))] }, Engine));
        Assert.Equal("context_length_exceeded", e.Code);
    }

    /// <summary>The CLI and the app keep a stopped answer: on cancellation the runner ends the reply where it is, the
    /// held-back text released; the server's runs throw instead.</summary>
    [Fact]
    public async Task ACancelledTurnKeepsWhatCameBefore()
    {
        const string Reply = "<think>\nplan\n</think>\n\nHello there";
        var generator = new ScriptedGenerator(Engine.Tokenizer)
        {
            Reply = _ => Reply,
            HoldAfter = Engine.Tokenizer.Encode("<think>\nplan\n</think>\n\nHe", parseSpecial: true).Count,
        };
        GenerationRequest req = ChatTurnBuilder.Build(new ChatTurn { Messages = Hi }, Engine);

        using (var cts = new CancellationTokenSource())
        {
            var deltas = new List<TextDelta>();
            Task<ChatReply> run = ChatRunner.RunAsync(generator, req, d =>
            {
                deltas.Add(d);
                return ValueTask.CompletedTask;
            }, cts.Token, keepOnCancel: true);
            await generator.Holding.Task.WaitAsync(TimeSpan.FromSeconds(60));
            cts.Cancel();
            ChatReply reply = await run.WaitAsync(TimeSpan.FromSeconds(60));
            Assert.True(reply.Cancelled);
            Assert.Equal("plan", reply.Reasoning);
            Assert.Equal("He", reply.Content);
            Assert.True(reply.HasAnswer);
            Assert.Equal("He", string.Concat(deltas.Where(d => !d.IsReasoning).Select(d => d.Text)));
            ChatMessage history = reply.ToMessage();
            Assert.Equal(("assistant", "He", "plan"), (history.Role, history.Content, history.ReasoningContent));
        }

        var server = new ScriptedGenerator(Engine.Tokenizer) { Reply = _ => Reply, HoldAfter = 2 };
        using (var cts = new CancellationTokenSource())
        {
            Task<ChatReply> run = ChatRunner.RunAsync(server, req, _ => ValueTask.CompletedTask, cts.Token);
            await server.Holding.Task.WaitAsync(TimeSpan.FromSeconds(60));
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => run);
        }
    }

    /// <summary>The app's chat turn runs through the same pipeline on the host's session: the pieces are the reply's
    /// deltas and <see cref="ChatEvent.Finished"/> carries the reply. Stopped at the first piece (the tiny model's
    /// weights are random).</summary>
    [Fact]
    public async Task AppTurnsRunThroughThePipeline()
    {
        await using var host = new EngineHost(new EngineHostOptions { Load = (_, _, _) => TinyModel.LoadQwen3(), Calibrate = (_, _, _) => false });
        await host.UseAsync(Engine.File.Path);
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cts.Token);
        var events = new List<ChatEvent>();
        await foreach (ChatEvent e in host.ChatAsync(new ChatTurnRequest(Hi, ReasoningEffort.Off, new SamplingOverrides { Temperature = 0 }), stop.Token))
        {
            events.Add(e);
            if (e is ChatEvent.Piece)
            {
                stop.Cancel();
            }
        }
        Assert.False(cts.IsCancellationRequested);
        ChatEvent.Finished done = Assert.IsType<ChatEvent.Finished>(events[^1]);
        ChatReply reply = Assert.IsType<ChatReply>(done.Reply);
        Assert.Equal(done.Stopped, reply.Cancelled);
        Assert.Equal(reply.Content, string.Concat(events.OfType<ChatEvent.Piece>().Where(p => !p.IsReasoning).Select(p => p.Text)));
        Assert.Equal(1, host.Loads);
    }
}
