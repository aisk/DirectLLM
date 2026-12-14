using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat.Tools;

/// <summary>The end of a turn with tools: the last reply (the answer), and the tool turns before it (each assistant
/// message with its calls, then one <c>tool</c> message per call), which the history keeps before the answer.</summary>
public sealed record ToolLoopResult(ChatReply Reply, IReadOnlyList<ChatMessage> ToolTurns);

/// <summary>Runs one user message's turn with tools: while the model calls tools, run them, append the calls and the
/// results, and generate again. At most <see cref="MaxSteps"/> replies may call tools; the next one is generated without
/// tools, so the model answers with what it has. A call identical to an earlier one of the turn is not run again: it is
/// answered with a note and the model answers without tools. A reply cut by the token limit or by cancellation runs none
/// of its calls. Each result is cut to <see cref="ResultBudget"/> tokens.</summary>
internal static class ToolLoop
{
    /// <summary>The most replies with tool calls per user message.</summary>
    public const int MaxSteps = 5;

    /// <summary>The most tokens one result keeps.</summary>
    public const int MaxResultTokens = 4096;

    /// <summary>The tokens a result keeps in a context of <paramref name="contextSize"/>: an eighth of it, at most
    /// <see cref="MaxResultTokens"/>.</summary>
    public static int ResultBudget(int contextSize) => Math.Clamp(contextSize / 8, 64, MaxResultTokens);

    /// <summary>The note a repeated call gets instead of a result.</summary>
    public const string RepeatedNote = "Error: this exact call was already made and its result is above. Answer the user with what you have.";

    /// <summary>The loop on <paramref name="engine"/>'s chat pipeline: each step is built by <see cref="ChatTurnBuilder"/>
    /// and run by <see cref="ChatRunner"/> on <paramref name="generator"/> (keeping a cancelled reply). Tools are offered
    /// only when the engine's template can write and read calls (<see cref="ChatTools.Supports"/>).</summary>
    public static Task<ToolLoopResult> RunAsync(ITokenGenerator generator, Engine engine, ChatTurn turn, ChatDefaults defaults,
        IReadOnlyList<ChatTool> tools, Func<TextDelta, ValueTask> onDelta, Func<ToolRun, ValueTask> onTool, CancellationToken ct,
        long maxPromptBytes = long.MaxValue)
    {
        BpeTokenizer tok = engine.Tokenizer;
        int budget = ResultBudget(engine.ContextSize);
        return RunAsync(turn, ChatTools.Supports(engine.Template) ? tools : [],
            (t, c) => ChatRunner.RunAsync(generator, ChatTurnBuilder.Build(t, engine, defaults, maxPromptBytes: maxPromptBytes), onDelta, c,
                keepOnCancel: true),
            text => Clip(text, budget, s => tok.Encode(s, parseSpecial: false).Count), onTool, ct);
    }

    /// <summary>The loop over any <paramref name="step"/> (one generated reply for a turn).</summary>
    /// <param name="clip">Cuts a result to the budget.</param>
    /// <param name="onTool">Each call when it starts (<see cref="ToolRun.Result"/> null) and when it ends.</param>
    public static async Task<ToolLoopResult> RunAsync(ChatTurn turn, IReadOnlyList<ChatTool> tools,
        Func<ChatTurn, CancellationToken, Task<ChatReply>> step, Func<string, string> clip, Func<ToolRun, ValueTask> onTool,
        CancellationToken ct)
    {
        List<JsonNode> definitions = [.. tools.Select(t => t.Definition)];
        var messages = new List<ChatMessage>(turn.Messages);
        var turns = new List<ChatMessage>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        bool offer = tools.Count > 0;
        for (int steps = 0; ; steps++)
        {
            bool withTools = offer && steps < MaxSteps;
            ChatReply reply = await step(turn with { Messages = [.. messages], Tools = withTools ? definitions : [] }, ct).ConfigureAwait(false);
            if (!withTools || reply.Cancelled || reply.FinishReason != "tool_calls" || reply.ToolCalls.Count == 0)
            {
                return new ToolLoopResult(reply, turns);
            }
            var added = new List<ChatMessage> { reply.ToMessage() };
            foreach (ParsedToolCall call in reply.ToolCalls)
            {
                ChatTool? tool = tools.FirstOrDefault(t => t.Name == call.Name);
                var run = new ToolRun(call.Id, call.Name, call.Arguments, ChatTool.Line(tool, call.Name, call.Arguments));
                await onTool(run).ConfigureAwait(false);
                string result;
                if (!seen.Add(call.Name + "\n" + Normalize(call.Arguments)))
                {
                    result = RepeatedNote;
                    offer = false;
                }
                else
                {
                    try
                    {
                        result = clip(await Execute(tool, call, ct).ConfigureAwait(false));
                    }
                    catch (OperationCanceledException) when (ct.IsCancellationRequested)
                    {
                        // Stopped while a tool ran: the calls of this reply are dropped with it.
                        return new ToolLoopResult(reply with { Cancelled = true, FinishReason = "stop", ToolCalls = [] }, turns);
                    }
                }
                await onTool(run with { Result = result }).ConfigureAwait(false);
                added.Add(ChatMessage.Tool(result, call.Id));
            }
            messages.AddRange(added);
            turns.AddRange(added);
        }
    }

    /// <summary>Runs a call; a failure (an unknown tool, bad arguments, a refused or failed fetch) is the result
    /// "Error: ...", which the model reads.</summary>
    private static async Task<string> Execute(ChatTool? tool, ParsedToolCall call, CancellationToken ct)
    {
        if (tool is null)
        {
            return $"Error: there is no tool named '{call.Name}'";
        }
        try
        {
            string result = await tool.Run(ChatTool.Arguments(call.Arguments), ct).ConfigureAwait(false);
            return result.Length > 0 ? result : "(empty)";
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception e)
        {
            return "Error: " + e.Message;
        }
    }

    /// <summary>Arguments compared as JSON (spacing and key order as written aside), else as text.</summary>
    private static string Normalize(string arguments)
    {
        try
        {
            return JsonNode.Parse(arguments)?.ToJsonString() ?? "";
        }
        catch (JsonException)
        {
            return arguments.Trim();
        }
    }

    /// <summary>Cuts <paramref name="text"/> to at most <paramref name="budget"/> tokens as <paramref name="count"/>
    /// measures them, at a line break where there is one near the end, and says so in a last line
    /// ("[cut: 11,800 of 48,210 characters shown]"). Text within the budget comes back as it is.</summary>
    public static string Clip(string text, int budget, Func<string, int> count)
    {
        // A token is rarely longer than 16 characters, so a longer text is searched only in its first 16 per token.
        int hi = (int)Math.Min(text.Length, 16L * budget);
        if (hi == text.Length && count(text) <= budget)
        {
            return text;
        }
        // Room for the last line.
        static string Marker(int shown, int total) => string.Create(CultureInfo.InvariantCulture, $"\n[cut: {shown:N0} of {total:N0} characters shown]");
        int room = Math.Max(1, budget - count(Marker(text.Length, text.Length)));
        int lo = 0;
        while (lo < hi)
        {
            int mid = lo + (hi - lo + 1) / 2;
            if (count(text[..mid]) <= room)
            {
                lo = mid;
            }
            else
            {
                hi = mid - 1;
            }
        }
        int cut = lo;
        int line = text.LastIndexOf('\n', Math.Max(0, cut - 1), cut);
        if (line > cut * 3 / 4)
        {
            cut = line;
        }
        if (cut > 0 && char.IsHighSurrogate(text[cut - 1]))
        {
            cut--;
        }
        return text[..cut].TrimEnd() + Marker(cut, text.Length);
    }
}
