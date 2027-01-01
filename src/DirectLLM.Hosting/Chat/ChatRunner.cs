using System.Text;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>Runs one <see cref="GenerationRequest"/> on a <see cref="ITokenGenerator"/> (the model's session, or a
/// test's script): generation, then the split into reasoning, answer and tool calls, and stop strings (<see cref="OutputFilter"/>), the
/// deltas streamed to the caller and collected into a <see cref="ChatReply"/>. The server, the CLI and the app all run
/// their turns here.
///
/// A forced tool call (tool choice required or named) runs in two steps: the reply up to the end of its reasoning
/// (<see cref="ForcedCallGate"/>), then, from the same tokens plus the forced opening of a call (the cached prefix is reused), the rest.</summary>
internal static class ChatRunner
{
    /// <param name="onDelta">Each piece of reasoning, answer or tool call, as soon as the filters release it.</param>
    /// <param name="keepOnCancel">On cancellation, end the reply where it is and return it (<see cref="ChatReply.Cancelled"/>)
    /// instead of throwing: the CLI and the app keep a stopped answer.</param>
    /// <param name="onToken">Called after each generated token with whether the output is reasoning (the
    /// CLI counts reasoning tokens and times the prefill).</param>
    public static async Task<ChatReply> RunAsync(ITokenGenerator generator, GenerationRequest req, Func<TextDelta, ValueTask> onDelta,
        CancellationToken ct, bool keepOnCancel = false, Action<bool>? onToken = null)
    {
        ToolCallParser? parser = req.Tools is { } t ? ToolCallParser.For(t.Syntax, t.Schemas, t.Parallel) : null;
        ReplyFormat format = ReplyFormat.For(req.Framing);
        var filter = new OutputFilter(req.Stop, format.Reader(req.GenerationPrompt, parser));
        var content = new StringBuilder();
        var reasoning = new StringBuilder();

        async ValueTask Deliver(List<TextDelta> deltas)
        {
            foreach (TextDelta d in deltas)
            {
                if (d.ToolCall is null)
                {
                    (d.IsReasoning ? reasoning : content).Append(d.Text);
                }
                await onDelta(d).ConfigureAwait(false);
            }
        }

        BpeTokenizer tok = generator.Tokenizer;
        // The think and tool call tags are control tokens in Qwen4's vocabulary, and so are Muse Glimmer's message marks:
        // render the templates' tags, but no other control token;
        // with tools also the tags the call parser reads (Llama 3's python tag).
        IEnumerable<string> tags = req.Tools is { } toolOutput ? ChatTemplate.Tags.Concat(toolOutput.Tags) : ChatTemplate.Tags;
        var render = new HashSet<int>(tags.Select(tag => tok.Find(tag) ?? -1).Where(id => id >= 0));

        // The parser learns which text is a special token: the same characters may also be ordinary text.
        async ValueTask Read(TokenPiece piece)
        {
            string mark = render.Contains(piece.Token) ? tok.TokenText(piece.Token) : "";
            if (mark.Length == 0 || !piece.Text.EndsWith(mark, StringComparison.Ordinal))
            {
                await Deliver(filter.Push(piece.Text)).ConfigureAwait(false);
                return;
            }
            // The detokenizer may still have held a broken character before it.
            await Deliver(filter.Push(piece.Text[..^mark.Length])).ConfigureAwait(false);
            await Deliver(filter.Mark(mark)).ConfigureAwait(false);
        }

        async ValueTask Push(TokenPiece piece)
        {
            await Read(piece).ConfigureAwait(false);
            onToken?.Invoke(filter.InReasoning);
        }

        // Reads tokens the runner writes into the reply itself.
        async ValueTask Write(IEnumerable<int> tokens)
        {
            var detok = new StreamingDetokenizer(tok, renderSpecial: false, render);
            foreach (int token in tokens)
            {
                await Read(new TokenPiece(token, detok.Push(token), false)).ConfigureAwait(false);
            }
        }

        // Takes the held pieces into the reply.
        async ValueTask Take(List<TokenPiece> held, List<int> generated)
        {
            foreach (TokenPiece piece in held)
            {
                if (piece.Token >= 0)
                {
                    generated.Add(piece.Token);
                }
                await Push(piece).ConfigureAwait(false);
            }
            held.Clear();
        }

        // cache_prompt false: the first generation reads the whole prompt (the later steps of a forced call reuse it).
        var options = new GenerationOptions
        {
            MaxTokens = req.MaxTokens, RenderSpecial = false, RenderTokens = render, Grammar = req.Grammar,
            CachePrompt = req.CachePrompt,
        };

        List<int> prompt = req.Prompt;
        GenerationStats? first = null; // the steps before the last
        int used = 0;

        int Room() => req.ContextSize > 0 ? Math.Min(req.MaxTokens - used, req.ContextSize - prompt.Count) : req.MaxTokens - used;

        // What came before used the room the forced call needed: a length stop, not a call the context cannot hold.
        Task<ChatReply> OutOfRoom() =>
            Finish(filter, Deliver, content, reasoning, first ?? generator.LastStats, null, req, format, forceLength: true);

        try
        {
            if (req.Tools is { Forced: { } forced } tools)
            {
                // A forced call goes after the reasoning: without thinking that is right away.
                List<int> between = [];
                if (req.Thinking && req.Framing is { } framing)
                {
                    // Until the reasoning ends (or the model starts a call by itself, or ends).
                    var gate = new ForcedCallGate(framing, tok, prompt);
                    var generated = new List<int>();
                    var held = new List<TokenPiece>();
                    GateStep step = GateStep.Take;
                    await foreach (TokenPiece piece in generator.GenerateAsync(WithMedia(prompt, req), req.Sampling, options, ct).ConfigureAwait(false))
                    {
                        step = gate.Next(piece);
                        if (step == GateStep.Replace)
                        {
                            break; // the model answers without reasoning first: the call starts here instead
                        }
                        held.Add(piece);
                        if (step == GateStep.Hold)
                        {
                            continue;
                        }
                        await Take(held, generated).ConfigureAwait(false);
                        if (filter.Stopped)
                        {
                            step = GateStep.Take;
                            break;
                        }
                        if (step == GateStep.ForceAfter)
                        {
                            break;
                        }
                    }
                    first = generator.LastStats;
                    IReadOnlyList<int> close = [];
                    if (step is GateStep.Take or GateStep.Hold && !filter.Stopped && first.FinishReason == FinishReason.Stop)
                    {
                        step = gate.End(out close);
                    }
                    if (step is GateStep.Take or GateStep.Hold)
                    {
                        // The reply ended, hit the token limit or started a call by itself before a call could be forced.
                        await Take(held, generated).ConfigureAwait(false);
                        return await Finish(filter, Deliver, content, reasoning, first, null, req, format).ConfigureAwait(false);
                    }
                    // The model may have ended its reasoning with the token that opens what comes after it.
                    bool opened = close.Count == 0 && generated.Count > 0 && tools.AfterThink.Count > 0 && generated[^1] == tools.AfterThink[0];
                    between = step == GateStep.ForceAfter ? [.. close, .. tools.AfterThink.Skip(opened ? 1 : 0)] : [];
                    prompt = [.. prompt, .. generated, .. between];
                    used = generated.Count;
                }

                IReadOnlyList<int>? opening = forced.Opening;
                if (forced.Pick is { } pick)
                {
                    // The model picks the tool; the opening of its call is then written like a named one's.
                    if (Room() < 1)
                    {
                        return await OutOfRoom().ConfigureAwait(false);
                    }
                    var key = new StringBuilder();
                    bool picked = false;
                    GenerationOptions choose = options with
                    {
                        MaxTokens = Room(), Grammar = null, Choice = pick.Choice, CachePrompt = first is not null || req.CachePrompt,
                    };
                    await foreach (TokenPiece piece in generator.GenerateAsync(WithMedia(prompt, req), req.Sampling, choose, ct).ConfigureAwait(false))
                    {
                        used++;
                        if (piece.Token == pick.Choice.EndToken)
                        {
                            picked = true;
                            break;
                        }
                        key.Append(piece.Text);
                        onToken?.Invoke(false);
                    }
                    first = first is null ? generator.LastStats : Merge(first, generator.LastStats);
                    if (!picked || !pick.Openings.TryGetValue(key.ToString(), out opening))
                    {
                        return await OutOfRoom().ConfigureAwait(false);
                    }
                }
                prompt = [.. prompt, .. opening];
                if (first is not null)
                {
                    if (Room() < 1)
                    {
                        return await OutOfRoom().ConfigureAwait(false);
                    }
                    options = options with { MaxTokens = Room(), CachePrompt = true };
                }
                await Write([.. between, .. opening]).ConfigureAwait(false);
            }

            await foreach (TokenPiece piece in generator.GenerateAsync(WithMedia(prompt, req), req.Sampling, options, ct).ConfigureAwait(false))
            {
                await Push(piece).ConfigureAwait(false);
                if (filter.Stopped)
                {
                    break;
                }
            }
        }
        catch (OperationCanceledException) when (keepOnCancel && ct.IsCancellationRequested)
        {
            ChatReply stopped = await Finish(filter, Deliver, content, reasoning, generator.LastStats, first, req, format).ConfigureAwait(false);
            return stopped with { Cancelled = true, ContextFull = false };
        }
        return await Finish(filter, Deliver, content, reasoning, generator.LastStats, first, req, format).ConfigureAwait(false);
    }

    /// <param name="forceLength">The reply ends for want of room although the generation stopped by itself (the
    /// first step of a forced call used the room the call needed).</param>
    private static async Task<ChatReply> Finish(OutputFilter filter, Func<List<TextDelta>, ValueTask> deliver, StringBuilder content,
        StringBuilder reasoning, GenerationStats last, GenerationStats? first, GenerationRequest req, ReplyFormat format, bool forceLength = false)
    {
        await deliver(filter.Flush()).ConfigureAwait(false);
        GenerationStats stats = first is null || ReferenceEquals(first, last) ? last : Merge(first, last);
        IReadOnlyList<ParsedToolCall> calls = filter.Tools?.Calls ?? [];
        bool cut = filter.Tools?.Truncated == true;
        string finish = forceLength ? "length"
            : calls.Count > 0 && !cut ? "tool_calls"
            : filter.Stopped || stats.FinishReason == FinishReason.Stop ? "stop" : "length";
        return new ChatReply(content.ToString(), reasoning.ToString(), finish, stats)
        {
            ToolCalls = calls, StopSequence = filter.MatchedStop,
            // A length stop at the room the prompt left (not at a smaller limit of the caller's) is a full context.
            ContextFull = finish == "length" && req.LimitedByContext && req.ContextSize > 0,
            ContextSize = req.ContextSize,
            KeepsText = format.KeepsText,
        };
    }

    /// <summary>The prompt with the request's images (tokens appended after them keep their places).</summary>
    private static IReadOnlyList<int> WithMedia(List<int> prompt, GenerationRequest req) =>
        req.Media is null ? prompt : new Prompt(prompt, req.Media);

    /// <summary>The statistics of two steps of a reply: the prompt of the first, the tokens of both.</summary>
    private static GenerationStats Merge(GenerationStats a, GenerationStats b) => new()
    {
        PromptTokens = a.PromptTokens,
        ReusedTokens = a.ReusedTokens,
        PrefillSeconds = a.PrefillSeconds,
        HeldTokens = a.HeldTokens,
        HeldBytes = a.HeldBytes,
        GeneratedTokens = a.GeneratedTokens + b.GeneratedTokens,
        DecodeSeconds = a.DecodeSeconds + b.PrefillSeconds + b.DecodeSeconds,
        DecodeEvals = a.DecodeEvals + b.DecodeEvals,
        SpeculativeSteps = a.SpeculativeSteps + b.SpeculativeSteps,
        DraftedTokens = a.DraftedTokens + b.DraftedTokens,
        AcceptedDrafts = a.AcceptedDrafts + b.AcceptedDrafts,
        FinishReason = b.FinishReason,
        PrefillExperts = a.PrefillExperts,
        DecodeExperts = b.DecodeExperts,
    };
}
