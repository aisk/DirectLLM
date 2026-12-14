using System.Text;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>Runs one <see cref="GenerationRequest"/> on a <see cref="ITokenGenerator"/> (the model's session, or a
/// test's script): generation, then the think split, tool calls and stop strings (<see cref="OutputFilter"/>), the
/// deltas streamed to the caller and collected into a <see cref="ChatReply"/>. The server, the CLI and the app all run
/// their turns here.
///
/// A forced tool call (tool choice required or named) runs in two steps: the reply up to the end of its think block,
/// then, from the same tokens plus the forced opening of a call (the cached prefix is reused), the rest.</summary>
internal static class ChatRunner
{
    /// <param name="onDelta">Each piece of reasoning, answer or tool call, as soon as the filters release it.</param>
    /// <param name="keepOnCancel">On cancellation, end the reply where it is and return it (<see cref="ChatReply.Cancelled"/>)
    /// instead of throwing: the CLI and the app keep a stopped answer.</param>
    /// <param name="onToken">Called after each generated token with whether the output is in its think block (the
    /// CLI counts reasoning tokens and times the prefill).</param>
    public static async Task<ChatReply> RunAsync(ITokenGenerator generator, GenerationRequest req, Func<TextDelta, ValueTask> onDelta,
        CancellationToken ct, bool keepOnCancel = false, Action<bool>? onToken = null)
    {
        ToolCallParser? parser = req.Tools is { } t ? new ToolCallParser(t.Syntax, t.Schemas, t.Parallel) : null;
        var filter = new OutputFilter(req.Stop, req.ParseThinking, req.StartInReasoning, parser);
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

        async ValueTask Push(TokenPiece piece)
        {
            await Deliver(filter.Push(piece.Text)).ConfigureAwait(false);
            onToken?.Invoke(filter.InReasoning);
        }

        BpeTokenizer tok = generator.Tokenizer;
        int thinkOpen = tok.Find(req.ThinkOpen) ?? -1, thinkClose = tok.Find(req.ThinkClose) ?? -1, callOpen = tok.Find(ToolCallParser.OpenTag) ?? -1;
        // The think and tool call tags are control tokens in Qwen4's vocabulary: render them, but no other control token;
        // with tools also the tags the call parser reads (Llama 3's python tag).
        IEnumerable<string> tags = req.Tools is { } toolOutput ? ChatTemplate.Tags.Concat(toolOutput.Tags) : ChatTemplate.Tags;
        var render = new HashSet<int>(tags.Select(tag => tok.Find(tag) ?? -1).Where(id => id >= 0));
        // cache_prompt false: the first generation reads the whole prompt (the second step of a forced call reuses it).
        var options = new GenerationOptions
        {
            MaxTokens = req.MaxTokens, RenderSpecial = false, RenderTokens = render, Grammar = req.Grammar,
            CachePrompt = req.CachePrompt,
        };

        List<int> prompt = req.Prompt;
        string? forced = req.Tools?.Forced;
        // A forced call goes after the think block: without thinking that is right away.
        if (forced != null && !req.Thinking)
        {
            prompt = [.. prompt, .. req.Tools!.ForcedTokens];
            await Deliver(filter.Push(forced)).ConfigureAwait(false);
            forced = null;
        }

        GenerationStats? first = null;
        try
        {
            if (forced != null)
            {
                // Step 1: until the think block closes (or the model starts a call by itself, or ends).
                var generated = new List<int>();
                bool inject = false, afterThink = false, calling = false;
                await foreach (TokenPiece piece in generator.GenerateAsync(WithMedia(prompt, req), req.Sampling, options, ct).ConfigureAwait(false))
                {
                    if (calling)
                    {
                        // The model started a call by itself: the reply goes on as usual.
                        await Push(piece).ConfigureAwait(false);
                        if (filter.Stopped)
                        {
                            break;
                        }
                        continue;
                    }
                    if (piece.Token >= 0 && generated.Count == 0 && !req.StartInReasoning && piece.Token != thinkOpen)
                    {
                        // Qwen3 thinks only if it opens the block: it did not, so the call starts here instead.
                        inject = true;
                        break;
                    }
                    if (piece.Token >= 0)
                    {
                        generated.Add(piece.Token);
                    }
                    await Push(piece).ConfigureAwait(false);
                    if (filter.Stopped)
                    {
                        break;
                    }
                    calling = piece.Token == callOpen;
                    if (piece.Token == thinkClose)
                    {
                        inject = afterThink = true;
                        break;
                    }
                }
                first = generator.LastStats;
                if (!inject)
                {
                    // The reply ended, hit the token limit or started a call by itself before a call could be forced.
                    return await Finish(filter, Deliver, content, reasoning, first, null, req).ConfigureAwait(false);
                }
                ToolOutput tools = req.Tools!;
                prompt = [.. prompt, .. generated, .. afterThink ? tools.AfterThinkTokens : [], .. tools.ForcedTokens];
                int left = req.MaxTokens - generated.Count;
                if (req.ContextSize > 0)
                {
                    left = Math.Min(left, req.ContextSize - prompt.Count);
                }
                if (left < 1)
                {
                    // The thinking used the room the forced call needed: a length stop, not a call the context cannot hold.
                    return await Finish(filter, Deliver, content, reasoning, first, null, req, forceLength: true).ConfigureAwait(false);
                }
                await Deliver(filter.Push((afterThink ? tools.AfterThink : "") + tools.Forced)).ConfigureAwait(false);
                options = options with { MaxTokens = left, CachePrompt = true };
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
            ChatReply stopped = await Finish(filter, Deliver, content, reasoning, generator.LastStats, first, req).ConfigureAwait(false);
            return stopped with { Cancelled = true, ContextFull = false };
        }
        return await Finish(filter, Deliver, content, reasoning, generator.LastStats, first, req).ConfigureAwait(false);
    }

    /// <param name="forceLength">The reply ends for want of room although the generation stopped by itself (the
    /// first step of a forced call used the room the call needed).</param>
    private static async Task<ChatReply> Finish(OutputFilter filter, Func<List<TextDelta>, ValueTask> deliver, StringBuilder content,
        StringBuilder reasoning, GenerationStats last, GenerationStats? first, GenerationRequest req, bool forceLength = false)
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
        };
    }

    /// <summary>The prompt with the request's images (tokens appended after them keep their places).</summary>
    private static IReadOnlyList<int> WithMedia(List<int> prompt, GenerationRequest req) =>
        req.Media is null ? prompt : new Prompt(prompt, req.Media);

    /// <summary>The statistics of a two-step reply: the prompt of the first step, the tokens of both.</summary>
    private static GenerationStats Merge(GenerationStats a, GenerationStats b) => new()
    {
        PromptTokens = a.PromptTokens,
        ReusedTokens = a.ReusedTokens,
        PrefillSeconds = a.PrefillSeconds,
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
