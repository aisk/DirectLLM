using System.Text;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server;

internal sealed record GenerationResult(string Content, string Reasoning, string FinishReason, GenerationStats Stats)
{
    public IReadOnlyList<ParsedToolCall> ToolCalls { get; init; } = [];

    /// <summary>The stop string that ended the reply, if one did.</summary>
    public string? StopSequence { get; init; }
}

/// <summary>What a request's tools need from the output side: the call syntax, the schemas for typing XML values,
/// whether several calls may come, and a forced call (tool_choice required or named): the text that opens it, as text
/// and as tokens, written when the answer starts (right away without thinking, after the think block with it).</summary>
internal sealed record ToolOutput
{
    public required ToolCallSyntax Syntax { get; init; }

    /// <summary>The control tokens of a call the parser reads, which the output must render
    /// (<see cref="IChatTemplate.ToolCallTags"/>).</summary>
    public IReadOnlyList<string> Tags { get; init; } = [];
    public ToolSchemas Schemas { get; init; } = ToolSchemas.Empty;
    public bool Parallel { get; init; } = true;

    /// <summary>The forced opening of the answer (e.g. "&lt;tool_call&gt;\n&lt;function=f&gt;\n"), or null.</summary>
    public string? Forced { get; init; }
    public IReadOnlyList<int> ForcedTokens { get; init; } = [];

    /// <summary>What goes between &lt;/think&gt; and <see cref="Forced"/> when the reply thought first ("\n\n" for
    /// Qwen3 and Qwen3.5, nothing for Qwen4's compact layout), as text and tokens.</summary>
    public string AfterThink { get; init; } = "";
    public IReadOnlyList<int> AfterThinkTokens { get; init; } = [];
}

/// <summary>Turns raw generated text into reasoning, content and tool call deltas: first the think-block split (when
/// enabled), then the tool calls (when the request has tools), then stop strings on the content only, so reasoning,
/// the think tags and tool calls never trigger a stop.</summary>
public sealed class OutputFilter
{
    private readonly ThinkParser? _think;
    private readonly ToolCallParser? _tools;
    private readonly StopStringFilter _stop;

    public OutputFilter(IEnumerable<string> stops, bool parseThinking, bool startInReasoning = false, ToolCallParser? tools = null)
    {
        _tools = tools;
        _think = parseThinking ? new ThinkParser(startInReasoning, tools is null ? null : ToolCallParser.OpenTag) : null;
        _stop = new StopStringFilter(stops);
    }

    /// <summary>True once a stop string ended the content or a single tool call finished; further input is ignored.</summary>
    public bool Stopped => _stop.Stopped || _tools?.Done == true;

    /// <summary>The stop string that ended the content, if one did.</summary>
    public string? MatchedStop => _stop.MatchedStop;

    /// <summary>The tool call parser, if the request has tools.</summary>
    public ToolCallParser? Tools => _tools;

    /// <summary>Adds generated text and returns what can be emitted now.</summary>
    public List<TextDelta> Push(string text)
    {
        var output = new List<TextDelta>();
        if (Stopped || text.Length == 0)
        {
            return output;
        }
        if (_think == null)
        {
            Content(output, text, flush: false);
            return output;
        }
        foreach (TextDelta d in _think.Push(text))
        {
            Route(output, d, flush: false);
        }
        return output;
    }

    /// <summary>Releases held-back text at the end of the stream.</summary>
    public List<TextDelta> Flush()
    {
        var output = new List<TextDelta>();
        if (Stopped)
        {
            return output;
        }
        if (_think != null)
        {
            foreach (TextDelta d in _think.Flush())
            {
                Route(output, d, flush: false);
            }
        }
        Content(output, "", flush: true);
        return output;
    }

    private void Route(List<TextDelta> output, TextDelta d, bool flush)
    {
        if (Stopped)
        {
            return;
        }
        if (d.IsReasoning)
        {
            Add(output, d);
        }
        else
        {
            Content(output, d.Text, flush);
        }
    }

    /// <summary>Content text through the tool call parser (if any), then the stop strings.</summary>
    private void Content(List<TextDelta> output, string text, bool flush)
    {
        if (_tools == null)
        {
            Add(output, new TextDelta(false, _stop.Push(text)));
            if (flush)
            {
                Add(output, new TextDelta(false, _stop.Flush()));
            }
            return;
        }
        var parsed = _tools.Push(text);
        if (flush)
        {
            parsed.AddRange(_tools.Flush());
        }
        foreach (TextDelta d in parsed)
        {
            if (_stop.Stopped)
            {
                return;
            }
            Add(output, d.ToolCall is null ? new TextDelta(false, _stop.Push(d.Text)) : d);
        }
        if (flush)
        {
            Add(output, new TextDelta(false, _stop.Flush()));
        }
    }

    private static void Add(List<TextDelta> output, TextDelta d)
    {
        if (d.ToolCall is null && d.Text.Length == 0)
        {
            return;
        }
        if (d.ToolCall is null && output.Count > 0 && output[^1].ToolCall is null && output[^1].IsReasoning == d.IsReasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + d.Text };
        }
        else
        {
            output.Add(d);
        }
    }
}

/// <summary>Runs one request on the worker's session (its <see cref="ITokenGenerator"/>): generation, then the think split, tool calls and stop strings.
/// A forced tool call (tool_choice required or named) runs in two steps: the reply up to the end of its think block,
/// then, from the same tokens plus the forced opening of a call (the cached prefix is reused), the rest.</summary>
internal static class GenerationRunner
{
    public static async Task<GenerationResult> RunAsync(ITokenGenerator generator, GenerationRequest req, Func<TextDelta, ValueTask> onDelta,
        CancellationToken ct)
    {
        if (!req.CachePrompt)
        {
            generator.Clear();
        }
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

        BpeTokenizer tok = generator.Tokenizer;
        int thinkOpen = tok.Find(req.ThinkOpen) ?? -1, thinkClose = tok.Find(req.ThinkClose) ?? -1, callOpen = tok.Find(ToolCallParser.OpenTag) ?? -1;
        // The think and tool call tags are control tokens in Qwen4's vocabulary: render them, but no other control token;
        // with tools also the tags the call parser reads (Llama 3's python tag).
        IEnumerable<string> tags = req.Tools is { } toolOutput ? ChatTemplate.Tags.Concat(toolOutput.Tags) : ChatTemplate.Tags;
        var render = new HashSet<int>(tags.Select(tag => tok.Find(tag) ?? -1).Where(id => id >= 0));
        var options = new GenerationOptions { MaxTokens = req.MaxTokens, RenderSpecial = false, RenderTokens = render, Grammar = req.Grammar };

        List<int> prompt = req.Prompt;
        string? forced = req.Tools?.Forced;
        // A forced call goes after the think block: without thinking that is right away.
        bool thinking = req.Thinking;
        if (forced != null && !thinking)
        {
            prompt = [.. prompt, .. req.Tools!.ForcedTokens];
            await Deliver(filter.Push(forced)).ConfigureAwait(false);
            forced = null;
        }

        GenerationStats? first = null;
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
                    await Deliver(filter.Push(piece.Text)).ConfigureAwait(false);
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
                await Deliver(filter.Push(piece.Text)).ConfigureAwait(false);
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
                return await Finish(filter, Deliver, content, reasoning, first, null).ConfigureAwait(false);
            }
            ToolOutput tools = req.Tools!;
            prompt = [.. prompt, .. generated, .. afterThink ? tools.AfterThinkTokens : [], .. tools.ForcedTokens];
            await Deliver(filter.Push((afterThink ? tools.AfterThink : "") + tools.Forced)).ConfigureAwait(false);
            options = options with { MaxTokens = Math.Max(1, req.MaxTokens - generated.Count) };
        }

        await foreach (TokenPiece piece in generator.GenerateAsync(WithMedia(prompt, req), req.Sampling, options, ct).ConfigureAwait(false))
        {
            await Deliver(filter.Push(piece.Text)).ConfigureAwait(false);
            if (filter.Stopped)
            {
                break;
            }
        }
        return await Finish(filter, Deliver, content, reasoning, generator.LastStats, first).ConfigureAwait(false);
    }

    private static async Task<GenerationResult> Finish(OutputFilter filter, Func<List<TextDelta>, ValueTask> deliver, StringBuilder content,
        StringBuilder reasoning, GenerationStats last, GenerationStats? first)
    {
        await deliver(filter.Flush()).ConfigureAwait(false);
        GenerationStats stats = first is null ? last : Merge(first, last);
        IReadOnlyList<ParsedToolCall> calls = filter.Tools?.Calls ?? [];
        bool cut = filter.Tools?.Truncated == true;
        string finish = calls.Count > 0 && !cut ? "tool_calls"
            : filter.Stopped || stats.FinishReason == FinishReason.Stop ? "stop" : "length";
        return new GenerationResult(content.ToString(), reasoning.ToString(), finish, stats) { ToolCalls = calls, StopSequence = filter.MatchedStop };
    }

    /// <summary>The prompt with the request's images (tokens appended after them keep their places).</summary>
    private static IReadOnlyList<int> WithMedia(List<int> prompt, GenerationRequest req) =>
        req.Media is null ? prompt : new Model.Prompt(prompt, req.Media);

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
