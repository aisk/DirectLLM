using System.Text;
using DirectLLM.Runtime;

namespace DirectLLM.Server;

internal sealed record GenerationResult(string Content, string Reasoning, string FinishReason, GenerationStats Stats);

/// <summary>Turns raw generated text into reasoning and content deltas: first the think-block split (when enabled),
/// then stop strings on the content only, so reasoning and the think tags never trigger a stop.</summary>
public sealed class OutputFilter
{
    private readonly ThinkParser? _think;
    private readonly StopStringFilter _stop;

    public OutputFilter(IEnumerable<string> stops, bool parseThinking, bool startInReasoning = false)
    {
        _think = parseThinking ? new ThinkParser(startInReasoning) : null;
        _stop = new StopStringFilter(stops);
    }

    /// <summary>True once a stop string ended the content; further input is ignored.</summary>
    public bool Stopped => _stop.Stopped;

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
            Add(output, false, _stop.Push(text));
            return output;
        }
        foreach (TextDelta d in _think.Push(text))
        {
            Route(output, d);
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
                Route(output, d);
            }
        }
        Add(output, false, _stop.Flush());
        return output;
    }

    private void Route(List<TextDelta> output, TextDelta d)
    {
        if (Stopped)
        {
            return;
        }
        if (d.IsReasoning)
        {
            Add(output, true, d.Text);
        }
        else
        {
            Add(output, false, _stop.Push(d.Text));
        }
    }

    private static void Add(List<TextDelta> output, bool reasoning, string text)
    {
        if (text.Length == 0)
        {
            return;
        }
        if (output.Count > 0 && output[^1].IsReasoning == reasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + text };
        }
        else
        {
            output.Add(new TextDelta(reasoning, text));
        }
    }
}

/// <summary>Runs one request on the worker's session: generation, then the think split and stop strings.</summary>
internal static class GenerationRunner
{
    public static async Task<GenerationResult> RunAsync(Session session, GenerationRequest req, Func<TextDelta, ValueTask> onDelta,
        CancellationToken ct)
    {
        if (!req.CachePrompt)
        {
            session.Clear();
        }
        var filter = new OutputFilter(req.Stop, req.ParseThinking, req.StartInReasoning);
        var content = new StringBuilder();
        var reasoning = new StringBuilder();

        async ValueTask Deliver(List<TextDelta> deltas)
        {
            foreach (TextDelta d in deltas)
            {
                (d.IsReasoning ? reasoning : content).Append(d.Text);
                await onDelta(d).ConfigureAwait(false);
            }
        }

        // RenderSpecial: Qwen3's <think> tags are user-defined tokens and render either way; EOG tokens never do.
        var options = new GenerationOptions { MaxTokens = req.MaxTokens, RenderSpecial = false };
        await foreach (TokenPiece piece in session.GenerateAsync(req.Prompt, req.Sampling, options, ct).ConfigureAwait(false))
        {
            await Deliver(filter.Push(piece.Text)).ConfigureAwait(false);
            if (filter.Stopped)
            {
                break;
            }
        }
        await Deliver(filter.Flush()).ConfigureAwait(false);

        GenerationStats stats = session.LastStats;
        string finish = filter.Stopped || stats.FinishReason == FinishReason.Stop ? "stop" : "length";
        return new GenerationResult(content.ToString(), reasoning.ToString(), finish, stats);
    }
}
