using System.Text;
using DirectLLM.Runtime;

namespace DirectLLM.Server;

internal sealed record GenerationResult(string Content, string Reasoning, string FinishReason, GenerationStats Stats);

/// <summary>Runs one request on the worker's session: generation, stop strings, then the think-tag split.</summary>
internal static class GenerationRunner
{
    public static async Task<GenerationResult> RunAsync(Session session, GenerationRequest req, Func<TextDelta, ValueTask> onDelta,
        CancellationToken ct)
    {
        if (!req.CachePrompt)
        {
            session.Clear();
        }
        var stop = new StopStringFilter(req.Stop);
        ThinkParser? think = req.ParseThinking ? new ThinkParser(req.StartInReasoning) : null;
        var content = new StringBuilder();
        var reasoning = new StringBuilder();

        async ValueTask Emit(string text)
        {
            if (text.Length == 0)
            {
                return;
            }
            IEnumerable<TextDelta> deltas = think != null ? think.Push(text) : [new TextDelta(false, text)];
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
            await Emit(stop.Push(piece.Text)).ConfigureAwait(false);
            if (stop.Stopped)
            {
                break;
            }
        }
        await Emit(stop.Flush()).ConfigureAwait(false);
        if (think != null)
        {
            foreach (TextDelta d in think.Flush())
            {
                (d.IsReasoning ? reasoning : content).Append(d.Text);
                await onDelta(d).ConfigureAwait(false);
            }
        }

        GenerationStats stats = session.LastStats;
        string finish = stop.Stopped || stats.FinishReason == FinishReason.Stop ? "stop" : "length";
        return new GenerationResult(content.ToString(), reasoning.ToString(), finish, stats);
    }
}
