using System.Globalization;
using DirectLLM.Runtime;

namespace DirectLLM.Hosting;

/// <summary>The one-line statistics of a reply that the CLI chat, the app and the server log show, in the invariant
/// culture whatever the user's.</summary>
public static class StatsText
{
    /// <summary>"18 prompt tokens (4 cached) · 97 generated · 255.1 tok/s", then "stopped" for a reply the user
    /// stopped, "stopped: the context is full" for one that filled the context (<paramref name="contextFull"/>), or
    /// "stopped at the token limit". When the request ran beside a held conversation, its size comes after the prompt. Without <paramref name="prompt"/>: "97 tokens · 255.1 tok/s".</summary>
    public static string Line(GenerationStats s, bool stopped = false, bool prompt = true, string separator = " · ", bool contextFull = false)
    {
        var parts = new List<string>();
        if (prompt)
        {
            parts.Add(s.ReusedTokens > 0 ? $"{s.PromptTokens} prompt tokens ({s.ReusedTokens} cached)" : $"{s.PromptTokens} prompt tokens");
        }
        if (prompt && s.HeldTokens > 0)
        {
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"{s.HeldTokens} tokens held in VRAM ({s.HeldBytes >> 20} MiB)"));
        }
        parts.Add(prompt ? $"{s.GeneratedTokens} generated" : $"{s.GeneratedTokens} tokens");
        parts.Add(string.Create(CultureInfo.InvariantCulture, $"{s.DecodeTokensPerSecond:F1} tok/s"));
        if (stopped)
        {
            parts.Add("stopped");
        }
        else if (contextFull)
        {
            parts.Add("stopped: the context is full");
        }
        else if (s.FinishReason == FinishReason.Length)
        {
            parts.Add("stopped at the token limit");
        }
        return string.Join(separator, parts);
    }
}
