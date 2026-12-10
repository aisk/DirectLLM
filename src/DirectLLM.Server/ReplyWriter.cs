using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using Microsoft.AspNetCore.Http;

namespace DirectLLM.Server;

/// <summary>How one API (OpenAI chat or text completions, Responses, Anthropic Messages) writes a generation: the
/// whole reply as one JSON body, or a stream of SSE events (opened, one or more per delta, closed). One writer per
/// request; the server runs the generation and the queueing the same way for all of them.</summary>
internal abstract class ReplyWriter
{
    private static readonly JsonSerializerOptions Json = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    protected ReplyWriter(HttpContext ctx, string model)
    {
        Context = ctx;
        Model = model;
    }

    protected HttpContext Context { get; }
    protected string Model { get; }

    /// <summary>Called once the generation starts (streaming: before the first delta).</summary>
    public virtual Task BeginAsync(CancellationToken ct) => Task.CompletedTask;

    /// <summary>One piece of the reply (streaming only).</summary>
    public virtual ValueTask DeltaAsync(TextDelta d, CancellationToken ct) => ValueTask.CompletedTask;

    /// <summary>The end of a streamed reply.</summary>
    public virtual Task EndAsync(GenerationResult result, CancellationToken ct) => Task.CompletedTask;

    /// <summary>The body of a reply that was not streamed.</summary>
    public abstract JsonNode Response(GenerationResult result);

    /// <summary>The SSE event for an error after the stream started.</summary>
    public virtual Task StreamErrorAsync(ApiException error) => WriteData(error.ToJson(), CancellationToken.None);

    /// <summary>Writes <c>data: json</c>, preceded by <c>event: name</c> when given.</summary>
    protected async Task WriteData(JsonNode payload, CancellationToken ct, string? eventName = null)
    {
        string text = (eventName is null ? "" : "event: " + eventName + "\n") + "data: " + payload.ToJsonString(Json) + "\n\n";
        await Context.Response.WriteAsync(text, ct);
        await Context.Response.Body.FlushAsync(ct);
    }

    protected static JsonObject OpenAiUsage(GenerationStats s) => new()
    {
        ["prompt_tokens"] = s.PromptTokens,
        ["completion_tokens"] = s.GeneratedTokens,
        ["total_tokens"] = s.PromptTokens + s.GeneratedTokens,
        ["prompt_tokens_details"] = new JsonObject { ["cached_tokens"] = s.ReusedTokens },
    };

    /// <summary>llama.cpp's timings object.</summary>
    public static JsonObject Timings(GenerationStats s) => new()
    {
        ["cache_n"] = s.ReusedTokens,
        ["prompt_n"] = s.PromptTokens - s.ReusedTokens,
        ["prompt_ms"] = Math.Round(s.PrefillSeconds * 1000, 3),
        ["prompt_per_second"] = Math.Round(s.PrefillTokensPerSecond, 3),
        ["predicted_n"] = s.GeneratedTokens,
        ["predicted_ms"] = Math.Round(s.DecodeSeconds * 1000, 3),
        ["predicted_per_second"] = Math.Round(s.DecodeTokensPerSecond, 3),
    };
}

/// <summary>OpenAI <c>/v1/chat/completions</c> and <c>/v1/completions</c>: <c>chat.completion(.chunk)</c> and
/// <c>text_completion</c> objects, streams ended by <c>data: [DONE]</c>.</summary>
internal sealed class OpenAiCompletionWriter(HttpContext ctx, string model, bool chat, bool includeUsage) : ReplyWriter(ctx, model)
{
    private readonly string _id = (chat ? "chatcmpl-" : "cmpl-") + Ids.Random();
    private readonly long _created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

    private JsonObject Chunk(JsonObject? delta, string? text, string? finish)
    {
        JsonObject choice = chat
            ? new JsonObject { ["index"] = 0, ["delta"] = delta ?? new JsonObject(), ["logprobs"] = null, ["finish_reason"] = finish }
            : new JsonObject { ["index"] = 0, ["text"] = text ?? "", ["logprobs"] = null, ["finish_reason"] = finish };
        var chunk = new JsonObject
        {
            ["id"] = _id,
            ["object"] = chat ? "chat.completion.chunk" : "text_completion",
            ["created"] = _created,
            ["model"] = Model,
            ["choices"] = new JsonArray(choice),
        };
        if (includeUsage)
        {
            chunk["usage"] = null;
        }
        return chunk;
    }

    public override Task BeginAsync(CancellationToken ct) =>
        chat ? WriteData(Chunk(new JsonObject { ["role"] = "assistant", ["content"] = "" }, null, null), ct) : Task.CompletedTask;

    public override async ValueTask DeltaAsync(TextDelta d, CancellationToken ct) =>
        await WriteData(chat ? Chunk(ChatDelta(d), null, null) : Chunk(null, d.Text, null), ct);

    public override async Task EndAsync(GenerationResult result, CancellationToken ct)
    {
        JsonObject final = Chunk(null, null, result.FinishReason);
        final["timings"] = Timings(result.Stats);
        await WriteData(final, ct);
        if (includeUsage)
        {
            var usage = new JsonObject
            {
                ["id"] = _id,
                ["object"] = chat ? "chat.completion.chunk" : "text_completion",
                ["created"] = _created,
                ["model"] = Model,
                ["choices"] = new JsonArray(),
                ["usage"] = OpenAiUsage(result.Stats),
            };
            await WriteData(usage, ct);
        }
        await Context.Response.WriteAsync("data: [DONE]\n\n", ct);
        await Context.Response.Body.FlushAsync(ct);
    }

    public override JsonNode Response(GenerationResult result)
    {
        JsonObject choice = chat
            ? new JsonObject
            {
                ["index"] = 0,
                ["message"] = Message(result),
                ["logprobs"] = null,
                ["finish_reason"] = result.FinishReason,
            }
            : new JsonObject
            {
                ["index"] = 0,
                ["text"] = result.Content,
                ["logprobs"] = null,
                ["finish_reason"] = result.FinishReason,
            };
        return new JsonObject
        {
            ["id"] = _id,
            ["object"] = chat ? "chat.completion" : "text_completion",
            ["created"] = _created,
            ["model"] = Model,
            ["choices"] = new JsonArray(choice),
            ["usage"] = OpenAiUsage(result.Stats),
            ["timings"] = Timings(result.Stats),
        };
    }

    private static JsonObject Message(GenerationResult r)
    {
        // With tool calls and no text the content is null, as OpenAI returns it.
        var m = new JsonObject { ["role"] = "assistant", ["content"] = r.Content.Length == 0 && r.ToolCalls.Count > 0 ? null : r.Content };
        if (r.Reasoning.Length > 0)
        {
            m["reasoning_content"] = r.Reasoning;
        }
        if (r.ToolCalls.Count > 0)
        {
            m["tool_calls"] = new JsonArray(r.ToolCalls.Select(c => (JsonNode)new JsonObject
            {
                ["id"] = c.Id,
                ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.Arguments },
            }).ToArray());
        }
        return m;
    }

    /// <summary>The <c>delta</c> of a streamed chat chunk: text, reasoning, or one tool call event (the first of a call
    /// carries its id, type and name with empty arguments, later ones only argument text).</summary>
    private static JsonObject ChatDelta(TextDelta d)
    {
        if (d.ToolCall is not { } t)
        {
            return new JsonObject { [d.IsReasoning ? "reasoning_content" : "content"] = d.Text };
        }
        var call = new JsonObject { ["index"] = t.Index };
        if (t.Id is not null)
        {
            call["id"] = t.Id;
            call["type"] = "function";
            call["function"] = new JsonObject { ["name"] = t.Name, ["arguments"] = t.Arguments };
        }
        else
        {
            call["function"] = new JsonObject { ["arguments"] = t.Arguments };
        }
        return new JsonObject { ["tool_calls"] = new JsonArray(call) };
    }
}

/// <summary>Random ids for responses, items and calls.</summary>
internal static class Ids
{
    public static string Random(int bytes = 12) => Convert.ToHexStringLower(System.Security.Cryptography.RandomNumberGenerator.GetBytes(bytes));
}
