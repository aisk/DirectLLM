using System.Text;
using System.Text.Json;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server;

/// <summary>A parsed generation request (chat or text completion), ready for the inference worker.</summary>
internal sealed record GenerationRequest
{
    public required List<int> Prompt { get; init; }
    public required SamplingOptions Sampling { get; init; }
    public required int MaxTokens { get; init; }
    public IReadOnlyList<string> Stop { get; init; } = [];
    public bool Stream { get; init; }
    public bool IncludeUsage { get; init; }

    /// <summary>Reuse the KV cache prefix of earlier requests (llama.cpp's cache_prompt); false starts from an empty cache.</summary>
    public bool CachePrompt { get; init; } = true;

    /// <summary>Split &lt;think&gt; blocks into reasoning_content (chat only).</summary>
    public bool ParseThinking { get; init; }

    /// <summary>The prompt leaves a think block open, so output starts as reasoning.</summary>
    public bool StartInReasoning { get; init; }
}

/// <summary>Reads OpenAI-style request bodies with validation; problems become 400 errors.</summary>
internal static class OpenAiRequest
{
    public static GenerationRequest ParseChat(JsonElement body, Engine engine, DirectLlmServerOptions options)
    {
        RequireObject(body);
        RejectUnsupported(body);
        if (!body.TryGetProperty("messages", out JsonElement msgs) || msgs.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'messages' must be an array", "messages");
        }
        var messages = new List<ChatMessage>();
        int i = 0;
        foreach (JsonElement m in msgs.EnumerateArray())
        {
            messages.Add(ParseMessage(m, i++));
        }
        if (messages.Count == 0)
        {
            throw ApiException.BadRequest("'messages' must not be empty", "messages");
        }

        bool thinking = options.EnableThinking;
        if (GetBool(body, "enable_thinking") is bool t)
        {
            thinking = t;
        }
        if (body.TryGetProperty("chat_template_kwargs", out JsonElement kw) && kw.ValueKind == JsonValueKind.Object &&
            GetBool(kw, "enable_thinking") is bool t2)
        {
            thinking = t2;
        }

        string text = ChatTemplate.Render(messages, addGenerationPrompt: true, enableThinking: thinking);
        List<int> prompt = engine.Tokenizer.Encode(text, parseSpecial: true);
        int open = text.LastIndexOf(ThinkParser.OpenTag, StringComparison.Ordinal);
        bool startInReasoning = open >= 0 && open > text.LastIndexOf(ThinkParser.CloseTag, StringComparison.Ordinal);

        SamplingOptions baseSampling = options.Sampling ?? (thinking ? SamplingOptions.Qwen3Thinking : SamplingOptions.Qwen3NoThinking);
        return Common(body, engine, prompt, baseSampling) with { ParseThinking = true, StartInReasoning = startInReasoning };
    }

    public static GenerationRequest ParseCompletion(JsonElement body, Engine engine, DirectLlmServerOptions options)
    {
        RequireObject(body);
        RejectUnsupported(body);
        if (GetBool(body, "echo") == true)
        {
            throw ApiException.BadRequest("'echo' is not supported", "echo");
        }
        if (!body.TryGetProperty("prompt", out JsonElement p))
        {
            throw ApiException.BadRequest("'prompt' is required", "prompt");
        }
        List<int> prompt = ParsePrompt(p, engine.Tokenizer);
        return Common(body, engine, prompt, options.Sampling ?? new SamplingOptions());
    }

    private static List<int> ParsePrompt(JsonElement p, BpeTokenizer tok)
    {
        switch (p.ValueKind)
        {
            case JsonValueKind.String:
                return tok.Encode(p.GetString()!, parseSpecial: true, addBos: tok.AddBos);
            case JsonValueKind.Array:
                var items = p.EnumerateArray().ToList();
                if (items.Count == 1 && items[0].ValueKind == JsonValueKind.String)
                {
                    return tok.Encode(items[0].GetString()!, parseSpecial: true, addBos: tok.AddBos);
                }
                if (items.Count > 0 && items.All(x => x.ValueKind == JsonValueKind.Number))
                {
                    return ParseTokenIds(p, tok, "prompt");
                }
                throw ApiException.BadRequest("'prompt' must be a string, a one-element string array or an array of token ids", "prompt");
            default:
                throw ApiException.BadRequest("'prompt' must be a string", "prompt");
        }
    }

    public static List<int> ParseTokenIds(JsonElement arr, BpeTokenizer tok, string param)
    {
        if (arr.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest($"'{param}' must be an array of token ids", param);
        }
        var ids = new List<int>();
        foreach (JsonElement x in arr.EnumerateArray())
        {
            if (x.ValueKind != JsonValueKind.Number || !x.TryGetInt32(out int id) || id < 0 || id >= tok.VocabSize)
            {
                throw ApiException.BadRequest($"'{param}' contains an invalid token id", param);
            }
            ids.Add(id);
        }
        return ids;
    }

    private static GenerationRequest Common(JsonElement body, Engine engine, List<int> prompt, SamplingOptions s)
    {
        if (prompt.Count == 0)
        {
            throw ApiException.BadRequest("The prompt is empty", "prompt");
        }
        int ctx = engine.ContextSize;
        if (prompt.Count >= ctx)
        {
            throw ApiException.BadRequest(
                $"The prompt has {prompt.Count} tokens but the context size is {ctx}", "messages", "context_length_exceeded");
        }

        int? n = GetInt(body, "n");
        if (n is not null and not 1)
        {
            throw ApiException.BadRequest("Only n = 1 is supported", "n");
        }

        float? temperature = GetFloat(body, "temperature");
        if (temperature is < 0 or > 2)
        {
            throw ApiException.BadRequest("'temperature' must be between 0 and 2", "temperature");
        }
        float? topP = GetFloat(body, "top_p");
        if (topP is < 0 or > 1)
        {
            throw ApiException.BadRequest("'top_p' must be between 0 and 1", "top_p");
        }
        float? minP = GetFloat(body, "min_p");
        if (minP is < 0 or > 1)
        {
            throw ApiException.BadRequest("'min_p' must be between 0 and 1", "min_p");
        }
        int? topK = GetInt(body, "top_k");
        float? presence = GetFloat(body, "presence_penalty");
        float? frequency = GetFloat(body, "frequency_penalty");
        if (presence is < -2 or > 2 || frequency is < -2 or > 2)
        {
            throw ApiException.BadRequest("Penalties must be between -2 and 2", presence is < -2 or > 2 ? "presence_penalty" : "frequency_penalty");
        }
        float? repeat = GetFloat(body, "repeat_penalty");
        if (repeat is <= 0)
        {
            throw ApiException.BadRequest("'repeat_penalty' must be positive", "repeat_penalty");
        }
        int? seed = GetInt(body, "seed");

        SamplingOptions sampling = s with
        {
            Temperature = temperature ?? s.Temperature,
            TopP = topP ?? s.TopP,
            TopK = topK ?? s.TopK,
            MinP = minP ?? s.MinP,
            PresencePenalty = presence ?? s.PresencePenalty,
            FrequencyPenalty = frequency ?? s.FrequencyPenalty,
            RepeatPenalty = repeat ?? s.RepeatPenalty,
            Seed = seed ?? s.Seed,
        };

        int room = ctx - prompt.Count;
        int? max = GetInt(body, "max_completion_tokens") ?? GetInt(body, "max_tokens");
        if (max is < 1)
        {
            throw ApiException.BadRequest("'max_tokens' must be at least 1", "max_tokens");
        }

        bool stream = GetBool(body, "stream") ?? false;
        bool includeUsage = false;
        if (body.TryGetProperty("stream_options", out JsonElement so) && so.ValueKind == JsonValueKind.Object)
        {
            includeUsage = GetBool(so, "include_usage") ?? false;
        }

        return new GenerationRequest
        {
            Prompt = prompt,
            Sampling = sampling,
            MaxTokens = Math.Min(max ?? room, room),
            Stop = ParseStop(body),
            Stream = stream,
            IncludeUsage = includeUsage,
            CachePrompt = GetBool(body, "cache_prompt") ?? true,
        };
    }

    private static List<string> ParseStop(JsonElement body)
    {
        if (!body.TryGetProperty("stop", out JsonElement stop) || stop.ValueKind == JsonValueKind.Null)
        {
            return [];
        }
        if (stop.ValueKind == JsonValueKind.String)
        {
            return [stop.GetString()!];
        }
        if (stop.ValueKind == JsonValueKind.Array && stop.EnumerateArray().All(x => x.ValueKind == JsonValueKind.String))
        {
            var list = stop.EnumerateArray().Select(x => x.GetString()!).ToList();
            if (list.Count > 16)
            {
                throw ApiException.BadRequest("At most 16 stop strings are supported", "stop");
            }
            return list;
        }
        throw ApiException.BadRequest("'stop' must be a string or an array of strings", "stop");
    }

    private static ChatMessage ParseMessage(JsonElement m, int index)
    {
        string param = $"messages[{index}]";
        if (m.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest($"{param} must be an object", param);
        }
        string? role = m.TryGetProperty("role", out JsonElement r) && r.ValueKind == JsonValueKind.String ? r.GetString() : null;
        role = role switch
        {
            "system" or "developer" => "system",
            "user" => "user",
            "assistant" => "assistant",
            null => throw ApiException.BadRequest($"{param}.role is required", param),
            _ => throw ApiException.BadRequest($"{param}.role '{role}' is not supported (system, developer, user, assistant)", param),
        };
        if (m.TryGetProperty("tool_calls", out JsonElement tc) && tc.ValueKind == JsonValueKind.Array && tc.GetArrayLength() > 0)
        {
            throw ApiException.BadRequest("Tool calls are not supported", param);
        }
        string content = "";
        if (m.TryGetProperty("content", out JsonElement c))
        {
            content = c.ValueKind switch
            {
                JsonValueKind.String => c.GetString()!,
                JsonValueKind.Null => "",
                JsonValueKind.Array => ContentParts(c, param),
                _ => throw ApiException.BadRequest($"{param}.content must be a string or an array of text parts", param),
            };
        }
        else if (role != "assistant")
        {
            throw ApiException.BadRequest($"{param}.content is required", param);
        }
        // Earlier assistant turns may carry their reasoning separately; the template drops it anyway.
        return new ChatMessage(role, content);
    }

    private static string ContentParts(JsonElement parts, string param)
    {
        var sb = new StringBuilder();
        foreach (JsonElement part in parts.EnumerateArray())
        {
            if (part.ValueKind != JsonValueKind.Object || !part.TryGetProperty("type", out JsonElement type) || type.GetString() != "text" ||
                !part.TryGetProperty("text", out JsonElement text) || text.ValueKind != JsonValueKind.String)
            {
                throw ApiException.BadRequest($"{param}.content: only text parts are supported", param);
            }
            sb.Append(text.GetString());
        }
        return sb.ToString();
    }

    private static void RequireObject(JsonElement body)
    {
        if (body.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest("The request body must be a JSON object");
        }
    }

    private static void RejectUnsupported(JsonElement body)
    {
        if (body.TryGetProperty("tools", out JsonElement tools) && tools.ValueKind == JsonValueKind.Array && tools.GetArrayLength() > 0)
        {
            throw ApiException.BadRequest("Tools are not supported", "tools");
        }
    }

    public static bool? GetBool(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out JsonElement v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        return v.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => throw ApiException.BadRequest($"'{name}' must be a boolean", name),
        };
    }

    public static float? GetFloat(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out JsonElement v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (v.ValueKind != JsonValueKind.Number || !v.TryGetDouble(out double d) || !double.IsFinite(d))
        {
            throw ApiException.BadRequest($"'{name}' must be a number", name);
        }
        return (float)d;
    }

    public static int? GetInt(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out JsonElement v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (v.ValueKind == JsonValueKind.Number)
        {
            if (v.TryGetInt32(out int i))
            {
                return i;
            }
            if (v.TryGetDouble(out double d) && d == Math.Floor(d))
            {
                // Seeds and limits beyond int range are clamped.
                return (int)Math.Clamp(d, int.MinValue, int.MaxValue);
            }
        }
        throw ApiException.BadRequest($"'{name}' must be an integer", name);
    }
}
