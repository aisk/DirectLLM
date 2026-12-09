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
    public static GenerationRequest ParseChat(JsonElement body, Engine engine, DirectLlmServerOptions options, long maxPromptBytes = long.MaxValue)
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

        long bytes = messages.Sum(m => (long)Encoding.UTF8.GetByteCount(m.Content) + m.Role.Length + 16);
        if (bytes > maxPromptBytes)
        {
            throw TooLong(engine.ContextSize);
        }
        // Qwen4's template takes a reasoning effort (xhigh, high, low or off), top level or in chat_template_kwargs.
        string? effort = null;
        if (engine.ChatTemplateKind == ChatTemplateKind.Qwen4)
        {
            effort = GetString(body, "reasoning_effort");
            if (body.TryGetProperty("chat_template_kwargs", out JsonElement kw2) && kw2.ValueKind == JsonValueKind.Object &&
                GetString(kw2, "reasoning_effort") is string e2)
            {
                effort = e2;
            }
            if (effort == "off" && GetBool(body, "enable_thinking") is null &&
                !(body.TryGetProperty("chat_template_kwargs", out JsonElement kw3) && kw3.ValueKind == JsonValueKind.Object &&
                  GetBool(kw3, "enable_thinking") is not null))
            {
                thinking = false;
            }
            try
            {
                ChatTemplate.Qwen4Effort(thinking, effort);
            }
            catch (ArgumentException e)
            {
                throw ApiException.BadRequest(e.Message, "reasoning_effort");
            }
        }
        List<int> prompt = EncodeChat(messages, thinking, engine.Tokenizer, out string generationPrompt, engine.ChatTemplateKind,
            effort);
        // Only the generation prompt (template text after the last message) can open a think block for the output.
        int open = generationPrompt.LastIndexOf(ThinkParser.OpenTag, StringComparison.Ordinal);
        bool startInReasoning = open >= 0 && open > generationPrompt.LastIndexOf(ThinkParser.CloseTag, StringComparison.Ordinal);

        SamplingOptions baseSampling = options.Sampling ?? (thinking ? SamplingOptions.Qwen3Thinking : SamplingOptions.Qwen3NoThinking);
        return Common(body, engine, prompt, baseSampling) with { ParseThinking = true, StartInReasoning = startInReasoning };
    }

    public static GenerationRequest ParseCompletion(JsonElement body, Engine engine, DirectLlmServerOptions options, long maxPromptBytes = long.MaxValue)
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
        if (p.ValueKind == JsonValueKind.String && Encoding.UTF8.GetByteCount(p.GetString()!) > maxPromptBytes)
        {
            throw TooLong(engine.ContextSize);
        }
        List<int> prompt = ParsePrompt(p, engine.Tokenizer);
        return Common(body, engine, prompt, options.Sampling ?? new SamplingOptions());
    }

    private static ApiException TooLong(int ctx) =>
        ApiException.BadRequest($"The prompt is longer than the context size ({ctx} tokens)", "messages", "context_length_exceeded");

    /// <summary>Tokenizes a chat with the ChatML template. Control tokens written inside message contents are not parsed
    /// (so content cannot inject &lt;|im_end|&gt; / &lt;|im_start|&gt;); the template's own tokens are. ChatML puts a control
    /// token on both sides of every content, and the tokenizer splits at control tokens, so encoding the parts
    /// separately gives the same ids as encoding the whole rendered text.</summary>
    internal static List<int> EncodeChat(IReadOnlyList<ChatMessage> messages, bool enableThinking, BpeTokenizer tok, out string generationPrompt,
        ChatTemplateKind kind = ChatTemplateKind.Qwen3, string? reasoningEffort = null)
    {
        const string Start = "<|im_start|>", End = "<|im_end|>\n";
        // Template text before the first message (Qwen4's reasoning-effort system turn) is the template's own.
        var ids = tok.Encode(ChatTemplate.Preamble(enableThinking, kind, reasoningEffort), parseSpecial: true);
        for (int i = 0; i < messages.Count; i++)
        {
            // One message at a time, each rendered as within the whole conversation (Qwen3.5 keeps the reasoning
            // of replies after the last user message).
            string turn;
            try
            {
                turn = ChatTemplate.RenderTurn(messages, i, kind);
            }
            catch (ArgumentException e)
            {
                throw ApiException.BadRequest(e.Message, "messages");
            }
            if (!turn.StartsWith(Start, StringComparison.Ordinal) || !turn.EndsWith(End, StringComparison.Ordinal))
            {
                throw new InvalidOperationException("Unexpected chat template output");
            }
            ids.AddRange(tok.Encode(Start, parseSpecial: true));
            ids.AddRange(tok.Encode(turn[Start.Length..^End.Length], parseSpecial: false));
            ids.AddRange(tok.Encode(End, parseSpecial: true));
        }
        generationPrompt = ChatTemplate.GenerationPrompt(enableThinking, kind, reasoningEffort);
        ids.AddRange(tok.Encode(generationPrompt, parseSpecial: true));
        return ids;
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
        int? repeatLastN = GetInt(body, "repeat_last_n");
        if (repeatLastN is < -1)
        {
            throw ApiException.BadRequest("'repeat_last_n' must be -1 (whole context), 0 (off) or positive", "repeat_last_n");
        }
        // llama.cpp convention: a negative seed (-1) asks for a random one.
        int? seed = GetInt(body, "seed");
        bool randomSeed = seed is < 0;

        SamplingOptions sampling = s with
        {
            Temperature = temperature ?? s.Temperature,
            TopP = topP ?? s.TopP,
            TopK = topK ?? s.TopK,
            MinP = minP ?? s.MinP,
            PresencePenalty = presence ?? s.PresencePenalty,
            FrequencyPenalty = frequency ?? s.FrequencyPenalty,
            RepeatPenalty = repeat ?? s.RepeatPenalty,
            // -1 means the whole context (llama.cpp); spelled out because the sampler's window arithmetic expects a size.
            PenaltyLastN = repeatLastN is -1 ? ctx : repeatLastN ?? s.PenaltyLastN,
            Seed = randomSeed ? null : seed ?? s.Seed,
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
        // Earlier assistant turns may carry their reasoning separately; the template keeps it (Qwen3.5, after the
        // last user message) or drops it.
        string? reasoning = role == "assistant" && m.TryGetProperty("reasoning_content", out JsonElement rc) &&
                            rc.ValueKind == JsonValueKind.String
            ? rc.GetString()
            : null;
        return new ChatMessage(role, content, reasoning);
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

    /// <summary>Fields that would change the output in ways this server cannot honour are rejected instead of ignored.</summary>
    private static void RejectUnsupported(JsonElement body)
    {
        int? n = GetInt(body, "n");
        if (n is not null and not 1)
        {
            throw ApiException.BadRequest("Only n = 1 is supported", "n");
        }
        if (!IsEmpty(body, "tools"))
        {
            throw ApiException.BadRequest("Tools are not supported", "tools");
        }
        if (!IsEmpty(body, "functions"))
        {
            throw ApiException.BadRequest("Function calling is not supported", "functions");
        }
        if (body.TryGetProperty("tool_choice", out JsonElement tc) &&
            !(tc.ValueKind == JsonValueKind.Null || (tc.ValueKind == JsonValueKind.String && tc.GetString() == "none")))
        {
            throw ApiException.BadRequest("Tools are not supported ('tool_choice' must be absent or \"none\")", "tool_choice");
        }
        if (body.TryGetProperty("response_format", out JsonElement rf) && rf.ValueKind != JsonValueKind.Null &&
            !(rf.ValueKind == JsonValueKind.Object && rf.TryGetProperty("type", out JsonElement rft) &&
              rft.ValueKind == JsonValueKind.String && rft.GetString() == "text"))
        {
            throw ApiException.BadRequest("Only response_format {\"type\": \"text\"} is supported (no JSON mode or schemas)", "response_format");
        }
        // Chat: a boolean; text completions: a count (0 = off).
        if (body.TryGetProperty("logprobs", out JsonElement lp) &&
            (lp.ValueKind == JsonValueKind.True || (lp.ValueKind == JsonValueKind.Number && (!lp.TryGetInt32(out int k) || k != 0))))
        {
            throw ApiException.BadRequest("'logprobs' is not supported", "logprobs");
        }
        if (body.TryGetProperty("top_logprobs", out JsonElement tlp) && tlp.ValueKind == JsonValueKind.Number &&
            (!tlp.TryGetInt32(out int tk) || tk != 0))
        {
            throw ApiException.BadRequest("'top_logprobs' is not supported", "top_logprobs");
        }
        if (!IsEmpty(body, "logit_bias"))
        {
            throw ApiException.BadRequest("'logit_bias' is not supported", "logit_bias");
        }
    }

    /// <summary>True if the field is absent, null, an empty array or an empty object.</summary>
    private static bool IsEmpty(JsonElement body, string name) =>
        !body.TryGetProperty(name, out JsonElement v) || v.ValueKind switch
        {
            JsonValueKind.Null => true,
            JsonValueKind.Array => v.GetArrayLength() == 0,
            JsonValueKind.Object => !v.EnumerateObject().Any(),
            _ => false,
        };

    public static string? GetString(JsonElement obj, string name)
    {
        if (!obj.TryGetProperty(name, out JsonElement v) || v.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        return v.ValueKind == JsonValueKind.String
            ? v.GetString()
            : throw ApiException.BadRequest($"'{name}' must be a string", name);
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
