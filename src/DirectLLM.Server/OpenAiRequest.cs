using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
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

    /// <summary>Thinking is on (the reply may open or continue a think block before its answer).</summary>
    public bool Thinking { get; init; }

    /// <summary>Tool call parsing and forcing (chat with tools and tool_choice other than none), or null.</summary>
    public ToolOutput? Tools { get; init; }

    /// <summary>The grammar of response_format json_object / json_schema (the answer only, not the reasoning), or null.</summary>
    public Grammar? Grammar { get; init; }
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
        List<JsonNode> tools = ParseTools(body);
        ToolChoice choice = ParseToolChoice(body, tools);
        // tool_choice none: the model is not told about the tools at all (as ds4 does), so it cannot call them.
        if (choice.Mode == ToolChoiceMode.None)
        {
            tools = [];
        }

        JsonElement? kwargs = body.TryGetProperty("chat_template_kwargs", out JsonElement kw) && kw.ValueKind == JsonValueKind.Object ? kw : null;
        bool? thinkingSet = GetBool(body, "enable_thinking");
        if (kwargs is { } k1 && GetBool(k1, "enable_thinking") is bool t2)
        {
            thinkingSet = t2;
        }

        long bytes = messages.Sum(m => (long)Encoding.UTF8.GetByteCount(m.Content) + m.Role.Length + 16 +
                                       m.ToolCalls.Sum(c => (long)Encoding.UTF8.GetByteCount(c.Arguments) + c.Name.Length)) +
                     tools.Sum(t => (long)Encoding.UTF8.GetByteCount(t.ToJsonString()));
        if (bytes > maxPromptBytes)
        {
            throw TooLong(engine.ContextSize);
        }
        // The reasoning effort (off, low, high or xhigh), top level or in chat_template_kwargs, for every family:
        // Qwen4's template takes the level, Qwen3 and Qwen3.5 only think or not. enable_thinking is the older switch.
        string? effort = GetString(body, "reasoning_effort");
        if (kwargs is { } k2 && GetString(k2, "reasoning_effort") is string e2)
        {
            effort = e2;
        }
        // The server's default effort (dllm serve --reasoning-effort) applies unless the request sets either.
        if (effort is null && thinkingSet is null)
        {
            effort = options.ReasoningEffort.Name();
        }
        string settled;
        try
        {
            // The Qwen4 template's rules settle the pair for every family: an unknown effort, or enable_thinking
            // false with an effort other than off, raises.
            settled = ChatTemplate.Qwen4Effort(thinkingSet ?? true, effort);
        }
        catch (ArgumentException e)
        {
            throw ApiException.BadRequest(e.Message, "reasoning_effort");
        }
        bool thinking = settled != "off";
        ChatTemplateKind kind = engine.ChatTemplateKind;
        bool preserveThinking = true;
        if (kind == ChatTemplateKind.Qwen4)
        {
            // Qwen4's template also takes preserve_thinking (default true).
            preserveThinking = GetBool(body, "preserve_thinking") ?? true;
            if (kwargs is { } k3 && GetBool(k3, "preserve_thinking") is bool p3)
            {
                preserveThinking = p3;
            }
        }
        var templateOptions = new ChatTemplateOptions
        {
            Kind = kind, EnableThinking = thinking, ReasoningEffort = kind == ChatTemplateKind.Qwen4 ? settled : null, Tools = tools,
            PreserveThinking = preserveThinking,
        };
        List<int> prompt = EncodeChat(messages, templateOptions, engine.Tokenizer, out string generationPrompt);
        // Only the generation prompt (template text after the last message) can open a think block for the output.
        int open = generationPrompt.LastIndexOf(ThinkParser.OpenTag, StringComparison.Ordinal);
        bool startInReasoning = open >= 0 && open > generationPrompt.LastIndexOf(ThinkParser.CloseTag, StringComparison.Ordinal);

        ToolOutput? toolOutput = tools.Count == 0 ? null : MakeToolOutput(body, kind, tools, choice, engine.Tokenizer);
        // The family's preset for this request's thinking mode, under the server's defaults, under the request's fields.
        SamplingOptions baseSampling = options.Sampling.Apply(engine.Architecture.DefaultSampling(thinking));
        GenerationRequest req = Common(body, engine, prompt, baseSampling);
        if (req.Grammar != null && toolOutput != null)
        {
            throw ApiException.BadRequest("'response_format' with a JSON schema cannot be combined with 'tools' (use tool_choice \"none\")", "response_format");
        }
        return req with
        {
            ParseThinking = true, StartInReasoning = startInReasoning, Thinking = thinking, Tools = toolOutput,
        };
    }

    private enum ToolChoiceMode
    {
        Auto,
        None,
        Required,
        Named,
    }

    private readonly record struct ToolChoice(ToolChoiceMode Mode, string? Name = null);

    /// <summary>The tool definitions: OpenAI's <c>{"type": "function", "function": {"name": ..., ...}}</c>.</summary>
    private static List<JsonNode> ParseTools(JsonElement body)
    {
        if (!body.TryGetProperty("tools", out JsonElement tools) || tools.ValueKind == JsonValueKind.Null)
        {
            return [];
        }
        if (tools.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'tools' must be an array", "tools");
        }
        var list = new List<JsonNode>();
        foreach (JsonElement t in tools.EnumerateArray())
        {
            const string param = "tools";
            if (t.ValueKind != JsonValueKind.Object || !t.TryGetProperty("function", out JsonElement f) || f.ValueKind != JsonValueKind.Object)
            {
                throw ApiException.BadRequest($"{param} must be an object with a 'function'", param);
            }
            if (t.TryGetProperty("type", out JsonElement type) && !(type.ValueKind == JsonValueKind.String && type.GetString() == "function"))
            {
                throw ApiException.BadRequest($"{param}.type must be \"function\"", param);
            }
            if (!f.TryGetProperty("name", out JsonElement name) || name.ValueKind != JsonValueKind.String || name.GetString()!.Length == 0)
            {
                throw ApiException.BadRequest($"{param}.function.name must be a non-empty string", param);
            }
            list.Add(JsonNode.Parse(t.GetRawText())!);
        }
        return list;
    }

    private static string ToolName(JsonNode tool) => (string)tool["function"]!["name"]!;

    /// <summary>tool_choice: "auto" (default), "none", "required", or {"type": "function", "function": {"name": f}}.</summary>
    private static ToolChoice ParseToolChoice(JsonElement body, List<JsonNode> tools)
    {
        if (!body.TryGetProperty("tool_choice", out JsonElement tc) || tc.ValueKind == JsonValueKind.Null)
        {
            return new ToolChoice(ToolChoiceMode.Auto);
        }
        ToolChoice choice;
        if (tc.ValueKind == JsonValueKind.String)
        {
            choice = tc.GetString() switch
            {
                "auto" => new ToolChoice(ToolChoiceMode.Auto),
                "none" => new ToolChoice(ToolChoiceMode.None),
                "required" => new ToolChoice(ToolChoiceMode.Required),
                _ => throw ApiException.BadRequest("'tool_choice' must be \"auto\", \"none\", \"required\" or a named function", "tool_choice"),
            };
        }
        else if (tc.ValueKind == JsonValueKind.Object && tc.TryGetProperty("function", out JsonElement f) && f.ValueKind == JsonValueKind.Object &&
                 f.TryGetProperty("name", out JsonElement n) && n.ValueKind == JsonValueKind.String)
        {
            string name = n.GetString()!;
            if (!tools.Any(t => ToolName(t) == name))
            {
                throw ApiException.BadRequest($"'tool_choice' names the function '{name}', which is not in 'tools'", "tool_choice");
            }
            choice = new ToolChoice(ToolChoiceMode.Named, name);
        }
        else
        {
            throw ApiException.BadRequest("'tool_choice' must be \"auto\", \"none\", \"required\" or {\"type\": \"function\", \"function\": {\"name\": ...}}", "tool_choice");
        }
        if (choice.Mode == ToolChoiceMode.Required && tools.Count == 0)
        {
            throw ApiException.BadRequest("'tool_choice' is \"required\" but there are no 'tools'", "tool_choice");
        }
        return choice;
    }

    /// <summary>The output side of a request with tools: the family's call syntax and, for a required or named
    /// tool_choice, the forced opening of a call.</summary>
    private static ToolOutput MakeToolOutput(JsonElement body, ChatTemplateKind kind, List<JsonNode> tools, ToolChoice choice, BpeTokenizer tok)
    {
        ToolCallSyntax syntax = kind == ChatTemplateKind.Qwen3 ? ToolCallSyntax.Json : ToolCallSyntax.Xml;
        string? forced = choice.Mode switch
        {
            ToolChoiceMode.Required => "\n",
            ToolChoiceMode.Named when syntax == ToolCallSyntax.Xml => $"\n<function={choice.Name}>\n",
            ToolChoiceMode.Named => $"\n{{\"name\": \"{choice.Name}\", \"arguments\": ",
            _ => null,
        };
        string afterThink = kind == ChatTemplateKind.Qwen4 ? "" : "\n\n";
        return new ToolOutput
        {
            Syntax = syntax,
            Schemas = new ToolSchemas(tools),
            Parallel = GetBool(body, "parallel_tool_calls") ?? true,
            Forced = forced is null ? null : ToolCallParser.OpenTag + forced,
            ForcedTokens = forced is null ? [] : [.. tok.Encode(ToolCallParser.OpenTag, parseSpecial: true), .. tok.Encode(forced, parseSpecial: false)],
            AfterThink = afterThink,
            AfterThinkTokens = tok.Encode(afterThink, parseSpecial: false),
        };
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
        if (!IsEmpty(body, "tools"))
        {
            throw ApiException.BadRequest("Tools are only supported by /v1/chat/completions", "tools");
        }
        List<int> prompt = ParsePrompt(p, engine.Tokenizer);
        return Common(body, engine, prompt, options.Sampling.Apply(engine.Architecture.DefaultSampling(thinking: false)));
    }

    private static ApiException TooLong(int ctx) =>
        ApiException.BadRequest($"The prompt is longer than the context size ({ctx} tokens)", "messages", "context_length_exceeded");

    /// <summary>Tokenizes a chat with the model's template (<see cref="ChatTemplate.RenderSegments"/>): control tokens
    /// written inside message contents are not parsed (so content cannot inject &lt;|im_end|&gt; / &lt;|im_start|&gt;);
    /// the template's own tags are. Without such text in the data the ids are those of the whole rendered text.
    /// Template errors become 400s.</summary>
    internal static List<int> EncodeChat(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options, BpeTokenizer tok, out string generationPrompt)
    {
        List<ChatSegment> segments;
        try
        {
            segments = ChatTemplate.RenderSegments(messages, options with { AddGenerationPrompt = true });
        }
        catch (ArgumentException e)
        {
            throw ApiException.BadRequest(e.Message, e.ParamName is "tools" or "tool_calls" ? e.ParamName : "messages");
        }
        generationPrompt = ChatTemplate.GenerationPrompt(options.EnableThinking, options.Kind, options.ReasoningEffort);
        return ChatTemplate.Tokenize(tok, segments);
    }

    /// <inheritdoc cref="EncodeChat(IReadOnlyList{ChatMessage}, ChatTemplateOptions, BpeTokenizer, out string)"/>
    internal static List<int> EncodeChat(IReadOnlyList<ChatMessage> messages, bool enableThinking, BpeTokenizer tok, out string generationPrompt,
        ChatTemplateKind kind = ChatTemplateKind.Qwen3, string? reasoningEffort = null) =>
        EncodeChat(messages, new ChatTemplateOptions { Kind = kind, EnableThinking = enableThinking, ReasoningEffort = reasoningEffort }, tok,
            out generationPrompt);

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
            Grammar = ParseResponseFormat(body),
        };
    }

    /// <summary>The grammar of <c>response_format</c>: <c>{"type": "text"}</c> (none), <c>{"type": "json_object"}</c>
    /// (any object, or llama.cpp's <c>"schema"</c> beside it), <c>{"type": "json_schema", "json_schema": {"name",
    /// "schema", "strict"}}</c>; or llama.cpp's top-level <c>json_schema</c>.</summary>
    private static Grammar? ParseResponseFormat(JsonElement body)
    {
        const string param = "response_format";
        if (body.TryGetProperty("json_schema", out JsonElement top) && top.ValueKind != JsonValueKind.Null)
        {
            return SchemaGrammar(top, "json_schema");
        }
        if (!body.TryGetProperty(param, out JsonElement rf) || rf.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (rf.ValueKind != JsonValueKind.Object || GetString(rf, "type") is not string type)
        {
            throw ApiException.BadRequest("'response_format' must be an object with a 'type'", param);
        }
        switch (type)
        {
            case "text":
                return null;
            case "json_object":
                return rf.TryGetProperty("schema", out JsonElement s) && s.ValueKind != JsonValueKind.Null ? SchemaGrammar(s, param) : Grammar.JsonObject;
            case "json_schema":
                if (!rf.TryGetProperty("json_schema", out JsonElement js) || js.ValueKind != JsonValueKind.Object)
                {
                    throw ApiException.BadRequest("'response_format.json_schema' must be an object with a 'schema'", param);
                }
                return FormatGrammar("json_schema", js.TryGetProperty("schema", out JsonElement schema) ? schema : null, param);
            default:
                throw ApiException.BadRequest("'response_format.type' must be \"text\", \"json_object\" or \"json_schema\"", param);
        }
    }

    /// <summary>The grammar of an output format: "text" (none), "json_object" or "json_schema" with its schema (none:
    /// any JSON value).</summary>
    internal static Grammar? FormatGrammar(string type, JsonElement? schema, string param) => type switch
    {
        "text" => null,
        "json_object" => Grammar.JsonObject,
        "json_schema" => schema is { ValueKind: not JsonValueKind.Null } s ? SchemaGrammar(s, param) : SchemaGrammar(JsonDocument.Parse("{}").RootElement, param),
        _ => throw ApiException.BadRequest($"'{param}.type' must be \"text\", \"json_object\" or \"json_schema\"", param),
    };

    /// <summary>Compiles a JSON schema; an invalid or unsupported one is a 400.</summary>
    internal static Grammar SchemaGrammar(JsonElement schema, string param)
    {
        try
        {
            return Grammar.FromJsonSchema(schema);
        }
        catch (JsonSchemaException e)
        {
            throw ApiException.BadRequest($"Unsupported JSON schema: {e.Message}", param, "unsupported_schema");
        }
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
            "tool" => "tool",
            null => throw ApiException.BadRequest($"{param}.role is required", param),
            _ => throw ApiException.BadRequest($"{param}.role '{role}' is not supported (system, developer, user, assistant, tool)", param),
        };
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
        // Earlier assistant turns may carry their reasoning separately (reasoning_content, or reasoning as the Qwen4
        // template also reads); the template keeps it or drops it.
        string? reasoning = null;
        if (role == "assistant")
        {
            reasoning = GetString(m, "reasoning_content") ?? GetString(m, "reasoning");
        }
        List<ToolCall> calls = role == "assistant" ? ParseToolCalls(m, param) : [];
        string? toolCallId = role == "tool" ? GetString(m, "tool_call_id") : null;
        return new ChatMessage(role, content, reasoning) { ToolCalls = calls, ToolCallId = toolCallId };
    }

    /// <summary>An assistant message's tool_calls: <c>{"id", "type": "function", "function": {"name", "arguments"}}</c>,
    /// arguments a JSON string (or, leniently, an object).</summary>
    private static List<ToolCall> ParseToolCalls(JsonElement m, string param)
    {
        if (!m.TryGetProperty("tool_calls", out JsonElement tc) || tc.ValueKind == JsonValueKind.Null)
        {
            return [];
        }
        if (tc.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest($"{param}.tool_calls must be an array", param);
        }
        var calls = new List<ToolCall>();
        foreach (JsonElement call in tc.EnumerateArray())
        {
            JsonElement f = call.ValueKind == JsonValueKind.Object && call.TryGetProperty("function", out JsonElement ff) ? ff : call;
            if (f.ValueKind != JsonValueKind.Object || !f.TryGetProperty("name", out JsonElement name) || name.ValueKind != JsonValueKind.String)
            {
                throw ApiException.BadRequest($"{param}.tool_calls: each call needs function.name", param);
            }
            string arguments = !f.TryGetProperty("arguments", out JsonElement a) || a.ValueKind == JsonValueKind.Null ? "{}"
                : a.ValueKind == JsonValueKind.String ? a.GetString()!
                : a.ValueKind == JsonValueKind.Object ? a.GetRawText()
                : throw ApiException.BadRequest($"{param}.tool_calls: function.arguments must be a JSON string", param);
            string? id = call.ValueKind == JsonValueKind.Object && call.TryGetProperty("id", out JsonElement idv) && idv.ValueKind == JsonValueKind.String
                ? idv.GetString()
                : null;
            calls.Add(new ToolCall(name.GetString()!, arguments, id));
        }
        return calls;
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
        if (!IsEmpty(body, "functions"))
        {
            throw ApiException.BadRequest("The legacy 'functions' field is not supported: use 'tools'", "functions");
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
