using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Hosting.Chat;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server;

/// <summary>A parsed generation request: what <see cref="ChatRunner"/> runs, and how the API answers.</summary>
internal sealed record ApiRequest(GenerationRequest Generation, bool Stream = false, bool IncludeUsage = false);

/// <summary>A chat request of any of the APIs (OpenAI chat completions, Responses and Anthropic Messages all map to
/// it): the host-neutral <see cref="ChatTurn"/>, the streaming flags, and the request's field names for errors.</summary>
internal sealed record ChatInput
{
    public required ChatTurn Turn { get; init; }
    public bool Stream { get; init; }
    public bool IncludeUsage { get; init; }
    public ChatFieldNames Names { get; init; } = ChatFieldNames.OpenAi;

    public IReadOnlyList<ChatMessage> Messages => Turn.Messages;
}

/// <summary>Reads OpenAI-style request bodies with validation; problems become 400 errors.</summary>
internal static class OpenAiRequest
{
    public static ApiRequest ParseChat(JsonElement body, Engine engine, DirectLlmServerOptions options, long maxPromptBytes = long.MaxValue)
    {
        RequireObject(body);
        RejectUnsupported(body);
        return BuildChat(ReadChat(body, ImageInput.For(options)), engine, options, maxPromptBytes);
    }

    /// <summary>The chat fields of an OpenAI chat completion request.</summary>
    private static ChatInput ReadChat(JsonElement body, ImageInput images)
    {
        if (!body.TryGetProperty("messages", out JsonElement msgs) || msgs.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'messages' must be an array", "messages");
        }
        var messages = new List<ChatMessage>();
        int i = 0;
        foreach (JsonElement m in msgs.EnumerateArray())
        {
            messages.Add(ParseMessage(m, i++, images));
        }
        List<JsonNode> tools = ParseTools(body);
        ToolChoice choice = ParseToolChoice(body, tools);

        JsonElement? kwargs = body.TryGetProperty("chat_template_kwargs", out JsonElement kw) && kw.ValueKind == JsonValueKind.Object ? kw : null;
        bool? thinkingSet = GetBool(body, "enable_thinking");
        if (kwargs is { } k1 && GetBool(k1, "enable_thinking") is bool t2)
        {
            thinkingSet = t2;
        }
        // The reasoning effort (off, low, high or xhigh), top level or in chat_template_kwargs, for every family:
        // Qwen4's template takes the level, Qwen3 and Qwen3.5 only think or not. enable_thinking is the older switch.
        string? effort = GetString(body, "reasoning_effort");
        if (kwargs is { } k2 && GetString(k2, "reasoning_effort") is string e2)
        {
            effort = e2;
        }
        bool? preserveThinking = GetBool(body, "preserve_thinking");
        if (kwargs is { } k3 && GetBool(k3, "preserve_thinking") is bool p3)
        {
            preserveThinking = p3;
        }
        return new ChatInput
        {
            Turn = new ChatTurn
            {
                Messages = messages,
                Tools = tools,
                Choice = choice,
                ParallelToolCalls = GetBool(body, "parallel_tool_calls") ?? true,
                EnableThinking = thinkingSet,
                ReasoningEffort = effort,
                PreserveThinking = preserveThinking,
                Knobs = ReadKnobs(body),
            },
            Stream = ReadStream(body),
            IncludeUsage = ReadIncludeUsage(body),
        };
    }

    /// <summary>A generation request from a chat in any of the APIs (<see cref="ChatTurnBuilder.Build"/> with the server's
    /// defaults); its problems are 400s naming the API's fields.</summary>
    /// <param name="promptOnly">Only render and tokenize the prompt (for counting): no context or knob checks.</param>
    internal static ApiRequest BuildChat(ChatInput input, Engine engine, DirectLlmServerOptions options, long maxPromptBytes = long.MaxValue,
        bool promptOnly = false) =>
        new(Checked(() => ChatTurnBuilder.Build(input.Turn, engine, options.ChatDefaults, input.Names, maxPromptBytes, promptOnly)),
            input.Stream, input.IncludeUsage);

    /// <summary>Runs <paramref name="build"/>, turning a <see cref="ChatTurnException"/> into a 400.</summary>
    private static T Checked<T>(Func<T> build)
    {
        try
        {
            return build();
        }
        catch (ChatTurnException e) when (e.NeedsVision)
        {
            throw ApiException.BadRequest("The model takes no images: the server has no vision encoder (dllm serve --mmproj)", e.Field);
        }
        catch (ChatTurnException e)
        {
            throw new ApiException(400, e.Message, "invalid_request_error", e.Code, e.Field)
            {
                PromptTokens = e.PromptTokens, ContextSize = e.ContextSize, OutputTokens = e.OutputTokens, MaxPromptTokens = e.MaxPromptTokens,
            };
        }
    }

    /// <summary>The tool definitions: OpenAI's <c>{"type": "function", "function": {"name": ..., ...}}</c>.</summary>
    internal static List<JsonNode> ParseTools(JsonElement body)
    {
        var list = new List<JsonNode>();
        foreach (JsonElement t in ToolArray(body))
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

    internal static string ToolName(JsonNode tool) => ChatTurnBuilder.ToolName(tool);

    /// <summary>The elements of the request's <c>tools</c> array: none when it is absent or null, a 400 when it is
    /// not an array. Each API checks the elements' own shape.</summary>
    internal static IReadOnlyList<JsonElement> ToolArray(JsonElement body)
    {
        if (!body.TryGetProperty("tools", out JsonElement tools) || tools.ValueKind == JsonValueKind.Null)
        {
            return [];
        }
        return tools.ValueKind == JsonValueKind.Array
            ? [.. tools.EnumerateArray()]
            : throw ApiException.BadRequest("'tools' must be an array", "tools");
    }

    /// <summary>A tool in the chat shape the templates take (<c>{"type": "function", "function": {"name",
    /// "description", "parameters"}}</c>) from the flat shape of the Responses and Messages APIs, whose
    /// <paramref name="parametersField"/> holds the JSON schema.</summary>
    internal static JsonObject ChatTool(JsonElement tool, string name, string parametersField)
    {
        var function = new JsonObject { ["name"] = name };
        if (GetString(tool, "description") is string d)
        {
            function["description"] = d;
        }
        if (tool.TryGetProperty(parametersField, out JsonElement p) && p.ValueKind == JsonValueKind.Object)
        {
            function["parameters"] = JsonNode.Parse(p.GetRawText());
        }
        return new JsonObject { ["type"] = "function", ["function"] = function };
    }

    /// <summary>The tool choice a string <c>tool_choice</c> of the OpenAI APIs names ("auto", "none", "required"),
    /// or null for any other string.</summary>
    internal static ToolChoice? ToolChoiceKeyword(string? keyword) => keyword switch
    {
        "auto" => new ToolChoice(ToolChoiceMode.Auto),
        "none" => new ToolChoice(ToolChoiceMode.None),
        "required" => new ToolChoice(ToolChoiceMode.Required),
        _ => null,
    };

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
            choice = ToolChoiceKeyword(tc.GetString())
                ?? throw ApiException.BadRequest("'tool_choice' must be \"auto\", \"none\", \"required\" or a named function", "tool_choice");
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

    public static ApiRequest ParseCompletion(JsonElement body, Engine engine, DirectLlmServerOptions options, long maxPromptBytes = long.MaxValue)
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
            throw TooLong(engine.ContextSize, Encoding.UTF8.GetByteCount(p.GetString()!) / 4);
        }
        if (!IsEmpty(body, "tools"))
        {
            throw ApiException.BadRequest("Tools are only supported by /v1/chat/completions", "tools");
        }
        List<int> prompt = ParsePrompt(p, engine.Tokenizer);
        GenerationRequest req = Checked(() =>
            ChatTurnBuilder.ApplyKnobs(ReadKnobs(body), engine, prompt, options.Sampling.Apply(engine.Architecture.DefaultSampling(thinking: false))));
        return new ApiRequest(req, ReadStream(body), ReadIncludeUsage(body));
    }

    /// <summary>A text prompt refused by its size before tokenizing: its tokens estimated at 4 bytes each, and at
    /// least one more than the context.</summary>
    private static ApiException TooLong(int ctx, long bytesOver4)
    {
        int estimate = (int)Math.Clamp(bytesOver4, ctx + 1L, int.MaxValue);
        int max = ctx - ChatTurnBuilder.OutputFloor(null, ctx);
        return new ApiException(400, $"This model's maximum context length is {ctx} tokens. However, the prompt has about {estimate} " +
            $"tokens (estimated from its size), and the prompt may have at most {max}. Please reduce the length of the prompt.",
            "invalid_request_error", "context_length_exceeded", "prompt")
        {
            PromptTokens = estimate, ContextSize = ctx, MaxPromptTokens = max,
        };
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

    /// <summary>The sampling, length and format fields of an OpenAI request (chat or text completion).</summary>
    internal static GenerationKnobs ReadKnobs(JsonElement body) => new()
    {
        Temperature = GetFloat(body, "temperature"),
        TopP = GetFloat(body, "top_p"),
        MinP = GetFloat(body, "min_p"),
        TopK = GetInt(body, "top_k"),
        PresencePenalty = GetFloat(body, "presence_penalty"),
        FrequencyPenalty = GetFloat(body, "frequency_penalty"),
        RepeatPenalty = GetFloat(body, "repeat_penalty"),
        RepeatLastN = GetInt(body, "repeat_last_n"),
        Seed = GetInt(body, "seed"),
        MaxTokens = GetInt(body, "max_completion_tokens") ?? GetInt(body, "max_tokens"),
        // OpenAI refuses a request whose prompt and token limit exceed the context ("This model's maximum context
        // length is ..."), rather than cut the reply to fit.
        RefuseOutputBeyondContext = true,
        Stop = ParseStop(body, "stop"),
        CachePrompt = GetBool(body, "cache_prompt") ?? true,
        Grammar = ParseResponseFormat(body),
    };

    internal static bool ReadStream(JsonElement body) => GetBool(body, "stream") ?? false;

    /// <summary>stream_options.include_usage.</summary>
    private static bool ReadIncludeUsage(JsonElement body) =>
        body.TryGetProperty("stream_options", out JsonElement so) && so.ValueKind == JsonValueKind.Object && (GetBool(so, "include_usage") ?? false);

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

    internal static List<string> ParseStop(JsonElement body, string param)
    {
        if (!body.TryGetProperty(param, out JsonElement stop) || stop.ValueKind == JsonValueKind.Null)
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
                throw ApiException.BadRequest("At most 16 stop strings are supported", param);
            }
            return list;
        }
        throw ApiException.BadRequest($"'{param}' must be a string or an array of strings", param);
    }

    internal static ChatMessage ParseMessage(JsonElement m, int index, ImageInput? images = null)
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
            // Llama 3 names the tool results ipython.
            "tool" or "ipython" => "tool",
            null => throw ApiException.BadRequest($"{param}.role is required", param),
            _ => throw ApiException.BadRequest($"{param}.role '{role}' is not supported (system, developer, user, assistant, tool)", param),
        };
        string content = "";
        List<ChatPart>? parts = null;
        if (m.TryGetProperty("content", out JsonElement c))
        {
            switch (c.ValueKind)
            {
                case JsonValueKind.String:
                    content = c.GetString()!;
                    break;
                case JsonValueKind.Null:
                    break;
                case JsonValueKind.Array:
                    parts = ContentParts(c, $"{param}.content", images ?? ImageInput.DataOnly);
                    content = string.Concat(parts.Select(p => p.Text));
                    break;
                default:
                    throw ApiException.BadRequest($"{param}.content must be a string or an array of content parts", param);
            }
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
        ChatMessage message = WithParts(role, content, parts, param);
        return message with { ReasoningContent = reasoning, ToolCalls = calls, ToolCallId = toolCallId };
    }

    /// <summary>The conversation with one system message, first, as the templates take it (Qwen3.5's refuses any
    /// other): the leading system messages joined, and each later one made user text, appended to the user message
    /// before it or a user message of its own. For the Messages API, which has no system role in its messages but
    /// gets them from Claude Code, and the Responses API, whose developer messages may stand anywhere (Codex sends two
    /// at the start).</summary>
    internal static List<ChatMessage> FoldSystem(List<ChatMessage> messages)
    {
        if (!messages.Skip(1).Any(m => m.Role == "system"))
        {
            return messages;
        }
        var result = new List<ChatMessage>(messages.Count);
        bool leading = true;
        foreach (ChatMessage m in messages)
        {
            if (m.Role != "system")
            {
                leading = false;
                result.Add(m);
            }
            else if (leading && result.Count > 0)
            {
                result[0] = result[0] with { Content = result[0].Content + "\n\n" + m.Content };
            }
            else if (leading)
            {
                result.Add(m);
            }
            else if (result[^1] is { Role: "user" } previous)
            {
                result[^1] = previous with { Content = previous.Content + "\n\n" + m.Content };
            }
            else
            {
                result.Add(ChatMessage.User(m.Content));
            }
        }
        return result;
    }

    /// <summary>A message of <paramref name="text"/>, or of <paramref name="parts"/> when they hold an image (not in a
    /// system message: the templates refuse one there).</summary>
    internal static ChatMessage WithParts(string role, string text, List<ChatPart>? parts, string param)
    {
        if (parts is null || !parts.Any(p => p.Image is not null))
        {
            return new ChatMessage(role, text);
        }
        if (role == "system")
        {
            throw ApiException.BadRequest($"{param}: a system message cannot contain images", param);
        }
        return ChatMessage.FromParts(role, parts);
    }

    /// <summary>Content parts: text (<c>text</c>, <c>input_text</c>, <c>output_text</c>, <c>refusal</c>) and images
    /// (<c>image_url</c> with <c>{"url"}</c> or a string, Responses' <c>input_image</c> with <c>image_url</c>).</summary>
    internal static List<ChatPart> ContentParts(JsonElement parts, string param, ImageInput images)
    {
        var result = new List<ChatPart>();
        int i = 0;
        foreach (JsonElement part in parts.EnumerateArray())
        {
            string p = $"{param}[{i++}]";
            string? type = part.ValueKind == JsonValueKind.Object ? GetString(part, "type") : null;
            switch (type)
            {
                case "text" or "input_text" or "output_text":
                    if (!part.TryGetProperty("text", out JsonElement text) || text.ValueKind != JsonValueKind.String)
                    {
                        throw ApiException.BadRequest($"{p}.text must be a string", p);
                    }
                    result.Add(ChatPart.FromText(text.GetString()!));
                    break;
                case "refusal":
                    result.Add(ChatPart.FromText(GetString(part, "refusal") ?? ""));
                    break;
                case "image_url" or "input_image":
                    string? url = part.TryGetProperty("image_url", out JsonElement iu)
                        ? iu.ValueKind == JsonValueKind.String ? iu.GetString()
                        : iu.ValueKind == JsonValueKind.Object ? GetString(iu, "url") : null
                        : null;
                    if (url is null)
                    {
                        throw ApiException.BadRequest(
                            type == "input_image" && part.TryGetProperty("file_id", out _)
                                ? $"{p}: file_id images are not supported; send image_url"
                                : $"{p}.image_url must be a URL string or {{\"url\": ...}}", p);
                    }
                    result.Add(ChatPart.FromImage(images.Load(url, p)));
                    break;
                default:
                    throw ApiException.BadRequest($"{p}: content parts of type '{type}' are not supported (text, image_url)", p);
            }
        }
        return result;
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

    internal static void RequireObject(JsonElement body)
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
    internal static bool IsEmpty(JsonElement body, string name) =>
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
