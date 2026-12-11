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

    /// <summary>The images of <see cref="Prompt"/>, or null.</summary>
    public Model.PromptMedia? Media { get; init; }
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

/// <summary>A chat request in API-neutral form (OpenAI chat completions, Responses and Anthropic Messages all map to
/// it): the messages, tools and thinking settings, and the sampling knobs.</summary>
internal sealed record ChatInput
{
    public required IReadOnlyList<ChatMessage> Messages { get; init; }

    /// <summary>Tool definitions in the chat completions shape: <c>{"type": "function", "function": {...}}</c>.</summary>
    public IReadOnlyList<JsonNode> Tools { get; init; } = [];
    public OpenAiRequest.ToolChoice Choice { get; init; } = new(OpenAiRequest.ToolChoiceMode.Auto);
    public bool ParallelToolCalls { get; init; } = true;

    /// <summary>enable_thinking and reasoning_effort as the request gave them (null: not set).</summary>
    public bool? EnableThinking { get; init; }
    public string? ReasoningEffort { get; init; }
    public bool? PreserveThinking { get; init; }
    public required Knobs Knobs { get; init; }

    /// <summary>The request field names used in errors.</summary>
    public string MessagesParam { get; init; } = "messages";
    public string EffortParam { get; init; } = "reasoning_effort";
    public string FormatParam { get; init; } = "response_format";
}

/// <summary>Sampling, length, stop and streaming fields of a request (null: the preset's).</summary>
internal sealed record Knobs
{
    public float? Temperature { get; init; }
    public float? TopP { get; init; }
    public float? MinP { get; init; }
    public int? TopK { get; init; }
    public float? PresencePenalty { get; init; }
    public float? FrequencyPenalty { get; init; }
    public float? RepeatPenalty { get; init; }
    public int? RepeatLastN { get; init; }
    public int? Seed { get; init; }
    public int? MaxTokens { get; init; }
    public string MaxTokensParam { get; init; } = "max_tokens";
    public IReadOnlyList<string> Stop { get; init; } = [];
    public bool Stream { get; init; }
    public bool IncludeUsage { get; init; }
    public bool CachePrompt { get; init; } = true;
    public Grammar? Grammar { get; init; }
}

/// <summary>Reads OpenAI-style request bodies with validation; problems become 400 errors.</summary>
internal static class OpenAiRequest
{
    public static GenerationRequest ParseChat(JsonElement body, Engine engine, DirectLlmServerOptions options, long maxPromptBytes = long.MaxValue)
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
            Messages = messages,
            Tools = tools,
            Choice = choice,
            ParallelToolCalls = GetBool(body, "parallel_tool_calls") ?? true,
            EnableThinking = thinkingSet,
            ReasoningEffort = effort,
            PreserveThinking = preserveThinking,
            Knobs = ReadKnobs(body),
        };
    }

    /// <summary>A generation request from a chat in any of the APIs: the template, thinking and tools settled for the
    /// engine's model family, the prompt tokenized, the sampling knobs applied over the presets.</summary>
    /// <param name="promptOnly">Only render and tokenize the prompt (for counting): no context or knob checks.</param>
    internal static GenerationRequest BuildChat(ChatInput input, Engine engine, DirectLlmServerOptions options, long maxPromptBytes = long.MaxValue,
        bool promptOnly = false)
    {
        IReadOnlyList<ChatMessage> messages = input.Messages;
        if (messages.Count == 0)
        {
            throw ApiException.BadRequest("'messages' must not be empty", input.MessagesParam);
        }
        List<JsonNode> tools = [.. input.Tools];
        ToolChoice choice = input.Choice;
        if (choice.Mode == ToolChoiceMode.Required && tools.Count == 0)
        {
            throw ApiException.BadRequest("'tool_choice' requires a tool but there are no 'tools'", "tool_choice");
        }
        if (choice.Mode == ToolChoiceMode.Named && !tools.Any(t => ToolName(t) == choice.Name))
        {
            throw ApiException.BadRequest($"'tool_choice' names the function '{choice.Name}', which is not in 'tools'", "tool_choice");
        }
        // tool_choice none: the model is not told about the tools at all (as ds4 does), so it cannot call them.
        if (choice.Mode == ToolChoiceMode.None)
        {
            tools = [];
        }

        long bytes = messages.Sum(m => (long)Encoding.UTF8.GetByteCount(m.Content) + m.Role.Length + 16 +
                                       Encoding.UTF8.GetByteCount(m.ReasoningContent ?? "") +
                                       m.ToolCalls.Sum(c => (long)Encoding.UTF8.GetByteCount(c.Arguments) + c.Name.Length)) +
                     tools.Sum(t => (long)Encoding.UTF8.GetByteCount(t.ToJsonString()));
        if (bytes > maxPromptBytes)
        {
            throw TooLong(engine.ContextSize);
        }
        string? effort = input.ReasoningEffort;
        bool? thinkingSet = input.EnableThinking;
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
            throw ApiException.BadRequest(e.Message, input.EffortParam);
        }
        bool thinking = settled != "off";
        ChatTemplateKind kind = engine.ChatTemplateKind;
        // Qwen4's template also takes preserve_thinking (default true).
        bool preserveThinking = kind != ChatTemplateKind.Qwen4 || (input.PreserveThinking ?? true);
        var templateOptions = new ChatTemplateOptions
        {
            Kind = kind, EnableThinking = thinking, ReasoningEffort = kind == ChatTemplateKind.Qwen4 ? settled : null, Tools = tools,
            PreserveThinking = preserveThinking,
        };
        List<int> prompt = EncodeChat(messages, templateOptions, engine.Tokenizer, engine, out string generationPrompt,
            out Model.PromptMedia? media);
        // Only the generation prompt (template text after the last message) can open a think block for the output.
        int open = generationPrompt.LastIndexOf(ThinkParser.OpenTag, StringComparison.Ordinal);
        bool startInReasoning = open >= 0 && open > generationPrompt.LastIndexOf(ThinkParser.CloseTag, StringComparison.Ordinal);

        if (promptOnly)
        {
            return new GenerationRequest { Prompt = prompt, Media = media, Sampling = new SamplingOptions(), MaxTokens = 0 };
        }
        ToolOutput? toolOutput = tools.Count == 0 ? null : MakeToolOutput(input.ParallelToolCalls, kind, tools, choice, engine.Tokenizer);
        // The family's preset for this request's thinking mode, under the server's defaults, under the request's fields.
        SamplingOptions baseSampling = options.Sampling.Apply(engine.Architecture.DefaultSampling(thinking));
        GenerationRequest req = ApplyKnobs(input.Knobs, engine, prompt, baseSampling);
        if (req.Grammar != null && toolOutput != null)
        {
            throw ApiException.BadRequest($"'{input.FormatParam}' with a JSON schema cannot be combined with 'tools' (use tool_choice \"none\")", input.FormatParam);
        }
        return req with
        {
            ParseThinking = true, StartInReasoning = startInReasoning, Thinking = thinking, Tools = toolOutput, Media = media,
        };
    }

    internal enum ToolChoiceMode
    {
        Auto,
        None,
        Required,
        Named,
    }

    internal readonly record struct ToolChoice(ToolChoiceMode Mode, string? Name = null);

    /// <summary>The tool definitions: OpenAI's <c>{"type": "function", "function": {"name": ..., ...}}</c>.</summary>
    internal static List<JsonNode> ParseTools(JsonElement body)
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

    internal static string ToolName(JsonNode tool) => (string)tool["function"]!["name"]!;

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
    private static ToolOutput MakeToolOutput(bool parallel, ChatTemplateKind kind, List<JsonNode> tools, ToolChoice choice, BpeTokenizer tok)
    {
        ToolCallSyntax syntax = ToolCallParser.SyntaxFor(kind)
            ?? throw ApiException.BadRequest($"Tool calls are not supported for the {kind} chat template", "tools");
        string? forced = choice.Mode switch
        {
            ToolChoiceMode.Required => "\n",
            ToolChoiceMode.Named when syntax == ToolCallSyntax.Xml => $"\n<function={choice.Name}>\n",
            ToolChoiceMode.Named => $"\n{{\"name\": \"{choice.Name}\", \"arguments\": ",
            _ => null,
        };
        // What the template puts between a closed think block and the calls.
        string afterThink = kind switch
        {
            ChatTemplateKind.Qwen4 => "",
            ChatTemplateKind.Granite => "\n",
            _ => "\n\n",
        };
        return new ToolOutput
        {
            Syntax = syntax,
            Schemas = new ToolSchemas(tools),
            Parallel = parallel,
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
        return ApplyKnobs(ReadKnobs(body), engine, prompt, options.Sampling.Apply(engine.Architecture.DefaultSampling(thinking: false)));
    }

    private static ApiException TooLong(int ctx) =>
        ApiException.BadRequest($"The prompt is longer than the context size ({ctx} tokens)", "messages", "context_length_exceeded");

    /// <summary>Tokenizes a chat with the model's template (<see cref="ChatTemplate.RenderSegments"/>): control tokens
    /// written inside message contents are not parsed (so content cannot inject &lt;|im_end|&gt; / &lt;|im_start|&gt;);
    /// the template's own tags are. Without such text in the data the ids are those of the whole rendered text.
    /// Template errors become 400s.</summary>
    internal static List<int> EncodeChat(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options, BpeTokenizer tok, out string generationPrompt) =>
        EncodeChat(messages, options, tok, null, out generationPrompt, out _);

    /// <summary><see cref="EncodeChat(IReadOnlyList{ChatMessage}, ChatTemplateOptions, BpeTokenizer, out string)"/>
    /// with images: each becomes its tokens (<see cref="Engine.TokenizePrompt"/>), placed by
    /// <paramref name="media"/>. A model without a vision encoder answers 400.</summary>
    internal static List<int> EncodeChat(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options, BpeTokenizer tok,
        Engine? engine, out string generationPrompt, out Model.PromptMedia? media)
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
        catch (NotSupportedException e)
        {
            throw ApiException.BadRequest(e.Message, "messages");
        }
        generationPrompt = ChatTemplate.GenerationPrompt(options.EnableThinking, options.Kind, options.ReasoningEffort);
        media = null;
        if (!segments.Any(s => s.Image is not null))
        {
            return ChatTemplate.Tokenize(tok, segments);
        }
        if (engine?.Vision is null)
        {
            throw ApiException.BadRequest("The model takes no images: the server has no vision encoder (dllm serve --mmproj)", "messages");
        }
        Model.Prompt prompt = engine.TokenizePrompt(segments);
        media = prompt.Media;
        return [.. prompt];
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

    /// <summary>The sampling, length and streaming fields of an OpenAI request (chat or text completion).</summary>
    internal static Knobs ReadKnobs(JsonElement body)
    {
        bool includeUsage = false;
        if (body.TryGetProperty("stream_options", out JsonElement so) && so.ValueKind == JsonValueKind.Object)
        {
            includeUsage = GetBool(so, "include_usage") ?? false;
        }
        return new Knobs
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
            Stop = ParseStop(body, "stop"),
            Stream = GetBool(body, "stream") ?? false,
            IncludeUsage = includeUsage,
            CachePrompt = GetBool(body, "cache_prompt") ?? true,
            Grammar = ParseResponseFormat(body),
        };
    }

    /// <summary>Checks the knobs and applies them over the preset <paramref name="s"/>.</summary>
    internal static GenerationRequest ApplyKnobs(Knobs k, Engine engine, List<int> prompt, SamplingOptions s)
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
        if (k.Temperature is < 0 or > 2)
        {
            throw ApiException.BadRequest("'temperature' must be between 0 and 2", "temperature");
        }
        if (k.TopP is < 0 or > 1)
        {
            throw ApiException.BadRequest("'top_p' must be between 0 and 1", "top_p");
        }
        if (k.MinP is < 0 or > 1)
        {
            throw ApiException.BadRequest("'min_p' must be between 0 and 1", "min_p");
        }
        if (k.PresencePenalty is < -2 or > 2 || k.FrequencyPenalty is < -2 or > 2)
        {
            throw ApiException.BadRequest("Penalties must be between -2 and 2", k.PresencePenalty is < -2 or > 2 ? "presence_penalty" : "frequency_penalty");
        }
        if (k.RepeatPenalty is <= 0)
        {
            throw ApiException.BadRequest("'repeat_penalty' must be positive", "repeat_penalty");
        }
        if (k.RepeatLastN is < -1)
        {
            throw ApiException.BadRequest("'repeat_last_n' must be -1 (whole context), 0 (off) or positive", "repeat_last_n");
        }
        if (k.MaxTokens is < 1)
        {
            throw ApiException.BadRequest($"'{k.MaxTokensParam}' must be at least 1", k.MaxTokensParam);
        }
        // llama.cpp convention: a negative seed (-1) asks for a random one.
        bool randomSeed = k.Seed is < 0;

        SamplingOptions sampling = s with
        {
            Temperature = k.Temperature ?? s.Temperature,
            TopP = k.TopP ?? s.TopP,
            TopK = k.TopK ?? s.TopK,
            MinP = k.MinP ?? s.MinP,
            PresencePenalty = k.PresencePenalty ?? s.PresencePenalty,
            FrequencyPenalty = k.FrequencyPenalty ?? s.FrequencyPenalty,
            RepeatPenalty = k.RepeatPenalty ?? s.RepeatPenalty,
            // -1 means the whole context (llama.cpp); spelled out because the sampler's window arithmetic expects a size.
            PenaltyLastN = k.RepeatLastN is -1 ? ctx : k.RepeatLastN ?? s.PenaltyLastN,
            Seed = randomSeed ? null : k.Seed ?? s.Seed,
        };

        int room = ctx - prompt.Count;
        return new GenerationRequest
        {
            Prompt = prompt,
            Sampling = sampling,
            MaxTokens = Math.Min(k.MaxTokens ?? room, room),
            Stop = k.Stop,
            Stream = k.Stream,
            IncludeUsage = k.IncludeUsage,
            CachePrompt = k.CachePrompt,
            Grammar = k.Grammar,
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
            "tool" => "tool",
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
