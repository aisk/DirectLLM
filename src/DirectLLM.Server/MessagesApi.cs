using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Hosting.Chat;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;
using Microsoft.AspNetCore.Http;
using static DirectLLM.Server.OpenAiRequest;

namespace DirectLLM.Server;

/// <summary>Reads Anthropic Messages API requests (<c>/v1/messages</c>) into the neutral chat form.</summary>
internal static class MessagesRequest
{
    /// <param name="countOnly">For count_tokens: max_tokens is not needed.</param>
    /// <summary>The Messages names of the fields a chat error reports.</summary>
    private static readonly ChatFieldNames Names = new() { Effort = "thinking", Format = "output_format" };

    /// <param name="vision">The model reads images: the images of tool results go to it (else each is a placeholder).</param>
    public static ChatInput Parse(JsonElement body, bool countOnly = false, ImageInput? images = null, bool vision = false)
    {
        RequireObject(body);
        var messages = new List<ChatMessage>();
        if (body.TryGetProperty("system", out JsonElement system) && system.ValueKind != JsonValueKind.Null)
        {
            messages.Add(ChatMessage.System(Text(system, "system")));
        }
        if (!body.TryGetProperty("messages", out JsonElement msgs) || msgs.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'messages' must be an array", "messages");
        }
        int i = 0;
        foreach (JsonElement m in msgs.EnumerateArray())
        {
            Message(m, $"messages[{i++}]", messages, images ?? ImageInput.DataOnly, vision);
        }
        messages = FoldSystem(messages);

        List<JsonNode> tools = Tools(body);
        (ToolChoice choice, bool parallel) = Choice(body);
        (bool? thinking, string? effort) = Thinking(body);
        Grammar? grammar = null;
        if (body.TryGetProperty("output_format", out JsonElement of) && of.ValueKind == JsonValueKind.Object)
        {
            grammar = FormatGrammar(GetString(of, "type") ?? "json_schema", of.TryGetProperty("schema", out JsonElement s) ? s : null, "output_format");
        }
        int? maxTokens = GetInt(body, "max_tokens");
        if (maxTokens is null && !countOnly)
        {
            throw ApiException.BadRequest("'max_tokens' is required", "max_tokens");
        }
        return new ChatInput
        {
            Turn = new ChatTurn
            {
                Messages = messages,
                Tools = tools,
                Choice = choice,
                ParallelToolCalls = parallel,
                EnableThinking = thinking,
                ReasoningEffort = effort,
                Knobs = new GenerationKnobs
                {
                    Temperature = GetFloat(body, "temperature"),
                    TopP = GetFloat(body, "top_p"),
                    TopK = GetInt(body, "top_k"),
                    MaxTokens = maxTokens,
                    Stop = ParseStop(body, "stop_sequences"),
                    Grammar = grammar,
                },
            },
            Stream = ReadStream(body),
            Names = Names,
        };
    }

    /// <summary>A system field or a tool result: a string, or text blocks.</summary>
    private static string Text(JsonElement c, string param)
    {
        switch (c.ValueKind)
        {
            case JsonValueKind.String:
                return c.GetString()!;
            case JsonValueKind.Null:
                return "";
            case JsonValueKind.Array:
                var sb = new StringBuilder();
                foreach (JsonElement block in c.EnumerateArray())
                {
                    if (block.ValueKind != JsonValueKind.Object || GetString(block, "type") != "text")
                    {
                        throw ApiException.BadRequest($"{param}: only text blocks are supported here", param);
                    }
                    sb.Append(GetString(block, "text"));
                }
                return sb.ToString();
            default:
                throw ApiException.BadRequest($"{param} must be a string or an array of text blocks", param);
        }
    }

    /// <summary>One message: user turns give text and tool results (each a tool message), assistant turns text,
    /// thinking (the reasoning) and tool_use blocks (the calls).</summary>
    /// <summary>A <c>system</c> message inside <c>messages</c> (Claude Code sends them, though the API has none) is
    /// kept as one and placed by <see cref="FoldSystem"/>.</summary>
    private static void Message(JsonElement m, string param, List<ChatMessage> messages, ImageInput images, bool vision)
    {
        if (m.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest($"{param} must be an object", param);
        }
        string role = GetString(m, "role") switch
        {
            "user" => "user",
            "assistant" => "assistant",
            "system" => "system",
            var other => throw ApiException.BadRequest($"{param}.role '{other}' is not supported (user, assistant, system)", param),
        };
        if (!m.TryGetProperty("content", out JsonElement content))
        {
            throw ApiException.BadRequest($"{param}.content is required", param);
        }
        if (role == "system")
        {
            messages.Add(ChatMessage.System(Text(content, $"{param}.content")));
            return;
        }
        if (content.ValueKind == JsonValueKind.String)
        {
            messages.Add(new ChatMessage(role, content.GetString()!));
            return;
        }
        if (content.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest($"{param}.content must be a string or an array of content blocks", param);
        }
        var text = new StringBuilder();
        var parts = new List<ChatPart>();
        var reasoning = new StringBuilder();
        var calls = new List<ToolCall>();
        var toolImages = new List<ChatPart>(); // the images of this turn's tool results, after them
        foreach (JsonElement block in content.EnumerateArray())
        {
            string? type = block.ValueKind == JsonValueKind.Object ? GetString(block, "type") : null;
            switch (role, type)
            {
                case (_, "text"):
                    text.Append(GetString(block, "text"));
                    parts.Add(ChatPart.FromText(GetString(block, "text") ?? ""));
                    break;
                case ("user", "image"):
                    parts.Add(ChatPart.FromImage(Image(block, param, images)));
                    break;
                case ("user", "document"):
                    string document = Document(block);
                    text.Append(document);
                    parts.Add(ChatPart.FromText(document));
                    break;
                case ("user", "tool_result"):
                    if (text.Length > 0 || parts.Any(p => p.Image is not null))
                    {
                        messages.Add(WithParts("user", text.ToString(), parts, param));
                        text.Clear();
                        parts.Clear();
                    }
                    string result = block.TryGetProperty("content", out JsonElement rc)
                        ? ToolResult(rc, $"{param}.content.tool_result", images, vision, toolImages)
                        : "";
                    if (GetBool(block, "is_error") == true)
                    {
                        result = "Error: " + result;
                    }
                    messages.Add(ChatMessage.Tool(result, GetString(block, "tool_use_id")));
                    break;
                case ("assistant", "thinking"):
                    reasoning.Append(GetString(block, "thinking"));
                    break;
                case ("assistant", "redacted_thinking"):
                    break;
                case ("assistant", "server_tool_use" or "web_search_tool_result" or "web_fetch_tool_result" or "code_execution_tool_result"):
                    // The calls and results of server tools, which this server never makes (Tools leaves them out).
                    break;
                case ("assistant", "tool_use"):
                    string name = GetString(block, "name") ?? throw ApiException.BadRequest($"{param}: tool_use needs a name", param);
                    string input = block.TryGetProperty("input", out JsonElement inp) && inp.ValueKind == JsonValueKind.Object ? inp.GetRawText() : "{}";
                    calls.Add(new ToolCall(name, input, GetString(block, "id")));
                    break;
                default:
                    throw ApiException.BadRequest($"{param}: content blocks of type '{type}' are not supported in {role} messages", param);
            }
        }
        parts.AddRange(toolImages);
        if (role == "assistant")
        {
            messages.Add(new ChatMessage("assistant", text.ToString(), reasoning.Length > 0 ? reasoning.ToString() : null) { ToolCalls = calls });
        }
        else if (text.Length > 0 || parts.Any(p => p.Image is not null) || messages.Count == 0 || messages[^1].Role != "tool")
        {
            messages.Add(WithParts("user", text.ToString(), parts, param));
        }
    }

    /// <summary>The content of a tool_result: a string, or blocks. Text blocks are the result's text; images go to
    /// <paramref name="toolImages"/> when the model reads images (they follow the tool results in a user message),
    /// else they are a placeholder; documents are their text or a placeholder (<see cref="Document"/>); other blocks
    /// are a placeholder naming them.</summary>
    private static string ToolResult(JsonElement c, string param, ImageInput images, bool vision, List<ChatPart> toolImages)
    {
        if (c.ValueKind != JsonValueKind.Array)
        {
            return Text(c, param);
        }
        var sb = new StringBuilder();
        foreach (JsonElement block in c.EnumerateArray())
        {
            switch (block.ValueKind == JsonValueKind.Object ? GetString(block, "type") : null)
            {
                case "text":
                    sb.Append(GetString(block, "text"));
                    break;
                case "image" when vision:
                    toolImages.Add(ChatPart.FromImage(Image(block, param, images)));
                    sb.Append("[image: shown after the tool results]");
                    break;
                case "image":
                    sb.Append("[image: the model cannot see images]");
                    break;
                case "document":
                    sb.Append(Document(block));
                    break;
                case "tool_reference":
                    sb.Append($"[tool: {GetString(block, "tool_name")}]");
                    break;
                case "search_result":
                    sb.Append(GetString(block, "title")).Append('\n');
                    if (block.TryGetProperty("content", out JsonElement sc))
                    {
                        sb.Append(ToolResult(sc, param, images, vision, toolImages));
                    }
                    break;
                case var other:
                    sb.Append($"[{other ?? "unknown"} block]");
                    break;
            }
        }
        return sb.ToString();
    }

    /// <summary>A document block: the text of a plain-text source (<c>{"type": "text", "data"}</c>) or of a
    /// <c>content</c> source; otherwise (a PDF in base64, a URL, a file id) a placeholder naming it, since the server
    /// reads no PDFs.</summary>
    private static string Document(JsonElement block)
    {
        string? title = GetString(block, "title");
        string head = title is null ? "" : $"{title}\n";
        if (block.TryGetProperty("source", out JsonElement source) && source.ValueKind == JsonValueKind.Object)
        {
            switch (GetString(source, "type"))
            {
                case "text":
                    return head + GetString(source, "data");
                case "content" when source.TryGetProperty("content", out JsonElement content):
                    return head + (content.ValueKind == JsonValueKind.String ? content.GetString()
                        : content.ValueKind == JsonValueKind.Array
                            ? string.Concat(content.EnumerateArray().Where(b => b.ValueKind == JsonValueKind.Object).Select(b => GetString(b, "text")))
                            : "");
                case var type:
                    string what = GetString(source, "media_type") ?? type ?? "unknown";
                    return $"[document{(title is null ? "" : $" '{title}'")}: {what}, which this server cannot read]";
            }
        }
        return "[document]";
    }

    /// <summary>An image block: <c>{"type": "image", "source": {"type": "base64", "media_type", "data"}}</c>, or a
    /// <c>url</c> source.</summary>
    private static Vision.ImageData Image(JsonElement block, string param, ImageInput images)
    {
        if (!block.TryGetProperty("source", out JsonElement source) || source.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest($"{param}: an image block needs a source", param);
        }
        return GetString(source, "type") switch
        {
            "base64" => ImageInput.Base64(GetString(source, "data") ?? "", $"{param}.source"),
            "url" => images.Load(GetString(source, "url") ?? "", $"{param}.source"),
            var other => throw ApiException.BadRequest($"{param}: image sources of type '{other}' are not supported (base64, url)", param),
        };
    }

    /// <summary>Client tools <c>{"name", "description", "input_schema"}</c> in the chat shape. Server tools and
    /// Anthropic-defined tools (a versioned <c>type</c> such as <c>web_search_20250305</c> or
    /// <c>text_editor_20250728</c>) are left out: the server cannot run the former and has no schema for the latter.
    /// The request is answered with the rest, as llama.cpp's server does with the Responses tools it cannot run.</summary>
    private static List<JsonNode> Tools(JsonElement body)
    {
        var list = new List<JsonNode>();
        foreach (JsonElement t in ToolArray(body))
        {
            if (t.ValueKind != JsonValueKind.Object)
            {
                throw ApiException.BadRequest("Each tool must be an object ({\"name\", \"description\", \"input_schema\"})", "tools");
            }
            if (GetString(t, "type") is not (null or "custom"))
            {
                continue;
            }
            if (GetString(t, "name") is not { Length: > 0 } name)
            {
                throw ApiException.BadRequest("tools.name must be a non-empty string", "tools");
            }
            list.Add(ChatTool(t, name, "input_schema"));
        }
        return list;
    }

    /// <summary>tool_choice <c>{"type": "auto" | "any" | "tool" | "none", "name", "disable_parallel_tool_use"}</c>.</summary>
    private static (ToolChoice, bool Parallel) Choice(JsonElement body)
    {
        if (!body.TryGetProperty("tool_choice", out JsonElement tc) || tc.ValueKind == JsonValueKind.Null)
        {
            return (new ToolChoice(ToolChoiceMode.Auto), true);
        }
        if (tc.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest("'tool_choice' must be an object with a 'type'", "tool_choice");
        }
        bool parallel = GetBool(tc, "disable_parallel_tool_use") != true;
        ToolChoice choice = GetString(tc, "type") switch
        {
            "auto" => new ToolChoice(ToolChoiceMode.Auto),
            "any" => new ToolChoice(ToolChoiceMode.Required),
            "none" => new ToolChoice(ToolChoiceMode.None),
            "tool" => new ToolChoice(ToolChoiceMode.Named, GetString(tc, "name") ?? throw ApiException.BadRequest("tool_choice.name is required", "tool_choice")),
            _ => throw ApiException.BadRequest("'tool_choice.type' must be auto, any, tool or none", "tool_choice"),
        };
        return (choice, parallel);
    }

    /// <summary><c>thinking</c>: enabled (with budget_tokens: under 4096 low, under 16384 high, else xhigh; only Qwen4
    /// has levels), disabled or absent (off, as on Anthropic's API), adaptive (the server's default). Claude Code
    /// sends <c>adaptive</c> on its main requests and nothing on its background ones (the session title, the auto-mode
    /// classifier), which a thinking model would otherwise think about for thousands of tokens.</summary>
    private static (bool? Thinking, string? Effort) Thinking(JsonElement body)
    {
        if (!body.TryGetProperty("thinking", out JsonElement t) || t.ValueKind == JsonValueKind.Null)
        {
            return (false, null);
        }
        if (t.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest("'thinking' must be an object", "thinking");
        }
        switch (GetString(t, "type"))
        {
            case "disabled":
                return (false, null);
            case "adaptive":
                return (null, null);
            case "enabled":
                int? budget = GetInt(t, "budget_tokens");
                return (true, budget switch { null => null, < 4096 => "low", < 16384 => "high", _ => "xhigh" });
            default:
                throw ApiException.BadRequest("'thinking.type' must be enabled, disabled or adaptive", "thinking");
        }
    }
}

/// <summary>Writes <c>/v1/messages</c> replies: a message with thinking, text and tool_use blocks, or its event
/// stream (message_start, content_block_start / _delta / _stop per block, message_delta, message_stop).</summary>
internal sealed class MessagesWriter(HttpContext ctx, string model, int promptTokens) : ReplyWriter(ctx, model)
{
    private readonly string _id = "msg_" + Ids.Random();
    private int _index = -1;
    private string? _open; // the open block's type

    /// <summary>Tool call ids in Anthropic's spelling.</summary>
    private static string ToolUseId(string id) => id.StartsWith("call_", StringComparison.Ordinal) ? "toolu_" + id[5..] : id;

    private static JsonNode Input(string arguments)
    {
        try
        {
            return JsonNode.Parse(arguments) as JsonObject ?? new JsonObject();
        }
        catch (JsonException)
        {
            return new JsonObject();
        }
    }

    /// <summary>The stop reason. A reply that filled the context before its <c>max_tokens</c> ends with
    /// <c>model_context_window_exceeded</c>: Anthropic accepts a prompt plus <c>max_tokens</c> beyond the context window
    /// (Claude 4.5 and later) and says so when the generation reaches the window's end.</summary>
    private static string StopReason(ChatReply r) =>
        r.FinishReason == "tool_calls" ? "tool_use"
        : r.FinishReason == "length" && r.ContextFull ? "model_context_window_exceeded"
        : r.FinishReason == "length" ? "max_tokens"
        : r.StopSequence is not null ? "stop_sequence"
        : "end_turn";

    private static JsonObject Usage(GenerationStats s) => new()
    {
        ["input_tokens"] = s.PromptTokens - s.ReusedTokens,
        ["cache_creation_input_tokens"] = 0,
        ["cache_read_input_tokens"] = s.ReusedTokens,
        ["output_tokens"] = s.GeneratedTokens,
    };

    public override JsonNode Response(ChatReply result)
    {
        var content = new JsonArray();
        if (result.Reasoning.Length > 0)
        {
            content.Add(new JsonObject { ["type"] = "thinking", ["thinking"] = result.Reasoning, ["signature"] = "" });
        }
        if (result.Content.Length > 0)
        {
            content.Add(new JsonObject { ["type"] = "text", ["text"] = result.Content });
        }
        foreach (ParsedToolCall c in result.ToolCalls)
        {
            content.Add(new JsonObject { ["type"] = "tool_use", ["id"] = ToolUseId(c.Id), ["name"] = c.Name, ["input"] = Input(c.Arguments) });
        }
        return new JsonObject
        {
            ["id"] = _id,
            ["type"] = "message",
            ["role"] = "assistant",
            ["model"] = Model,
            ["content"] = content,
            ["stop_reason"] = StopReason(result),
            ["stop_sequence"] = result.StopSequence,
            ["usage"] = Usage(result.Stats),
            ["timings"] = Timings(result.Stats),
        };
    }

    private Task Event(string type, JsonObject data, CancellationToken ct)
    {
        var payload = new JsonObject { ["type"] = type };
        foreach (var (key, value) in data)
        {
            payload[key] = value?.DeepClone();
        }
        return WriteData(payload, ct, type);
    }

    public override async Task BeginAsync(CancellationToken ct)
    {
        await Event("message_start", new JsonObject
        {
            ["message"] = new JsonObject
            {
                ["id"] = _id,
                ["type"] = "message",
                ["role"] = "assistant",
                ["model"] = Model,
                ["content"] = new JsonArray(),
                ["stop_reason"] = null,
                ["stop_sequence"] = null,
                ["usage"] = new JsonObject { ["input_tokens"] = promptTokens, ["output_tokens"] = 0 },
            },
        }, ct);
        await Event("ping", new JsonObject(), ct);
    }

    private async Task Open(string type, JsonObject block, CancellationToken ct)
    {
        await Close(ct);
        _index++;
        _open = type;
        await Event("content_block_start", new JsonObject { ["index"] = _index, ["content_block"] = block }, ct);
    }

    private async Task Close(CancellationToken ct)
    {
        if (_open is null)
        {
            return;
        }
        if (_open == "thinking")
        {
            // Clients expect a signature before a thinking block ends; a local model has none to give.
            await Event("content_block_delta", new JsonObject
            {
                ["index"] = _index, ["delta"] = new JsonObject { ["type"] = "signature_delta", ["signature"] = "" },
            }, ct);
        }
        await Event("content_block_stop", new JsonObject { ["index"] = _index }, ct);
        _open = null;
    }

    public override async ValueTask DeltaAsync(TextDelta d, CancellationToken ct)
    {
        JsonObject delta;
        if (d.ToolCall is { } call)
        {
            if (call.Id is not null)
            {
                await Open("tool_use", new JsonObject
                {
                    ["type"] = "tool_use", ["id"] = ToolUseId(call.Id), ["name"] = call.Name, ["input"] = new JsonObject(),
                }, ct);
            }
            if (call.Arguments.Length == 0 || _open != "tool_use")
            {
                return;
            }
            delta = new JsonObject { ["type"] = "input_json_delta", ["partial_json"] = call.Arguments };
        }
        else if (d.IsReasoning)
        {
            if (_open != "thinking")
            {
                await Open("thinking", new JsonObject { ["type"] = "thinking", ["thinking"] = "", ["signature"] = "" }, ct);
            }
            delta = new JsonObject { ["type"] = "thinking_delta", ["thinking"] = d.Text };
        }
        else
        {
            if (_open != "text")
            {
                await Open("text", new JsonObject { ["type"] = "text", ["text"] = "" }, ct);
            }
            delta = new JsonObject { ["type"] = "text_delta", ["text"] = d.Text };
        }
        await Event("content_block_delta", new JsonObject { ["index"] = _index, ["delta"] = delta }, ct);
    }

    public override async Task EndAsync(ChatReply result, CancellationToken ct)
    {
        await Close(ct);
        JsonObject usage = Usage(result.Stats);
        await Event("message_delta", new JsonObject
        {
            ["delta"] = new JsonObject { ["stop_reason"] = StopReason(result), ["stop_sequence"] = result.StopSequence },
            ["usage"] = usage,
        }, ct);
        await Event("message_stop", new JsonObject(), ct);
    }

    public override Task StreamErrorAsync(ApiException error)
    {
        JsonObject body = error.ToAnthropicJson();
        return WriteData(body, CancellationToken.None, "error");
    }
}
