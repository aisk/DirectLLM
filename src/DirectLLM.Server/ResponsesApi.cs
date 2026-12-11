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

/// <summary>A stored response of <c>/v1/responses</c>: the conversation it ends (without its instructions, which a
/// follow-up does not inherit) and the response object.</summary>
internal sealed record StoredResponse(IReadOnlyList<ChatMessage> Conversation, JsonObject Response);

/// <summary>The responses kept for <c>previous_response_id</c> and <c>GET /v1/responses/{id}</c>: the most recent
/// ones, in memory (a restart forgets them). The conversation is re-rendered for a follow-up, and the session's KV
/// prefix cache makes the shared part free when it is still cached.</summary>
internal sealed class ResponseStore(int capacity)
{
    private readonly Dictionary<string, LinkedListNode<(string Id, StoredResponse Value)>> _map = new(StringComparer.Ordinal);
    private readonly LinkedList<(string Id, StoredResponse Value)> _order = new();
    private readonly Lock _lock = new();

    public void Add(string id, StoredResponse value)
    {
        lock (_lock)
        {
            if (_map.Remove(id, out var old))
            {
                _order.Remove(old);
            }
            _map[id] = _order.AddLast((id, value));
            while (_map.Count > capacity)
            {
                _map.Remove(_order.First!.Value.Id);
                _order.RemoveFirst();
            }
        }
    }

    public StoredResponse? Get(string id)
    {
        lock (_lock)
        {
            return _map.TryGetValue(id, out var node) ? node.Value.Value : null;
        }
    }

    public bool Remove(string id)
    {
        lock (_lock)
        {
            if (!_map.Remove(id, out var node))
            {
                return false;
            }
            _order.Remove(node);
            return true;
        }
    }
}

/// <summary>A parsed <c>/v1/responses</c> request: the chat it becomes, the conversation to store, and the request
/// fields the response object echoes.</summary>
internal sealed record ResponsesRequest
{
    /// <summary>The Responses names of the fields a chat error reports.</summary>
    private static readonly ChatFieldNames Names = new()
    {
        Messages = "input", Effort = "reasoning.effort", Format = "text.format", MaxTokens = "max_output_tokens",
    };

    public required ChatInput Chat { get; init; }

    /// <summary>The conversation before this reply, without the instructions.</summary>
    public required List<ChatMessage> History { get; init; }
    public string? Instructions { get; init; }
    public string? PreviousResponseId { get; init; }
    public bool Store { get; init; } = true;

    /// <summary>The reasoning goes out as a summary (reasoning.summary set) instead of reasoning text.</summary>
    public bool Summary { get; init; }
    public required JsonObject Echo { get; init; }

    /// <summary>OpenAI's reasoning efforts mapped to the server's levels.</summary>
    private static string? Effort(string? effort) => effort switch
    {
        null => null,
        "none" => "off",
        "minimal" or "low" => "low",
        "medium" or "high" => "high",
        "xhigh" => "xhigh",
        _ => throw ApiException.BadRequest("'reasoning.effort' must be none, minimal, low, medium, high or xhigh", "reasoning.effort"),
    };

    public static ResponsesRequest Parse(JsonElement body, ResponseStore store, ImageInput? images = null)
    {
        RequireObject(body);
        if (GetBool(body, "background") == true)
        {
            throw ApiException.BadRequest("'background' responses are not supported", "background");
        }
        foreach (string field in new[] { "conversation", "prompt" })
        {
            if (!IsEmpty(body, field))
            {
                throw ApiException.BadRequest($"'{field}' is not supported", field);
            }
        }
        string? previousId = GetString(body, "previous_response_id");
        var history = new List<ChatMessage>();
        if (previousId is not null)
        {
            StoredResponse previous = store.Get(previousId)
                ?? throw new ApiException(400, $"Previous response with id '{previousId}' not found.", "invalid_request_error",
                    "previous_response_not_found", "previous_response_id");
            history.AddRange(previous.Conversation);
        }
        if (!body.TryGetProperty("input", out JsonElement input))
        {
            throw ApiException.BadRequest("'input' is required", "input");
        }
        history.AddRange(Input(input, images ?? ImageInput.DataOnly));
        string? instructions = GetString(body, "instructions");
        List<ChatMessage> messages = instructions is null ? history : [ChatMessage.System(instructions), .. history];

        (List<JsonNode> tools, JsonNode? toolsEcho) = Tools(body);
        ToolChoice choice = Choice(body);
        string? effort = null;
        bool summary = false;
        if (body.TryGetProperty("reasoning", out JsonElement reasoning) && reasoning.ValueKind == JsonValueKind.Object)
        {
            effort = Effort(GetString(reasoning, "effort"));
            summary = GetString(reasoning, "summary") is "auto" or "concise" or "detailed";
        }
        Grammar? grammar = null;
        JsonNode format = new JsonObject { ["type"] = "text" };
        if (body.TryGetProperty("text", out JsonElement text) && text.ValueKind == JsonValueKind.Object &&
            text.TryGetProperty("format", out JsonElement f) && f.ValueKind == JsonValueKind.Object)
        {
            string type = GetString(f, "type") ?? "text";
            grammar = FormatGrammar(type, f.TryGetProperty("schema", out JsonElement schema) ? schema : null, "text.format");
            format = JsonNode.Parse(f.GetRawText())!;
        }
        var knobs = new GenerationKnobs
        {
            Temperature = GetFloat(body, "temperature"),
            TopP = GetFloat(body, "top_p"),
            TopK = GetInt(body, "top_k"),
            MinP = GetFloat(body, "min_p"),
            Seed = GetInt(body, "seed"),
            MaxTokens = GetInt(body, "max_output_tokens"),
            Grammar = grammar,
        };
        bool parallel = GetBool(body, "parallel_tool_calls") ?? true;
        var echo = new JsonObject
        {
            ["instructions"] = instructions,
            ["max_output_tokens"] = knobs.MaxTokens,
            ["parallel_tool_calls"] = parallel,
            ["previous_response_id"] = previousId,
            ["reasoning"] = new JsonObject
            {
                ["effort"] = body.TryGetProperty("reasoning", out JsonElement r) && r.ValueKind == JsonValueKind.Object ? GetString(r, "effort") : null,
                ["summary"] = summary ? GetString(reasoning, "summary") : null,
            },
            ["temperature"] = knobs.Temperature,
            ["text"] = new JsonObject { ["format"] = format },
            ["tool_choice"] = body.TryGetProperty("tool_choice", out JsonElement tc) ? JsonNode.Parse(tc.GetRawText()) : "auto",
            ["tools"] = toolsEcho ?? new JsonArray(),
            ["top_p"] = knobs.TopP,
            ["truncation"] = "disabled",
            ["metadata"] = body.TryGetProperty("metadata", out JsonElement md) && md.ValueKind == JsonValueKind.Object ? JsonNode.Parse(md.GetRawText()) : new JsonObject(),
        };
        return new ResponsesRequest
        {
            Chat = new ChatInput
            {
                Turn = new ChatTurn
                {
                    Messages = messages,
                    Tools = tools,
                    Choice = choice,
                    ParallelToolCalls = parallel,
                    ReasoningEffort = effort,
                    Knobs = knobs,
                },
                Stream = ReadStream(body),
                Names = Names,
            },
            History = history,
            Instructions = instructions,
            PreviousResponseId = previousId,
            Store = GetBool(body, "store") ?? true,
            Summary = summary,
            Echo = echo,
        };
    }

    /// <summary>The input items as chat messages: messages, function calls (joined to the assistant turn before them),
    /// function call outputs, and reasoning (given to the next assistant turn).</summary>
    private static List<ChatMessage> Input(JsonElement input, ImageInput images)
    {
        if (input.ValueKind == JsonValueKind.String)
        {
            return [ChatMessage.User(input.GetString()!)];
        }
        if (input.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'input' must be a string or an array of items", "input");
        }
        var messages = new List<ChatMessage>();
        string? reasoning = null;
        int i = 0;
        foreach (JsonElement item in input.EnumerateArray())
        {
            string param = $"input[{i++}]";
            if (item.ValueKind != JsonValueKind.Object)
            {
                throw ApiException.BadRequest($"{param} must be an object", param);
            }
            string type = GetString(item, "type") ?? (item.TryGetProperty("role", out _) ? "message" : "");
            switch (type)
            {
                case "message":
                {
                    string role = GetString(item, "role") switch
                    {
                        "user" => "user",
                        "assistant" => "assistant",
                        "system" or "developer" => "system",
                        var other => throw ApiException.BadRequest($"{param}.role '{other}' is not supported (user, assistant, system, developer)", param),
                    };
                    string content = "";
                    List<ChatPart>? parts = null;
                    if (item.TryGetProperty("content", out JsonElement c))
                    {
                        if (c.ValueKind == JsonValueKind.Array && role != "assistant")
                        {
                            // input_text and input_image parts.
                            parts = ContentParts(c, $"{param}.content", images);
                            content = string.Concat(parts.Select(p => p.Text));
                        }
                        else
                        {
                            content = Text(c, param);
                        }
                    }
                    if (role == "assistant")
                    {
                        messages.Add(new ChatMessage("assistant", content, reasoning));
                        reasoning = null;
                    }
                    else
                    {
                        messages.Add(WithParts(role, content, parts, param));
                    }
                    break;
                }
                case "function_call":
                {
                    string name = GetString(item, "name") ?? throw ApiException.BadRequest($"{param}.name is required", param);
                    string arguments = GetString(item, "arguments") ?? "{}";
                    var call = new ToolCall(name, arguments, GetString(item, "call_id"));
                    if (reasoning is null && messages.Count > 0 && messages[^1] is { Role: "assistant" } last)
                    {
                        messages[^1] = last with { ToolCalls = [.. last.ToolCalls, call] };
                    }
                    else
                    {
                        messages.Add(new ChatMessage("assistant", "", reasoning) { ToolCalls = [call] });
                        reasoning = null;
                    }
                    break;
                }
                case "function_call_output":
                {
                    string output = item.TryGetProperty("output", out JsonElement o) ? Text(o, param) : "";
                    messages.Add(ChatMessage.Tool(output, GetString(item, "call_id")));
                    break;
                }
                case "reasoning":
                {
                    var sb = new StringBuilder();
                    foreach (string key in new[] { "content", "summary" })
                    {
                        if (sb.Length == 0 && item.TryGetProperty(key, out JsonElement parts) && parts.ValueKind == JsonValueKind.Array)
                        {
                            foreach (JsonElement part in parts.EnumerateArray())
                            {
                                if (part.ValueKind == JsonValueKind.Object && GetString(part, "text") is string t)
                                {
                                    sb.Append(t);
                                }
                            }
                        }
                    }
                    reasoning = sb.ToString();
                    break;
                }
                default:
                    throw ApiException.BadRequest($"{param}: item type '{type}' is not supported (message, function_call, function_call_output, reasoning)", param);
            }
        }
        return messages;
    }

    /// <summary>A content field: a string, or text parts (input_text, output_text, text, refusal).</summary>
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
                foreach (JsonElement part in c.EnumerateArray())
                {
                    string? type = part.ValueKind == JsonValueKind.Object ? GetString(part, "type") : null;
                    if (type is "input_text" or "output_text" or "text")
                    {
                        sb.Append(GetString(part, "text"));
                    }
                    else if (type == "refusal")
                    {
                        sb.Append(GetString(part, "refusal"));
                    }
                    else
                    {
                        throw ApiException.BadRequest($"{param}.content: only text parts are supported, not '{type}'", param);
                    }
                }
                return sb.ToString();
            default:
                throw ApiException.BadRequest($"{param}.content must be a string or an array of text parts", param);
        }
    }

    /// <summary>Function tools <c>{"type": "function", "name", "description", "parameters"}</c> in the chat shape.</summary>
    private static (List<JsonNode> Tools, JsonNode? Echo) Tools(JsonElement body)
    {
        if (!body.TryGetProperty("tools", out JsonElement tools) || tools.ValueKind == JsonValueKind.Null)
        {
            return ([], null);
        }
        if (tools.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'tools' must be an array", "tools");
        }
        var list = new List<JsonNode>();
        foreach (JsonElement t in tools.EnumerateArray())
        {
            if (t.ValueKind != JsonValueKind.Object || GetString(t, "type") != "function")
            {
                throw ApiException.BadRequest("Only function tools ({\"type\": \"function\", \"name\", \"parameters\"}) are supported", "tools");
            }
            if (GetString(t, "name") is not { Length: > 0 } name)
            {
                throw ApiException.BadRequest("tools.name must be a non-empty string", "tools");
            }
            var function = new JsonObject { ["name"] = name };
            if (GetString(t, "description") is string d)
            {
                function["description"] = d;
            }
            if (t.TryGetProperty("parameters", out JsonElement p) && p.ValueKind == JsonValueKind.Object)
            {
                function["parameters"] = JsonNode.Parse(p.GetRawText());
            }
            list.Add(new JsonObject { ["type"] = "function", ["function"] = function });
        }
        return (list, JsonNode.Parse(tools.GetRawText()));
    }

    private static ToolChoice Choice(JsonElement body)
    {
        if (!body.TryGetProperty("tool_choice", out JsonElement tc) || tc.ValueKind == JsonValueKind.Null)
        {
            return new ToolChoice(ToolChoiceMode.Auto);
        }
        if (tc.ValueKind == JsonValueKind.String)
        {
            return tc.GetString() switch
            {
                "auto" => new ToolChoice(ToolChoiceMode.Auto),
                "none" => new ToolChoice(ToolChoiceMode.None),
                "required" => new ToolChoice(ToolChoiceMode.Required),
                _ => throw ApiException.BadRequest("'tool_choice' must be \"auto\", \"none\", \"required\" or {\"type\": \"function\", \"name\": ...}", "tool_choice"),
            };
        }
        if (tc.ValueKind == JsonValueKind.Object && GetString(tc, "type") == "function" && GetString(tc, "name") is string name)
        {
            return new ToolChoice(ToolChoiceMode.Named, name);
        }
        throw ApiException.BadRequest("'tool_choice' must be \"auto\", \"none\", \"required\" or {\"type\": \"function\", \"name\": ...}", "tool_choice");
    }
}

/// <summary>Writes <c>/v1/responses</c> replies: the response object with reasoning, message and function_call output
/// items, or its stream of typed events (<c>response.created</c>, <c>response.output_item.added</c>,
/// <c>response.output_text.delta</c>, ..., <c>response.completed</c>), and stores the finished response.</summary>
internal sealed class ResponsesWriter(HttpContext ctx, string model, ResponsesRequest request, ResponseStore store, BpeTokenizer tokenizer)
    : ReplyWriter(ctx, model)
{
    private readonly string _id = "resp_" + Ids.Random();
    private readonly long _created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
    private int _sequence;

    // Streaming state: the output items so far and the one open now.
    private readonly List<JsonObject> _items = new();
    private JsonObject? _open;
    private readonly StringBuilder _openText = new();
    private string? _openKind;

    private JsonObject Envelope(string status, JsonArray output, ChatReply? result)
    {
        var r = new JsonObject
        {
            ["id"] = _id,
            ["object"] = "response",
            ["created_at"] = _created,
            ["status"] = status,
            ["background"] = false,
            ["error"] = null,
            ["incomplete_details"] = status == "incomplete" ? new JsonObject { ["reason"] = "max_output_tokens" } : null,
            ["model"] = Model,
            ["output"] = output,
        };
        foreach (var (key, value) in request.Echo)
        {
            r[key] = value?.DeepClone();
        }
        r["store"] = request.Store;
        if (result is not null)
        {
            GenerationStats s = result.Stats;
            int reasoningTokens = result.Reasoning.Length == 0 ? 0 : Math.Min(s.GeneratedTokens, tokenizer.Encode(result.Reasoning, parseSpecial: false).Count);
            r["usage"] = new JsonObject
            {
                ["input_tokens"] = s.PromptTokens,
                ["input_tokens_details"] = new JsonObject { ["cached_tokens"] = s.ReusedTokens },
                ["output_tokens"] = s.GeneratedTokens,
                ["output_tokens_details"] = new JsonObject { ["reasoning_tokens"] = reasoningTokens },
                ["total_tokens"] = s.PromptTokens + s.GeneratedTokens,
            };
            r["timings"] = Timings(s);
        }
        else
        {
            r["usage"] = null;
        }
        return r;
    }

    private static string Status(ChatReply r) => r.FinishReason == "length" ? "incomplete" : "completed";

    private JsonObject ReasoningItem(string id, string text) => new()
    {
        ["id"] = id,
        ["type"] = "reasoning",
        ["summary"] = request.Summary && text.Length > 0 ? new JsonArray(new JsonObject { ["type"] = "summary_text", ["text"] = text }) : new JsonArray(),
        ["content"] = new JsonArray(new JsonObject { ["type"] = "reasoning_text", ["text"] = text }),
    };

    private static JsonObject OutputText(string text) => new()
    {
        ["type"] = "output_text", ["text"] = text, ["annotations"] = new JsonArray(), ["logprobs"] = new JsonArray(),
    };

    private static JsonObject MessageItem(string id, string text, string status) => new()
    {
        ["id"] = id,
        ["type"] = "message",
        ["status"] = status,
        ["role"] = "assistant",
        ["content"] = status == "in_progress" ? new JsonArray() : new JsonArray(OutputText(text)),
    };

    private static JsonObject CallItem(string id, string callId, string name, string arguments, string status) => new()
    {
        ["id"] = id,
        ["type"] = "function_call",
        ["status"] = status,
        ["arguments"] = arguments,
        ["call_id"] = callId,
        ["name"] = name,
    };

    public override JsonNode Response(ChatReply result)
    {
        var output = new JsonArray();
        if (result.Reasoning.Length > 0)
        {
            output.Add(ReasoningItem("rs_" + Ids.Random(), result.Reasoning));
        }
        if (result.Content.Length > 0 || result.ToolCalls.Count == 0)
        {
            output.Add(MessageItem("msg_" + Ids.Random(), result.Content, "completed"));
        }
        foreach (ParsedToolCall c in result.ToolCalls)
        {
            output.Add(CallItem("fc_" + Ids.Random(), c.Id, c.Name, c.Arguments, "completed"));
        }
        JsonObject response = Envelope(Status(result), output, result);
        Save(result, response);
        return response;
    }

    private void Save(ChatReply result, JsonObject response)
    {
        if (!request.Store)
        {
            return;
        }
        var reply = new ChatMessage("assistant", result.Content, result.Reasoning.Length > 0 ? result.Reasoning : null)
        {
            ToolCalls = result.ToolCalls.Select(c => new ToolCall(c.Name, c.Arguments, c.Id)).ToList(),
        };
        store.Add(_id, new StoredResponse([.. request.History, reply], (JsonObject)response.DeepClone()));
    }

    private Task Event(string type, JsonObject data, CancellationToken ct)
    {
        var payload = new JsonObject { ["type"] = type, ["sequence_number"] = _sequence++ };
        foreach (var (key, value) in data)
        {
            payload[key] = value?.DeepClone();
        }
        return WriteData(payload, ct, type);
    }

    public override async Task BeginAsync(CancellationToken ct)
    {
        await Event("response.created", new JsonObject { ["response"] = Envelope("in_progress", [], null) }, ct);
        await Event("response.in_progress", new JsonObject { ["response"] = Envelope("in_progress", [], null) }, ct);
    }

    private int OpenIndex => _items.Count;

    private async Task Open(string kind, JsonObject item, CancellationToken ct)
    {
        await Close(ct);
        _open = item;
        _openKind = kind;
        _openText.Clear();
        await Event("response.output_item.added", new JsonObject { ["output_index"] = OpenIndex, ["item"] = item }, ct);
        string id = (string)item["id"]!;
        if (kind == "message")
        {
            await Event("response.content_part.added", new JsonObject
            {
                ["item_id"] = id, ["output_index"] = OpenIndex, ["content_index"] = 0, ["part"] = OutputText(""),
            }, ct);
        }
        else if (kind == "reasoning" && request.Summary)
        {
            await Event("response.reasoning_summary_part.added", new JsonObject
            {
                ["item_id"] = id, ["output_index"] = OpenIndex, ["summary_index"] = 0, ["part"] = new JsonObject { ["type"] = "summary_text", ["text"] = "" },
            }, ct);
        }
    }

    private async Task Close(CancellationToken ct)
    {
        if (_open is not { } item)
        {
            return;
        }
        string id = (string)item["id"]!;
        string text = _openText.ToString();
        JsonObject done;
        switch (_openKind)
        {
            case "reasoning":
                if (request.Summary)
                {
                    await Event("response.reasoning_summary_text.done", new JsonObject
                    {
                        ["item_id"] = id, ["output_index"] = OpenIndex, ["summary_index"] = 0, ["text"] = text,
                    }, ct);
                    await Event("response.reasoning_summary_part.done", new JsonObject
                    {
                        ["item_id"] = id, ["output_index"] = OpenIndex, ["summary_index"] = 0, ["part"] = new JsonObject { ["type"] = "summary_text", ["text"] = text },
                    }, ct);
                }
                else
                {
                    await Event("response.reasoning_text.done", new JsonObject
                    {
                        ["item_id"] = id, ["output_index"] = OpenIndex, ["content_index"] = 0, ["text"] = text,
                    }, ct);
                }
                done = ReasoningItem(id, text);
                break;
            case "message":
                await Event("response.output_text.done", new JsonObject
                {
                    ["item_id"] = id, ["output_index"] = OpenIndex, ["content_index"] = 0, ["text"] = text, ["logprobs"] = new JsonArray(),
                }, ct);
                await Event("response.content_part.done", new JsonObject
                {
                    ["item_id"] = id, ["output_index"] = OpenIndex, ["content_index"] = 0, ["part"] = OutputText(text),
                }, ct);
                done = MessageItem(id, text, "completed");
                break;
            default:
                await Event("response.function_call_arguments.done", new JsonObject
                {
                    ["item_id"] = id, ["output_index"] = OpenIndex, ["name"] = (string?)item["name"], ["arguments"] = text,
                }, ct);
                done = CallItem(id, (string)item["call_id"]!, (string)item["name"]!, text, "completed");
                break;
        }
        await Event("response.output_item.done", new JsonObject { ["output_index"] = OpenIndex, ["item"] = done }, ct);
        _items.Add(done);
        _open = null;
        _openKind = null;
    }

    public override async ValueTask DeltaAsync(TextDelta d, CancellationToken ct)
    {
        if (d.ToolCall is { } call)
        {
            if (call.Id is not null)
            {
                await Open("function_call", CallItem("fc_" + Ids.Random(), call.Id, call.Name ?? "", "", "in_progress"), ct);
            }
            if (call.Arguments.Length > 0 && _openKind == "function_call")
            {
                _openText.Append(call.Arguments);
                await Event("response.function_call_arguments.delta", new JsonObject
                {
                    ["item_id"] = (string)_open!["id"]!, ["output_index"] = OpenIndex, ["delta"] = call.Arguments,
                }, ct);
            }
            return;
        }
        string kind = d.IsReasoning ? "reasoning" : "message";
        if (_openKind != kind)
        {
            JsonObject item = d.IsReasoning
                ? new JsonObject { ["id"] = "rs_" + Ids.Random(), ["type"] = "reasoning", ["summary"] = new JsonArray(), ["content"] = new JsonArray() }
                : MessageItem("msg_" + Ids.Random(), "", "in_progress");
            await Open(kind, item, ct);
        }
        _openText.Append(d.Text);
        string itemId = (string)_open!["id"]!;
        if (!d.IsReasoning)
        {
            await Event("response.output_text.delta", new JsonObject
            {
                ["item_id"] = itemId, ["output_index"] = OpenIndex, ["content_index"] = 0, ["delta"] = d.Text, ["logprobs"] = new JsonArray(),
            }, ct);
        }
        else if (request.Summary)
        {
            await Event("response.reasoning_summary_text.delta", new JsonObject
            {
                ["item_id"] = itemId, ["output_index"] = OpenIndex, ["summary_index"] = 0, ["delta"] = d.Text,
            }, ct);
        }
        else
        {
            await Event("response.reasoning_text.delta", new JsonObject
            {
                ["item_id"] = itemId, ["output_index"] = OpenIndex, ["content_index"] = 0, ["delta"] = d.Text,
            }, ct);
        }
    }

    public override async Task EndAsync(ChatReply result, CancellationToken ct)
    {
        await Close(ct);
        if (_items.Count == 0)
        {
            // An empty reply still has its (empty) message.
            await Open("message", MessageItem("msg_" + Ids.Random(), "", "in_progress"), ct);
            await Close(ct);
        }
        string status = Status(result);
        JsonObject response = Envelope(status, new JsonArray(_items.Select(i => (JsonNode)i.DeepClone()).ToArray()), result);
        Save(result, response);
        await Event(status == "completed" ? "response.completed" : "response.incomplete", new JsonObject { ["response"] = response }, ct);
    }

    public override Task StreamErrorAsync(ApiException error) => Event("error", new JsonObject
    {
        ["code"] = error.Code ?? error.Type, ["message"] = error.Message, ["param"] = error.Param,
    }, CancellationToken.None);
}
