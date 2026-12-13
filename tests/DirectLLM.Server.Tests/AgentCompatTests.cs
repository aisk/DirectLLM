using System.Net;
using System.Net.Sockets;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using DirectLLM.Tokenizer;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>What code agents send (docs/design-app.md 12): the request bodies recorded from Claude Code, Codex,
/// opencode and Crush against <c>dllm serve</c> (Fixtures/Agents, sanitized), replayed against the fake engine, and one
/// test per compatibility fix: system messages inside Messages, tool results with images and documents, server and
/// built-in tools, Codex's namespace and custom tools and item types, the Anthropic context-overflow wording, the body
/// limit, the <c>directllm</c> model alias, and binding to every interface.</summary>
public class AgentCompatTests
{

    private static (string Path, JsonNode Body) Fixture(string name)
    {
        JsonNode n = JsonNode.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Agents", name)))!;
        return ((string)n["path"]!, n["body"]!);
    }

    private static JsonElement Parse(object o) => JsonDocument.Parse(o is JsonNode n ? n.ToJsonString() : JsonSerializer.Serialize(o)).RootElement;

    private static string Call(string name, string arguments) => $"<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {arguments}}}\n</tool_call>";

    [Theory]
    [InlineData("claude-code-2.1.346-first-turn.json", "Write", "{\"file_path\": \"hello.txt\", \"content\": \"hi\"}")]
    [InlineData("claude-code-2.1.346-tool-result.json", null, null)]
    [InlineData("codex-0.174.0-first-turn.json", "exec_command", "{\"cmd\": \"echo hi> hello.txt\"}")]
    [InlineData("codex-0.174.0-tool-output.json", null, null)]
    [InlineData("opencode-2.4.3-title.json", null, null)]
    [InlineData("opencode-2.4.3-tool-result.json", null, null)]
    [InlineData("crush-0.105.0-title.json", null, null)]
    [InlineData("crush-0.105.0-tool-result.json", null, null)]
    public async Task RecordedAgentRequestsAreServed(string file, string? tool, string? arguments)
    {
        (string path, JsonNode body) = Fixture(file);
        Assert.True((bool?)body["stream"]);
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { ModelAlias = "tiny" }, TinyModel.Qwen3LongContext);
        fx.Generator.Reply = _ => tool is null ? "Done." : Call(tool, arguments!);
        List<SseEvent> events = await PostSse(fx.Client, path, body);
        Assert.DoesNotContain(events, e => e.Name == "error" || e.Data?["error"] is not null);
        string prompt = Assert.Single(fx.Generator.Calls).PromptText;
        // One system turn, first (Claude Code's system message and Codex's two developer messages folded).
        Assert.StartsWith("<|im_start|>system\n", prompt);
        Assert.Equal(1, Regex.Count(prompt, Regex.Escape("<|im_start|>system")));
        switch (path)
        {
            case "/v1/messages":
                Assert.Equal("message_start", events[0].Name);
                Assert.Equal("message_stop", events[^1].Name);
                string stop = (string)events.Single(e => e.Name == "message_delta").Data!["delta"]!["stop_reason"]!;
                Assert.Equal(tool is null ? "end_turn" : "tool_use", stop);
                if (tool is not null)
                {
                    JsonNode block = events.Single(e => e.Name == "content_block_start" && (string?)e.Data!["content_block"]!["type"] == "tool_use")
                        .Data!["content_block"]!;
                    Assert.Equal(tool, (string?)block["name"]);
                    Assert.StartsWith("toolu_", (string?)block["id"]);
                }
                break;
            case "/v1/responses":
                Assert.Equal("response.created", events[0].Name);
                Assert.Equal("response.completed", events[^1].Name);
                JsonArray output = events[^1].Data!["response"]!["output"]!.AsArray();
                if (tool is not null)
                {
                    JsonNode item = output.Single(i => (string?)i!["type"] == "function_call")!;
                    Assert.Equal(tool, (string?)item["name"]);
                    Assert.Null(item["namespace"]);
                }
                // Codex's web_search tool is left out; its namespace's functions are offered.
                Assert.DoesNotContain("\"web_search\"", prompt);
                Assert.Contains("\"close_agent\"", prompt);
                break;
            default:
                Assert.Null(events[^1].Data); // [DONE]
                break;
        }
    }

    [Fact]
    public async Task MessagesFoldSystemMessagesInsideMessages()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "ok";
        await PostOk(fx.Client, "/v1/messages", new
        {
            model = "claude-haiku-4-5", max_tokens = 20, thinking = new { type = "disabled" }, system = "S",
            messages = new object[]
            {
                new { role = "system", content = "Leading." },
                new { role = "user", content = "U" },
                new { role = "system", content = new[] { new { type = "text", text = "Env." } } },
                new { role = "assistant", content = "A" },
                new { role = "system", content = "After the assistant." },
                new { role = "user", content = "Q" },
            },
        });
        string prompt = Assert.Single(fx.Generator.Calls).PromptText;
        Assert.StartsWith("<|im_start|>system\nS\n\nLeading.<|im_end|>\n<|im_start|>user\nU\n\nEnv.<|im_end|>\n<|im_start|>assistant\nA<|im_end|>\n" +
                          "<|im_start|>user\nAfter the assistant.<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n", prompt);
    }

    [Fact]
    public void ToolResultImagesAndDocuments()
    {
        string png = Convert.ToBase64String(File.ReadAllBytes(TestModels.DataFile("vision_hello.png")));
        object body = new
        {
            max_tokens = 10,
            messages = new object[]
            {
                new { role = "user", content = "Look." },
                new { role = "assistant", content = new[] { new { type = "tool_use", id = "toolu_1", name = "Read", input = new { file_path = "a.png" } } } },
                new
                {
                    role = "user",
                    content = new object[]
                    {
                        new
                        {
                            type = "tool_result", tool_use_id = "toolu_1",
                            content = new object[]
                            {
                                new { type = "text", text = "A picture: " },
                                new { type = "image", source = new { type = "base64", media_type = "image/png", data = png } },
                                new { type = "document", source = new { type = "text", media_type = "text/plain", data = "plain words" } },
                                new { type = "document", title = "spec", source = new { type = "base64", media_type = "application/pdf", data = "JVBERi0=" } },
                                new { type = "tool_reference", tool_name = "Grep" },
                            },
                        },
                    },
                },
            },
        };

        // Without a vision encoder the image is a placeholder and no user message follows the tool result.
        IReadOnlyList<ChatMessage> blind = MessagesRequest.Parse(Parse(body)).Messages;
        ChatMessage tool = blind[^1];
        Assert.Equal("tool", tool.Role);
        Assert.Equal("toolu_1", tool.ToolCallId);
        Assert.Equal("A picture: [image: the model cannot see images]plain words[document 'spec': application/pdf, which this server cannot read][tool: Grep]",
            tool.Content);

        // With one, the image follows the tool results in a user message.
        IReadOnlyList<ChatMessage> seeing = MessagesRequest.Parse(Parse(body), vision: true).Messages;
        Assert.Equal("tool", seeing[^2].Role);
        Assert.StartsWith("A picture: [image: shown after the tool results]", seeing[^2].Content);
        Assert.Equal("user", seeing[^1].Role);
        Assert.Equal((480, 128), (Assert.Single(seeing[^1].Images).Width, seeing[^1].Images[0].Height));

        // A document in a user turn is its text.
        IReadOnlyList<ChatMessage> doc = MessagesRequest.Parse(Parse(new
        {
            max_tokens = 10,
            messages = new[]
            {
                new { role = "user", content = new object[] { new { type = "document", source = new { type = "text", data = "notes" } }, new { type = "text", text = " Summarize." } } },
            },
        })).Messages;
        Assert.Equal("notes Summarize.", Assert.Single(doc).Content);
    }

    [Fact]
    public async Task MessagesLeaveOutServerTools()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => Call("Write", "{\"file_path\": \"a\", \"content\": \"b\"}");
        JsonNode r = await PostOk(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 100, thinking = new { type = "disabled" },
            messages = new object[]
            {
                new { role = "user", content = "Write a." },
                // A server tool's call and result from an earlier turn are skipped.
                new
                {
                    role = "assistant",
                    content = new object[]
                    {
                        new { type = "server_tool_use", id = "srvtoolu_1", name = "web_search", input = new { query = "q" } },
                        new { type = "web_search_tool_result", tool_use_id = "srvtoolu_1", content = Array.Empty<object>() },
                        new { type = "text", text = "Searched." },
                    },
                },
                new { role = "user", content = "Now write it." },
            },
            tools = new object[]
            {
                new { type = "web_search_20250305", name = "web_search", max_uses = 5 },
                new { type = "text_editor_20250728", name = "str_replace_based_edit_tool" },
                new
                {
                    name = "Write", description = "Writes a file",
                    input_schema = new { type = "object", properties = new { file_path = new { type = "string" }, content = new { type = "string" } } },
                },
            },
        });
        Assert.Equal("tool_use", (string?)r["stop_reason"]);
        string prompt = Assert.Single(fx.Generator.Calls).PromptText;
        Assert.Contains("\"Write\"", prompt);
        Assert.DoesNotContain("web_search", prompt);
        Assert.DoesNotContain("str_replace_based_edit_tool", prompt);
        Assert.Contains("Searched.", prompt);
    }

    [Fact]
    public async Task MessagesContextOverflowUsesAnthropicWording()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        object body = new { model = "x", max_tokens = 10, messages = new[] { new { role = "user", content = new string('a', TinyModel.Context + 100) } } };
        (HttpStatusCode status, JsonNode error) = await Post(fx.Client, "/v1/messages", body);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_request_error", (string?)error["error"]!["type"]);
        // Claude Code matches this text to compact the conversation and retry.
        // The maximum is the context less the output the request needs room for (its max_tokens, 10, under the floor).
        Assert.Matches($@"^prompt is too long: \d+ tokens > {TinyModel.Context - 10} maximum$", (string?)error["error"]!["message"]);
        int tokens = int.Parse(Regex.Match((string)error["error"]!["message"]!, @"(\d+) tokens").Groups[1].Value);
        Assert.True(tokens > TinyModel.Context);

        // The OpenAI APIs keep their code.
        using HttpResponseMessage res = await fx.Client.PostAsync("/v1/chat/completions",
            Json(new { messages = new[] { new { role = "user", content = new string('a', TinyModel.Context + 100) } } }));
        await AssertError(res, HttpStatusCode.BadRequest, code: "context_length_exceeded");
    }

    [Fact]
    public void ApiExceptionOverflowWordingNeedsTheCounts()
    {
        var known = new ApiException(400, "x", code: "context_length_exceeded") { PromptTokens = 70000, ContextSize = 65536 };
        Assert.Equal("prompt is too long: 70000 tokens > 65536 maximum", (string?)known.ToAnthropicJson()["error"]!["message"]);
        var unknown = new ApiException(400, "Context overflow", code: "context_length_exceeded");
        Assert.Equal("Context overflow", (string?)unknown.ToAnthropicJson()["error"]!["message"]);
    }

    private static readonly object[] CodexTools =
    [
        new
        {
            type = "function", name = "exec_command", description = "Runs a command",
            parameters = new { type = "object", properties = new { cmd = new { type = "string" } }, required = new[] { "cmd" } },
        },
        new
        {
            type = "namespace", name = "multi_agent_v1", description = "Sub-agents",
            tools = new object[]
            {
                new { type = "function", name = "spawn_agent", description = "Spawns", parameters = new { type = "object", properties = new { task = new { type = "string" } } } },
            },
        },
        new { type = "custom", name = "apply_patch", description = "Applies a patch", format = new { type = "grammar", syntax = "lark", definition = "start: \"*** Begin Patch\"" } },
        new { type = "web_search", external_web_access = true },
        new { type = "local_shell" },
    ];

    [Fact]
    public async Task ResponsesNamespaceAndCustomTools()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => Call("spawn_agent", "{\"task\": \"t\"}");
        JsonNode r = await PostOk(fx.Client, "/v1/responses", new { model = "directllm", input = "go", tools = CodexTools, reasoning = new { effort = "none" } });
        JsonNode call = r["output"]!.AsArray().Single(i => (string?)i!["type"] == "function_call")!;
        Assert.Equal("spawn_agent", (string?)call["name"]);
        Assert.Equal("multi_agent_v1", (string?)call["namespace"]);
        string prompt = fx.Generator.Calls.Last().PromptText;
        Assert.Contains("\"spawn_agent\"", prompt);
        Assert.Contains("lark grammar", prompt);
        Assert.DoesNotContain("web_search", prompt);
        Assert.DoesNotContain("local_shell", prompt);
        // The whole tools array is echoed as given.
        Assert.Equal(5, r["tools"]!.AsArray().Count);

        // A custom tool's call is a custom_tool_call item with the raw input, whole and streamed.
        string patch = "*** Begin Patch\n*** End Patch";
        fx.Generator.Reply = _ => Call("apply_patch", JsonSerializer.Serialize(new { input = patch }));
        JsonNode custom = await PostOk(fx.Client, "/v1/responses", new { input = "patch", tools = CodexTools, reasoning = new { effort = "none" } });
        JsonNode item = custom["output"]!.AsArray().Single(i => (string?)i!["type"] == "custom_tool_call")!;
        Assert.Equal("apply_patch", (string?)item["name"]);
        Assert.Equal(patch, (string?)item["input"]);
        Assert.StartsWith("call_", (string?)item["call_id"]);

        List<SseEvent> events = await PostSse(fx.Client, "/v1/responses", new { input = "patch", stream = true, tools = CodexTools, reasoning = new { effort = "none" } });
        Assert.DoesNotContain(events, e => e.Name == "response.function_call_arguments.delta");
        Assert.Equal(patch, (string?)events.Single(e => e.Name == "response.custom_tool_call_input.done").Data!["input"]);
        JsonNode done = events.Single(e => e.Name == "response.output_item.done").Data!["item"]!;
        Assert.Equal(("custom_tool_call", patch), ((string?)done["type"], (string?)done["input"]));
        Assert.Equal("custom_tool_call", (string?)events[^1].Data!["response"]!["output"]![0]!["type"]);
    }

    [Fact]
    public void ResponsesInputItemsOfCodex()
    {
        ResponsesRequest r = ResponsesRequest.Parse(Parse(new
        {
            instructions = "I",
            input = new object[]
            {
                new { type = "message", role = "developer", content = new[] { new { type = "input_text", text = "D1" } } },
                new { type = "message", role = "developer", content = new[] { new { type = "input_text", text = "D2" } } },
                new { type = "message", role = "user", content = new[] { new { type = "input_text", text = "U" } } },
                new { type = "web_search_call", id = "ws_1", status = "completed", action = new { type = "search", query = "q" } },
                new { type = "custom_tool_call", call_id = "c1", name = "apply_patch", input = "*** Begin Patch" },
                new { type = "custom_tool_call_output", call_id = "c1", output = "Done" },
                new { type = "local_shell_call", call_id = "c2", status = "completed", action = new { type = "exec", command = new[] { "dir" } } },
                new { type = "local_shell_call_output", call_id = "c2", output = "a.txt" },
                new { type = "function_call", call_id = "c3", name = "view_image", arguments = "{\"path\":\"a.png\"}" },
                new
                {
                    type = "function_call_output", call_id = "c3",
                    output = new object[] { new { type = "input_text", text = "Image: " }, new { type = "input_image", image_url = "data:image/png;base64,AAAA" } },
                },
                new { type = "message", role = "developer", content = "Late." },
            },
        }), new ResponseStore(4));
        IReadOnlyList<ChatMessage> m = r.Chat.Messages;
        Assert.Equal(["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "user"], m.Select(x => x.Role));
        Assert.Equal("I\n\nD1\n\nD2", m[0].Content);
        Assert.Equal(new ToolCall("apply_patch", "{\"input\":\"*** Begin Patch\"}", "c1"), Assert.Single(m[2].ToolCalls));
        Assert.Equal(("Done", "c1"), (m[3].Content, m[3].ToolCallId));
        Assert.Equal(new ToolCall("local_shell", "{\"type\":\"exec\",\"command\":[\"dir\"]}", "c2"), Assert.Single(m[4].ToolCalls));
        Assert.Equal(("a.txt", "c2"), (m[5].Content, m[5].ToolCallId));
        Assert.Equal(new ToolCall("view_image", "{\"path\":\"a.png\"}", "c3"), Assert.Single(m[6].ToolCalls));
        // No vision encoder: the image is a placeholder.
        Assert.Equal("Image: [image: the model cannot see images]", m[7].Content);
        // A developer message after the start is user text.
        Assert.Equal("Late.", m[8].Content);
    }

    [Fact]
    public void ResponsesToolOutputImagesFollowTheOutputs()
    {
        string png = "data:image/png;base64," + Convert.ToBase64String(File.ReadAllBytes(TestModels.DataFile("vision_hello.png")));
        ResponsesRequest r = ResponsesRequest.Parse(Parse(new
        {
            input = new object[]
            {
                new { type = "function_call", call_id = "c1", name = "view_image", arguments = "{}" },
                new { type = "function_call_output", call_id = "c1", output = new object[] { new { type = "input_image", image_url = png } } },
                new { type = "message", role = "user", content = "What is it?" },
            },
        }), new ResponseStore(4), vision: true);
        IReadOnlyList<ChatMessage> m = r.Chat.Messages;
        Assert.Equal(["assistant", "tool", "user", "user"], m.Select(x => x.Role));
        Assert.Equal("[image: shown after the tool output]", m[1].Content);
        Assert.Single(m[2].Images);
    }

    [Fact]
    public async Task ResponsesStreamErrorEndsWithResponseFailed()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "Hello there";
        fx.Server.TestDeltaHook = _ => throw new ApiException(400, "too long", code: "context_length_exceeded");
        List<SseEvent> events = await PostSse(fx.Client, "/v1/responses", new { input = "hi", stream = true, reasoning = new { effort = "none" } });
        Assert.Equal("error", events[^2].Name);
        Assert.Equal("response.failed", events[^1].Name);
        JsonNode response = events[^1].Data!["response"]!;
        Assert.Equal("failed", (string?)response["status"]);
        Assert.Equal("context_length_exceeded", (string?)response["error"]!["code"]);
    }

    [Fact]
    public async Task ModelsListTheAgentAliasAndAnyNameIsServed()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        JsonNode models = JsonNode.Parse(await fx.Client.GetStringAsync("/v1/models"))!;
        Assert.Equal(["tiny", "directllm"], models["data"]!.AsArray().Select(m => (string?)m!["id"]));

        fx.Generator.Reply = _ => "ok";
        foreach (string name in new[] { "directllm", "claude-haiku-4-5-20251001", "gpt-5-codex", "anything" })
        {
            JsonNode r = await PostOk(fx.Client, "/v1/messages", new { model = name, max_tokens = 5, messages = new[] { new { role = "user", content = "hi" } } });
            Assert.Equal("tiny", (string?)r["model"]);
        }

        // An alias that is the agents' name is listed once.
        await using FakeServer named = await FakeServer.StartAsync(new DirectLlmServerOptions { ModelAlias = "directllm" });
        JsonNode one = JsonNode.Parse(await named.Client.GetStringAsync("/v1/models"))!;
        Assert.Equal(["directllm"], one["data"]!.AsArray().Select(m => (string?)m!["id"]));
    }

    [Fact]
    public void BodyLimitAndPortDefaults()
    {
        var o = new DirectLlmServerOptions();
        Assert.Equal(32L * 1024 * 1024, o.MaxRequestBodyBytes);
        Assert.Equal(3556, o.Port);
        Assert.Equal("127.0.0.1", o.Host);
    }

    [Theory]
    [InlineData("::")]
    [InlineData("[::]")]
    public async Task BindingToEveryInterfaceServesIPv4AndIPv6(string host)
    {
        var logs = new List<string>();
        var ready = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
        await using var server = new DirectLlmServer(TinyModel.Qwen3, new DirectLlmServerOptions
        {
            Host = host, Port = 0,
            Log = line =>
            {
                lock (logs)
                {
                    logs.Add(line);
                }
                if (Regex.Match(line, @"^Serving .* on http://\[::\]:(\d+) ") is { Success: true } m)
                {
                    ready.TrySetResult(int.Parse(m.Groups[1].Value));
                }
            },
        });
        using var cts = new CancellationTokenSource();
        Task run = server.RunAsync(cts.Token);
        int port = await ready.Task.WaitAsync(TimeSpan.FromSeconds(30));
        try
        {
            foreach (string address in new[] { "127.0.0.1", "[::1]" })
            {
                using var client = new HttpClient { BaseAddress = new Uri($"http://{address}:{port}") };
                Assert.Equal("ok", (string?)(await Health(client))["status"]);
            }
            // A LAN client names the machine in its Host header: not refused when bound to every interface.
            using var lan = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };
            using var req = new HttpRequestMessage(HttpMethod.Get, "/v1/models");
            req.Headers.Host = $"my-pc.lan:{port}";
            using HttpResponseMessage res = await lan.SendAsync(req);
            Assert.Equal(HttpStatusCode.OK, res.StatusCode);
        }
        finally
        {
            await cts.CancelAsync();
            await run;
        }
        lock (logs)
        {
            Assert.Contains(logs, l => l.StartsWith("warning: listening on") && l.Contains("without an API key"));
        }
        Assert.True(Socket.OSSupportsIPv6);
    }
}
