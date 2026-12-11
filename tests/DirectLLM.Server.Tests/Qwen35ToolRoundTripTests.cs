using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using static DirectLLM.Server.Tests.ToolCallServerTests;

namespace DirectLLM.Server.Tests;

/// <summary>A whole tool round on Qwen3.5's template: the model's XML call comes back as an OpenAI tool call, and the
/// client's next request (that call and the tool's result in the history) renders the call as XML in the assistant
/// turn and the result as a &lt;tool_response&gt; block in a user turn. Scripted on the tiny model with Qwen3.5's
/// template.</summary>
public class Qwen35ToolRoundTripTests
{
    private const string XmlCall = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

    private const string Result = "{\"temperature\": 21, \"sky\": \"sunny\"}";

    /// <summary>The second request of a round: the question, the assistant's <paramref name="call"/> as the first
    /// response returned it, and the tool's result.</summary>
    internal static Dictionary<string, object?> ResultRound(JsonNode call, int maxTokens) => new()
    {
        ["messages"] = new JsonArray
        {
            new JsonObject { ["role"] = "user", ["content"] = "What is the weather in Paris?" },
            new JsonObject { ["role"] = "assistant", ["content"] = null, ["tool_calls"] = new JsonArray(call.DeepClone()) },
            new JsonObject { ["role"] = "tool", ["tool_call_id"] = (string)call["id"]!, ["content"] = Result },
        },
        ["tools"] = Tools,
        ["temperature"] = 0,
        ["max_tokens"] = maxTokens,
        ["enable_thinking"] = false,
    };

    [Fact]
    public async Task TheCallAndItsResultRoundTrip()
    {
        await using FakeServer fx = await FakeServer.StartAsync(engine: TinyModel.Qwen35Flavour);
        fx.Generator.Reply = _ => XmlCall;
        JsonNode first = await PostOk(fx.Client, Request(toolChoice: null, think: false, maxTokens: 200));
        JsonNode choice = first["choices"]![0]!;
        Assert.Equal("tool_calls", (string?)choice["finish_reason"]);
        JsonNode call = Assert.Single(choice["message"]!["tool_calls"]!.AsArray())!;
        Assert.Equal("{\"city\":\"Paris\"}", ((string)call["function"]!["arguments"]!).Replace(" ", ""));

        fx.Generator.Reply = _ => "It is 21 degrees and sunny in Paris.";
        JsonNode second = await PostOk(fx.Client, ResultRound(call, 200));
        JsonNode answer = second["choices"]![0]!;
        Assert.Equal("stop", (string?)answer["finish_reason"]);
        Assert.Null(answer["message"]!["tool_calls"]);
        Assert.Equal("It is 21 degrees and sunny in Paris.", (string?)answer["message"]!["content"]);

        string prompt = fx.Generator.Calls.Last().PromptText;
        Assert.Contains("<|im_start|>assistant\n" + XmlCall + "<|im_end|>", prompt.Replace("<think>\n\n</think>\n\n", ""));
        Assert.Contains("<|im_start|>user\n<tool_response>\n" + Result + "\n</tool_response><|im_end|>", prompt);
        Assert.EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n", prompt);
        // The tool definitions are offered again, in Qwen3.5's form.
        Assert.Contains("<function=example_function_name>", prompt);
    }
}

/// <summary>The round on Qwen3.5-0.8B on the CPU: a required call to get_weather names Paris, and with the result in
/// the history the model answers in text.</summary>
[Trait("Category", "Model")]
public sealed class Qwen35ModelToolRoundTripTests : IAsyncLifetime
{
    private Engine? _engine;
    private DirectLlmServer? _server;
    private WebApplication? _app;

    public async Task InitializeAsync()
    {
        if (!File.Exists(TestModels.Qwen35_08B))
        {
            return;
        }
        _engine = Engine.Load(TestModels.Qwen35_08B, new EngineOptions { Context = 2048, Device = ComputeDevice.Cpu, Log = _ => { } });
        _server = new DirectLlmServer(_engine, new DirectLlmServerOptions { Log = null });
        _app = _server.Build(b => b.WebHost.UseTestServer());
        await _app.StartAsync();
    }

    public async Task DisposeAsync()
    {
        if (_app != null)
        {
            await _app.DisposeAsync();
        }
        if (_server != null)
        {
            await _server.DisposeAsync();
        }
        _engine?.Dispose();
    }

    [SkippableFact]
    public async Task RequiredCallThenTextAnswer()
    {
        TestModels.Require(TestModels.Qwen35_08B);
        HttpClient client = _app!.GetTestClient();
        JsonNode first = await PostOk(client, Request("required", think: false, maxTokens: 64));
        JsonNode choice = first["choices"]![0]!;
        Assert.Equal("tool_calls", (string?)choice["finish_reason"]);
        JsonNode call = choice["message"]!["tool_calls"]![0]!;
        Assert.Equal("get_weather", (string?)call["function"]!["name"]);
        Assert.Equal("Paris", (string?)JsonNode.Parse((string)call["function"]!["arguments"]!)!["city"]);

        JsonNode second = await PostOk(client, Qwen35ToolRoundTripTests.ResultRound(call, 64));
        JsonNode answer = second["choices"]![0]!;
        Assert.Equal("stop", (string?)answer["finish_reason"]);
        Assert.Null(answer["message"]!["tool_calls"]);
        string text = (string)answer["message"]!["content"]!;
        Assert.Contains("21", text);
    }
}
