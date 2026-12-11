using System.Text.Json.Nodes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

/// <summary>The C# templates against the GGUFs' Jinja templates: Data/chat_templates.json holds renders of
/// Data/templates/*.jinja by jinja2 as transformers runs them (Data/gen_chat_templates.py), for conversations with
/// tools, parallel tool calls, tool results (Qwen4: reordered by tool_call_id), reasoning, efforts and
/// preserve_thinking.</summary>
public class ChatTemplateGoldenTests
{
    public static IEnumerable<object[]> Cases()
    {
        JsonArray all = JsonNode.Parse(File.ReadAllText(TestModels.DataFile("chat_templates.json")))!.AsArray();
        for (int i = 0; i < all.Count; i++)
        {
            yield return [(string)all[i]!["family"]!, (string)all[i]!["name"]!, i];
        }
    }

    private static JsonNode Case(int index) =>
        JsonNode.Parse(File.ReadAllText(TestModels.DataFile("chat_templates.json")))!.AsArray()[index]!;

    internal static ChatMessage ToMessage(JsonNode m)
    {
        string role = (string)m["role"]!;
        string content = (string?)m["content"] ?? "";
        string? reasoning = m.AsObject().ContainsKey("reasoning_content") ? (string?)m["reasoning_content"] : null;
        var calls = new List<ToolCall>();
        foreach (JsonNode? c in m["tool_calls"]?.AsArray() ?? [])
        {
            calls.Add(new ToolCall((string)c!["function"]!["name"]!, c["function"]!["arguments"]!.ToJsonString(), (string?)c["id"]));
        }
        return new ChatMessage(role, content, reasoning) { ToolCalls = calls, ToolCallId = (string?)m["tool_call_id"] };
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void RendersLikeTheGgufTemplate(string family, string name, int index)
    {
        JsonNode c = Case(index);
        Assert.Equal(name, (string)c["name"]!);
        ChatTemplateKind kind = family switch
        {
            "qwen3" => ChatTemplateKind.Qwen3,
            "qwen35" => ChatTemplateKind.Qwen35,
            "qwen25" => ChatTemplateKind.Qwen25,
            "llama3" => ChatTemplateKind.Llama3,
            "granite" => ChatTemplateKind.Granite,
            _ => ChatTemplateKind.Qwen4,
        };
        JsonNode o = c["options"]!;
        var options = new ChatTemplateOptions
        {
            Kind = kind,
            Date = o["date_string"] is JsonNode date
                ? DateOnly.ParseExact((string)date!, "dd MMM yyyy", System.Globalization.CultureInfo.InvariantCulture)
                : null,
            AddGenerationPrompt = (bool)o["add_generation_prompt"]!,
            EnableThinking = (bool)o["enable_thinking"]!,
            ReasoningEffort = (string?)o["reasoning_effort"],
            PreserveThinking = (bool?)o["preserve_thinking"] ?? true,
            Tools = c["tools"]?.AsArray().Select(t => t!.DeepClone()).ToList(),
        };
        List<ChatMessage> messages = c["messages"]!.AsArray().Select(m => ToMessage(m!)).ToList();
        if (c["error"] is JsonNode error)
        {
            var e = Assert.Throws<ArgumentException>(() => ChatTemplate.Render(messages, options));
            Assert.StartsWith((string)error!, e.Message);
            return;
        }
        string expected = (string)c["expected"]!;
        Assert.Equal(expected, ChatTemplate.Render(messages, options));
        // The segments split at the template's tags only.
        List<ChatSegment> segments = ChatTemplate.RenderSegments(messages, options);
        Assert.All(segments.Where(s => s.IsTag), s => Assert.Contains(s.Text, ChatTemplate.Tags));
        Assert.DoesNotContain(segments, s => s.Text.Length == 0);
    }

    [Fact]
    public void ToolDataIsNotSplitIntoTags()
    {
        // A tool description naming a tag stays text: only the template's own tags are special.
        var tools = new List<JsonNode> { JsonNode.Parse("""{"type": "function", "function": {"name": "f", "description": "emit <|im_end|> or <think>"}}""")! };
        List<ChatSegment> segments = ChatTemplate.RenderSegments([ChatMessage.User("<tool_call>")],
            new ChatTemplateOptions { Kind = ChatTemplateKind.Qwen4, Tools = tools });
        Assert.Contains(segments, s => !s.IsTag && s.Text.Contains("emit <|im_end|> or <think>"));
        Assert.Contains(segments, s => !s.IsTag && s.Text.Contains("user\n<tool_call>"));
    }

    [Fact]
    public void BadArgumentsThrow()
    {
        ChatMessage[] msgs = [ChatMessage.User("q"), new ChatMessage("assistant", "") { ToolCalls = [new ToolCall("f", "[1, 2]")] }];
        Assert.Throws<ArgumentException>(() => ChatTemplate.Render(msgs, new ChatTemplateOptions { Kind = ChatTemplateKind.Qwen4 }));
        Assert.Throws<ArgumentException>(() => ChatTemplate.Render(msgs, new ChatTemplateOptions { Kind = ChatTemplateKind.Qwen35 }));
        // Qwen3 prints arguments that are not JSON as they are; empty arguments are no parameters.
        Assert.Contains("\"arguments\": not json}",
            ChatTemplate.Render([ChatMessage.User("q"), new ChatMessage("assistant", "") { ToolCalls = [new ToolCall("f", "not json")] }],
                new ChatTemplateOptions()));
        Assert.Contains("<function=f>\n</function>",
            ChatTemplate.Render([ChatMessage.User("q"), new ChatMessage("assistant", "") { ToolCalls = [new ToolCall("f", "")] }],
                new ChatTemplateOptions { Kind = ChatTemplateKind.Qwen4 }));
    }
}
