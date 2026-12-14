using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

/// <summary>What each chat template declares beyond its render (which <see cref="ChatTemplateGoldenTests"/> checks):
/// the call syntax and forced call openings, the reasoning mapping, the turn-end tags.</summary>
public class ChatTemplateFormatTests
{
    [Fact]
    public void EveryKindHasOneTemplate()
    {
        foreach (ChatTemplateKind kind in Enum.GetValues<ChatTemplateKind>())
        {
            Assert.Equal(kind, Assert.Single(ChatTemplate.All, t => t.Kind == kind).Kind);
        }
    }

    /// <summary>Qwen2.5 writes Qwen3's Hermes JSON, Granite 4.2 the Qwen3-Coder XML, Llama 3 bare JSON objects.</summary>
    [Theory]
    [InlineData(ChatTemplateKind.Qwen3, ToolCallSyntax.Json)]
    [InlineData(ChatTemplateKind.Qwen25, ToolCallSyntax.Json)]
    [InlineData(ChatTemplateKind.Qwen35, ToolCallSyntax.Xml)]
    [InlineData(ChatTemplateKind.Qwen4, ToolCallSyntax.Xml)]
    [InlineData(ChatTemplateKind.Granite, ToolCallSyntax.Xml)]
    [InlineData(ChatTemplateKind.Llama3, ToolCallSyntax.BareJson)]
    public void SyntaxPerTemplate(Enum kindArg, Enum syntaxArg) =>
        Assert.Equal((ToolCallSyntax)syntaxArg, ChatTemplate.For((ChatTemplateKind)kindArg).ToolCallSyntax);

    [Theory]
    [InlineData(ChatTemplateKind.Qwen3, null, "<tool_call>", "\n")]
    [InlineData(ChatTemplateKind.Qwen3, "f", "<tool_call>", "\n{\"name\": \"f\", \"arguments\": ")]
    [InlineData(ChatTemplateKind.Qwen4, "f", "<tool_call>", "\n<function=f>\n")]
    [InlineData(ChatTemplateKind.Llama3, null, null, "{\"name\": \"")]
    [InlineData(ChatTemplateKind.Llama3, "f<|eot_id|>", null, "{\"name\": \"f<|eot_id|>\", \"parameters\": ")]
    public void ForcedCallOpensTheSyntax(Enum kindArg, string? name, string? tag, string text)
    {
        ChatTemplateKind kind = (ChatTemplateKind)kindArg;
        List<ChatSegment> segments = ChatTemplate.For(kind).ForcedToolCall(name);
        Assert.Equal(tag is null ? [new ChatSegment(text, false)] : [new ChatSegment(tag, true), new ChatSegment(text, false)], segments);
    }

    [Fact]
    public void ReasoningMapsToTheTemplatesOptions()
    {
        Assert.Equal((true, "low"), ChatTemplate.For(ChatTemplateKind.Qwen4).Reasoning(ReasoningEffort.Low));
        Assert.Equal((false, "off"), ChatTemplate.For(ChatTemplateKind.Qwen4).Reasoning(ReasoningEffort.Off));
        Assert.Equal((true, null), ChatTemplate.For(ChatTemplateKind.Qwen4).Reasoning(ReasoningEffort.Default));
        Assert.Equal((true, null), ChatTemplate.For(ChatTemplateKind.Qwen35).Reasoning(ReasoningEffort.XHigh));
        Assert.Equal((false, null), ChatTemplate.For(ChatTemplateKind.Qwen3).Reasoning(ReasoningEffort.Off));
        Assert.False(ChatTemplate.For(ChatTemplateKind.Llama3).Thinks);
        Assert.True(ChatTemplate.For(ChatTemplateKind.Granite).Thinks);
    }

    [Fact]
    public void Llama3EndsTurnsAtEotAndEom()
    {
        IChatTemplate llama = ChatTemplate.For(ChatTemplateKind.Llama3);
        Assert.Equal(["<|eot_id|>", "<|eom_id|>"], llama.StopTags);
        Assert.Equal(["<|python_tag|>"], llama.ToolCallTags);
        Assert.Equal(["<|im_end|>"], ChatTemplate.For(ChatTemplateKind.Qwen35).StopTags);
    }

    [Fact]
    public void Llama3RendersIpythonResultsLikeToolResults()
    {
        ChatMessage[] Conversation(string role) =>
        [
            ChatMessage.User("q"),
            new ChatMessage("assistant", "") { ToolCalls = [new ToolCall("f", "{\"x\": 1}")] },
            new ChatMessage(role, "{\"temp\": 18}"),
        ];
        var options = new ChatTemplateOptions { Kind = ChatTemplateKind.Llama3, Date = new DateOnly(2024, 7, 26) };
        string rendered = ChatTemplate.Render(Conversation("ipython"), options);
        Assert.Equal(ChatTemplate.Render(Conversation("tool"), options), rendered);
        Assert.Contains("<|start_header_id|>ipython<|end_header_id|>\n\n\"{\\\"temp\\\": 18}\"<|eot_id|>", rendered);
    }
}
