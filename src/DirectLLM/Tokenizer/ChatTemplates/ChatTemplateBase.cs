using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;

namespace DirectLLM.Tokenizer;

/// <summary>What the templates share unless they override it: ChatML turns ending in <c>&lt;|im_end|&gt;</c>, a
/// <c>&lt;think&gt;</c> block, calls in <c>&lt;tool_call&gt;</c> tags, no images and no reasoning effort. A template
/// writes its text through a <see cref="ChatTemplateWriter"/> (<see cref="Render"/>); image parts are split out
/// after.</summary>
internal abstract class ChatTemplateBase : IChatTemplate
{
    public abstract ChatTemplateKind Kind { get; }
    public abstract ToolCallSyntax ToolCallSyntax { get; }

    /// <summary>ChatML (<see cref="ChatTemplate.LooksLikeChatMl"/>).</summary>
    public virtual bool LooksLike(string? ggufTemplate) => ChatTemplate.LooksLikeChatMl(ggufTemplate);

    public virtual bool SupportsImages => false;
    public virtual bool Thinks => true;
    public virtual bool SupportsReasoningEffort => false;
    public virtual bool PreservesThinking => false;
    public virtual string ThinkOpen => "<think>";
    public virtual string ThinkClose => "</think>";
    public virtual IReadOnlyList<string> ToolCallTags { get; } = [ToolCallOpen, ToolCallClose];
    public virtual IReadOnlyList<string> StopTags { get; } = ["<|im_end|>"];

    /// <summary>The template puts a blank line between the closed think block and the calls.</summary>
    public virtual string AfterThink => "\n\n";

    /// <summary>The tags around a call of the <see cref="ToolCallSyntax.Json"/> and <see cref="ToolCallSyntax.Xml"/>
    /// syntaxes.</summary>
    public const string ToolCallOpen = "<tool_call>", ToolCallClose = "</tool_call>";

    public virtual (bool EnableThinking, string? TemplateEffort) Reasoning(ReasoningEffort effort) =>
        (effort.Thinks(), SupportsReasoningEffort ? effort.Name() : null);

    public abstract string GenerationPrompt(bool enableThinking, string? reasoningEffort = null);

    /// <summary>Writes the conversation, generation prompt included when <see cref="ChatTemplateOptions.AddGenerationPrompt"/>.</summary>
    protected abstract void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o);

    public List<ChatSegment> RenderSegments(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options)
    {
        var w = new ChatTemplateWriter();
        Render(w, messages, options);
        List<ChatSegment> segments = w.Finish();
        if (messages.Any(m => m.Images.Count > 0))
        {
            if (!SupportsImages)
            {
                throw new NotSupportedException($"The {Kind} template has no image input");
            }
            segments = ChatTemplate.SplitImages(segments, messages);
        }
        return segments;
    }

    /// <summary>The rendered text of <see cref="RenderSegments"/>.</summary>
    public string Render(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options) =>
        string.Concat(RenderSegments(messages, options).Select(s => s.Text));

    /// <summary>The opening the call syntax writes: the call tag and, for a named call, the function's name.</summary>
    public virtual List<ChatSegment> ForcedToolCall(string? name)
    {
        var w = new ChatTemplateWriter();
        switch (ToolCallSyntax)
        {
            case ToolCallSyntax.Xml:
                w.Template(ToolCallOpen + "\n");
                if (name is not null)
                {
                    w.Template("<function=");
                    w.Data(name);
                    w.Template(">\n");
                }
                break;
            case ToolCallSyntax.Json:
                w.Template(ToolCallOpen + "\n");
                if (name is not null)
                {
                    w.Template("{\"name\": \"");
                    w.Data(name);
                    w.Template("\", \"arguments\": ");
                }
                break;
            default:
                w.Template("{\"name\": \"");
                if (name is not null)
                {
                    w.Data(name);
                    w.Template("\", \"parameters\": ");
                }
                break;
        }
        return w.Finish();
    }

    public override string ToString() => Kind.ToString();

    /// <summary>The Qwen3 / Qwen3.5 split of a content holding &lt;/think&gt;: the reasoning before the first
    /// &lt;/think&gt; (after its last &lt;think&gt;), the content after the last one.</summary>
    protected static (string Reasoning, string Content) SplitThink(string content)
    {
        string before = content[..content.IndexOf("</think>", StringComparison.Ordinal)].TrimEnd('\n');
        int open = before.LastIndexOf("<think>", StringComparison.Ordinal);
        string reasoning = (open >= 0 ? before[(open + "<think>".Length)..] : before).TrimStart('\n');
        string rest = content[(content.LastIndexOf("</think>", StringComparison.Ordinal) + "</think>".Length)..].TrimStart('\n');
        return (reasoning, rest);
    }

    /// <summary>The arguments of a call as the Qwen3.5 / Qwen4 templates read them: an object's members in order. Empty
    /// text is no arguments; anything else that is not an object raises, as the templates do.</summary>
    protected static IEnumerable<(string Key, JsonNode? Value)> Arguments(ToolCall call)
    {
        if (string.IsNullOrWhiteSpace(call.Arguments))
        {
            return [];
        }
        if (!TryParse(call.Arguments, out JsonNode? args) || args is not JsonObject obj)
        {
            throw new ArgumentException($"Unexpected argument types for tool call {call.Name}. Expected a JSON object.", "tool_calls");
        }
        return obj.Select(kv => (kv.Key, kv.Value)).ToList();
    }

    protected static bool TryParse(string json, out JsonNode? node)
    {
        try
        {
            node = JsonNode.Parse(json);
            return true;
        }
        catch (JsonException)
        {
            node = null;
            return false;
        }
    }
}
