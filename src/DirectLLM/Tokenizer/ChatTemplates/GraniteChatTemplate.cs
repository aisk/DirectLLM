using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>Granite 4.x (the Granite 4.2 GGUFs' template): ChatML, a system turn always (empty without a system
/// message) with the tools after it in Qwen3.5's format; assistant turns carry a think block
/// (<c>&lt;think&gt;&lt;/think&gt;</c> when empty), truncated to the answer before the last user message; calls as
/// Qwen3-Coder XML; the generation prompt opens a think block, or closes an empty one without thinking.</summary>
internal sealed class GraniteChatTemplate : ChatTemplateBase
{
    public static GraniteChatTemplate Instance { get; } = new();

    public override ChatTemplateKind Kind => ChatTemplateKind.Granite;
    public override ToolCallSyntax ToolCallSyntax => ToolCallSyntax.Xml;

    /// <summary>The template writes the calls on the line after the closed think block.</summary>
    public override string AfterThink => "\n";

    public override string GenerationPrompt(bool enableThinking, string? reasoningEffort = null) =>
        enableThinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>";

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        int start = messages.Count > 0 && messages[0].Role == "system" ? 1 : 0;
        string system = start == 1 ? messages[0].Content : "";
        int lastUser = -1;
        for (int i = start; i < messages.Count; i++)
        {
            if (messages[i].Role == "user")
            {
                lastUser = i;
            }
        }
        w.Template("<|im_start|>system\n");
        w.Data(system);
        if (o.Tools is { Count: > 0 } tools)
        {
            if (system.Length > 0)
            {
                w.Template("\n\n");
            }
            w.Template("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            foreach (JsonNode tool in tools)
            {
                JsonNode spec = tool is JsonObject to && to.TryGetPropertyValue("function", out JsonNode? fn) && fn is not null ? fn : tool;
                if (spec is JsonObject so && so["defer_loading"] is JsonValue d && d.GetValueKind() == JsonValueKind.True)
                {
                    continue;
                }
                w.Template("\n");
                w.Data(GraniteToolJson(spec));
            }
            w.Template(Qwen35ChatTemplate.ToolsFooter);
        }
        w.Template("<|im_end|>\n");

        for (int i = start; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            switch (m.Role)
            {
                case "assistant":
                    RenderGraniteAssistant(w, m, truncated: i < lastUser);
                    break;
                case "user" or "system":
                    w.Template($"<|im_start|>{m.Role}\n");
                    w.Data(m.Content);
                    w.Template("<|im_end|>\n");
                    break;
                case "tool":
                    // loop.previtem is undefined for the first message, so a leading tool result opens no turn.
                    if (i > start && messages[i - 1].Role != "tool")
                    {
                        w.Template("<|im_start|>user\n");
                    }
                    w.Template("<tool_response>\n");
                    w.Data(m.Content);
                    w.Template("\n</tool_response>\n");
                    if (i == messages.Count - 1 || messages[i + 1].Role != "tool")
                    {
                        w.Template("<|im_end|>\n");
                    }
                    break;
                default:
                    w.Template($"<|im_start|>{m.Role}\n");
                    w.Data(m.Content);
                    w.Template("<|im_end|>\n");
                    break;
            }
        }
        if (o.AddGenerationPrompt)
        {
            w.Template(GenerationPrompt(o.EnableThinking));
        }
    }

    /// <summary>One Granite assistant turn. <paramref name="truncated"/>: before the last user message, where the
    /// template keeps only the answer after the think block (truncate_history_thinking).</summary>
    private static void RenderGraniteAssistant(ChatTemplateWriter w, ChatMessage m, bool truncated)
    {
        string content;
        if (m.ReasoningContent is { } r && r.Trim().Length > 0)
        {
            content = "<think>\n" + r + "\n</think>\n" + m.Content;
        }
        else
        {
            content = m.Content;
            if (!content.Contains("<think>", StringComparison.Ordinal) && !content.Contains("</think>", StringComparison.Ordinal))
            {
                content = "<think></think>" + content;
            }
        }
        if (m.ToolCalls.Count > 0)
        {
            w.Template("<|im_start|>assistant\n");
            if (!truncated)
            {
                GraniteText(w, content.Trim());
                w.Template("\n");
            }
            else
            {
                string c = content;
                if (c.Contains("</think>", StringComparison.Ordinal))
                {
                    c = c[(c.LastIndexOf("</think>", StringComparison.Ordinal) + "</think>".Length)..];
                }
                else if (c.Contains("<think>", StringComparison.Ordinal))
                {
                    c = c[..c.IndexOf("<think>", StringComparison.Ordinal)];
                }
                w.Template("<think></think>");
                w.Data(c.Trim());
                w.Template("\n");
            }
            foreach (ToolCall call in m.ToolCalls)
            {
                w.Template("<tool_call>\n<function=");
                w.Data(call.Name);
                w.Template(">\n");
                foreach ((string key, JsonNode? value) in Arguments(call))
                {
                    w.Template("<parameter=");
                    w.Data(key);
                    w.Template(">\n");
                    w.Data(value is JsonObject or JsonArray ? PyJson.Dumps(value) : PyJson.Str(value));
                    w.Template("\n</parameter>\n");
                }
                w.Template("</function>\n</tool_call>\n");
            }
            w.Template("<|im_end|>\n");
            return;
        }
        w.Template("<|im_start|>assistant\n");
        if (!truncated)
        {
            GraniteText(w, content.Trim());
        }
        else
        {
            string c = content;
            if (c.Contains("<think>", StringComparison.Ordinal) && c.Contains("</think>", StringComparison.Ordinal))
            {
                c = "<think></think>" + c[(c.LastIndexOf("</think>", StringComparison.Ordinal) + "</think>".Length)..];
            }
            GraniteText(w, c.Trim());
        }
        w.Template("<|im_end|>\n");
    }

    /// <summary>Writes an assistant content the Granite template composed: its think tags (which it wrote, or the
    /// reply generated) as tags, the rest as data.</summary>
    private static void GraniteText(ChatTemplateWriter w, string text)
    {
        int pos = 0;
        while (pos < text.Length)
        {
            int open = text.IndexOf("<think>", pos, StringComparison.Ordinal);
            int close = text.IndexOf("</think>", pos, StringComparison.Ordinal);
            int at = open < 0 ? close : close < 0 ? open : Math.Min(open, close);
            if (at < 0)
            {
                w.Data(text[pos..]);
                return;
            }
            w.Data(text[pos..at]);
            string tag = at == open ? "<think>" : "</think>";
            w.Template(tag);
            pos = at + tag.Length;
        }
    }

    /// <summary>The Granite template's tool_to_json: the spec's members but defer_loading and strict, keys printed
    /// unescaped, values with tojson.</summary>
    private static string GraniteToolJson(JsonNode spec)
    {
        if (spec is not JsonObject o)
        {
            return PyJson.Dumps(spec);
        }
        var sb = new StringBuilder("{");
        bool first = true;
        foreach ((string key, JsonNode? value) in o)
        {
            if (key is "defer_loading" or "strict")
            {
                continue;
            }
            sb.Append(first ? "" : ", ").Append('"').Append(key).Append("\": ").Append(PyJson.Dumps(value));
            first = false;
        }
        return sb.Append('}').ToString();
    }
}
