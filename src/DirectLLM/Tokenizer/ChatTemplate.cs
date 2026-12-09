using System.Text;

namespace DirectLLM.Tokenizer;

public sealed record ChatMessage(string Role, string Content)
{
    public static ChatMessage System(string content) => new("system", content);
    public static ChatMessage User(string content) => new("user", content);
    public static ChatMessage Assistant(string content) => new("assistant", content);
}

/// <summary>The ChatML flavours DirectLLM renders (without tools).</summary>
public enum ChatTemplateKind
{
    /// <summary>Qwen3 (models/templates/Qwen-Qwen3-0.6B.jinja): contents as given; thinking is on unless the
    /// generation prompt adds an empty think block.</summary>
    Qwen3,

    /// <summary>Qwen3.5: contents trimmed; past replies keep their reasoning only after the last user message; the
    /// generation prompt opens a think block (<c>&lt;think&gt;\n</c>) with thinking on, an empty one without.</summary>
    Qwen35,
}

/// <summary>ChatML as Qwen3 and Qwen3.5 render it (see <see cref="ChatTemplateKind"/>): past assistant turns lose
/// their &lt;think&gt; block; the generation prompt opens an assistant turn and, with thinking disabled, adds an empty
/// think block.</summary>
public static class ChatTemplate
{
    /// <summary>True if the GGUF template looks like ChatML (uses &lt;|im_start|&gt; / &lt;|im_end|&gt;).</summary>
    public static bool LooksLikeChatMl(string? template) =>
        template != null && template.Contains("<|im_start|>", StringComparison.Ordinal) && template.Contains("<|im_end|>", StringComparison.Ordinal);

    /// <summary>The flavour for a model: Qwen3.5 by architecture, or by its template opening the think block in the
    /// generation prompt when thinking is enabled.</summary>
    public static ChatTemplateKind Detect(string? template, string architecture) =>
        architecture.StartsWith("qwen35", StringComparison.Ordinal) ||
        template?.Contains("enable_thinking is defined and enable_thinking is true", StringComparison.Ordinal) == true
            ? ChatTemplateKind.Qwen35
            : ChatTemplateKind.Qwen3;

    public static string Render(IEnumerable<ChatMessage> messages, bool addGenerationPrompt = true, bool enableThinking = true,
        ChatTemplateKind kind = ChatTemplateKind.Qwen3)
    {
        if (kind == ChatTemplateKind.Qwen35)
        {
            return RenderQwen35(messages.ToList(), addGenerationPrompt, enableThinking);
        }
        var sb = new StringBuilder();
        foreach (ChatMessage m in messages)
        {
            string content = m.Content;
            if (m.Role == "assistant")
            {
                content = StripThinking(content);
            }
            sb.Append("<|im_start|>").Append(m.Role).Append('\n').Append(content).Append("<|im_end|>\n");
        }
        if (addGenerationPrompt)
        {
            sb.Append("<|im_start|>assistant\n");
            if (!enableThinking)
            {
                sb.Append("<think>\n\n</think>\n\n");
            }
        }
        return sb.ToString();
    }

    /// <summary>Renders message <paramref name="index"/> of <paramref name="messages"/> alone (no generation prompt),
    /// as <see cref="Render"/> renders it within the whole conversation: with Qwen3.5 an assistant reply after the
    /// last user message keeps its reasoning.</summary>
    public static string RenderTurn(IReadOnlyList<ChatMessage> messages, int index, ChatTemplateKind kind = ChatTemplateKind.Qwen3)
    {
        if (kind != ChatTemplateKind.Qwen35)
        {
            return Render([messages[index]], addGenerationPrompt: false, kind: kind);
        }
        var sb = new StringBuilder();
        AppendQwen35(sb, messages[index], keepReasoning: index > LastQuery(messages));
        return sb.ToString();
    }

    /// <summary>Removes a leading reasoning block: the text after the last &lt;/think&gt;, leading newlines trimmed.</summary>
    public static string StripThinking(string content)
    {
        int end = content.LastIndexOf("</think>", StringComparison.Ordinal);
        return end < 0 ? content : content[(end + "</think>".Length)..].TrimStart('\n');
    }

    /// <summary>The Qwen3.5 GGUF template (tokenizer.chat_template of Qwen3.5-0.8B) without tools and images.</summary>
    private static string RenderQwen35(List<ChatMessage> messages, bool addGenerationPrompt, bool enableThinking)
    {
        var sb = new StringBuilder();
        int lastQuery = LastQuery(messages);
        for (int i = 0; i < messages.Count; i++)
        {
            AppendQwen35(sb, messages[i], keepReasoning: i > lastQuery);
        }
        if (addGenerationPrompt)
        {
            sb.Append("<|im_start|>assistant\n").Append(enableThinking ? "<think>\n" : "<think>\n\n</think>\n\n");
        }
        return sb.ToString();
    }

    /// <summary>Index of the last user message (the last message when there is none).</summary>
    private static int LastQuery(IReadOnlyList<ChatMessage> messages)
    {
        for (int i = messages.Count - 1; i >= 0; i--)
        {
            if (messages[i].Role == "user")
            {
                return i;
            }
        }
        return messages.Count - 1;
    }

    private static void AppendQwen35(StringBuilder sb, ChatMessage m, bool keepReasoning)
    {
        string content = m.Content.Trim();
        if (m.Role == "assistant")
        {
            string reasoning = "";
            int close = content.IndexOf("</think>", StringComparison.Ordinal);
            if (close >= 0)
            {
                string before = content[..close].TrimEnd('\n');
                int open = before.LastIndexOf("<think>", StringComparison.Ordinal);
                reasoning = (open >= 0 ? before[(open + "<think>".Length)..] : before).TrimStart('\n');
                content = content[(content.LastIndexOf("</think>", StringComparison.Ordinal) + "</think>".Length)..]
                    .TrimStart('\n');
            }
            reasoning = reasoning.Trim();
            sb.Append("<|im_start|>assistant\n");
            if (keepReasoning)
            {
                sb.Append("<think>\n").Append(reasoning).Append("\n</think>\n\n");
            }
            sb.Append(content).Append("<|im_end|>\n");
        }
        else
        {
            sb.Append("<|im_start|>").Append(m.Role).Append('\n').Append(content).Append("<|im_end|>\n");
        }
    }
}
