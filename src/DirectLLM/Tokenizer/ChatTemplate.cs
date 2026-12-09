using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>One chat message. <paramref name="ReasoningContent"/>: an earlier assistant reply's reasoning given
/// separately (OpenAI's reasoning_content); the Qwen3.5 template then takes the content as it is instead of splitting
/// a think block off it.</summary>
public sealed record ChatMessage(string Role, string Content, string? ReasoningContent = null)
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

    /// <summary>Qwen3.5: contents trimmed; past replies keep their reasoning only after the last user message; tool
    /// results become user turns of &lt;tool_response&gt; blocks; the generation prompt opens a think block
    /// (<c>&lt;think&gt;\n</c>) with thinking on, an empty one without. Invalid conversations throw
    /// <see cref="ArgumentException"/> where the template raises (a system message after the first, an unknown role,
    /// no user query); an empty list renders only the generation prompt.</summary>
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
        int lastQuery = ValidateQwen35(messages);
        if (messages[index].Role == "tool")
        {
            throw new NotSupportedException("Tool results render as part of a user turn: use Render");
        }
        var sb = new StringBuilder();
        AppendQwen35(sb, messages[index], keepReasoning: index > lastQuery);
        return sb.ToString();
    }

    /// <summary>Removes a leading reasoning block: the text after the last &lt;/think&gt;, leading newlines trimmed.</summary>
    public static string StripThinking(string content)
    {
        int end = content.LastIndexOf("</think>", StringComparison.Ordinal);
        return end < 0 ? content : content[(end + "</think>".Length)..].TrimStart('\n');
    }

    /// <summary>The Qwen3.5 GGUF template (tokenizer.chat_template of Qwen3.5-0.8B) without tool definitions, tool
    /// calls and images.</summary>
    private static string RenderQwen35(List<ChatMessage> messages, bool addGenerationPrompt, bool enableThinking)
    {
        var sb = new StringBuilder();
        int lastQuery = ValidateQwen35(messages);
        for (int i = 0; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            if (m.Role != "tool")
            {
                AppendQwen35(sb, m, keepReasoning: i > lastQuery);
                continue;
            }
            // Consecutive tool results share one user turn (the template opens it only after another role).
            if (i > 0 && messages[i - 1].Role != "tool")
            {
                sb.Append("<|im_start|>user");
            }
            sb.Append("\n<tool_response>\n").Append(m.Content.Trim()).Append("\n</tool_response>");
            if (i == messages.Count - 1 || messages[i + 1].Role != "tool")
            {
                sb.Append("<|im_end|>\n");
            }
        }
        if (addGenerationPrompt)
        {
            sb.Append("<|im_start|>assistant\n").Append(enableThinking ? "<think>\n" : "<think>\n\n</think>\n\n");
        }
        return sb.ToString();
    }

    /// <summary>Checks a conversation as the Qwen3.5 template does (it raises on these) and returns the index of the
    /// last user query: the last user message that is not only a &lt;tool_response&gt; block (-1 for no
    /// messages).</summary>
    private static int ValidateQwen35(IReadOnlyList<ChatMessage> messages)
    {
        int lastQuery = -1;
        for (int i = 0; i < messages.Count; i++)
        {
            switch (messages[i].Role)
            {
                case "system" when i > 0:
                    throw new ArgumentException("System message must be at the beginning.", nameof(messages));
                case "system" or "assistant" or "tool":
                    break;
                case "user":
                    string content = messages[i].Content.Trim();
                    if (!(content.StartsWith("<tool_response>", StringComparison.Ordinal) &&
                          content.EndsWith("</tool_response>", StringComparison.Ordinal)))
                    {
                        lastQuery = i;
                    }
                    break;
                default:
                    throw new ArgumentException($"Unexpected message role '{messages[i].Role}'.", nameof(messages));
            }
        }
        if (messages.Count > 0 && lastQuery < 0)
        {
            throw new ArgumentException("No user query found in messages.", nameof(messages));
        }
        return lastQuery;
    }

    private static void AppendQwen35(StringBuilder sb, ChatMessage m, bool keepReasoning)
    {
        string content = m.Content.Trim();
        if (m.Role == "assistant")
        {
            string reasoning = "";
            int close = content.IndexOf("</think>", StringComparison.Ordinal);
            if (m.ReasoningContent is not null)
            {
                // Given separately: the content is used as it is, even with a think block in it.
                reasoning = m.ReasoningContent;
            }
            else if (close >= 0)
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
