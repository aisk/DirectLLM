using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>Qwen3.5: contents trimmed; past replies keep their reasoning only after the last user query; tools are JSON
/// lines in the system turn and calls the Qwen3-Coder XML (<c>&lt;function=name&gt;</c>, <c>&lt;parameter=key&gt;</c>);
/// tool results become user turns of &lt;tool_response&gt; blocks; the generation prompt opens a think block
/// (<c>&lt;think&gt;\n</c>) with thinking on, an empty one without. Invalid conversations throw
/// <see cref="ArgumentException"/> where the template raises (a system message after the first, an unknown role, no
/// user query); an empty list renders only the generation prompt. Renders images.</summary>
internal sealed class Qwen35ChatTemplate : ChatTemplateBase
{
    public static Qwen35ChatTemplate Instance { get; } = new();

    public override ChatTemplateKind Kind => ChatTemplateKind.Qwen35;
    public override bool SupportsImages => true;
    public override ToolCallSyntax ToolCallSyntax => ToolCallSyntax.Xml;

    public override string GenerationPrompt(bool enableThinking, string? reasoningEffort = null) =>
        enableThinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    private const string ToolsHeader = "# Tools\n\nYou have access to the following functions:\n\n<tools>";

    /// <summary>The tool instructions after the definitions (Granite 4.2 writes them too).</summary>
    internal const string ToolsFooter =
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        int lastQuery = ValidateQwen35(messages);
        bool firstSystem = messages.Count > 0 && messages[0].Role == "system";
        if (o.Tools is { Count: > 0 } tools)
        {
            w.Template("<|im_start|>system\n" + ToolsHeader);
            foreach (JsonNode tool in tools)
            {
                w.Template("\n");
                w.Data(PyJson.Dumps(tool));
            }
            w.Template(ToolsFooter);
            string system = firstSystem ? messages[0].Content.Trim() : "";
            if (system.Length > 0)
            {
                w.Template("\n\n");
                w.Data(system);
            }
            w.Template("<|im_end|>\n");
        }
        else if (firstSystem)
        {
            w.Template("<|im_start|>system\n");
            w.Data(messages[0].Content.Trim());
            w.Template("<|im_end|>\n");
        }

        for (int i = 0; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            string content = m.Content.Trim();
            switch (m.Role)
            {
                case "system":
                    break;
                case "user":
                    w.Template("<|im_start|>user\n");
                    w.Data(content);
                    w.Template("<|im_end|>\n");
                    break;
                case "assistant":
                    string reasoning = "";
                    if (m.ReasoningContent is not null)
                    {
                        // Given separately: the content is used as it is, even with a think block in it.
                        reasoning = m.ReasoningContent;
                    }
                    else if (content.Contains("</think>", StringComparison.Ordinal))
                    {
                        (reasoning, content) = SplitThink(content);
                    }
                    reasoning = reasoning.Trim();
                    w.Template("<|im_start|>assistant\n");
                    if (i > lastQuery)
                    {
                        w.Template("<think>\n");
                        w.Data(reasoning);
                        w.Template("\n</think>\n\n");
                    }
                    w.Data(content);
                    for (int k = 0; k < m.ToolCalls.Count; k++)
                    {
                        w.Template(k > 0 ? "\n<tool_call>\n<function=" : content.Trim().Length > 0 ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
                        w.Data(m.ToolCalls[k].Name);
                        w.Template(">\n");
                        foreach ((string key, JsonNode? value) in Arguments(m.ToolCalls[k]))
                        {
                            w.Template("<parameter=");
                            w.Data(key);
                            w.Template(">\n");
                            w.Data(value is JsonObject or JsonArray ? PyJson.Dumps(value) : PyJson.Str(value));
                            w.Template("\n</parameter>\n");
                        }
                        w.Template("</function>\n</tool_call>");
                    }
                    w.Template("<|im_end|>\n");
                    break;
                case "tool":
                    // Consecutive tool results share one user turn (the template opens it only after another role).
                    if (i > 0 && messages[i - 1].Role != "tool")
                    {
                        w.Template("<|im_start|>user");
                    }
                    w.Template("\n<tool_response>\n");
                    w.Data(content);
                    w.Template("\n</tool_response>");
                    if (i == messages.Count - 1 || messages[i + 1].Role != "tool")
                    {
                        w.Template("<|im_end|>\n");
                    }
                    break;
            }
        }
        if (o.AddGenerationPrompt)
        {
            w.Template(GenerationPrompt(o.EnableThinking));
        }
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
}
