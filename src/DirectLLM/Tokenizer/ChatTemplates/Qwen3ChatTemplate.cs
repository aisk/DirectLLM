using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>Qwen3 (the Qwen3 GGUFs' template, models/templates/Qwen-Qwen3-0.6B.jinja): contents as given; a reply keeps
/// its reasoning only after the last user query (a user message that is not a &lt;tool_response&gt;) and only when it
/// has some or is the last message; tools are JSON lines in the system turn and calls are
/// <c>&lt;tool_call&gt;\n{"name": ..., "arguments": ...}\n&lt;/tool_call&gt;</c>; tool results become user turns of
/// &lt;tool_response&gt; blocks; thinking is on unless the generation prompt adds an empty think block.</summary>
internal sealed class Qwen3ChatTemplate : ChatTemplateBase
{
    public static Qwen3ChatTemplate Instance { get; } = new();

    public override ChatTemplateKind Kind => ChatTemplateKind.Qwen3;
    public override ToolCallSyntax ToolCallSyntax => ToolCallSyntax.Json;

    public override string GenerationPrompt(bool enableThinking, string? reasoningEffort = null) =>
        enableThinking ? "<|im_start|>assistant\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        bool firstSystem = messages.Count > 0 && messages[0].Role == "system";
        if (o.Tools is { Count: > 0 } tools)
        {
            w.Template("<|im_start|>system\n");
            if (firstSystem)
            {
                w.Data(messages[0].Content);
                w.Template("\n\n");
            }
            w.Template("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            foreach (JsonNode tool in tools)
            {
                w.Template("\n");
                w.Data(PyJson.Dumps(tool));
            }
            w.Template("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
        }
        else if (firstSystem)
        {
            w.Template("<|im_start|>system\n");
            w.Data(messages[0].Content);
            w.Template("<|im_end|>\n");
        }

        int lastQuery = messages.Count - 1;
        for (int i = messages.Count - 1; i >= 0; i--)
        {
            string c = messages[i].Content;
            if (messages[i].Role == "user" &&
                !(c.Contains("<tool_response>", StringComparison.Ordinal) && c.Contains("</tool_response>", StringComparison.Ordinal)))
            {
                lastQuery = i;
                break;
            }
        }

        for (int i = 0; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            if (m.Role == "user" || (m.Role == "system" && i > 0))
            {
                w.Template($"<|im_start|>{m.Role}\n");
                w.Data(m.Content);
                w.Template("<|im_end|>\n");
            }
            else if (m.Role == "assistant")
            {
                string content = m.Content;
                string reasoning = "";
                if (m.ReasoningContent is not null)
                {
                    reasoning = m.ReasoningContent;
                }
                else if (content.Contains("</think>", StringComparison.Ordinal))
                {
                    (reasoning, content) = SplitThink(content);
                }
                w.Template("<|im_start|>assistant\n");
                if (i > lastQuery && (i == messages.Count - 1 || reasoning.Length > 0))
                {
                    w.Template("<think>\n");
                    w.Data(reasoning.Trim('\n'));
                    w.Template("\n</think>\n\n");
                    w.Data(content.TrimStart('\n'));
                }
                else
                {
                    w.Data(content);
                }
                for (int k = 0; k < m.ToolCalls.Count; k++)
                {
                    if ((k == 0 && content.Length > 0) || k > 0)
                    {
                        w.Template("\n");
                    }
                    ToolCall call = m.ToolCalls[k];
                    w.Template("<tool_call>\n{\"name\": \"");
                    w.Data(call.Name);
                    w.Template("\", \"arguments\": ");
                    // The server hands the template parsed arguments (tojson); text that is not JSON goes as it is.
                    w.Data(TryParse(call.Arguments, out JsonNode? args) ? PyJson.Dumps(args) : call.Arguments);
                    w.Template("}\n</tool_call>");
                }
                w.Template("<|im_end|>\n");
            }
            else if (m.Role == "tool")
            {
                if (i == 0 || messages[i - 1].Role != "tool")
                {
                    w.Template("<|im_start|>user");
                }
                w.Template("\n<tool_response>\n");
                w.Data(m.Content);
                w.Template("\n</tool_response>");
                if (i == messages.Count - 1 || messages[i + 1].Role != "tool")
                {
                    w.Template("<|im_end|>\n");
                }
            }
        }
        if (o.AddGenerationPrompt)
        {
            w.Template(GenerationPrompt(o.EnableThinking));
        }
    }
}
