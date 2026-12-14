using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>Qwen2.5 (the Qwen2.5 GGUFs' template): ChatML with a default system prompt ("You are Qwen, created by
/// Alibaba Cloud. You are a helpful assistant.") when the conversation has none; contents as given; tools and calls as
/// Qwen3's (calls <c>&lt;tool_call&gt;\n{"name": ..., "arguments": ...}\n&lt;/tool_call&gt;</c>, each after a
/// newline); no thinking.</summary>
internal sealed class Qwen25ChatTemplate : ChatTemplateBase
{
    public static Qwen25ChatTemplate Instance { get; } = new();

    public override ChatTemplateKind Kind => ChatTemplateKind.Qwen25;
    public override bool Thinks => false;
    public override ToolCallSyntax ToolCallSyntax => ToolCallSyntax.Json;

    public override string GenerationPrompt(bool enableThinking, string? reasoningEffort = null) => "<|im_start|>assistant\n";

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        const string DefaultSystem = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
        bool firstSystem = messages.Count > 0 && messages[0].Role == "system";
        w.Template("<|im_start|>system\n");
        if (firstSystem)
        {
            w.Data(messages[0].Content);
        }
        else
        {
            w.Template(DefaultSystem);
        }
        if (o.Tools is { Count: > 0 } tools)
        {
            w.Template("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            foreach (JsonNode tool in tools)
            {
                w.Template("\n");
                w.Data(PyJson.Dumps(tool));
            }
            // The template's Jinja string literal keeps the doubled braces.
            w.Template("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>");
        }
        w.Template("<|im_end|>\n");

        for (int i = 0; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            if (m.Role == "user" || (m.Role == "system" && i > 0) || (m.Role == "assistant" && m.ToolCalls.Count == 0))
            {
                w.Template($"<|im_start|>{m.Role}\n");
                w.Data(m.Content);
                w.Template("<|im_end|>\n");
            }
            else if (m.Role == "assistant")
            {
                w.Template("<|im_start|>assistant");
                if (m.Content.Length > 0)
                {
                    w.Template("\n");
                    w.Data(m.Content);
                }
                foreach (ToolCall call in m.ToolCalls)
                {
                    w.Template("\n<tool_call>\n{\"name\": \"");
                    w.Data(call.Name);
                    w.Template("\", \"arguments\": ");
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
