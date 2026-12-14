using System.Text.Json;
using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>Qwen4 (models/templates/Qwen4-35B-A3B.jinja): a system turn "Reasoning effort is set to {effort}." (with
/// the tools after it) always comes first; developer messages render as system; system, user and tool contents are
/// taken as given (tool results in their own <c>tool</c> turn, a text-only run of them reordered to the call order by
/// tool_call_id), assistant turns render compactly as <c>&lt;think&gt;{reasoning}&lt;/think&gt;{content}{calls}</c>
/// with Qwen3-Coder XML calls and keep their reasoning in every turn unless preserve_thinking is off; the generation
/// prompt is <c>&lt;think&gt;</c>, closed right away (<c>&lt;think&gt;&lt;/think&gt;</c>) when thinking is off. One
/// deviation: an assistant content holding a think block (a reply stored as generated, "reasoning&lt;/think&gt;answer")
/// has it split off into the reasoning, where the template would keep it in the content, so the turn re-renders as it
/// was generated. Renders images; takes a reasoning effort (<see cref="Efforts"/>).</summary>
internal sealed class Qwen4ChatTemplate : ChatTemplateBase
{
    public static Qwen4ChatTemplate Instance { get; } = new();

    public override ChatTemplateKind Kind => ChatTemplateKind.Qwen4;
    public override bool SupportsImages => true;
    public override bool SupportsReasoningEffort => true;
    public override bool PreservesThinking => true;
    public override ToolCallSyntax ToolCallSyntax => ToolCallSyntax.Xml;

    /// <summary>Calls follow the closed think block directly.</summary>
    public override string AfterThink => "";

    /// <summary>The reasoning efforts (<c>reasoning_effort</c>); thinking on defaults to high, off is off.</summary>
    public static IReadOnlyList<string> Efforts { get; } = ["xhigh", "high", "low", "off"];

    public override string GenerationPrompt(bool enableThinking, string? reasoningEffort = null) =>
        Effort(enableThinking, reasoningEffort) == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";

    /// <summary>The effort the template settles on, raising where it raises.</summary>
    public static string Effort(bool enableThinking, string? reasoningEffort)
    {
        if (reasoningEffort is not null && !Efforts.Contains(reasoningEffort))
        {
            throw new ArgumentException(
                $"Unexpected reasoning effort {reasoningEffort}. Supported efforts are xhigh, high, low and off.", nameof(reasoningEffort));
        }
        if (enableThinking)
        {
            // The template's default (enable_thinking unset) behaves like true here, but also accepts "off".
            return reasoningEffort ?? "high";
        }
        if (reasoningEffort is not null && reasoningEffort != "off")
        {
            throw new ArgumentException(
                $"Conflicting thinking settings: enable_thinking=false with reasoning_effort={reasoningEffort}.", nameof(reasoningEffort));
        }
        return "off";
    }

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        string effort = Effort(o.EnableThinking, o.ReasoningEffort);
        w.Template("<|im_start|>system\nReasoning effort is set to " + effort + ".");
        if (o.Tools is { Count: > 0 } tools)
        {
            w.Template("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            foreach (JsonNode tool in tools)
            {
                w.Data(PyJson.Dumps(Qwen4Tool(tool)));
                w.Template("\n");
            }
            w.Template("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        w.Template("<|im_end|>\n");

        IReadOnlyList<ChatMessage> ordered = OrderToolResults(messages);
        int lastUser = -1;
        if (!o.PreserveThinking)
        {
            for (int i = 0; i < ordered.Count; i++)
            {
                if (ordered[i].Role == "user")
                {
                    lastUser = i;
                }
            }
        }
        for (int i = 0; i < ordered.Count; i++)
        {
            ChatMessage m = ordered[i];
            string role = m.Role == "developer" ? "system" : m.Role;
            switch (role)
            {
                case "system" or "user":
                    w.Template($"<|im_start|>{role}\n");
                    w.Data(m.Content);
                    w.Template("<|im_end|>\n");
                    break;
                case "tool":
                    w.Template("<|im_start|>tool\n");
                    w.Data(m.Content);
                    w.Template("\n<|im_end|>\n");
                    break;
                case "assistant":
                    string content = m.Content;
                    string reasoning = m.ReasoningContent ?? "";
                    int close = content.LastIndexOf("</think>", StringComparison.Ordinal);
                    if (m.ReasoningContent is null && close >= 0)
                    {
                        string before = content[..close];
                        int open = before.LastIndexOf("<think>", StringComparison.Ordinal);
                        reasoning = open >= 0 ? before[(open + "<think>".Length)..] : before;
                        content = content[(close + "</think>".Length)..];
                    }
                    reasoning = i < lastUser ? "" : reasoning.Trim();
                    // The template prefills "</think>" when effort is off and there is no reasoning; the text is the same.
                    w.Template("<|im_start|>assistant\n<think>");
                    w.Data(reasoning);
                    w.Template("</think>");
                    w.Data(content.Trim());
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
                            w.Data(value is JsonValue v && v.GetValueKind() == JsonValueKind.String ? v.GetValue<string>() : PyJson.Dumps(value));
                            w.Template("\n</parameter>\n");
                        }
                        w.Template("</function>\n</tool_call>");
                    }
                    w.Template("<|im_end|>\n");
                    break;
                default:
                    throw new ArgumentException(
                        $"Unexpected message role {m.Role}. Supported roles are system, developer, user, assistant and tool.", nameof(messages));
            }
        }
        if (o.AddGenerationPrompt)
        {
            w.Template(GenerationPrompt(o.EnableThinking, o.ReasoningEffort));
        }
    }

    /// <summary>A tool definition as the Qwen4 template prints it: <c>{"type": "function", "function": ...}</c> whatever
    /// shape it was given in.</summary>
    private static JsonNode Qwen4Tool(JsonNode tool)
    {
        if (tool is not JsonObject o)
        {
            throw new ArgumentException($"Unexpected tool spec {tool.ToJsonString()}. Expected a function schema dict.", "tools");
        }
        if (o.TryGetPropertyValue("function", out JsonNode? function))
        {
            return o["type"] is JsonValue t && t.GetValueKind() == JsonValueKind.String && t.GetValue<string>() == "function"
                ? o
                : new JsonObject { ["type"] = "function", ["function"] = function?.DeepClone() };
        }
        return new JsonObject { ["type"] = "function", ["function"] = o.DeepClone() };
    }

    /// <summary>The Qwen4 template's reordering of tool results: a run of tool messages whose tool_call_ids all name
    /// calls of the latest assistant message is put in the order of those calls (stable); any other run stays as it
    /// is.</summary>
    private static List<ChatMessage> OrderToolResults(IReadOnlyList<ChatMessage> messages)
    {
        var result = new List<ChatMessage>(messages.Count);
        var callIds = new List<string>();
        var pending = new List<(int Position, ChatMessage Message)>();
        bool unresolved = false;
        void FlushRun()
        {
            if (!unresolved)
            {
                pending = pending.OrderBy(p => p.Position).ToList(); // OrderBy is stable, like Jinja's sort
            }
            result.AddRange(pending.Select(p => p.Message));
            pending.Clear();
            unresolved = false;
        }
        foreach (ChatMessage m in messages)
        {
            if (m.Role != "tool")
            {
                FlushRun();
                if (m.Role == "assistant")
                {
                    callIds = m.ToolCalls.Where(c => c.Id is not null).Select(c => c.Id!).ToList();
                }
                result.Add(m);
                continue;
            }
            int position = m.ToolCallId is null ? -1 : callIds.IndexOf(m.ToolCallId);
            if (position < 0)
            {
                unresolved = true;
            }
            pending.Add((position, m));
        }
        FlushRun();
        return result;
    }
}
