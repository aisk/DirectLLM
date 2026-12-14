using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>Llama 3.x (the Llama 3.1 and 3.2 GGUFs' template): <c>&lt;|begin_of_text|&gt;</c>, then header-delimited
/// turns ending in <c>&lt;|eot_id|&gt;</c>; the system turn always comes first with the knowledge cut-off and today's
/// date (<see cref="ChatTemplateOptions.Date"/>), and "Environment: ipython" when there are tools; contents trimmed;
/// tools as indented JSON in the first user turn (the template's default tools_in_user_message); a call is the reply's
/// whole content, <c>{"name": ..., "parameters": ...}</c> (one per message), and the model may open it with
/// <c>&lt;|python_tag|&gt;</c> and end it with <c>&lt;|eom_id|&gt;</c>; tool results (<c>tool</c> or <c>ipython</c>
/// messages) in <c>ipython</c> turns, JSON-quoted as the template's <c>tojson</c> does. No thinking.</summary>
internal sealed class Llama3ChatTemplate : ChatTemplateBase
{
    public static Llama3ChatTemplate Instance { get; } = new();

    /// <summary>The tag Llama 3.1+ may write before a call.</summary>
    public const string PythonTag = "<|python_tag|>";

    public override ChatTemplateKind Kind => ChatTemplateKind.Llama3;
    public override bool Thinks => false;
    public override ToolCallSyntax ToolCallSyntax => ToolCallSyntax.BareJson;
    public override IReadOnlyList<string> ToolCallTags { get; } = [PythonTag];
    public override IReadOnlyList<string> StopTags { get; } = ["<|eot_id|>", "<|eom_id|>"];

    /// <summary>Header-delimited turns (<c>&lt;|start_header_id|&gt;</c>), not ChatML.</summary>
    public override bool LooksLike(string? ggufTemplate) =>
        ggufTemplate?.Contains("<|start_header_id|>", StringComparison.Ordinal) == true;

    public override string GenerationPrompt(bool enableThinking, string? reasoningEffort = null) =>
        "<|start_header_id|>assistant<|end_header_id|>\n\n";

    protected override void Render(ChatTemplateWriter w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        DateOnly date = o.Date ?? DateOnly.FromDateTime(DateTime.Now);
        IReadOnlyList<JsonNode>? tools = o.Tools is { Count: > 0 } t ? t : null;
        int start = 0;
        string system = "";
        if (messages.Count > 0 && messages[0].Role == "system")
        {
            system = messages[0].Content.Trim();
            start = 1;
        }
        w.Template("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n");
        if (tools is not null)
        {
            w.Template("Environment: ipython\n");
        }
        w.Template("Cutting Knowledge Date: December 2023\nToday Date: "
            + date.ToString("dd MMM yyyy", System.Globalization.CultureInfo.InvariantCulture) + "\n\n");
        w.Data(system);
        w.Template("<|eot_id|>");

        if (tools is not null)
        {
            // The tools go into the first message after the system one, which must exist.
            if (start >= messages.Count)
            {
                throw new ArgumentException(
                    "Cannot put tools in the first user message when there's no first user message!", nameof(messages));
            }
            w.Template("<|start_header_id|>user<|end_header_id|>\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n");
            foreach (JsonNode tool in tools)
            {
                w.Data(PyJson.Dumps(tool, 4));
                w.Template("\n\n");
            }
            w.Data(messages[start].Content.Trim());
            w.Template("<|eot_id|>");
            start++;
        }

        for (int i = start; i < messages.Count; i++)
        {
            ChatMessage m = messages[i];
            if (m.Role is "tool" or "ipython")
            {
                // A string is iterable to Jinja, so the template's tojson branch quotes it.
                w.Template("<|start_header_id|>ipython<|end_header_id|>\n\n");
                w.Data(PyJson.Dumps(JsonValue.Create(m.Content)));
                w.Template("<|eot_id|>");
            }
            else if (m.ToolCalls.Count > 0)
            {
                if (m.ToolCalls.Count != 1)
                {
                    throw new ArgumentException("This model only supports single tool-calls at once!", nameof(messages));
                }
                ToolCall call = m.ToolCalls[0];
                w.Template("<|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"");
                w.Data(call.Name);
                w.Template("\", \"parameters\": ");
                w.Data(TryParse(call.Arguments, out JsonNode? args) ? PyJson.Dumps(args) : call.Arguments);
                w.Template("}<|eot_id|>");
            }
            else
            {
                w.Template($"<|start_header_id|>{m.Role}<|end_header_id|>\n\n");
                w.Data(m.Content.Trim());
                w.Template("<|eot_id|>");
            }
        }
        if (o.AddGenerationPrompt)
        {
            w.Template(GenerationPrompt(o.EnableThinking));
        }
    }
}
