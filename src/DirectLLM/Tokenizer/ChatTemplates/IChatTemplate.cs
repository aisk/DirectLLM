using DirectLLM.Runtime;

namespace DirectLLM.Tokenizer;

/// <summary>One family's chat format, as its GGUF's Jinja template renders it (tests/DirectLLM.Tests/Data/templates
/// holds the templates and renders of them): the prompt, the reasoning switch, and what the reply parsers need to read
/// a reply (the think tags, the tool call syntax, the tags that end a turn). The architecture picks it
/// (<see cref="IModelArchitecture.ChatTemplate"/>); callers ask it instead of testing the family. Derive from
/// <see cref="ChatTemplateBase"/> and list the instance in <see cref="ChatTemplate.All"/>.</summary>
internal interface IChatTemplate
{
    /// <summary>The template's name, for messages and for picking it by name (<see cref="ChatTemplate.For"/>).</summary>
    ChatTemplateKind Kind { get; }

    /// <summary>True if a GGUF's template source looks like this format (an unexpected one only draws a warning).</summary>
    bool LooksLike(string? ggufTemplate);

    /// <summary>True if the template renders image parts (<see cref="ChatTemplate.VisionStart"/>...).</summary>
    bool SupportsImages { get; }

    /// <summary>True if the template has a thinking mode: a think block the generation prompt opens or closes.</summary>
    bool Thinks { get; }

    /// <summary>True if the template takes a reasoning effort (<see cref="ChatTemplateOptions.ReasoningEffort"/>), not
    /// only thinking on or off.</summary>
    bool SupportsReasoningEffort { get; }

    /// <summary>True if the template takes preserve_thinking (<see cref="ChatTemplateOptions.PreserveThinking"/>).</summary>
    bool PreservesThinking { get; }

    /// <summary>The tags around a think block.</summary>
    string ThinkOpen { get; }
    string ThinkClose { get; }

    /// <summary>The template options for <paramref name="effort"/>: thinking on or off, and the effort name where the
    /// template takes one.</summary>
    (bool EnableThinking, string? TemplateEffort) Reasoning(ReasoningEffort effort);

    /// <summary>The rendered conversation as text and tags (<see cref="ChatSegment"/>); throws
    /// <see cref="ArgumentException"/> where the template raises, <see cref="NotSupportedException"/> for images the
    /// template cannot render. <see cref="ChatTemplateOptions.Kind"/> is ignored.</summary>
    List<ChatSegment> RenderSegments(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options);

    /// <summary>Template text after the last message that opens the assistant reply.</summary>
    string GenerationPrompt(bool enableThinking, string? reasoningEffort = null);

    /// <summary>How the model writes its tool calls.</summary>
    ToolCallSyntax ToolCallSyntax { get; }

    /// <summary>The control tokens of a call the reply parser reads, so the output must render them.</summary>
    IReadOnlyList<string> ToolCallTags { get; }

    /// <summary>What goes between a closed think block and the calls of a reply that thought first.</summary>
    string AfterThink { get; }

    /// <summary>The opening of a forced call: any call (<paramref name="name"/> null, tool_choice required) or a call of
    /// <paramref name="name"/>; the model writes the rest.</summary>
    List<ChatSegment> ForcedToolCall(string? name);

    /// <summary>The tags that end a turn: generation stops at them.</summary>
    IReadOnlyList<string> StopTags { get; }
}

/// <summary>How a model writes its tool calls.</summary>
internal enum ToolCallSyntax
{
    /// <summary>Qwen3 and Qwen2.5 (Hermes): <c>&lt;tool_call&gt;\n{"name": "f", "arguments": {...}}\n&lt;/tool_call&gt;</c>.</summary>
    Json,

    /// <summary>Qwen3.5, Qwen4 and Granite 4.2 (Qwen3-Coder XML): <c>&lt;tool_call&gt;\n&lt;function=f&gt;\n&lt;parameter=k&gt;\nvalue\n&lt;/parameter&gt;\n&lt;/function&gt;\n&lt;/tool_call&gt;</c>.</summary>
    Xml,

    /// <summary>Llama 3.x: the reply is a JSON object <c>{"name": "f", "parameters": {...}}</c>, optionally after
    /// <c>&lt;|python_tag|&gt;</c>; text before it makes the reply an answer.</summary>
    BareJson,
}
