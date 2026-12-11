using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Vision;

namespace DirectLLM.Tokenizer;

/// <summary>A function call of an assistant message. <paramref name="Arguments"/>: the arguments as JSON text (OpenAI's
/// <c>function.arguments</c> string), normally an object. <paramref name="Id"/>: the call id tool results refer to.</summary>
public sealed record ToolCall(string Name, string Arguments, string? Id = null);

/// <summary>One chat message. <paramref name="ReasoningContent"/>: an earlier assistant reply's reasoning given
/// separately (OpenAI's reasoning_content); the templates then take the content as it is instead of splitting a think
/// block off it. <see cref="ToolCalls"/>: an assistant message's function calls; <see cref="ToolCallId"/>: the call a
/// <c>tool</c> message answers.</summary>
public sealed record ChatMessage(string Role, string Content, string? ReasoningContent = null)
{
    public IReadOnlyList<ToolCall> ToolCalls { get; init; } = [];
    public string? ToolCallId { get; init; }

    public static ChatMessage System(string content) => new("system", content);
    public static ChatMessage User(string content) => new("user", content);
    public static ChatMessage Assistant(string content) => new("assistant", content);
    public static ChatMessage Tool(string content, string? toolCallId = null) => new("tool", content) { ToolCallId = toolCallId };

    /// <summary>The images of the content, each standing where <see cref="ChatTemplate.ImageMarker"/> of it appears
    /// in <see cref="Content"/>. Build such a message with <see cref="FromParts"/>.</summary>
    public IReadOnlyList<ImageData> Images { get; init; } = [];

    /// <summary>A message whose content mixes text and images, in order (OpenAI's content parts).</summary>
    public static ChatMessage FromParts(string role, IEnumerable<ChatPart> parts)
    {
        var text = new StringBuilder();
        var images = new List<ImageData>();
        foreach (ChatPart p in parts)
        {
            if (p.Image is { } image)
            {
                text.Append(ChatTemplate.ImageMarker(image));
                images.Add(image);
            }
            else
            {
                text.Append(p.Text);
            }
        }
        return new ChatMessage(role, text.ToString()) { Images = images };
    }

    /// <summary>A user message of text and images.</summary>
    public static ChatMessage User(params IEnumerable<ChatPart> parts) => FromParts("user", parts);
}

/// <summary>A part of a message's content: text, or an image.</summary>
public sealed record ChatPart
{
    public string? Text { get; private init; }
    public ImageData? Image { get; private init; }

    public static ChatPart FromText(string text) => new() { Text = text };
    public static ChatPart FromImage(ImageData image) => new() { Image = image };

    public static implicit operator ChatPart(string text) => FromText(text);
    public static implicit operator ChatPart(ImageData image) => FromImage(image);
}

/// <summary>The ChatML flavours DirectLLM renders, each as its GGUF's Jinja template does (tests/DirectLLM.Tests/Data
/// holds the templates and renders of them). Media parts are not rendered.</summary>
public enum ChatTemplateKind
{
    /// <summary>Qwen3 (the Qwen3 GGUFs' template, models/templates/Qwen-Qwen3-0.6B.jinja): contents as given; a reply
    /// keeps its reasoning only after the last user query (a user message that is not a &lt;tool_response&gt;) and
    /// only when it has some or is the last message; tools are JSON lines in the system turn and calls are
    /// <c>&lt;tool_call&gt;\n{"name": ..., "arguments": ...}\n&lt;/tool_call&gt;</c>; tool results become user turns
    /// of &lt;tool_response&gt; blocks; thinking is on unless the generation prompt adds an empty think block.</summary>
    Qwen3,

    /// <summary>Qwen3.5: contents trimmed; past replies keep their reasoning only after the last user query; tools are
    /// JSON lines in the system turn and calls the Qwen3-Coder XML (<c>&lt;function=name&gt;</c>,
    /// <c>&lt;parameter=key&gt;</c>); tool results become user turns of &lt;tool_response&gt; blocks; the generation
    /// prompt opens a think block (<c>&lt;think&gt;\n</c>) with thinking on, an empty one without. Invalid
    /// conversations throw <see cref="ArgumentException"/> where the template raises (a system message after the
    /// first, an unknown role, no user query); an empty list renders only the generation prompt.</summary>
    Qwen35,

    /// <summary>Qwen4 (models/templates/Qwen4-35B-A3B.jinja): a system turn "Reasoning effort is set to {effort}."
    /// (with the tools after it) always comes first; developer messages render as system; system, user and tool
    /// contents are taken as given (tool results in their own <c>tool</c> turn, a text-only run of them reordered to
    /// the call order by tool_call_id), assistant turns render compactly as
    /// <c>&lt;think&gt;{reasoning}&lt;/think&gt;{content}{calls}</c> with Qwen3-Coder XML calls and keep their
    /// reasoning in every turn unless preserve_thinking is off; the generation prompt is <c>&lt;think&gt;</c>, closed
    /// right away (<c>&lt;think&gt;&lt;/think&gt;</c>) when thinking is off. One deviation: an assistant content
    /// holding a think block (a reply stored as generated, "reasoning&lt;/think&gt;answer") has it split off into the
    /// reasoning, where the template would keep it in the content, so the turn re-renders as it was generated.</summary>
    Qwen4,

    /// <summary>Qwen2.5 (the Qwen2.5 GGUFs' template): ChatML with a default system prompt ("You are Qwen, created by
    /// Alibaba Cloud. You are a helpful assistant.") when the conversation has none; contents as given; tools and calls
    /// as Qwen3's (calls <c>&lt;tool_call&gt;\n{"name": ..., "arguments": ...}\n&lt;/tool_call&gt;</c>, each after a
    /// newline); no thinking.</summary>
    Qwen25,

    /// <summary>Llama 3.x (the Llama 3.2 GGUFs' template): <c>&lt;|begin_of_text|&gt;</c>, then header-delimited turns
    /// ending in <c>&lt;|eot_id|&gt;</c>; the system turn always comes first with the knowledge cut-off and today's
    /// date (<see cref="ChatTemplateOptions.Date"/>); contents trimmed; tools as indented JSON in the first user turn;
    /// a call is the reply's whole content, <c>{"name": ..., "parameters": ...}</c> (one per message); tool results
    /// in <c>ipython</c> turns, JSON-quoted as the template's <c>tojson</c> does. No thinking.</summary>
    Llama3,

    /// <summary>Granite 4.x (the Granite 4.2 GGUFs' template): ChatML, a system turn always (empty without a system
    /// message) with the tools after it in Qwen3.5's format; assistant turns carry a think block
    /// (<c>&lt;think&gt;&lt;/think&gt;</c> when empty), truncated to the answer before the last user message; calls
    /// as Qwen3-Coder XML; the generation prompt opens a think block, or closes an empty one without thinking.</summary>
    Granite,
}

/// <summary>How to render a conversation.</summary>
public sealed record ChatTemplateOptions
{
    public ChatTemplateKind Kind { get; init; } = ChatTemplateKind.Qwen3;
    public bool AddGenerationPrompt { get; init; } = true;
    public bool EnableThinking { get; init; } = true;

    /// <summary>Qwen4 only: one of <see cref="ChatTemplate.Qwen4Efforts"/>, null for the default of
    /// <see cref="EnableThinking"/>.</summary>
    public string? ReasoningEffort { get; init; }

    /// <summary>Tool definitions as the request gives them (OpenAI's <c>{"type": "function", "function": {...}}</c>);
    /// null or empty renders none.</summary>
    public IReadOnlyList<JsonNode>? Tools { get; init; }

    /// <summary>Qwen4 only: keep the reasoning of replies before the last user message (the template's default).</summary>
    public bool PreserveThinking { get; init; } = true;

    /// <summary>Llama 3 only: the date the system turn gives (its <c>strftime_now("%d %b %Y")</c>); null for
    /// today.</summary>
    public DateOnly? Date { get; init; }
}

/// <summary>A piece of a rendered prompt: text, or one of the template's own tags (<see cref="ChatTemplate.Tags"/>),
/// which the tokenizer must read as its special token. Text holds message data and template text alike: the
/// tokenizer does not parse control tokens in it, so message contents cannot inject them.</summary>
public readonly record struct ChatSegment(string Text, bool IsTag)
{
    /// <summary>The image this segment stands for (its text is the <c>&lt;|image_pad|&gt;</c> tag, which the prompt
    /// repeats once per image token: <see cref="Runtime.Engine.TokenizePrompt"/>), or null.</summary>
    public ImageData? Image { get; init; }
}

/// <summary>Renders conversations as the Qwen GGUF templates do (see <see cref="ChatTemplateKind"/>), and tokenizes
/// them with the template's tags as special tokens and the message data as plain text.</summary>
public static class ChatTemplate
{
    /// <summary>The tags the templates write that are special tokens of the Qwen vocabularies.</summary>
    public static IReadOnlyList<string> Tags { get; } =
        ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
            VisionStart, ImagePad, VisionEnd, "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"];

    /// <summary>The tags around an image's tokens (Qwen3.5 and Qwen4); the image is <see cref="ImagePad"/> repeated
    /// once per token.</summary>
    public const string VisionStart = "<|vision_start|>", ImagePad = "<|image_pad|>", VisionEnd = "<|vision_end|>";

    // Markers stand for images inside message content until the render splits them out. The process-wide random part
    // keeps message text from forging one.
    private const char MarkerClose = '\uE001';
    private static readonly string MarkerPrefix = "\uE000" + Guid.NewGuid().ToString("N");

    /// <summary>The text that stands for <paramref name="image"/> in <see cref="ChatMessage.Content"/>
    /// (<see cref="ChatMessage.FromParts"/> writes it); the render puts the image's tags there.</summary>
    public static string ImageMarker(ImageData image) => $"{MarkerPrefix}{image.Hash:x16}{MarkerClose}";

    /// <summary>True if the template kind renders images (Qwen3.5 and Qwen4; Qwen3 has no vision tower).</summary>
    public static bool SupportsImages(ChatTemplateKind kind) => kind is ChatTemplateKind.Qwen35 or ChatTemplateKind.Qwen4;

    /// <summary>True if the GGUF template looks like ChatML (uses &lt;|im_start|&gt; / &lt;|im_end|&gt;).</summary>
    public static bool LooksLikeChatMl(string? template) =>
        template != null && template.Contains("<|im_start|>", StringComparison.Ordinal) && template.Contains("<|im_end|>", StringComparison.Ordinal);

    /// <summary>True if the GGUF template looks like the one <paramref name="kind"/> renders: ChatML, or Llama 3's
    /// header-delimited turns.</summary>
    public static bool LooksLike(ChatTemplateKind kind, string? template) => kind == ChatTemplateKind.Llama3
        ? template?.Contains("<|start_header_id|>", StringComparison.Ordinal) == true
        : LooksLikeChatMl(template);

    /// <summary>True if the template kind has a thinking mode (a think block the generation prompt opens or
    /// closes).</summary>
    public static bool Thinks(ChatTemplateKind kind) => kind is not (ChatTemplateKind.Qwen25 or ChatTemplateKind.Llama3);

    /// <summary>True if the GGUF template opens the think block in the generation prompt when thinking is enabled
    /// (Qwen3.5's flavour). The model's architecture picks the flavour (<c>IModelArchitecture.ChatTemplate</c>).</summary>
    public static bool OpensThinkBlock(string? template) =>
        template?.Contains("enable_thinking is defined and enable_thinking is true", StringComparison.Ordinal) == true;

    /// <summary>The Qwen4 reasoning efforts (<c>reasoning_effort</c>); thinking on defaults to high, off is off.</summary>
    public static IReadOnlyList<string> Qwen4Efforts { get; } = ["xhigh", "high", "low", "off"];

    /// <summary>Renders <paramref name="messages"/>. <paramref name="reasoningEffort"/> (Qwen4 only): one of
    /// <see cref="Qwen4Efforts"/>, null for the default of <paramref name="enableThinking"/>; a conflicting
    /// combination throws <see cref="ArgumentException"/> as the template raises.</summary>
    public static string Render(IEnumerable<ChatMessage> messages, bool addGenerationPrompt = true, bool enableThinking = true,
        ChatTemplateKind kind = ChatTemplateKind.Qwen3, string? reasoningEffort = null) =>
        Render(messages.ToList(), new ChatTemplateOptions
        {
            Kind = kind, AddGenerationPrompt = addGenerationPrompt, EnableThinking = enableThinking, ReasoningEffort = reasoningEffort,
        });

    /// <summary>Renders <paramref name="messages"/> with <paramref name="options"/>.</summary>
    public static string Render(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options) =>
        string.Concat(RenderSegments(messages, options).Select(s => s.Text));

    /// <summary>The rendered conversation as text and tags (<see cref="ChatSegment"/>); throws
    /// <see cref="ArgumentException"/> where the template raises.</summary>
    public static List<ChatSegment> RenderSegments(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options)
    {
        var w = new Writer();
        switch (options.Kind)
        {
            case ChatTemplateKind.Qwen4:
                RenderQwen4(w, messages, options);
                break;
            case ChatTemplateKind.Qwen35:
                RenderQwen35(w, messages, options);
                break;
            case ChatTemplateKind.Qwen25:
                RenderQwen25(w, messages, options);
                break;
            case ChatTemplateKind.Llama3:
                RenderLlama3(w, messages, options);
                break;
            case ChatTemplateKind.Granite:
                RenderGranite(w, messages, options);
                break;
            default:
                RenderQwen3(w, messages, options);
                break;
        }
        List<ChatSegment> segments = w.Finish();
        if (messages.Any(m => m.Images.Count > 0))
        {
            if (!SupportsImages(options.Kind))
            {
                throw new NotSupportedException($"The {options.Kind} template has no image input");
            }
            segments = SplitImages(segments, messages);
        }
        return segments;
    }

    /// <summary>Replaces each image marker in the text segments by the image's tags, as the templates render an
    /// image part: <c>&lt;|vision_start|&gt;&lt;|image_pad|&gt;&lt;|vision_end|&gt;</c>.</summary>
    private static List<ChatSegment> SplitImages(List<ChatSegment> segments, IReadOnlyList<ChatMessage> messages)
    {
        var images = new Dictionary<ulong, ImageData>();
        foreach (ImageData image in messages.SelectMany(m => m.Images))
        {
            images.TryAdd(image.Hash, image);
        }
        var result = new List<ChatSegment>();
        foreach (ChatSegment s in segments)
        {
            if (s.IsTag)
            {
                result.Add(s);
                continue;
            }
            string text = s.Text;
            int pos = 0;
            while (true)
            {
                int at = text.IndexOf(MarkerPrefix, pos, StringComparison.Ordinal);
                int close = at < 0 ? -1 : text.IndexOf(MarkerClose, at + MarkerPrefix.Length);
                if (close < 0)
                {
                    if (pos < text.Length)
                    {
                        result.Add(new ChatSegment(text[pos..], false));
                    }
                    break;
                }
                if (at > pos)
                {
                    result.Add(new ChatSegment(text[pos..at], false));
                }
                string hex = text[(at + MarkerPrefix.Length)..close];
                if (!ulong.TryParse(hex, System.Globalization.NumberStyles.HexNumber, null, out ulong hash)
                    || !images.TryGetValue(hash, out ImageData? image))
                {
                    throw new ArgumentException("An image marker in a message has no image");
                }
                result.Add(new ChatSegment(VisionStart, true));
                result.Add(new ChatSegment(ImagePad, true) { Image = image });
                result.Add(new ChatSegment(VisionEnd, true));
                pos = close + 1;
            }
        }
        return result;
    }

    /// <summary>Tokenizes a rendered conversation: tags as special tokens, text without parsing control tokens (user-defined
    /// ones such as Qwen3's &lt;think&gt; still match, as in the whole-text encoding). Text runs end only at tags, so for
    /// a conversation whose data holds no control-token text the ids are those of encoding the whole rendered text.</summary>
    public static List<int> Tokenize(BpeTokenizer tok, IEnumerable<ChatSegment> segments)
    {
        var ids = new List<int>();
        foreach (ChatSegment s in segments)
        {
            ids.AddRange(tok.Encode(s.Text, parseSpecial: s.IsTag));
        }
        return ids;
    }

    /// <summary>Template text after the last message that opens the assistant reply.</summary>
    public static string GenerationPrompt(bool enableThinking, ChatTemplateKind kind, string? reasoningEffort = null) => kind switch
    {
        ChatTemplateKind.Qwen4 => Qwen4Effort(enableThinking, reasoningEffort) == "off"
            ? "<|im_start|>assistant\n<think></think>"
            : "<|im_start|>assistant\n<think>",
        ChatTemplateKind.Qwen35 => enableThinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ChatTemplateKind.Qwen25 => "<|im_start|>assistant\n",
        ChatTemplateKind.Llama3 => "<|start_header_id|>assistant<|end_header_id|>\n\n",
        ChatTemplateKind.Granite => enableThinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>",
        _ => enableThinking ? "<|im_start|>assistant\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    };

    /// <summary>The effort the Qwen4 template settles on, raising where it raises.</summary>
    public static string Qwen4Effort(bool enableThinking, string? reasoningEffort)
    {
        if (reasoningEffort is not null && !Qwen4Efforts.Contains(reasoningEffort))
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

    /// <summary>Removes a leading reasoning block: the text after the last &lt;/think&gt;, leading newlines trimmed.</summary>
    public static string StripThinking(string content)
    {
        int end = content.LastIndexOf("</think>", StringComparison.Ordinal);
        return end < 0 ? content : content[(end + "</think>".Length)..].TrimStart('\n');
    }

    // ------------------------------------------------------------------ Qwen3

    private static void RenderQwen3(Writer w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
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
            w.Template(GenerationPrompt(o.EnableThinking, ChatTemplateKind.Qwen3));
        }
    }

    /// <summary>The Qwen3 / Qwen3.5 split of a content holding &lt;/think&gt;: the reasoning before the first
    /// &lt;/think&gt; (after its last &lt;think&gt;), the content after the last one.</summary>
    private static (string Reasoning, string Content) SplitThink(string content)
    {
        string before = content[..content.IndexOf("</think>", StringComparison.Ordinal)].TrimEnd('\n');
        int open = before.LastIndexOf("<think>", StringComparison.Ordinal);
        string reasoning = (open >= 0 ? before[(open + "<think>".Length)..] : before).TrimStart('\n');
        string rest = content[(content.LastIndexOf("</think>", StringComparison.Ordinal) + "</think>".Length)..].TrimStart('\n');
        return (reasoning, rest);
    }

    // ------------------------------------------------------------------ Qwen3.5

    private const string Qwen35ToolsHeader = "# Tools\n\nYou have access to the following functions:\n\n<tools>";

    private const string Qwen35ToolsFooter =
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

    private static void RenderQwen35(Writer w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        int lastQuery = ValidateQwen35(messages);
        bool firstSystem = messages.Count > 0 && messages[0].Role == "system";
        if (o.Tools is { Count: > 0 } tools)
        {
            w.Template("<|im_start|>system\n" + Qwen35ToolsHeader);
            foreach (JsonNode tool in tools)
            {
                w.Template("\n");
                w.Data(PyJson.Dumps(tool));
            }
            w.Template(Qwen35ToolsFooter);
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
            w.Template(GenerationPrompt(o.EnableThinking, ChatTemplateKind.Qwen35));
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

    // ------------------------------------------------------------------ Qwen4

    private static void RenderQwen4(Writer w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
    {
        string effort = Qwen4Effort(o.EnableThinking, o.ReasoningEffort);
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
            w.Template(GenerationPrompt(o.EnableThinking, ChatTemplateKind.Qwen4, o.ReasoningEffort));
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

    // ------------------------------------------------------------------ Qwen2.5

    private static void RenderQwen25(Writer w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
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
            w.Template(GenerationPrompt(o.EnableThinking, ChatTemplateKind.Qwen25));
        }
    }

    // ------------------------------------------------------------------ Llama 3

    private static void RenderLlama3(Writer w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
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
            w.Template(GenerationPrompt(o.EnableThinking, ChatTemplateKind.Llama3));
        }
    }

    // ------------------------------------------------------------------ Granite

    private static void RenderGranite(Writer w, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions o)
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
            w.Template(Qwen35ToolsFooter);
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
            w.Template(GenerationPrompt(o.EnableThinking, ChatTemplateKind.Granite));
        }
    }

    /// <summary>One Granite assistant turn. <paramref name="truncated"/>: before the last user message, where the
    /// template keeps only the answer after the think block (truncate_history_thinking).</summary>
    private static void RenderGraniteAssistant(Writer w, ChatMessage m, bool truncated)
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
    private static void GraniteText(Writer w, string text)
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

    // ------------------------------------------------------------------ shared

    /// <summary>The arguments of a call as the Qwen3.5 / Qwen4 templates read them: an object's members in order. Empty
    /// text is no arguments; anything else that is not an object raises, as the templates do.</summary>
    private static IEnumerable<(string Key, JsonNode? Value)> Arguments(ToolCall call)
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

    private static bool TryParse(string json, out JsonNode? node)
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

    /// <summary>Collects the rendered prompt: template text is split at <see cref="Tags"/>, data is kept whole; adjacent
    /// text merges into one segment.</summary>
    private sealed class Writer
    {
        private readonly List<ChatSegment> _segments = [];
        private readonly StringBuilder _text = new();

        public void Data(string s) => _text.Append(s);

        public void Template(string s)
        {
            int pos = 0;
            while (pos < s.Length)
            {
                int at = -1;
                string? tag = null;
                foreach (string t in Tags)
                {
                    int i = s.IndexOf(t, pos, StringComparison.Ordinal);
                    if (i >= 0 && (at < 0 || i < at))
                    {
                        at = i;
                        tag = t;
                    }
                }
                if (tag is null)
                {
                    _text.Append(s, pos, s.Length - pos);
                    return;
                }
                _text.Append(s, pos, at - pos);
                FlushText();
                _segments.Add(new ChatSegment(tag, true));
                pos = at + tag.Length;
            }
        }

        private void FlushText()
        {
            if (_text.Length > 0)
            {
                _segments.Add(new ChatSegment(_text.ToString(), false));
                _text.Clear();
            }
        }

        public List<ChatSegment> Finish()
        {
            FlushText();
            return _segments;
        }
    }
}
