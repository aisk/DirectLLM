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
/// <summary>The chat formats DirectLLM renders, by name: each is an <see cref="IChatTemplate"/> class
/// (<see cref="ChatTemplate.For"/>) that renders as its GGUF's Jinja template does (tests/DirectLLM.Tests/Data holds the
/// templates and renders of them).</summary>
internal enum ChatTemplateKind
{
    /// <summary><see cref="Qwen3ChatTemplate"/>.</summary>
    Qwen3,

    /// <summary><see cref="Qwen35ChatTemplate"/>.</summary>
    Qwen35,

    /// <summary><see cref="Qwen4ChatTemplate"/>.</summary>
    Qwen4,

    /// <summary><see cref="Qwen25ChatTemplate"/>.</summary>
    Qwen25,

    /// <summary><see cref="Llama3ChatTemplate"/>.</summary>
    Llama3,

    /// <summary><see cref="GraniteChatTemplate"/>.</summary>
    Granite,
}

/// <summary>How to render a conversation.</summary>
internal sealed record ChatTemplateOptions
{
    /// <summary>The template the static <see cref="ChatTemplate"/> methods render with; an <see cref="IChatTemplate"/>
    /// renders as itself and ignores it.</summary>
    public ChatTemplateKind Kind { get; init; } = ChatTemplateKind.Qwen3;
    public bool AddGenerationPrompt { get; init; } = true;
    public bool EnableThinking { get; init; } = true;

    /// <summary>Templates with <see cref="IChatTemplate.SupportsReasoningEffort"/> only (Qwen4: one of
    /// <see cref="Qwen4ChatTemplate.Efforts"/>), null for the default of <see cref="EnableThinking"/>.</summary>
    public string? ReasoningEffort { get; init; }

    /// <summary>Tool definitions as the request gives them (OpenAI's <c>{"type": "function", "function": {...}}</c>);
    /// null or empty renders none.</summary>
    public IReadOnlyList<JsonNode>? Tools { get; init; }

    /// <summary>Templates with <see cref="IChatTemplate.PreservesThinking"/> only (Qwen4): keep the reasoning of
    /// replies before the last user message (the template's default).</summary>
    public bool PreserveThinking { get; init; } = true;

    /// <summary>Llama 3 only: the date the system turn gives (its <c>strftime_now("%d %b %Y")</c>); null for
    /// today.</summary>
    public DateOnly? Date { get; init; }
}

/// <summary>A piece of a rendered prompt: text, or one of the template's own tags (<see cref="ChatTemplate.Tags"/>),
/// which the tokenizer must read as its special token. Text holds message data and template text alike: the
/// tokenizer matches no special token in it, control or tag-shaped user-defined (<see cref="BpeTokenizer.EncodeText"/>),
/// so message contents and tool results cannot inject a tag.</summary>
internal readonly record struct ChatSegment(string Text, bool IsTag)
{
    /// <summary>The image this segment stands for (its text is the <c>&lt;|image_pad|&gt;</c> tag, which the prompt
    /// repeats once per image token: <see cref="Runtime.Engine.TokenizePrompt"/>), or null.</summary>
    public ImageData? Image { get; init; }
}

/// <summary>The chat templates (<see cref="All"/>, one <see cref="IChatTemplate"/> class each) and what they share: the
/// tags, image parts, tokenizing a render. The static render methods pick the template by
/// <see cref="ChatTemplateOptions.Kind"/>; the engine renders with its own (<see cref="Runtime.Engine.Template"/>).</summary>
internal static class ChatTemplate
{
    /// <summary>Every template DirectLLM renders.</summary>
    public static IReadOnlyList<IChatTemplate> All { get; } =
    [
        Qwen3ChatTemplate.Instance, Qwen35ChatTemplate.Instance, Qwen4ChatTemplate.Instance, Qwen25ChatTemplate.Instance,
        Llama3ChatTemplate.Instance, GraniteChatTemplate.Instance,
    ];

    /// <summary>The template named <paramref name="kind"/>.</summary>
    public static IChatTemplate For(ChatTemplateKind kind) => All.First(t => t.Kind == kind);

    /// <summary>The tags the templates write that are special tokens of the vocabularies.</summary>
    public static IReadOnlyList<string> Tags { get; } =
        ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
            VisionStart, ImagePad, VisionEnd, "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"];

    /// <summary>The tags around an image's tokens (Qwen3.5 and Qwen4); the image is <see cref="ImagePad"/> repeated
    /// once per token.</summary>
    public const string VisionStart = "<|vision_start|>", ImagePad = "<|image_pad|>", VisionEnd = "<|vision_end|>";

    // Markers stand for images inside message content until the render splits them out. The process-wide random part
    // keeps message text from forging one.
    private const char MarkerClose = '';
    private static readonly string MarkerPrefix = "" + Guid.NewGuid().ToString("N");

    /// <summary>The text that stands for <paramref name="image"/> in <see cref="ChatMessage.Content"/>
    /// (<see cref="ChatMessage.FromParts"/> writes it); the render puts the image's tags there.</summary>
    public static string ImageMarker(ImageData image) => $"{MarkerPrefix}{image.Hash:x16}{MarkerClose}";

    /// <summary>True if the GGUF template looks like ChatML (uses &lt;|im_start|&gt; / &lt;|im_end|&gt;).</summary>
    public static bool LooksLikeChatMl(string? template) =>
        template != null && template.Contains("<|im_start|>", StringComparison.Ordinal) && template.Contains("<|im_end|>", StringComparison.Ordinal);

    /// <summary>True if the GGUF template looks like the one <paramref name="kind"/> renders.</summary>
    public static bool LooksLike(ChatTemplateKind kind, string? template) => For(kind).LooksLike(template);

    /// <summary>True if the GGUF template opens the think block in the generation prompt when thinking is enabled
    /// (Qwen3.5's flavour). The model's architecture picks the flavour (<c>IModelArchitecture.ChatTemplate</c>).</summary>
    public static bool OpensThinkBlock(string? template) =>
        template?.Contains("enable_thinking is defined and enable_thinking is true", StringComparison.Ordinal) == true;

    /// <summary>The Qwen4 reasoning efforts (<see cref="Qwen4ChatTemplate.Efforts"/>).</summary>
    public static IReadOnlyList<string> Qwen4Efforts => Qwen4ChatTemplate.Efforts;

    /// <summary>The effort the Qwen4 template settles on, raising where it raises (<see cref="Qwen4ChatTemplate.Effort"/>).</summary>
    public static string Qwen4Effort(bool enableThinking, string? reasoningEffort) => Qwen4ChatTemplate.Effort(enableThinking, reasoningEffort);

    /// <summary>Renders <paramref name="messages"/> with the template <paramref name="kind"/>.
    /// <paramref name="reasoningEffort"/> (Qwen4 only): one of <see cref="Qwen4Efforts"/>, null for the default of
    /// <paramref name="enableThinking"/>; a conflicting combination throws <see cref="ArgumentException"/> as the
    /// template raises.</summary>
    public static string Render(IEnumerable<ChatMessage> messages, bool addGenerationPrompt = true, bool enableThinking = true,
        ChatTemplateKind kind = ChatTemplateKind.Qwen3, string? reasoningEffort = null) =>
        Render(messages.ToList(), new ChatTemplateOptions
        {
            Kind = kind, AddGenerationPrompt = addGenerationPrompt, EnableThinking = enableThinking, ReasoningEffort = reasoningEffort,
        });

    /// <summary>Renders <paramref name="messages"/> with <paramref name="options"/>.</summary>
    public static string Render(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options) =>
        string.Concat(RenderSegments(messages, options).Select(s => s.Text));

    /// <summary><see cref="IChatTemplate.RenderSegments"/> of the template <see cref="ChatTemplateOptions.Kind"/>.</summary>
    public static List<ChatSegment> RenderSegments(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options) =>
        For(options.Kind).RenderSegments(messages, options);

    /// <summary><see cref="IChatTemplate.GenerationPrompt"/> of the template <paramref name="kind"/>.</summary>
    public static string GenerationPrompt(bool enableThinking, ChatTemplateKind kind, string? reasoningEffort = null) =>
        For(kind).GenerationPrompt(enableThinking, reasoningEffort);

    /// <summary>Replaces each image marker in the text segments by the image's tags, as the templates render an
    /// image part: <c>&lt;|vision_start|&gt;&lt;|image_pad|&gt;&lt;|vision_end|&gt;</c>.</summary>
    internal static List<ChatSegment> SplitImages(List<ChatSegment> segments, IReadOnlyList<ChatMessage> messages)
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

    /// <summary>Tokenizes a rendered conversation: tags as special tokens, text as plain text with no special token,
    /// not even a user-defined tag such as Qwen3's &lt;tool_call&gt; (<see cref="BpeTokenizer.EncodeText"/>). Text runs
    /// end only at tags, so for a conversation whose data holds no tag text the ids are those of encoding the whole
    /// rendered text.</summary>
    public static List<int> Tokenize(BpeTokenizer tok, IEnumerable<ChatSegment> segments)
    {
        var ids = new List<int>();
        foreach (ChatSegment s in segments)
        {
            ids.AddRange(Tokenize(tok, s));
        }
        return ids;
    }

    /// <summary>The ids of one segment: a tag as its special token, text with <see cref="BpeTokenizer.EncodeText"/>.</summary>
    public static List<int> Tokenize(BpeTokenizer tok, ChatSegment segment) =>
        segment.IsTag ? tok.Encode(segment.Text, parseSpecial: true) : tok.EncodeText(segment.Text);

    /// <summary>Removes a leading reasoning block: the text after the last &lt;/think&gt;, leading newlines trimmed.</summary>
    public static string StripThinking(string content)
    {
        int end = content.LastIndexOf("</think>", StringComparison.Ordinal);
        return end < 0 ? content : content[(end + "</think>".Length)..].TrimStart('\n');
    }
}
