using System.Text.Json.Serialization;
using DirectLLM.App.Localization;
using DirectLLM.Tokenizer;

namespace DirectLLM.App.Storage;

/// <summary>One message as stored: the text, the thinking part of an answer, and how the answer ended.</summary>
public sealed class StoredMessage
{
    /// <summary>"user" or "assistant".</summary>
    [JsonPropertyName("role")] public required string Role { get; set; }

    [JsonPropertyName("content")] public string Content { get; set; } = "";

    /// <summary>The user's images, file names in the store's <c>images\</c> folder (<see cref="ConversationStore.SaveImage"/>),
    /// shown before the text and sent before it.</summary>
    [JsonPropertyName("images")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<string>? Images { get; set; }

    [JsonPropertyName("reasoning")] public string? Reasoning { get; set; }

    /// <summary>An answer that used tools: the calls and their results before <see cref="Content"/>, in order (each
    /// assistant step with its calls, then a "tool" turn per call). <see cref="Content"/> and <see cref="Reasoning"/>
    /// are the last step's.</summary>
    [JsonPropertyName("toolTurns")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<StoredToolTurn>? ToolTurns { get; set; }

    /// <summary>Seconds spent thinking, for "Thought for N s".</summary>
    [JsonPropertyName("thoughtSeconds")] public double? ThoughtSeconds { get; set; }

    /// <summary>"120 tokens · 210 tok/s", with "stopped" or "length limit".</summary>
    [JsonPropertyName("stats")] public string? Stats { get; set; }

    /// <summary>Why the answer failed, when it did.</summary>
    [JsonPropertyName("error")] public string? Error { get; set; }

    /// <summary>Why a finished answer stopped short, when it did not end by itself ("the context is full").</summary>
    [JsonPropertyName("notice")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Notice { get; set; }

    /// <summary>The model that wrote the answer.</summary>
    [JsonPropertyName("model")] public string? Model { get; set; }

    [JsonPropertyName("time")] public DateTimeOffset Time { get; set; }
}

/// <summary>One tool call of a stored step.</summary>
public sealed class StoredToolCall
{
    [JsonPropertyName("id")] public string? Id { get; set; }

    [JsonPropertyName("name")] public required string Name { get; set; }

    /// <summary>The arguments, a JSON object as text.</summary>
    [JsonPropertyName("arguments")] public string Arguments { get; set; } = "{}";
}

/// <summary>A step of an answer that used tools (<see cref="StoredMessage.ToolTurns"/>): an assistant message with its
/// calls, or a "tool" message with one call's result.</summary>
public sealed class StoredToolTurn
{
    /// <summary>"assistant" or "tool".</summary>
    [JsonPropertyName("role")] public required string Role { get; set; }

    [JsonPropertyName("content")] public string Content { get; set; } = "";

    [JsonPropertyName("reasoning")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Reasoning { get; set; }

    [JsonPropertyName("toolCalls")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public List<StoredToolCall>? ToolCalls { get; set; }

    /// <summary>The call a "tool" turn answers.</summary>
    [JsonPropertyName("toolCallId")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ToolCallId { get; set; }

    public static StoredToolTurn From(ChatMessage m) => new()
    {
        Role = m.Role,
        Content = m.Content,
        Reasoning = m.ReasoningContent,
        ToolCalls = m.ToolCalls.Count > 0 ? [.. m.ToolCalls.Select(c => new StoredToolCall { Id = c.Id, Name = c.Name, Arguments = c.Arguments })] : null,
        ToolCallId = m.ToolCallId,
    };

    public ChatMessage ToMessage() => new(Role, Content, string.IsNullOrEmpty(Reasoning) ? null : Reasoning)
    {
        ToolCalls = ToolCalls?.Select(c => new ToolCall(c.Name, c.Arguments, c.Id)).ToList() ?? [],
        ToolCallId = ToolCallId,
    };
}

/// <summary>A conversation as stored, one JSON file each (docs/design-app.md 7.6).</summary>
public sealed class Conversation
{
    public const int CurrentSchema = 1;

    [JsonPropertyName("schema")] public int Schema { get; set; } = CurrentSchema;

    [JsonPropertyName("id")] public string Id { get; set; } = Guid.NewGuid().ToString("N");

    [JsonPropertyName("title")] public string Title { get; set; } = Loc.Get("Chat_NewChat");

    /// <summary>The title was typed by the user (else it comes from the first message).</summary>
    [JsonPropertyName("titleSet")] public bool TitleSet { get; set; }

    [JsonPropertyName("created")] public DateTimeOffset Created { get; set; }

    [JsonPropertyName("updated")] public DateTimeOffset Updated { get; set; }

    /// <summary>"off", "default", "high": the reasoning effort the conversation uses.</summary>
    [JsonPropertyName("reasoning")] public string? Reasoning { get; set; }

    [JsonPropertyName("messages")] public List<StoredMessage> Messages { get; set; } = [];

    /// <summary>A title from the first user message: its first line, at most 48 characters.</summary>
    public static string TitleFrom(string text)
    {
        string line = text.Trim().Split('\n', 2)[0].Trim();
        if (line.Length == 0)
        {
            return Loc.Get("Chat_NewChat");
        }
        if (line.Length <= 48)
        {
            return line;
        }
        int cut = char.IsHighSurrogate(line[46]) ? 46 : 47;
        return line[..cut].TrimEnd() + "…";
    }
}
