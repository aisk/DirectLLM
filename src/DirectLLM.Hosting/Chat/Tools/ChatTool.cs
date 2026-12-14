using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat.Tools;

/// <summary>A tool the app runs itself: its definition for the model, what it does with the arguments, and the short
/// text the transcript shows after "Used name: " (the host, the expression).</summary>
/// <param name="Parameters">The JSON schema of the arguments (an object schema).</param>
/// <param name="Run">Runs the call; the string goes back to the model. Throwing reports "Error: message" instead.</param>
/// <param name="Summary">A short description of a call from its arguments (empty: none).</param>
public sealed record ChatTool(string Name, string Description, JsonObject Parameters,
    Func<JsonObject, CancellationToken, Task<string>> Run, Func<JsonObject, string> Summary)
{
    /// <summary>The definition in the chat completions shape <see cref="ChatTurn.Tools"/> takes.</summary>
    public JsonNode Definition => new JsonObject
    {
        ["type"] = "function",
        ["function"] = new JsonObject
        {
            ["name"] = Name,
            ["description"] = Description,
            ["parameters"] = Parameters.DeepClone(),
        },
    };

    /// <summary>The arguments of a call as an object: a JSON object, or empty when they are missing or not one.</summary>
    public static JsonObject Arguments(string arguments)
    {
        try
        {
            return JsonNode.Parse(arguments.Length == 0 ? "{}" : arguments) as JsonObject ?? [];
        }
        catch (JsonException)
        {
            return [];
        }
    }

    /// <summary>"Used fetch_url: example.com" for a call of <paramref name="tool"/> (or of an unknown name).</summary>
    public static string Line(ChatTool? tool, string name, string arguments)
    {
        string summary = tool?.Summary(Arguments(arguments)) ?? "";
        return summary.Length > 0 ? $"Used {name}: {summary}" : $"Used {name}";
    }
}

/// <summary>One call the loop ran or is running: <see cref="Result"/> is null until it ends.</summary>
public sealed record ToolRun(string Id, string Name, string Arguments, string Line)
{
    public string? Result { get; init; }
}

/// <summary>Which templates the tools are offered with.</summary>
public static class ChatTools
{
    /// <summary>True when the template knows how its model writes tool calls (one of the syntaxes the reply parser
    /// reads), so a call can be read back.</summary>
    internal static bool Supports(IChatTemplate template) =>
        template.ToolCallSyntax is ToolCallSyntax.Json or ToolCallSyntax.Xml or ToolCallSyntax.BareJson;
}
