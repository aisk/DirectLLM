using System.Text.Json.Nodes;

namespace DirectLLM.Server;

/// <summary>An error reported to the client in the OpenAI error shape: {"error":{"message","type","code"}}.</summary>
public sealed class ApiException(int status, string message, string type = "invalid_request_error", string? code = null, string? param = null)
    : Exception(message)
{
    public int Status { get; } = status;
    public string Type { get; } = type;
    public string? Code { get; } = code;
    public string? Param { get; } = param;

    /// <summary>For context_length_exceeded: the prompt's tokens and the context size, when known.</summary>
    public int? PromptTokens { get; init; }
    public int? ContextSize { get; init; }

    /// <summary>For context_length_exceeded: the output the check counted, and the most prompt tokens the request could
    /// have had (null when the prompt fits and the token limit does not).</summary>
    public int? OutputTokens { get; init; }
    public int? MaxPromptTokens { get; init; }

    public static ApiException BadRequest(string message, string? param = null, string? code = null) =>
        new(400, message, "invalid_request_error", code, param);

    public JsonObject ToJson() => Body(Message, Type, Code, Param);

    /// <summary>The Anthropic error shape: {"type": "error", "error": {"type", "message"}}, the type from the status. A
    /// prompt too long for the context is worded as Anthropic words it ("prompt is too long: N tokens > M maximum", M
    /// the context less the output the server keeps for the reply): Claude Code matches exactly that text
    /// (<c>^prompt is too long: \d+ tokens > \d+ maximum$</c>) to compact the conversation by itself and retry.</summary>
    public JsonObject ToAnthropicJson() => AnthropicBody(Status,
        Code == "context_length_exceeded" && PromptTokens is int n && (MaxPromptTokens ?? ContextSize) is int max
            ? $"prompt is too long: {n} tokens > {max} maximum"
            : Message);

    public static JsonObject AnthropicBody(int status, string message) => new()
    {
        ["type"] = "error",
        ["error"] = new JsonObject
        {
            ["type"] = status switch
            {
                400 or 415 => "invalid_request_error",
                401 => "authentication_error",
                403 => "permission_error",
                404 => "not_found_error",
                413 => "request_too_large",
                429 => "rate_limit_error",
                503 => "overloaded_error",
                _ => "api_error",
            },
            ["message"] = message,
        },
    };

    public static JsonObject Body(string message, string type, string? code = null, string? param = null) => new()
    {
        ["error"] = new JsonObject
        {
            ["message"] = message,
            ["type"] = type,
            ["param"] = param,
            ["code"] = code,
        },
    };
}
