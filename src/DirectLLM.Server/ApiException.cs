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

    public static ApiException BadRequest(string message, string? param = null, string? code = null) =>
        new(400, message, "invalid_request_error", code, param);

    public JsonObject ToJson() => Body(Message, Type, Code, Param);

    /// <summary>The Anthropic error shape: {"type": "error", "error": {"type", "message"}}, the type from the status.</summary>
    public JsonObject ToAnthropicJson() => AnthropicBody(Status, Message);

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
