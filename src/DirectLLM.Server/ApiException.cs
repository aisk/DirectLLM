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
