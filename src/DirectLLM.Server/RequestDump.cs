using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Http;

namespace DirectLLM.Server;

/// <summary>The debugging dump of <see cref="DirectLlmServerOptions.RequestDumpFolder"/>: each request body as
/// <c>0001-v1-messages.json</c> (<c>{"method", "path", "headers", "body"}</c>, without the Authorization and x-api-key
/// headers), and one line per request in <c>requests.log</c> (status, method, path, user agent, error message).</summary>
internal sealed class RequestDump
{
    private static readonly JsonSerializerOptions Indented = new()
    {
        WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private static readonly HashSet<string> Secret = new(StringComparer.OrdinalIgnoreCase) { "Authorization", "x-api-key", "Cookie" };

    private readonly string _folder;
    private readonly Lock _lock = new();
    private int _count;

    public RequestDump(string folder)
    {
        _folder = folder;
        Directory.CreateDirectory(folder);
    }

    /// <summary>Writes one request body (which may be invalid JSON: then it is kept as text).</summary>
    public void Body(HttpContext ctx, ReadOnlySpan<byte> body)
    {
        int n = Interlocked.Increment(ref _count);
        string name = ctx.Request.Path.Value!.Trim('/').Replace('/', '-');
        JsonNode? parsed;
        try
        {
            parsed = JsonNode.Parse(body);
        }
        catch (JsonException)
        {
            parsed = Encoding.UTF8.GetString(body);
        }
        var headers = new JsonObject();
        foreach (var (key, value) in ctx.Request.Headers)
        {
            if (!Secret.Contains(key))
            {
                headers[key] = value.ToString();
            }
        }
        var record = new JsonObject
        {
            ["method"] = ctx.Request.Method, ["path"] = ctx.Request.Path.Value, ["headers"] = headers, ["body"] = parsed,
        };
        ctx.Items[typeof(RequestDump)] = n;
        File.WriteAllText(Path.Combine(_folder, $"{n:D4}-{name}.json"), record.ToJsonString(Indented));
    }

    /// <summary>Appends the request's line to requests.log once it has been answered.</summary>
    public void Line(HttpContext ctx, string? error)
    {
        string number = ctx.Items.TryGetValue(typeof(RequestDump), out object? n) ? $"{n:D4}" : "----";
        string line = $"{DateTime.Now:HH:mm:ss.fff} {number} {ctx.Response.StatusCode} {ctx.Request.Method} {ctx.Request.Path} " +
                      $"ua=\"{ctx.Request.Headers.UserAgent}\"{(error is null ? "" : " error=\"" + error + "\"")}{Environment.NewLine}";
        lock (_lock)
        {
            File.AppendAllText(Path.Combine(_folder, "requests.log"), line);
        }
    }
}
