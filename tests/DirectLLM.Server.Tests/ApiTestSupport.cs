using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace DirectLLM.Server.Tests;

/// <summary>Request and SSE helpers for the endpoint tests.</summary>
internal static class ApiTestSupport
{
    public static StringContent Json(object body) => new(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json");

    public static async Task<JsonNode> PostOk(HttpClient client, string path, object body)
    {
        using HttpResponseMessage res = await client.PostAsync(path, Json(body));
        string text = await res.Content.ReadAsStringAsync();
        Assert.True(res.IsSuccessStatusCode, text);
        return JsonNode.Parse(text)!;
    }

    public static async Task<(HttpStatusCode Status, JsonNode Body)> Post(HttpClient client, string path, object body)
    {
        using HttpResponseMessage res = await client.PostAsync(path, Json(body));
        return (res.StatusCode, JsonNode.Parse(await res.Content.ReadAsStringAsync())!);
    }

    /// <summary>Asserts an OpenAI-shaped error: <c>{"error": {"message", "type", "code", "param"}}</c>.</summary>
    public static async Task<JsonNode> AssertError(HttpResponseMessage res, HttpStatusCode status, string? param = null, string? code = null)
    {
        string text = await res.Content.ReadAsStringAsync();
        Assert.Equal(status, res.StatusCode);
        Assert.Equal("application/json", res.Content.Headers.ContentType?.MediaType);
        JsonNode error = JsonNode.Parse(text)!["error"]!;
        Assert.False(string.IsNullOrEmpty((string?)error["message"]));
        Assert.False(string.IsNullOrEmpty((string?)error["type"]));
        Assert.True(error.AsObject().ContainsKey("code"));
        if (param != null)
        {
            Assert.Equal(param, (string?)error["param"]);
        }
        if (code != null)
        {
            Assert.Equal(code, (string?)error["code"]);
        }
        return error;
    }

    public static async Task<JsonNode> Health(HttpClient client) => JsonNode.Parse(await client.GetStringAsync("/health"))!;

    /// <summary>Starts a streaming request and returns once its headers arrived.</summary>
    public static async Task<(HttpResponseMessage Res, StreamReader Reader)> StartStream(HttpClient client, string path, object body,
        CancellationToken ct)
    {
        var req = new HttpRequestMessage(HttpMethod.Post, path) { Content = Json(body) };
        HttpResponseMessage res = await client.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);
        Assert.Equal(HttpStatusCode.OK, res.StatusCode);
        Assert.Equal("text/event-stream", res.Content.Headers.ContentType?.MediaType);
        return (res, new StreamReader(await res.Content.ReadAsStreamAsync(ct)));
    }

    /// <summary>The next line of an SSE stream that matches.</summary>
    public static async Task<string> NextLine(StreamReader reader, Func<string, bool> match, CancellationToken ct)
    {
        while (await reader.ReadLineAsync(ct) is string line)
        {
            if (match(line))
            {
                return line;
            }
        }
        throw new EndOfStreamException();
    }

    /// <summary>One SSE event: its <c>event:</c> name (null if none) and its JSON data (null for [DONE]).</summary>
    public sealed record SseEvent(string? Name, JsonNode? Data);

    /// <summary>Posts a streaming request and reads every event until the stream ends.</summary>
    public static async Task<List<SseEvent>> PostSse(HttpClient client, string path, object body)
    {
        using var req = new HttpRequestMessage(HttpMethod.Post, path) { Content = Json(body) };
        using HttpResponseMessage res = await client.SendAsync(req, HttpCompletionOption.ResponseHeadersRead);
        Assert.True(res.StatusCode == HttpStatusCode.OK, $"{res.StatusCode}: {await res.Content.ReadAsStringAsync()}");
        Assert.Equal("text/event-stream", res.Content.Headers.ContentType?.MediaType);
        var events = new List<SseEvent>();
        using var reader = new StreamReader(await res.Content.ReadAsStreamAsync());
        string? name = null;
        while (await reader.ReadLineAsync() is string line)
        {
            if (line.StartsWith(':') || line.Length == 0)
            {
                continue;
            }
            if (line.StartsWith("event: "))
            {
                name = line["event: ".Length..];
                continue;
            }
            Assert.StartsWith("data: ", line);
            string data = line["data: ".Length..];
            events.Add(new SseEvent(name, data == "[DONE]" ? null : JsonNode.Parse(data)));
            name = null;
        }
        return events;
    }
}
