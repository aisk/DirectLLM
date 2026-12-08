using System.Diagnostics;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace DirectLLM.Server;

public sealed record DirectLlmServerOptions
{
    public string Host { get; init; } = "127.0.0.1";
    public int Port { get; init; } = 8080;

    /// <summary>Model id reported by /v1/models and in responses; defaults to the GGUF file name without extension.</summary>
    public string? ModelAlias { get; init; }

    /// <summary>When set, /v1/* requires "Authorization: Bearer &lt;key&gt;".</summary>
    public string? ApiKey { get; init; }

    /// <summary>Requests that may wait while one is generating; more get 503.</summary>
    public int MaxQueue { get; init; } = 16;

    /// <summary>Allow cross-origin requests from any origin.</summary>
    public bool Cors { get; init; }

    /// <summary>Default for chat requests that do not set enable_thinking.</summary>
    public bool EnableThinking { get; init; } = true;

    /// <summary>Base sampling settings; request fields override them. Null: Qwen3's recommended settings for chat
    /// (by thinking mode) and llama.cpp's defaults for text completions.</summary>
    public SamplingOptions? Sampling { get; init; }

    /// <summary>One line per finished request; null disables.</summary>
    public Action<string>? Log { get; init; } = s => Console.Error.WriteLine(s);
}

/// <summary>OpenAI-compatible HTTP server over one <see cref="Engine"/>: a single inference worker owns the session
/// (whose KV cache is reused across requests by common prefix) and serves queued requests one at a time.</summary>
public sealed class DirectLlmServer : IAsyncDisposable
{
    private static readonly JsonSerializerOptions Json = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private readonly Engine _engine;
    private readonly Session _session;
    private readonly InferenceQueue<Session> _queue;
    private readonly long _created;

    public DirectLlmServerOptions Options { get; }
    public string ModelId { get; }

    public DirectLlmServer(Engine engine, DirectLlmServerOptions? options = null)
    {
        _engine = engine;
        Options = options ?? new DirectLlmServerOptions();
        ModelId = Options.ModelAlias ?? Path.GetFileNameWithoutExtension(engine.File.Path);
        _created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        _session = engine.CreateSession();
        _queue = new InferenceQueue<Session>(_session, Options.MaxQueue);
    }

    /// <summary>Builds the web application. <paramref name="configure"/> can adjust the builder (tests use a TestServer).</summary>
    public WebApplication Build(Action<WebApplicationBuilder>? configure = null)
    {
        WebApplicationBuilder builder = WebApplication.CreateSlimBuilder();
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        string host = Options.Host.Contains(':') && !Options.Host.StartsWith('[') ? $"[{Options.Host}]" : Options.Host;
        builder.WebHost.UseUrls($"http://{host}:{Options.Port}");
        if (Options.Cors)
        {
            builder.Services.AddCors(o => o.AddDefaultPolicy(p => p.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod()));
        }
        configure?.Invoke(builder);

        WebApplication app = builder.Build();
        if (Options.Cors)
        {
            app.UseCors();
        }
        app.Use(ErrorsAndAuth);

        app.MapGet("/health", Health);
        app.MapGet("/v1/health", Health);
        app.MapGet("/v1/models", Models);
        app.MapPost("/v1/chat/completions", ctx => Generate(ctx, chat: true));
        app.MapPost("/v1/completions", ctx => Generate(ctx, chat: false));
        app.MapPost("/v1/tokenize", Tokenize);
        app.MapPost("/tokenize", Tokenize);
        app.MapPost("/v1/detokenize", Detokenize);
        app.MapPost("/detokenize", Detokenize);
        app.MapFallback(ctx => throw new ApiException(404, $"Unknown endpoint {ctx.Request.Method} {ctx.Request.Path}", "not_found_error"));
        return app;
    }

    /// <summary>Builds the app and serves until <paramref name="ct"/> is cancelled.</summary>
    public async Task RunAsync(CancellationToken ct = default)
    {
        await using WebApplication app = Build();
        await app.StartAsync(ct).ConfigureAwait(false);
        Options.Log?.Invoke($"Serving {ModelId} on http://{Options.Host}:{Options.Port} (OpenAI API at /v1)");
        try
        {
            await Task.Delay(Timeout.Infinite, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }
        await app.StopAsync(CancellationToken.None).ConfigureAwait(false);
    }

    private async Task ErrorsAndAuth(HttpContext ctx, RequestDelegate next)
    {
        try
        {
            if (Options.ApiKey is string key && ctx.Request.Path.StartsWithSegments("/v1") && !HttpMethods.IsOptions(ctx.Request.Method))
            {
                string auth = ctx.Request.Headers.Authorization.ToString();
                if (!auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase) ||
                    !CryptographicOperations.FixedTimeEquals(Encoding.UTF8.GetBytes(auth[7..].Trim()), Encoding.UTF8.GetBytes(key)))
                {
                    throw new ApiException(401, "Invalid API key", "invalid_request_error", "invalid_api_key");
                }
            }
            await next(ctx);
        }
        catch (ApiException e) when (!ctx.Response.HasStarted)
        {
            await WriteError(ctx, e.Status, e.ToJson());
        }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
        {
            // Client went away.
        }
        catch (Exception e) when (!ctx.Response.HasStarted)
        {
            Options.Log?.Invoke($"error: {ctx.Request.Method} {ctx.Request.Path}: {e}");
            await WriteError(ctx, 500, ApiException.Body(e.Message, "server_error"));
        }
    }

    private static Task WriteError(HttpContext ctx, int status, JsonObject body)
    {
        ctx.Response.StatusCode = status;
        return WriteJson(ctx, body);
    }

    private static Task WriteJson(HttpContext ctx, JsonNode body)
    {
        ctx.Response.ContentType = "application/json";
        return ctx.Response.WriteAsync(body.ToJsonString(Json), ctx.RequestAborted);
    }

    private static async Task<JsonElement> ReadBody(HttpContext ctx)
    {
        try
        {
            using JsonDocument doc = await JsonDocument.ParseAsync(ctx.Request.Body, default, ctx.RequestAborted);
            return doc.RootElement.Clone();
        }
        catch (JsonException e)
        {
            throw ApiException.BadRequest($"Invalid JSON body: {e.Message}");
        }
    }

    private Task Health(HttpContext ctx) => WriteJson(ctx, new JsonObject
    {
        ["status"] = "ok",
        ["model"] = ModelId,
        ["busy"] = _queue.Busy,
        ["queued"] = _queue.Waiting,
    });

    private Task Models(HttpContext ctx) => WriteJson(ctx, new JsonObject
    {
        ["object"] = "list",
        ["data"] = new JsonArray(new JsonObject
        {
            ["id"] = ModelId,
            ["object"] = "model",
            ["created"] = _created,
            ["owned_by"] = "directllm",
            ["meta"] = new JsonObject
            {
                ["architecture"] = _engine.Config.Architecture,
                ["n_ctx"] = _engine.ContextSize,
                ["n_ctx_train"] = _engine.Config.ContextLength,
                ["n_vocab"] = _engine.Config.VocabSize,
                ["n_layer"] = _engine.Config.LayerCount,
                ["n_embd"] = _engine.Config.EmbeddingLength,
            },
        }),
    });

    private async Task Tokenize(HttpContext ctx)
    {
        JsonElement body = await ReadBody(ctx);
        if (body.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest("The request body must be a JSON object");
        }
        string? text = null;
        foreach (string name in new[] { "content", "prompt", "text" })
        {
            if (body.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String)
            {
                text = v.GetString();
                break;
            }
        }
        if (text == null)
        {
            throw ApiException.BadRequest("'content' must be a string", "content");
        }
        bool addSpecial = OpenAiRequest.GetBool(body, "add_special") ?? false;
        bool parseSpecial = OpenAiRequest.GetBool(body, "parse_special") ?? true;
        bool withPieces = OpenAiRequest.GetBool(body, "with_pieces") ?? false;
        List<int> ids = _engine.Tokenizer.Encode(text, parseSpecial, addSpecial && _engine.Tokenizer.AddBos);
        var tokens = new JsonArray();
        foreach (int id in ids)
        {
            tokens.Add(withPieces
                ? new JsonObject { ["id"] = id, ["piece"] = Encoding.UTF8.GetString(_engine.Tokenizer.TokenBytes(id)) }
                : JsonValue.Create(id));
        }
        await WriteJson(ctx, new JsonObject { ["tokens"] = tokens, ["count"] = ids.Count });
    }

    private async Task Detokenize(HttpContext ctx)
    {
        JsonElement body = await ReadBody(ctx);
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("tokens", out JsonElement tokens))
        {
            throw ApiException.BadRequest("'tokens' is required", "tokens");
        }
        List<int> ids = OpenAiRequest.ParseTokenIds(tokens, _engine.Tokenizer, "tokens");
        await WriteJson(ctx, new JsonObject { ["content"] = _engine.Tokenizer.Decode(ids) });
    }

    private async Task Generate(HttpContext ctx, bool chat)
    {
        JsonElement body = await ReadBody(ctx);
        GenerationRequest req = chat
            ? OpenAiRequest.ParseChat(body, _engine, Options)
            : OpenAiRequest.ParseCompletion(body, _engine, Options);
        string id = (chat ? "chatcmpl-" : "cmpl-") + Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(12));
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        CancellationToken ct = ctx.RequestAborted;

        GenerationResult? result = null;
        var sw = Stopwatch.StartNew();
        Func<Session, CancellationToken, Task> work = req.Stream
            ? async (session, jct) => result = await Stream(ctx, session, req, chat, id, created, jct)
            : async (session, jct) => result = await GenerationRunner.RunAsync(session, req, _ => ValueTask.CompletedTask, jct);
        if (!_queue.TryEnqueue(work, ct, out Task done))
        {
            ctx.Response.Headers.RetryAfter = "5";
            throw new ApiException((int)HttpStatusCode.ServiceUnavailable,
                $"The server is busy ({Options.MaxQueue} requests queued); retry later", "server_busy", "queue_full");
        }
        try
        {
            await done;
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            Options.Log?.Invoke($"{ctx.Request.Path}: cancelled by the client after {sw.Elapsed.TotalSeconds:F1}s");
            return;
        }
        catch (InvalidOperationException e) when (e.Message.Contains("exceeds the context size"))
        {
            throw ApiException.BadRequest(e.Message, "messages", "context_length_exceeded");
        }
        catch (Exception e) when (req.Stream && ctx.Response.HasStarted)
        {
            Options.Log?.Invoke($"error: {ctx.Request.Path}: {e}");
            await WriteSse(ctx, ApiException.Body(e.Message, "server_error"), CancellationToken.None);
            return;
        }

        GenerationStats s = result!.Stats;
        Options.Log?.Invoke($"{ctx.Request.Path}: prompt {s.PromptTokens} ({s.ReusedTokens} cached, {s.PrefillTokensPerSecond:F0} tok/s), " +
            $"generated {s.GeneratedTokens} ({s.DecodeTokensPerSecond:F1} tok/s), finish {result.FinishReason}, {sw.Elapsed.TotalSeconds:F1}s");
        if (req.Stream)
        {
            return;
        }

        JsonObject choice = chat
            ? new JsonObject
            {
                ["index"] = 0,
                ["message"] = Message(result),
                ["logprobs"] = null,
                ["finish_reason"] = result.FinishReason,
            }
            : new JsonObject
            {
                ["index"] = 0,
                ["text"] = result.Content,
                ["logprobs"] = null,
                ["finish_reason"] = result.FinishReason,
            };
        var response = new JsonObject
        {
            ["id"] = id,
            ["object"] = chat ? "chat.completion" : "text_completion",
            ["created"] = created,
            ["model"] = ModelId,
            ["choices"] = new JsonArray(choice),
            ["usage"] = Usage(s),
            ["timings"] = Timings(s),
        };
        await WriteJson(ctx, response);
    }

    private static JsonObject Message(GenerationResult r)
    {
        var m = new JsonObject { ["role"] = "assistant", ["content"] = r.Content };
        if (r.Reasoning.Length > 0)
        {
            m["reasoning_content"] = r.Reasoning;
        }
        return m;
    }

    private async Task<GenerationResult> Stream(HttpContext ctx, Session session, GenerationRequest req, bool chat, string id, long created,
        CancellationToken ct)
    {
        HttpResponse res = ctx.Response;
        res.StatusCode = 200;
        res.ContentType = "text/event-stream; charset=utf-8";
        res.Headers.CacheControl = "no-cache";
        res.Headers["X-Accel-Buffering"] = "no";
        await res.StartAsync(ct);

        JsonObject Chunk(JsonObject? delta, string? text, string? finish)
        {
            JsonObject choice = chat
                ? new JsonObject { ["index"] = 0, ["delta"] = delta ?? new JsonObject(), ["logprobs"] = null, ["finish_reason"] = finish }
                : new JsonObject { ["index"] = 0, ["text"] = text ?? "", ["logprobs"] = null, ["finish_reason"] = finish };
            var chunk = new JsonObject
            {
                ["id"] = id,
                ["object"] = chat ? "chat.completion.chunk" : "text_completion",
                ["created"] = created,
                ["model"] = ModelId,
                ["choices"] = new JsonArray(choice),
            };
            if (req.IncludeUsage)
            {
                chunk["usage"] = null;
            }
            return chunk;
        }

        if (chat)
        {
            await WriteSse(ctx, Chunk(new JsonObject { ["role"] = "assistant", ["content"] = "" }, null, null), ct);
        }
        GenerationResult result = await GenerationRunner.RunAsync(session, req, async d =>
        {
            JsonObject chunk = chat
                ? Chunk(new JsonObject { [d.IsReasoning ? "reasoning_content" : "content"] = d.Text }, null, null)
                : Chunk(null, d.Text, null);
            await WriteSse(ctx, chunk, ct);
        }, ct);

        JsonObject final = Chunk(null, null, result.FinishReason);
        final["timings"] = Timings(result.Stats);
        await WriteSse(ctx, final, ct);
        if (req.IncludeUsage)
        {
            var usage = new JsonObject
            {
                ["id"] = id,
                ["object"] = chat ? "chat.completion.chunk" : "text_completion",
                ["created"] = created,
                ["model"] = ModelId,
                ["choices"] = new JsonArray(),
                ["usage"] = Usage(result.Stats),
            };
            await WriteSse(ctx, usage, ct);
        }
        await res.WriteAsync("data: [DONE]\n\n", ct);
        await res.Body.FlushAsync(ct);
        return result;
    }

    private static async Task WriteSse(HttpContext ctx, JsonNode payload, CancellationToken ct)
    {
        await ctx.Response.WriteAsync("data: " + payload.ToJsonString(Json) + "\n\n", ct);
        await ctx.Response.Body.FlushAsync(ct);
    }

    private static JsonObject Usage(GenerationStats s) => new()
    {
        ["prompt_tokens"] = s.PromptTokens,
        ["completion_tokens"] = s.GeneratedTokens,
        ["total_tokens"] = s.PromptTokens + s.GeneratedTokens,
        ["prompt_tokens_details"] = new JsonObject { ["cached_tokens"] = s.ReusedTokens },
    };

    private static JsonObject Timings(GenerationStats s) => new()
    {
        ["cache_n"] = s.ReusedTokens,
        ["prompt_n"] = s.PromptTokens - s.ReusedTokens,
        ["prompt_ms"] = Math.Round(s.PrefillSeconds * 1000, 3),
        ["prompt_per_second"] = Math.Round(s.PrefillTokensPerSecond, 3),
        ["predicted_n"] = s.GeneratedTokens,
        ["predicted_ms"] = Math.Round(s.DecodeSeconds * 1000, 3),
        ["predicted_per_second"] = Math.Round(s.DecodeTokensPerSecond, 3),
    };

    public async ValueTask DisposeAsync()
    {
        await _queue.DisposeAsync().ConfigureAwait(false);
        _session.Dispose();
    }
}
