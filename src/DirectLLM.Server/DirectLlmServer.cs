using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace DirectLLM.Server;

public sealed record DirectLlmServerOptions
{
    public string Host { get; init; } = "127.0.0.1";
    public int Port { get; init; } = 8080;

    /// <summary>Model id reported by /v1/models and in responses; defaults to the GGUF file name without extension.</summary>
    public string? ModelAlias { get; init; }

    /// <summary>When set, every endpoint except /health requires "Authorization: Bearer &lt;key&gt;".</summary>
    public string? ApiKey { get; init; }

    /// <summary>Requests that may wait while one is generating; more get 503. 0 accepts a request only when idle.</summary>
    public int MaxQueue { get; init; } = 16;

    /// <summary>Allow cross-origin requests from any origin.</summary>
    public bool Cors { get; init; }

    /// <summary>Extra Host header values (names or addresses, without port) to accept. When bound to a loopback address,
    /// only localhost, 127.0.0.1 and [::1] are accepted by default (DNS rebinding protection). When bound elsewhere the
    /// Host header is checked only if this list is non-empty. "*" disables the check.</summary>
    public IReadOnlyList<string> AllowedHosts { get; init; } = [];

    /// <summary>Largest accepted request body; larger ones get 413.</summary>
    public long MaxRequestBodyBytes { get; init; } = 4 * 1024 * 1024;

    /// <summary>How often a queued streaming request gets an SSE keep-alive comment.</summary>
    public TimeSpan KeepAliveInterval { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>The reasoning effort of chat requests that set neither reasoning_effort nor enable_thinking.</summary>
    public ReasoningEffort ReasoningEffort { get; init; }

    /// <summary>Sampling defaults (dllm serve's flags), field by field. Each request starts from the model's preset for
    /// its thinking mode (text completions: thinking off), these fields replace the preset's, and the request's own
    /// fields replace both.</summary>
    public SamplingOverrides Sampling { get; init; } = new();

    /// <summary>Responses of /v1/responses kept in memory for previous_response_id and GET /v1/responses/{id}
    /// (the most recent ones; 0 stores none).</summary>
    public int StoredResponses { get; init; } = 100;

    /// <summary>One line per finished request; null disables.</summary>
    public Action<string>? Log { get; init; } = s => Console.Error.WriteLine(s);
}

/// <summary>OpenAI-compatible HTTP server over one <see cref="Engine"/>: a single inference worker owns the session
/// (whose KV cache is reused across requests by common prefix) and serves queued requests one at a time.</summary>
public sealed class DirectLlmServer : IAsyncDisposable
{
    private static readonly JsonSerializerOptions Json = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private static readonly UTF8Encoding StrictUtf8 = new(false, throwOnInvalidBytes: true);

    private readonly Engine _engine;
    private readonly Session _session;
    private readonly InferenceQueue<Session> _queue;
    private readonly CancellationTokenSource _shutdown = new();
    private readonly HashSet<string>? _allowedHosts;
    private readonly long _maxPromptBytes;
    private readonly long _created;
    private readonly ResponseStore _responses;

    public DirectLlmServerOptions Options { get; }
    public string ModelId { get; }

    /// <summary>Test hook: called before each generated delta is delivered (to inject failures mid-stream).</summary>
    internal Action<TextDelta>? TestDeltaHook { get; set; }

    public DirectLlmServer(Engine engine, DirectLlmServerOptions? options = null)
    {
        _engine = engine;
        Options = options ?? new DirectLlmServerOptions();
        ModelId = Options.ModelAlias ?? Gguf.GgufFile.ModelName(engine.File.Path);
        _created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        _allowedHosts = AllowedHostSet(Options);

        // No token is longer than the longest vocabulary entry, so a text with more UTF-8 bytes than this cannot fit
        // in the context: such prompts are rejected before tokenizing.
        int maxTokenBytes = 1;
        for (int id = 0; id < engine.Tokenizer.VocabSize; id++)
        {
            maxTokenBytes = Math.Max(maxTokenBytes, engine.Tokenizer.TokenBytes(id).Length);
        }
        _maxPromptBytes = (long)engine.ContextSize * maxTokenBytes;

        _responses = new ResponseStore(Math.Max(0, Options.StoredResponses));
        _session = engine.CreateSession();
        _queue = new InferenceQueue<Session>(_session, Options.MaxQueue);
    }

    /// <summary>True if <paramref name="host"/> (a name or address, brackets optional) is a loopback host.</summary>
    public static bool IsLoopback(string host)
    {
        host = host.Trim('[', ']');
        return host.Equals("localhost", StringComparison.OrdinalIgnoreCase) || (IPAddress.TryParse(host, out IPAddress? ip) && IPAddress.IsLoopback(ip));
    }

    private static HashSet<string>? AllowedHostSet(DirectLlmServerOptions o)
    {
        if (o.AllowedHosts.Contains("*"))
        {
            return null;
        }
        bool loopback = IsLoopback(o.Host);
        if (!loopback && o.AllowedHosts.Count == 0)
        {
            return null;
        }
        var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (loopback)
        {
            set.UnionWith(["localhost", "127.0.0.1", "::1"]);
        }
        foreach (string h in o.AllowedHosts)
        {
            set.Add(h.Trim().Trim('[', ']'));
        }
        return set;
    }

    private static string UrlHost(string host) => host.Contains(':') && !host.StartsWith('[') ? $"[{host}]" : host;

    /// <summary>Builds the web application. <paramref name="configure"/> can adjust the builder (tests use a TestServer).</summary>
    public WebApplication Build(Action<WebApplicationBuilder>? configure = null)
    {
        WebApplicationBuilder builder = WebApplication.CreateSlimBuilder();
        builder.Logging.SetMinimumLevel(LogLevel.Warning);
        builder.WebHost.UseUrls($"http://{UrlHost(Options.Host)}:{Options.Port}");
        builder.WebHost.ConfigureKestrel(k => k.Limits.MaxRequestBodySize = Options.MaxRequestBodyBytes);
        if (Options.Cors)
        {
            builder.Services.AddCors(o => o.AddDefaultPolicy(p => p.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod()));
        }
        configure?.Invoke(builder);

        WebApplication app = builder.Build();
        // Stopping the app ends running and queued generations instead of waiting for them.
        app.Lifetime.ApplicationStopping.Register(CancelAll);
        if (Options.Cors)
        {
            app.UseCors();
        }
        app.Use(ErrorsAndChecks);

        app.MapGet("/health", Health);
        app.MapGet("/v1/health", Health);
        app.MapGet("/v1/models", Models);
        app.MapPost("/v1/chat/completions", ctx => Generate(ctx, chat: true));
        app.MapPost("/v1/completions", ctx => Generate(ctx, chat: false));
        app.MapPost("/v1/responses", Responses);
        app.MapGet("/v1/responses/{id}", GetResponse);
        app.MapDelete("/v1/responses/{id}", DeleteResponse);
        app.MapPost("/v1/messages", Messages);
        app.MapPost("/v1/messages/count_tokens", CountTokens);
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
        Options.Log?.Invoke($"Serving {ModelId} on http://{UrlHost(Options.Host)}:{Options.Port} (OpenAI API at /v1)");
        if (!IsLoopback(Options.Host) && Options.ApiKey == null)
        {
            Options.Log?.Invoke($"warning: listening on {Options.Host} without an API key; anyone who can reach this address can use the server (set --api-key)");
        }
        try
        {
            await Task.Delay(Timeout.Infinite, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }
        CancelAll();
        await app.StopAsync(CancellationToken.None).ConfigureAwait(false);
    }

    private void CancelAll()
    {
        try
        {
            _shutdown.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private async Task ErrorsAndChecks(HttpContext ctx, RequestDelegate next)
    {
        try
        {
            CheckRequest(ctx);
            await next(ctx);
        }
        catch (ApiException e) when (!ctx.Response.HasStarted)
        {
            await WriteError(ctx, e.Status, IsAnthropic(ctx) ? e.ToAnthropicJson() : e.ToJson());
        }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
        {
            // Client went away.
        }
        catch (Exception e) when (!ctx.Response.HasStarted)
        {
            Options.Log?.Invoke($"error: {ctx.Request.Method} {ctx.Request.Path}: {e}");
            await WriteError(ctx, 500, IsAnthropic(ctx) ? ApiException.AnthropicBody(500, e.Message) : ApiException.Body(e.Message, "server_error"));
        }
    }

    /// <summary>Requests of the Anthropic Messages API get its error shape.</summary>
    private static bool IsAnthropic(HttpContext ctx) => ctx.Request.Path.StartsWithSegments("/v1/messages", StringComparison.OrdinalIgnoreCase);

    /// <summary>Host allow-list (DNS rebinding), API key, and Content-Type (CSRF: a JSON body forces a CORS preflight).</summary>
    private void CheckRequest(HttpContext ctx)
    {
        HttpRequest req = ctx.Request;
        if (_allowedHosts != null && !_allowedHosts.Contains(req.Host.Host.Trim('[', ']')))
        {
            throw new ApiException(403, $"Host '{req.Host.Host}' is not allowed (see --allowed-host)", "invalid_request_error", "host_not_allowed");
        }
        if (HttpMethods.IsOptions(req.Method))
        {
            return;
        }
        if (Options.ApiKey is string key && !req.Path.Equals("/health", StringComparison.OrdinalIgnoreCase))
        {
            // A bearer token (OpenAI clients) or an x-api-key header (Anthropic clients).
            string auth = req.Headers.Authorization.ToString();
            string? given = auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase) ? auth[7..].Trim()
                : req.Headers.TryGetValue("x-api-key", out var xKey) ? xKey.ToString().Trim()
                : null;
            if (given is null || !CryptographicOperations.FixedTimeEquals(Encoding.UTF8.GetBytes(given), Encoding.UTF8.GetBytes(key)))
            {
                throw new ApiException(401, "Invalid API key", "invalid_request_error", "invalid_api_key");
            }
        }
        if (HttpMethods.IsPost(req.Method) &&
            !(MediaTypeHeaderValue.TryParse(req.ContentType, out MediaTypeHeaderValue? type) &&
              string.Equals(type.MediaType, "application/json", StringComparison.OrdinalIgnoreCase)))
        {
            throw new ApiException(415, "Content-Type must be application/json", "invalid_request_error", "unsupported_media_type");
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

    private ApiException TooLarge() =>
        new(413, $"The request body is larger than {Options.MaxRequestBodyBytes} bytes", "invalid_request_error", "request_too_large");

    private async Task<JsonElement> ReadBody(HttpContext ctx)
    {
        long max = Options.MaxRequestBodyBytes;
        if (ctx.Request.ContentLength > max)
        {
            throw TooLarge();
        }
        if (ctx.Features.Get<IHttpMaxRequestBodySizeFeature>() is { IsReadOnly: false } limit)
        {
            limit.MaxRequestBodySize = max;
        }
        var buffer = new MemoryStream();
        try
        {
            byte[] chunk = new byte[16384];
            int n;
            while ((n = await ctx.Request.Body.ReadAsync(chunk, ctx.RequestAborted)) > 0)
            {
                if (buffer.Length + n > max)
                {
                    throw TooLarge();
                }
                buffer.Write(chunk, 0, n);
            }
        }
        catch (BadHttpRequestException e)
        {
            throw new ApiException(e.StatusCode, e.Message, "invalid_request_error", e.StatusCode == 413 ? "request_too_large" : null);
        }
        ReadOnlyMemory<byte> json = buffer.GetBuffer().AsMemory(0, (int)buffer.Length);
        if (!System.Text.Unicode.Utf8.IsValid(json.Span))
        {
            throw ApiException.BadRequest("The request body is not valid UTF-8");
        }
        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            return doc.RootElement.Clone();
        }
        catch (JsonException e)
        {
            throw ApiException.BadRequest($"Invalid JSON body: {e.Message}");
        }
    }

    private Task Health(HttpContext ctx) => WriteJson(ctx, new JsonObject
    {
        ["status"] = _engine.IsDeviceLost ? "recovering" : "ok",
        ["model"] = ModelId,
        ["device"] = _engine.DeviceSummary,
        ["busy"] = _queue.Busy,
        ["queued"] = _queue.Waiting,
        ["memory"] = MemoryJson(_engine.MemoryStatus),
    });

    /// <summary>The memory report of /health (bytes; null = the signal is not available on this machine).</summary>
    internal static JsonObject? MemoryJson(MemoryStatus? m)
    {
        if (m is null)
        {
            return null;
        }
        MemorySnapshot s = m.Snapshot;
        return new JsonObject
        {
            ["vram_budget"] = s.VramBudget,
            ["vram_usage"] = s.VramUsage,
            ["non_local_usage"] = s.NonLocalUsage,
            ["adapter_dedicated_total"] = s.AdapterDedicatedTotal,
            ["adapter_dedicated_used"] = s.AdapterDedicatedUsed,
            ["physical_free"] = s.PhysicalFree,
            ["process_dedicated"] = s.ProcessDedicated,
            ["process_shared"] = s.ProcessShared,
            ["demoted"] = s.KmtDemoted,
            ["demotion_detected"] = m.Demoted,
            ["ram_available"] = s.RamAvailable,
            ["ram_total"] = s.RamTotal,
            ["commit_available"] = s.CommitAvailable,
            ["working_set"] = s.WorkingSet,
            ["sources"] = m.Sources,
            ["governor"] = m.Enabled ? "on" : "off",
            ["checks"] = m.Checks,
            ["pages_released"] = m.UnitsReleased,
            ["bytes_released"] = m.BytesReleased,
            ["last_action"] = m.LastAction,
            ["last_action_time"] = m.LastActionTime?.ToString("O"),
            ["elastic"] = new JsonArray(m.Items.Select(i => (JsonNode)new JsonObject
            {
                ["name"] = i.Name,
                ["bytes"] = i.Bytes,
                ["max_bytes"] = i.MaxBytes,
                ["pages"] = i.Units,
                ["live_pages"] = i.LiveUnits,
                ["last_probe_gb_per_s"] = i.LastBandwidth is { } bw
                    ? new JsonArray(bw.Select(b => (JsonNode?)(double.IsNaN(b) ? null : Math.Round(b / 1e9, 1))).ToArray())
                    : null,
            }).ToArray()),
        };
    }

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
            tokens.Add(withPieces ? new JsonObject { ["id"] = id, ["piece"] = Piece(_engine.Tokenizer.TokenBytes(id)) } : JsonValue.Create(id));
        }
        await WriteJson(ctx, new JsonObject { ["tokens"] = tokens, ["count"] = ids.Count });
    }

    /// <summary>A token's text, or its bytes when they are not valid UTF-8 on their own (as llama.cpp's /tokenize does).</summary>
    internal static JsonNode Piece(byte[] bytes)
    {
        try
        {
            return JsonValue.Create(StrictUtf8.GetString(bytes));
        }
        catch (DecoderFallbackException)
        {
            return new JsonArray(bytes.Select(b => (JsonNode)JsonValue.Create((int)b)).ToArray());
        }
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

    private ApiException Busy(HttpContext ctx)
    {
        ctx.Response.Headers.RetryAfter = "5";
        string why = Options.MaxQueue <= 0 ? "a request is running and --max-queue is 0" : $"{Options.MaxQueue} requests are already waiting";
        return new ApiException((int)HttpStatusCode.ServiceUnavailable, $"The server is busy ({why}); retry later", "server_busy", "queue_full");
    }

    private static ApiException DeviceLost() => new(503,
        "The GPU device was lost during this request; the server is reloading the model. Retry the request.",
        "server_error", "device_lost");

    /// <summary>Test hook: completes when a recovery job queued after device loss has finished.</summary>
    internal Task LastRecovery { get; private set; } = Task.CompletedTask;

    /// <summary>Awaits a generation job; on device loss queues the engine's recovery as a job of its own (so this
    /// request gets its 503 at once and later requests find a rebuilt device) and rethrows.</summary>
    private async Task<T> RecoverOnDeviceLoss<T>(Task<T> job)
    {
        try
        {
            return await job.ConfigureAwait(false);
        }
        catch (DeviceRemovedException e)
        {
            Options.Log?.Invoke($"error: GPU device lost ({e.Message}); recovering");
            // If the queue is full, the next request recovers lazily (Engine.EnsureReady) instead.
            if (_queue.TryEnqueue((_, _) => Task.Run(() => _engine.RecoverDevice()), _shutdown.Token, out Task recovery))
            {
                LastRecovery = recovery;
            }
            throw;
        }
    }

    private static ApiException ShuttingDown() => new(503, "The server is shutting down", "server_error", "shutting_down");

    private Task Generate(HttpContext ctx, bool chat) => Serve(ctx, body =>
    {
        GenerationRequest req = chat
            ? OpenAiRequest.ParseChat(body, _engine, Options, _maxPromptBytes)
            : OpenAiRequest.ParseCompletion(body, _engine, Options, _maxPromptBytes);
        return (req, new OpenAiCompletionWriter(ctx, ModelId, chat, req.IncludeUsage));
    });

    private Task Responses(HttpContext ctx) => Serve(ctx, body =>
    {
        ResponsesRequest r = ResponsesRequest.Parse(body, _responses);
        GenerationRequest req = OpenAiRequest.BuildChat(r.Chat, _engine, Options, _maxPromptBytes);
        return (req, new ResponsesWriter(ctx, ModelId, r, _responses, _engine.Tokenizer));
    });

    private Task Messages(HttpContext ctx) => Serve(ctx, body =>
    {
        ChatInput input = MessagesRequest.Parse(body);
        GenerationRequest req = OpenAiRequest.BuildChat(input, _engine, Options, _maxPromptBytes);
        return (req, new MessagesWriter(ctx, ModelId, req.Prompt.Count));
    });

    /// <summary>/v1/messages/count_tokens: the prompt a Messages request renders to, counted without generating.</summary>
    private async Task CountTokens(HttpContext ctx)
    {
        JsonElement body = await ReadBody(ctx);
        ChatInput input = MessagesRequest.Parse(body, countOnly: true);
        List<int> prompt = OpenAiRequest.BuildChat(input, _engine, Options, promptOnly: true).Prompt;
        await WriteJson(ctx, new JsonObject { ["input_tokens"] = prompt.Count });
    }

    private static ApiException ResponseNotFound(string id) =>
        new(404, $"Response with id '{id}' not found.", "invalid_request_error", "not_found", "response_id");

    private Task GetResponse(HttpContext ctx)
    {
        string id = (string)ctx.Request.RouteValues["id"]!;
        StoredResponse stored = _responses.Get(id) ?? throw ResponseNotFound(id);
        return WriteJson(ctx, stored.Response);
    }

    private Task DeleteResponse(HttpContext ctx)
    {
        string id = (string)ctx.Request.RouteValues["id"]!;
        if (!_responses.Remove(id))
        {
            throw ResponseNotFound(id);
        }
        return WriteJson(ctx, new JsonObject { ["id"] = id, ["object"] = "response.deleted", ["deleted"] = true });
    }

    /// <summary>Runs one generation request: <paramref name="parse"/> turns the body into the request and the writer of
    /// its API; the job is queued, streamed or answered whole, and errors are mapped to statuses (or, once a stream
    /// has started, to an error event).</summary>
    private async Task Serve(HttpContext ctx, Func<JsonElement, (GenerationRequest Request, ReplyWriter Writer)> parse)
    {
        // Cheap checks first: a full queue is rejected before the body is parsed and tokenized.
        if (_queue.IsFull)
        {
            throw Busy(ctx);
        }
        if (_shutdown.IsCancellationRequested)
        {
            throw ShuttingDown();
        }
        JsonElement body = await ReadBody(ctx);
        (GenerationRequest req, ReplyWriter writer) = parse(body);
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted, _shutdown.Token);
        CancellationToken ct = linked.Token;

        GenerationResult? result = null;
        var sw = Stopwatch.StartNew();
        // A streaming job waits until the request thread has finished writing headers and keep-alives.
        var ready = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Func<Session, CancellationToken, Task> work = req.Stream
            ? async (session, jct) =>
            {
                await ready.Task.WaitAsync(jct);
                result = await RecoverOnDeviceLoss(Stream(session, req, writer, jct));
            }
            : async (session, jct) => result = await RecoverOnDeviceLoss(
                GenerationRunner.RunAsync(session, req, OnDelta(_ => ValueTask.CompletedTask), jct));
        if (!_queue.TryEnqueue(work, ct, out Task done, out Task started))
        {
            throw Busy(ctx);
        }

        try
        {
            if (req.Stream)
            {
                await StartSse(ctx, started, ct);
                ready.TrySetResult();
            }
            await done;
        }
        catch (Exception e)
        {
            ready.TrySetCanceled();
            linked.Cancel();
            if (ctx.RequestAborted.IsCancellationRequested)
            {
                Options.Log?.Invoke($"{ctx.Request.Path}: cancelled by the client after {sw.Elapsed.TotalSeconds:F1}s");
                return;
            }
            ApiException error = e switch
            {
                ApiException a => a,
                OperationCanceledException when _shutdown.IsCancellationRequested => ShuttingDown(),
                ContextOverflowException => ApiException.BadRequest(e.Message, "messages", "context_length_exceeded"),
                DeviceRemovedException => DeviceLost(),
                _ => new ApiException(500, e.Message, "server_error"),
            };
            if (error.Status >= 500)
            {
                Options.Log?.Invoke($"error: {ctx.Request.Path}: {(e is ApiException or OperationCanceledException ? e.Message : e.ToString())}");
            }
            if (!ctx.Response.HasStarted)
            {
                throw error;
            }
            // The stream has started: the error becomes an SSE event. The connection may already be unusable.
            try
            {
                await writer.StreamErrorAsync(error);
            }
            catch (Exception)
            {
            }
            return;
        }

        GenerationStats s = result!.Stats;
        Options.Log?.Invoke($"{ctx.Request.Path}: prompt {s.PromptTokens} ({s.ReusedTokens} cached, {s.PrefillTokensPerSecond:F0} tok/s), " +
            $"generated {s.GeneratedTokens} ({s.DecodeTokensPerSecond:F1} tok/s), finish {result.FinishReason}, {sw.Elapsed.TotalSeconds:F1}s");
        if (!req.Stream)
        {
            await WriteJson(ctx, writer.Response(result));
        }
    }

    private Func<TextDelta, ValueTask> OnDelta(Func<TextDelta, ValueTask> inner) => TestDeltaHook is { } hook
        ? d =>
        {
            hook(d);
            return inner(d);
        }
        : inner;

    /// <summary>Sends the SSE headers right away, then a keep-alive comment every <see cref="DirectLlmServerOptions.KeepAliveInterval"/>
    /// until the worker picks the job up, so clients and proxies see a live connection while it is queued.</summary>
    private async Task StartSse(HttpContext ctx, Task started, CancellationToken ct)
    {
        HttpResponse res = ctx.Response;
        res.StatusCode = 200;
        res.ContentType = "text/event-stream; charset=utf-8";
        res.Headers.CacheControl = "no-cache";
        res.Headers["X-Accel-Buffering"] = "no";
        await res.StartAsync(ct);
        await res.Body.FlushAsync(ct);
        while (!started.IsCompleted)
        {
            Task delay = Task.Delay(Options.KeepAliveInterval, ct);
            await Task.WhenAny(started, delay);
            if (!started.IsCompleted)
            {
                await delay; // throws if cancelled
                await res.WriteAsync(": keep-alive\n\n", ct);
                await res.Body.FlushAsync(ct);
            }
        }
    }

    private async Task<GenerationResult> Stream(Session session, GenerationRequest req, ReplyWriter writer, CancellationToken ct)
    {
        await writer.BeginAsync(ct);
        GenerationResult result = await GenerationRunner.RunAsync(session, req, OnDelta(d => writer.DeltaAsync(d, ct)), ct);
        await writer.EndAsync(result, ct);
        return result;
    }

    /// <summary>Cancels running and queued generations, then releases the session.</summary>
    public async ValueTask DisposeAsync()
    {
        CancelAll();
        await _queue.DisposeAsync().ConfigureAwait(false);
        _session.Dispose();
        _shutdown.Dispose();
    }
}
