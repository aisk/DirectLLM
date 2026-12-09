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

    public DirectLlmServerOptions Options { get; }
    public string ModelId { get; }

    /// <summary>Test hook: called before each generated delta is delivered (to inject failures mid-stream).</summary>
    internal Action<TextDelta>? TestDeltaHook { get; set; }

    public DirectLlmServer(Engine engine, DirectLlmServerOptions? options = null)
    {
        _engine = engine;
        Options = options ?? new DirectLlmServerOptions();
        ModelId = Options.ModelAlias ?? Path.GetFileNameWithoutExtension(engine.File.Path);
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
            string auth = req.Headers.Authorization.ToString();
            if (!auth.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase) ||
                !CryptographicOperations.FixedTimeEquals(Encoding.UTF8.GetBytes(auth[7..].Trim()), Encoding.UTF8.GetBytes(key)))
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

    private async Task Generate(HttpContext ctx, bool chat)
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
        GenerationRequest req = chat
            ? OpenAiRequest.ParseChat(body, _engine, Options, _maxPromptBytes)
            : OpenAiRequest.ParseCompletion(body, _engine, Options, _maxPromptBytes);
        string id = (chat ? "chatcmpl-" : "cmpl-") + Convert.ToHexStringLower(RandomNumberGenerator.GetBytes(12));
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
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
                result = await RecoverOnDeviceLoss(Stream(ctx, session, req, chat, id, created, jct));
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
                await WriteSse(ctx, error.ToJson(), CancellationToken.None);
            }
            catch (Exception)
            {
            }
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

    private static JsonObject Message(GenerationResult r)
    {
        // With tool calls and no text the content is null, as OpenAI returns it.
        var m = new JsonObject { ["role"] = "assistant", ["content"] = r.Content.Length == 0 && r.ToolCalls.Count > 0 ? null : r.Content };
        if (r.Reasoning.Length > 0)
        {
            m["reasoning_content"] = r.Reasoning;
        }
        if (r.ToolCalls.Count > 0)
        {
            m["tool_calls"] = new JsonArray(r.ToolCalls.Select(c => (JsonNode)new JsonObject
            {
                ["id"] = c.Id,
                ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.Arguments },
            }).ToArray());
        }
        return m;
    }

    /// <summary>The <c>delta</c> of a streamed chat chunk: text, reasoning, or one tool call event (the first of a call
    /// carries its id, type and name with empty arguments, later ones only argument text).</summary>
    private static JsonObject ChatDelta(TextDelta d)
    {
        if (d.ToolCall is not { } t)
        {
            return new JsonObject { [d.IsReasoning ? "reasoning_content" : "content"] = d.Text };
        }
        var call = new JsonObject { ["index"] = t.Index };
        if (t.Id is not null)
        {
            call["id"] = t.Id;
            call["type"] = "function";
            call["function"] = new JsonObject { ["name"] = t.Name, ["arguments"] = t.Arguments };
        }
        else
        {
            call["function"] = new JsonObject { ["arguments"] = t.Arguments };
        }
        return new JsonObject { ["tool_calls"] = new JsonArray(call) };
    }

    private async Task<GenerationResult> Stream(HttpContext ctx, Session session, GenerationRequest req, bool chat, string id, long created,
        CancellationToken ct)
    {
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
        GenerationResult result = await GenerationRunner.RunAsync(session, req, OnDelta(async d =>
        {
            JsonObject chunk = chat ? Chunk(ChatDelta(d), null, null) : Chunk(null, d.Text, null);
            await WriteSse(ctx, chunk, ct);
        }), ct);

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
        await ctx.Response.WriteAsync("data: [DONE]\n\n", ct);
        await ctx.Response.Body.FlushAsync(ct);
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

    /// <summary>Cancels running and queued generations, then releases the session.</summary>
    public async ValueTask DisposeAsync()
    {
        CancelAll();
        await _queue.DisposeAsync().ConfigureAwait(false);
        _session.Dispose();
        _shutdown.Dispose();
    }
}
