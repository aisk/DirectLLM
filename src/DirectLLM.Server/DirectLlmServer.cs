using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Hosting.Chat;
using DirectLLM.Gpu;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Tokenizer;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace DirectLLM.Server;

public sealed record DirectLlmServerOptions
{
    public string Host { get; init; } = "127.0.0.1";
    /// <summary>3556: "DLLM" on a phone keypad, outside the ports Windows reserves (the dynamic range and Hyper-V's
    /// excluded ranges) and away from 8080, which many dev servers take.</summary>
    public int Port { get; init; } = DefaultPort;

    public const int DefaultPort = 3556;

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

    /// <summary>Largest accepted request body; larger ones get 413. 32 MiB: an agent's long session with pasted
    /// images or screenshots in its tool results grows past a few MiB.</summary>
    public long MaxRequestBodyBytes { get; init; } = 32 * 1024 * 1024;

    /// <summary>Debugging: a folder that receives each request body (with its path and headers, keys removed) as a
    /// numbered JSON file, and one line per request with its status in <c>requests.log</c>. Null disables.</summary>
    public string? RequestDumpFolder { get; init; }

    /// <summary>How often a queued streaming request gets an SSE keep-alive comment.</summary>
    public TimeSpan KeepAliveInterval { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>The reasoning effort of chat requests that set neither reasoning_effort nor enable_thinking.</summary>
    public ReasoningEffort ReasoningEffort { get; init; }

    /// <summary>Sampling defaults (dllm serve's flags), field by field. Each request starts from the model's preset for
    /// its thinking mode (text completions: thinking off), these fields replace the preset's, and the request's own
    /// fields replace both.</summary>
    internal SamplingOverrides Sampling { get; init; } = new();

    /// <summary><see cref="ReasoningEffort"/> and <see cref="Sampling"/> as the chat pipeline's defaults.</summary>
    internal ChatDefaults ChatDefaults => new() { ReasoningEffort = ReasoningEffort, Sampling = Sampling };

    /// <summary>Responses of /v1/responses kept in memory for previous_response_id and GET /v1/responses/{id}
    /// (the most recent ones; 0 stores none).</summary>
    public int StoredResponses { get; init; } = 100;

    /// <summary>Whether image parts may name local files (absolute paths or file:// URLs) on the server's machine. Null:
    /// only when bound to a loopback address. data: URLs are always accepted.</summary>
    public bool? ImageFiles { get; init; }

    /// <summary>Whether the server fetches http(s) image URLs of image parts (off by default).</summary>
    public bool ImageUrls { get; init; }

    /// <summary>One line per finished request; null disables.</summary>
    public Action<string>? Log { get; init; } = s => Console.Error.WriteLine(s);

    /// <summary>Structured request events (the app's dashboard and request log); null: none.</summary>
    public IRequestObserver? Observer { get; init; }
}

/// <summary>OpenAI- and Anthropic-compatible HTTP server over one model (<see cref="IEngineSource"/>, loaded already or
/// on the first request that needs it): a single inference worker serves queued requests one at a time on the
/// model's one session, whose KV cache is reused across requests by common prefix.</summary>
public sealed class DirectLlmServer : IAsyncDisposable
{
    private static readonly JsonSerializerOptions Json = new() { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private static readonly UTF8Encoding StrictUtf8 = new(false, throwOnInvalidBytes: true);

    private readonly IEngineSource _source;
    private readonly IDisposable? _ownedSource;
    private readonly InferenceQueue<IEngineSource> _queue;
    private readonly bool _ownsQueue;
    private readonly CancellationTokenSource _shutdown = new();
    private readonly HashSet<string>? _allowedHosts;
    private readonly long _created;
    private readonly ResponseStore _responses;

    public DirectLlmServerOptions Options { get; }
    /// <summary>The id the API reports: the alias, else the model in use now (it can change while the server
    /// listens, in the app).</summary>
    public string ModelId => Options.ModelAlias ?? _source.ModelId ?? "none";

    /// <summary>Test hook: called before each generated delta is delivered (to inject failures mid-stream).</summary>
    internal Action<TextDelta>? TestDeltaHook { get; set; }

    /// <summary>Test seam: what generates a request's tokens on the loaded model (its session by default; tests
    /// script the tokens).</summary>
    internal Func<LoadedModel, ITokenGenerator> Generator { get; set; } = m => new SessionGenerator(m.Session);

    /// <summary>A server over an engine that is loaded already (the engine stays the caller's).</summary>
    public DirectLlmServer(Engine engine, DirectLlmServerOptions? options = null)
        : this(new LoadedEngineSource(engine), options, owned: true)
    {
    }

    /// <summary>A server over <paramref name="source"/>, which stays the caller's: with a source that loads on demand
    /// the server listens before the model is loaded, and the first request that needs the model loads it.</summary>
    public DirectLlmServer(IEngineSource source, DirectLlmServerOptions? options = null)
        : this(source, options, owned: false)
    {
    }

    /// <summary>A server over <paramref name="source"/> that runs its requests on <paramref name="queue"/>, which
    /// other clients share (the app's chat window): their jobs and the server's run one at a time in arrival order.
    /// The source and the queue stay the caller's; <see cref="DirectLlmServerOptions.MaxQueue"/> is the queue's.</summary>
    public DirectLlmServer(IEngineSource source, InferenceQueue<IEngineSource> queue, DirectLlmServerOptions? options = null)
        : this(source, options, owned: false, queue)
    {
    }

    private DirectLlmServer(IEngineSource source, DirectLlmServerOptions? options, bool owned, InferenceQueue<IEngineSource>? queue = null)
    {
        _source = source;
        _ownedSource = owned ? source as IDisposable : null;
        Options = options ?? new DirectLlmServerOptions();
        _created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        _allowedHosts = AllowedHostSet(Options);
        _responses = new ResponseStore(Math.Max(0, Options.StoredResponses));
        _ownsQueue = queue is null;
        _queue = queue ?? new InferenceQueue<IEngineSource>(source, Options.MaxQueue);
        Dump = Options.RequestDumpFolder is { } folder ? new RequestDump(folder) : null;
    }

    private RequestDump? Dump { get; }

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
        if (Options.Observer is { } observer)
        {
            app.Use((ctx, next) => RequestObservation.Run(observer, ctx, next));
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

    /// <summary>The port a started <paramref name="app"/> listens on, read from Kestrel's
    /// <see cref="IServerAddressesFeature"/>: the system's choice when asked for port 0. Falls back to
    /// <paramref name="requested"/> when the server reports no address (a TestServer).</summary>
    public static int BoundPort(WebApplication app, int requested)
    {
        ICollection<string>? addresses = app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()?.Addresses;
        foreach (string a in addresses ?? [])
        {
            // "http://127.0.0.1:54321" or "http://[::1]:54321": the port follows the last colon.
            int colon = a.LastIndexOf(':');
            if (colon >= 0 && int.TryParse(a.AsSpan(colon + 1).TrimEnd('/'), out int port) && port > 0)
            {
                return port;
            }
        }
        return requested;
    }

    /// <summary>Builds the app and serves until <paramref name="ct"/> is cancelled.</summary>
    public async Task RunAsync(CancellationToken ct = default)
    {
        await using WebApplication app = Build();
        await app.StartAsync(ct).ConfigureAwait(false);
        Options.Log?.Invoke($"Serving {ModelId} on http://{UrlHost(Options.Host)}:{BoundPort(app, Options.Port)} (OpenAI and Anthropic APIs at /v1)" +
            (_source.State == EngineState.Unloaded ? "; the model loads on the first request" : ""));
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
            Dump?.Line(ctx, null);
        }
        catch (ApiException e) when (!ctx.Response.HasStarted)
        {
            RequestObservation.Of(ctx)?.Fail(e);
            await WriteError(ctx, e.Status, IsAnthropic(ctx) ? e.ToAnthropicJson() : e.ToJson());
            Dump?.Line(ctx, e.Message);
        }
        catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
        {
            // Client went away.
        }
        catch (Exception e) when (!ctx.Response.HasStarted)
        {
            Options.Log?.Invoke($"error: {ctx.Request.Method} {ctx.Request.Path}: {e}");
            RequestObservation.Of(ctx)?.Fail(500, "server_error", e.Message);
            await WriteError(ctx, 500, IsAnthropic(ctx) ? ApiException.AnthropicBody(500, e.Message) : ApiException.Body(e.Message, "server_error"));
        }
    }

    /// <summary>Requests of the Anthropic Messages API get its error shape.</summary>
    private static bool IsAnthropic(HttpContext ctx) => ctx.Request.Path.StartsWithSegments("/v1/messages", StringComparison.OrdinalIgnoreCase);

    private static bool IsResponses(HttpContext ctx) => ctx.Request.Path.StartsWithSegments("/v1/responses", StringComparison.OrdinalIgnoreCase);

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
        Dump?.Body(ctx, json.Span);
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

    /// <summary>/health never loads: without a loaded model the status says where it stands (unloaded, loading,
    /// failed, no_model) and the device and memory are null.</summary>
    private Task Health(HttpContext ctx)
    {
        LoadedModel? m = _source.Current;
        EngineState state = _source.State;
        var health = new JsonObject
        {
            ["version"] = BuildInfo.Version,
            ["status"] = state switch
            {
                EngineState.Ready => m!.Engine.IsDeviceLost ? "recovering" : "ok",
                EngineState.Unloaded => "unloaded",
                EngineState.Loading => "loading",
                EngineState.Failed => "failed",
                _ => "no_model",
            },
            ["model"] = _source.ModelId is null ? null : ModelId,
            ["device"] = m?.Engine.DeviceSummary,
            ["busy"] = _queue.Busy,
            ["queued"] = _queue.Waiting,
            ["memory"] = MemoryJson(m?.Engine.MemoryStatus),
            ["prefix_cache"] = PrefixCacheJson(m?.Engine.PrefixCacheStatus, m?.Engine.PrefixDiskStatus),
            ["kv_first"] = m?.Engine.Options.KvFirst,
            ["context"] = ContextJson(_source.Context),
        };
        if (state == EngineState.Failed)
        {
            health["error"] = _source.LoadError;
        }
        return WriteJson(ctx, health);
    }

    /// <summary>The context of /health (docs/design.md, "The agent window"): its size, what agents are told of it
    /// (<see cref="AgentWindow"/>), the least output a prompt must leave room for, the KV cache's type, the goal it was
    /// chosen by, and whether it is a plan (the model is not loaded). Null when not known.</summary>
    internal static JsonObject? ContextJson(ServerContext? c)
    {
        if (c is null)
        {
            return null;
        }
        AgentWindow w = c.Window;
        return new JsonObject
        {
            ["size"] = c.Size,
            ["advertised"] = w.Advertised,
            ["headroom"] = w.Headroom,
            ["output"] = w.Output,
            ["input"] = w.Input,
            ["output_floor"] = ChatTurnBuilder.OutputFloor(null, c.Size),
            ["kv"] = "f16",
            ["goal"] = c.Goal,
            ["planned"] = c.Planned,
        };
    }

    /// <summary>The prefix cache of /health: parked conversations, their bytes and the budget, and the
    /// conversation held in VRAM (null: no model, or no RAM budget, nothing held and no disk
    /// tier; a budget of 0: nothing is parked in RAM).</summary>
    internal static JsonObject? PrefixCacheJson(PrefixCacheStatus? p, Runtime.PrefixCache.PrefixDiskStatus? disk = null) => p is null ? null : new JsonObject
    {
        ["entries"] = p.Entries,
        ["bytes"] = p.Bytes,
        ["budget"] = p.BudgetBytes,
        ["held_tokens"] = p.HeldTokens,
        ["held_bytes"] = p.HeldBytes,
        ["disk"] = disk is null ? null : new JsonObject
        {
            ["path"] = disk.Path,
            ["files"] = disk.Files,
            ["bytes"] = disk.Bytes,
            ["budget"] = disk.BudgetBytes,
            ["read_bytes_per_second"] = disk.ReadBytesPerSecond,
            ["hits"] = disk.Hits,
            ["misses"] = disk.Misses,
            ["written_today"] = disk.WrittenToday,
            ["write_cap"] = disk.WriteCapBytes,
            ["ready"] = disk.Ready,
        },
    };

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
            ["demoted_critical"] = s.KmtDemotedCritical,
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
            ["units_grown"] = m.UnitsGrown,
            ["bytes_grown"] = m.BytesGrown,
            ["failed_grows"] = m.FailedGrows,
            ["last_action"] = m.LastAction,
            ["last_action_time"] = m.LastActionTime?.ToString("O"),
            ["elastic"] = new JsonArray(m.Items.Select(i => (JsonNode)new JsonObject
            {
                ["name"] = i.Name,
                ["tier"] = i.Tier == MemoryTier.Vram ? "vram" : "ram",
                ["bytes"] = i.Bytes,
                ["max_bytes"] = i.MaxBytes,
                ["pages"] = i.Units,
                ["live_pages"] = i.LiveUnits,
                ["last_probe_gb_per_s"] = i.LastBandwidth is { } bw
                    ? new JsonArray(bw.Select(b => (JsonNode?)(double.IsNaN(b) ? null : Math.Round(b / 1e9, 1))).ToArray())
                    : null,
            }).ToArray()),
            ["events"] = new JsonArray(m.Events.Select(e => (JsonNode)new JsonObject
            {
                ["seq"] = e.Sequence,
                ["time"] = e.Time.ToString("O"),
                ["kind"] = e.Kind switch
                {
                    MemoryEventKind.Shrink => "shrink",
                    MemoryEventKind.Grow => "grow",
                    MemoryEventKind.GrowFailed => "grow_failed",
                    MemoryEventKind.Rebuild => "rebuild",
                    _ => "warning",
                },
                ["item"] = e.Item,
                ["bytes"] = e.Bytes,
                ["live_units"] = e.LiveUnits,
                ["units"] = e.Units,
                ["message"] = e.Message,
            }).ToArray()),
        };
    }

    /// <summary>The model name agent configurations use (docs/design-app.md, "Model name"): listed by /v1/models beside
    /// the model's own id, so a configuration that names it keeps working whatever model is loaded. Like every other
    /// name, it is served by the model in use: requests are not checked against the list.</summary>
    public const string AgentAlias = "directllm";

    /// <summary>/v1/models never loads: the model in use is listed (its details only once loaded), then the
    /// <see cref="AgentAlias"/> entry; no model in use, an empty list.</summary>
    private Task Models(HttpContext ctx)
    {
        var data = new JsonArray();
        if (_source.ModelId is not null)
        {
            Engine? e = _source.Current?.Engine;
            JsonObject Entry(string id) => new()
            {
                ["id"] = id,
                ["object"] = "model",
                ["created"] = _created,
                ["owned_by"] = "directllm",
                ["meta"] = e is null ? null : new JsonObject
                {
                    ["architecture"] = e.Config.Architecture,
                    ["n_ctx"] = e.ContextSize,
                    ["n_ctx_train"] = e.Config.ContextLength,
                    ["n_vocab"] = e.Config.VocabSize,
                    ["n_layer"] = e.Config.LayerCount,
                    ["n_embd"] = e.Config.EmbeddingLength,
                },
            };
            data.Add(Entry(ModelId));
            if (ModelId != AgentAlias)
            {
                data.Add(Entry(AgentAlias));
            }
        }
        return WriteJson(ctx, new JsonObject { ["object"] = "list", ["data"] = data });
    }

    /// <summary>The loaded model, loading it if needed; no model or a failed load is a 503.</summary>
    private async Task<LoadedModel> Model(CancellationToken ct)
    {
        try
        {
            return await _source.GetAsync(ct);
        }
        catch (ModelUnavailableException e)
        {
            throw new ApiException(503, e.Message, "server_error", e.Code);
        }
    }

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
        BpeTokenizer tok = (await Model(ctx.RequestAborted)).Engine.Tokenizer;
        List<int> ids = tok.Encode(text, parseSpecial, addSpecial && tok.AddBos);
        var tokens = new JsonArray();
        foreach (int id in ids)
        {
            tokens.Add(withPieces ? new JsonObject { ["id"] = id, ["piece"] = Piece(tok.TokenBytes(id)) } : JsonValue.Create(id));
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
        BpeTokenizer tok = (await Model(ctx.RequestAborted)).Engine.Tokenizer;
        List<int> ids = OpenAiRequest.ParseTokenIds(tokens, tok, "tokens");
        await WriteJson(ctx, new JsonObject { ["content"] = tok.Decode(ids) });
    }

    private ApiException Busy(HttpContext ctx)
    {
        ctx.Response.Headers.RetryAfter = "5";
        string why = Options.MaxQueue <= 0 ? "a request is running and --max-queue is 0" : $"{Options.MaxQueue} requests are already waiting";
        return new ApiException((int)HttpStatusCode.ServiceUnavailable, $"The server is busy ({why}); retry later", "server_busy", "queue_full");
    }

    /// <summary>The KV cache could not grow to hold the conversation (no video memory left) before the context's
    /// end: 503 <c>kv_cache_exhausted</c>, with the engine's account of where it stopped.</summary>
    private static ApiException KvCacheExhausted(string message) => new(503, message, "server_error", "kv_cache_exhausted");

    private static ApiException DeviceLost() => new(503,
        "The GPU device was lost during this request; the server is reloading the model. Retry the request.",
        "server_error", "device_lost");

    /// <summary>Test hook: completes when a recovery job queued after device loss has finished.</summary>
    internal Task LastRecovery { get; private set; } = Task.CompletedTask;

    /// <summary>Awaits a generation job; on device loss queues the engine's recovery as a job of its own (so this
    /// request gets its 503 at once and later requests find a rebuilt device) and rethrows.</summary>
    private async Task<T> RecoverOnDeviceLoss<T>(Engine engine, Task<T> job)
    {
        try
        {
            return await job.ConfigureAwait(false);
        }
        catch (DeviceRemovedException e)
        {
            Options.Log?.Invoke($"error: GPU device lost ({e.Message}); recovering");
            // If the queue is full, the next request recovers lazily (Engine.EnsureReady) instead.
            if (_queue.TryEnqueue((_, _) => Task.Run(() => engine.RecoverDevice()), _shutdown.Token, out Task recovery))
            {
                LastRecovery = recovery;
            }
            throw;
        }
    }

    private static ApiException ShuttingDown() => new(503, "The server is shutting down", "server_error", "shutting_down");

    private Task Generate(HttpContext ctx, bool chat) => Serve(ctx, (body, m) =>
    {
        ApiRequest req = chat
            ? OpenAiRequest.ParseChat(body, m.Engine, Options, m.MaxPromptBytes)
            : OpenAiRequest.ParseCompletion(body, m.Engine, Options, m.MaxPromptBytes);
        return (req, new OpenAiCompletionWriter(ctx, ModelId, chat, req.IncludeUsage));
    });

    private Task Responses(HttpContext ctx) => Serve(ctx, (body, m) =>
    {
        ResponsesRequest r = ResponsesRequest.Parse(body, _responses, ImageInput.For(Options), vision: m.Engine.Vision is not null);
        ApiRequest req = OpenAiRequest.BuildChat(r.Chat, m.Engine, Options, m.MaxPromptBytes);
        return (req, new ResponsesWriter(ctx, ModelId, r, _responses, m.Engine.Tokenizer));
    });

    private Task Messages(HttpContext ctx) => Serve(ctx, (body, m) =>
    {
        ChatInput input = MessagesRequest.Parse(body, images: ImageInput.For(Options), vision: m.Engine.Vision is not null);
        ApiRequest req = OpenAiRequest.BuildChat(input, m.Engine, Options, m.MaxPromptBytes);
        return (req, new MessagesWriter(ctx, ModelId, req.Generation.Prompt.Count));
    });

    /// <summary>/v1/messages/count_tokens: the prompt a Messages request renders to, counted without generating.</summary>
    private async Task CountTokens(HttpContext ctx)
    {
        JsonElement body = await ReadBody(ctx);
        ChatInput input = MessagesRequest.Parse(body, countOnly: true, ImageInput.For(Options));
        LoadedModel m = await Model(ctx.RequestAborted);
        List<int> prompt = OpenAiRequest.BuildChat(input, m.Engine, Options, promptOnly: true).Generation.Prompt;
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
    /// has started, to an error event). With the model loaded the body is parsed before queueing (so a bad request is
    /// a 400 at once); otherwise the job loads the model first and parses after, while a streaming client gets its
    /// headers and keep-alives.</summary>
    private async Task Serve(HttpContext ctx, Func<JsonElement, LoadedModel, (ApiRequest Request, ReplyWriter Writer)> parse)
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
        if (_source.State == EngineState.NoModel)
        {
            await Model(ctx.RequestAborted); // throws no_model
        }
        LoadedModel? loaded = _source.Current;
        (ApiRequest Request, ReplyWriter Writer)? parsed = loaded is null ? null : parse(body, loaded);
        bool stream = parsed?.Request.Stream ?? (body.ValueKind == JsonValueKind.Object && body.TryGetProperty("stream", out JsonElement st) &&
                                                  st.ValueKind == JsonValueKind.True);
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted, _shutdown.Token);
        CancellationToken ct = linked.Token;

        ChatReply? result = null;
        ApiRequest? req = parsed?.Request;
        ReplyWriter? writer = parsed?.Writer;
        var sw = Stopwatch.StartNew();
        // A streaming job starts generating once the request thread has finished writing headers and keep-alives;
        // it says when it is about to (after loading the model and parsing, if it had to).
        RequestObservation? observed = RequestObservation.Of(ctx);
        var begin = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var ready = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Func<IEngineSource, CancellationToken, Task> work = async (_, jct) =>
        {
            // The model parsed against may have been replaced by a job ahead of this one (the app changed the model in
            // use): then the request is parsed again against the one loaded now.
            if (_source.Current is null)
            {
                observed?.Phase(RequestPhase.Loading);
            }
            LoadedModel m = loaded is not null && ReferenceEquals(_source.Current, loaded) ? loaded : await Model(jct);
            if (req is null || !ReferenceEquals(m, loaded))
            {
                (req, writer) = parse(body, m);
            }
            if (stream)
            {
                begin.TrySetResult();
                await ready.Task.WaitAsync(jct);
                result = await RecoverOnDeviceLoss(m.Engine, Stream(Observed(m, observed), req.Generation, writer!, jct));
            }
            else
            {
                result = await RecoverOnDeviceLoss(m.Engine, ChatRunner.RunAsync(Observed(m, observed), req.Generation, OnDelta(_ => ValueTask.CompletedTask), jct));
            }
        };
        if (!_queue.TryEnqueue(work, ct, out Task done, out _))
        {
            throw Busy(ctx);
        }
        observed?.Phase(RequestPhase.Queued, req?.Generation.Prompt.Count ?? 0);

        try
        {
            if (stream)
            {
                await StartSse(ctx, Task.WhenAny(begin.Task, done), ct);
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
                // The request was checked against the context before it ran, so an overflow now is the KV cache
                // failing to grow (no video memory left) short of the planned context: the server's failure, not the
                // client's limit, and never passed off as a length stop.
                ContextOverflowException => KvCacheExhausted(e.Message),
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
            observed?.Fail(error);
            try
            {
                if (writer is not null)
                {
                    await writer.StreamErrorAsync(error);
                }
                else
                {
                    // The model could not be loaded, or the body not parsed, after the stream started.
                    string text = IsAnthropic(ctx)
                        ? "event: error\ndata: " + error.ToAnthropicJson().ToJsonString(Json) + "\n\n"
                        : IsResponses(ctx) ? ResponsesWriter.FailedWithoutRequest(ModelId, error)
                        : "data: " + error.ToJson().ToJsonString(Json) + "\n\n";
                    await ctx.Response.WriteAsync(text, CancellationToken.None);
                    await ctx.Response.Body.FlushAsync(CancellationToken.None);
                }
            }
            catch (Exception)
            {
            }
            return;
        }

        observed?.Done(result!);
        GenerationStats s = result!.Stats;
        string finish = result.ContextFull ? $"{result.FinishReason} (the context is full: {result.ContextSize} tokens)" : result.FinishReason;
        Options.Log?.Invoke($"{ctx.Request.Path}: {StatsText.Line(s, separator: ", ")}, finish {finish}, " +
            string.Create(System.Globalization.CultureInfo.InvariantCulture, $"prefill {s.PrefillTokensPerSecond:F0} tok/s, {sw.Elapsed.TotalSeconds:F1}s"));
        if (!stream)
        {
            await WriteJson(ctx, writer!.Response(result));
        }
    }

    private ITokenGenerator Observed(LoadedModel m, RequestObservation? observed) =>
        observed is null ? Generator(m) : observed.Observe(Generator(m));

    private Func<TextDelta, ValueTask> OnDelta(Func<TextDelta, ValueTask> inner) => TestDeltaHook is { } hook
        ? d =>
        {
            hook(d);
            return inner(d);
        }
        : inner;

    /// <summary>Sends the SSE headers right away, then a keep-alive comment every <see cref="DirectLlmServerOptions.KeepAliveInterval"/>
    /// until <paramref name="started"/> (the job is about to generate, or has ended), so clients and proxies see a
    /// live connection while it is queued or loading the model.</summary>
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

    private async Task<ChatReply> Stream(ITokenGenerator generator, GenerationRequest req, ReplyWriter writer, CancellationToken ct)
    {
        await writer.BeginAsync(ct);
        ChatReply result = await ChatRunner.RunAsync(generator, req, OnDelta(d => writer.DeltaAsync(d, ct)), ct);
        await writer.EndAsync(result, ct);
        return result;
    }

    /// <summary>Cancels running and queued generations, then releases the session.</summary>
    public async ValueTask DisposeAsync()
    {
        CancelAll();
        if (_ownsQueue)
        {
            await _queue.DisposeAsync().ConfigureAwait(false);
        }
        _ownedSource?.Dispose();
        _shutdown.Dispose();
    }
}
