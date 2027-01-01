using System.Globalization;
using DirectLLM.App.Agents;
using DirectLLM.App.Localization;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.App.Services;

/// <summary>One row of the request log: a running or finished request of the server, or a chat turn. Metadata only:
/// no prompt, no answer, no header value.</summary>
public sealed record RequestRow
{
    public required long Id { get; init; }
    public required DateTimeOffset Time { get; init; }

    /// <summary>The agent the <c>User-Agent</c> maps to, else its first token; "Chat" (in the UI language) for the app's chat.</summary>
    public required string Client { get; init; }

    /// <summary>"/v1/messages", or "chat".</summary>
    public required string Endpoint { get; init; }

    public bool IsRunning { get; init; }
    public RequestPhase Phase { get; init; }

    /// <summary>The HTTP status (0 while running; 200 for a chat turn that finished).</summary>
    public int Status { get; init; }

    public int PromptTokens { get; init; }
    public int CachedTokens { get; init; }

    /// <summary>Where the cached tokens came from: the live KV cache, or a conversation the prefix cache restored from
    /// RAM or from disk.</summary>
    public PrefixSource Prefix { get; init; }

    /// <summary>The length of a conversation the prefix cache had parked and then evicted, which this prompt would
    /// have continued (0: none).</summary>
    public int EvictedTokens { get; init; }

    /// <summary>Tokens and bytes of the conversation held in VRAM beside this request (0: none).</summary>
    public int HeldTokens { get; init; }
    public long HeldBytes { get; init; }

    public int OutputTokens { get; init; }
    public double DecodeTokensPerSecond { get; init; }
    public double PrefillTokensPerSecond { get; init; }
    public TimeSpan Duration { get; init; }
    public string? FinishReason { get; init; }

    /// <summary>The reply stopped because the conversation filled the context of <see cref="ContextSize"/> tokens.</summary>
    public bool ContextFull { get; init; }
    public int ContextSize { get; init; }
    public string? ErrorCode { get; init; }
    public string? ErrorMessage { get; init; }

    public bool Failed => ErrorCode is not null || Status >= 400;

    /// <summary>How the request ended, for the log's last column: the error code, else the finish reason, with "the
    /// context is full" for a length stop that filled the context.</summary>
    public string? End => ErrorCode ?? (ContextFull ? Loc.Format("Requests_ContextFull", FinishReason, ContextSize) : FinishReason);
}

/// <summary>The requests the server ran and the chat's turns (docs/design-app.md, "Request observer"): the last
/// <see cref="Capacity"/> finished ones, the running ones, and totals since the server started. It implements the
/// server's observer; the chat reports its turns through <see cref="ChatStarted"/> and <see cref="ChatFinished"/>.
/// Thread-safe; <see cref="Changed"/> is raised at most four times a second (by <see cref="IClock"/>), and a change
/// that was held back is visible through <see cref="Version"/> to the next timer tick.</summary>
public sealed class RequestLog(IClock clock) : IRequestObserver
{
    public const int Capacity = 200;

    private static readonly TimeSpan Throttle = TimeSpan.FromMilliseconds(250);

    private readonly Lock _lock = new();
    private readonly Dictionary<long, RequestRow> _running = [];
    private readonly LinkedList<RequestRow> _finished = new();
    private long _chatIds;
    private DateTimeOffset _lastRaised = DateTimeOffset.MinValue;
    private int _version;

    /// <summary>Raised (on any thread) when rows or totals changed, at most every 250 ms.</summary>
    public event Action? Changed;

    /// <summary>Increases with every change (raised or held back).</summary>
    public int Version => Volatile.Read(ref _version);

    /// <summary>Requests finished since the server started (or <see cref="ResetTotals"/>).</summary>
    public int TotalRequests { get; private set; }

    public long TotalPromptTokens { get; private set; }
    public long TotalOutputTokens { get; private set; }
    public int TotalErrors { get; private set; }

    /// <summary>The decode and prefill speed of the last finished generation (0 before one).</summary>
    public double LastDecodeTokensPerSecond { get; private set; }

    public double LastPrefillTokensPerSecond { get; private set; }

    /// <summary>The running requests and the finished ones, newest first.</summary>
    public IReadOnlyList<RequestRow> Rows
    {
        get
        {
            lock (_lock)
            {
                return [.. _running.Values.OrderByDescending(r => r.Time), .. _finished];
            }
        }
    }

    public int RunningCount
    {
        get
        {
            lock (_lock)
            {
                return _running.Values.Count(r => r.Phase != RequestPhase.Queued);
            }
        }
    }

    public int WaitingCount
    {
        get
        {
            lock (_lock)
            {
                return _running.Values.Count(r => r.Phase == RequestPhase.Queued);
            }
        }
    }

    /// <summary>The running request that generates now, or null.</summary>
    public RequestRow? Active
    {
        get
        {
            lock (_lock)
            {
                return _running.Values.Where(r => r.Phase is RequestPhase.Prefill or RequestPhase.Decode).MaxBy(r => r.Time);
            }
        }
    }

    /// <summary>The totals start again (the server started).</summary>
    public void ResetTotals()
    {
        lock (_lock)
        {
            TotalRequests = 0;
            TotalPromptTokens = 0;
            TotalOutputTokens = 0;
            TotalErrors = 0;
        }
        Raise(force: true);
    }

    /// <summary>Empties the list of finished requests (the running ones stay).</summary>
    public void Clear()
    {
        lock (_lock)
        {
            _finished.Clear();
        }
        Raise(force: true);
    }

    void IRequestObserver.Started(RequestStart start)
    {
        lock (_lock)
        {
            string client = AgentCatalog.ClientName(start.UserAgent);
            _running[start.Id] = new RequestRow
            {
                Id = start.Id, Time = start.Time, Client = client, Endpoint = start.Path, IsRunning = true, Phase = RequestPhase.Queued,
            };
        }
        Raise();
    }

    void IRequestObserver.Progress(long id, RequestPhase phase, int promptTokens, int cachedTokens, int outputTokens)
    {
        lock (_lock)
        {
            if (_running.TryGetValue(id, out RequestRow? row))
            {
                _running[id] = row with
                {
                    Phase = phase, PromptTokens = Math.Max(row.PromptTokens, promptTokens), CachedTokens = cachedTokens,
                    OutputTokens = outputTokens,
                };
            }
        }
        Raise();
    }

    void IRequestObserver.Finished(RequestRecord record)
    {
        lock (_lock)
        {
            if (!_running.Remove(record.Id, out RequestRow? row))
            {
                return;
            }
            Finish(row, record);
        }
        Raise(force: true);
    }

    /// <summary>A chat turn starts; returns its id for <see cref="ChatFinished"/>.</summary>
    public long ChatStarted()
    {
        long id = -Interlocked.Increment(ref _chatIds);
        lock (_lock)
        {
            _running[id] = new RequestRow
            {
                Id = id, Time = clock.Now, Client = Loc.Get("Requests_ChatClient"), Endpoint = "chat", IsRunning = true, Phase = RequestPhase.Prefill,
            };
        }
        Raise();
        return id;
    }

    /// <summary>A chat turn ended: with its statistics, or stopped (no stats), or failed with <paramref name="error"/>;
    /// <paramref name="contextFull"/> is the context size when the reply stopped because it filled it (0: it did not).</summary>
    public void ChatFinished(long id, GenerationStats? stats, string? error = null, bool stopped = false, int contextFull = 0)
    {
        lock (_lock)
        {
            if (!_running.Remove(id, out RequestRow? row))
            {
                return;
            }
            Finish(row, new RequestRecord
            {
                Id = id, Status = error is null ? 200 : 500, ErrorCode = error is null ? null : "error", ErrorMessage = error,
                FinishReason = stopped ? "stopped" : stats?.FinishReason?.ToString().ToLowerInvariant(), Stats = stats,
                ContextFull = contextFull > 0 && !stopped && error is null, ContextSize = contextFull,
                Duration = clock.Now - row.Time,
            });
        }
        Raise(force: true);
    }

    private void Finish(RequestRow row, RequestRecord record)
    {
        GenerationStats? s = record.Stats;
        RequestRow done = row with
        {
            IsRunning = false,
            Status = record.Status,
            PromptTokens = s?.PromptTokens ?? row.PromptTokens,
            CachedTokens = s?.ReusedTokens ?? row.CachedTokens,
            Prefix = s?.PrefixSource ?? PrefixSource.None,
            EvictedTokens = s?.LostTokens ?? 0,
            HeldTokens = s?.HeldTokens ?? 0,
            HeldBytes = s?.HeldBytes ?? 0,
            OutputTokens = s?.GeneratedTokens ?? row.OutputTokens,
            DecodeTokensPerSecond = s?.DecodeTokensPerSecond ?? 0,
            PrefillTokensPerSecond = s?.PrefillTokensPerSecond ?? 0,
            Duration = record.Duration,
            FinishReason = record.FinishReason,
            ContextFull = record.ContextFull,
            ContextSize = record.ContextSize,
            ErrorCode = record.ErrorCode,
            ErrorMessage = record.ErrorMessage,
        };
        _finished.AddFirst(done);
        while (_finished.Count > Capacity)
        {
            _finished.RemoveLast();
        }
        TotalRequests++;
        TotalPromptTokens += done.PromptTokens;
        TotalOutputTokens += done.OutputTokens;
        if (done.Failed)
        {
            TotalErrors++;
        }
        if (s is { GeneratedTokens: > 0 })
        {
            LastDecodeTokensPerSecond = s.DecodeTokensPerSecond;
            LastPrefillTokensPerSecond = s.PrefillTokensPerSecond;
        }
    }

    private void Raise(bool force = false)
    {
        Interlocked.Increment(ref _version);
        DateTimeOffset now = clock.Now;
        lock (_lock)
        {
            if (!force && now - _lastRaised < Throttle)
            {
                return;
            }
            _lastRaised = now;
        }
        Changed?.Invoke();
    }

    /// <summary>The log as tab-separated text (Copy, for bug reports): a header line, then one line per row.</summary>
    public static string ToTsv(IEnumerable<RequestRow> rows)
    {
        var lines = new List<string> { "time\tclient\tendpoint\tstatus\tprompt\tcached\tprefix\theld\theld MiB\toutput\tdecode tok/s\tseconds\tfinish or error" };
        foreach (RequestRow r in rows)
        {
            lines.Add(string.Join('\t',
                r.Time.ToString("HH:mm:ss", CultureInfo.InvariantCulture), r.Client, r.Endpoint,
                r.IsRunning ? "running" : r.Status.ToString(CultureInfo.InvariantCulture),
                r.PromptTokens.ToString(CultureInfo.InvariantCulture), r.CachedTokens.ToString(CultureInfo.InvariantCulture),
                PrefixText(r), r.HeldTokens.ToString(CultureInfo.InvariantCulture),
                (r.HeldBytes >> 20).ToString(CultureInfo.InvariantCulture), r.OutputTokens.ToString(CultureInfo.InvariantCulture),
                r.DecodeTokensPerSecond.ToString("F1", CultureInfo.InvariantCulture),
                r.Duration.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture),
                r.ErrorCode is { } code ? $"{code}: {r.ErrorMessage}"
                : r.ContextFull ? $"{r.FinishReason} (the context is full: {r.ContextSize} tokens)"
                : r.FinishReason ?? ""));
        }
        return string.Join(Environment.NewLine, lines) + Environment.NewLine;
    }

    /// <summary>The copied log's prefix column: "live" (the KV cache), "restored" (from RAM), "disk" (from
    /// the disk tier), "evicted" (the prefix cache had dropped the conversation this prompt continues), or empty.</summary>
    private static string PrefixText(RequestRow r) => r.Prefix switch
    {
        PrefixSource.Restored => "restored",
        PrefixSource.Disk => "disk",
        PrefixSource.Live => "live",
        _ => r.EvictedTokens > 0 ? "evicted" : "",
    };

    /// <summary>Fills the log with a fixed set of requests (<c>--demo-requests</c>, for screenshots).</summary>
    public void FillDemo()
    {
        DateTimeOffset now = clock.Now;
        IRequestObserver o = this;
        (string Agent, string Path, int Status, int Prompt, int Cached, int Output, double Seconds, string? Finish, string? Error, string? Message)[] demo =
        [
            ("claude-cli/2.1.346 (external, cli)", "/v1/messages", 200, 18_412, 17_934, 412, 9.8, "tool_use", null, null),
            ("claude-cli/2.1.346 (external, cli)", "/v1/messages", 400, 66_120, 0, 0, 0.4, null, "context_length_exceeded",
                "This model's maximum context length is 65536 tokens. However, the prompt has 66120 tokens and at least 1024 must be left for the reply, so the prompt may have at most 64512 tokens. Please reduce the length of the messages."),
            ("codex_cli_rs/0.174.0", "/v1/responses", 200, 12_805, 12_610, 236, 5.6, "tool_calls", null, null),
            ("opencode/2.4.3", "/v1/chat/completions", 200, 9_877, 9_200, 1_024, 22.1, "stop", null, null),
            ("claude-cli/2.1.346 (external, cli)", "/v1/messages/count_tokens", 200, 0, 0, 0, 0.1, null, null, null),
        ];
        for (int i = 0; i < demo.Length; i++)
        {
            var d = demo[i];
            long id = 1000 + i;
            var started = new RequestStart(id, now.AddSeconds(-30 * (demo.Length - i)), "POST", d.Path, d.Agent);
            lock (_lock)
            {
                _running[id] = new RequestRow
                {
                    Id = id, Time = started.Time, Client = AgentCatalog.ClientName(d.Agent), Endpoint = d.Path, IsRunning = true,
                };
            }
            o.Finished(new RequestRecord
            {
                Id = id, Status = d.Status, FinishReason = d.Finish, ErrorCode = d.Error, ErrorMessage = d.Message,
                Duration = TimeSpan.FromSeconds(d.Seconds),
                Stats = d.Prompt == 0 ? null : new GenerationStats
                {
                    PromptTokens = d.Prompt, ReusedTokens = d.Cached, GeneratedTokens = d.Output, DecodeEvals = d.Output,
                    DecodeSeconds = d.Output / 47.3, PrefillSeconds = Math.Max(0.05, (d.Prompt - d.Cached) / 410.0),
                },
            });
        }
        o.Started(new RequestStart(2000, now.AddSeconds(-2), "POST", "/v1/messages", "claude-cli/2.1.346 (external, cli)"));
        o.Progress(2000, RequestPhase.Decode, 19_020, 18_400, 96);
    }
}
