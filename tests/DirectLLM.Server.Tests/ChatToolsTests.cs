using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json.Nodes;
using DirectLLM.Hosting;
using DirectLLM.Hosting.Chat.Tools;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests;

/// <summary>The app's built-in tools and the tool loop (Hosting/Chat/Tools): the calculator, the fetch's address
/// rules on a local server, the result budget, and the loop's step limit, repeat stop and cancellation on the scripted
/// generator with the tiny model's Qwen3 template.</summary>
public class ChatToolsTests
{
    private static Engine Engine => TinyModel.Qwen3;

    [Theory]
    [InlineData("1 + 2 * 3", "7")]
    [InlineData("(1 + 2) * 3", "9")]
    [InlineData("2 ^ 3 ^ 2", "512")]
    [InlineData("2 ** 10", "1024")]
    [InlineData("-2 ^ 2", "-4")]
    [InlineData("10 / 4", "2.5")]
    [InlineData("10 % 3", "1")]
    [InlineData("0.1 + 0.2", "0.3")]
    [InlineData("1_000_000 * 3", "3000000")]
    [InlineData("1.5e3 + 2E-1", "1500.2")]
    [InlineData("sqrt(16) + abs(-3)", "7")]
    [InlineData("max(1, 7, 3) - min(4, 2)", "5")]
    [InlineData("round(2.5) + round(3.14159, 2)", "6.14")]
    [InlineData("pow(2, 8)", "256")]
    [InlineData("floor(-1.5) + ceil(1.2)", "0")]
    [InlineData("2 * pi", "6.28318530717959")]
    [InlineData("ln(e) + log(1000)", "4")]
    [InlineData("1234 * 5678", "7006652")]
    public void TheCalculatorEvaluates(string expression, string expected) =>
        Assert.Equal(expected, Calculator.Format(Calculator.Evaluate(expression)));

    [Theory]
    [InlineData("1 / 0", "Division by zero")]
    [InlineData("1 +", "ends too early")]
    [InlineData("(1 + 2", "Missing ')'")]
    [InlineData("2 3", "Unexpected '3'")]
    [InlineData("foo(1)", "Unknown function 'foo'")]
    [InlineData("x + 1", "Unknown name 'x'")]
    [InlineData("sqrt(1, 2)", "sqrt takes 1 argument")]
    [InlineData("System.IO.File.Delete(\"a\")", "Unknown name")]
    [InlineData("1; 2", "Unexpected ';'")]
    public void TheCalculatorRefusesWhatItCannotRead(string expression, string message)
    {
        FormatException e = Assert.Throws<FormatException>(() => Calculator.Evaluate(expression));
        Assert.Contains(message, e.Message);
    }

    [Fact]
    public void TheCalculatorLimitsNestingAndLength()
    {
        Assert.Throws<FormatException>(() => Calculator.Evaluate(new string('(', 500) + "1" + new string(')', 500)));
        Assert.Throws<FormatException>(() => Calculator.Evaluate(string.Join("+", Enumerable.Repeat("1", 600))));
    }

    [Fact]
    public async Task TheBuiltInToolsAnswer()
    {
        IReadOnlyList<ChatTool> tools = BuiltInTools.Create(webFetch: false, now: () => new DateTimeOffset(2026, 12, 12, 9, 30, 0, TimeSpan.FromHours(8)));
        Assert.Equal([BuiltInTools.Time, BuiltInTools.Calculate], tools.Select(t => t.Name));
        Assert.Contains(BuiltInTools.Fetch, BuiltInTools.Create(webFetch: true).Select(t => t.Name));
        string time = await tools[0].Run([], CancellationToken.None);
        Assert.StartsWith("2026-12-12 09:30:00 (Saturday), time zone ", time);
        Assert.Contains("UTC+08:00", time);
        Assert.Equal("42", await tools[1].Run(new JsonObject { ["expression"] = "6 * 7" }, CancellationToken.None));
        Assert.Equal("Used calculate: 6 * 7", ChatTool.Line(tools[1], "calculate", "{\"expression\": \"6 * 7\"}"));
        Assert.Equal("Used fetch_url: example.com", ChatTool.Line(BuiltInTools.Find("fetch_url"), "fetch_url", "{\"url\": \"https://example.com/a?b\"}"));
        Assert.Equal("Used get_current_time", ChatTool.Line(tools[0], "get_current_time", "{}"));
        Assert.True(ChatTools.Supports(Engine.Template));
        JsonNode definition = tools[1].Definition;
        Assert.Equal("calculate", (string?)definition["function"]!["name"]);
        Assert.Equal("expression", (string?)definition["function"]!["parameters"]!["required"]![0]);
    }

    [Fact]
    public void HtmlBecomesText()
    {
        const string Html = "<html><head><title>The &amp; title</title><style>p{color:red}</style><script>alert('x')</script></head>" +
                            "<body><!-- hidden --><h1>Heading</h1><p>One   <b>bold</b>\nline.</p><ul><li>a</li><li>b</li></ul>" +
                            "<script src=x>var y = '<p>';</script><p>End&nbsp;&lt;tag&gt;</p></body></html>";
        Assert.Equal("The & title\n\nHeading\n\nOne bold line.\n\n- a\n\n- b\n\nEnd <tag>", HtmlText.ToText(Html).Replace("\n\n\n", "\n\n"));
        // An element that is not closed runs to the end; nothing throws on broken markup.
        Assert.Equal("text", HtmlText.ToText("text<script>never closed <p>"));
    }

    [Theory]
    [InlineData("127.0.0.1", false)]
    [InlineData("10.1.2.3", false)]
    [InlineData("172.16.0.1", false)]
    [InlineData("172.31.255.255", false)]
    [InlineData("192.168.1.1", false)]
    [InlineData("169.254.169.254", false)]
    [InlineData("100.64.0.1", false)]
    [InlineData("0.0.0.0", false)]
    [InlineData("224.0.0.1", false)]
    [InlineData("::1", false)]
    [InlineData("::", false)]
    [InlineData("fe80::1", false)]
    [InlineData("fd00::1", false)]
    [InlineData("::ffff:192.168.0.1", false)]
    [InlineData("64:ff9b::a00:1", false)]
    [InlineData("8.8.8.8", true)]
    [InlineData("172.32.0.1", true)]
    [InlineData("93.184.215.14", true)]
    [InlineData("2606:4700::6810:84e5", true)]
    [InlineData("::ffff:8.8.8.8", true)]
    public void OnlyPublicAddressesAreAllowed(string address, bool expected) =>
        Assert.Equal(expected, WebFetcher.IsPublic(IPAddress.Parse(address)));

    [Fact]
    public async Task TheFetchRefusesLocalAddressesBeforeConnecting()
    {
        await using var server = LocalServer.Start();
        using var fetcher = new WebFetcher();
        foreach (string url in new[] { $"http://127.0.0.1:{server.Port}/page", $"http://localhost:{server.Port}/page", $"http://[::1]:{server.Port}/page" })
        {
            FetchRefusedException e = await Assert.ThrowsAsync<FetchRefusedException>(() => fetcher.FetchAsync(url, CancellationToken.None));
            Assert.Contains("local or private", e.Message);
        }
        await Assert.ThrowsAsync<FetchRefusedException>(() => fetcher.FetchAsync("file:///C:/Windows/win.ini", CancellationToken.None));
        await Assert.ThrowsAsync<FetchRefusedException>(() => fetcher.FetchAsync("ftp://example.com/", CancellationToken.None));
        await Assert.ThrowsAsync<FetchRefusedException>(() => fetcher.FetchAsync("not a url", CancellationToken.None));
        Assert.Equal(0, server.Requests);
    }

    /// <summary>A fetcher that may reach the test server on loopback (and nothing else local).</summary>
    private static WebFetcher LoopbackFetcher(int maxBytes = WebFetcher.DefaultMaxBytes, TimeSpan? timeout = null) =>
        new(a => IPAddress.IsLoopback(a) || WebFetcher.IsPublic(a), maxBytes, timeout);

    [Fact]
    public async Task TheFetchReadsAPageAndChecksEveryRedirect()
    {
        await using var server = LocalServer.Start();
        using WebFetcher fetcher = LoopbackFetcher();
        (Uri url, string text) = await fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/redirect-to-page", CancellationToken.None);
        Assert.Equal("/page", url.AbsolutePath);
        Assert.Equal("Test page\n\nHello from the test server.", text);

        // A redirect to the cloud metadata address or a private one is refused, as the address itself would be.
        FetchRefusedException e = await Assert.ThrowsAsync<FetchRefusedException>(
            () => fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/redirect-to-metadata", CancellationToken.None));
        Assert.Contains("169.254.169.254", e.Message);
        await Assert.ThrowsAsync<FetchRefusedException>(
            () => fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/redirect-to-private", CancellationToken.None));
        e = await Assert.ThrowsAsync<FetchRefusedException>(
            () => fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/loop", CancellationToken.None));
        Assert.Contains("redirects", e.Message);

        (_, string missing) = await fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/missing", CancellationToken.None);
        Assert.StartsWith("HTTP 404", missing);
        (_, string binary) = await fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/binary", CancellationToken.None);
        Assert.Equal("Not text (application/pdf, 4 bytes)", binary);
    }

    [Fact]
    public async Task TheFetchCapsSizeAndTime()
    {
        await using var server = LocalServer.Start();
        using (WebFetcher fetcher = LoopbackFetcher(maxBytes: 1000))
        {
            (_, string text) = await fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/big", CancellationToken.None);
            Assert.StartsWith(new string('x', 1000), text);
            Assert.EndsWith("[only the first 1,000 bytes of the page were read]", text);
        }
        using (WebFetcher fetcher = LoopbackFetcher(timeout: TimeSpan.FromSeconds(1)))
        {
            await Assert.ThrowsAsync<TimeoutException>(() => fetcher.FetchAsync($"http://127.0.0.1:{server.Port}/slow", CancellationToken.None));
        }
    }

    [Fact]
    public void ResultsAreCutToTheBudget()
    {
        static int Quarter(string s) => (s.Length + 3) / 4;
        Assert.Equal("short", ToolLoop.Clip("short", 100, Quarter));

        string lines = string.Join("\n", Enumerable.Range(0, 1000).Select(i => $"line {i:D4} of the page"));
        string cut = ToolLoop.Clip(lines, 200, Quarter);
        Assert.True(Quarter(cut) <= 200, $"{Quarter(cut)} tokens");
        string[] parts = cut.Split('\n');
        Assert.Matches(@"^\[cut: [\d,]+ of 21,999 characters shown\]$", parts[^1]);
        Assert.Matches(@"^line \d{4} of the page$", parts[^2]);

        // With the model's tokenizer, a 2 MB text is cut without tokenizing all of it.
        string big = new('a', 2_000_000);
        int counted = 0;
        string clipped = ToolLoop.Clip(big, 512, s =>
        {
            counted += s.Length;
            return Engine.Tokenizer.Encode(s, parseSpecial: false).Count;
        });
        Assert.True(Engine.Tokenizer.Encode(clipped, parseSpecial: false).Count <= 512);
        Assert.True(counted < 1_000_000, $"{counted} characters tokenized");

        Assert.Equal(1024, ToolLoop.ResultBudget(8192));
        Assert.Equal(4096, ToolLoop.ResultBudget(262144));
    }

    private const string ToolDescription = "Echo the text back (test tool)";

    /// <summary>An echo tool that counts its runs; <paramref name="hold"/> makes a run wait until it is cancelled.</summary>
    private static ChatTool Echo(List<string> runs, TaskCompletionSource? hold = null) => new("echo", ToolDescription,
        new JsonObject { ["type"] = "object", ["properties"] = new JsonObject { ["text"] = new JsonObject { ["type"] = "string" } } },
        async (args, ct) =>
        {
            string text = (string?)args["text"] ?? "";
            runs.Add(text);
            if (hold is not null)
            {
                hold.TrySetResult();
                await Task.Delay(Timeout.Infinite, ct);
            }
            return "echo:" + text;
        },
        args => (string?)args["text"] ?? "");

    private static string Call(string text) => $"<tool_call>\n{{\"name\": \"echo\", \"arguments\": {{\"text\": \"{text}\"}}}}\n</tool_call>";

    private static Task<ToolLoopResult> Run(ScriptedGenerator generator, IReadOnlyList<ChatTool> tools, List<ToolRun> events, CancellationToken ct = default) =>
        ToolLoop.RunAsync(generator, Engine, new ChatTurn { Messages = [ChatMessage.User("go")] },
            new ChatDefaults { ReasoningEffort = ReasoningEffort.Off }, tools, _ => ValueTask.CompletedTask, r =>
            {
                events.Add(r);
                return ValueTask.CompletedTask;
            }, ct);

    [Fact]
    public async Task TheLoopRunsACallAndGoesOn()
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer) { Reply = c => c.PromptText.Contains("echo:hi") ? "It said hi." : Call("hi") };
        var runs = new List<string>();
        var events = new List<ToolRun>();
        ToolLoopResult result = await Run(generator, [Echo(runs)], events);

        Assert.Equal("It said hi.", result.Reply.Content);
        Assert.Equal("stop", result.Reply.FinishReason);
        Assert.Equal(["hi"], runs);
        Assert.Equal(2, events.Count);
        Assert.Null(events[0].Result);
        Assert.Equal("echo:hi", events[1].Result);
        Assert.Equal("Used echo: hi", events[1].Line);

        Assert.Equal(2, result.ToolTurns.Count);
        Assert.Equal("assistant", result.ToolTurns[0].Role);
        ToolCall call = Assert.Single(result.ToolTurns[0].ToolCalls);
        Assert.Equal("echo", call.Name);
        Assert.Equal(("tool", "echo:hi", call.Id), (result.ToolTurns[1].Role, result.ToolTurns[1].Content, result.ToolTurns[1].ToolCallId));

        GenerateCall second = generator.Calls.ToArray()[1];
        Assert.Contains("<tool_response>\necho:hi\n</tool_response>", second.PromptText);
        Assert.Contains(ToolDescription, second.PromptText);
    }

    [Fact]
    public async Task TheLoopStopsOfferingToolsAfterFiveSteps()
    {
        int n = 0;
        var generator = new ScriptedGenerator(Engine.Tokenizer)
        {
            // Calls forever with new arguments; without tools offered it answers.
            Reply = c => c.PromptText.Contains(ToolDescription) ? Call("s" + n++) : "Done.",
        };
        var runs = new List<string>();
        ToolLoopResult result = await Run(generator, [Echo(runs)], []);

        Assert.Equal(ToolLoop.MaxSteps, runs.Count);
        Assert.Equal(ToolLoop.MaxSteps + 1, generator.Calls.Count);
        Assert.DoesNotContain(ToolDescription, generator.Calls.Last().PromptText);
        Assert.Equal("Done.", result.Reply.Content);
        Assert.Equal(2 * ToolLoop.MaxSteps, result.ToolTurns.Count);
    }

    [Fact]
    public async Task ARepeatedCallIsNotRunAgainAndTheModelAnswers()
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer) { Reply = c => c.PromptText.Contains(ToolDescription) ? Call("same") : "Answer." };
        var runs = new List<string>();
        ToolLoopResult result = await Run(generator, [Echo(runs)], []);

        Assert.Equal(["same"], runs);
        Assert.Equal(3, generator.Calls.Count);
        Assert.Equal("Answer.", result.Reply.Content);
        Assert.Equal(ToolLoop.RepeatedNote, result.ToolTurns[^1].Content);
    }

    [Fact]
    public async Task UnknownToolsAndFailuresGoBackAsErrors()
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer)
        {
            Reply = c => c.PromptText.Contains("Error:") ? "Sorry." : "<tool_call>\n{\"name\": \"nope\", \"arguments\": {}}\n</tool_call>",
        };
        ToolLoopResult result = await Run(generator, [Echo([])], []);
        Assert.Equal("Error: there is no tool named 'nope'", result.ToolTurns[1].Content);
        Assert.Equal("Sorry.", result.Reply.Content);

        generator.Reply = c => c.PromptText.Contains("Error:") ? "Sorry." : "<tool_call>\n{\"name\": \"calculate\", \"arguments\": {\"expression\": \"1/0\"}}\n</tool_call>";
        result = await Run(generator, BuiltInTools.Create(webFetch: false), []);
        Assert.Equal("Error: Division by zero", result.ToolTurns[1].Content);
    }

    [Fact]
    public async Task WithoutToolsTheTurnIsOneReply()
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer) { Reply = _ => Call("x") };
        ToolLoopResult result = await Run(generator, [], []);
        Assert.Single(generator.Calls);
        Assert.Empty(result.ToolTurns);
        Assert.Contains("<tool_call>", result.Reply.Content);
    }

    [Fact]
    public async Task StoppingWhileAToolRunsEndsTheTurn()
    {
        var generator = new ScriptedGenerator(Engine.Tokenizer) { Reply = _ => Call("wait") };
        var hold = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var cts = new CancellationTokenSource();
        Task<ToolLoopResult> run = Run(generator, [Echo([], hold)], [], cts.Token);
        await hold.Task.WaitAsync(TimeSpan.FromSeconds(60));
        cts.Cancel();
        ToolLoopResult result = await run.WaitAsync(TimeSpan.FromSeconds(60));
        Assert.True(result.Reply.Cancelled);
        Assert.Empty(result.Reply.ToolCalls);
        Assert.Empty(result.ToolTurns);
        Assert.Single(generator.Calls);
    }

    /// <summary>A minimal HTTP/1.1 server on 127.0.0.1 with canned answers per path.</summary>
    private sealed class LocalServer : IAsyncDisposable
    {
        private readonly TcpListener _listener = new(IPAddress.Loopback, 0);
        private readonly CancellationTokenSource _stop = new();
        private int _requests;

        public int Port => ((IPEndPoint)_listener.LocalEndpoint).Port;
        public int Requests => _requests;

        public static LocalServer Start()
        {
            var s = new LocalServer();
            s._listener.Start();
            _ = s.AcceptAsync();
            return s;
        }

        private async Task AcceptAsync()
        {
            while (!_stop.IsCancellationRequested)
            {
                TcpClient client;
                try
                {
                    client = await _listener.AcceptTcpClientAsync(_stop.Token);
                }
                catch (Exception)
                {
                    return;
                }
                _ = ServeAsync(client);
            }
        }

        private async Task ServeAsync(TcpClient client)
        {
            using (client)
            {
                try
                {
                    NetworkStream stream = client.GetStream();
                    var reader = new StreamReader(stream, Encoding.ASCII);
                    string? first = await reader.ReadLineAsync();
                    while (!string.IsNullOrEmpty(await reader.ReadLineAsync()))
                    {
                    }
                    Interlocked.Increment(ref _requests);
                    string path = first?.Split(' ')[1] ?? "/";
                    (string status, string type, byte[] body, string? location) = path switch
                    {
                        "/page" => ("200 OK", "text/html; charset=utf-8",
                            Encoding.UTF8.GetBytes("<html><head><title>Test page</title></head><body><p>Hello from the test server.</p></body></html>"), null),
                        "/redirect-to-page" => ("302 Found", "text/plain", [], "/page"),
                        "/redirect-to-metadata" => ("302 Found", "text/plain", [], "http://169.254.169.254/latest/meta-data/"),
                        "/redirect-to-private" => ("301 Moved Permanently", "text/plain", [], "http://10.0.0.1/admin"),
                        "/loop" => ("302 Found", "text/plain", [], "/loop"),
                        "/big" => ("200 OK", "text/plain", Encoding.ASCII.GetBytes(new string('x', 100_000)), null),
                        "/binary" => ("200 OK", "application/pdf", "%PDF"u8.ToArray(), null),
                        _ => ("404 Not Found", "text/plain", Encoding.ASCII.GetBytes("no such page"), (string?)null),
                    };
                    if (path == "/slow")
                    {
                        await Task.Delay(TimeSpan.FromSeconds(30), _stop.Token);
                        return;
                    }
                    string head = $"HTTP/1.1 {status}\r\nContent-Type: {type}\r\nContent-Length: {body.Length}\r\nConnection: close\r\n" +
                                  (location is null ? "" : $"Location: {location}\r\n") + "\r\n";
                    await stream.WriteAsync(Encoding.ASCII.GetBytes(head));
                    await stream.WriteAsync(body);
                }
                catch (Exception)
                {
                    // The client went away (a cap or a timeout).
                }
            }
        }

        public ValueTask DisposeAsync()
        {
            _stop.Cancel();
            _listener.Stop();
            _stop.Dispose();
            return ValueTask.CompletedTask;
        }
    }
}
