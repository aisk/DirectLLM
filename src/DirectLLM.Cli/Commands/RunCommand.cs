using System.CommandLine;
using System.Text;
using DirectLLM.Cli.Chat;
using DirectLLM.Cpu;
using DirectLLM.Hosting.Chat;
using DirectLLM.Model;
using DirectLLM.Models;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;
using DirectLLM.Vision;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm run</c>: one reply to <c>-p</c>, or without it an interactive chat.</summary>
internal static class RunCommand
{
    public static readonly Option<string?> Prompt = new("--prompt", "-p") { Description = "Answer this prompt and exit (default: interactive chat)" };
    public static readonly Option<string?> System = new("--system") { Description = "System prompt" };
    public static readonly Option<bool> Raw = new("--raw") { Description = "Complete the prompt as plain text, without the chat template (needs -p)" };
    public static readonly Option<string[]> Images = new("--image") { Description = "Image file (PNG, JPEG, BMP, GIF, TIFF, WebP...) sent before the prompt, or with the first chat message; repeatable. Needs a vision encoder (--mmproj)", Arity = ArgumentArity.ZeroOrMore };
    public static readonly Option<string?> ShowThinking = new("--show-thinking") { Description = "Reasoning display: full (grey), summary (one line) or none (default: full on a terminal, none when -p output is redirected)" };
    public static readonly Option<string?> JsonSchema = new("--json-schema") { Description = "Constrain the answer to JSON that follows this schema file (needs -p; the reasoning stays free)" };
    public static readonly Option<bool> Json = new("--json") { Description = "Print the reply's statistics as one JSON object on stderr instead of the text lines (needs -p; the answer still goes to stdout)" };
    public static readonly Option<bool> Verbose = new("--verbose", "-v") { Description = "Print the placement, upload and memory details while loading and after a -p reply" };

    public static readonly IReadOnlyList<string> ThinkingDisplays = ["full", "summary", "none"];

    static RunCommand()
    {
        ShowThinking.AcceptOnlyFromAmong([.. ThinkingDisplays]);
    }

    public static Command Create()
    {
        var cmd = new Command("run", "Generate from a prompt (-p), or chat interactively (/help lists the chat commands)")
        {
            CliOptions.Model, Prompt, System, Raw, Images, JsonSchema, Json, CliOptions.MaxTokens, ShowThinking, Verbose, CliOptions.Threads, CliOptions.Ctx,
        };
        CliOptions.With(cmd, CliOptions.Sampling);
        CliOptions.WithLoadOptions(cmd);
        cmd.Validators.Add(r =>
        {
            if (r.GetValue(Prompt) is null && r.GetValue(Raw))
            {
                r.AddError("--raw needs a prompt (-p)");
            }
            if (r.GetValue(Raw) && r.GetValue(Images) is { Length: > 0 })
            {
                r.AddError("--image needs the chat template (not --raw)");
            }
            if (r.GetValue(Prompt) is null && r.GetValue(JsonSchema) is not null)
            {
                r.AddError("--json-schema needs a prompt (-p)");
            }
            if (r.GetValue(Prompt) is null && r.GetValue(Json))
            {
                r.AddError("--json needs a prompt (-p)");
            }
        });
        cmd.SetAction(async (r, ct) =>
        {
            Grammar? grammar = null;
            if (r.GetValue(JsonSchema) is string schemaPath)
            {
                try
                {
                    grammar = Grammar.FromJsonSchema(File.ReadAllText(schemaPath));
                }
                catch (Exception e) when (e is JsonSchemaException or IOException or UnauthorizedAccessException)
                {
                    Console.Error.WriteLine($"--json-schema {schemaPath}: {e.Message}");
                    return 1;
                }
            }
            bool verbose = r.GetValue(Verbose);
            DebugOptions debug = CliOptions.ToDebugOptions(r);
            if (debug.Profile != ProfileMode.Off)
            {
                CpuProfiler.Enabled = true;
            }
            var images = new List<ImageData>();
            foreach (string path in r.GetValue(Images) ?? [])
            {
                try
                {
                    images.Add(ImageData.Load(path));
                }
                catch (InvalidDataException e)
                {
                    Console.Error.WriteLine($"--image: {e.Message}");
                    return 1;
                }
            }
            using Engine engine = verbose ? CommandSupport.LoadEngine(r) : CommandSupport.LoadEngineQuietly(r);
            if (images.Count > 0 && engine.Vision is null)
            {
                Console.Error.WriteLine("--image: the model has no vision encoder; pass its mmproj GGUF with --mmproj");
                return 1;
            }
            using Session session = engine.CreateSession();
            if (debug.Trace)
            {
                engine.Model.Trace = (name, h) =>
                {
                    Console.Error.WriteLine($"{name} sum = {h.Span.ToArray().Sum(x => (double)x):F6}");
                    foreach (int t in new[] { 0, 1, 2, h.NTokens - 2, h.NTokens - 1 }.Where(t => t >= 0 && t < h.NTokens).Distinct())
                    {
                        Span<float> row = h.Row(t);
                        Console.Error.WriteLine($"   [{t}] {row[0]:F4} {row[1]:F4} {row[2]:F4} ... {row[^3]:F4} {row[^2]:F4} {row[^1]:F4}");
                    }
                };
            }
            if (r.GetValue(Prompt) is string prompt)
            {
                return await OneShot(r, engine, session, prompt, images, grammar, ct);
            }
            int exit = await new Chat(r, engine, session, images).Run(ct);
            // The engine may now save parked conversations: Ctrl+C cuts that short, a second one ends the process.
            bool cut = false;
            Console.CancelKeyPress += (_, e) =>
            {
                e.Cancel = !cut;
                cut = true;
                engine.CutSaveShort();
            };
            return exit;
        });
        return cmd;
    }

    public static ThinkingDisplay ParseDisplay(string name) => name.Trim().ToLowerInvariant() switch
    {
        "full" or "show" or "on" => ThinkingDisplay.Full,
        "summary" => ThinkingDisplay.Summary,
        "none" or "hide" or "off" => ThinkingDisplay.None,
        _ => throw new ArgumentException($"Unexpected thinking display '{name}': expected full, summary or none."),
    };

    /// <summary>--show-thinking, else full on a terminal and none when stdout is redirected.</summary>
    public static ThinkingDisplay DefaultDisplay(string? option, bool outputRedirected) =>
        option is not null ? ParseDisplay(option) : outputRedirected ? ThinkingDisplay.None : ThinkingDisplay.Full;

    /// <summary>The flags every reply shares: the sampling fields over the model's preset, and the reasoning effort.</summary>
    private static ChatDefaults Defaults(ParseResult r, ReasoningEffort effort) =>
        new() { ReasoningEffort = effort, Sampling = CliOptions.ToSampling(r) };

    /// <summary>A chat turn of <paramref name="messages"/> with the reply's token limit and grammar.</summary>
    private static ChatTurn Turn(ParseResult r, IReadOnlyList<ChatMessage> messages, Grammar? grammar = null) =>
        new() { Messages = messages, Knobs = new GenerationKnobs { MaxTokens = r.GetValue(CliOptions.MaxTokens), Grammar = grammar } };

    /// <summary>Runs a reply through the chat pipeline (<see cref="ChatRunner"/>, as the server and the app do) and
    /// renders it as it comes; a cancelled reply ends where it is (<see cref="ChatReply.Cancelled"/>).
    /// <paramref name="onFirst"/> runs after the first generated token.</summary>
    private static Task<ChatReply> RunTurn(Session session, GenerationRequest req, ChatRenderer renderer, CancellationToken ct,
        Action? onFirst = null)
    {
        bool first = true;
        return ChatRunner.RunAsync(new SessionGenerator(session), req, d =>
        {
            renderer.Write(d);
            return ValueTask.CompletedTask;
        }, ct, keepOnCancel: true, onToken: reasoning =>
        {
            if (first)
            {
                first = false;
                onFirst?.Invoke();
            }
            if (reasoning)
            {
                renderer.ReasoningToken();
            }
        });
    }

    /// <summary>What <c>dllm run</c> and the chat print when a reply stopped because the conversation filled the
    /// context: a length stop, but not the token limit the user set.</summary>
    internal static string ContextFullLine(int context) => $"The reply stopped: the context is full ({context} tokens).";

    private static async Task<int> OneShot(ParseResult r, Engine engine, Session session, string prompt, List<ImageData> images, Grammar? grammar,
        CancellationToken ct)
    {
        bool raw = r.GetValue(Raw);
        ReasoningEffort effort = CliOptions.Effort(r);
        GenerationRequest? req = null;
        IReadOnlyList<int> tokens;
        if (raw)
        {
            tokens = engine.Tokenizer.Encode(prompt, parseSpecial: true, addBos: engine.Tokenizer.AddBos);
        }
        else
        {
            var messages = new List<ChatMessage>();
            if (r.GetValue(System) is string sys)
            {
                messages.Add(ChatMessage.System(sys));
            }
            messages.Add(images.Count > 0 ? ChatMessage.User([.. images.Select(i => (ChatPart)i), prompt]) : ChatMessage.User(prompt));
            // A prompt the turn rejects (too long for the context) ends the command with an "error:" line.
            req = ChatTurnBuilder.Build(Turn(r, messages, grammar), engine, Defaults(r, effort));
            tokens = req.PromptWithMedia;
        }
        if (CliOptions.ToDebugOptions(r).Profile == ProfileMode.Queue)
        {
            // The queue's window starts with the prompt, not with the load.
            CpuProfiler.Reset();
        }
        if (CliOptions.ToDebugOptions(r).ShowTop is int top and > 0)
        {
            float[] logits = session.Sync(tokens, out _, ct);
            double[] lp = LogitsParity.LogSoftmax(logits);
            foreach (int id in Enumerable.Range(0, lp.Length).OrderByDescending(i => lp[i]).Take(top))
            {
                Console.Error.WriteLine($"  {id,6} {logits[id],9:F4} logp {lp[id],8:F4} '{Encoding.UTF8.GetString(engine.Tokenizer.TokenBytes(id))}'");
            }
        }
        string? prefillProfile = null;
        void OnFirst()
        {
            if (CpuProfiler.Enabled)
            {
                // The first piece comes right after the prompt: report prefill and decode separately.
                prefillProfile = CpuProfiler.Report();
                CpuProfiler.Reset();
            }
        }
        bool interrupted = false, contextFull = false;
        GenerationStats stats;
        if (req is null)
        {
            // Plain text completion: everything the model writes, control tokens included.
            Console.Write(prompt);
            SamplingOptions sampling = CliOptions.ToSampling(r).Apply(engine.Architecture.DefaultSampling(thinking: false));
            var gen = new GenerationOptions { MaxTokens = r.GetValue(CliOptions.MaxTokens), RenderSpecial = true, Grammar = grammar };
            bool first = true;
            try
            {
                foreach (TokenPiece piece in session.Generate(tokens, sampling, gen, ct))
                {
                    if (first)
                    {
                        OnFirst();
                        first = false;
                    }
                    Console.Write(piece.Text);
                }
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                interrupted = true;
            }
            Console.WriteLine();
            stats = session.LastStats;
            contextFull = !interrupted && stats.FinishReason == FinishReason.Length && stats.PromptTokens + stats.GeneratedTokens >= engine.ContextSize;
        }
        else
        {
            var renderer = new ChatRenderer(Console.Out, Terminal.StdoutColour, DefaultDisplay(r.GetValue(ShowThinking), Console.IsOutputRedirected));
            renderer.BeginReply();
            ChatReply reply = await RunTurn(session, req, renderer, ct, OnFirst);
            interrupted = reply.Cancelled;
            renderer.EndReply(interrupted);
            stats = reply.Stats;
            contextFull = reply.ContextFull;
        }
        CommandSupport.PrintStats(stats, r.GetValue(Json));
        if (contextFull)
        {
            Console.Error.WriteLine(ContextFullLine(engine.ContextSize) + " A larger --context gives the reply more room.");
        }
        if (r.GetValue(Verbose))
        {
            if (engine.ExpertStats is { } total)
            {
                Console.Error.WriteLine($"expert cache total: {total}, {total.Syncs} route syncs");
            }
            CommandSupport.PrintMemory(engine);
        }
        if (CpuProfiler.Enabled)
        {
            if (prefillProfile is not null)
            {
                Console.Error.WriteLine("profile, prompt and first token:");
                Console.Error.WriteLine(prefillProfile);
                Console.Error.WriteLine("profile, decode:");
            }
            Console.Error.WriteLine(CpuProfiler.Report());
        }
        return interrupted ? 130 : 0;
    }

    /// <summary>The interactive chat: reads messages and commands, streams each reply, keeps the history.
    /// Ctrl+C stops a reply; at the prompt it asks for a second Ctrl+C (or /quit) to exit.</summary>
    private sealed class Chat
    {
        private readonly ParseResult _r;
        private readonly Engine _engine;
        private readonly Session _session;
        private readonly ChatRenderer _renderer;
        private readonly InputReader _input;
        private readonly List<ChatMessage> _history = [];
        private readonly List<ImageData> _pending = [];
        private readonly Lock _gate = new();
        private ReasoningEffort _effort;
        private ReasoningEffort _lastThinkingEffort = ReasoningEffort.Default;
        private CancellationTokenSource? _turn;
        private bool _ctrlCArmed, _ctrlCDuringRead, _quit, _exiting;

        public Chat(ParseResult r, Engine engine, Session session, List<ImageData> images)
        {
            _r = r;
            _engine = engine;
            _session = session;
            _effort = CliOptions.Effort(r);
            if (_effort.Thinks())
            {
                _lastThinkingEffort = _effort;
            }
            bool colour = Terminal.StdoutColour;
            _renderer = new ChatRenderer(Console.Out, colour, r.GetValue(ShowThinking) is string s ? ParseDisplay(s) : ThinkingDisplay.Full);
            _input = new InputReader(Console.In, Console.Out, colour, echo: Console.IsInputRedirected);
            if (r.GetValue(System) is string sys)
            {
                _history.Add(ChatMessage.System(sys));
            }
            _pending.AddRange(images);
        }

        public async Task<int> Run(CancellationToken ct)
        {
            _renderer.Note("Type a message, or /help for commands. \"\"\" starts a multi-line block; Ctrl+C stops a reply.");
            Console.CancelKeyPress += OnCancelKey;
            try
            {
                while (!ct.IsCancellationRequested && !_quit)
                {
                    Console.WriteLine();
                    string? line = _input.Read();
                    if (line is null)
                    {
                        lock (_gate)
                        {
                            if (_ctrlCDuringRead && !_quit)
                            {
                                // Ctrl+C at the prompt ends the read; the handler printed the hint.
                                _ctrlCDuringRead = false;
                                continue;
                            }
                        }
                        Console.WriteLine();
                        break;
                    }
                    lock (_gate)
                    {
                        _ctrlCArmed = false;
                        _ctrlCDuringRead = false;
                    }
                    string trimmed = line.Trim();
                    if (trimmed.Length == 0)
                    {
                        continue;
                    }
                    if (trimmed.StartsWith('/') && !trimmed.StartsWith("//", StringComparison.Ordinal))
                    {
                        if (!Command(trimmed))
                        {
                            break;
                        }
                        continue;
                    }
                    await Reply(trimmed.StartsWith("//", StringComparison.Ordinal) ? line.TrimStart()[1..] : line, ct);
                }
            }
            finally
            {
                lock (_gate)
                {
                    _exiting = true;
                }
                Console.CancelKeyPress -= OnCancelKey;
                Console.Write(_renderer.Colour ? Terminal.Reset : "");
            }
            return 0;
        }

        private void OnCancelKey(object? sender, ConsoleCancelEventArgs e)
        {
            e.Cancel = true;
            lock (_gate)
            {
                if (_turn is { } turn)
                {
                    turn.Cancel();
                    return;
                }
                _ctrlCDuringRead = true;
                if (_ctrlCArmed)
                {
                    _quit = true;
                    // The read normally returns at Ctrl+C; if it does not, leave anyway.
                    _ = Task.Delay(1000).ContinueWith(_ =>
                    {
                        lock (_gate)
                        {
                            if (!_exiting)
                            {
                                Environment.Exit(130);
                            }
                        }
                    }, TaskScheduler.Default);
                    return;
                }
                _ctrlCArmed = true;
            }
            Console.WriteLine();
            _renderer.Note("(Ctrl+C again or /quit to exit)");
        }

        private async Task Reply(string message, CancellationToken ct)
        {
            _history.Add(_pending.Count > 0 ? ChatMessage.User([.. _pending.Select(i => (ChatPart)i), message]) : ChatMessage.User(message));
            _pending.Clear();
            using var turn = CancellationTokenSource.CreateLinkedTokenSource(ct);
            lock (_gate)
            {
                _turn = turn;
            }
            _renderer.BeginReply();
            ChatReply reply;
            try
            {
                GenerationRequest req = ChatTurnBuilder.Build(Turn(_r, _history), _engine, Defaults(_r, _effort));
                reply = await RunTurn(_session, req, _renderer, turn.Token);
            }
            catch (Exception e) when (e is ChatTurnException or ContextOverflowException)
            {
                _renderer.EndReply();
                _renderer.Error($"{e.Message}. /clear starts a new conversation.");
                _history.RemoveAt(_history.Count - 1);
                return;
            }
            finally
            {
                lock (_gate)
                {
                    _turn = null;
                }
            }
            _renderer.EndReply(reply.Cancelled);
            if (reply.Cancelled && !reply.HasAnswer)
            {
                // Nothing of the answer yet: as if the message was not sent.
                _history.RemoveAt(_history.Count - 1);
            }
            else
            {
                _history.Add(reply.ToMessage());
            }
            _renderer.WriteStats(reply.Stats, reply.ContextFull);
            if (reply.ContextFull)
            {
                _renderer.Error(ContextFullLine(reply.ContextSize) + " /clear starts a new conversation.");
            }
        }

        /// <summary>Runs a chat command; false to quit.</summary>
        private bool Command(string line)
        {
            int space = line.IndexOf(' ');
            string name = (space < 0 ? line : line[..space]).ToLowerInvariant();
            string arg = space < 0 ? "" : line[(space + 1)..].Trim();
            switch (name)
            {
                case "/quit" or "/exit" or "/q":
                    return false;
                case "/help" or "/?":
                    Help();
                    break;
                case "/clear":
                    _history.RemoveAll(m => m.Role != "system");
                    _session.Clear();
                    _renderer.Note("(conversation cleared)");
                    break;
                case "/stats":
                    Stats();
                    break;
                case "/image":
                    AttachImage(arg);
                    break;
                case "/system":
                    _history.RemoveAll(m => m.Role == "system");
                    if (arg.Length > 0)
                    {
                        _history.Insert(0, ChatMessage.System(arg));
                        _renderer.Note("(system prompt set)");
                    }
                    else
                    {
                        _renderer.Note("(system prompt cleared)");
                    }
                    break;
                case "/think":
                    SetEffort(arg.Length > 0 ? arg : _effort.Thinks() ? "off" : "on");
                    break;
                case "/reasoning":
                    if (arg.Length == 0)
                    {
                        _renderer.Note($"reasoning: {EffortName(_effort)}, shown: {_renderer.Thinking.ToString().ToLowerInvariant()}");
                    }
                    else
                    {
                        SetEffort(arg);
                    }
                    break;
                case "/show-thinking":
                    try
                    {
                        _renderer.Thinking = arg.Length > 0 ? ParseDisplay(arg)
                            : _renderer.Thinking == ThinkingDisplay.Full ? ThinkingDisplay.Summary : ThinkingDisplay.Full;
                        _renderer.Note($"(thinking shown: {_renderer.Thinking.ToString().ToLowerInvariant()})");
                    }
                    catch (ArgumentException e)
                    {
                        _renderer.Error(e.Message);
                    }
                    break;
                default:
                    _renderer.Error($"Unknown command {name}; /help lists the commands (start a message with // to send a leading /).");
                    break;
            }
            return true;
        }

        /// <summary>/image PATH: attaches an image to the next message; without a path, lists the attached ones.</summary>
        private void AttachImage(string arg)
        {
            if (arg.Length == 0)
            {
                _renderer.Note(_pending.Count == 0 ? "(no image attached; /image PATH attaches one to the next message)"
                    : $"({_pending.Count} image(s) attached to the next message: {string.Join(", ", _pending.Select(i => $"{i.Width}x{i.Height}"))})");
                return;
            }
            if (_engine.Vision is null)
            {
                _renderer.Error("The model has no vision encoder; load its mmproj GGUF with --mmproj.");
                return;
            }
            string path = arg.Length > 1 && arg[0] == '"' && arg[^1] == '"' ? arg[1..^1] : arg;
            try
            {
                ImageData image = ImageData.Load(path);
                _pending.Add(image);
                _renderer.Note($"(image attached: {Path.GetFileName(path)}, {image.Width}x{image.Height}; sent with the next message)");
            }
            catch (InvalidDataException e)
            {
                _renderer.Error(e.Message);
            }
        }

        private void SetEffort(string arg)
        {
            string word = arg.Trim().ToLowerInvariant();
            if (word is "on" or "default")
            {
                _effort = word == "on" ? _lastThinkingEffort : ReasoningEffort.Default;
            }
            else if (ReasoningEfforts.TryParse(arg, out ReasoningEffort effort))
            {
                _effort = effort;
            }
            else
            {
                _renderer.Error($"Unexpected reasoning '{arg}': expected on, off, low, medium, high, xhigh or default.");
                return;
            }
            if (_effort.Thinks())
            {
                _lastThinkingEffort = _effort;
            }
            string levels = !_engine.Template.Thinks ? "; this model does not think"
                : _engine.Template.Efforts.Count > 0 || _effort is ReasoningEffort.Off or ReasoningEffort.Default ? ""
                : "; this model only thinks or not";
            _renderer.Note($"(reasoning: {EffortName(_effort)}{levels})");
        }

        private static string EffortName(ReasoningEffort effort) => effort.Name() ?? "on (the model's default)";

        private void Help()
        {
            _renderer.Note(""""
                Commands:
                  /help                     this list
                  /clear                    forget the conversation (keeps the system prompt)
                  /system [TEXT]            set the system prompt (empty: clear it)
                  /image [PATH]             attach an image to the next message (no argument: list attached)
                  /think [on|off]           thinking on or off (no argument: toggle)
                  /reasoning [LEVEL]        off, low, medium, high, xhigh or default (no argument: show)
                  /show-thinking [MODE]     reasoning display: full, summary or none (no argument: toggle full/summary)
                  /stats                    last reply's statistics, KV cache and memory
                  /quit                     exit (or Ctrl+C twice at the prompt, or end of input)
                Input: end a line with \ to continue it; """ on its own line starts and ends a block.
                Ctrl+C stops a reply. Start a message with // to send a leading /.
                """");
        }

        private void Stats()
        {
            CommandSupport.PrintStats(_session.LastStats);
            Console.Error.WriteLine($"KV: {_session.Kv.Length}/{_session.Kv.Capacity} tokens, {Format.Bytes(_session.Kv.Bytes)}");
            if (_engine.ExpertStats is { } cache)
            {
                Console.Error.WriteLine($"expert cache total: {cache}, {cache.Syncs} route syncs");
            }
            CommandSupport.PrintMemory(_engine);
        }
    }
}
