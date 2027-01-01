using System.CommandLine;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Server;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm serve</c>: the OpenAI-compatible HTTP server.</summary>
internal static class ServeCommand
{
    public static Command Create()
    {
        var host = new Option<string>("--host")
        {
            Description = "Address to bind: 127.0.0.1 (this PC only), :: (every interface, IPv4 and IPv6; set --api-key) or one address",
            DefaultValueFactory = _ => "127.0.0.1",
        };
        var port = new Option<int>("--port") { Description = "Port (0: any free port)", DefaultValueFactory = _ => DirectLlmServerOptions.DefaultPort };
        var alias = new Option<string?>("--alias") { Description = "Model id reported by the API (default: file name)" };
        var apiKey = new Option<string?>("--api-key") { Description = "Require this bearer token on every endpoint except /health (default: DLLM_API_KEY)" };
        var allowedHost = new Option<string[]>("--allowed-host")
        {
            Description = "Also accept this Host header (repeatable; '*' disables the check). Loopback binds accept only localhost, 127.0.0.1 and [::1] by default",
            AllowMultipleArgumentsPerToken = false,
        };
        var maxQueue = new Option<int>("--max-queue") { Description = "Requests that may wait before 503", DefaultValueFactory = _ => 16 };
        var cors = new Option<bool>("--cors") { Description = "Allow cross-origin requests from any origin" };
        var imageFiles = new Option<bool?>("--image-files")
        {
            Description = "Let image parts name files on this machine (absolute paths, file:// URLs; default: only on a loopback bind)",
        };
        var imageUrls = new Option<bool>("--image-urls") { Description = "Fetch http(s) image URLs of image parts" };
        var onDemand = new Option<bool>("--load-on-demand")
        {
            Description = "Listen at once and load the model on the first request that needs it (/health and /v1/models never load it)",
        };
        var dumpRequests = new Option<string?>("--dump-requests")
        {
            Description = "Debugging: write each request body (headers without keys) to this folder, and a line per request to requests.log in it",
        };
        var cmd = new Command("serve", "OpenAI-compatible HTTP server; the sampling and thinking flags are defaults each request can override")
        {
            CliOptions.Model, host, port, alias, apiKey, allowedHost, maxQueue, cors, imageFiles, imageUrls, onDemand, dumpRequests, CliOptions.Threads,
            CliOptions.ServeCtx,
        };
        CliOptions.With(cmd, CliOptions.Sampling);
        CliOptions.WithLoadOptions(cmd);
        cmd.SetAction(async (r, cancelled) =>
        {
            EngineHost? saving = null;
            using StopSignals signals = new StopSignals(cancelled, () => saving?.CutSaveShort()).Listen(); // disposed after the engine
            CancellationToken ct = signals.Stop;
            DirectLlmServerOptions options = ToServerOptions(r) with
            {
                Host = r.GetValue(host)!,
                Port = r.GetValue(port),
                ModelAlias = r.GetValue(alias),
                ApiKey = r.GetValue(apiKey) ?? Environment.GetEnvironmentVariable("DLLM_API_KEY"),
                AllowedHosts = r.GetValue(allowedHost) ?? [],
                MaxQueue = r.GetValue(maxQueue),
                Cors = r.GetValue(cors),
                ImageFiles = r.GetValue(imageFiles),
                ImageUrls = r.GetValue(imageUrls),
                RequestDumpFolder = r.GetValue(dumpRequests),
            };
            // The app's engine host: it loads the model (now, or with --load-on-demand on the first request that needs
            // it), owns it, and runs the requests on its queue.
            await using var engines = new EngineHost(new EngineHostOptions
            {
                Engine = CliOptions.ToEngineOptions(r),
                MaxQueue = options.MaxQueue,
                Log = line => Console.Error.WriteLine(line.StartsWith(DiskPrefixStore.SavingPrefix, StringComparison.Ordinal)
                    ? line + " (Ctrl+C cuts it short)" : line),
            });
            saving = engines;
            string model = r.GetValue(CliOptions.Model)!;
            await engines.UseAsync(model);
            if (!r.GetValue(onDemand))
            {
                // A failed load ends the command with an "error:" line (CommandSupport.Run).
                await engines.LoadAsync(ct);
                CommandSupport.PrintMemory(engines.Current!.Engine);
                Console.Error.WriteLine(engines.Context?.Line());
            }
            else
            {
                // The server listens at once; the plan says, meanwhile, what the context will be.
                _ = Task.Run(async () =>
                {
                    try
                    {
                        await engines.PlanAsync(engines.ModelPath ?? model, ct);
                        if (engines.Context is { } planned)
                        {
                            Console.Error.WriteLine(planned.Line());
                        }
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        Console.Error.WriteLine($"Context: not known until the model loads (planning failed: {e.Message})");
                    }
                }, CancellationToken.None);
            }
            await using var server = new DirectLlmServer(engines, engines.Queue, options);
            await server.RunAsync(ct);
            return 0;
        });
        return cmd;
    }

    /// <summary>The request defaults of the flags: the reasoning effort and the sampling fields given. A request's
    /// thinking mode still picks the model's preset for every field neither the flags nor the request set.</summary>
    internal static DirectLlmServerOptions ToServerOptions(ParseResult r) => new()
    {
        ReasoningEffort = CliOptions.Effort(r),
        Sampling = CliOptions.ToSampling(r),
    };
}
