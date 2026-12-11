using System.CommandLine;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Server;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm serve</c>: the OpenAI-compatible HTTP server.</summary>
internal static class ServeCommand
{
    public static Command Create()
    {
        var host = new Option<string>("--host") { Description = "Address to bind", DefaultValueFactory = _ => "127.0.0.1" };
        var port = new Option<int>("--port") { Description = "Port", DefaultValueFactory = _ => 8080 };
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
        var cmd = new Command("serve", "OpenAI-compatible HTTP server; the sampling and thinking flags are defaults each request can override")
        {
            CliOptions.Model, host, port, alias, apiKey, allowedHost, maxQueue, cors, imageFiles, imageUrls, onDemand, CliOptions.Threads, CliOptions.Ctx,
        };
        CliOptions.With(cmd, CliOptions.Sampling);
        CliOptions.WithLoadOptions(cmd);
        cmd.SetAction(async (r, ct) =>
        {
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
            };
            if (r.GetValue(onDemand))
            {
                string path = r.GetValue(CliOptions.Model)!;
                using var source = new LazyEngineSource(Gguf.GgufFile.ModelName(path), _ => CommandSupport.LoadEngine(r));
                await using (var lazy = new DirectLlmServer(source, options))
                {
                    await lazy.RunAsync(ct);
                }
                return 0;
            }
            using Engine engine = CommandSupport.LoadEngine(r);
            await using var server = new DirectLlmServer(engine, options);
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
