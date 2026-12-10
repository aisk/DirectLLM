using System.CommandLine;
using System.Globalization;
using DirectLLM.Cli.Chat;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm pull</c> and <c>dllm recommend</c>: the downloader and the recommender of DirectLLM.Models.</summary>
internal static class ModelCommands
{
    public static readonly Option<string?> Dir = new("--dir")
    {
        Description = $"Models folder (default: {ModelLibrary.DefaultRoot}); files go to <dir>\\<owner>\\<repo>",
    };

    public static Command Pull()
    {
        var model = new Argument<string>("model")
        {
            Description = "A catalog id (dllm recommend lists them), owner/repo[:QUANT], or a Hugging Face URL of a repository or file",
        };
        var quant = new Option<string?>("--quant") { Description = $"Quantization to pick from a repository (default: its only GGUF, else {RepoFiles.DefaultQuant})" };
        var endpoint = new Option<string?>("--endpoint") { Description = $"Hugging Face endpoint or mirror (default: {HuggingFaceClient.EndpointVariable}, else {HuggingFaceClient.DefaultEndpoint})" };
        var token = new Option<string?>("--token") { Description = $"Access token for gated repositories (default: {HuggingFaceClient.TokenVariable})" };
        var cmd = new Command("pull", "Download a model from Hugging Face: resumable, verified against its SHA-256")
            { model, quant, Dir, endpoint, token };
        cmd.SetAction(async (r, ct) =>
        {
            try
            {
                return await PullAsync(r.GetValue(model)!, r.GetValue(quant), r.GetValue(Dir), r.GetValue(endpoint),
                    r.GetValue(token) ?? Environment.GetEnvironmentVariable(HuggingFaceClient.TokenVariable), ct);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                Console.Error.WriteLine("Paused: run the same command again to resume.");
                return 130;
            }
            catch (Exception e) when (e is DownloadException or HuggingFaceException or HttpRequestException
                                          or InvalidDataException or ArgumentException)
            {
                Console.Error.WriteLine($"error: {e.Message}");
                return 1;
            }
        });
        return cmd;
    }

    private static async Task<int> PullAsync(string text, string? quant, string? dir, string? endpoint, string? token,
        CancellationToken ct)
    {
        var library = new ModelLibrary(dir);
        Catalog catalog = Catalog.Load(log: Console.Error.WriteLine);
        ModelReference reference = ModelReference.Parse(text)
            ?? throw new ArgumentException($"'{text}' is not a catalog id, owner/repo[:QUANT] or a Hugging Face URL");
        using var client = new HuggingFaceClient(endpoint, token);
        DownloadRequest request;
        string what;
        if (reference.CatalogId is { } id)
        {
            CatalogEntry entry = catalog.Find(id)
                ?? throw new ArgumentException($"'{id}' is not in the catalog (dllm recommend lists it); a repository is owner/repo");
            request = entry.Request(library);
            what = $"{entry.Name} {entry.Quant}";
        }
        else if (reference is { Repo: { } repo, File: null, Revision: null } &&
                 catalog.Find(repo, quant ?? reference.Quant) is { } listed)
        {
            request = listed.Request(library);
            what = $"{listed.Name} {listed.Quant} (catalog: {listed.Id})";
        }
        else
        {
            Console.Error.WriteLine($"Reading {reference.Repo} from {client.Endpoint.Host}…");
            using RemoteModel remote = await RemoteModel.ResolveAsync(client, reference.Repo!, reference.Revision,
                quant ?? reference.Quant, reference.File, ct);
            if (remote.Unsupported is { } why)
            {
                throw new DownloadException($"{remote.Choice.Name}: {why}");
            }
            request = remote.Request(library);
            what = $"{remote.Choice.Name} ({remote.Architecture}, commit {remote.Commit[..10]}); not from the DirectLLM " +
                   "catalog: verified against the hash the endpoint reports";
        }
        if (Downloader.IsDownloaded(request))
        {
            Console.Error.WriteLine($"Already downloaded: {what}");
            Console.WriteLine(request.LocalPaths[0]);
            return 0;
        }
        long remaining = Downloader.RemainingBytes(request);
        Console.Error.WriteLine($"Downloading {what}: {Format.Bytes(request.TotalBytes)}" +
                                (request.Files.Count > 1 ? $" in {request.Files.Count} files" : "") +
                                (remaining < request.TotalBytes ? $", resuming with {Format.Bytes(remaining)} to go" : "") +
                                $" to {request.Directory}");
        var status = new StatusLine(Console.Error, Terminal.StderrColour);
        var progress = new ProgressLine(status, Console.IsErrorRedirected);
        var downloader = new Downloader(client, new DownloaderOptions { Log = status.Line });
        try
        {
            IReadOnlyList<string> paths = await downloader.DownloadAsync(request, progress, ct);
            status.Clear();
            Console.Error.WriteLine($"Verified {request.Files.Count} file(s), {Format.Bytes(request.TotalBytes)}");
            Console.WriteLine(paths[0]);
            return 0;
        }
        finally
        {
            status.Clear();
        }
    }

    /// <summary>The progress of <c>dllm pull</c>: one status line on a terminal, a line per 10% otherwise.</summary>
    private sealed class ProgressLine(StatusLine status, bool redirected) : IProgress<DownloadProgress>
    {
        private int _lastDecile = -1;

        public void Report(DownloadProgress p)
        {
            string file = p.FileCount > 1 ? $" [{p.FileIndex + 1}/{p.FileCount}]" : "";
            string text = p.Phase == DownloadPhase.Verifying
                ? $"Verifying{file} {p.File}: {Percent(p.FileBytesDone, p.FileBytes)}"
                : $"{Percent(p.BytesDone, p.BytesTotal)}  {Format.Bytes(p.BytesDone)} / {Format.Bytes(p.BytesTotal)}{file}" +
                  (p.BytesPerSecond > 0 ? $"  {Format.Bytes(p.BytesPerSecond)}/s" : "") +
                  (p.Remaining is { } left ? $"  {Format.Duration(left)} left" : "");
            if (!redirected)
            {
                status.Show(text);
                return;
            }
            int decile = p.BytesTotal > 0 ? (int)(p.BytesDone * 10 / p.BytesTotal) : 0;
            if (p.Phase == DownloadPhase.Downloading && decile != _lastDecile)
            {
                _lastDecile = decile;
                Console.Error.WriteLine(text);
            }
        }

        private static string Percent(long done, long total) =>
            string.Create(CultureInfo.InvariantCulture, $"{(total > 0 ? 100.0 * done / total : 0),5:F1}%");
    }

    public static Command Recommend()
    {
        var all = new Option<bool>("--all") { Description = "List every catalog entry, including those too slow here" };
        var cmd = new Command("recommend", "Recommend models for this PC from the catalog, with estimated speeds") { Dir, all, CliOptions.Threads };
        cmd.SetAction(r =>
        {
            var library = new ModelLibrary(r.GetValue(Dir));
            Catalog catalog = Catalog.Load(log: Console.Error.WriteLine);
            MachineSurvey survey = MachineSurvey.Probe(library.Root, r.GetValue(CliOptions.Threads));
            Recommendation rec = Recommender.Recommend(catalog.Entries, survey,
                e => Downloader.IsDownloaded(e.Request(library)));
            foreach (string line in Describe(survey, rec, r.GetValue(all)))
            {
                Console.WriteLine(line);
            }
            return 0;
        });
        return cmd;
    }

    /// <summary>The output of <c>dllm recommend</c>: the survey, the two picks with a reason line, the table.</summary>
    internal static IEnumerable<string> Describe(MachineSurvey survey, Recommendation rec, bool all)
    {
        HardwareInfo hw = survey.Hardware;
        static string G(double b) => string.Create(CultureInfo.InvariantCulture, $"{b / (1L << 30):F1} GB");
        string gpu = hw.GpuAvailable ? $"{hw.Adapter}, {G(hw.DedicatedVram)} VRAM" : "no GPU";
        yield return $"This PC: {gpu} | {G(hw.RamTotal)} RAM | {survey.Folder}: {G(survey.FreeDisk)} free";
        yield return survey.Calibrated
            ? "Cost model: calibrated on this PC."
            : "Cost model: not calibrated, so every speed below is a rough estimate. Run `dllm calibrate` (a few seconds) for better ones.";
        yield return "";
        string est = rec.Rough ? "rough est." : "est.";
        IEnumerable<(string Title, Estimate? Pick)> picks = rec.Same
            ? [("Recommended", rec.MostCapable)]
            : [("Most capable", rec.MostCapable), ("Best experience", rec.BestExperience)];
        foreach ((string title, Estimate? pick) in picks)
        {
            if (pick is null)
            {
                continue;
            }
            CatalogEntry e = pick.Entry;
            yield return $"{title + ":",-17}{e.Name} {e.Quant}  ({e.Id}){(pick.Downloaded ? "  downloaded" : "")}";
            yield return $"{"",-17}{G(e.Size)} download, {est} {Recommender.Speed(pick.TokensPerSecond)} tok/s; {pick.FitText}";
        }
        foreach (string note in rec.Notes)
        {
            yield return note;
        }
        yield return $"Speeds are {(rec.Rough ? "rough " : "")}estimates of decode at a short context on this PC, not measurements.";
        yield return "";
        IEnumerable<Estimate> rows = all ? rec.All : rec.All.Where(e => e.Error is null && e.Counted >= Recommender.FloorTokensPerSecond);
        var table = rows.ToList();
        int hidden = rec.All.Count - table.Count;
        yield return $"{"Id",-26} {"Model",-18} {"Quant",-7} {"Size",8} {"Est. tok/s",10}  {"Fit",-17} Status";
        foreach (Estimate e in table)
        {
            string status = e.Error is not null ? $"cannot plan: {e.Error}"
                : e.Downloaded ? "downloaded"
                : !e.FitsDisk ? "not enough disk space"
                : e.Counted < Recommender.FloorTokensPerSecond ? "too slow here"
                : "";
            yield return $"{e.Entry.Id,-26} {e.Entry.Name,-18} {e.Entry.Quant,-7} {G(e.Entry.Size),8} " +
                         $"{(e.Error is null ? Recommender.Speed(e.TokensPerSecond) : "-"),10}  {e.FitLabel,-17} {status}".TrimEnd();
        }
        if (hidden > 0)
        {
            yield return $"({hidden} more below {Recommender.FloorTokensPerSecond:F0} tok/s here: dllm recommend --all)";
        }
        yield return "Download one with: dllm pull <id>";
    }
}
