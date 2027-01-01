using System.CommandLine;
using System.Globalization;
using DirectLLM.Cli.Chat;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm pull</c>, <c>list</c>, <c>folders</c> and <c>recommend</c>: the downloader, the model folders
/// (<see cref="ModelLocations"/>) and the recommender of DirectLLM.Models.</summary>
internal static class ModelCommands
{
    public static Command Pull()
    {
        var model = new Argument<string>("model")
        {
            Description = "A catalog id (dllm recommend lists them), owner/repo[:QUANT], or a Hugging Face URL of a repository or file",
        };
        var quant = new Option<string?>("--quant") { Description = $"Quantization to pick from a repository (default: its only GGUF, else {RepoFiles.DefaultQuant})" };
        var endpoint = new Option<string?>("--endpoint") { Description = $"Hugging Face endpoint or mirror (default: {HuggingFaceClient.EndpointVariable}, else {HuggingFaceClient.DefaultEndpoint})" };
        var token = new Option<string?>("--token") { Description = $"Access token for gated repositories (default: {HuggingFaceClient.TokenVariable})" };
        var noMmproj = new Option<bool>("--no-mmproj") { Description = "Leave out the vision encoder (mmproj) a catalog model comes with" };
        var cmd = new Command("pull", "Download a model from Hugging Face: resumable, verified against its SHA-256")
            { model, quant, endpoint, token, noMmproj };
        cmd.SetAction(async (r, ct) =>
        {
            try
            {
                return await PullAsync(r.GetValue(model)!, r.GetValue(quant), CliOptions.Locations(r).Library, r.GetValue(endpoint),
                    r.GetValue(token),
                    !r.GetValue(noMmproj), ct);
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

    private static async Task<int> PullAsync(string text, string? quant, ModelLibrary library, string? endpoint, string? token,
        bool withMmproj, CancellationToken ct)
    {
        Catalog catalog = Catalog.Load(log: Console.Error.WriteLine);
        ModelReference reference = ModelReference.Parse(text)
            ?? throw new ArgumentException($"'{text}' is not a catalog id, owner/repo[:QUANT] or a Hugging Face URL");
        using HuggingFaceClient client = HuggingFaceClient.FromEnvironment(endpoint, token);
        DownloadRequest request;
        string what;
        if (reference.CatalogId is { } id)
        {
            CatalogEntry entry = catalog.Find(id)
                ?? throw new ArgumentException($"'{id}' is not in the catalog (dllm recommend lists it); a repository is owner/repo");
            request = entry.Request(library, withMmproj);
            what = $"{entry.Name} {entry.Quant}{VisionNote(entry, withMmproj)}";
        }
        else if (reference is { Repo: { } repo, File: null, Revision: null } &&
                 catalog.Find(repo, quant ?? reference.Quant) is { } listed)
        {
            request = listed.Request(library, withMmproj);
            what = $"{listed.Name} {listed.Quant} (catalog: {listed.Id}){VisionNote(listed, withMmproj)}";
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

    /// <summary>What a catalog download says about the entry's vision encoder.</summary>
    private static string VisionNote(CatalogEntry e, bool withMmproj) => e.Mmproj is null ? ""
        : withMmproj ? $" with its vision encoder ({e.Mmproj.Path})"
        : " without its vision encoder (--no-mmproj)";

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
        var cmd = new Command("recommend", "Recommend models for this PC from the catalog, with estimated speeds")
            { all, CliOptions.Threads, CliOptions.KvFirst, CliOptions.KvType };
        cmd.SetAction(r =>
        {
            ModelLocations locations = CliOptions.Locations(r);
            Catalog catalog = Catalog.Load(log: Console.Error.WriteLine);
            MachineSurvey survey = MachineSurvey.Probe(locations.Root, r.GetValue(CliOptions.Threads));
            IReadOnlyList<LocalModel> local = locations.Scan(catalog);
            IReadOnlyDictionary<string, string> installed = locations.Installed(catalog, local);
            Recommendation rec = Recommender.Recommend(catalog.Entries, survey, e => installed.ContainsKey(e.Id),
                untracked: local.Where(m => m.Entry is null && LocalModels.Supported(m)).ToArray(),
                kvFirst: r.GetValue(CliOptions.KvFirst) != "off", kvType: LoadSettings.ParseKvType(r.GetValue(CliOptions.KvType)));
            foreach (string line in Describe(survey, rec, r.GetValue(all), installed))
            {
                Console.WriteLine(line);
            }
            return 0;
        });
        return cmd;
    }

    /// <summary><c>dllm list</c>: the model folders and every model in them, with the catalog entry it is.</summary>
    public static Command List()
    {
        var cmd = new Command("list", "List the models in the download folder and the other model folders");
        cmd.SetAction(r =>
        {
            ModelLocations locations = CliOptions.Locations(r);
            foreach (string line in DescribeFolders(locations))
            {
                Console.WriteLine(line);
            }
            Console.WriteLine();
            IReadOnlyList<LocalModel> local = locations.Scan(Catalog.Load(log: Console.Error.WriteLine));
            if (local.Count == 0)
            {
                Console.WriteLine("No models yet: dllm recommend suggests some, dllm pull <id> downloads one.");
                return 0;
            }
            Console.WriteLine($"{"Model",-45} {"Size",9}  {"Catalog id / architecture",-32} Path");
            foreach (LocalModel m in local)
            {
                string what = m.Entry?.Id ?? m.Arch ?? "?";
                string note = m.Entry is null && !LocalModels.Supported(m) ? " (not supported by this build)" : "";
                Console.WriteLine($"{m.Name,-45} {Format.Bytes(m.Size),9}  {what,-32} {m.Path}{note}");
            }
            return 0;
        });
        return cmd;
    }

    /// <summary><c>dllm folders</c>: shows the model folders, and edits the shared file (<see cref="ModelFoldersFile"/>)
    /// the app's Settings edit too.</summary>
    public static Command Folders()
    {
        var folder = new Argument<string>("folder") { Description = "A folder" };
        var add = new Command("add", "Add a folder with models you already have (searched three levels deep)") { folder };
        add.SetAction(r => Edit(f => f.WithFolder(Path.GetFullPath(r.GetValue(folder)!))));
        var remove = new Command("remove", "Remove a folder from the list (its files stay)") { folder };
        remove.SetAction(r => Edit(f => f.WithoutFolder(Path.GetFullPath(r.GetValue(folder)!))));
        var target = new Argument<string>("folder") { Description = "The new download folder, or 'default'" };
        var download = new Command("download", "Set the download folder (models already downloaded stay where they are)") { target };
        download.SetAction(r => Edit(f => f with
        {
            DownloadFolder = string.Equals(r.GetValue(target), "default", StringComparison.OrdinalIgnoreCase)
                ? null : Path.GetFullPath(r.GetValue(target)!),
        }));
        var cmd = new Command("folders", $"Show the model folders; add, remove and download edit {ModelLocations.DefaultConfigFile}, which the app shares")
            { add, remove, download };
        cmd.SetAction(r =>
        {
            foreach (string line in DescribeFolders(CliOptions.Locations(r)))
            {
                Console.WriteLine(line);
            }
            return 0;
        });
        return cmd;

        static int Edit(Func<ModelFoldersFile, ModelFoldersFile> change)
        {
            string path = ModelLocations.DefaultConfigFile;
            change(ModelFoldersFile.Read(path) ?? new ModelFoldersFile()).Write(path);
            foreach (string line in DescribeFolders(ModelLocations.Load()))
            {
                Console.WriteLine(line);
            }
            return 0;
        }
    }

    /// <summary>The download folder and the other folders, one per line.</summary>
    internal static IEnumerable<string> DescribeFolders(ModelLocations locations)
    {
        yield return $"Download folder: {locations.Root}";
        if (locations.Folders.Count == 0)
        {
            yield return "Other folders:   none (dllm folders add <folder>, or " + ModelLocations.PathVariable + ")";
        }
        for (int i = 0; i < locations.Folders.Count; i++)
        {
            string f = locations.Folders[i];
            yield return $"{(i == 0 ? "Other folders:" : ""),-17}{f}{(Directory.Exists(f) ? "" : " (missing)")}";
        }
    }

    /// <summary>The output of <c>dllm recommend</c>: the survey, the two picks with a reason line, the table, and the
    /// models on this PC outside the catalog. <paramref name="installed"/> maps an installed entry's id to its file.</summary>
    internal static IEnumerable<string> Describe(MachineSurvey survey, Recommendation rec, bool all,
        IReadOnlyDictionary<string, string>? installed = null)
    {
        HardwareInfo hw = survey.Hardware;
        string gpu = hw.GpuAvailable ? $"{hw.Adapter}, {Format.GiB(hw.DedicatedVram)} VRAM" : "no GPU";
        yield return $"This PC: {gpu} | {Format.GiB(hw.RamTotal)} RAM | {survey.Folder}: {Format.GiB(survey.FreeDisk)} free";
        yield return survey.Calibrated
            ? "Cost model: calibrated on this PC."
            : "Cost model: not calibrated, so every speed below is a rough estimate. Run `dllm calibrate` (a few seconds) for better ones.";
        yield return "";
        string est = rec.Rough ? "rough est." : "est.";
        IEnumerable<(string Title, Estimate? Pick)> picks = rec.Same
            ? [("Recommended", rec.MostCapable)]
            : [("Most capable", rec.MostCapable), ("Best experience", rec.BestExperience)];
        picks = picks.Append(("Best for agents", rec.BestForAgents));
        foreach ((string title, Estimate? pick) in picks)
        {
            if (pick is null)
            {
                continue;
            }
            CatalogEntry e = pick.Entry;
            yield return $"{title + ":",-17}{e.Name} {e.Quant}  ({e.Id}){(pick.Installed ? "  installed" : "")}";
            string size = pick.Installed ? $"{Format.GiB(e.Size)} on disk" : $"{Format.GiB(e.Size)} download";
            yield return title == "Best for agents" && pick.AgentPlan is not null
                ? $"{"",-17}{size}, for agents {pick.AgentText} (dllm serve's default --context auto:agents)"
                : $"{"",-17}{size}, {est} {pick.SpeedText}; {pick.FitText}";
            if (pick.Installed && installed?.GetValueOrDefault(e.Id) is { } path)
            {
                yield return $"{"",-17}{path}";
            }
        }
        foreach (RecommendationNote note in rec.Notes)
        {
            yield return Recommender.NoteText(note);
        }
        yield return $"Speeds are {(rec.Rough ? "rough " : "")}estimates of decode at a short context on this PC, not measurements.";
        if (rec.All.Any(e => e.Error is null && Recommender.SpeculativeSpeed(e.ShownTokensPerSecond, e.SpeculativeTokensPerSecond) is not null) ||
            rec.Untracked.Any(u => u.Error is null && Recommender.SpeculativeSpeed(u.ShownTokensPerSecond, u.SpeculativeTokensPerSecond) is not null))
        {
            yield return Recommender.SpeculationNote;
        }
        yield return "";
        IEnumerable<Estimate> rows = all ? rec.All : rec.All.Where(e => e.Error is null && e.Counted >= Recommender.FloorTokensPerSecond);
        var table = rows.ToList();
        int hidden = rec.All.Count - table.Count;
        int idWidth = Math.Max(26, table.Select(e => e.Entry.Id.Length).DefaultIfEmpty(0).Max());
        yield return $"{"Id".PadRight(idWidth)} {"Model",-18} {"Quant",-7} {"Size",8} {"Est. tok/s",10}  {"Fit",-17} Status";
        foreach (Estimate e in table)
        {
            string status = e.Error is not null ? $"cannot plan: {e.Error}"
                : e.Installed ? "installed"
                : !e.FitsDisk ? "not enough disk space"
                : e.Counted < Recommender.FloorTokensPerSecond ? "too slow here"
                : "";
            yield return $"{e.Entry.Id.PadRight(idWidth)} {e.Entry.Name,-18} {e.Entry.Quant,-7} {Format.GiB(e.Entry.Size),8} " +
                         $"{(e.Error is null ? Recommender.ShortSpeed(e.ShownTokensPerSecond, e.SpeculativeTokensPerSecond) : "-"),10}  {e.FitLabel,-17} {status}".TrimEnd();
        }
        if (hidden > 0)
        {
            yield return $"({hidden} more below {Recommender.FloorTokensPerSecond:F0} tok/s here: dllm recommend --all)";
        }
        yield return "Download one with: dllm pull <id>";
        if (rec.Untracked.Count > 0)
        {
            yield return "";
            yield return "Other models on this PC (not in the catalog; never recommended):";
            yield return $"{"Model",-45} {"Size",8} {"Est. tok/s",10}  {"Fit",-17} Path";
            foreach (LocalEstimate u in rec.Untracked)
            {
                string speed = u.Error is null ? Recommender.ShortSpeed(u.ShownTokensPerSecond, u.SpeculativeTokensPerSecond) : "-";
                string where = u.Error is null ? u.Model.Path : $"{u.Model.Path} (cannot plan: {u.Error})";
                if (u.Model.NameTwin is { } twin)
                {
                    where += $" (not the catalog's {twin.Id}: other bytes under its name)";
                }
                yield return $"{u.Model.Name,-45} {Format.GiB(u.Model.Size),8} {speed,10}  {u.FitLabel,-17} {where}";
            }
        }
    }
}
