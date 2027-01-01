using System.CommandLine;
using System.Globalization;
using DirectLLM.Hosting;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm cache stat|clear|bench</c>: the prefix cache's disk folder
/// (docs/design-prefix-cache.md, "Cache folder and drive").</summary>
internal static class CacheCommand
{
    private static readonly Option<string?> Dir = new("--prefix-cache-dir")
    {
        Description = "The folder (default: %LOCALAPPDATA%\\DirectLLM\\prefix-cache)",
    };

    private static readonly Option<string?> ModelFile = new("--model", "-m")
    {
        Description = "A GGUF file: only this model's prefixes (stat, clear), or the model to estimate a restore for (bench)",
    };

    public static Command Create()
    {
        var cmd = new Command("cache", "The prompt prefix cache on disk: what it holds, clear it, measure its drive");
        cmd.Subcommands.Add(Stat());
        cmd.Subcommands.Add(Clear());
        cmd.Subcommands.Add(Bench());
        return cmd;
    }

    private static Command Stat()
    {
        var cmd = new Command("stat", "Folder, size and budget; per model its prefixes with length, size, uses and last use (no content)")
        {
            Dir, ModelFile,
        };
        cmd.SetAction(r =>
        {
            PrefixDiskFolder f = PrefixDiskCache.Stat(r.GetValue(Dir));
            IReadOnlySet<string>? only = r.GetValue(ModelFile) is { } m ? PrefixDiskCache.IdentityKeys(m) : null;
            long budget = PrefixDiskCache.AutoBudget(f.Path);
            Console.WriteLine($"folder: {f.Path}{(f.Exists ? "" : " (not created yet)")}");
            Console.WriteLine($"size: {Size(f.Bytes)} of an automatic budget of {(budget == 0 ? "off (under 2 GiB)" : Size(budget))}; " +
                              $"{Size(f.FreeBytes)} free on the volume{(f.HardDisk == true ? " (a hard disk)" : "")}");
            Console.WriteLine($"written today (UTC): {Size(f.WrittenToday)}" +
                              (budget == 0 ? "" : $" of an automatic cap of {Size(2 * budget)} (--prefix-cache-disk-writes sets another)"));
            foreach (PrefixDiskModel model in f.Models.Where(x => only is null || only.Contains(x.Key)))
            {
                Console.WriteLine();
                Console.WriteLine($"{model.ModelFile ?? "(unknown model)"} {model.Quant}{(model.KvType is { } kv ? $" KV {kv}" : "")} [{model.Key}]: {Size(model.Bytes)}");
                if (model.Entries.Count == 0)
                {
                    continue;
                }
                Console.WriteLine("| Kind | Tokens | Size | Hits | Uses | Last use |");
                Console.WriteLine("|---|---|---|---|---|---|");
                foreach (PrefixDiskEntry e in model.Entries)
                {
                    string tokens = e.Kind == "kv" ? $"{e.First}-{e.End}" : $"at {e.First}";
                    Console.WriteLine($"| {e.Kind} | {tokens} | {Size(e.Bytes)} | {e.Hits} | " +
                                      $"{e.Uses.ToString("F2", CultureInfo.InvariantCulture)} | {e.LastUse.ToLocalTime():yyyy-MM-dd HH:mm} |");
                }
            }
            return 0;
        });
        return cmd;
    }

    private static Command Clear()
    {
        var cmd = new Command("clear", "Delete the cached prefixes: every model's, or one model's with --model") { Dir, ModelFile };
        cmd.SetAction(r =>
        {
            try
            {
                long freed = PrefixDiskCache.Clear(r.GetValue(Dir), r.GetValue(ModelFile));
                Console.WriteLine($"cleared {Size(freed)} in {PrefixDiskCache.Resolve(r.GetValue(Dir))}");
                return 0;
            }
            catch (IOException e)
            {
                Console.Error.WriteLine($"error: {e.Message}");
                return 1;
            }
        });
        return cmd;
    }

    private static Command Bench()
    {
        var prefill = new Option<double>("--prefill-rate")
        {
            Description = "The model's prefill rate in tokens per second, for the break-even (default 1000)",
            DefaultValueFactory = _ => 1000,
        };
        var kvType = new Option<string?>("--kv-type") { Description = "The KV type to estimate the restore for: f16 (the default) or q8" };
        kvType.AcceptOnlyFromAmong("f16", "q8");
        var cmd = new Command("bench", "Measure the folder's drive (an unbuffered read) and print what a 20K-token restore costs there")
        {
            Dir, ModelFile, kvType, prefill,
        };
        cmd.SetAction(r =>
        {
            string root = PrefixDiskCache.Resolve(r.GetValue(Dir));
            bool? hdd = PrefixDiskCache.IsHardDisk(root);
            double rate = PrefixDiskCache.MeasureReadSpeed(root, useCache: false);
            Console.WriteLine($"folder: {root} ({(hdd switch { true => "hard disk", false => "SSD", _ => "unknown drive" })})");
            Console.WriteLine($"read speed: {Rate(rate)}");
            (string model, long bytes) = RestoreOf(r.GetValue(ModelFile), LoadSettings.ParseKvType(r.GetValue(kvType)));
            Print(model, bytes, rate, r.GetValue(prefill));
            return 0;
        });
        return cmd;
    }

    /// <summary>What a 20K-token restore reads for the model at <paramref name="path"/> (null: Qwen3.5-9B's figures) with
    /// a KV cache of <paramref name="type"/>.</summary>
    internal static (string Model, long Bytes) RestoreOf(string? path, KvType type)
    {
        // Qwen3.5-9B: 36 KiB of fp16 KV rows a token, in heads of 256 values.
        long perToken = (36L << 10) * KvFormats.For(type, 256).K.HeadBytes(256) / KvFormat.F16.HeadBytes(256);
        if (path is null)
        {
            string kib = (perToken / 1024.0).ToString("0.#", CultureInfo.InvariantCulture);
            return ($"a model with {kib} KiB of KV a token (Qwen3.5-9B)", 20480 * perToken);
        }
        using Engine e = Engine.Load(path, new EngineOptions { Context = 1024, Device = ComputeDevice.Cpu, PrefixCacheBytes = 0, KvType = type, Log = _ => { } });
        using (e.CreateSession())
        {
        }
        return ($"{Path.GetFileName(path)} (KV {e.Config.Kv.Name})", e.PrefixRestoreBytes(20480) ?? 20480 * perToken);
    }

    private static void Print(string model, long bytes, double rate, double prefillRate)
    {
        double restore = PrefixDiskCache.RestoreSeconds(bytes, rate);
        double prefill = 20480 / Math.Max(1, prefillRate);
        double breakEven = bytes / (0.5 * prefill);
        Console.WriteLine($"a 20K-token prompt of {model} reads {Size(bytes)}: about {restore.ToString("F1", CultureInfo.InvariantCulture)} s here " +
                          $"against a {prefill.ToString("F0", CultureInfo.InvariantCulture)} s prefill at {prefillRate:F0} tokens/s");
        Console.WriteLine($"break-even: restores are used on a drive that reads at least {Rate(breakEven)} (half the prefill)");
    }

    private static string Size(long b) => b >= (1L << 30)
        ? (b / (double)(1L << 30)).ToString("F1", CultureInfo.InvariantCulture) + " GiB"
        : (b >> 20).ToString(CultureInfo.InvariantCulture) + " MiB";

    private static string Rate(double r) => r >= 1e9
        ? (r / 1e9).ToString("F1", CultureInfo.InvariantCulture) + " GB/s"
        : (r / 1e6).ToString("F0", CultureInfo.InvariantCulture) + " MB/s";
}
