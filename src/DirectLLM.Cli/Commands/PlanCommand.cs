using System.CommandLine;
using DirectLLM.Gpu;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm plan</c>: the placement plan without loading weights.</summary>
internal static class PlanCommand
{
    public static Command Create()
    {
        // The same option mapping and Engine.Plan as loading, so the printed plan is the one `run` would use.
        var cmd = CliOptions.With(new Command("plan", "Print the placement plan (VRAM / RAM / SSD tiers) without loading weights")
            { CliOptions.Model, CliOptions.Ctx }, CliOptions.Plan);
        cmd.SetAction(r =>
        {
            string path = r.GetValue(CliOptions.Model)!;
            EngineOptions options = CliOptions.ToEngineOptions(r);
            bool gpuRequested = options.Device == ComputeDevice.Gpu && options.Debug.GpuLayers != 0;
            if (gpuRequested && !GpuDevice.IsHardwareAvailable())
            {
                Console.Error.WriteLine("error: --device gpu: no hardware D3D12 adapter found (use --device auto or cpu)");
                return 1;
            }
            if (File.Exists(path))
            {
                AutoCalibration.Ensure(options, path, Console.Error.WriteLine);
            }
            PlanSummary summary;
            try
            {
                summary = PlanSummary.Plan(path, options);
            }
            catch (Exception e) when (gpuRequested && e is not ArgumentException and not FileNotFoundException)
            {
                Console.Error.WriteLine($"error: --device gpu: the GPU could not be probed ({e.Message})");
                return 1;
            }
            // The calibration is keyed by CPU and thread count (and adapter and driver for GPU plans; a CPU-only plan
            // uses any calibration of this CPU), the SSD rates by volume: the command below finds both.
            string calibrate = "dllm calibrate" + (r.GetValue(CliOptions.Threads) is int t and > 0 ? $" -t {t}" : "") +
                               (options.AdapterIndex is int a ? $" --device gpu:{a}" : "") +
                               $" -m \"{path}\"";
            foreach (string line in summary.Lines(calibrate))
            {
                Console.WriteLine(line);
            }
            Console.WriteLine(DiskLine(options));
            return 0;
        });
        return cmd;
    }

    /// <summary>The prefix cache's disk tier as a load would open it (docs/design-prefix-cache.md, "Disk budget"):
    /// budget, folder, drive kind and its measured read rate.</summary>
    internal static string DiskLine(EngineOptions options)
    {
        if (options.PrefixCacheDirectory is null)
        {
            return "Prefix cache on disk: off";
        }
        bool explicitDir = !options.PrefixCacheDefaultFolder;
        string folder = Path.GetFullPath(options.PrefixCacheDirectory);
        bool? hdd = Runtime.PrefixCache.PrefixDiskCache.IsHardDisk(folder);
        string drive = hdd switch { true => "hard disk", false => "SSD", _ => "unknown drive" };
        double? rate = CostCalibration.TryLoadSsd(CostModel.VolumeOf(folder))?.Sequential;
        string where = $"{folder} ({drive}{(rate is { } r ? $", read {r / 1e9:F1} GB/s" : ", read speed not measured: dllm cache bench")})";
        if (options.PrefixCacheBytes == 0 || options.PrefixCacheDiskBytes == 0 || !options.Debug.PrefixDisk)
        {
            return "Prefix cache on disk: off";
        }
        if (hdd == true && !explicitDir)
        {
            return $"Prefix cache on disk: off, {where} is the default folder on a hard disk (--prefix-cache-dir chooses another)";
        }
        long budget = options.PrefixCacheDiskBytes ?? Runtime.PrefixCache.PrefixDiskCache.AutoBudget(folder);
        long writes = options.Debug.PrefixDiskCap ?? options.PrefixCacheDiskWriteBytes ?? 2 * budget;
        return budget == 0
            ? $"Prefix cache on disk: off, under 2 GiB free for it in {where}"
            : $"Prefix cache on disk: up to {budget / (double)(1L << 30):F1} GiB for every model in {where}, " +
              $"at most {Runtime.PrefixCache.DiskPrefixStore.MiB(writes)} written a day";
    }
}
