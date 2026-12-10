using System.CommandLine;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;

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
            bool gpuRequested = options.Device == ComputeDevice.Gpu && options.Tuning.GpuLayers != 0;
            if (gpuRequested && !GpuDevice.IsHardwareAvailable())
            {
                Console.Error.WriteLine("error: --device gpu: no hardware D3D12 adapter found (use --device auto or cpu)");
                return 1;
            }
            if (File.Exists(path))
            {
                AutoCalibration.Ensure(options, path, Console.Error.WriteLine);
            }
            PlanReport report;
            PlacementPlan plan;
            try
            {
                report = Engine.Plan(path, options);
                plan = report.Plan;
            }
            catch (Exception e) when (gpuRequested && e is not ArgumentException and not FileNotFoundException)
            {
                Console.Error.WriteLine($"error: --device gpu: the GPU could not be probed ({e.Message})");
                return 1;
            }
            ModelInventory inventory = report.Inventory;
            ModelConfig c = inventory.Config;
            HardwareInfo hw = report.Hardware;
            static string G(ulong b) => $"{b / (1024.0 * 1024 * 1024):F2} GiB";
            Console.WriteLine($"Model: {c.Name} ({c.Architecture}), {c.LayerCount} layers" +
                (c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "") + $", file {G(inventory.FileBytes)}");
            ulong attn = inventory.AttentionBytes.Aggregate(0UL, (a, b) => a + b);
            ulong ffn = inventory.FfnBytes.Aggregate(0UL, (a, b) => a + b);
            ulong moe = inventory.MoeSharedBytes.Aggregate(0UL, (a, b) => a + b);
            Console.WriteLine($"Inventory: attention {G(attn)}, dense ffn {G(ffn)}, router+norms {G(moe)}, experts {G(inventory.TotalExpertBytes)}" +
                (c.IsMoe ? $" ({inventory.ExpertBytes.Max() / 1024} KiB each)" : "") +
                $", embeddings {G(inventory.EmbeddingBytes)}, head {G(inventory.HeadTensorBytes)}");
            Console.WriteLine(hw.GpuAvailable
                ? $"Hardware: {hw.Adapter}, {hw.DescribeVram()}; {hw.DescribeRam()}"
                : $"Hardware: no GPU, {hw.DescribeRam()}");
            // The calibration is keyed by CPU and thread count (and adapter and driver for GPU plans; a CPU-only plan
            // uses any calibration of this CPU), the SSD rates by volume: the command below finds both.
            string calibrate = "dllm calibrate" + (r.GetValue(CliOptions.Threads) is int t and > 0 ? $" -t {t}" : "") +
                               (options.AdapterIndex is int a ? $" --device gpu:{a}" : "") +
                               $" -m \"{path}\"";
            if (!hw.Cost.Calibrated)
            {
                Console.WriteLine($"Note: the cost model is not calibrated for this machine (fitted defaults); run `{calibrate}`");
            }
            else if (!hw.Cost.SsdCalibrated)
            {
                Console.WriteLine($"Note: the SSD holding the model is not calibrated (default rates); run `{calibrate}`");
            }
            if (inventory.FileBytes > hw.RamAvailable)
            {
                Console.WriteLine($"Note: the file is larger than free RAM: cold parts are read from the SSD on demand");
            }
            Console.WriteLine(plan.Describe());
            return 0;
        });
        return cmd;
    }
}
