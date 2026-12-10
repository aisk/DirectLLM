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
            try
            {
                report = Engine.Plan(path, options);
                _ = report.Plan;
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
            foreach (string line in PlanSummary.From(report, path).Lines(calibrate))
            {
                Console.WriteLine(line);
            }
            return 0;
        });
        return cmd;
    }
}
