using System.CommandLine;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm calibrate</c>: measures the planner's cost model and the kernel paths of this machine.</summary>
internal static class CalibrateCommand
{
    public static Command Create()
    {
        var model = new Option<string?>("--model", "-m") { Description = "Also measure unbuffered SSD reads from this file (read-only)" };
        var full = new Option<bool>("--full") { Description = "Check and time every kernel-path selector, without the per-load budget" };
        var selector = new Option<string?>("--selector") { Description = $"Calibrate only this kernel-path selector (no cost model): {string.Join(", ", KernelSelectors.All.Select(s => s.Id))}" };
        var reset = new Option<bool>("--reset") { Description = "Forget the adapter's kernel-path results first (without it, blacklisted candidates get one more try)" };
        var json = new Option<bool>("--json") { Description = "Print the results as JSON (progress goes to stderr)" };
        var cmd = new Command("calibrate", "Measure GPU/CPU/PCIe/SSD bandwidths and sync cost for the planner's cost model, and check and time the kernel paths (cached per adapter, driver, CPU and thread count)")
            { CliOptions.Device, CliOptions.Threads, model, full, selector, reset, json, CliOptions.Debug };
        cmd.SetAction(r =>
        {
            int threads = r.GetValue(CliOptions.Threads) is int t and > 0 ? t : CpuThreadPool.DefaultThreads;
            (ComputeDevice where, int? adapter) = CliOptions.ParseDevice(r.GetValue(CliOptions.Device));
            TuningOptions tuning = CliOptions.ToTuning(r);
            bool asJson = r.GetValue(json);
            TextWriter output = asJson ? Console.Error : Console.Out;
            using GpuDevice? device = where != ComputeDevice.Cpu && (adapter is not null || GpuDevice.IsHardwareAvailable())
                ? new GpuDevice(KernelCalibration.DeviceOptions(adapter ?? -1))
                : null;
            string? only = r.GetValue(selector);
            var sw = Stopwatch.StartNew();
            string? key = device is null ? null : KernelStore.KeyFor(device);
            var request = new KernelCalibration.Request
            {
                Mode = r.GetValue(full) ? CalibrationMode.Full : CalibrationMode.Auto,
                BudgetSeconds = tuning.CalibrationBudget,
                Selector = only,
                Fresh = true,
                LockWait = TimeSpan.FromSeconds(30),
            };
            Func<IKernelSelector, string>? stamps = device is null ? null : KernelSelectors.StampsOf(device);
            Task precompile = Task.CompletedTask;
            GpuCalibration? kernels = null;
            // One lock from the reset to the last save: another calibration's measurements beside these would skew
            // both, and its reset would delete the kernel-path file under this one.
            using IDisposable? held = HardwareCalibration.LockAll(device, threads, key, null, request.LockWait);
            if (held is null)
            {
                Console.Error.WriteLine("error: another process is calibrating this machine (try again when it finishes)");
                return 1;
            }
            sw.Restart(); // the times printed are the calibration's, not the wait for another one
            CostModel? cost = HardwareCalibration.TryLoad(device, threads); // after another calibration's save
            if (key is not null && r.GetValue(reset) && KernelStore.Delete(key, null))
            {
                output.WriteLine("Kernel paths: earlier results forgotten");
            }
            try
            {
                if (only is null)
                {
                    output.WriteLine($"Calibrating {HardwareCalibration.KeyFor(device, threads)}");
                    // The kernel paths' shaders compile while the cost model times the GPU.
                    cost = HardwareCalibration.Measure(device, threads, s => output.WriteLine("  " + s), r.GetValue(model),
                        cpuQuiet: device is null ? null
                            : () => precompile = KernelCalibration.PrecompileAsync(device, key!, null, request, stamps!,
                                first: HardwareCalibration.GemmKernelSpecs()));
                    output.WriteLine($"Cost model: {cost} ({sw.Elapsed.TotalSeconds:F1} s)");
                }
                if (device is not null)
                {
                    var kw = Stopwatch.StartNew();
                    output.WriteLine($"Kernel paths on {device.AdapterName} ({device.Caps.Describe()})");
                    try
                    {
                        kernels = KernelCalibration.Run(new CalibrationContext(device) { ComputeUnits = tuning.GpuComputeUnits },
                            device.Caps, key!, request with { Slowness = KernelCalibration.SlownessOf(cost) }, null,
                            s => output.WriteLine("  " + s), stamps!);
                    }
                    catch (KernelCalibration.BusyException e)
                    {
                        Console.Error.WriteLine($"error: kernel paths: {e.Message} (try again when it finishes)");
                        return 1;
                    }
                    catch (KernelCalibration.DeviceLostException e)
                    {
                        Console.Error.WriteLine($"error: {e.Message}; the candidate is blacklisted, run `dllm calibrate` again to continue");
                        return 1;
                    }
                    if (!asJson)
                    {
                        foreach (string line in KernelCalibration.Table(kernels,
                                     KernelSelectors.All.Where(s => only is null || s.Id == only).ToArray()))
                        {
                            Console.WriteLine("  " + line);
                        }
                    }
                    output.WriteLine($"Kernel paths: {kw.Elapsed.TotalSeconds:F1} s");
                }
                else if (only is not null)
                {
                    Console.Error.WriteLine("error: --selector: no GPU to calibrate");
                    return 1;
                }
            }
            finally
            {
                precompile.Wait(); // before the device is disposed
            }
            if (asJson)
            {
                var root = new JsonObject
                {
                    ["CostModel"] = cost is null ? null : JsonNode.Parse(JsonSerializer.Serialize(cost)),
                    ["Kernels"] = kernels is null ? null : JsonNode.Parse(KernelStore.ToJson(kernels)),
                    ["Seconds"] = Math.Round(sw.Elapsed.TotalSeconds, 2),
                };
                Console.WriteLine(root.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            }
            return 0;
        });
        return cmd;
    }
}
