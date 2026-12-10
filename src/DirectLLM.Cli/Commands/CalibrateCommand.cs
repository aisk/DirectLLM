using System.CommandLine;
using System.Diagnostics;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm calibrate</c>: measures the planner's cost model for this machine.</summary>
internal static class CalibrateCommand
{
    public static Command Create()
    {
        var model = new Option<string?>("--model", "-m") { Description = "Also measure unbuffered SSD reads from this file (read-only)" };
        var cmd = new Command("calibrate", "Measure GPU/CPU/PCIe/SSD bandwidths and sync cost for the planner's cost model (cached per adapter, driver, CPU and thread count)")
            { CliOptions.Device, CliOptions.Threads, model };
        cmd.SetAction(r =>
        {
            int threads = r.GetValue(CliOptions.Threads) is int t and > 0 ? t : CpuThreadPool.DefaultThreads;
            (ComputeDevice where, int? adapter) = CliOptions.ParseDevice(r.GetValue(CliOptions.Device));
            using GpuDevice? device = where != ComputeDevice.Cpu && GpuDevice.IsHardwareAvailable()
                ? new GpuDevice(new GpuDeviceOptions { AdapterIndex = adapter ?? -1 })
                : null;
            Console.WriteLine($"Calibrating {HardwareCalibration.KeyFor(device, threads)}");
            var sw = Stopwatch.StartNew();
            CostModel m = HardwareCalibration.Measure(device, threads, s => Console.WriteLine("  " + s), r.GetValue(model));
            Console.WriteLine($"Cost model: {m} ({sw.Elapsed.TotalSeconds:F1} s)");
            return 0;
        });
        return cmd;
    }
}
