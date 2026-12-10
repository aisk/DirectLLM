using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary>Calibration on first use: <c>run</c>, <c>serve</c> and <c>plan</c> measure the cost model once when the
/// cache has no entry for this adapter, driver, CPU and thread count, so the planner never runs on the fitted
/// defaults without saying so. <c>dllm calibrate</c> measures again.</summary>
internal static class AutoCalibration
{
    /// <summary>Measures and caches the cost model the load with <paramref name="options"/> will look up, unless the
    /// cache has it. <paramref name="measure"/> replaces the measurement (tests). Returns whether it measured. A
    /// failed measurement is a warning: the plan then uses the defaults.</summary>
    public static bool Ensure(EngineOptions options, string? modelPath, Action<string> log,
        Func<GpuDevice?, int, string?, CostModel>? measure = null)
    {
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        measure ??= (device, t, path) => HardwareCalibration.Measure(device, t, s => log("  " + s), path);
        GpuDevice? device = null;
        try
        {
            if (ModelBuilder.UsesGpu(options.Device, options.Tuning.GpuLayers))
            {
                try
                {
                    device = new GpuDevice(new GpuDeviceOptions { AdapterIndex = options.AdapterIndex ?? -1 });
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    return false; // the load reports the GPU failure itself
                }
            }
            if (HardwareCalibration.TryLoad(device, threads) is not null)
            {
                return false;
            }
            log($"Calibrating {HardwareCalibration.KeyFor(device, threads)} (first use; cached, `dllm calibrate` measures again)");
            try
            {
                measure(device, threads, modelPath);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                log($"warning: calibration failed ({e.Message}); planning with the default cost model");
            }
            return true;
        }
        finally
        {
            device?.Dispose();
        }
    }
}
