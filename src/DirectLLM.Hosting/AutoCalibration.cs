using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;

namespace DirectLLM.Hosting;

/// <summary>Calibration on first use: <c>run</c>, <c>serve</c> and <c>plan</c> measure the cost model once when the
/// cache has no entry for this adapter, driver, CPU and thread count, so the planner never runs on the fitted
/// defaults without saying so; then, with a GPU, the kernel paths (<see cref="KernelCalibration"/>): stage 1 when
/// the adapter's file is missing or a selector's kernels changed, stage 2 within the budget while selectors are
/// pending. <c>dllm calibrate</c> measures again. The debug keys <c>calibration</c> and <c>calibration-budget</c>
/// set what is measured.</summary>
public static class AutoCalibration
{
    /// <summary>Measures and caches the cost model the load with <paramref name="options"/> will look up, unless the
    /// cache has it. <paramref name="measure"/> replaces the measurement (tests). Returns whether it measured. A
    /// failed measurement is a warning: the plan then uses the defaults. <paramref name="cancellation"/> stops the
    /// kernel-path stages between candidates (what was measured is kept).</summary>
    internal static bool Ensure(EngineOptions options, string? modelPath, Action<string> log,
        Func<GpuDevice?, int, string?, CostModel>? measure = null, CancellationToken cancellation = default)
    {
        if (options.Tuning.Calibration == CalibrationMode.Off)
        {
            return false;
        }
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        measure ??= (device, t, path) => HardwareCalibration.Measure(device, t, s => log("  " + s), path);
        GpuDevice? device = null;
        try
        {
            if (ModelBuilder.UsesGpu(options.Device, options.Tuning.GpuLayers))
            {
                try
                {
                    device = new GpuDevice(new GpuDeviceOptions
                    {
                        AdapterIndex = options.AdapterIndex ?? -1,
                        ShaderCacheDirectory = options.ShaderCacheDirectory,
                    });
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    return false; // the load reports the GPU failure itself
                }
            }
            CostModel? cost = HardwareCalibration.TryLoad(device, threads);
            bool measured = false;
            if (cost is null)
            {
                log($"Calibrating {HardwareCalibration.KeyFor(device, threads)} (first use; cached, `dllm calibrate` measures again)");
                try
                {
                    cost = measure(device, threads, modelPath);
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    log($"warning: calibration failed ({e.Message}); planning with the default cost model");
                }
                measured = true;
            }
            if (device is not null)
            {
                measured |= EnsureKernels(device, options, cost, log, cancellation);
            }
            return measured;
        }
        finally
        {
            device?.Dispose();
        }
    }

    /// <summary>The kernel-path stages <paramref name="options"/> ask for, when the adapter's file needs them. Returns
    /// whether it ran. A failure, or another process calibrating the adapter, is a note: loads then use the cached
    /// or prior choices.</summary>
    private static bool EnsureKernels(GpuDevice device, EngineOptions options, CostModel? cost, Action<string> log,
        CancellationToken cancellation)
    {
        string? directory = options.CalibrationDirectory;
        string key = KernelStore.KeyFor(device);
        Func<IKernelSelector, string> stamp = KernelSelectors.StampsOf(device);
        CalibrationMode mode = options.Tuning.Calibration;
        GpuCalibration? cached = KernelStore.Read(key, directory);
        if (!KernelCalibration.NeedsWork(cached, mode, stamp) ||
            options.Tuning.CalibrationBudget <= 0 && cached is not null &&
            !KernelCalibration.NeedsWork(cached, CalibrationMode.Quick, stamp))
        {
            return false;
        }
        string why = cached is null ? "first use"
            : KernelSelectors.All.Any(s => cached.Selector(s.Id) is not { } rec || rec.Stamp != stamp(s)) ? "kernels changed"
            : "continuing";
        log($"Checking kernel paths on {device.AdapterName} ({why}; cached, `dllm calibrate --full` measures all)");
        try
        {
            KernelCalibration.Run(new CalibrationContext(device, cancellation) { ComputeUnits = options.Tuning.GpuComputeUnits }, device.Caps, key, new KernelCalibration.Request
            {
                Mode = mode,
                BudgetSeconds = options.Tuning.CalibrationBudget,
                Slowness = KernelCalibration.SlownessOf(cost),
            }, directory, s => log("  " + s), stamp);
        }
        catch (KernelCalibration.BusyException)
        {
            log("  another process is calibrating this GPU; loading with the cached or prior choices");
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            log($"warning: kernel path calibration failed ({e.Message}); loading with the cached or prior choices");
        }
        return true;
    }
}
