using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Vortice.Direct3D12;

namespace DirectLLM.Tests;

/// <summary>What the kernel-selection tests share: an RX 6800's caps, a fake selector, and calibration and
/// resolution against a selection file in a folder of the test's own, deleted after it. The classes run in one
/// collection, one at a time, as they did when they were one class.</summary>
public abstract class KernelSelectionHarness : IDisposable
{
    public const string Collection = "kernel selection";

    private protected readonly string _dir = Path.Combine(Path.GetTempPath(), "dllm-kernels-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (DirectoryNotFoundException)
        {
        }
    }

    private protected const string Key = "Fake GPU [1002:73bf:00000000:c3] driver 1.2.3.4, DirectML 1.15.2";

    private protected static readonly DeviceCaps Rx6800 = new()
    {
        AdapterName = "AMD Radeon RX 6800",
        VendorId = DeviceCaps.Amd,
        WaveOps = true,
        WaveLaneCountMin = 32,
        WaveLaneCountMax = 64,
        TotalLaneCount = 3840,
        ShaderModel = ShaderModel.Model6_8,
    };

    /// <summary>A selector whose check, time and gate are functions; it counts its calls.</summary>
    private protected sealed class Fake(string id, string[] candidates, string safe = "a", string prior = "b") : IKernelSelector
    {
        public Func<string, CheckResult> CheckFn { get; init; } = _ => new CheckResult(true, 1e-7, null);
        public Func<string, double> TimeFn { get; init; } = _ => 1e-3;
        public Func<string, string?> GateFn { get; init; } = _ => null;
        public string DefaultCandidate { get; init; } = prior;
        public string VersionText { get; init; } = "1";
        public double Estimate { get; init; } = 0.01;
        public double SkipBelow { get; init; }
        public IReadOnlyList<string> DependsOn { get; init; } = [];
        public List<string> Checked { get; } = [];
        public List<string> Timed { get; } = [];
        public Action<CalibrationContext>? OnMeasure { get; init; }
        public Func<string, IEnumerable<KernelSpec>> KernelsFn { get; init; } = _ => [];

        public string Id => id;
        public string Description => "fake";
        public string Version => VersionText;
        public IReadOnlyList<string> Candidates => candidates;
        public string Safe => safe;
        public IReadOnlyList<string> ShaderFiles => [];
        public double Margin => 1.05;
        public Func<string, double>? MarginFn { get; init; }
        public double MarginFor(string candidate) => MarginFn?.Invoke(candidate) ?? Margin;
        public Func<CalibrationContext, string?> NothingToTimeFn { get; init; } = _ => null;
        public string? NothingToTime(CalibrationContext context) => NothingToTimeFn(context);
        public double EstimatedSeconds => Estimate;
        public double SkipBelowRatio => SkipBelow;
        public string? Gate(DeviceCaps caps, string candidate) => GateFn(candidate);
        public string Default(DeviceCaps caps) => DefaultCandidate;
        public string Prior(DeviceCaps caps) => PriorCandidate;
        private string PriorCandidate { get; } = prior;
        public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) => KernelsFn(candidate);
        public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) => paths;

        public CheckResult Check(CalibrationContext context, string candidate)
        {
            Checked.Add(candidate);
            return CheckFn(candidate);
        }

        public double Measure(CalibrationContext context, string candidate)
        {
            Timed.Add(candidate);
            OnMeasure?.Invoke(context);
            return TimeFn(candidate);
        }
    }

    private protected static string StampOf(IKernelSelector s) => KernelSelectors.Stamp(s);

    private protected KernelFile Run(KernelCalibration.Request request, params IKernelSelector[] selectors) =>
        KernelCalibration.Run(new CalibrationContext(null), Rx6800, Key, request, _dir, _ => { }, StampOf, selectors);

    private protected KernelChoices Resolve(DebugOptions debug, IReadOnlyList<AdapterRow>? rows = null, params IKernelSelector[] selectors) =>
        KernelChoices.Resolve(Rx6800, Rx6800.AdapterName, "1002:73bf:00000000:c3", debug, KernelStore.Read(Key, _dir),
            StampOf, selectors, rows ?? []);
}
