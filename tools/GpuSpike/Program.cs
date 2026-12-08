using System.Diagnostics;
using DirectLLM.Gpu;
using GpuSpike;

// Phase 0 GPU spike: measures the building blocks DirectLLM's GPU path is
// built from. Usage:
//   dotnet run -c Release --project tools/GpuSpike -- [--adapter N] [--debug]
//       [--quick] [--only upload,matvec,stream,gemm,hog] [--out results.md]
var settings = new Settings();
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--adapter": settings.Adapter = int.Parse(args[++i]); break;
        case "--debug": settings.Debug = true; break;
        case "--quick": settings.Quick = true; break;
        case "--only": settings.Only = args[++i].Split(','); break;
        case "--out": settings.Output = args[++i]; break;
        case "--hog": settings.HogGiB = double.Parse(args[++i]); break;
        default:
            Console.Error.WriteLine($"unknown argument {args[i]}");
            return 2;
    }
}

var report = new Report();
report.Line("# GPU spike results");
foreach (GpuAdapterInfo adapter in GpuDevice.EnumerateAdapters())
{
    report.Line($"- adapter {adapter.Index}: {adapter.Name}, {adapter.DedicatedVideoMemory >> 20} MiB" +
                (adapter.Software ? " (software)" : ""));
}

using var gpu = new GpuDevice(new GpuDeviceOptions { AdapterIndex = settings.Adapter, DebugLayer = settings.Debug, EnableDirectML = true });
(ulong usage, ulong budget, _) = gpu.VideoMemory();
report.Line($"- using: {gpu.AdapterName}; VRAM budget {budget >> 20} MiB, in use {usage >> 20} MiB; " +
            $"timestamp frequency {gpu.TimestampFrequency} Hz; DirectML {(gpu.HasDml ? "on" : "off")}; debug layer {(gpu.DebugLayerActive ? "on" : "off")}");

var spike = new Spike(gpu, report, settings);
try
{
    spike.Run();
}
finally
{
    report.Save(settings.Output);
    Console.WriteLine($"results written to {Path.GetFullPath(settings.Output)}");
}
return 0;

internal sealed class Settings
{
    public int Adapter { get; set; } = -1;
    public bool Debug { get; set; }
    public bool Quick { get; set; }
    public string[]? Only { get; set; }
    public string Output { get; set; } = "gpu-spike-results.md";
    public double HogGiB { get; set; } = 2;

    public bool Enabled(string section) => Only is null || Only.Contains(section);
}
