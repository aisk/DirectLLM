using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using DirectLLM.Gpu;

/// <summary>What a cold KV tier in RAM would pay per layer: N blocks of 4 or 8 KiB at random offsets of a large buffer,
/// one dispatch per layer with a barrier between layers, read in place or gathered into VRAM, from VRAM and from two
/// kinds of host memory; and the same blocks as one CopyBufferRegion each, on the compute and on the copy queue.
///   scatter [--gib 2] [--rounds 15] [--debug-layer]
/// "gpu" is timestamps around 10 layers, divided by 10; "wall" is a submission of those 10 layers until its fence. The
/// "per layer" copies submit and wait for every layer, as a selection the CPU has to see first would need.</summary>
internal static unsafe class ScatterBench
{
    private const int Layers = 10;
    private static readonly int[] Counts = [0, 25, 50, 100, 200, 500, 1000];

    public static int Run(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        int gib = Option(args, "--gib", 2), rounds = Option(args, "--rounds", 15);
        using var gpu = new GpuDevice(new GpuDeviceOptions { DebugLayer = args.Contains("--debug-layer") });
        Console.WriteLine($"{gpu.AdapterName}, sources of {gib} GiB, median (and 90th percentile) of {rounds} rounds, offsets new in each round");
        var compiler = new ShaderCompiler("", Path.Combine(AppContext.BaseDirectory, "Shaders"));
        ComputeKernel Kernel(int copy) => ComputeKernel.Create(gpu, compiler, "scatter_read.hlsl",
            new Dictionary<string, string> { ["COPY"] = copy.ToString() });
        using ComputeKernel read = Kernel(0), gather = Kernel(1);
        ulong size = Math.Min((ulong)gib << 30, (4UL << 30) - (1 << 20));
        using GpuBuffer host = gpu.CreateBuffer(size, GpuBufferKind.HostVisible, "host");
        using GpuBuffer upload = gpu.CreateBuffer(size, GpuBufferKind.Upload, "upload");
        using GpuBuffer vram = gpu.CreateBuffer(size, GpuBufferKind.Device, "vram");
        foreach (GpuBuffer b in (GpuBuffer[])[host, upload])
        {
            uint* p = (uint*)b.MappedPointer;
            Parallel.For(0L, (long)(size >> 20), m =>
            {
                long at = m << 18;
                for (int i = 0; i < 1 << 18; i++)
                {
                    p[at + i] = Value(at + i);
                }
            });
        }
        for (ulong at = 0; at < size; at += 256UL << 20)
        {
            ulong n = Math.Min(256UL << 20, size - at);
            gpu.Copy(vram.Slice(at, n), host.Slice(at, n));
            gpu.Flush();
        }
        int most = Counts[^1];
        using GpuBuffer lists = gpu.CreateBuffer((ulong)(Layers * most * 4), GpuBufferKind.Upload, "lists");
        using GpuBuffer dst = gpu.CreateBuffer((ulong)most * 8192, GpuBufferKind.Device, "dst");
        using GpuBuffer back = gpu.CreateBuffer((ulong)most * 8192, GpuBufferKind.Readback, "back");
        using GpuBuffer zero = gpu.CreateBuffer(16, GpuBufferKind.Device, "zero"), sink = gpu.CreateBuffer(16, GpuBufferKind.Device, "sink");
        uint* list = (uint*)lists.MappedPointer;
        var random = new Random(1);
        (string Name, GpuBuffer Src, ComputeKernel Kernel)[] shaders =
        [
            ("read, VRAM", vram, read), ("read, host WC", host, read), ("read, upload heap", upload, read),
            ("gather, VRAM", vram, gather), ("gather, host WC", host, gather), ("gather, upload heap", upload, gather),
        ];
        bool right = true;
        foreach (int block in (int[])[4096, 8192])
        {
            Console.WriteLine();
            Console.WriteLine($"{block / 1024} KiB blocks, us per layer: gpu median (p90) / wall median; GB/s by the gpu time");
            Console.WriteLine("| blocks a layer | " + string.Join(" | ", shaders.Select(s => s.Name)) + " | copies, compute queue | copies, copy queue, per layer |");
            Console.WriteLine("|---|" + string.Concat(Enumerable.Repeat("---|", shaders.Length + 2)));
            foreach (int count in Counts)
            {
                int arms = shaders.Length + 2;
                var gpuUs = new List<double>[arms];
                var wallUs = new List<double>[arms];
                for (int a = 0; a < arms; a++)
                {
                    (gpuUs[a], wallUs[a]) = ([], []);
                }
                for (int round = -2; round < rounds; round++)
                {
                    for (int k = 0; k < arms; k++)
                    {
                        int arm = (k + round + 2) % arms;
                        for (int i = 0; i < Layers * most; i++)
                        {
                            list[i] = (uint)(random.NextInt64((long)size / block) * block);
                        }
                        (double g, double w) = arm < shaders.Length
                            ? Shader(gpu, shaders[arm].Kernel, shaders[arm].Src, lists, dst, count, block, most)
                            : arm == shaders.Length ? Copies(gpu, host, dst, list, count, block, most)
                            : QueueCopies(gpu, host, dst, read, zero, sink, list, count, block, most);
                        if (round >= 0)
                        {
                            gpuUs[arm].Add(g);
                            wallUs[arm].Add(w);
                        }
                        else if (count > 0 && !(arm < shaders.Length && shaders[arm].Kernel == read))
                        {
                            right &= Check(gpu, dst, back, list + (Layers - 1) * most, count, block, arm);
                        }
                    }
                }
                Console.WriteLine($"| {count} | " + string.Join(" | ", Enumerable.Range(0, arms).Select(a =>
                {
                    double g = At(gpuUs[a], 0.5), w = At(wallUs[a], 0.5);
                    string rate = count > 0 && g > 0 ? $", {(double)count * block / g / 1e3:0.0} GB/s" : "";
                    return double.IsNaN(g) ? $"- / {w:0.0} ({At(wallUs[a], 0.9):0.0})" : $"{g:0.0} ({At(gpuUs[a], 0.9):0.0}) / {w:0.0}{rate}";
                })) + " |");
            }
        }
        Console.WriteLine(right ? "gathered bytes: right" : "gathered bytes: WRONG");
        return right ? 0 : 1;
    }

    private static uint Value(long word) => (uint)word * 2654435761u + 1;

    private static (double, double) Shader(GpuDevice gpu, ComputeKernel kernel, GpuBuffer src, GpuBuffer lists, GpuBuffer dst,
        int count, int block, int most)
    {
        long t0 = Stopwatch.GetTimestamp();
        using (gpu.Time("layers"))
        {
            for (int l = 0; l < Layers; l++)
            {
                if (count > 0)
                {
                    gpu.Dispatch(kernel, (uint)(count * (block / 4096)), 1, 1, [(uint)block],
                        [src, lists.Slice((ulong)(l * most * 4), (ulong)(most * 4))], [dst]);
                }
                gpu.UavBarrier(dst);
            }
        }
        return End(gpu, t0);
    }

    private static (double, double) Copies(GpuDevice gpu, GpuBuffer src, GpuBuffer dst, uint* list, int count, int block, int most)
    {
        long t0 = Stopwatch.GetTimestamp();
        using (gpu.Time("layers"))
        {
            for (int l = 0; l < Layers; l++)
            {
                for (int i = 0; i < count; i++)
                {
                    gpu.Copy(dst, (ulong)(i * block), src, list[l * most + i], (ulong)block);
                }
            }
        }
        return End(gpu, t0);
    }

    private static (double, double) End(GpuDevice gpu, long t0)
    {
        gpu.Wait(gpu.Submit());
        double wall = Stopwatch.GetElapsedTime(t0).TotalMicroseconds;
        return (gpu.LastTimings.Single(t => t.Name == "layers").Milliseconds * 1000 / Layers, wall / Layers);
    }

    /// <summary>Copies on the copy queue, a small dispatch that waits for them, and the CPU waiting for that.</summary>
    private static (double, double) QueueCopies(GpuDevice gpu, GpuBuffer src, GpuBuffer dst, ComputeKernel use, GpuBuffer zero,
        GpuBuffer sink, uint* list, int count, int block, int most)
    {
        long t0 = Stopwatch.GetTimestamp();
        for (int l = 0; l < Layers; l++)
        {
            for (int i = 0; i < count; i++)
            {
                gpu.QueueCopy(dst.Slice((ulong)(i * block), (ulong)block), src.Slice(list[l * most + i], (ulong)block));
            }
            gpu.Dispatch(use, 1, 1, 1, [4096], [dst, zero], [sink]);
            gpu.Wait(gpu.Submit());
        }
        return (double.NaN, Stopwatch.GetElapsedTime(t0).TotalMicroseconds / Layers);
    }

    private static bool Check(GpuDevice gpu, GpuBuffer dst, GpuBuffer back, uint* offsets, int count, int block, int arm)
    {
        gpu.Copy(back.Slice(0, (ulong)(count * block)), dst.Slice(0, (ulong)(count * block)));
        gpu.Flush();
        uint* p = (uint*)back.MappedPointer;
        for (int i = 0; i < count; i++)
        {
            for (int w = 0; w < block / 4; w++)
            {
                if (p[i * (block / 4) + w] != Value(offsets[i] / 4 + w))
                {
                    Console.Error.WriteLine($"arm {arm}: block {i} word {w} is wrong");
                    return false;
                }
            }
        }
        return true;
    }

    private static double At(List<double> values, double q)
    {
        double[] v = [.. values.Order()];
        return v[(int)((v.Length - 1) * q)];
    }

    private static int Option(string[] args, string name, int value)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 ? int.Parse(args[i + 1]) : value;
    }
}
