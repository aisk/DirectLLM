using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.TestSupport;

/// <summary>At most one 30B/35B engine alive in the test process. <see cref="Shared"/> keeps one engine per (model,
/// device), with options that serve every test of that pair (the session tests, the parity tests, Qwen4's vision chat;
/// they are grouped one class per pair in BigModelTests.cs, so the gpu collection's class order cannot interleave the
/// pairs), until a test asks for another pair or for an engine of its own (<see cref="Load"/>), which dispose it first.
/// The users are in the gpu collection (one test at a time); <see cref="GpuFixture"/> releases the engine when the
/// collection ends.</summary>
public static class BigEngines
{
    /// <summary>The host expert arena of a shared engine. Through the mmap, the experts a 35B model touches stay in
    /// the test host's working set until it holds the whole file (19 GB for Qwen3.5-35B, more than the RAM for
    /// Qwen4-35B), and an automatic arena is sized from the RAM free when the test starts; a fixed arena holds the
    /// same plan on any machine and bounds the working set.</summary>
    public const long ExpertArena = 10L << 30;

    private static readonly object Lock = new();
    private static (string Model, ComputeDevice Device, Engine Engine)? s_current;

    /// <summary>The models <see cref="Load"/> treats as big: loading one releases the shared engine first.</summary>
    public static bool IsBig(string model) =>
        model == TestModels.Qwen3_30B_A3B || model == TestModels.Qwen35_35B_A3B || model == TestModels.Qwen4_35B_A3B ||
        model == TestModels.Qwen4_35B_A3BUncensored;

    /// <summary>The options of the shared engine of <paramref name="model"/> on <paramref name="device"/>: 4096
    /// tokens on the GPU (the 3072-token parity, the vision chat), 1024 on the CPU (the session tests), prefill batches
    /// of 64, the MTP draft head, GPU expert misses uploaded in decode (so two sessions can match bit for bit), and
    /// Qwen4's vision encoder on the GPU when its file is there.</summary>
    public static EngineOptions Options(string model, ComputeDevice device) => new()
    {
        Context = device == ComputeDevice.Gpu ? 4096 : 1024,
        Device = device,
        Mmproj = model == TestModels.Qwen4_35B_A3B && device == ComputeDevice.Gpu && File.Exists(TestModels.Qwen4Mmproj)
            ? TestModels.Qwen4Mmproj : null,
        Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = SpeculativeOptions.MaxDepth },
        Log = _ => { },
        Tuning = new TuningOptions
        {
            PrefillBatch = 64,
            ExpertSource = ExpertSource.Arena,
            ExpertArena = ExpertArena,
            DecodeMissPolicy = device == ComputeDevice.Gpu ? Gpu.ExpertMissPolicy.Upload : Gpu.ExpertMissPolicy.Cpu,
        },
    };

    /// <summary>The shared engine of <paramref name="model"/> on <paramref name="device"/>, loaded (after the
    /// previous one is disposed) on first use. Do not dispose it.</summary>
    public static Engine Shared(string model, ComputeDevice device)
    {
        lock (Lock)
        {
            if (s_current is { } c && c.Model == model && c.Device == device && !c.Engine.IsFaulted)
            {
                return c.Engine;
            }
            ReleaseLocked();
            Engine e = Engine.Load(model, Options(model, device));
            TrimWorkingSet();
            s_current = (model, device, e);
            return e;
        }
    }

    /// <summary><see cref="Engine.Load"/> for an engine the caller owns: a big model releases the shared engine
    /// first, so two big models are never mapped at once.</summary>
    public static Engine Load(string model, EngineOptions options)
    {
        if (!IsBig(model))
        {
            return Engine.Load(model, options);
        }
        Release();
        Engine e = Engine.Load(model, options);
        TrimWorkingSet();
        return e;
    }

    /// <summary>After a big load: the file pages the load read to upload weights to the GPU stay in the test host's
    /// working set although nothing reads them again (up to the whole file); trimming moves them to the standby list,
    /// so the working set holds only what the tests then touch.</summary>
    private static void TrimWorkingSet()
    {
        using var p = System.Diagnostics.Process.GetCurrentProcess();
        SetProcessWorkingSetSize(p.Handle, -1, -1);
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    private static extern bool SetProcessWorkingSetSize(IntPtr process, nint minimum, nint maximum);

    /// <summary>Disposes the shared engine, if any.</summary>
    public static void Release()
    {
        lock (Lock)
        {
            ReleaseLocked();
        }
    }

    private static void ReleaseLocked()
    {
        if (s_current is { } c)
        {
            s_current = null;
            c.Engine.Dispose();
        }
    }
}
