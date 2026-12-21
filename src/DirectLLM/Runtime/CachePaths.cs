namespace DirectLLM.Runtime;

/// <summary>The folders of the engine's caches under one root: compiled shaders, the hardware calibration (cost model,
/// kernel choices, SSD rates), the hot-expert lists, the prefix cache's default disk folder and the catalog override.
/// <see cref="EngineOptions.CacheDirectory"/> maps to one (<see cref="EngineOptions.Cache"/>); everything else that
/// needs a cache folder and has no options takes <see cref="Default"/>.</summary>
internal sealed record CachePaths
{
    /// <summary>The user's cache root, <c>%LOCALAPPDATA%\DirectLLM</c> (per user, not roaming). The caches of an
    /// installed engine live here; moving a folder under it would cost every user a new calibration or compile.</summary>
    public static string UserRoot { get; } =
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM");

    /// <summary>The process's cache folders: those under <see cref="UserRoot"/>. Tests set it once, before any test
    /// runs, to folders of their own (and a test that swaps it runs alone and restores it).</summary>
    public static CachePaths Default { get; set; } = new(UserRoot);

    public CachePaths(string root)
    {
        Root = root;
        Shaders = Path.Combine(root, "shaders");
        Calibration = Path.Combine(root, "calibration");
        HotExperts = Path.Combine(root, "hot-experts");
        PrefixCache = Path.Combine(root, "prefix-cache");
        Catalog = Path.Combine(root, "catalog.json");
    }

    public string Root { get; }

    /// <summary>Compiled DXIL, keyed by source, defines and compiler (<see cref="Gpu.ShaderCompiler"/>).</summary>
    public string Shaders { get; init; }

    /// <summary>The cost model, the kernel choices and the SSD rates (<see cref="HardwareCalibration"/>,
    /// <see cref="Selection.KernelStore"/>).</summary>
    public string Calibration { get; init; }

    /// <summary>One list per model of the experts the VRAM cache held (<see cref="Gpu.HotExpertFile"/>).</summary>
    public string HotExperts { get; init; }

    /// <summary>The prefix cache's disk folder when the host names none (<see cref="PrefixCache.PrefixDiskCache.Choose"/>).</summary>
    public string PrefixCache { get; init; }

    /// <summary>The model catalog that replaces the embedded one when it exists.</summary>
    public string Catalog { get; init; }
}
