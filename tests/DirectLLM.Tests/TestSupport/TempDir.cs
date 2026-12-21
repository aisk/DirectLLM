using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>A new empty folder under <c>%TEMP%</c> named <paramref name="prefix"/> and a random suffix, deleted with
/// what it holds on dispose (a file still open elsewhere leaves it behind).</summary>
internal sealed class TempDir(string prefix = "dllm-test-") : IDisposable
{
    public string Path { get; } = Directory.CreateTempSubdirectory(prefix).FullName;

    /// <summary>The path of <paramref name="name"/> in the folder.</summary>
    public string this[string name] => System.IO.Path.Combine(Path, name);

    /// <summary>Writes <paramref name="text"/> to <paramref name="name"/> in the folder and returns its path.</summary>
    public string File(string name, string text = "")
    {
        string p = this[name];
        System.IO.File.WriteAllText(p, text);
        return p;
    }

    public void Dispose()
    {
        try
        {
            Directory.Delete(Path, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}

/// <summary>The process's calibration folder (<see cref="CachePaths.Default"/>) pointed at a new temporary folder (or
/// <paramref name="sub"/> in it) until dispose, which restores it and deletes the folder. Tests that use it belong in
/// the process statics collection.</summary>
internal sealed class TempCalibration : IDisposable
{
    private readonly CachePaths _saved = CachePaths.Default;
    private readonly TempDir _dir = new("dllm-calib-");

    public TempCalibration(string? sub = null)
    {
        Directory = sub is null ? _dir.Path : _dir[sub];
        CachePaths.Default = CachePaths.Default with { Calibration = Directory };
    }

    /// <summary>The temporary folder.</summary>
    public string Root => _dir.Path;

    /// <summary>The calibration folder in use.</summary>
    public string Directory { get; }

    public void Dispose()
    {
        CachePaths.Default = _saved;
        _dir.Dispose();
    }
}
