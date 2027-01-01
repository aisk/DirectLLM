using System.Runtime.CompilerServices;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.TestSupport;

/// <summary>A temporary folder for the disk prefix cache of one test, deleted on dispose, and the guard of the SSD the
/// tests run on: dispose fails the test when more than <paramref name="allowance"/> bytes of cache files were written in the
/// folder. <c>%TEMP%\dllm-tests\prefix-disk-writes.txt</c> holds what each test class of the last test process wrote, and
/// under its path any folder that is no <see cref="PrefixDiskDir"/>.</summary>
internal sealed class PrefixDiskDir : IDisposable
{
    private static readonly string Tests = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dllm-tests");
    private static readonly SortedDictionary<string, long> Written = new(StringComparer.Ordinal);
    private static readonly Dictionary<string, PrefixDiskDir> Open = new(StringComparer.OrdinalIgnoreCase);

    private readonly string _testClass;
    private long _written;

    public PrefixDiskDir(string testClass, long allowance)
    {
        (_testClass, Allowance) = (testClass, allowance);
        lock (Written)
        {
            Open[Path] = this;
        }
    }

    /// <summary>The most bytes the test may write; also the engines' cap.</summary>
    public long Allowance { get; }

    public string Path { get; } = System.IO.Path.Combine(Tests, "prefix-disk-" + Guid.NewGuid().ToString("N")[..8]);

    [ModuleInitializer]
    internal static void CountEveryStore()
    {
        DiskPrefixStore.WrittenForTest = (root, bytes) =>
        {
            lock (Written)
            {
                string owner = root;
                if (Open.TryGetValue(root, out PrefixDiskDir? dir))
                {
                    owner = dir._testClass;
                    dir._written += bytes;
                }
                Written[owner] = Written.GetValueOrDefault(owner) + bytes;
            }
        };
        AppDomain.CurrentDomain.ProcessExit += (_, _) => Save();
    }

    private static void Save()
    {
        lock (Written)
        {
            Directory.CreateDirectory(Tests);
            File.WriteAllLines(System.IO.Path.Combine(Tests, "prefix-disk-writes.txt"),
                Written.Select(w => $"{w.Key}: {w.Value:N0} bytes").Append($"total: {Written.Values.Sum():N0} bytes"));
        }
    }

    public void Dispose()
    {
        if (Directory.Exists(Path))
        {
            Directory.Delete(Path, recursive: true);
        }
        long written;
        lock (Written)
        {
            Open.Remove(Path);
            written = _written;
        }
        Save();
        Assert.True(written <= Allowance, $"the test wrote {written:N0} bytes to disk, its allowance is {Allowance:N0}");
    }
}
