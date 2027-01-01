using System.Collections.Concurrent;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.TestSupport;

/// <summary>A temporary folder for the disk prefix cache of one test, deleted on dispose, and the guard of the SSD the
/// tests run on: dispose fails the test when the stores it watched wrote more than <paramref name="allowance"/> bytes
/// of data files. <c>%TEMP%\dllm-tests\prefix-disk-writes.txt</c> holds what each test class of the last test process
/// wrote.</summary>
internal sealed class PrefixDiskDir(string testClass, long allowance) : IDisposable
{
    private static readonly SortedDictionary<string, long> Written = new(StringComparer.Ordinal);

    private readonly ConcurrentBag<DiskPrefixStore> _stores = new();

    /// <summary>The most bytes the test may write; also the engines' cap.</summary>
    public long Allowance { get; } = allowance;

    public string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dllm-tests",
        "prefix-disk-" + Guid.NewGuid().ToString("N")[..8]);

    /// <summary>Counts <paramref name="store"/>'s writes too, also those at its close.</summary>
    public DiskPrefixStore Watch(DiskPrefixStore store)
    {
        if (!_stores.Contains(store))
        {
            _stores.Add(store);
        }
        return store;
    }

    public void Dispose()
    {
        if (Directory.Exists(Path))
        {
            Directory.Delete(Path, recursive: true);
        }
        long written = _stores.Sum(s => s.BytesWritten);
        lock (Written)
        {
            Written[testClass] = Written.GetValueOrDefault(testClass) + written;
            string tests = System.IO.Path.GetDirectoryName(Path)!;
            Directory.CreateDirectory(tests);
            File.WriteAllLines(System.IO.Path.Combine(tests, "prefix-disk-writes.txt"),
                Written.Select(w => $"{w.Key}: {w.Value:N0} bytes").Append($"total: {Written.Values.Sum():N0} bytes"));
        }
        Assert.True(written <= Allowance, $"the test wrote {written:N0} bytes to disk, its allowance is {Allowance:N0}");
    }
}
