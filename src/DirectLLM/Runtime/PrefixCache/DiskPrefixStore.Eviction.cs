using System.Globalization;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

// DiskPrefixStore: making room under the budget, clearing, and measuring the volume's read rate.
internal sealed partial class DiskPrefixStore
{
    /// <summary>Makes room for <paramref name="bytes"/> more (docs/design-prefix-cache-tiers.md 5.5): under
    /// <c>gc.lock</c>, files unused for <see cref="DiskTierOptions.MaxAgeDays"/> go, then by the score over every model's
    /// files until the folder fits its budget and the volume keeps its free-space floor. False when it cannot (the
    /// lock is held elsewhere and there is no room, or nothing is left to evict).</summary>
    public bool MakeRoom(long bytes)
    {
        using GcLock? gc = GcLock.TryTake(Root);
        long total = FolderBytes(Root);
        (long free, long size) = VolumeProbe.Space(Root);
        long floor = Math.Max(Options.FreeSpaceFloor, size / 20);
        long need = Math.Max(total + bytes - BudgetBytes, size > 0 ? floor - (free - bytes) : 0);
        DateTimeOffset now = Time.GetUtcNow();
        if (gc is null)
        {
            return need <= 0;
        }
        var evicted = new List<(DiskNode Node, string Folder, bool Own)>();
        lock (_sync)
        {
            foreach (DiskNode n in _index.Nodes.Values.Where(n => now - n.Uses.Last > TimeSpan.FromDays(Options.MaxAgeDays)).ToList())
            {
                evicted.Add((n, Folder, true));
                RemoveNode(n);
            }
        }
        Delete(evicted, "unused for " + Options.MaxAgeDays.ToString(CultureInfo.InvariantCulture) + " days");
        need -= evicted.Sum(e => e.Node.Bytes);
        if (need <= 0)
        {
            return true;
        }
        // Every identity folder's nodes, scored together: saved is in seconds, so models compare.
        var all = new List<(DiskNode Node, string Folder, bool Own)>();
        lock (_sync)
        {
            all.AddRange(_index.Nodes.Values.Select(n => (n, Folder, true)));
        }
        foreach (string dir in Directory.EnumerateDirectories(Root).Where(d => !string.Equals(d, Folder, StringComparison.OrdinalIgnoreCase)))
        {
            DiskIndex other = DiskIndex.Load(Path.Combine(dir, DiskIndex.IndexFile), out _);
            foreach (string j in Journals(dir))
            {
                other.ApplyJournal(j);
            }
            Reconcile(other, dir, now, null);
            all.AddRange(other.Nodes.Values.Select(n => (n, dir, false)));
        }
        var views = new ScoreView[all.Count];
        var byBlock = new Dictionary<(string, UInt128), int>();
        for (int i = 0; i < all.Count; i++)
        {
            foreach (UInt128 b in all[i].Node.Blocks)
            {
                byBlock.TryAdd((all[i].Folder, b), i);
            }
        }
        for (int i = 0; i < all.Count; i++)
        {
            DiskNode n = all[i].Node;
            UInt128 parentHash = n.Kind == DiskNodeKind.Extent ? n.Parent : n.Name;
            int parent = byBlock.TryGetValue((all[i].Folder, parentHash), out int p) && p != i ? p : -1;
            views[i] = new ScoreView(n.Uses, n.Saved, n.Bytes, parent);
        }
        List<int> order = PrefixScore.EvictionOrder(views, now, PrefixScore.DiskHalfLife, need);
        var gone = order.Select(i => all[i]).ToList();
        lock (_sync)
        {
            foreach (var g in gone.Where(g => g.Own))
            {
                if (_index.Nodes.ContainsKey(g.Node.Key))
                {
                    RemoveNode(g.Node);
                }
            }
        }
        string reason = total + bytes > BudgetBytes ? "over budget" : "low disk space";
        Delete(gone, reason);
        return gone.Sum(g => g.Node.Bytes) >= need;
    }

    private void Delete(List<(DiskNode Node, string Folder, bool Own)> nodes, string reason)
    {
        if (nodes.Count == 0)
        {
            return;
        }
        foreach (var (node, folder, _) in nodes)
        {
            TryDelete(Path.Combine(folder, node.RelativePath));
        }
        _log($"prefix-cache: evicted {nodes.Count} {(nodes.Count == 1 ? "file" : "files")} from disk " +
             $"({nodes.Where(n => n.Node.Kind == DiskNodeKind.Extent).Sum(n => (long)(n.Node.End - n.Node.First))} tokens, " +
             $"{MiB(nodes.Sum(n => n.Node.Bytes))}): {reason}");
    }

    /// <summary>Bytes of every data file in the cache folder (all models).</summary>
    public static long FolderBytes(string root)
    {
        long total = 0;
        if (!Directory.Exists(root))
        {
            return 0;
        }
        foreach (string f in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            try
            {
                total += new FileInfo(f).Length;
            }
            catch (IOException)
            {
            }
        }
        return total;
    }

    /// <summary>Deletes this model's files (Clear in Settings, <c>dllm cache clear</c> for a running engine).</summary>
    public void Clear()
    {
        Drain(TimeSpan.FromSeconds(10), now: true);
        using GcLock gc = GcLock.Take(Root, TimeSpan.FromSeconds(10));
        lock (_sync)
        {
            foreach (DiskNode n in _index.Nodes.Values.ToList())
            {
                TryDelete(Path.Combine(Folder, n.RelativePath));
            }
            _index = new DiskIndex();
            RebuildMaps();
        }
        Compact(Journals(Folder));
    }

    /// <summary>Measures the folder's read rate in the background when it is unknown (docs/design-prefix-cache-tiers.md 9.2).</summary>
    public void MeasureIfUnknown()
    {
        if (ReadBytesPerSecond is not null || _measure is not null)
        {
            return;
        }
        _measure = Task.Run(() =>
        {
            try
            {
                double rate = Measure(Root, calibrationDirectory: Options.CalibrationDirectory);
                if (rate > 0)
                {
                    // Only while it is unknown: a restore may have timed a read meanwhile.
                    Interlocked.CompareExchange(ref _readRate, rate, double.NaN);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        });
    }

    /// <summary>The sequential read rate of the volume holding <paramref name="root"/>: the per-volume calibration when
    /// cached, else <see cref="CostCalibration.MeasureSsd"/> on the largest data file of 64 MiB or more, else on a 256 MiB
    /// scratch file written there and deleted. Cached per volume.</summary>
    public static double Measure(string root, bool useCache = true, string? calibrationDirectory = null)
    {
        string volume = CostModel.VolumeOf(root);
        if (useCache && CostCalibration.TryLoadSsd(volume, calibrationDirectory) is { } cached)
        {
            return cached.Sequential;
        }
        Directory.CreateDirectory(root);
        string? largest = Directory.EnumerateFiles(root, "*.kvx", SearchOption.AllDirectories)
            .Select(f => new FileInfo(f)).Where(f => f.Length >= (64L << 20)).MaxBy(f => f.Length)?.FullName;
        string? scratch = null;
        try
        {
            if (largest is null)
            {
                scratch = Path.Combine(root, $"measure-{Environment.ProcessId}.tmp");
                WriteScratch(scratch, 256L << 20);
            }
            (double seq, double rnd, bool unbuffered) = CostCalibration.MeasureSsd(largest ?? scratch!);
            if (double.IsFinite(seq) && seq > 1e6 && unbuffered)
            {
                CostCalibration.SaveSsd(new SsdCalibration(volume, CostModel.VolumeRoot(root), seq,
                    double.IsFinite(rnd) ? rnd : seq, unbuffered, DateTime.UtcNow), calibrationDirectory);
            }
            return seq;
        }
        finally
        {
            if (scratch is not null)
            {
                TryDelete(scratch);
            }
        }
    }

    private static void WriteScratch(string path, long bytes)
    {
        using SafeFileHandle h = DiskFiles.CreateWrite(path, bytes);
        using var buffer = new DiskFiles.Buffer();
        Span<byte> chunk = buffer.Get(8 << 20);
        new Random(1).NextBytes(chunk);
        for (long o = 0; o < bytes; o += chunk.Length)
        {
            RandomAccess.Write(h, chunk, o);
        }
        DiskFiles.Flush(h);
    }
}
