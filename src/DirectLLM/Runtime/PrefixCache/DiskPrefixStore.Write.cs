using System.Diagnostics;
using System.Security.Cryptography;
using DirectLLM.Model;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

// DiskPrefixStore: the write queue, the writer thread and the files it writes.
internal sealed partial class DiskPrefixStore
{
    /// <summary>Queues a write; a job beyond <paramref name="maxQueuedBytes"/> of held memory is dropped (T4's bound).</summary>
    public bool Enqueue(DiskWriteJob job, long maxQueuedBytes = long.MaxValue)
    {
        lock (_jobs)
        {
            if (_stopping || _queuedBytes + job.HeldBytes > maxQueuedBytes)
            {
                return false;
            }
            _jobs.Add(job);
            _queuedBytes += job.HeldBytes;
            Monitor.PulseAll(_jobs);
        }
        return true;
    }

    /// <summary>Jobs queued and not yet written.</summary>
    public int Pending
    {
        get
        {
            lock (_jobs)
            {
                return _jobs.Count + (_writing ? 1 : 0);
            }
        }
    }

    /// <summary>Waits until the queue is empty (delays ignored when <paramref name="now"/>) or the timeout passes.</summary>
    public bool Drain(TimeSpan timeout, bool now = false)
    {
        var sw = Stopwatch.StartNew();
        lock (_jobs)
        {
            _drainNow |= now;
            Monitor.PulseAll(_jobs);
            while (_jobs.Count > 0 || _writing)
            {
                TimeSpan left = timeout - sw.Elapsed;
                if (left <= TimeSpan.Zero)
                {
                    _drainNow = false;
                    return false;
                }
                Monitor.Wait(_jobs, left);
            }
            _drainNow = false;
        }
        return true;
    }

    private void WriterLoop()
    {
        DiskFiles.BackgroundMode();
        _ready.Wait();
        while (true)
        {
            DiskWriteJob job;
            lock (_jobs)
            {
                while (true)
                {
                    if (_abort || (_stopping && _jobs.Count == 0))
                    {
                        Monitor.PulseAll(_jobs);
                        return;
                    }
                    if (_jobs.Count > 0)
                    {
                        DiskWriteJob first = _jobs.MinBy(j => j.NotBefore)!;
                        TimeSpan wait = first.NotBefore - Time.GetUtcNow();
                        if (wait <= TimeSpan.Zero || _stopping || _drainNow)
                        {
                            job = first;
                            _jobs.Remove(first);
                            _queuedBytes -= first.HeldBytes;
                            _writing = true;
                            break;
                        }
                        Monitor.Wait(_jobs, wait < TimeSpan.FromSeconds(1) ? wait : TimeSpan.FromSeconds(1));
                        continue;
                    }
                    Monitor.Wait(_jobs);
                }
            }
            long written = 0;
            try
            {
                written = Write(job);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
            {
                _warn($"prefix-cache: writing {job.Length} tokens to disk failed ({e.Message})");
            }
            finally
            {
                try
                {
                    job.Done?.Invoke(written);
                }
                finally
                {
                    lock (_jobs)
                    {
                        _writing = false;
                        Monitor.PulseAll(_jobs);
                    }
                }
            }
        }
    }

    /// <summary>The disk-write admission (length, gain) of docs/design-prefix-cache.md, "Write triggers";
    /// pure.</summary>
    public static bool Admits(int length, long bytes, double prefillRate, double diskRate, DiskTierOptions o,
        out string? refusal)
    {
        refusal = null;
        if (length < o.MinDiskTokens)
        {
            refusal = $"under {o.MinDiskTokens} tokens";
            return false;
        }
        double gain = PrefixScore.Prefill(length, prefillRate) - PrefixScore.Transfer(bytes, diskRate);
        if (gain < o.MinDiskGainSeconds)
        {
            refusal = $"a restore would save {gain:F1} s";
            return false;
        }
        return true;
    }

    /// <summary>Writes a job's new extents and anchors (skipping what the folder holds) and returns the bytes written.</summary>
    internal long Write(DiskWriteJob job)
    {
        var sw = Stopwatch.StartNew();
        bool draft = job.Draft is { } d && job.DraftLayouts is { Length: > 0 } && d.Length >= job.Length;
        KvRowLayout[]? draftLayouts = draft ? job.DraftLayouts : null;
        long blockBytes = DiskFormat.Pad(DiskFormat.BlockBytes(job.Layouts, draftLayouts));
        int blocks = (job.Length + DiskFormat.BlockTokens - 1) / DiskFormat.BlockTokens;
        long estimate = blocks * blockBytes + job.Anchors.Sum(a => a.States.Sum(s => 4L * (s?.Length ?? 0)));
        if (!Admits(job.Length, estimate, job.PrefillTokensPerSecond, ReadBytesPerSecond ?? 1e9, Options, out string? refusal))
        {
            return 0;
        }
        // Where this chain's whole blocks already on disk end; the tail block is rewritten as part of the new extents.
        (int covered, HashSet<DiskNode> extended) = Covered(job);
        int alignedEnd = job.Length / DiskFormat.BlockTokens * DiskFormat.BlockTokens;
        bool tailOnDisk = job.Length == alignedEnd ? covered >= job.Length : Has(DiskNodeKind.Extent, job.EndHash);
        var anchors = job.Anchors.Where(a => a.Position <= job.Length && a.Position > 0 && !Has(DiskNodeKind.Anchor, a.Hash)).ToList();
        if (tailOnDisk)
        {
            lock (_sync)
            {
                // The new anchors stand on it.
                if (_byBlock.TryGetValue(job.EndHash, out DiskNode? tail))
                {
                    extended.Add(tail);
                }
            }
        }
        if ((covered >= alignedEnd && tailOnDisk) && anchors.Count == 0)
        {
            return 0;
        }
        int perExtent = (int)Math.Clamp(DiskFormat.MaxExtentBytes / Math.Max(1, blockBytes), 1, DiskFormat.MaxExtentBlocks);
        int newBlocks = tailOnDisk ? 0 : blocks - covered / DiskFormat.BlockTokens;
        long need = newBlocks * blockBytes + (newBlocks + perExtent - 1) / perExtent * (long)DiskFormat.Page +
                    anchors.Sum(a => DiskFormat.Pad(a.States.Sum(s => 4L * (s?.Length ?? 0))) + DiskFormat.Page);
        DateOnly day = Today;
        bool exempt = job.Trigger == DiskTriggers.StableHead && !Options.HardWriteCap;
        if (!Ledger.TryReserve(need, WriteCapBytes, day, exempt, out refusal))
        {
            _log($"prefix-cache: not written to disk ({job.Length} tokens): {refusal}");
            return 0;
        }
        long written = 0, spent = 0;
        int files = 0;
        try
        {
            if (!MakeRoom(need, extended, out refusal))
            {
                _log($"prefix-cache: not written to disk ({job.Length} tokens): {refusal}");
                return 0;
            }
            if (!tailOnDisk)
            {
                for (int first = covered; first < job.Length && !_abort; first += perExtent * DiskFormat.BlockTokens)
                {
                    int end = Math.Min(job.Length, first + perExtent * DiskFormat.BlockTokens);
                    written += WriteExtent(job, first, end, draftLayouts, ref spent);
                    files++;
                }
            }
            int previousPosition = 0;
            foreach (var a in anchors.OrderBy(a => a.Position))
            {
                if (_abort)
                {
                    break;
                }
                written += WriteAnchor(job, a.Position, a.Hash, a.States,
                    (a.Position - previousPosition) / Math.Max(1, job.PrefillTokensPerSecond), ref spent);
                previousPosition = a.Position;
                files++;
            }
        }
        finally
        {
            Ledger.Settle(spent - need, day);
        }
        if (written > 0)
        {
            string why = job.Trigger switch
            {
                DiskTriggers.StableHead => "stable head",
                DiskTriggers.SeenTwice => "seen twice",
                DiskTriggers.ReturnedTo => "returned to",
                DiskTriggers.Evicted => "evicted from RAM",
                DiskTriggers.Unload => "unload",
                _ => job.Trigger.ToString(),
            };
            _log($"prefix-cache: wrote {job.Length} tokens to disk ({MiB(written)} in {files} {(files == 1 ? "file" : "files")}, " +
                 $"{sw.Elapsed.TotalSeconds:F2} s): {why}");
        }
        return written;
    }

    /// <summary>How far the job's chain has whole blocks on disk from position 0, and the extents that hold them.</summary>
    private (int End, HashSet<DiskNode> Extents) Covered(DiskWriteJob job)
    {
        var extents = new HashSet<DiskNode>();
        lock (_sync)
        {
            int pos = 0;
            UInt128 h = job.Root;
            while (pos + DiskFormat.BlockTokens <= job.Length && _byParent.TryGetValue(h, out List<DiskNode>? list))
            {
                int best = 0;
                DiskNode? extent = null;
                foreach (DiskNode e in list.Where(e => e.First == pos))
                {
                    (int full, _) = Match(e, job.HashAt, job.Length);
                    if (full > best)
                    {
                        (best, extent) = (full, e);
                    }
                }
                if (extent is null)
                {
                    break;
                }
                extents.Add(extent);
                pos += best * DiskFormat.BlockTokens;
                h = job.HashAt(pos);
            }
            return (pos, extents);
        }
    }

    private long WriteExtent(DiskWriteJob job, int first, int end, KvRowLayout[]? draftLayouts, ref long spent)
    {
        int count = (end - first + DiskFormat.BlockTokens - 1) / DiskFormat.BlockTokens;
        int lastTokens = end - (first + (count - 1) * DiskFormat.BlockTokens);
        var hashes = new UInt128[count];
        for (int i = 0; i < count; i++)
        {
            hashes[i] = job.HashAt(Math.Min(end, first + (i + 1) * DiskFormat.BlockTokens));
        }
        var header = new ExtentHeader(IdentityBits, first, count, lastTokens, job.HashAt(first), draftLayouts is null ? 0 : job.Length,
            job.Layouts, draftLayouts, hashes, new ulong[count], job.HasMedia);
        string final = Path.Combine(Folder, DiskNode.PathOf(DiskNodeKind.Extent, header.EndHash));
        long mainBytes = DiskFormat.BlockBytes(job.Layouts, null);
        long fileBytes = WriteFile(final, header.FileBytes, (h, buffer) =>
        {
            for (int i = 0; i < count; i++)
            {
                Span<byte> block = buffer.Get(header.PaddedBlockBytes);
                block.Clear();
                int start = first + i * DiskFormat.BlockTokens;
                int rows = header.TokensOf(i);
                DiskFormat.PackBlock(job.Main.Layers, job.Layouts, start, rows, block[..(int)mainBytes]);
                if (draftLayouts is not null)
                {
                    DiskFormat.PackBlock(job.Draft!.Layers, draftLayouts, start, rows, block[(int)mainBytes..(int)header.BlockBytes]);
                }
                header.BlockChecksums[i] = DiskFormat.Checksum(block[..(int)header.BlockBytes]);
                RandomAccess.Write(h, block, header.OffsetOf(i));
            }
            byte[] encoded = header.Encode();
            Span<byte> hb = buffer.Get(encoded.Length);
            encoded.CopyTo(hb);
            RandomAccess.Write(h, hb, 0);
        }, ref spent);
        if (fileBytes < 0)
        {
            return 0;
        }
        DateTimeOffset now = Time.GetUtcNow();
        Added(new DiskNode
        {
            Kind = DiskNodeKind.Extent,
            Name = header.EndHash,
            Parent = header.Parent,
            First = first,
            End = end,
            Bytes = header.FileBytes,
            BlockBytes = header.PaddedBlockBytes,
            Saved = (end - first) / Math.Max(1, job.PrefillTokensPerSecond),
            Uses = UseCount.First(now),
            Created = now,
            Blocks = hashes,
        });
        return fileBytes;
    }

    private long WriteAnchor(DiskWriteJob job, int position, UInt128 hash, float[]?[] states, double saved,
        ref long spent)
    {
        int[] index = Enumerable.Range(0, states.Length).Where(i => states[i] is not null).ToArray();
        long[] floats = index.Select(i => (long)states[i]!.Length).ToArray();
        var probe = new AnchorHeader(IdentityBits, position, hash, index, floats, 0);
        long stateBytes = probe.StateBytes;
        string final = Path.Combine(Folder, DiskNode.PathOf(DiskNodeKind.Anchor, hash));
        long fileBytes = WriteFile(final, probe.FileBytes, (h, buffer) =>
        {
            Span<byte> data = buffer.Get(DiskFormat.Pad(stateBytes));
            data.Clear();
            int at = 0;
            foreach (int i in index)
            {
                ReadOnlySpan<byte> s = System.Runtime.InteropServices.MemoryMarshal.AsBytes(states[i].AsSpan());
                s.CopyTo(data[at..]);
                at += s.Length;
            }
            ulong sum = DiskFormat.Checksum(data[..(int)stateBytes]);
            RandomAccess.Write(h, data, probe.HeaderBytes);
            byte[] encoded = (probe with { StatesChecksum = sum }).Encode();
            Span<byte> hb = buffer.Get(encoded.Length);
            encoded.CopyTo(hb);
            RandomAccess.Write(h, hb, 0);
        }, ref spent);
        if (fileBytes < 0)
        {
            return 0;
        }
        DateTimeOffset now = Time.GetUtcNow();
        Added(new DiskNode
        {
            Kind = DiskNodeKind.Anchor,
            Name = hash,
            First = position,
            End = position,
            Bytes = probe.FileBytes,
            Saved = Math.Max(saved, 1e-3),
            Uses = UseCount.First(now),
            Created = now,
        });
        return fileBytes;
    }

    /// <summary>Writes a file through <c>name.tmp</c> (unbuffered), flushes it and renames it; returns its length, or -1
    /// when another process named it first (same name, same content: the temporary file is deleted). Adds to
    /// <paramref name="spent"/> what went to the drive, a file that was given up included.</summary>
    private long WriteFile(string final, long length, Action<SafeFileHandle, DiskFiles.Buffer> fill, ref long spent)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(final)!);
        if (File.Exists(final))
        {
            return -1;
        }
        string tmp = $"{final}.{Environment.ProcessId}-{RandomNumberGenerator.GetHexString(6, lowercase: true)}.tmp";
        try
        {
            using (var buffer = new DiskFiles.Buffer())
            using (SafeFileHandle h = DiskFiles.CreateWrite(tmp, length))
            {
                spent += length;
                Interlocked.Add(ref _bytesWritten, length);
                fill(h, buffer);
                DiskFiles.Flush(h);
            }
            try
            {
                File.Move(tmp, final, overwrite: false);
            }
            catch (IOException) when (File.Exists(final))
            {
                TryDelete(tmp);
                return -1;
            }
            return length;
        }
        catch
        {
            TryDelete(tmp);
            throw;
        }
    }

    private void Added(DiskNode n)
    {
        lock (_sync)
        {
            if (_index.Nodes.ContainsKey(n.Key))
            {
                return;
            }
            _index.Nodes[n.Key] = n;
            AddToMaps(n);
        }
        AppendJournal(DiskIndex.EncodeAdd(n));
        if (_journal is { } j && j.Length > Options.CompactJournalBytes)
        {
            using GcLock? gc = GcLock.TryTake(Root);
            if (gc is not null)
            {
                Compact(Journals(Folder));
            }
        }
    }
}
