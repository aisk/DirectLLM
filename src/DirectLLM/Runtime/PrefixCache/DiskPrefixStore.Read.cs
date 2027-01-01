using System.Diagnostics;
using DirectLLM.Model;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>Takes the rows of one extent, per layer of the conversation and of its draft head (null: not there), in the order
/// of their positions. They are overwritten after the call.</summary>
internal delegate void DiskRowSink(KvLayerState[] main, KvLayerState[]? draft);

// DiskPrefixStore: the reads of a restore: extents and anchors, checked block by block.
internal sealed partial class DiskPrefixStore
{
    /// <summary>Reads the files of <paramref name="target"/> (docs/design-prefix-cache.md, "Restore from disk"): the
    /// anchor first on a hybrid model, then the extents in chain order, checking every header and block, until
    /// <paramref name="deadlineSeconds"/> of reading. Each extent's checked rows go to <paramref name="load"/> before the next
    /// one is read, so host memory holds at most two of them. A failure or the deadline shortens the restore: a KV-only model
    /// keeps every whole block read; a hybrid one falls back to the highest of <paramref name="fallbacks"/> (lower anchors) whose
    /// rows arrived, else nothing. A bad file is deleted. <paramref name="ct"/> ends the read with an exception.</summary>
    public DiskReadResult Read(DiskCandidate target, IReadOnlyList<DiskCandidate> fallbacks, KvRowLayout[] layouts,
        KvRowLayout[]? draftLayouts, double deadlineSeconds, DiskRowSink load, CancellationToken ct = default)
    {
        var sw = new Stopwatch(); // stands still while rows load
        sw.Start();
        bool recurrent = target.Anchor is not null;
        var result = new DiskReadResult();
        DiskFormat.Assembly? main = null, draft = null;
        using var buffer = new DiskFiles.Buffer();
        float[]?[]? states = null;
        if (recurrent)
        {
            states = ReadAnchor(target.Anchor!, layouts, buffer, result);
        }
        bool stop = recurrent && states is null && fallbacks.Count == 0;
        bool draftOk = draftLayouts is { Length: > 0 };
        var used = new List<DiskNode>();
        var failed = new HashSet<DiskNode>();

        // Reads the rows [from, to) of the pieces (rows below from were read already and are skipped by whole blocks);
        // returns the end of the rows read contiguously from 0, from when nothing more arrived.
        int ReadPieces(IReadOnlyList<(DiskNode Extent, int Blocks)> pieces, int from, int to)
        {
            int reached = from;
            foreach ((DiskNode extent, int blocks) in pieces)
            {
                if (stop)
                {
                    break;
                }
                int pieceEnd = Math.Min(extent.First + blocks * DiskFormat.BlockTokens, extent.End);
                if (pieceEnd <= from)
                {
                    continue;
                }
                if (failed.Contains(extent))
                {
                    break;
                }
                bool ended = false;
                int arrived = reached;
                try
                {
                    using SafeFileHandle h = DiskFiles.OpenRead(Path.Combine(Folder, extent.RelativePath));
                    long length = RandomAccess.GetLength(h);
                    ExtentHeader x = ExtentHeader.Decode(ReadHeader(h, buffer, DiskNodeKind.Extent, length), length);
                    if (x.Identity != IdentityBits || x.First != extent.First || x.EndHash != extent.Name)
                    {
                        throw new InvalidDataException("identity or name");
                    }
                    if (!x.Layers.SequenceEqual(layouts))
                    {
                        throw new InvalidDataException("another layer layout");
                    }
                    draftOk &= x.DraftLayers is not null && draftLayouts is not null && x.DraftLayers.SequenceEqual(draftLayouts);
                    long mainBytes = DiskFormat.BlockBytes(x.Layers, null);
                    int whole = Math.Max(0, from - x.First) / DiskFormat.BlockTokens;
                    int first = x.First + whole * DiskFormat.BlockTokens, end = Math.Min(pieceEnd, to);
                    main = new DiskFormat.Assembly(layouts, first, end, main);
                    draft = draftOk ? new DiskFormat.Assembly(draftLayouts!, first, end, draft) : null;
                    for (int i = whole; i < blocks; i++)
                    {
                        ct.ThrowIfCancellationRequested();
                        int start = x.First + i * DiskFormat.BlockTokens;
                        int rows = Math.Min(x.TokensOf(i), to - start);
                        if (rows <= 0)
                        {
                            break;
                        }
                        Span<byte> block = buffer.Get(x.PaddedBlockBytes);
                        DiskFiles.ReadExactly(h, block, x.OffsetOf(i));
                        result.Bytes += block.Length;
                        if (DiskFormat.Checksum(block[..(int)x.BlockBytes]) != x.BlockChecksums[i])
                        {
                            throw new InvalidDataException($"block {i} checksum");
                        }
                        DiskFormat.UnpackBlock(block[..(int)mainBytes], x.Layers, main, start, rows);
                        if (draftOk)
                        {
                            DiskFormat.UnpackBlock(block[(int)mainBytes..(int)x.BlockBytes], x.DraftLayers!, draft!, start, rows);
                        }
                        arrived = start + rows;
                        if (sw.Elapsed.TotalSeconds > deadlineSeconds && arrived < to)
                        {
                            result.Deadline = true;
                            stop = true;
                            break;
                        }
                    }
                    used.Add(extent);
                }
                catch (Exception e) when (e is IOException or InvalidDataException or EndOfStreamException or UnauthorizedAccessException)
                {
                    failed.Add(extent);
                    Invalid(extent, e is FileNotFoundException or DirectoryNotFoundException ? "missing" : e.Message, result);
                    ended = true;
                }
                if (arrived > reached)
                {
                    sw.Stop();
                    load(main!.States(arrived), draft?.States(arrived));
                    LoadedForTest?.Invoke(arrived);
                    sw.Start();
                    reached = arrived;
                }
                if (ended)
                {
                    break;
                }
            }
            return reached;
        }

        int reached = ReadPieces(target.Pieces, 0, target.Position);
        result.Seconds = sw.Elapsed.TotalSeconds;
        if (!recurrent)
        {
            result.Position = reached;
        }
        else if (states is not null && reached >= target.Position)
        {
            (result.Position, result.States, result.Anchor) = (target.Position, states, target.Anchor);
        }
        else if (!result.Deadline || sw.Elapsed.TotalSeconds <= deadlineSeconds * 1.5)
        {
            // A lower anchor: one the rows read cover, or one past them whose own pieces (another branch of the
            // prefix tree, such as a shorter conversation's tail) supply the missing rows within the deadline.
            foreach (DiskCandidate f in fallbacks.OrderByDescending(f => f.Position))
            {
                if (f.Position > reached)
                {
                    if (result.Deadline)
                    {
                        continue;
                    }
                    reached = Math.Max(reached, ReadPieces(f.Pieces, reached, f.Position));
                    if (reached < f.Position)
                    {
                        continue;
                    }
                }
                if (ReadAnchor(f.Anchor!, layouts, buffer, result) is { } s)
                {
                    (result.Position, result.States, result.Anchor) = (f.Position, s, f.Anchor);
                    break;
                }
            }
        }
        result.Rows = reached;
        result.HasDraft = draftOk && result.Position > 0;
        result.Seconds = sw.Elapsed.TotalSeconds;
        if (result.Position > 0)
        {
            Hits++;
            DateTimeOffset now = Time.GetUtcNow();
            IEnumerable<DiskNode> touched = used.Where(e => e.First < result.Position);
            if (result.Anchor is not null)
            {
                touched = touched.Append(result.Anchor);
            }
            foreach (DiskNode n in touched.ToList())
            {
                lock (_sync)
                {
                    n.Uses = PrefixScore.Use(n.Uses, now, PrefixScore.DiskHalfLife);
                    n.Hits++;
                }
                AppendJournal(DiskIndex.EncodeUse(n));
            }
            if (result.Seconds > 0.05 && result.Bytes > (64L << 20))
            {
                double rate = result.Bytes / result.Seconds;
                ReadBytesPerSecond = ReadBytesPerSecond is { } r ? 0.7 * r + 0.3 * rate : rate;
            }
        }
        else
        {
            Misses++;
        }
        return result;
    }

    /// <summary>Called with the end of every range of rows that was loaded (tests).</summary>
    internal Action<int>? LoadedForTest { get; set; }

    private float[]?[]? ReadAnchor(DiskNode anchor, KvRowLayout[] layouts, DiskFiles.Buffer buffer, DiskReadResult result)
    {
        try
        {
            using SafeFileHandle h = DiskFiles.OpenRead(Path.Combine(Folder, anchor.RelativePath));
            long length = RandomAccess.GetLength(h);
            AnchorHeader a = AnchorHeader.Decode(ReadHeader(h, buffer, DiskNodeKind.Anchor, length), length);
            if (a.Identity != IdentityBits || a.Hash != anchor.Name || a.Position != anchor.First)
            {
                throw new InvalidDataException("identity or name");
            }
            var expected = Enumerable.Range(0, layouts.Length).Where(i => layouts[i].Kind == KvLayerKind.Recurrent).ToArray();
            if (!a.LayerIndex.SequenceEqual(expected) ||
                expected.Select(i => layouts[i].StateFloats).Zip(a.Floats).Any(p => p.First != p.Second))
            {
                throw new InvalidDataException("another state layout");
            }
            Span<byte> data = buffer.Get(DiskFormat.Pad(a.StateBytes));
            DiskFiles.ReadExactly(h, data, a.HeaderBytes);
            result.Bytes += data.Length;
            ReadOnlySpan<byte> payload = data[..(int)a.StateBytes];
            if (DiskFormat.Checksum(payload) != a.StatesChecksum)
            {
                throw new InvalidDataException("states checksum");
            }
            var states = new float[]?[layouts.Length];
            int at = 0;
            for (int k = 0; k < expected.Length; k++)
            {
                var s = new float[a.Floats[k]];
                payload.Slice(at, s.Length * 4).CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(s.AsSpan()));
                at += s.Length * 4;
                states[expected[k]] = s;
            }
            return states;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or EndOfStreamException or UnauthorizedAccessException)
        {
            Invalid(anchor, e is FileNotFoundException or DirectoryNotFoundException ? "missing" : e.Message, result);
            return null;
        }
    }

    /// <summary>A file that failed a check: deleted (when it exists), dropped from the index, logged.</summary>
    private void Invalid(DiskNode n, string problem, DiskReadResult result)
    {
        result.Problem ??= $"{Path.GetFileName(n.RelativePath)}: {problem}";
        _log($"prefix-cache: evicted 1 file from disk ({n.End - n.First} tokens, {n.Bytes >> 20} MiB): invalid ({problem})");
        TryDelete(Path.Combine(Folder, n.RelativePath));
        lock (_sync)
        {
            if (_index.Nodes.ContainsKey(n.Key))
            {
                RemoveNode(n);
            }
        }
    }
}
