using System.Buffers.Binary;
using System.Diagnostics;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The cache folder's count of the bytes written on the current UTC day (docs/design-prefix-cache.md,
/// "Daily write cap"): one small file that every process on the folder updates under an exclusive open, so the count
/// survives a restart and the processes share it. When the count is not known, writes under the cap wait rather than
/// go through: a missing file is counted again from the day's files, a damaged one makes the day count as full, and one
/// that cannot be opened refuses the write at hand. Never throws for the file's sake. Thread-safe.</summary>
internal sealed class DiskWriteLedger(string root, Action<string> warn)
{
    public const string FileName = "writes.bin";

    private const int Version = 1, RecordBytes = 32;

    private static ReadOnlySpan<byte> Magic => "DLPW"u8;

    /// <summary>A day's count. <see cref="Full"/>: the real count was lost, so the day takes no more capped
    /// writes.</summary>
    private readonly record struct Record(DateOnly Day, long Bytes, bool Full);

    private readonly object _sync = new();
    private readonly string _path = Path.Combine(root, FileName);
    private Record _last;

    // What could not be recorded while the file was held elsewhere; added at the next update.
    private DateOnly _pendingDay;
    private long _pending;
    private bool _warned;

    /// <summary>How long an update waits for a process that holds the file.</summary>
    public TimeSpan Timeout { get; init; } = TimeSpan.FromMilliseconds(250);

    /// <summary>Counts <paramref name="bytes"/> that are about to be written, when the day's total then stays within
    /// <paramref name="cap"/>; else false with the reason and nothing counted. <paramref name="exempt"/>: counted and
    /// never refused.</summary>
    public bool TryReserve(long bytes, long cap, DateOnly today, bool exempt, out string? refusal)
    {
        lock (_sync)
        {
            string? reason = null;
            bool updated = Update(today, r =>
            {
                if (!exempt && r.Full)
                {
                    reason = $"the day counts as full, since {_path} was damaged";
                    return r;
                }
                if (!exempt && (bytes > cap || r.Bytes > cap - bytes))
                {
                    reason = $"the day's write cap of {DiskPrefixStore.MiB(cap)} is reached ({DiskPrefixStore.MiB(r.Bytes)} " +
                             $"written today, {DiskPrefixStore.MiB(bytes)} more needed)";
                    return r;
                }
                return r with { Bytes = r.Bytes + bytes };
            });
            if (!updated)
            {
                if (exempt)
                {
                    Defer(today, bytes);
                }
                else
                {
                    reason = $"the day's write count in {_path} cannot be updated";
                }
            }
            refusal = reason;
            return reason is null;
        }
    }

    /// <summary>Corrects a reservation made on <paramref name="day"/> by <paramref name="delta"/> bytes; nothing when
    /// the file counts another day by now.</summary>
    public void Settle(long delta, DateOnly day)
    {
        if (delta == 0)
        {
            return;
        }
        lock (_sync)
        {
            if (!Update(null, r => r.Day == day ? r with { Bytes = Math.Max(0, r.Bytes + delta) } : r))
            {
                Defer(day, delta);
            }
        }
    }

    /// <summary>Records what an earlier update could not (at close).</summary>
    public void Flush()
    {
        lock (_sync)
        {
            if (_pending != 0)
            {
                Update(null, r => r);
            }
        }
    }

    /// <summary>The bytes counted today, by every process on the folder; the last count this one saw when the file
    /// cannot be read.</summary>
    public long WrittenOn(DateOnly today)
    {
        lock (_sync)
        {
            try
            {
                using var f = new FileStream(_path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                if (Read(f) is { } r)
                {
                    _last = r;
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
            return Math.Max(0, (_last.Day >= today ? _last.Bytes : 0) + (_pendingDay >= today ? _pending : 0));
        }
    }

    /// <summary>Reads the record, rolls it to <paramref name="today"/> (null: leaves its day), adds what is pending,
    /// applies <paramref name="change"/> and writes the result, all under an exclusive open. False when the file could
    /// not be opened or written.</summary>
    private bool Update(DateOnly? today, Func<Record, Record> change)
    {
        try
        {
            using FileStream? f = OpenExclusive();
            if (f is null)
            {
                Warn($"prefix-cache: {_path} cannot be updated (another program holds it)");
                return false;
            }
            bool missing = f.Length == 0;
            Record? read = missing ? null : Read(f);
            Record r = read ?? Recount(missing, today ?? _last.Day);
            if (today is { } day && r.Day != day)
            {
                // The next day in the file: another writer passed midnight since this one read the clock, and the count
                // goes on under that day. A day further ahead: the clock was set back, and the count stays under the
                // clock's day, or the cap would bind until that day comes.
                r = r.Day < day ? new Record(day, 0, false) : r.Day == day.AddDays(1) ? r : r with { Day = day };
            }
            if (_pending != 0 && _pendingDay == r.Day)
            {
                r = r with { Bytes = Math.Max(0, r.Bytes + _pending) };
            }
            r = change(r);
            if (r != read)
            {
                Write(f, r);
            }
            (_last, _pending, _warned) = (r, 0, false);
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Warn($"prefix-cache: {_path} cannot be updated ({e.Message})");
            return false;
        }
    }

    private FileStream? OpenExclusive()
    {
        var sw = Stopwatch.StartNew();
        while (true)
        {
            try
            {
                return new FileStream(_path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, bufferSize: 0);
            }
            catch (IOException e) when ((e.HResult & 0xFFFF) is 32 or 33) // sharing or lock violation
            {
                if (sw.Elapsed > Timeout)
                {
                    return null;
                }
                Thread.Sleep(5);
            }
        }
    }

    /// <summary>The day's record after the file was lost: what the folder still holds of the files created that day
    /// (evicted ones are not seen). A file that was there and is damaged also makes the day count as full.</summary>
    private Record Recount(bool missing, DateOnly day)
    {
        long bytes = 0;
        foreach (string path in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
                     .Where(p => Path.GetExtension(p) is ".kvx" or ".anc"))
        {
            var file = new FileInfo(path);
            if (file.Exists && DateOnly.FromDateTime(file.CreationTimeUtc) == day)
            {
                bytes += file.Length;
            }
        }
        if (!missing)
        {
            warn($"prefix-cache: {_path} is damaged: today (UTC) counts as full for disk writes");
        }
        else if (bytes > 0)
        {
            warn($"prefix-cache: {_path} was missing: counting the {DiskPrefixStore.MiB(bytes)} of files written today");
        }
        return new Record(day, bytes, !missing);
    }

    private void Defer(DateOnly day, long bytes)
    {
        if (_pendingDay != day)
        {
            (_pendingDay, _pending) = (day, 0);
        }
        _pending += bytes;
    }

    /// <summary>One warning until the file can be updated again.</summary>
    private void Warn(string message)
    {
        if (!_warned)
        {
            _warned = true;
            warn(message + "; writes under the day's cap wait until it can");
        }
    }

    /// <summary>The file's record: magic, version, day number, flags, bytes, checksum. Null when damaged.</summary>
    private static Record? Read(FileStream f)
    {
        Span<byte> b = stackalloc byte[RecordBytes];
        if (f.Length != RecordBytes || f.ReadAtLeast(b, RecordBytes, throwOnEndOfStream: false) != RecordBytes ||
            !b[..4].SequenceEqual(Magic) || BinaryPrimitives.ReadInt32LittleEndian(b[4..]) != Version ||
            BinaryPrimitives.ReadUInt64LittleEndian(b[24..]) != DiskFormat.Checksum(b[..24]))
        {
            return null;
        }
        int day = BinaryPrimitives.ReadInt32LittleEndian(b[8..]);
        long bytes = BinaryPrimitives.ReadInt64LittleEndian(b[16..]);
        return day < 0 || day > DateOnly.MaxValue.DayNumber || bytes < 0
            ? null
            : new Record(DateOnly.FromDayNumber(day), bytes, BinaryPrimitives.ReadInt32LittleEndian(b[12..]) != 0);
    }

    private static void Write(FileStream f, Record r)
    {
        Span<byte> b = stackalloc byte[RecordBytes];
        Magic.CopyTo(b);
        BinaryPrimitives.WriteInt32LittleEndian(b[4..], Version);
        BinaryPrimitives.WriteInt32LittleEndian(b[8..], r.Day.DayNumber);
        BinaryPrimitives.WriteInt32LittleEndian(b[12..], r.Full ? 1 : 0);
        BinaryPrimitives.WriteInt64LittleEndian(b[16..], r.Bytes);
        BinaryPrimitives.WriteUInt64LittleEndian(b[24..], DiskFormat.Checksum(b[..24]));
        f.Position = 0;
        f.Write(b);
        f.SetLength(RecordBytes);
        f.Flush(flushToDisk: true);
    }
}
