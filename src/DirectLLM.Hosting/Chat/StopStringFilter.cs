using System.Text;

namespace DirectLLM.Hosting.Chat;

/// <summary>Streams text while watching for stop strings. Text that could still become the start of a stop string is
/// held back until it is resolved; the stop string itself and anything after it are never emitted.</summary>
public sealed class StopStringFilter
{
    private readonly string[] _stops;
    private readonly StringBuilder _pending = new();

    public StopStringFilter(IEnumerable<string> stops)
    {
        _stops = stops.Where(s => s.Length > 0).Distinct(StringComparer.Ordinal).ToArray();
    }

    /// <summary>True once a stop string has been seen; further input is ignored.</summary>
    public bool Stopped { get; private set; }

    /// <summary>The stop string that ended the stream, if any.</summary>
    public string? MatchedStop { get; private set; }

    /// <summary>Adds generated text and returns the part that is safe to emit now (possibly empty).</summary>
    public string Push(string text)
    {
        if (Stopped || text.Length == 0)
        {
            return "";
        }
        if (_stops.Length == 0)
        {
            return text;
        }
        _pending.Append(text);
        string all = _pending.ToString();

        // Earliest occurrence of any stop string wins.
        int at = -1;
        foreach (string s in _stops)
        {
            int i = all.IndexOf(s, StringComparison.Ordinal);
            if (i >= 0 && (at < 0 || i < at))
            {
                at = i;
                MatchedStop = s;
            }
        }
        if (at >= 0)
        {
            Stopped = true;
            _pending.Clear();
            return all[..at];
        }

        int hold = 0;
        foreach (string s in _stops)
        {
            hold = Math.Max(hold, PartialSuffix(all, s));
        }
        string emit = all[..^hold];
        _pending.Remove(0, emit.Length);
        return emit;
    }

    /// <summary>Releases held-back text at the end of the stream (it did not turn into a stop string).</summary>
    public string Flush()
    {
        if (Stopped)
        {
            return "";
        }
        string rest = _pending.ToString();
        _pending.Clear();
        return rest;
    }

    /// <summary>Length of the longest proper prefix of <paramref name="stop"/> that <paramref name="text"/> ends with.</summary>
    private static int PartialSuffix(string text, string stop)
    {
        for (int k = Math.Min(stop.Length - 1, text.Length); k > 0; k--)
        {
            if (text.AsSpan(text.Length - k).SequenceEqual(stop.AsSpan(0, k)))
            {
                return k;
            }
        }
        return 0;
    }
}
