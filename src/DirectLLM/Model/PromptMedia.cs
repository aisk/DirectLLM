namespace DirectLLM.Model;

/// <summary>One image in a token sequence: <see cref="Count"/> placeholder tokens (<c>&lt;|image_pad|&gt;</c>) from
/// <see cref="Start"/> whose embedding rows the vision encoder's output replaces. The tokens form a
/// <see cref="GridWidth"/> x <see cref="GridHeight"/> grid in row-major order, which is what M-RoPE positions
/// (<see cref="KvCache.NextPosition"/>) follow.</summary>
internal sealed class MediaSpan
{
    private readonly Lazy<float[]> _embeddings;

    /// <param name="start">Index of the first placeholder token in the sequence.</param>
    /// <param name="gridWidth">Merged tokens per row.</param>
    /// <param name="gridHeight">Rows of merged tokens.</param>
    /// <param name="key">Content key (a hash of the image and its preprocessing, never 0): the prefix cache keeps a
    /// cached position only when token and key both match, as the placeholder ids are the same for every image.</param>
    /// <param name="embed">Runs the encoder: [Count x n_embd] floats. Called at most once, and only when a forward
    /// pass needs a row of the span (not when the prefix cache already holds it).</param>
    public MediaSpan(int start, int gridWidth, int gridHeight, ulong key, Func<float[]> embed)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(start);
        ArgumentOutOfRangeException.ThrowIfLessThan(gridWidth, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(gridHeight, 1);
        if (key == 0)
        {
            throw new ArgumentException("A media key must not be 0 (0 marks text positions)", nameof(key));
        }
        Start = start;
        GridWidth = gridWidth;
        GridHeight = gridHeight;
        Key = key;
        _embeddings = new Lazy<float[]>(embed, LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public int Start { get; }
    public int GridWidth { get; }
    public int GridHeight { get; }
    public int Count => GridWidth * GridHeight;
    public int End => Start + Count;
    public ulong Key { get; }

    /// <summary>Positions the span takes in M-RoPE: the text after it starts max(width, height) later.</summary>
    public int PositionCount => Math.Max(GridWidth, GridHeight);

    /// <summary>True once the encoder ran.</summary>
    public bool IsEncoded => _embeddings.IsValueCreated;

    /// <summary>[Count x n_embd], encoding on first use.</summary>
    public float[] Embeddings => _embeddings.Value;

    /// <summary>The same image placed at <paramref name="start"/>, sharing the encoded rows.</summary>
    public MediaSpan MovedTo(int start) => new(start, GridWidth, GridHeight, Key, () => Embeddings);
}

/// <summary>The images of a token sequence, sorted and not overlapping.</summary>
internal sealed class PromptMedia
{
    private readonly MediaSpan[] _spans;

    public PromptMedia(IEnumerable<MediaSpan> spans)
    {
        _spans = spans.OrderBy(s => s.Start).ToArray();
        for (int i = 1; i < _spans.Length; i++)
        {
            if (_spans[i].Start < _spans[i - 1].End)
            {
                throw new ArgumentException($"Media spans overlap at {_spans[i].Start}", nameof(spans));
            }
        }
    }

    public IReadOnlyList<MediaSpan> Spans => _spans;

    /// <summary>The span holding sequence index <paramref name="index"/>, or null for a text token.</summary>
    public MediaSpan? At(int index)
    {
        int lo = 0, hi = _spans.Length - 1;
        while (lo <= hi)
        {
            int mid = (lo + hi) >>> 1;
            MediaSpan s = _spans[mid];
            if (index < s.Start)
            {
                hi = mid - 1;
            }
            else if (index >= s.End)
            {
                lo = mid + 1;
            }
            else
            {
                return s;
            }
        }
        return null;
    }

    /// <summary>The media key of sequence index <paramref name="index"/>: its span's key, 0 for text.</summary>
    public ulong KeyAt(int index) => At(index)?.Key ?? 0;
}

/// <summary>A prompt: token ids, and the images whose placeholder tokens they contain. Passes wherever a token list
/// does (<see cref="Runtime.Session.Generate"/>, <see cref="Runtime.Session.Sync"/>); a plain list has no media.</summary>
public sealed class Prompt : IReadOnlyList<int>
{
    private readonly int[] _tokens;

    internal Prompt(IEnumerable<int> tokens, PromptMedia? media = null)
    {
        _tokens = tokens.ToArray();
        Media = media is { Spans.Count: > 0 } ? media : null;
        if (Media is not null && Media.Spans[^1].End > _tokens.Length)
        {
            throw new ArgumentException("A media span ends past the tokens", nameof(media));
        }
    }

    /// <summary>The images, or null for a text-only prompt.</summary>
    internal PromptMedia? Media { get; }

    public ReadOnlySpan<int> Span => _tokens;

    public int Count => _tokens.Length;

    public int this[int index] => _tokens[index];

    public IEnumerator<int> GetEnumerator() => ((IEnumerable<int>)_tokens).GetEnumerator();

    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => _tokens.GetEnumerator();
}
