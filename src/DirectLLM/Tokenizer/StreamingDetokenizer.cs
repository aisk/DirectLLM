using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>Turns a token stream into text pieces, holding back incomplete UTF-8 sequences until they complete
/// (a single emoji or CJK character often spans several byte-level tokens).</summary>
internal sealed class StreamingDetokenizer
{
    private readonly BpeTokenizer _tokenizer;
    private readonly Decoder _decoder = new UTF8Encoding(false, false).GetDecoder();
    private readonly bool _special;
    private readonly IReadOnlySet<int>? _always;
    private char[] _chars = new char[64];

    /// <param name="alwaysRender">Control tokens rendered even without <paramref name="renderSpecial"/>.</param>
    public StreamingDetokenizer(BpeTokenizer tokenizer, bool renderSpecial, IReadOnlySet<int>? alwaysRender = null)
    {
        _tokenizer = tokenizer;
        _special = renderSpecial;
        _always = alwaysRender;
    }

    /// <summary>Text completed by this token (possibly empty).</summary>
    public string Push(int token)
    {
        byte[] bytes = _tokenizer.TokenBytes(token, _special || _always?.Contains(token) == true);
        return Push(bytes);
    }

    private string Push(byte[] bytes)
    {
        int need = _decoder.GetCharCount(bytes, 0, bytes.Length, flush: false);
        if (need > _chars.Length)
        {
            _chars = new char[Math.Max(need, _chars.Length * 2)];
        }
        int n = _decoder.GetChars(bytes, 0, bytes.Length, _chars, 0, flush: false);
        return new string(_chars, 0, n);
    }

    /// <summary>Flushes any pending partial sequence (as replacement characters).</summary>
    public string Flush()
    {
        int n = _decoder.GetChars([], 0, 0, _chars, 0, flush: true);
        return new string(_chars, 0, n);
    }

    public void Reset() => _decoder.Reset();
}
