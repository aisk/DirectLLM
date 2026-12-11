using System.Text;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>What one reply of <see cref="Session.Generate"/> has said so far: whether it is inside its think block
/// (opened by the prompt or by the reply), the grammar constraint that holds outside it, the text pieces of its tokens
/// and whether a stop string ended it. It sees each generated token once, in order; sampling and the KV cache are the
/// session's.</summary>
internal sealed class ReplyTracker
{
    private readonly StreamingDetokenizer _detok;
    private readonly IReadOnlyList<string> _stopStrings;
    private readonly StringBuilder _text = new();
    private readonly int _thinkOpen, _thinkClose;
    private bool _reasoning;

    /// <summary>The prompt's last tokens searched for an open think block.</summary>
    private const int PromptThinkWindow = 8;

    public ReplyTracker(BpeTokenizer tok, IChatTemplate template, IReadOnlyList<int> prompt, GenerationOptions options)
    {
        _detok = new StreamingDetokenizer(tok, options.RenderSpecial, options.RenderTokens);
        _stopStrings = options.StopStrings;
        _thinkOpen = tok.Find(template.ThinkOpen) ?? -1;
        _thinkClose = tok.Find(template.ThinkClose) ?? -1;
        bool closedInPrompt = ScanPrompt(prompt);

        // A grammar constrains the answer, not the reasoning. A reply that may still open its think block (the prompt
        // neither opened nor closed one) may start with <think>.
        if (options.Grammar is { } grammar)
        {
            Constraint = new TokenConstraint(grammar, tok)
            {
                Active = !_reasoning,
                ExtraToken = !_reasoning && !closedInPrompt ? _thinkOpen : -1,
            };
        }
    }

    /// <summary>The grammar constraint of the answer (<see cref="GenerationOptions.Grammar"/>), or null.</summary>
    public TokenConstraint? Constraint { get; }

    /// <summary>Whether the prompt left thinking open (e.g. a template that opens &lt;think&gt;): sets the reply's
    /// starting state. Returns whether the prompt's last think tag closed a block.</summary>
    private bool ScanPrompt(IReadOnlyList<int> prompt)
    {
        for (int i = prompt.Count - 1; i >= 0; i--)
        {
            if (prompt[i] == _thinkClose)
            {
                return true;
            }
            if (prompt[i] == _thinkOpen)
            {
                _reasoning = true;
                return false;
            }
            if (i < prompt.Count - PromptThinkWindow)
            {
                break;
            }
        }
        return false;
    }

    /// <summary>The next generated token (not an end-of-generation one): advances the constraint (a think tag opens
    /// or closes the free part instead), renders the token's text and cuts it at a stop string, which ends the reply
    /// (<paramref name="stop"/>). A think tag and the text between them are reasoning.</summary>
    public TokenPiece Push(int token, out bool stop)
    {
        if (Constraint is { } constraint)
        {
            if (constraint.Active && token == constraint.ExtraToken)
            {
                constraint.Active = false; // the reply opened its think block
            }
            else if (token == _thinkClose && !constraint.Active)
            {
                constraint.Active = true;
            }
            else
            {
                constraint.Accept(token);
            }
            constraint.ExtraToken = -1;
        }
        bool isThinkTag = token == _thinkOpen || token == _thinkClose;
        if (token == _thinkOpen)
        {
            _reasoning = true;
        }
        string piece = _detok.Push(token);
        stop = false;
        if (_stopStrings.Count > 0 && piece.Length > 0)
        {
            int before = _text.Length;
            _text.Append(piece);
            string all = _text.ToString();
            foreach (string s in _stopStrings)
            {
                int at = all.IndexOf(s, Math.Max(0, before - s.Length), StringComparison.Ordinal);
                if (at >= 0)
                {
                    piece = at > before ? all[before..at] : "";
                    stop = true;
                    break;
                }
            }
        }
        var result = new TokenPiece(token, piece, _reasoning || isThinkTag);
        if (token == _thinkClose)
        {
            _reasoning = false;
        }
        return result;
    }

    /// <summary>The text the detokenizer still holds (an incomplete character at the end), or null.</summary>
    public TokenPiece? Flush()
    {
        string tail = _detok.Flush();
        return tail.Length > 0 ? new TokenPiece(-1, tail, _reasoning) : null;
    }
}
