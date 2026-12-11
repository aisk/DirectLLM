using System.Text;
using DirectLLM.Runtime;
using DirectLLM.Server;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Chat;

internal enum ReplyPieceKind
{
    /// <summary>One reasoning token's text (may be empty mid-character).</summary>
    Reasoning,

    /// <summary>The think block closed.</summary>
    ReasoningEnd,

    /// <summary>Answer text.</summary>
    Content,

    /// <summary>A tool call event (<see cref="ReplyPiece.Call"/>).</summary>
    ToolCall,
}

/// <summary>A piece of a reply as the chat shows it. Each <see cref="ReplyPieceKind.Reasoning"/> piece is one token.</summary>
internal readonly record struct ReplyPiece(ReplyPieceKind Kind, string Text = "", ToolCallDelta? Call = null)
{
    public static ReplyPiece Reasoning(string text) => new(ReplyPieceKind.Reasoning, text);
    public static ReplyPiece ReasoningEnd { get; } = new(ReplyPieceKind.ReasoningEnd);
    public static ReplyPiece Content(string text) => new(ReplyPieceKind.Content, text);
    public static ReplyPiece ToolCall(ToolCallDelta call) => new(ReplyPieceKind.ToolCall, Call: call);
}

/// <summary>Turns the engine's generated pieces into <see cref="ReplyPiece"/>s: the reasoning by the session's own
/// <see cref="TokenPiece.IsReasoning"/> flag (the think tag tokens themselves are dropped, so neither Qwen3's rendered
/// tags nor Qwen4's control tokens reach the screen), the answer through the server's <see cref="ToolCallParser"/>.
/// Collects the reply for the chat history.</summary>
internal sealed class ReplyParser(int thinkOpen, int thinkClose, ToolCallSyntax syntax)
{
    private readonly ToolCallParser _tools = new(syntax);
    private readonly StringBuilder _reasoning = new();
    private readonly StringBuilder _content = new();
    private bool _inReasoning;

    /// <summary>The parser for <paramref name="engine"/>'s think tags and tool call syntax.</summary>
    public static ReplyParser For(Engine engine) =>
        new(engine.Tokenizer.Find(ThinkParser.OpenTag) ?? -1, engine.Tokenizer.Find(ThinkParser.CloseTag) ?? -1, SyntaxOf(engine.ChatTemplateKind));

    /// <summary>The template's call syntax; Llama 3's bare-JSON calls are not parsed (the chat passes no tools to it),
    /// so the Hermes parser only passes its text through.</summary>
    public static ToolCallSyntax SyntaxOf(ChatTemplateKind kind) => ToolCallParser.SyntaxFor(kind) ?? ToolCallSyntax.Json;

    /// <summary>The generation options of a chat reply: no control tokens rendered except the tool call tags, which
    /// are control tokens in Qwen4's vocabulary and which the tool call parser needs to see.</summary>
    public static GenerationOptions Options(Engine engine, int? maxTokens)
    {
        var render = new HashSet<int>(new[] { ToolCallParser.OpenTag, ToolCallParser.CloseTag }
            .Select(tag => engine.Tokenizer.Find(tag) ?? -1).Where(id => id >= 0));
        return new GenerationOptions { MaxTokens = maxTokens, RenderSpecial = false, RenderTokens = render };
    }

    public string ReasoningText => _reasoning.ToString().Trim();
    public string ContentText => _content.ToString().Trim();
    public IReadOnlyList<ParsedToolCall> Calls => _tools.Calls;

    /// <summary>The assistant message for the history.</summary>
    public ChatMessage ToMessage() => new("assistant", ContentText, ReasoningText)
    {
        ToolCalls = Calls.Select(c => new ToolCall(c.Name, c.Arguments, c.Id)).ToList(),
    };

    public List<ReplyPiece> Push(TokenPiece piece)
    {
        var output = new List<ReplyPiece>();
        if (piece.Token >= 0 && (piece.Token == thinkOpen || piece.Token == thinkClose))
        {
            if (piece.Token == thinkClose && _inReasoning)
            {
                _inReasoning = false;
                output.Add(ReplyPiece.ReasoningEnd);
            }
            else if (piece.Token == thinkOpen)
            {
                _inReasoning = true;
            }
            return output;
        }
        if (piece.IsReasoning)
        {
            _inReasoning = true;
            _reasoning.Append(piece.Text);
            output.Add(ReplyPiece.Reasoning(piece.Text));
            return output;
        }
        if (_inReasoning)
        {
            _inReasoning = false;
            output.Add(ReplyPiece.ReasoningEnd);
        }
        Route(output, _tools.Push(piece.Text));
        return output;
    }

    /// <summary>Releases the held-back answer text (and a call cut off at the end) when the reply ends or stops.</summary>
    public List<ReplyPiece> Flush()
    {
        var output = new List<ReplyPiece>();
        Route(output, _tools.Flush());
        return output;
    }

    private void Route(List<ReplyPiece> output, List<TextDelta> deltas)
    {
        foreach (TextDelta d in deltas)
        {
            if (d.ToolCall is { } call)
            {
                output.Add(ReplyPiece.ToolCall(call));
            }
            else if (d.Text.Length > 0)
            {
                _content.Append(d.Text);
                output.Add(ReplyPiece.Content(d.Text));
            }
        }
    }
}
