using System.Text.Json.Nodes;
using DirectLLM.Cli.Chat;
using DirectLLM.Runtime;
using DirectLLM.Server;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Tests;

/// <summary>The engine's generated pieces into the chat's reply pieces.</summary>
public class ReplyParserTests
{
    private const int Open = 1, Close = 2;

    private static List<ReplyPiece> Run(ReplyParser parser, IEnumerable<TokenPiece> tokens)
    {
        var pieces = new List<ReplyPiece>();
        foreach (TokenPiece t in tokens)
        {
            pieces.AddRange(parser.Push(t));
        }
        pieces.AddRange(parser.Flush());
        return pieces;
    }

    private static int Id(string text) => 100 + Math.Abs(text.GetHashCode() % 1000);

    private static IEnumerable<TokenPiece> Content(params string[] texts) => texts.Select(t => new TokenPiece(Id(t), t, false));

    [Fact]
    public void ThinkTagsAreDroppedAndEndTheReasoning()
    {
        var parser = new ReplyParser(Open, Close, ToolCallSyntax.Xml);
        List<ReplyPiece> pieces = Run(parser,
        [
            new(Open, "", true), new(10, "a", true), new(11, "b", true), new(Close, "", true), .. Content("\n\nAnswer"),
        ]);
        Assert.Equal(
            [ReplyPiece.Reasoning("a"), ReplyPiece.Reasoning("b"), ReplyPiece.ReasoningEnd, ReplyPiece.Content("\n\nAnswer")],
            pieces);
    }

    [Fact]
    public void ReasoningOpenedByThePromptEndsAtTheCloseTag()
    {
        // Qwen4's template opens <think> in the prompt: the reply starts inside the block.
        var parser = new ReplyParser(Open, Close, ToolCallSyntax.Xml);
        List<ReplyPiece> pieces = Run(parser, [new(10, "x", true), new(Close, "", true), .. Content("y")]);
        Assert.Equal([ReplyPiece.Reasoning("x"), ReplyPiece.ReasoningEnd, ReplyPiece.Content("y")], pieces);
    }

    [Fact]
    public void EmptyReasoningPiecesStillCountAsTokens()
    {
        // A token in the middle of a UTF-8 character has no text yet.
        var parser = new ReplyParser(Open, Close, ToolCallSyntax.Json);
        List<ReplyPiece> pieces = Run(parser, [new(10, "", true), new(11, "好", true)]);
        Assert.Equal(2, pieces.Count(p => p.Kind == ReplyPieceKind.Reasoning));
        Assert.Equal("好", parser.ReasoningText);
    }

    [Fact]
    public void JsonToolCallBecomesACallAndLeavesNoTagsInTheContent()
    {
        var parser = new ReplyParser(Open, Close, ToolCallSyntax.Json);
        List<ReplyPiece> pieces = Run(parser,
            Content("Checking.", "\n", "<tool_call>", "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n", "</tool_call>"));
        Assert.Equal("Checking.", string.Concat(pieces.Where(p => p.Kind == ReplyPieceKind.Content).Select(p => p.Text)).Trim());
        ToolCallDelta first = pieces.First(p => p.Kind == ReplyPieceKind.ToolCall).Call!;
        Assert.Equal("get_weather", first.Name);
        ParsedToolCall call = Assert.Single(parser.Calls);
        Assert.Equal("Paris", JsonNode.Parse(call.Arguments)!["city"]!.GetValue<string>());

        ChatMessage m = parser.ToMessage();
        Assert.Equal("assistant", m.Role);
        Assert.Equal("Checking.", m.Content);
        Assert.Equal("get_weather", Assert.Single(m.ToolCalls).Name);
    }

    [Fact]
    public void XmlToolCallStreamsItsArguments()
    {
        var parser = new ReplyParser(Open, Close, ToolCallSyntax.Xml);
        List<ReplyPiece> pieces = Run(parser,
            Content("<tool_call>", "\n<function=get_weather>\n", "<parameter=city>\nParis\n</parameter>\n", "</function>\n", "</tool_call>"));
        Assert.DoesNotContain(pieces, p => p.Kind == ReplyPieceKind.Content && p.Text.Contains('<'));
        List<ToolCallDelta> calls = pieces.Where(p => p.Kind == ReplyPieceKind.ToolCall).Select(p => p.Call!).ToList();
        Assert.Equal("get_weather", calls[0].Name);
        string args = string.Concat(calls.Select(c => c.Arguments));
        Assert.Equal("Paris", JsonNode.Parse(args)!["city"]!.GetValue<string>());
    }

    [Fact]
    public void FlushReleasesHeldBackTextWhenTheReplyStops()
    {
        // "<tool" might start a call: held back until the reply ends, then shown as text.
        var parser = new ReplyParser(Open, Close, ToolCallSyntax.Xml);
        var pushed = new List<ReplyPiece>();
        foreach (TokenPiece t in Content("a ", "<tool"))
        {
            pushed.AddRange(parser.Push(t));
        }
        Assert.DoesNotContain("<tool", string.Concat(pushed.Select(p => p.Text)));
        Assert.Equal("a <tool", string.Concat(pushed.Concat(parser.Flush()).Select(p => p.Text)));
        Assert.Equal("a <tool", parser.ContentText);
    }
}
