using System.Text.Json.Nodes;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>How the reply may call the turn's tools: as it likes, not at all (the tools are not rendered), at least
/// one call, or a call of one named function.</summary>
public enum ToolChoiceMode
{
    Auto,
    None,
    Required,
    Named,
}

public readonly record struct ToolChoice(ToolChoiceMode Mode, string? Name = null);

/// <summary>Sampling, length, stop and output-format fields of a turn (null: the defaults' and the model's preset).</summary>
public sealed record GenerationKnobs
{
    public float? Temperature { get; init; }
    public float? TopP { get; init; }
    public float? MinP { get; init; }
    public int? TopK { get; init; }
    public float? PresencePenalty { get; init; }
    public float? FrequencyPenalty { get; init; }
    public float? RepeatPenalty { get; init; }

    /// <summary>The penalty window: -1 the whole context, 0 off.</summary>
    public int? RepeatLastN { get; init; }

    /// <summary>The seed; negative asks for a random one.</summary>
    public int? Seed { get; init; }

    /// <summary>Most tokens to generate (null: until the end of the reply or a full context).</summary>
    public int? MaxTokens { get; init; }

    /// <summary>What a <see cref="MaxTokens"/> beyond the room the prompt leaves in the context means. True (OpenAI chat
    /// and text completions, as OpenAI answers it): the request is refused with <c>context_length_exceeded</c>. False
    /// (Anthropic Messages and Responses, as their APIs document it; the CLI and the app): the reply may use the room
    /// there is, and one that fills it ends with <see cref="ChatReply.ContextFull"/>. Either way a prompt that leaves
    /// less than <see cref="ChatTurnBuilder.OutputFloor"/> tokens is refused.</summary>
    public bool RefuseOutputBeyondContext { get; init; }
    public IReadOnlyList<string> Stop { get; init; } = [];

    /// <summary>Reuse the KV cache prefix of earlier turns (llama.cpp's cache_prompt); false starts from an empty cache.</summary>
    public bool CachePrompt { get; init; } = true;

    /// <summary>The grammar the answer follows (not the reasoning), or null.</summary>
    public Grammar? Grammar { get; init; }
}

/// <summary>One chat turn in host-neutral form: the conversation so far, the tools, the thinking settings and the
/// knobs. The server's three APIs, the CLI chat and <c>dllm run -p</c>, and the app all build one, and
/// <see cref="ChatTurnBuilder.Build"/> turns it into a <see cref="GenerationRequest"/> for <see cref="ChatRunner"/>.</summary>
public sealed record ChatTurn
{
    public required IReadOnlyList<ChatMessage> Messages { get; init; }

    /// <summary>Tool definitions in the chat completions shape: <c>{"type": "function", "function": {...}}</c>.</summary>
    public IReadOnlyList<JsonNode> Tools { get; init; } = [];
    public ToolChoice Choice { get; init; } = new(ToolChoiceMode.Auto);
    public bool ParallelToolCalls { get; init; } = true;

    /// <summary>enable_thinking and the reasoning effort's name as the client gave them (null: not set; when neither
    /// is set, <see cref="ChatDefaults.ReasoningEffort"/> applies).</summary>
    public bool? EnableThinking { get; init; }
    public string? ReasoningEffort { get; init; }

    /// <summary>Keep earlier replies' reasoning in the prompt (templates that take preserve_thinking; null: true).</summary>
    public bool? PreserveThinking { get; init; }
    public GenerationKnobs Knobs { get; init; } = new();
}

/// <summary>What a host sets for every turn: the reasoning effort of turns that set none, and sampling fields over the
/// model's preset for the turn's thinking mode (<c>dllm serve</c>'s and <c>dllm run</c>'s flags, the app's
/// choice).</summary>
public sealed record ChatDefaults
{
    public ReasoningEffort ReasoningEffort { get; init; }
    internal SamplingOverrides Sampling { get; init; } = new();
}

/// <summary>The request fields a <see cref="ChatTurnException"/> names, in the API the turn came from.</summary>
public sealed record ChatFieldNames
{
    /// <summary>The OpenAI chat completions names.</summary>
    public static ChatFieldNames OpenAi { get; } = new();

    public string Messages { get; init; } = "messages";
    public string Effort { get; init; } = "reasoning_effort";
    public string Format { get; init; } = "response_format";
    public string MaxTokens { get; init; } = "max_tokens";
}

/// <summary>A turn that cannot run as given: <see cref="Field"/> is the request field at fault, <see cref="Code"/> a
/// machine-readable reason (context_length_exceeded) or null. The server answers 400; the CLI and the app show the
/// message.</summary>
public sealed class ChatTurnException(string message, string field, string? code = null) : Exception(message)
{
    public string Field { get; } = field;
    public string? Code { get; } = code;

    /// <summary>The turn holds images and the model has no vision encoder: each host words its own advice.</summary>
    public bool NeedsVision { get; init; }

    /// <summary>For context_length_exceeded: the prompt's tokens (an estimate from its size when it was refused before
    /// tokenizing) and the context size, for hosts that report them (the server's Anthropic wording).</summary>
    public int? PromptTokens { get; init; }
    public int? ContextSize { get; init; }

    /// <summary>For context_length_exceeded: the output the check counted (the request's token limit, or the
    /// <see cref="ChatTurnBuilder.OutputFloor"/> it must leave room for).</summary>
    public int? OutputTokens { get; init; }

    /// <summary>For a prompt that is too long: the most prompt tokens the request could have had (the context less
    /// the output floor), the maximum of Anthropic's <c>prompt is too long: N tokens &gt; M maximum</c>. Null when the
    /// prompt would have fitted and the token limit is what does not (OpenAI's refusal of a too large
    /// <c>max_tokens</c>).</summary>
    public int? MaxPromptTokens { get; init; }
}

/// <summary>A chat turn or text completion ready for <see cref="ChatRunner"/>: the prompt, the sampling, the limits,
/// and how to read the output (thinking, tools, stop strings, grammar).</summary>
public sealed record GenerationRequest
{
    public required List<int> Prompt { get; init; }

    /// <summary>The images of <see cref="Prompt"/>, or null.</summary>
    internal PromptMedia? Media { get; init; }

    /// <summary><see cref="Prompt"/> with its images, as a session reads it.</summary>
    public IReadOnlyList<int> PromptWithMedia => Media is null ? Prompt : new Prompt(Prompt, Media);
    public required SamplingOptions Sampling { get; init; }
    public required int MaxTokens { get; init; }

    /// <summary>The context the request was built for (0: not known, as for a request built by hand).</summary>
    public int ContextSize { get; init; }

    /// <summary>True when <see cref="MaxTokens"/> is the room the prompt leaves in the context rather than a smaller
    /// limit of the caller's: a reply that reaches it has filled the context (<see cref="ChatReply.ContextFull"/>).</summary>
    public bool LimitedByContext { get; init; }
    public IReadOnlyList<string> Stop { get; init; } = [];

    /// <summary>Reuse the KV cache prefix of earlier requests (llama.cpp's cache_prompt); false starts from an empty cache.</summary>
    public bool CachePrompt { get; init; } = true;

    /// <summary>Split &lt;think&gt; blocks into reasoning (chat only).</summary>
    public bool ParseThinking { get; init; }

    /// <summary>The prompt leaves a think block open, so output starts as reasoning.</summary>
    public bool StartInReasoning { get; init; }

    /// <summary>Thinking is on (the reply may open or continue a think block before its answer).</summary>
    public bool Thinking { get; init; }

    /// <summary>The template's think tags (<see cref="IChatTemplate.ThinkOpen"/>).</summary>
    public string ThinkOpen { get; init; } = "<think>";
    public string ThinkClose { get; init; } = "</think>";

    /// <summary>Tool call parsing and forcing (a chat with tools and a tool choice other than none), or null.</summary>
    internal ToolOutput? Tools { get; init; }

    /// <summary>The grammar of the answer (not the reasoning), or null.</summary>
    public Grammar? Grammar { get; init; }
}

/// <summary>What a turn's tools need from the output side: the call syntax, the schemas for typing XML values,
/// whether several calls may come, and a forced call (tool choice required or named): the text that opens it, as text
/// and as tokens, written when the answer starts (right away without thinking, after the think block with it).</summary>
internal sealed record ToolOutput
{
    public required ToolCallSyntax Syntax { get; init; }

    /// <summary>The control tokens of a call the parser reads, which the output must render
    /// (<see cref="IChatTemplate.ToolCallTags"/>).</summary>
    public IReadOnlyList<string> Tags { get; init; } = [];
    public ToolSchemas Schemas { get; init; } = ToolSchemas.Empty;
    public bool Parallel { get; init; } = true;

    /// <summary>The forced opening of the answer (e.g. "&lt;tool_call&gt;\n&lt;function=f&gt;\n"), or null.</summary>
    public string? Forced { get; init; }
    public IReadOnlyList<int> ForcedTokens { get; init; } = [];

    /// <summary>What goes between &lt;/think&gt; and <see cref="Forced"/> when the reply thought first ("\n\n" for
    /// Qwen3 and Qwen3.5, nothing for Qwen4's compact layout), as text and tokens.</summary>
    public string AfterThink { get; init; } = "";
    public IReadOnlyList<int> AfterThinkTokens { get; init; } = [];
}

/// <summary>A finished (or stopped) reply: the answer, the reasoning, the tool calls, why it ended and its statistics
/// (both steps of a forced call merged).</summary>
public sealed record ChatReply(string Content, string Reasoning, string FinishReason, GenerationStats Stats)
{
    public IReadOnlyList<ParsedToolCall> ToolCalls { get; init; } = [];

    /// <summary>The stop string that ended the reply, if one did.</summary>
    public string? StopSequence { get; init; }

    /// <summary>The reply ended (<see cref="FinishReason"/> "length") because the conversation filled the context, not
    /// at a smaller token limit of the caller's. A standard length stop for the APIs (Anthropic's
    /// <c>model_context_window_exceeded</c>), and a notice for the CLI and the app.</summary>
    public bool ContextFull { get; init; }

    /// <summary>The context the reply ran in (0: not known).</summary>
    public int ContextSize { get; init; }

    /// <summary>The turn was cancelled part-way (<see cref="ChatRunner.RunAsync"/> with <c>keepOnCancel</c>): the reply
    /// is what came before.</summary>
    public bool Cancelled { get; init; }

    /// <summary>True if the reply has an answer or a call (a stopped turn may have only reasoning, or nothing).</summary>
    public bool HasAnswer => Content.Trim().Length > 0 || ToolCalls.Count > 0;

    /// <summary>The assistant message for the history: the answer, its reasoning (the template keeps or drops it) and
    /// its calls.</summary>
    public ChatMessage ToMessage() => new("assistant", Content.Trim(), Reasoning.Trim() is { Length: > 0 } r ? r : null)
    {
        ToolCalls = ToolCalls.Select(c => new ToolCall(c.Name, c.Arguments, c.Id)).ToList(),
    };
}
