using System.Text;
using System.Text.Json.Nodes;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>Turns a <see cref="ChatTurn"/> into a <see cref="GenerationRequest"/> for one model: the reasoning effort
/// and thinking settled by the template's rules, the tools checked and rendered, the prompt tokenized (images
/// included), the sampling knobs applied over the host's defaults and the family's preset. Problems are
/// <see cref="ChatTurnException"/>s.</summary>
internal static class ChatTurnBuilder
{
    /// <summary>The request for <paramref name="turn"/> on <paramref name="engine"/>.</summary>
    /// <param name="names">The field names errors report (null: OpenAI chat completions').</param>
    /// <param name="maxPromptBytes">Longer conversations are refused before tokenizing (<see cref="LoadedModel.MaxPromptBytes"/>).</param>
    /// <param name="promptOnly">Only render and tokenize the prompt (for counting): no context or knob checks.</param>
    public static GenerationRequest Build(ChatTurn turn, Engine engine, ChatDefaults? defaults = null, ChatFieldNames? names = null,
        long maxPromptBytes = long.MaxValue, bool promptOnly = false)
    {
        defaults ??= new ChatDefaults();
        names ??= ChatFieldNames.OpenAi;
        IReadOnlyList<ChatMessage> messages = turn.Messages;
        if (messages.Count == 0)
        {
            throw new ChatTurnException("'messages' must not be empty", names.Messages);
        }
        List<JsonNode> tools = [.. turn.Tools];
        ToolChoice choice = turn.Choice;
        if (choice.Mode == ToolChoiceMode.Required && tools.Count == 0)
        {
            throw new ChatTurnException("'tool_choice' requires a tool but there are no 'tools'", "tool_choice");
        }
        if (choice.Mode == ToolChoiceMode.Named && !tools.Any(t => ToolName(t) == choice.Name))
        {
            throw new ChatTurnException($"'tool_choice' names the function '{choice.Name}', which is not in 'tools'", "tool_choice");
        }
        // tool_choice none: the model is not told about the tools at all (as ds4 does), so it cannot call them.
        if (choice.Mode == ToolChoiceMode.None)
        {
            tools = [];
        }

        long bytes = messages.Sum(m => (long)Encoding.UTF8.GetByteCount(m.Content) + m.Role.Length + 16 +
                                       Encoding.UTF8.GetByteCount(m.ReasoningContent ?? "") +
                                       m.ToolCalls.Sum(c => (long)Encoding.UTF8.GetByteCount(c.Arguments) + c.Name.Length)) +
                     tools.Sum(t => (long)Encoding.UTF8.GetByteCount(t.ToJsonString()));
        if (bytes > maxPromptBytes)
        {
            // Refused before tokenizing: the count is an estimate (4 bytes a token), and above the context.
            throw TooLong(engine.ContextSize, (int)Math.Clamp(bytes / 4, engine.ContextSize + 1L, int.MaxValue), names.Messages);
        }
        (bool thinking, string settled) = Reasoning(turn, defaults, names);
        IChatTemplate template = engine.Template;
        var templateOptions = new ChatTemplateOptions
        {
            EnableThinking = thinking, ReasoningEffort = template.SupportsReasoningEffort ? settled : null, Tools = tools,
            // Only templates that take preserve_thinking read it (default true).
            PreserveThinking = !template.PreservesThinking || (turn.PreserveThinking ?? true),
        };
        List<int> prompt = Encode(template, messages, templateOptions, engine.Tokenizer, engine, out string generationPrompt, out PromptMedia? media);
        // Only the generation prompt (template text after the last message) can open a think block for the output.
        int open = generationPrompt.LastIndexOf(template.ThinkOpen, StringComparison.Ordinal);
        bool startInReasoning = open >= 0 && open > generationPrompt.LastIndexOf(template.ThinkClose, StringComparison.Ordinal);

        if (promptOnly)
        {
            return new GenerationRequest { Prompt = prompt, Media = media, Sampling = new SamplingOptions(), MaxTokens = 0 };
        }
        ToolOutput? toolOutput = tools.Count == 0 ? null : MakeToolOutput(turn.ParallelToolCalls, template, tools, choice, engine.Tokenizer);
        // The family's preset for this turn's thinking mode, under the host's defaults, under the turn's fields.
        SamplingOptions baseSampling = defaults.Sampling.Apply(engine.Architecture.DefaultSampling(thinking));
        GenerationRequest req = ApplyKnobs(turn.Knobs, engine, prompt, baseSampling, names);
        if (req.Grammar != null && toolOutput != null)
        {
            throw new ChatTurnException($"'{names.Format}' with a JSON schema cannot be combined with 'tools' (use tool_choice \"none\")", names.Format);
        }
        return req with
        {
            ParseThinking = true, StartInReasoning = startInReasoning, Thinking = thinking, Tools = toolOutput, Media = media,
            ThinkOpen = template.ThinkOpen, ThinkClose = template.ThinkClose,
        };
    }

    /// <summary>The turn's thinking and the effort the template settles on: the turn's enable_thinking and effort,
    /// else the host's default effort; the Qwen4 template's rules settle the pair for every family (an unknown effort,
    /// or enable_thinking false with an effort other than off, is an error).</summary>
    private static (bool Thinking, string Settled) Reasoning(ChatTurn turn, ChatDefaults defaults, ChatFieldNames names)
    {
        string? effort = turn.ReasoningEffort;
        bool? thinkingSet = turn.EnableThinking;
        if (effort is null && thinkingSet is null)
        {
            effort = defaults.ReasoningEffort.Name();
        }
        try
        {
            string settled = ChatTemplate.Qwen4Effort(thinkingSet ?? true, effort);
            return (settled != "off", settled);
        }
        catch (ArgumentException e)
        {
            throw new ChatTurnException(e.Message, names.Effort);
        }
    }

    /// <summary>The name of a tool definition (<c>{"type": "function", "function": {"name": ...}}</c>).</summary>
    public static string ToolName(JsonNode tool) => (string)tool["function"]!["name"]!;

    /// <summary>The output side of a turn with tools: the template's call syntax and, for a required or named tool
    /// choice, the forced opening of a call.</summary>
    private static ToolOutput MakeToolOutput(bool parallel, IChatTemplate template, List<JsonNode> tools, ToolChoice choice, BpeTokenizer tok)
    {
        List<ChatSegment>? forced = choice.Mode switch
        {
            ToolChoiceMode.Required => template.ForcedToolCall(null),
            ToolChoiceMode.Named => template.ForcedToolCall(choice.Name),
            _ => null,
        };
        // What the template puts between a closed think block and the calls.
        string afterThink = template.AfterThink;
        return new ToolOutput
        {
            Syntax = template.ToolCallSyntax,
            Tags = template.ToolCallTags,
            Schemas = new ToolSchemas(tools),
            Parallel = parallel,
            Forced = forced is null ? null : string.Concat(forced.Select(s => s.Text)),
            ForcedTokens = forced is null ? [] : ChatTemplate.Tokenize(tok, forced),
            AfterThink = afterThink,
            AfterThinkTokens = tok.EncodeText(afterThink),
        };
    }

    /// <summary>The most a request's output floor asks for: a prompt must leave this many tokens of the context for
    /// the reply (docs/design-agent-context.md 5.2).</summary>
    public const int MaxOutputFloor = 1024;

    /// <summary>The output a prompt must leave room for: <see cref="MaxOutputFloor"/>, or the request's own smaller
    /// token limit, and at most a quarter of the context (so a tiny explicit context still takes a prompt; from 4096
    /// up, the smallest context <c>auto</c> picks, the quarter never binds).</summary>
    public static int OutputFloor(int? maxTokens, int context) =>
        Math.Max(1, Math.Min(Math.Min(maxTokens ?? MaxOutputFloor, MaxOutputFloor), context / 4));

    /// <summary>A prompt of <paramref name="prompt"/> tokens that leaves less than <paramref name="floor"/> tokens of
    /// the context for the reply.</summary>
    private static ChatTurnException PromptTooLong(int prompt, int floor, int ctx, string field) =>
        new($"This model's maximum context length is {ctx} tokens. However, the prompt has {prompt} tokens and at least " +
            $"{floor} must be left for the reply, so the prompt may have at most {ctx - floor} tokens. Please reduce the " +
            "length of the messages.", field, "context_length_exceeded")
        {
            PromptTokens = prompt, ContextSize = ctx, OutputTokens = floor, MaxPromptTokens = ctx - floor,
        };

    /// <summary>A prompt that fits, with a token limit that does not (OpenAI's refusal, in its words).</summary>
    private static ChatTurnException OutputTooLong(int prompt, int maxTokens, int ctx, string field) =>
        new($"This model's maximum context length is {ctx} tokens. However, you requested {(long)prompt + maxTokens} tokens " +
            $"({prompt} in the messages, {maxTokens} in the completion). Please reduce the length of the messages or completion.",
            field, "context_length_exceeded")
        {
            PromptTokens = prompt, ContextSize = ctx, OutputTokens = maxTokens,
        };

    private static ChatTurnException TooLong(int ctx, int estimate, string field) =>
        PromptTooLong(estimate, OutputFloor(null, ctx), ctx, field);

    /// <summary>Tokenizes a chat with <paramref name="template"/> (<see cref="IChatTemplate.RenderSegments"/>): control
    /// tokens written inside message contents are not parsed (so content cannot inject &lt;|im_end|&gt; /
    /// &lt;|im_start|&gt;); the template's own tags are. Without such text in the data the ids are those of the whole
    /// rendered text. Images become their tokens (<see cref="Engine.TokenizePrompt"/>), placed by
    /// <paramref name="media"/>; without a vision encoder that is a <see cref="ChatTurnException.NeedsVision"/> error.
    /// Template errors are <see cref="ChatTurnException"/>s.</summary>
    public static List<int> Encode(IChatTemplate template, IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options,
        BpeTokenizer tok, Engine? engine, out string generationPrompt, out PromptMedia? media)
    {
        List<ChatSegment> segments;
        try
        {
            segments = template.RenderSegments(messages, options with { AddGenerationPrompt = true });
        }
        catch (ArgumentException e)
        {
            throw new ChatTurnException(e.Message, e.ParamName is "tools" or "tool_calls" ? e.ParamName : "messages");
        }
        catch (NotSupportedException e)
        {
            throw new ChatTurnException(e.Message, "messages");
        }
        generationPrompt = template.GenerationPrompt(options.EnableThinking, options.ReasoningEffort);
        media = null;
        if (!segments.Any(s => s.Image is not null))
        {
            return ChatTemplate.Tokenize(tok, segments);
        }
        if (engine?.Vision is null)
        {
            throw new ChatTurnException("The model takes no images: it has no vision encoder", "messages") { NeedsVision = true };
        }
        Prompt prompt = engine.TokenizePrompt(segments);
        media = prompt.Media;
        return [.. prompt];
    }

    /// <summary><see cref="Encode(IChatTemplate, IReadOnlyList{ChatMessage}, ChatTemplateOptions, BpeTokenizer, Engine?, out string, out PromptMedia?)"/>
    /// with the template <see cref="ChatTemplateOptions.Kind"/>, text only.</summary>
    public static List<int> Encode(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options, BpeTokenizer tok, out string generationPrompt) =>
        Encode(ChatTemplate.For(options.Kind), messages, options, tok, null, out generationPrompt, out _);

    /// <summary>Checks the knobs and applies them over the preset <paramref name="s"/>: a chat turn's or a text
    /// completion's request.</summary>
    public static GenerationRequest ApplyKnobs(GenerationKnobs k, Engine engine, List<int> prompt, SamplingOptions s, ChatFieldNames? names = null)
    {
        names ??= ChatFieldNames.OpenAi;
        if (prompt.Count == 0)
        {
            throw new ChatTurnException("The prompt is empty", "prompt");
        }
        if (k.MaxTokens is < 1)
        {
            throw new ChatTurnException($"'{names.MaxTokens}' must be at least 1", names.MaxTokens);
        }
        int ctx = engine.ContextSize;
        // Never a cut reply in place of an error: a prompt that leaves less than the output floor is refused, and so,
        // where the API refuses it (OpenAI), is a token limit beyond the room left.
        int floor = OutputFloor(k.MaxTokens, ctx);
        if ((long)prompt.Count + floor > ctx)
        {
            throw PromptTooLong(prompt.Count, floor, ctx, names.Messages);
        }
        int room = ctx - prompt.Count;
        if (k.MaxTokens > room && k.RefuseOutputBeyondContext)
        {
            throw OutputTooLong(prompt.Count, k.MaxTokens.Value, ctx, names.Messages);
        }
        if (k.Temperature is < 0 or > 2)
        {
            throw new ChatTurnException("'temperature' must be between 0 and 2", "temperature");
        }
        if (k.TopP is < 0 or > 1)
        {
            throw new ChatTurnException("'top_p' must be between 0 and 1", "top_p");
        }
        if (k.MinP is < 0 or > 1)
        {
            throw new ChatTurnException("'min_p' must be between 0 and 1", "min_p");
        }
        if (k.PresencePenalty is < -2 or > 2 || k.FrequencyPenalty is < -2 or > 2)
        {
            throw new ChatTurnException("Penalties must be between -2 and 2", k.PresencePenalty is < -2 or > 2 ? "presence_penalty" : "frequency_penalty");
        }
        if (k.RepeatPenalty is <= 0)
        {
            throw new ChatTurnException("'repeat_penalty' must be positive", "repeat_penalty");
        }
        if (k.RepeatLastN is < -1)
        {
            throw new ChatTurnException("'repeat_last_n' must be -1 (whole context), 0 (off) or positive", "repeat_last_n");
        }
        // llama.cpp convention: a negative seed (-1) asks for a random one.
        bool randomSeed = k.Seed is < 0;

        SamplingOptions sampling = new SamplingOverrides
        {
            Temperature = k.Temperature,
            TopP = k.TopP,
            TopK = k.TopK,
            MinP = k.MinP,
            PresencePenalty = k.PresencePenalty,
            FrequencyPenalty = k.FrequencyPenalty,
            RepeatPenalty = k.RepeatPenalty,
            Seed = k.Seed,
        }.Apply(s) with
        {
            // -1 means the whole context (llama.cpp); spelled out because the sampler's window arithmetic expects a size.
            PenaltyLastN = k.RepeatLastN is -1 ? ctx : k.RepeatLastN ?? s.PenaltyLastN,
        };
        if (randomSeed)
        {
            sampling = sampling with { Seed = null };
        }

        return new GenerationRequest
        {
            Prompt = prompt,
            Sampling = sampling,
            MaxTokens = Math.Min(k.MaxTokens ?? room, room),
            ContextSize = ctx,
            LimitedByContext = (k.MaxTokens ?? room) >= room,
            Stop = k.Stop,
            CachePrompt = k.CachePrompt,
            Grammar = k.Grammar,
        };
    }
}
