using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>A tool call event while streaming: the first event of a call has its <see cref="Id"/> and <see cref="Name"/>
/// (and empty arguments), later ones append <see cref="Arguments"/> (JSON text) to it.</summary>
public sealed record ToolCallDelta(int Index, string? Id, string? Name, string Arguments);

/// <summary>A finished tool call: <see cref="Arguments"/> is a JSON object's text.</summary>
public sealed record ParsedToolCall(string Id, string Name, string Arguments);

/// <summary>The tools of a request as the parser needs them: the parameters of each function that are declared as
/// strings only (their XML values are never read as JSON).</summary>
public sealed class ToolSchemas
{
    private readonly Dictionary<string, HashSet<string>> _stringParams = new(StringComparer.Ordinal);

    public static ToolSchemas Empty { get; } = new([]);

    /// <param name="tools">OpenAI tool definitions (<c>{"type": "function", "function": {name, parameters}}</c>).</param>
    public ToolSchemas(IEnumerable<JsonNode> tools)
    {
        foreach (JsonNode tool in tools)
        {
            JsonNode? f = tool["function"] ?? tool;
            if (f?["name"] is not JsonValue nameValue || nameValue.GetValueKind() != JsonValueKind.String)
            {
                continue;
            }
            var strings = new HashSet<string>(StringComparer.Ordinal);
            if (f["parameters"]?["properties"] is JsonObject props)
            {
                foreach ((string key, JsonNode? schema) in props)
                {
                    if (IsStringOnly(schema?["type"]))
                    {
                        strings.Add(key);
                    }
                }
            }
            _stringParams[nameValue.GetValue<string>()] = strings;
        }
    }

    private static bool IsStringOnly(JsonNode? type) => type switch
    {
        JsonValue v when v.GetValueKind() == JsonValueKind.String => v.GetValue<string>() == "string",
        JsonArray a => a.Count > 0 && a.All(t => t is JsonValue v && v.GetValueKind() == JsonValueKind.String && v.GetValue<string>() == "string"),
        _ => false,
    };

    /// <summary>True if the parameter is declared as a string only.</summary>
    public bool IsString(string function, string parameter) =>
        _stringParams.TryGetValue(function, out HashSet<string>? s) && s.Contains(parameter);
}

/// <summary>Splits the content of a reply into answer text and tool calls, incrementally (<see cref="Push"/> any
/// pieces). Text that might start a &lt;tool_call&gt; is held back until resolved, and so is whitespace before it
/// (the templates put newlines between the answer and the calls). A Qwen3-Coder XML call is announced as soon as its
/// <c>&lt;function=name&gt;</c> line is complete and its arguments grow one parameter at a time; a JSON call is
/// emitted whole at its &lt;/tool_call&gt;. Values of XML parameters are typed like llama.cpp's parser: JSON if they
/// parse as JSON and the parameter is not declared as a string, else a string. Malformed calls are not lost: a call
/// whose start cannot be parsed comes out as answer text, and a call cut off after its start is closed with the
/// arguments seen so far (<see cref="Truncated"/>). In the bare-JSON syntax (Llama 3) a reply that starts with a JSON
/// object (after whitespace and <c>&lt;|python_tag|&gt;</c>) is held until the object closes and is a call if it has a
/// name; a reply that starts with anything else is answer text and streams right away.</summary>
public sealed class ToolCallParser
{
    public const string OpenTag = ChatTemplateBase.ToolCallOpen;
    public const string CloseTag = ChatTemplateBase.ToolCallClose;

    private const string FunctionOpen = "<function=";
    private const string FunctionClose = "</function>";
    private const string ParamOpen = "<parameter=";
    private const string ParamClose = "</parameter>";

    private static readonly JsonSerializerOptions Compact = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private enum State
    {
        Content,
        Call,
    }

    private readonly ToolCallSyntax _syntax;
    private readonly ToolSchemas _schemas;
    private readonly bool _parallel;
    private readonly Func<string> _newId;
    private readonly StringBuilder _buf = new();
    private readonly List<ParsedToolCall> _calls = [];
    private State _state;
    private bool _afterCall;

    // Bare JSON: the reply turned out to be an answer.
    private bool _plain;

    // The XML call in progress.
    private string? _id;
    private string? _name;
    private readonly StringBuilder _args = new();
    private int _paramCount;

    /// <param name="parallel">False: the reply ends after its first call (<see cref="Done"/>).</param>
    /// <param name="newId">Call ids; default "call_" and 24 random characters.</param>
    internal ToolCallParser(ToolCallSyntax syntax, ToolSchemas? schemas = null, bool parallel = true, Func<string>? newId = null)
    {
        _syntax = syntax;
        _schemas = schemas ?? ToolSchemas.Empty;
        _parallel = parallel;
        _newId = newId ?? NewCallId;
    }

    /// <summary>The finished calls so far.</summary>
    public IReadOnlyList<ParsedToolCall> Calls => _calls;

    /// <summary>True when a call was cut off by the end of the stream (it was closed with the arguments seen).</summary>
    public bool Truncated { get; private set; }

    /// <summary>True once nothing more is wanted: a call finished and parallel calls are off.</summary>
    public bool Done => !_parallel && _calls.Count > 0;

    public static string NewCallId()
    {
        const string Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        return "call_" + RandomNumberGenerator.GetString(Alphabet, 24);
    }

    /// <summary>Adds content text and returns the deltas that can be emitted now (answer text and tool call events).</summary>
    public List<TextDelta> Push(string text)
    {
        var output = new List<TextDelta>();
        if (text.Length == 0 || Done)
        {
            return output;
        }
        _buf.Append(text);
        Process(output, final: false);
        return output;
    }

    /// <summary>Resolves held-back text at the end of the stream.</summary>
    public List<TextDelta> Flush()
    {
        var output = new List<TextDelta>();
        if (!Done)
        {
            Process(output, final: true);
        }
        _buf.Clear();
        return output;
    }

    private void Process(List<TextDelta> output, bool final)
    {
        if (_syntax == ToolCallSyntax.BareJson)
        {
            ProcessBareJson(output, final);
            return;
        }
        while (!Done)
        {
            string all = _buf.ToString();
            if (_state == State.Content)
            {
                int at = all.IndexOf(OpenTag, StringComparison.Ordinal);
                if (at >= 0)
                {
                    // Whitespace between the answer and the call belongs to neither.
                    EmitText(output, all[..at].TrimEnd());
                    _buf.Clear().Append(all, at + OpenTag.Length, all.Length - at - OpenTag.Length);
                    _state = State.Call;
                    _id = null;
                    _name = null;
                    _args.Clear();
                    _paramCount = 0;
                    continue;
                }
                if (final)
                {
                    EmitText(output, all);
                    _buf.Clear();
                    return;
                }
                int hold = PartialSuffix(all, OpenTag);
                string ready = all[..^hold];
                // Trailing whitespace may turn out to precede a call: hold it too.
                string emit = ready.TrimEnd();
                EmitText(output, emit);
                _buf.Remove(0, emit.Length);
                return;
            }

            bool progressed = _syntax == ToolCallSyntax.Json ? ProcessJson(output, all, final) : ProcessXml(output, all, final);
            if (!progressed)
            {
                return;
            }
        }
    }

    /// <summary>Answer text; after a call, whitespace is dropped (the templates allow no text after the calls, but
    /// any that comes is kept).</summary>
    private void EmitText(List<TextDelta> output, string text)
    {
        if (_afterCall)
        {
            text = text.TrimStart();
            if (text.Length == 0)
            {
                return;
            }
            _afterCall = false;
        }
        if (text.Length == 0)
        {
            return;
        }
        if (output.Count > 0 && output[^1].ToolCall is null && !output[^1].IsReasoning)
        {
            output[^1] = output[^1] with { Text = output[^1].Text + text };
        }
        else
        {
            output.Add(new TextDelta(false, text));
        }
    }

    /// <summary>The call failed to parse: its text, tag included, becomes answer text, and parsing goes on after it.</summary>
    private void Malformed(List<TextDelta> output, string callText, string rest)
    {
        EmitText(output, OpenTag + callText);
        _buf.Clear().Append(rest);
        _state = State.Content;
    }

    private void Finish(List<TextDelta> output, string rest)
    {
        _buf.Clear().Append(rest);
        _state = State.Content;
        _afterCall = true;
    }

    // ------------------------------------------------------------------ JSON (Qwen3)

    private bool ProcessJson(List<TextDelta> output, string all, bool final)
    {
        int close = all.IndexOf(CloseTag, StringComparison.Ordinal);
        if (close < 0)
        {
            if (final)
            {
                // Cut off: try what is there (the closing tag may be all that is missing).
                if (!TryJsonCall(output, all))
                {
                    Malformed(output, all, "");
                }
                else
                {
                    Truncated = true;
                    Finish(output, "");
                }
                return !Done && _buf.Length > 0;
            }
            return false;
        }
        string body = all[..close];
        string rest = all[(close + CloseTag.Length)..];
        if (TryJsonCall(output, body))
        {
            Finish(output, rest);
        }
        else
        {
            Malformed(output, body + CloseTag, rest);
        }
        return true;
    }

    private bool TryJsonCall(List<TextDelta> output, string body)
    {
        JsonNode? node;
        try
        {
            node = JsonNode.Parse(body.Trim());
        }
        catch (JsonException)
        {
            return false;
        }
        if (node is not JsonObject o)
        {
            return false;
        }
        JsonNode? nameNode = o["name"];
        JsonNode? args = o["arguments"] ?? o["parameters"];
        if (nameNode is null && _syntax == ToolCallSyntax.BareJson)
        {
            // Small Llama 3 models also name the function under "function": a string, or an object with the call.
            nameNode = o["function"] is JsonObject f ? f["name"] : o["function"];
            args ??= o["function"] is JsonObject g ? g["arguments"] ?? g["parameters"] : null;
        }
        if (nameNode is not JsonValue nv || nv.GetValueKind() != JsonValueKind.String)
        {
            return false;
        }
        string arguments = args switch
        {
            null => "{}",
            JsonValue s when s.GetValueKind() == JsonValueKind.String => s.GetValue<string>(), // already JSON text
            _ => args.ToJsonString(Compact),
        };
        string id = _newId();
        string name = nv.GetValue<string>();
        int index = _calls.Count;
        output.Add(new TextDelta(false, "", new ToolCallDelta(index, id, name, "")));
        output.Add(new TextDelta(false, "", new ToolCallDelta(index, null, null, arguments)));
        _calls.Add(new ParsedToolCall(id, name, arguments));
        return true;
    }

    // ------------------------------------------------------------------ bare JSON (Llama 3)

    private void ProcessBareJson(List<TextDelta> output, bool final)
    {
        while (!Done)
        {
            string all = _buf.ToString();
            if (_plain)
            {
                EmitText(output, all);
                _buf.Clear();
                return;
            }
            string s = all.TrimStart();
            if (_calls.Count > 0 && s.StartsWith(';'))
            {
                // Calls may follow each other, separated by whitespace or a semicolon.
                s = s[1..].TrimStart();
            }
            bool tagged = s.StartsWith(Llama3ChatTemplate.PythonTag, StringComparison.Ordinal);
            if (tagged)
            {
                s = s[Llama3ChatTemplate.PythonTag.Length..].TrimStart();
            }
            else if (s.Length > 0 && !final && Llama3ChatTemplate.PythonTag.StartsWith(s, StringComparison.Ordinal))
            {
                return; // could still become the tag
            }
            if (s.Length == 0)
            {
                if (final)
                {
                    EmitText(output, tagged || _calls.Count > 0 ? "" : all);
                    _buf.Clear();
                }
                return;
            }
            if (s[0] != '{')
            {
                _plain = true;
                continue;
            }
            int end = JsonObjectEnd(s);
            if (end < 0)
            {
                if (!final)
                {
                    return;
                }
                if (_calls.Count > 0)
                {
                    // Another call cut off: its name and arguments are lost.
                    Truncated = true;
                    _buf.Clear();
                    return;
                }
                // Cut off before the object closed: the text is the answer.
                _plain = true;
                continue;
            }
            if (!TryJsonCall(output, s[..end]))
            {
                _plain = true;
                continue;
            }
            Finish(output, s[end..]);
        }
    }

    /// <summary>The length of the JSON object <paramref name="s"/> starts with (its closing brace included), or -1
    /// while it is open.</summary>
    private static int JsonObjectEnd(string s)
    {
        int depth = 0;
        bool inString = false, escaped = false;
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (inString)
            {
                if (escaped)
                {
                    escaped = false;
                }
                else if (c == '\\')
                {
                    escaped = true;
                }
                else if (c == '"')
                {
                    inString = false;
                }
                continue;
            }
            if (c == '"')
            {
                inString = true;
            }
            else if (c is '{' or '[')
            {
                depth++;
            }
            else if (c is '}' or ']' && --depth == 0)
            {
                return i + 1;
            }
        }
        return -1;
    }

    // ------------------------------------------------------------------ XML (Qwen3.5, Qwen4)

    private bool ProcessXml(List<TextDelta> output, string all, bool final)
    {
        if (_name is null)
        {
            // Expect "<function=name>" after optional whitespace.
            string trimmed = all.TrimStart();
            if (trimmed.Length == 0 || (trimmed.Length < FunctionOpen.Length && FunctionOpen.StartsWith(trimmed, StringComparison.Ordinal)))
            {
                if (final)
                {
                    Malformed(output, all, "");
                    return false;
                }
                return false;
            }
            if (!trimmed.StartsWith(FunctionOpen, StringComparison.Ordinal))
            {
                Malformed(output, "", all);
                return true;
            }
            int gt = trimmed.IndexOf('>', FunctionOpen.Length);
            int nl = trimmed.IndexOf('\n', FunctionOpen.Length);
            if (gt < 0 || (nl >= 0 && nl < gt))
            {
                if (final || nl >= 0)
                {
                    Malformed(output, "", all);
                    return true;
                }
                return false;
            }
            string name = trimmed[FunctionOpen.Length..gt].Trim();
            if (name.Length == 0)
            {
                Malformed(output, "", all);
                return true;
            }
            _name = name;
            _id = _newId();
            output.Add(new TextDelta(false, "", new ToolCallDelta(_calls.Count, _id, _name, "")));
            _buf.Clear().Append(trimmed, gt + 1, trimmed.Length - gt - 1);
            return true;
        }

        // Inside the function: parameters, then </function> and </tool_call>.
        string s = all.TrimStart();
        if (s.StartsWith(ParamOpen, StringComparison.Ordinal))
        {
            int gt = s.IndexOf('>', ParamOpen.Length);
            if (gt < 0)
            {
                return final && CloseXml(output, "", truncated: true);
            }
            string key = s[ParamOpen.Length..gt].Trim();
            string valueAndRest = s[(gt + 1)..];
            // The value ends at </parameter>; a model that leaves it out ends it at the next parameter or the end of
            // the function.
            int end = valueAndRest.IndexOf(ParamClose, StringComparison.Ordinal);
            int skip = ParamClose.Length;
            if (end < 0)
            {
                int next = IndexOfAny(valueAndRest, [ParamOpen, FunctionClose, CloseTag]);
                if (next < 0)
                {
                    return final && CloseXml(output, "", truncated: true);
                }
                end = next;
                skip = 0;
            }
            AddParameter(output, key, valueAndRest[..end]);
            _buf.Clear().Append(valueAndRest, end + skip, valueAndRest.Length - end - skip);
            return true;
        }
        if (s.StartsWith(FunctionClose, StringComparison.Ordinal))
        {
            string after = s[FunctionClose.Length..];
            string afterTrim = after.TrimStart();
            if (afterTrim.StartsWith(CloseTag, StringComparison.Ordinal))
            {
                return CloseXml(output, afterTrim[CloseTag.Length..], truncated: false);
            }
            if (afterTrim.Length == 0 || CloseTag.StartsWith(afterTrim, StringComparison.Ordinal))
            {
                // </tool_call> may still come; at the end it is only missing.
                return final && CloseXml(output, "", truncated: false);
            }
            // Something else after </function>: the call is complete anyway.
            return CloseXml(output, after, truncated: false);
        }
        if (s.StartsWith(CloseTag, StringComparison.Ordinal))
        {
            return CloseXml(output, s[CloseTag.Length..], truncated: false);
        }
        if (s.Length == 0 || ParamOpen.StartsWith(s, StringComparison.Ordinal) || FunctionClose.StartsWith(s, StringComparison.Ordinal) ||
            CloseTag.StartsWith(s, StringComparison.Ordinal))
        {
            return final && CloseXml(output, "", truncated: true);
        }
        // Text the format does not allow inside a function: close the call here and keep the text as answer.
        return CloseXml(output, s, truncated: false);
    }

    private void AddParameter(List<TextDelta> output, string key, string raw)
    {
        // The template writes "\n" around each value.
        string value = raw.StartsWith('\n') ? raw[1..] : raw;
        value = value.EndsWith('\n') ? value[..^1] : value;
        string json = _schemas.IsString(_name!, key) ? JsonString(value) : JsonOrString(value);
        string piece = (_paramCount == 0 ? "{" : ", ") + JsonString(key) + ": " + json;
        _paramCount++;
        _args.Append(piece);
        output.Add(new TextDelta(false, "", new ToolCallDelta(_calls.Count, null, null, piece)));
    }

    private bool CloseXml(List<TextDelta> output, string rest, bool truncated)
    {
        string piece = _paramCount == 0 ? "{}" : "}";
        _args.Append(piece);
        output.Add(new TextDelta(false, "", new ToolCallDelta(_calls.Count, null, null, piece)));
        _calls.Add(new ParsedToolCall(_id!, _name!, _args.ToString()));
        Truncated |= truncated;
        _name = null;
        _id = null;
        Finish(output, rest);
        return true;
    }

    private static string JsonString(string s) => JsonSerializer.Serialize(s, Compact);

    private static string JsonOrString(string value)
    {
        string t = value.Trim();
        if (t.Length > 0)
        {
            try
            {
                return JsonNode.Parse(t)?.ToJsonString(Compact) ?? "null";
            }
            catch (JsonException)
            {
            }
        }
        return JsonString(value);
    }

    private static int IndexOfAny(string s, string[] needles)
    {
        int best = -1;
        foreach (string n in needles)
        {
            int i = s.IndexOf(n, StringComparison.Ordinal);
            if (i >= 0 && (best < 0 || i < best))
            {
                best = i;
            }
        }
        return best;
    }

    internal static int PartialSuffix(string text, string tag) => ThinkParser.PartialSuffix(text, tag);
}
