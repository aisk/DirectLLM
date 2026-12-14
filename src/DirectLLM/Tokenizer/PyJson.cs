using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace DirectLLM.Tokenizer;

/// <summary>JSON text as the chat templates print it: Python's <c>json.dumps(x, ensure_ascii=False)</c> (the
/// <c>tojson</c> filter of transformers and llama.cpp), with ", " and ": " separators, keys in their given order, and
/// only quotes, backslashes and control characters escaped. Numbers keep their JSON text.</summary>
internal static class PyJson
{
    public static string Dumps(JsonNode? node)
    {
        var sb = new StringBuilder();
        Write(sb, node, 0, 0);
        return sb.ToString();
    }

    /// <summary><c>json.dumps(x, ensure_ascii=False, indent=<paramref name="indent"/>)</c>: each member and element
    /// on its own line, indented by level, with "," between them and ": " after keys; empty containers stay
    /// <c>{}</c> and <c>[]</c> (the Llama 3 template's <c>tojson(indent=4)</c>).</summary>
    public static string Dumps(JsonNode? node, int indent)
    {
        var sb = new StringBuilder();
        Write(sb, node, indent, 0);
        return sb.ToString();
    }

    private static void NewLine(StringBuilder sb, int indent, int level) =>
        sb.Append('\n').Append(' ', indent * level);

    /// <summary>Python's <c>str(x)</c> of a JSON value (the Qwen3.5 template's <c>| string</c>): strings as they are,
    /// True / False / None, numbers as written; objects and arrays never reach it (the template uses tojson).</summary>
    public static string Str(JsonNode? node) => node switch
    {
        null => "None",
        JsonValue v when v.GetValueKind() == JsonValueKind.String => v.GetValue<string>(),
        JsonValue v when v.GetValueKind() == JsonValueKind.True => "True",
        JsonValue v when v.GetValueKind() == JsonValueKind.False => "False",
        _ => Dumps(node),
    };

    private static void Write(StringBuilder sb, JsonNode? node, int indent, int level)
    {
        switch (node)
        {
            case null:
                sb.Append("null");
                break;
            case JsonObject o:
                sb.Append('{');
                bool first = true;
                foreach (KeyValuePair<string, JsonNode?> kv in o)
                {
                    if (!first)
                    {
                        sb.Append(indent > 0 ? "," : ", ");
                    }
                    if (indent > 0)
                    {
                        NewLine(sb, indent, level + 1);
                    }
                    first = false;
                    WriteString(sb, kv.Key);
                    sb.Append(": ");
                    Write(sb, kv.Value, indent, level + 1);
                }
                if (indent > 0 && o.Count > 0)
                {
                    NewLine(sb, indent, level);
                }
                sb.Append('}');
                break;
            case JsonArray a:
                sb.Append('[');
                for (int i = 0; i < a.Count; i++)
                {
                    if (i > 0)
                    {
                        sb.Append(indent > 0 ? "," : ", ");
                    }
                    if (indent > 0)
                    {
                        NewLine(sb, indent, level + 1);
                    }
                    Write(sb, a[i], indent, level + 1);
                }
                if (indent > 0 && a.Count > 0)
                {
                    NewLine(sb, indent, level);
                }
                sb.Append(']');
                break;
            case JsonValue v:
                switch (v.GetValueKind())
                {
                    case JsonValueKind.String:
                        WriteString(sb, v.GetValue<string>());
                        break;
                    case JsonValueKind.True:
                        sb.Append("true");
                        break;
                    case JsonValueKind.False:
                        sb.Append("false");
                        break;
                    case JsonValueKind.Null:
                        sb.Append("null");
                        break;
                    default:
                        sb.Append(v.ToJsonString());
                        break;
                }
                break;
        }
    }

    private static void WriteString(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                default:
                    if (c < 0x20)
                    {
                        sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    }
                    else
                    {
                        sb.Append(c);
                    }
                    break;
            }
        }
        sb.Append('"');
    }
}
