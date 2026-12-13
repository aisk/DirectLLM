using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents.Config;

/// <summary>Sets and removes one property of a JSON or JSONC file without re-serialising it (docs/design-app.md
/// 11.4, rule 1): <see cref="Utf8JsonReader"/> (comments and trailing commas allowed) finds the byte ranges of the
/// objects on the path, and the new text is spliced in with the file's own indentation and line endings, so comments,
/// key order and formatting outside the entry stay as they were. A file that does not parse, or whose path runs
/// through a value that is not an object, is refused with a <see cref="FormatException"/>.</summary>
public static partial class JsoncEditor
{
    private static readonly JsonReaderOptions Reader = new() { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true };

    private static readonly JsonSerializerOptions Writer = new() { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private sealed record Property(string Name, int NameStart, int ValueStart, int ValueEnd, ObjectSpan? Child);

    /// <summary>An object's <c>{</c> and <c>}</c> (byte offsets) and its properties.</summary>
    private sealed record ObjectSpan(int Open, int Close, List<Property> Properties);

    /// <summary><paramref name="text"/> with <c>path…[name] = value</c>: the property replaced when it exists, else
    /// added after the object's last property; missing objects on the path are created (their count in
    /// <paramref name="createdParents"/>), and an empty text becomes a new document.</summary>
    public static string Set(string text, IReadOnlyList<string> path, string name, JsonNode value, out int createdParents)
    {
        createdParents = 0;
        if (text.Trim().Length == 0)
        {
            createdParents = path.Count;
            JsonNode doc = Nest(path, name, value);
            string nl = text.Contains("\r\n") ? "\r\n" : "\n";
            return Format(doc, "", "  ", nl) + nl;
        }
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        ObjectSpan root = Parse(bytes);
        (string unit, string newline) = Style(text);
        ObjectSpan obj = root;
        int depth = 0;
        for (int i = 0; i < path.Count; i++)
        {
            Property? p = obj.Properties.LastOrDefault(x => x.Name == path[i]);
            if (p is null)
            {
                createdParents = path.Count - i;
                return Insert(bytes, obj, depth, path[i], Nest(path.Skip(i + 1).ToArray(), name, value), unit, newline);
            }
            obj = p.Child ?? throw new FormatException(Loc.Format("Agents_Json_NotAnObject", path[i]));
            depth++;
        }
        Property? existing = obj.Properties.LastOrDefault(x => x.Name == name);
        if (existing is not null)
        {
            string indent = Repeat(unit, depth + 1);
            return Splice(bytes, existing.ValueStart, existing.ValueEnd, Format(value, indent, unit, newline));
        }
        return Insert(bytes, obj, depth, name, value, unit, newline);
    }

    /// <summary><paramref name="text"/> without <c>path…[name]</c>, and without the last
    /// <paramref name="removeEmptyParents"/> objects of the path when that leaves them empty. Unchanged when the
    /// property is not there.</summary>
    public static string Remove(string text, IReadOnlyList<string> path, string name, int removeEmptyParents = 0)
    {
        if (text.Trim().Length == 0)
        {
            return text;
        }
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        if (Find(Parse(bytes), path) is not { } obj)
        {
            return text;
        }
        int index = obj.Properties.FindLastIndex(x => x.Name == name);
        if (index < 0)
        {
            return text;
        }
        string result;
        if (obj.Properties.Count == 1)
        {
            // Comments around the only property stay (an insertion into a comments-only object put it right after
            // the brace); with nothing else inside, the object becomes {}.
            Property only = obj.Properties[0];
            string rest = Encoding.UTF8.GetString(bytes, obj.Open + 1, only.NameStart - obj.Open - 1) +
                Encoding.UTF8.GetString(bytes, only.ValueEnd, obj.Close - only.ValueEnd);
            result = rest.Trim().Trim(',').Trim().Length == 0
                ? Splice(bytes, obj.Open + 1, obj.Close, "")
                : Splice(bytes, obj.Open + 1, only.ValueEnd, "");
        }
        else if (index == obj.Properties.Count - 1)
        {
            result = Splice(bytes, obj.Properties[index - 1].ValueEnd, obj.Properties[index].ValueEnd, "");
        }
        else
        {
            result = Splice(bytes, obj.Properties[index].NameStart, obj.Properties[index + 1].NameStart, "");
        }
        if (removeEmptyParents > 0 && path.Count > 0 && obj.Properties.Count == 1)
        {
            return Remove(result, path.Take(path.Count - 1).ToArray(), path[^1], removeEmptyParents - 1);
        }
        return result;
    }

    /// <summary>The text of <c>path…[name]</c>'s value as it is in the file, or null when it is not there (or the file
    /// does not parse).</summary>
    public static string? Get(string? text, IReadOnlyList<string> path, string name)
    {
        if (text is null || text.Trim().Length == 0)
        {
            return null;
        }
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        try
        {
            Property? p = Find(Parse(bytes), path)?.Properties.LastOrDefault(x => x.Name == name);
            return p is null ? null : Encoding.UTF8.GetString(bytes, p.ValueStart, p.ValueEnd - p.ValueStart);
        }
        catch (FormatException)
        {
            return null;
        }
    }

    /// <summary>Whether <paramref name="text"/> is an empty object (<c>{}</c> with only whitespace).</summary>
    public static bool IsEmptyObject(string text) => EmptyObject().IsMatch(text);

    [GeneratedRegex(@"^\s*\{\s*\}\s*$")]
    private static partial Regex EmptyObject();

    private static ObjectSpan? Find(ObjectSpan root, IReadOnlyList<string> path)
    {
        ObjectSpan? obj = root;
        foreach (string segment in path)
        {
            obj = obj.Properties.LastOrDefault(x => x.Name == segment)?.Child;
            if (obj is null)
            {
                return null;
            }
        }
        return obj;
    }

    private static string Insert(byte[] bytes, ObjectSpan obj, int depth, string name, JsonNode value, string unit, string newline)
    {
        string indent = Repeat(unit, depth + 1);
        string property = $"{JsonSerializer.Serialize(name, Writer)}: {Format(value, indent, unit, newline)}";
        if (obj.Properties.Count > 0)
        {
            int at = obj.Properties[^1].ValueEnd;
            return Splice(bytes, at, at, "," + newline + indent + property);
        }
        string inner = Encoding.UTF8.GetString(bytes, obj.Open + 1, obj.Close - obj.Open - 1);
        return inner.Trim().Length == 0
            ? Splice(bytes, obj.Open + 1, obj.Close, newline + indent + property + newline + Repeat(unit, depth))
            : Splice(bytes, obj.Open + 1, obj.Open + 1, newline + indent + property); // comments only: keep them after
    }

    /// <summary>{ path[0]: { path[1]: … { name: value } } }.</summary>
    private static JsonNode Nest(IReadOnlyList<string> path, string name, JsonNode value)
    {
        JsonNode node = new JsonObject { [name] = value.DeepClone() };
        for (int i = path.Count - 1; i >= 0; i--)
        {
            node = new JsonObject { [path[i]] = node };
        }
        return node;
    }

    /// <summary><paramref name="value"/> as indented JSON with <paramref name="unit"/> per level, its continuation
    /// lines starting at <paramref name="indent"/>.</summary>
    public static string Format(JsonNode value, string indent, string unit, string newline)
    {
        string[] lines = value.ToJsonString(Writer).Replace("\r\n", "\n").Split('\n');
        var text = new StringBuilder(lines[0]);
        for (int i = 1; i < lines.Length; i++)
        {
            string line = lines[i];
            int spaces = line.Length - line.TrimStart(' ').Length;
            text.Append(newline).Append(indent).Append(Repeat(unit, spaces / 2)).Append(line.AsSpan(spaces));
        }
        return text.ToString();
    }

    /// <summary>The file's indentation unit (the first indented property's whitespace; two spaces by default) and
    /// line ending.</summary>
    private static (string Unit, string Newline) Style(string text)
    {
        Match m = IndentedProperty().Match(text);
        return (m.Success ? m.Groups[1].Value : "  ", text.Contains("\r\n") ? "\r\n" : "\n");
    }

    [GeneratedRegex("\n([ \t]+)\"")]
    private static partial Regex IndentedProperty();

    private static string Repeat(string unit, int n) => string.Concat(Enumerable.Repeat(unit, n));

    private static string Splice(byte[] bytes, int start, int end, string insert)
    {
        byte[] middle = Encoding.UTF8.GetBytes(insert);
        var result = new byte[start + middle.Length + bytes.Length - end];
        bytes.AsSpan(0, start).CopyTo(result);
        middle.CopyTo(result.AsSpan(start));
        bytes.AsSpan(end).CopyTo(result.AsSpan(start + middle.Length));
        return Encoding.UTF8.GetString(result);
    }

    private static ObjectSpan Parse(byte[] bytes)
    {
        try
        {
            var reader = new Utf8JsonReader(bytes, Reader);
            if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
            {
                throw new FormatException(Loc.Get("Agents_Json_TopLevel"));
            }
            ObjectSpan root = ReadObject(ref reader);
            if (reader.Read())
            {
                throw new FormatException(Loc.Get("Agents_Json_MoreThanOne"));
            }
            return root;
        }
        catch (JsonException e)
        {
            throw new FormatException(Loc.Format("Agents_Json_InvalidWithReason", e.Message), e);
        }
    }

    /// <summary>Reads an object whose <c>{</c> the reader is on, up to its <c>}</c>.</summary>
    private static ObjectSpan ReadObject(ref Utf8JsonReader reader)
    {
        int open = (int)reader.TokenStartIndex;
        var properties = new List<Property>();
        while (reader.Read() && reader.TokenType == JsonTokenType.PropertyName)
        {
            string name = reader.GetString()!;
            int nameStart = (int)reader.TokenStartIndex;
            reader.Read();
            int valueStart = (int)reader.TokenStartIndex;
            ObjectSpan? child = null;
            int valueEnd;
            if (reader.TokenType == JsonTokenType.StartObject)
            {
                child = ReadObject(ref reader);
                valueEnd = child.Close + 1;
            }
            else
            {
                if (reader.TokenType == JsonTokenType.StartArray)
                {
                    reader.Skip();
                }
                valueEnd = (int)reader.BytesConsumed;
            }
            properties.Add(new Property(name, nameStart, valueStart, valueEnd, child));
        }
        if (reader.TokenType != JsonTokenType.EndObject)
        {
            throw new FormatException(Loc.Get("Agents_Json_Invalid"));
        }
        return new ObjectSpan(open, (int)reader.TokenStartIndex, properties);
    }
}
