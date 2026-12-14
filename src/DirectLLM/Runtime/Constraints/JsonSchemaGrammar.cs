using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using static DirectLLM.Runtime.Constraints.GrammarBuilder;

namespace DirectLLM.Runtime.Constraints;

/// <summary>A JSON schema that is invalid or uses a feature the grammar compiler does not support.</summary>
public sealed class JsonSchemaException(string message) : ArgumentException(message);

/// <summary>Compiles a JSON schema to a <see cref="Grammar"/> of the JSON texts it accepts.
///
/// Supported: <c>type</c> (object, array, string, number, integer, boolean, null, or a list of them),
/// <c>properties</c> with <c>required</c> (properties come in the declared order; optional ones may be left out),
/// <c>additionalProperties</c> (absent or false: no other keys; true or a schema: more keys after the declared ones),
/// <c>items</c>, <c>minItems</c> / <c>maxItems</c> (up to 64), <c>enum</c>, <c>const</c>, <c>anyOf</c> / <c>oneOf</c>
/// (any branch), <c>allOf</c> with one schema, <c>nullable</c>, local <c>$ref</c> (<c>#</c>, <c>#/$defs/...</c>,
/// <c>#/definitions/...</c>, recursion allowed), and <c>true</c> / <c>{}</c> (any JSON value).
///
/// Accepted but not enforced: <c>format</c>, <c>pattern</c>, <c>minLength</c> / <c>maxLength</c>, <c>minimum</c> /
/// <c>maximum</c> and the exclusive bounds, <c>multipleOf</c>, <c>uniqueItems</c>, <c>minProperties</c> /
/// <c>maxProperties</c>, and the annotations (<c>title</c>, <c>description</c>, <c>default</c>, <c>examples</c>).
///
/// Rejected: <c>allOf</c> with several schemas, <c>not</c>, <c>if</c> / <c>then</c> / <c>else</c>,
/// <c>prefixItems</c>, <c>patternProperties</c>, remote <c>$ref</c>s and the <c>false</c> schema.
///
/// The output is bounded where a model could otherwise run on forever: whitespace between tokens (at most 32
/// characters), integer digits (16) and fraction digits (16). Numbers are written in JSON syntax; enum and const
/// values compactly, as <c>System.Text.Json</c> writes them.</summary>
internal static class JsonSchemaGrammar
{
    private const int MaxWhitespace = 32;
    private const int MaxIntDigits = 16;
    private const int MaxFracDigits = 16;
    private const int MaxCountedItems = 64;

    private static readonly JsonSerializerOptions Compact = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static readonly HashSet<string> Rejected = ["not", "if", "then", "else", "prefixItems", "patternProperties", "dependentSchemas"];

    public static Grammar Compile(string schema)
    {
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(schema);
        }
        catch (JsonException e)
        {
            throw new JsonSchemaException($"The JSON schema is not valid JSON: {e.Message}");
        }
        using (doc)
        {
            return Compile(doc.RootElement);
        }
    }

    public static Grammar Compile(JsonElement schema) => new Compiler(schema.Clone()).Build(c => c.Value(schema, "#"));

    /// <summary>Any JSON object.</summary>
    public static Grammar AnyObject()
    {
        JsonElement empty = JsonDocument.Parse("{}").RootElement.Clone();
        return new Compiler(empty).Build(c => c.AnyObject());
    }

    private sealed class Compiler(JsonElement root)
    {
        private readonly GrammarBuilder _b = new();
        private readonly Dictionary<string, int> _refs = new(StringComparer.Ordinal);
        private int _ws = -1, _string = -1, _number = -1, _integer = -1, _value = -1, _object = -1, _array = -1, _depth;

        public Grammar Build(Func<Compiler, int> value)
        {
            int v = value(this);
            int top = _b.Rule(Seq(Ws, v, Ws));
            return _b.Build(top);
        }

        private int Ws
        {
            get
            {
                if (_ws < 0)
                {
                    _ws = _b.Repeat([_b.Any(" \t\n")], 0, MaxWhitespace);
                }
                return _ws;
            }
        }

        private Sym[] Lit(string s) => _b.Literal(s);

        /// <summary>A rule for the values <paramref name="schema"/> accepts (no surrounding whitespace).</summary>
        public int Value(JsonElement schema, string path)
        {
            if (++_depth > 256)
            {
                throw new JsonSchemaException("The JSON schema nests too deeply");
            }
            try
            {
                return ValueCore(schema, path);
            }
            finally
            {
                _depth--;
            }
        }

        private int ValueCore(JsonElement s, string path)
        {
            switch (s.ValueKind)
            {
                case JsonValueKind.True:
                    return AnyValue();
                case JsonValueKind.False:
                    throw new JsonSchemaException($"{path}: the 'false' schema accepts nothing");
                case JsonValueKind.Object:
                    break;
                default:
                    throw new JsonSchemaException($"{path}: a schema must be an object or a boolean");
            }
            foreach (JsonProperty p in s.EnumerateObject())
            {
                if (Rejected.Contains(p.Name))
                {
                    throw new JsonSchemaException($"{path}: '{p.Name}' is not supported");
                }
            }
            if (s.TryGetProperty("$ref", out JsonElement r))
            {
                return Reference(r, path);
            }
            if (s.TryGetProperty("const", out JsonElement c))
            {
                return _b.Rule(Lit(c.ValueKind == JsonValueKind.Undefined ? "null" : JsonNode.Parse(c.GetRawText())?.ToJsonString(Compact) ?? "null"));
            }
            if (s.TryGetProperty("enum", out JsonElement e))
            {
                if (e.ValueKind != JsonValueKind.Array || e.GetArrayLength() == 0)
                {
                    throw new JsonSchemaException($"{path}: 'enum' must be a non-empty array");
                }
                int rule = _b.NewRule();
                foreach (JsonElement v in e.EnumerateArray())
                {
                    _b.Add(rule, Lit(JsonNode.Parse(v.GetRawText())?.ToJsonString(Compact) ?? "null"));
                }
                return rule;
            }
            foreach (string key in new[] { "anyOf", "oneOf" })
            {
                if (s.TryGetProperty(key, out JsonElement any))
                {
                    if (any.ValueKind != JsonValueKind.Array || any.GetArrayLength() == 0)
                    {
                        throw new JsonSchemaException($"{path}: '{key}' must be a non-empty array");
                    }
                    int rule = _b.NewRule();
                    int i = 0;
                    foreach (JsonElement branch in any.EnumerateArray())
                    {
                        _b.Add(rule, R(Value(Merge(s, branch, key), $"{path}/{key}/{i++}")));
                    }
                    return Nullable(s, rule);
                }
            }
            if (s.TryGetProperty("allOf", out JsonElement all))
            {
                if (all.ValueKind != JsonValueKind.Array || all.GetArrayLength() != 1)
                {
                    throw new JsonSchemaException($"{path}: 'allOf' is supported only with a single schema");
                }
                return Nullable(s, Value(Merge(s, all[0], "allOf"), $"{path}/allOf/0"));
            }

            if (s.TryGetProperty("type", out JsonElement type))
            {
                if (type.ValueKind == JsonValueKind.String)
                {
                    return Nullable(s, Typed(s, type.GetString()!, path));
                }
                if (type.ValueKind == JsonValueKind.Array && type.GetArrayLength() > 0)
                {
                    int rule = _b.NewRule();
                    foreach (JsonElement t in type.EnumerateArray())
                    {
                        if (t.ValueKind != JsonValueKind.String)
                        {
                            throw new JsonSchemaException($"{path}: 'type' must be a string or an array of strings");
                        }
                        _b.Add(rule, R(Typed(s, t.GetString()!, path)));
                    }
                    return Nullable(s, rule);
                }
                throw new JsonSchemaException($"{path}: 'type' must be a string or an array of strings");
            }
            // No type: inferred from the keywords, else any value.
            if (s.TryGetProperty("properties", out _) || s.TryGetProperty("additionalProperties", out _) || s.TryGetProperty("required", out _))
            {
                return Nullable(s, Typed(s, "object", path));
            }
            if (s.TryGetProperty("items", out _) || s.TryGetProperty("minItems", out _) || s.TryGetProperty("maxItems", out _))
            {
                return Nullable(s, Typed(s, "array", path));
            }
            return AnyValue();
        }

        /// <summary>A branch of anyOf/oneOf/allOf with the parent's other keywords (e.g. a type beside the anyOf).</summary>
        private static JsonElement Merge(JsonElement parent, JsonElement branch, string skip)
        {
            if (branch.ValueKind != JsonValueKind.Object)
            {
                return branch;
            }
            var merged = new JsonObject();
            foreach (JsonProperty p in parent.EnumerateObject())
            {
                if (p.Name != skip && p.Name is not ("$defs" or "definitions" or "nullable"))
                {
                    merged[p.Name] = JsonNode.Parse(p.Value.GetRawText());
                }
            }
            foreach (JsonProperty p in branch.EnumerateObject())
            {
                merged[p.Name] = JsonNode.Parse(p.Value.GetRawText());
            }
            return JsonDocument.Parse(merged.ToJsonString()).RootElement.Clone();
        }

        /// <summary>OpenAPI's <c>nullable: true</c>: the value or null.</summary>
        private int Nullable(JsonElement s, int rule) =>
            s.TryGetProperty("nullable", out JsonElement n) && n.ValueKind == JsonValueKind.True ? _b.Rule([R(rule)], Lit("null")) : rule;

        private int Reference(JsonElement r, string path)
        {
            if (r.ValueKind != JsonValueKind.String)
            {
                throw new JsonSchemaException($"{path}: '$ref' must be a string");
            }
            string reference = r.GetString()!;
            if (_refs.TryGetValue(reference, out int known))
            {
                return known;
            }
            JsonElement target;
            if (reference == "#")
            {
                target = root;
            }
            else if (reference.StartsWith("#/", StringComparison.Ordinal))
            {
                target = root;
                foreach (string raw in reference[2..].Split('/'))
                {
                    string part = Uri.UnescapeDataString(raw).Replace("~1", "/").Replace("~0", "~");
                    if (target.ValueKind != JsonValueKind.Object || !target.TryGetProperty(part, out target))
                    {
                        throw new JsonSchemaException($"{path}: '$ref' {reference} does not resolve");
                    }
                }
            }
            else
            {
                throw new JsonSchemaException($"{path}: only local '$ref's (#/...) are supported, not {reference}");
            }
            // The rule exists before its body so a recursive reference finds it.
            int rule = _b.NewRule();
            _refs[reference] = rule;
            _b.Add(rule, R(Value(target, reference)));
            return rule;
        }

        private int Typed(JsonElement s, string type, string path) => type switch
        {
            "string" => String(),
            "number" => Number(),
            "integer" => Integer(),
            "boolean" => _b.Rule(Lit("true"), Lit("false")),
            "null" => _b.Rule(Lit("null")),
            "object" => Object(s, path),
            "array" => Array(s, path),
            _ => throw new JsonSchemaException($"{path}: unknown type '{type}'"),
        };

        private int String()
        {
            if (_string >= 0)
            {
                return _string;
            }
            Sym cont = _b.Range((0x80, 0xBF));
            Sym hex = _b.Range(((byte)'0', (byte)'9'), ((byte)'a', (byte)'f'), ((byte)'A', (byte)'F'));
            int ch = _b.Rule(
                [_b.RangeExcept((0x20, 0x7F), "\"\\")],
                Seq(_b.Byte((byte)'\\'), _b.Any("\"\\/bfnrt")),
                Seq(_b.Byte((byte)'\\'), _b.Byte((byte)'u'), hex, hex, hex, hex),
                [_b.Range((0xC2, 0xDF)), cont],
                [_b.Range((0xE0, 0xEF)), cont, cont],
                [_b.Range((0xF0, 0xF4)), cont, cont, cont]);
            int chars = _b.NewRule();
            _b.Add(chars, _b.Byte((byte)'"'));
            _b.Add(chars, R(ch), R(chars));
            _string = _b.Rule(Seq(_b.Byte((byte)'"'), chars));
            return _string;
        }

        private int Digits(int min, int max) => _b.Repeat([_b.Range(((byte)'0', (byte)'9'))], min, max);

        private int IntPart() => _b.Rule(
            Seq(_b.Byte((byte)'0')),
            Seq(_b.Range(((byte)'1', (byte)'9')), Digits(0, MaxIntDigits - 1)));

        private int Integer()
        {
            if (_integer < 0)
            {
                int ip = IntPart();
                _integer = _b.Rule([R(ip)], Seq(_b.Byte((byte)'-'), ip));
            }
            return _integer;
        }

        private int Number()
        {
            if (_number < 0)
            {
                int frac = _b.Rule([], Seq(_b.Byte((byte)'.'), Digits(1, MaxFracDigits)));
                int sign = _b.Rule([], [_b.Any("+-")]);
                int exp = _b.Rule([], Seq(_b.Any("eE"), sign, Digits(1, 3)));
                _number = _b.Rule(Seq(Integer(), frac, exp));
            }
            return _number;
        }

        private int Object(JsonElement s, string path)
        {
            var props = new List<(string Name, JsonElement Schema)>();
            if (s.TryGetProperty("properties", out JsonElement p))
            {
                if (p.ValueKind != JsonValueKind.Object)
                {
                    throw new JsonSchemaException($"{path}: 'properties' must be an object");
                }
                props.AddRange(p.EnumerateObject().Select(x => (x.Name, x.Value)));
            }
            var required = new HashSet<string>(StringComparer.Ordinal);
            if (s.TryGetProperty("required", out JsonElement req))
            {
                if (req.ValueKind != JsonValueKind.Array || req.EnumerateArray().Any(x => x.ValueKind != JsonValueKind.String))
                {
                    throw new JsonSchemaException($"{path}: 'required' must be an array of strings");
                }
                required.UnionWith(req.EnumerateArray().Select(x => x.GetString()!));
            }
            foreach (string name in required)
            {
                if (!props.Any(x => x.Name == name))
                {
                    // A required key without a schema of its own: any value.
                    props.Add((name, default));
                }
            }
            // Extra keys: absent or false allow none once properties are declared; without properties any keys.
            int? extra = null;
            if (s.TryGetProperty("additionalProperties", out JsonElement ap))
            {
                extra = ap.ValueKind switch
                {
                    JsonValueKind.False => null,
                    JsonValueKind.True => AnyValue(),
                    JsonValueKind.Object => Value(ap, $"{path}/additionalProperties"),
                    _ => throw new JsonSchemaException($"{path}: 'additionalProperties' must be a boolean or a schema"),
                };
            }
            else if (props.Count == 0)
            {
                extra = AnyValue();
            }

            // Rules rest[i, comma]: the properties from i on, comma = whether one has been written already.
            int n = props.Count;
            var rest = new int[n + 1, 2];
            int ws = Ws;
            Sym[] sep = Seq(_b.Byte((byte)','), ws);
            for (int c = 0; c < 2; c++)
            {
                rest[n, c] = _b.NewRule();
                _b.Add(rest[n, c]);
                if (extra is int x)
                {
                    // Any number of further "key": value pairs.
                    int more = _b.NewRule();
                    _b.Add(more);
                    _b.Add(more, Seq(sep, String(), ws, _b.Byte((byte)':'), ws, x, ws, more));
                    _b.Add(rest[n, c], Seq(c == 1 ? sep : [], String(), ws, _b.Byte((byte)':'), ws, x, ws, more));
                }
            }
            for (int i = n - 1; i >= 0; i--)
            {
                (string name, JsonElement schema) = props[i];
                int value = schema.ValueKind == JsonValueKind.Undefined ? AnyValue() : Value(schema, $"{path}/properties/{name}");
                Sym[] kv = Seq(Lit(JsonValue.Create(name).ToJsonString(Compact)), ws, _b.Byte((byte)':'), ws, value, ws);
                for (int c = 0; c < 2; c++)
                {
                    rest[i, c] = _b.NewRule();
                    _b.Add(rest[i, c], Seq(c == 1 ? sep : [], kv, rest[i + 1, 1]));
                    if (!required.Contains(name))
                    {
                        _b.Add(rest[i, c], R(rest[i + 1, c]));
                    }
                }
            }
            return _b.Rule(Seq(_b.Byte((byte)'{'), ws, rest[0, 0], _b.Byte((byte)'}')));
        }

        private int Array(JsonElement s, string path)
        {
            int item;
            if (s.TryGetProperty("items", out JsonElement items) && items.ValueKind != JsonValueKind.Null)
            {
                item = Value(items, $"{path}/items");
            }
            else
            {
                item = AnyValue();
            }
            int min = Count(s, "minItems", path) ?? 0;
            int? max = Count(s, "maxItems", path);
            if (max < min)
            {
                throw new JsonSchemaException($"{path}: 'maxItems' is less than 'minItems'");
            }
            return ArrayOf(item, Math.Min(min, MaxCountedItems), max is int m && m <= MaxCountedItems ? m : null);
        }

        private static int? Count(JsonElement s, string name, string path)
        {
            if (!s.TryGetProperty(name, out JsonElement v) || v.ValueKind == JsonValueKind.Null)
            {
                return null;
            }
            if (v.ValueKind != JsonValueKind.Number || !v.TryGetInt32(out int n) || n < 0)
            {
                throw new JsonSchemaException($"{path}: '{name}' must be a non-negative integer");
            }
            return n;
        }

        /// <summary>"[" items "]" with between <paramref name="min"/> and <paramref name="max"/> items.</summary>
        private int ArrayOf(int item, int min, int? max)
        {
            int ws = Ws;
            Sym[] it = Seq(item, ws);
            Sym close = _b.Byte((byte)']');
            Sym[] sep = Seq(_b.Byte((byte)','), ws);
            // after[k]: what follows the k-th item (k >= 1).
            int top = max ?? Math.Max(min, 1);
            var after = new int[top + 1];
            for (int k = top; k >= 1; k--)
            {
                after[k] = _b.NewRule();
                if (k >= min)
                {
                    _b.Add(after[k], close);
                }
                if (max is null && k == top)
                {
                    _b.Add(after[k], Seq(sep, it, after[k]));
                }
                else if (k < top)
                {
                    _b.Add(after[k], Seq(sep, it, after[k + 1]));
                }
            }
            int rule = _b.NewRule();
            if (min == 0)
            {
                _b.Add(rule, Seq(_b.Byte((byte)'['), ws, close));
            }
            if (top >= 1 && (max is null || max >= 1))
            {
                _b.Add(rule, Seq(_b.Byte((byte)'['), ws, it, after[1]));
            }
            return rule;
        }

        /// <summary>Any JSON value.</summary>
        private int AnyValue()
        {
            if (_value >= 0)
            {
                return _value;
            }
            _value = _b.NewRule();
            _b.Add(_value, R(AnyObject()));
            _b.Add(_value, R(AnyArray()));
            _b.Add(_value, R(String()));
            _b.Add(_value, R(Number()));
            _b.Add(_value, Lit("true"));
            _b.Add(_value, Lit("false"));
            _b.Add(_value, Lit("null"));
            return _value;
        }

        public int AnyObject()
        {
            if (_object >= 0)
            {
                return _object;
            }
            _object = _b.NewRule();
            int ws = Ws;
            int value = AnyValue();
            Sym[] kv = Seq(String(), ws, _b.Byte((byte)':'), ws, value, ws);
            int more = _b.NewRule();
            _b.Add(more, _b.Byte((byte)'}'));
            _b.Add(more, Seq(_b.Byte((byte)','), ws, kv, more));
            _b.Add(_object, Seq(_b.Byte((byte)'{'), ws, _b.Byte((byte)'}')));
            _b.Add(_object, Seq(_b.Byte((byte)'{'), ws, kv, more));
            return _object;
        }

        private int AnyArray()
        {
            if (_array < 0)
            {
                _array = _b.NewRule();
                _b.Add(_array, R(ArrayOf(AnyValue(), 0, null)));
            }
            return _array;
        }
    }
}
