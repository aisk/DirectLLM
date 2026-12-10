using System.Text.Json;
using System.Text.Json.Nodes;

namespace DirectLLM.TestSupport;

/// <summary>A small JSON schema validator for the subset the grammar compiler supports (type, properties, required,
/// additionalProperties, items, minItems, maxItems, enum, const, anyOf, oneOf, local $ref), written independently of
/// the compiler so the tests check its output against the schema rather than against itself.</summary>
public static class JsonSchemaCheck
{
    /// <summary>Null if <paramref name="value"/> is valid, else the first problem.</summary>
    public static string? Validate(string json, string schema)
    {
        JsonNode? value;
        try
        {
            value = JsonNode.Parse(json);
        }
        catch (JsonException e)
        {
            return $"not JSON: {e.Message}";
        }
        JsonNode root = JsonNode.Parse(schema)!;
        return Check(value, root, root, "$");
    }

    private static string? Check(JsonNode? v, JsonNode? s, JsonNode root, string path)
    {
        if (s is null || s.GetValueKind() == JsonValueKind.True)
        {
            return null;
        }
        if (s.GetValueKind() == JsonValueKind.False)
        {
            return $"{path}: false schema";
        }
        var o = s.AsObject();
        if (o["$ref"] is JsonNode r)
        {
            string reference = (string)r!;
            JsonNode? target = root;
            if (reference != "#")
            {
                foreach (string part in reference[2..].Split('/'))
                {
                    target = target![part];
                }
            }
            return Check(v, target, root, path);
        }
        if (o.ContainsKey("const"))
        {
            if (!JsonNode.DeepEquals(v, o["const"]))
            {
                return $"{path}: not the const";
            }
        }
        if (o["enum"] is JsonArray e && !e.Any(x => JsonNode.DeepEquals(x, v)))
        {
            return $"{path}: {v?.ToJsonString()} not in enum";
        }
        foreach (string key in new[] { "anyOf", "oneOf" })
        {
            if (o[key] is JsonArray any)
            {
                var rest = new JsonObject();
                foreach (var p in o)
                {
                    if (p.Key != key)
                    {
                        rest[p.Key] = p.Value?.DeepClone();
                    }
                }
                if (Check(v, rest, root, path) is string err)
                {
                    return err;
                }
                if (!any.Any(b => Check(v, b, root, path) is null))
                {
                    return $"{path}: matches no {key} branch";
                }
            }
        }
        bool nullable = o["nullable"]?.GetValue<bool>() == true;
        if (nullable && v is null)
        {
            return null;
        }
        if (o["type"] is JsonNode t)
        {
            string[] types = t is JsonArray ta ? ta.Select(x => (string)x!).ToArray() : [(string)t!];
            if (!types.Any(type => IsType(v, type)))
            {
                return $"{path}: {v?.ToJsonString() ?? "null"} is not {string.Join("|", types)}";
            }
        }
        if (v is JsonObject obj)
        {
            var props = o["properties"] as JsonObject;
            if (o["required"] is JsonArray req)
            {
                foreach (string name in req.Select(x => (string)x!))
                {
                    if (!obj.ContainsKey(name))
                    {
                        return $"{path}: missing {name}";
                    }
                }
            }
            foreach (var p in obj)
            {
                if (props?.ContainsKey(p.Key) == true)
                {
                    if (Check(p.Value, props![p.Key], root, $"{path}.{p.Key}") is string err)
                    {
                        return err;
                    }
                }
                else if (o["additionalProperties"] is JsonNode ap)
                {
                    if (Check(p.Value, ap, root, $"{path}.{p.Key}") is string err)
                    {
                        return err;
                    }
                }
                else if (props is not null)
                {
                    // The grammar's default: no keys beyond the declared ones.
                    return $"{path}: unexpected key {p.Key}";
                }
            }
        }
        if (v is JsonArray arr)
        {
            if (o["minItems"] is JsonNode mi && arr.Count < (int)mi)
            {
                return $"{path}: fewer than {mi} items";
            }
            if (o["maxItems"] is JsonNode ma && arr.Count > (int)ma)
            {
                return $"{path}: more than {ma} items";
            }
            for (int i = 0; i < arr.Count; i++)
            {
                if (o["items"] is JsonNode items && Check(arr[i], items, root, $"{path}[{i}]") is string err)
                {
                    return err;
                }
            }
        }
        return null;
    }

    private static bool IsType(JsonNode? v, string type) => type switch
    {
        "null" => v is null,
        "object" => v is JsonObject,
        "array" => v is JsonArray,
        "string" => v is JsonValue sv && sv.GetValueKind() == JsonValueKind.String,
        "boolean" => v is JsonValue bv && bv.GetValueKind() is JsonValueKind.True or JsonValueKind.False,
        "number" => v is JsonValue nv && nv.GetValueKind() == JsonValueKind.Number,
        "integer" => v is JsonValue iv && iv.GetValueKind() == JsonValueKind.Number && decimal.TryParse(iv.ToJsonString(),
            System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out decimal d) && d == decimal.Truncate(d),
        _ => false,
    };
}
