using System.Globalization;
using System.Text.Json.Nodes;

namespace DirectLLM.Hosting.Chat.Tools;

/// <summary>The app's built-in tools (docs/app.md, "Tools"): <c>get_current_time</c>, <c>calculate</c> and, when web
/// fetch is allowed, <c>fetch_url</c>. None changes anything on the machine.</summary>
public static class BuiltInTools
{
    public const string Time = "get_current_time";
    public const string Calculate = "calculate";
    public const string Fetch = "fetch_url";

    /// <summary>The tools to offer: the clock and the calculator, and the web fetch with <paramref name="webFetch"/>.</summary>
    /// <param name="fetcher">The fetcher (null: <see cref="WebFetcher.Default"/>).</param>
    /// <param name="now">The clock (null: the local time).</param>
    public static IReadOnlyList<ChatTool> Create(bool webFetch, WebFetcher? fetcher = null, Func<DateTimeOffset>? now = null)
    {
        List<ChatTool> tools = [TimeTool(now ?? (() => DateTimeOffset.Now)), CalculatorTool()];
        if (webFetch)
        {
            tools.Add(FetchTool(fetcher));
        }
        return tools;
    }

    /// <summary>The built-in tool named <paramref name="name"/>, or null (to describe a stored call).</summary>
    public static ChatTool? Find(string name) => s_all.FirstOrDefault(t => t.Name == name);

    private static readonly IReadOnlyList<ChatTool> s_all = Create(webFetch: true);

    private static JsonObject Schema(params (string Name, string Description)[] parameters)
    {
        var properties = new JsonObject();
        foreach ((string name, string description) in parameters)
        {
            properties[name] = new JsonObject { ["type"] = "string", ["description"] = description };
        }
        return new JsonObject
        {
            ["type"] = "object",
            ["properties"] = properties,
            ["required"] = new JsonArray([.. parameters.Select(p => (JsonNode)p.Name)]),
        };
    }

    private static string Text(JsonObject args, string name) => args[name] is JsonValue v
        ? (v.TryGetValue(out string? s) ? s : v.ToJsonString()) ?? ""
        : "";

    public static ChatTool TimeTool(Func<DateTimeOffset> now) => new(Time,
        "Get the current local date, time and time zone of the user's computer.",
        Schema(),
        (_, _) =>
        {
            DateTimeOffset t = now();
            TimeZoneInfo zone = TimeZoneInfo.Local;
            string offset = t.Offset < TimeSpan.Zero ? "-" + t.Offset.ToString(@"hh\:mm", CultureInfo.InvariantCulture)
                : "+" + t.Offset.ToString(@"hh\:mm", CultureInfo.InvariantCulture);
            string name = zone.IsDaylightSavingTime(t) ? zone.DaylightName : zone.StandardName;
            return Task.FromResult(string.Create(CultureInfo.InvariantCulture,
                $"{t:yyyy-MM-dd HH:mm:ss} ({t:dddd}), time zone {name} (UTC{offset}, {zone.Id})"));
        },
        _ => "");

    public static ChatTool CalculatorTool() => new(Calculate,
        "Evaluate an arithmetic expression exactly. Supports + - * / % ^, parentheses, pi, e, and sqrt, abs, exp, ln, log, " +
        "log2, sin, cos, tan, asin, acos, atan, floor, ceil, round, min, max, pow. Use it for any calculation.",
        Schema(("expression", "The expression, e.g. (3.5 + 2) * 4 ^ 2 / sqrt(2)")),
        (args, _) =>
        {
            string expression = Text(args, "expression");
            return Task.FromResult(expression.Length == 0
                ? "Error: give the expression to evaluate"
                : Calculator.Format(Calculator.Evaluate(expression)));
        },
        args => Shorten(Text(args, "expression"), 60));

    public static ChatTool FetchTool(WebFetcher? fetcher) => new(Fetch,
        "Fetch a web page (HTTP or HTTPS GET) and return its text. Use it to read a URL the user gives or a page you need. " +
        "Long pages are cut.",
        Schema(("url", "The absolute http:// or https:// URL")),
        async (args, ct) =>
        {
            string url = Text(args, "url");
            if (url.Length == 0)
            {
                return "Error: give the URL to fetch";
            }
            (Uri final, string text) = await (fetcher ?? WebFetcher.Default).FetchAsync(url, ct).ConfigureAwait(false);
            return $"URL: {final}\n\n{text}";
        },
        args => Uri.TryCreate(Text(args, "url"), UriKind.Absolute, out Uri? u) && u.Host.Length > 0
            ? u.Host
            : Shorten(Text(args, "url"), 60));

    private static string Shorten(string s, int max)
    {
        s = s.ReplaceLineEndings(" ").Trim();
        return s.Length <= max ? s : s[..(max - 1)] + "…";
    }
}
