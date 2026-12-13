using System.Globalization;
using System.Reflection;
using System.Xml.Linq;

namespace DirectLLM.App.Localization;

/// <summary>Where the UI's strings come from. The app sets <see cref="Loc.Provider"/> to one that reads the
/// <c>resources.pri</c> built from <c>Strings\&lt;language&gt;\Resources.resw</c> (the same strings x:Uid reads); tests
/// and any other host keep the English one compiled into this library.</summary>
public interface IStringProvider
{
    /// <summary>The string for <paramref name="key"/> in the UI language, or null when there is none.</summary>
    string? Get(string key);
}

/// <summary>The UI's strings for code (view models, dialogs, notifications): <see cref="Get"/> and
/// <see cref="Format"/> look a key up in <see cref="Provider"/> and fall back to English, then to the key itself, so a
/// missing translation shows English rather than nothing. XAML reads the same keys through x:Uid
/// (docs/design-app.md 7.8).</summary>
public static class Loc
{
    /// <summary>The English strings (<c>Strings\en-US\Resources.resw</c>, embedded in this library).</summary>
    public static IStringProvider English { get; } = ReswStrings.FromEmbeddedEnglish();

    /// <summary>The strings in the UI language; English until the app sets it, once, at start.</summary>
    public static IStringProvider Provider { get; set; } = English;

    public static string Get(string key) =>
        Provider.Get(key) is { Length: > 0 } s ? s : English.Get(key) ?? key;

    /// <summary><see cref="Get"/> as a composite format string (<c>{0}</c>, <c>{1:N0}</c>) applied to
    /// <paramref name="args"/> in the current culture. A translation whose placeholders do not parse falls back to
    /// English.</summary>
    public static string Format(string key, params object?[] args)
    {
        try
        {
            return string.Format(CultureInfo.CurrentCulture, Get(key), args);
        }
        catch (FormatException) when (English.Get(key) is { } english)
        {
            return string.Format(CultureInfo.CurrentCulture, english, args);
        }
    }
}

/// <summary>The strings of <c>.resw</c> files (the <c>data</c> elements' names and values).</summary>
public sealed class ReswStrings : IStringProvider
{
    private readonly Dictionary<string, string> _strings;

    public ReswStrings(IReadOnlyDictionary<string, string> strings) =>
        _strings = new Dictionary<string, string>(strings, StringComparer.Ordinal);

    public string? Get(string key) => _strings.GetValueOrDefault(key);

    public IReadOnlyDictionary<string, string> All => _strings;

    /// <summary>The <c>data</c> elements of a <c>.resw</c> document.</summary>
    public static Dictionary<string, string> Parse(Stream resw)
    {
        var strings = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (XElement data in XDocument.Load(resw).Root!.Elements("data"))
        {
            strings[(string)data.Attribute("name")!] = (string?)data.Element("value") ?? "";
        }
        return strings;
    }

    public static ReswStrings FromFile(string path)
    {
        using FileStream file = File.OpenRead(path);
        return new ReswStrings(Parse(file));
    }

    internal const string EmbeddedPrefix = "DirectLLM.App.Strings.en-US.";

    /// <summary>The English <c>.resw</c> files this library embeds (DirectLLM.App.Core.csproj).</summary>
    internal static ReswStrings FromEmbeddedEnglish()
    {
        Assembly assembly = typeof(ReswStrings).Assembly;
        var strings = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string name in assembly.GetManifestResourceNames().Where(n => n.StartsWith(EmbeddedPrefix, StringComparison.Ordinal)))
        {
            using Stream stream = assembly.GetManifestResourceStream(name)!;
            foreach ((string key, string value) in Parse(stream))
            {
                strings[key] = value;
            }
        }
        return new ReswStrings(strings);
    }
}
