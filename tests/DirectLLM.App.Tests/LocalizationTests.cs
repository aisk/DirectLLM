using System.Text.RegularExpressions;
using DirectLLM.App.Localization;

namespace DirectLLM.App.Tests;

/// <summary>The UI strings (docs/design-app.md 7.8): every language has every key of English with the same
/// placeholders, and the keys the code and the XAML use are the keys the files have.</summary>
public partial class LocalizationTests
{
    private static readonly string Root = FindRoot();

    /// <summary>The repository of this source file (the build's output may be elsewhere).</summary>
    private static string FindRoot([System.Runtime.CompilerServices.CallerFilePath] string source = "")
    {
        string? dir = Path.GetDirectoryName(source);
        while (dir is not null && !File.Exists(Path.Combine(dir, "DirectLLM.slnx")))
        {
            dir = Path.GetDirectoryName(dir);
        }
        return dir ?? throw new InvalidOperationException("DirectLLM.slnx not found above the test's folder");
    }

    private static string StringsDir => Path.Combine(Root, "src", "DirectLLM.App", "Strings");

    private static Dictionary<string, string> Strings(string language) =>
        Directory.GetFiles(Path.Combine(StringsDir, language), "*.resw")
            .SelectMany(f => ReswStrings.FromFile(f).All)
            .ToDictionary(p => p.Key, p => p.Value, StringComparer.Ordinal);

    public static TheoryData<string> Translations => new(AppLanguages.Supported.Select(l => l.Tag).Where(t => t != "en-US"));

    [Fact]
    public void EveryLanguageHasAFolderAndNoOtherFolderExists()
    {
        Assert.Equal(AppLanguages.Supported.Select(l => l.Tag).Order(StringComparer.Ordinal),
            Directory.GetDirectories(StringsDir).Select(Path.GetFileName).Order(StringComparer.Ordinal));
    }

    [Theory]
    [MemberData(nameof(Translations))]
    public void ATranslationHasEveryKeyOfEnglishAndNoOther(string language)
    {
        Dictionary<string, string> english = Strings("en-US");
        Dictionary<string, string> other = Strings(language);
        Assert.Empty(english.Keys.Except(other.Keys).Order(StringComparer.Ordinal));
        Assert.Empty(other.Keys.Except(english.Keys).Order(StringComparer.Ordinal));
        Assert.Empty(other.Where(p => p.Value.Trim().Length == 0).Select(p => p.Key));
    }

    [Theory]
    [MemberData(nameof(Translations))]
    public void ATranslationKeepsThePlaceholdersOfEnglish(string language)
    {
        Dictionary<string, string> english = Strings("en-US");
        Dictionary<string, string> other = Strings(language);
        var mismatches = english.Keys.Intersect(other.Keys)
            .Where(k => !Placeholders(english[k]).SequenceEqual(Placeholders(other[k])))
            .Select(k => $"{k}: [{string.Join(' ', Placeholders(english[k]))}] vs [{string.Join(' ', Placeholders(other[k]))}]")
            .ToList();
        Assert.Empty(mismatches);
    }

    /// <summary>The composite-format placeholders (<c>{0}</c>, <c>{1:N0}</c>), sorted; doubled braces are text.</summary>
    private static List<string> Placeholders(string s) =>
        [.. Placeholder().Matches(s.Replace("{{", "").Replace("}}", "")).Select(m => m.Value).Order(StringComparer.Ordinal)];

    [Fact]
    public void EnglishPlaceholdersParse()
    {
        foreach ((string key, string value) in Strings("en-US"))
        {
            string probe = string.Format(System.Globalization.CultureInfo.InvariantCulture, value,
                Enumerable.Repeat<object?>(1, 10).ToArray());
            Assert.False(string.IsNullOrEmpty(probe), key);
        }
    }

    [Fact]
    public void TheKeysTheCodeUsesExistAndEveryKeyIsUsed()
    {
        Dictionary<string, string> english = Strings("en-US");
        string[] sources = [Path.Combine(Root, "src", "DirectLLM.App"), Path.Combine(Root, "src", "DirectLLM.App.Core")];
        var codeKeys = new HashSet<string>(StringComparer.Ordinal);
        var uids = new HashSet<string>(StringComparer.Ordinal);
        foreach (string file in sources.SelectMany(d => Directory.EnumerateFiles(d, "*.*", SearchOption.AllDirectories))
                     .Where(f => !f.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}") &&
                                 !f.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}")))
        {
            string ext = Path.GetExtension(file);
            if (ext == ".cs")
            {
                codeKeys.UnionWith(CodeKey().Matches(File.ReadAllText(file)).Select(m => m.Groups[1].Value));
            }
            else if (ext == ".xaml")
            {
                uids.UnionWith(Uid().Matches(File.ReadAllText(file)).Select(m => m.Groups[1].Value));
            }
            else if (ext == ".appxmanifest")
            {
                codeKeys.UnionWith(ManifestKey().Matches(File.ReadAllText(file)).Select(m => m.Groups[1].Value));
            }
        }
        Assert.Empty(codeKeys.Where(k => !english.ContainsKey(k)).Order(StringComparer.Ordinal));
        // An x:Uid sets at least one property, and only from its own keys (Uid.Property).
        Assert.Empty(uids.Where(u => !english.Keys.Any(k => k.StartsWith(u + ".", StringComparison.Ordinal))).Order(StringComparer.Ordinal));
        Assert.Empty(english.Keys
            .Where(k => k.Contains('.') ? !uids.Contains(k[..k.IndexOf('.')]) : !codeKeys.Contains(k))
            .Order(StringComparer.Ordinal));
    }

    [Fact]
    public void LocFallsBackToEnglishThenToTheKey()
    {
        Assert.Equal("System default", Loc.Get("Settings_LanguageSystem"));
        Assert.Equal("No.Such.Key", Loc.Get("No.Such.Key"));
    }

    [Theory]
    [InlineData("ja", "ja")]
    [InlineData("JA-jp", "ja")]
    [InlineData("zh-CN", "zh-Hans")]
    [InlineData("zh-hans", "zh-Hans")]
    [InlineData("zh-TW", "zh-Hant")]
    [InlineData("en", "en-US")]
    [InlineData("system", null)]
    [InlineData("", null)]
    [InlineData("fr", null)]
    public void LanguagesNormalize(string value, string? tag) => Assert.Equal(tag, AppLanguages.Normalize(value));

    [Fact]
    public void LangArgumentNamesASupportedLanguage()
    {
        Assert.Equal("zh-Hant", AppArguments.Parse(["--lang", "zh-TW"]).Language);
        Assert.Null(AppArguments.Parse([]).Language);
        Assert.Throws<ArgumentException>(() => AppArguments.Parse(["--lang", "fr"]));
    }

    [GeneratedRegex(@"\{\d+(?:,-?\d+)?(?::[^}]*)?\}")]
    private static partial Regex Placeholder();

    [GeneratedRegex(@"\bLoc\.(?:Get|Format)\(\s*""([^""]+)""")]
    private static partial Regex CodeKey();

    [GeneratedRegex(@"x:Uid=""([^""]+)""")]
    private static partial Regex Uid();

    [GeneratedRegex(@"ms-resource:(\w+)")]
    private static partial Regex ManifestKey();
}
