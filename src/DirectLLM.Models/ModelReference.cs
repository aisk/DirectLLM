using System.Text.RegularExpressions;
using DirectLLM.Gguf;

namespace DirectLLM.Models;

/// <summary>What <c>dllm pull</c> and <c>-m</c> accept besides a path: a catalog id, <c>owner/repo</c>,
/// <c>owner/repo:QUANT</c>, or a Hugging Face URL of a repository (<c>/tree/REV</c>) or of a file
/// (<c>/blob/REV/PATH</c>, <c>/resolve/REV/PATH</c>) on <c>huggingface.co</c>, <c>hf.co</c> or a mirror.</summary>
public sealed record ModelReference
{
    /// <summary>A catalog id (no slash, no URL); the caller looks it up.</summary>
    public string? CatalogId { get; init; }

    /// <summary><c>owner/name</c>.</summary>
    public string? Repo { get; init; }

    /// <summary>A quantization to pick among the repository's GGUF files (<c>Q4_K_M</c>).</summary>
    public string? Quant { get; init; }

    /// <summary>A branch, tag or commit from a URL (null: <c>main</c>).</summary>
    public string? Revision { get; init; }

    /// <summary>A file path in the repository from a file URL.</summary>
    public string? File { get; init; }

    private static readonly Regex s_repo = new(@"^(?<owner>[A-Za-z0-9][\w.\-]*)/(?<name>[\w.\-]+?)(?::(?<quant>[\w.\-]+))?$",
        RegexOptions.CultureInvariant);

    /// <summary>Parses <paramref name="text"/>; null when it is none of the accepted forms.</summary>
    public static ModelReference? Parse(string text)
    {
        text = text.Trim();
        if (text.Length == 0)
        {
            return null;
        }
        if (Uri.TryCreate(text, UriKind.Absolute, out Uri? uri) && uri.Scheme is "http" or "https")
        {
            return FromUrl(uri);
        }
        if (text.StartsWith("hf.co/", StringComparison.OrdinalIgnoreCase) ||
            text.StartsWith("huggingface.co/", StringComparison.OrdinalIgnoreCase))
        {
            return FromUrl(new Uri("https://" + text));
        }
        if (s_repo.Match(text) is { Success: true } m)
        {
            return new ModelReference
            {
                Repo = $"{m.Groups["owner"].Value}/{m.Groups["name"].Value}",
                Quant = m.Groups["quant"].Success ? m.Groups["quant"].Value : null,
            };
        }
        return !text.Contains('/') && !text.Contains('\\') && !text.Contains(':')
            ? new ModelReference { CatalogId = text }
            : null;
    }

    private static ModelReference? FromUrl(Uri uri)
    {
        string[] parts = uri.AbsolutePath.Split('/', StringSplitOptions.RemoveEmptyEntries)
            .Select(Uri.UnescapeDataString).ToArray();
        if (parts.Length > 0 && parts[0] == "models")
        {
            parts = parts[1..];
        }
        if (parts.Length < 2)
        {
            return null;
        }
        var reference = new ModelReference { Repo = $"{parts[0]}/{parts[1]}" };
        if (parts.Length >= 4 && parts[2] is "blob" or "resolve")
        {
            return reference with { Revision = parts[3], File = parts.Length > 4 ? string.Join('/', parts[4..]) : null };
        }
        if (parts.Length >= 4 && parts[2] == "tree")
        {
            return reference with { Revision = parts[3] };
        }
        return parts.Length == 2 ? reference : null;
    }

    public override string ToString() => CatalogId ?? Repo + (Quant is null ? "" : ":" + Quant) +
        (File is null ? "" : "/" + File) + (Revision is null ? "" : "@" + Revision);
}

/// <summary>One model file of a repository: one GGUF, or the shards of a split GGUF in order.</summary>
public sealed record GgufChoice(string Name, IReadOnlyList<HfFile> Files)
{
    public long Size => Files.Sum(f => f.Size);

    /// <summary>The quantization named in the file name (<c>Q4_K_M</c>, <c>UD-Q4_K_XL</c>, <c>BF16</c>), or null.</summary>
    public string? Quant => RepoFiles.QuantOf(Name);
}

/// <summary>Picks a model's files from a repository listing.</summary>
public static class RepoFiles
{
    private static readonly Regex s_quant = new(
        @"(?<![A-Za-z0-9])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?))(?![A-Za-z0-9])",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    /// <summary>The GGUF models of a listing: single files and complete shard sets (add-ons such as projector files and
    /// draft heads are not models and are left out).</summary>
    public static IReadOnlyList<GgufChoice> Choices(IEnumerable<HfFile> files)
    {
        var choices = new List<GgufChoice>();
        var shards = new Dictionary<(string Dir, string Prefix, int Count), HfFile?[]>();
        foreach (HfFile f in files)
        {
            string name = Path.GetFileName(f.Path);
            if (!name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || IsAddOn(name))
            {
                continue;
            }
            if (GgufFile.ParseShardName(name) is { } s)
            {
                string dir = f.Path[..^name.Length];
                var key = (dir, s.Prefix, s.Count);
                if (!shards.TryGetValue(key, out HfFile?[]? set))
                {
                    shards[key] = set = new HfFile?[s.Count];
                }
                set[s.Index] = f;
                continue;
            }
            choices.Add(new GgufChoice(Path.GetFileNameWithoutExtension(name), [f]));
        }
        foreach (((string _, string prefix, int _), HfFile?[] set) in shards)
        {
            if (set.All(f => f is not null))
            {
                choices.Add(new GgufChoice(prefix, set!));
            }
        }
        return choices.OrderBy(c => c.Name, StringComparer.OrdinalIgnoreCase).ToArray();
    }

    /// <summary>Whether a GGUF file is an add-on of a model rather than a model: a vision projector (<c>mmproj</c>),
    /// a separate draft head (<c>mtp-</c>, <c>dflash-</c>), or the importance matrix a quantizer used (<c>imatrix</c>,
    /// which llama.cpp now writes as GGUF).</summary>
    public static bool IsAddOn(string fileName)
    {
        string name = Path.GetFileName(fileName);
        return name.Contains("mmproj", StringComparison.OrdinalIgnoreCase) ||
               name.StartsWith("mtp-", StringComparison.OrdinalIgnoreCase) ||
               name.StartsWith("dflash-", StringComparison.OrdinalIgnoreCase) ||
               name.Contains("imatrix", StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The quantization in a file name, upper case, or null.</summary>
    public static string? QuantOf(string name)
    {
        // Only a .gguf suffix is an extension: model names have dots (Qwen3-0.6B, Qwen3.5-9B).
        name = Path.GetFileName(name);
        if (name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            name = name[..^5];
        }
        MatchCollection m = s_quant.Matches(name);
        return m.Count > 0 ? m[^1].Groups[1].Value.ToUpperInvariant() : null;
    }

    /// <summary>The default quantization when a repository has several and none is asked for.</summary>
    public const string DefaultQuant = "Q4_K_M";

    /// <summary>The choice for <paramref name="quant"/> and <paramref name="file"/> (either may be null). With
    /// neither: the only model, else the <see cref="DefaultQuant"/> one. Throws with the available names when the
    /// choice is missing or ambiguous.</summary>
    public static GgufChoice Select(IReadOnlyList<GgufChoice> choices, string repo, string? quant, string? file)
    {
        if (choices.Count == 0)
        {
            throw new DownloadException($"{repo} has no GGUF files");
        }
        IReadOnlyList<GgufChoice> matches = file is not null
            ? choices.Where(c => c.Files.Any(f => f.Path.Equals(file, StringComparison.OrdinalIgnoreCase) ||
                                                  Path.GetFileName(f.Path).Equals(file, StringComparison.OrdinalIgnoreCase))).ToArray()
            : quant is not null
                ? choices.Where(c => string.Equals(c.Quant, quant, StringComparison.OrdinalIgnoreCase)).ToArray()
                : choices.Count == 1
                    ? choices
                    : choices.Where(c => string.Equals(c.Quant, DefaultQuant, StringComparison.OrdinalIgnoreCase)).ToArray();
        if (matches.Count == 1)
        {
            return matches[0];
        }
        string available = string.Join(", ", choices.Select(c => c.Quant ?? c.Name).Distinct());
        string what = file ?? quant ?? $"a default ({DefaultQuant})";
        throw new DownloadException(matches.Count == 0
            ? $"{repo}: no GGUF file for {what}; available: {available}"
            : $"{repo}: several GGUF files match {what} ({string.Join(", ", matches.Select(c => c.Name))}); name one with :QUANT or a file URL");
    }
}
