using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>The explanation of a model file's quantization (docs/design-app.md, "Quantization"): what the tag says,
/// how the method stores weights, what this file holds, what it costs, and how the model's other files compare. The
/// method's text is fixed per family and says nothing about which tensors get which type: publishers mix them
/// differently under the same tag, so that comes only from the file's own tensor table.</summary>
public sealed class QuantInfoViewModel
{
    private readonly QuantTag _tag;
    private readonly QuantMix? _mix;

    /// <param name="others">The model's other files, for the comparison (none: no comparison).</param>
    public QuantInfoViewModel(string? quant, QuantMix? mix, long size, Estimate? estimate = null, IEnumerable<Estimate>? others = null,
        bool rough = false)
    {
        _tag = QuantTag.Parse(quant);
        _mix = mix;
        Title = _tag.Raw.Length == 0 ? Loc.Get("Quant_NoTag") : Describe() is { } d ? Loc.Format("Quant_Title", _tag.Raw, d) : _tag.Raw;
        Summary = string.Join(" · ", new[] { _tag.Raw, BitsText }.Where(s => s.Length > 0));
        Method = string.Join("\n", new[] { MethodText(), MixText(), OtherTypesText() }.OfType<string>());
        File = string.Join(Loc.Get("Quant_FileSeparator"), new[] { SharesText(), AverageText(), Format.Bytes(size) }.OfType<string>());
        Cost = CostText() ?? "";
        Comparison = estimate is null ? "" : ComparisonText(estimate, (others ?? []).ToArray(), rough);
    }

    /// <summary>The info of <paramref name="estimate"/>'s file, compared with the same model's other files in
    /// <paramref name="all"/>.</summary>
    public static QuantInfoViewModel Of(Estimate estimate, IEnumerable<Estimate> all, bool rough) =>
        new(estimate.Entry.Quant, estimate.Mix, estimate.Entry.Size, estimate,
            all.Where(e => e.Entry.Name == estimate.Entry.Name && e.Entry.Id != estimate.Entry.Id), rough);

    /// <summary>"Q4_K_M: 4-bit K-quant, M (medium) mix".</summary>
    public string Title { get; }

    /// <summary>"Q4_K_M · 4.9 bits/weight": what lists and cards show.</summary>
    public string Summary { get; }

    /// <summary>"4.9 bits/weight", empty when the header was not read.</summary>
    public string BitsText => _mix is null ? "" : Loc.Format("Quant_BitsPerWeight", _mix.BitsPerWeight);

    /// <summary>All sections as one text: what a screen reader says when the card gets the focus.</summary>
    public string AccessibleText => string.Join("\n", new[] { Title, Method, File, Cost, Comparison }.Where(s => s.Length > 0));

    /// <summary>The info button's accessible name.</summary>
    public string ButtonName => Loc.Format("Quant_About", _tag.Raw.Length == 0 ? Title : _tag.Raw);

    public string Method { get; }
    public string File { get; }
    public string Cost { get; }
    public string Comparison { get; }

    public bool HasMethod => Method.Length > 0;
    public bool HasCost => Cost.Length > 0;
    public bool HasComparison => Comparison.Length > 0;

    private string? Describe()
    {
        string? family = _tag.Family switch
        {
            QuantFamily.Block => Loc.Format("Quant_NameBlock", _tag.Bits),
            QuantFamily.BlockOffset => Loc.Format("Quant_NameBlockOffset", _tag.Bits),
            QuantFamily.KQuant => Loc.Format("Quant_NameK", _tag.Bits),
            QuantFamily.Codebook or QuantFamily.NonLinear => Loc.Format("Quant_NameI", _tag.Bits),
            QuantFamily.Mxfp4 => Loc.Get("Quant_NameMxfp4"),
            QuantFamily.Ternary => Loc.Get("Quant_NameTernary"),
            QuantFamily.Unquantized => Loc.Format("Quant_NameFloat", _tag.Bits),
            _ => null,
        };
        string? size = _tag.Suffix switch
        {
            "XXS" => Loc.Get("Quant_SizeXXS"),
            "XS" => Loc.Get("Quant_SizeXS"),
            "S" => Loc.Get("Quant_SizeS"),
            "M" => Loc.Get("Quant_SizeM"),
            "L" => Loc.Get("Quant_SizeL"),
            "XL" => Loc.Get("Quant_SizeXL"),
            "NL" => Loc.Get("Quant_SizeNL"),
            _ => null,
        };
        return family is null ? null
            : _tag.Suffix == "MOE" ? Loc.Format("Quant_TitleMoe", family)
            : size is null ? family
            : _tag.Family == QuantFamily.KQuant ? Loc.Format("Quant_TitleMix", family, _tag.Suffix, size)
            : Loc.Format("Quant_TitleSize", family, _tag.Suffix, size);
    }

    private string? MethodText() => _tag.Family switch
    {
        QuantFamily.Block => Loc.Format("Quant_MethodBlock", _tag.Bits),
        QuantFamily.BlockOffset => Loc.Format("Quant_MethodBlockOffset", _tag.Bits),
        // ggml-common.h: Q2_K, Q4_K and Q5_K are x = a * q + b, Q3_K and Q6_K x = a * q.
        QuantFamily.KQuant when _tag.Bits is 3 or 6 => Loc.Format("Quant_MethodK", _tag.Bits),
        QuantFamily.KQuant => Loc.Format("Quant_MethodKOffset", _tag.Bits),
        QuantFamily.Codebook => Loc.Get("Quant_MethodCodebook"),
        QuantFamily.NonLinear => Loc.Get("Quant_MethodNonLinear"),
        QuantFamily.Mxfp4 => Loc.Get("Quant_MethodMxfp4"),
        QuantFamily.Ternary => Loc.Get("Quant_MethodTernary"),
        QuantFamily.Unquantized => Loc.Format("Quant_MethodFloat", _tag.Bits),
        _ => null,
    };

    /// <summary>That the method is of the type the tag names, not of the whole file.</summary>
    private string? OtherTypesText() => _tag.Family is QuantFamily.Unknown or QuantFamily.Unquantized ? null : Loc.Get("Quant_OtherTypes");

    /// <summary>What the prefix or the suffix says about the mix.</summary>
    private string? MixText() => _tag switch
    {
        { OwnMix: true } => Loc.Get("Quant_MixOwn"),
        { Suffix: "MOE" } => Loc.Get("Quant_MixMoe"),
        { Family: QuantFamily.KQuant, Suffix: not null } => Loc.Get("Quant_MixK"),
        { Family: QuantFamily.Codebook } => Loc.Format("Quant_MixI", _tag.Bits),
        _ => null,
    };

    private string? CostText() => _tag.Family switch
    {
        QuantFamily.Unknown => null,
        QuantFamily.Codebook => Loc.Get("Quant_CostCodebook"),
        QuantFamily.Ternary => Loc.Get("Quant_CostTernary"),
        QuantFamily.Unquantized => Loc.Get("Quant_CostNone"),
        _ => Loc.Format("Quant_CostLevels", _tag.Bits, 1 << _tag.Bits),
    };

    /// <summary>"80% Q4_K, 20% Q6_K" by weight count; types that round to 0% are left out.</summary>
    private string? SharesText() => _mix is null ? null
        : string.Join(Loc.Get("Models_ListSeparator"), _mix.Shares.Where(s => s.Share >= 0.005)
            .Select(s => Loc.Format("Quant_Share", Math.Round(s.Share * 100), s.Type)));

    private string? AverageText() => _mix is null ? null : Loc.Format("Quant_Average", BitsText);

    private static string ComparisonText(Estimate self, Estimate[] others, bool rough) =>
        string.Join("\n", others.Select(o => Compare(self, o, rough,
            tagIsUnique: others.Append(self).Count(v => v.Entry.Quant == o.Entry.Quant) == 1)));

    /// <param name="tagIsUnique">No other file of the model has <paramref name="other"/>'s tag: it needs no
    /// publisher.</param>
    private static string Compare(Estimate self, Estimate other, bool rough, bool tagIsUnique)
    {
        string name = !tagIsUnique
            ? $"{other.Entry.Quant} ({ModelNames.PublisherOf(other.Entry)})" : other.Entry.Quant;
        double percent = Math.Round((1 - (double)self.Entry.Size / other.Entry.Size) * 100);
        string size = percent switch
        {
            > 0 => Loc.Format("Quant_CompareSmaller", name, percent),
            < 0 => Loc.Format("Quant_CompareLarger", name, -percent),
            _ => Loc.Format("Quant_CompareSame", name),
        };
        if (self.Error is not null || other.Error is not null)
        {
            return size;
        }
        string a = Recommender.Speed(self.ShownTokensPerSecond), b = Recommender.Speed(other.ShownTokensPerSecond);
        return rough ? Loc.Format("Quant_CompareSpeedRough", size, a, b) : Loc.Format("Quant_CompareSpeed", size, a, b);
    }
}
