using DirectLLM.App.Localization;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>The recommender's figures in the UI language (<c>dllm</c> prints <see cref="Recommender"/>'s English).</summary>
internal static class EstimateText
{
    /// <summary>"44 tok/s", or "44 tok/s (50 with speculation)".</summary>
    public static string Speed(double plain, double speculative) =>
        Recommender.SpeculativeSpeed(plain, speculative) is { } s
            ? Loc.Format("Estimate_SpeedSpeculative", Recommender.Speed(plain), s)
            : Loc.Format("Estimate_Speed", Recommender.Speed(plain));

    /// <summary>The short fit label of a table row.</summary>
    public static string Fit(FitKind fit) => fit switch
    {
        FitKind.Vram => Loc.Get("Fit_Vram"),
        FitKind.GpuRam => Loc.Get("Fit_GpuRam"),
        FitKind.GpuRamDisk => Loc.Get("Fit_GpuRamDisk"),
        FitKind.RamDisk => Loc.Get("Fit_RamDisk"),
        _ => Loc.Get("Fit_Cpu"),
    };

    /// <summary>The fit in words.</summary>
    public static string FitSentence(Estimate e) => e.Error is not null ? Loc.Get("Catalog_CannotPlan") : e.Fit switch
    {
        FitKind.Vram => Loc.Get("Fit_VramSentence"),
        FitKind.GpuRam => e.OnlyExpertsInRam ? Loc.Get("Fit_ExpertsRamSentence") : Loc.Get("Fit_GpuRamSentence"),
        FitKind.GpuRamDisk => Loc.Get("Fit_GpuRamDiskSentence"),
        FitKind.RamDisk => Loc.Get("Fit_RamDiskSentence"),
        _ => Loc.Get("Fit_CpuSentence"),
    };

    /// <summary>"est. 41 tok/s · Fits entirely in VRAM" ("rough est." when this PC is not calibrated).</summary>
    public static string Line(Estimate e, bool rough)
    {
        string speed = Speed(e.ShownTokensPerSecond, e.SpeculativeTokensPerSecond);
        return rough ? Loc.Format("Models_EstimateRough", speed, FitSentence(e)) : Loc.Format("Models_Estimate", speed, FitSentence(e));
    }

    public static string Note(RecommendationNote note) => note switch
    {
        RecommendationNote.NoneUsable => Loc.Format("Models_NoneUsable", Recommender.FloorTokensPerSecond),
        _ => Loc.Get("Models_NoneComfortable"),
    };
}
