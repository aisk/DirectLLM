using System.Globalization;
using DirectLLM.Model;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.Hosting;

/// <summary>The facts of <c>dllm plan</c> as data: the model, the hardware and the placement plan, read from one
/// <see cref="PlanReport"/>. <c>dllm plan</c> prints <see cref="Lines"/>; the app's plan dialog shows the rows
/// (<see cref="Device"/>, <see cref="Placement"/>, <see cref="Vram"/> and the rest). Both come from here so they
/// cannot drift (docs/research/gui-design.md 3.5).</summary>
public sealed record PlanSummary
{
    /// <summary>The file name without its extension (the model id).</summary>
    public required string ModelId { get; init; }

    /// <summary>"Qwen3 0.6B (qwen3), 28 layers, file 0.60 GiB" and the MoE expert counts.</summary>
    public required string ModelLine { get; init; }

    /// <summary>Attention, FFN, experts, embeddings and head bytes.</summary>
    public required string InventoryLine { get; init; }

    /// <summary>The adapter with its VRAM budget, and RAM.</summary>
    public required string HardwareLine { get; init; }

    /// <summary>The adapter's name, or "CPU only" when the plan has no GPU.</summary>
    public required string Device { get; init; }

    /// <summary>"28/28 layers on the GPU, experts cached (12 slots)" or "CPU only".</summary>
    public required string Placement { get; init; }

    /// <summary>"0.9 of 12.9 GiB usable".</summary>
    public required string Vram { get; init; }

    /// <summary>"0.6 GiB; 23.2 GiB free".</summary>
    public required string Ram { get; init; }

    public required int ContextSize { get; init; }

    /// <summary>The decode estimates, tok/s: the plan's choice, and the CPU alone.</summary>
    public required double EstimatedTokensPerSecond { get; init; }
    public required double EstimatedCpuTokensPerSecond { get; init; }

    /// <summary>The estimate of the chosen side with speculative decoding (<see cref="PlacementPlan.Speculation"/>);
    /// 0 when it decodes plainly.</summary>
    public double EstimatedSpeculativeTokensPerSecond { get; init; }

    /// <summary>The cost model was measured on this machine (else the estimate is rough).</summary>
    public required bool Calibrated { get; init; }

    /// <summary>The cost model is calibrated, but not the SSD holding the model.</summary>
    public bool SsdUncalibrated { get; init; }

    public FitKind Fit { get; init; }

    /// <summary>The file is larger than free RAM: cold parts are read from the SSD on demand.</summary>
    public bool LargerThanFreeRam { get; init; }

    /// <summary>The planner's notes (memory pressure, context caps and the like).</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];

    /// <summary>The full plan text (<see cref="PlacementPlan.Describe"/>).</summary>
    public required string PlanText { get; init; }

    /// <summary>"est. 210 tok/s" with "(50 with speculation)" when the model speculates, "(CPU only: est. 25)" when
    /// the GPU plan differs, "rough" when uncalibrated.</summary>
    public string Speed =>
        $"est. {Recommender.SpeedText(EstimatedTokensPerSecond, EstimatedSpeculativeTokensPerSecond)}" +
        (Device != CpuOnly ? $" (CPU only: est. {Recommender.Speed(EstimatedCpuTokensPerSecond)})" : "") +
        (Calibrated ? "" : ", rough estimate");

    public const string CpuOnly = "CPU only";

    public static PlanSummary From(PlanReport report, string path)
    {
        PlacementPlan plan = report.Plan;
        ModelInventory inventory = report.Inventory;
        ModelConfig c = inventory.Config;
        HardwareInfo hw = report.Hardware;
        static string G(ulong b) => string.Create(CultureInfo.InvariantCulture, $"{b / (1024.0 * 1024 * 1024):F2} GiB");
        static string G1(ulong b) => string.Create(CultureInfo.InvariantCulture, $"{b / (1024.0 * 1024 * 1024):F1} GiB");
        ulong attn = inventory.AttentionBytes.Aggregate(0UL, (a, b) => a + b);
        ulong ffn = inventory.FfnBytes.Aggregate(0UL, (a, b) => a + b);
        ulong moe = inventory.MoeSharedBytes.Aggregate(0UL, (a, b) => a + b);
        bool gpu = plan.GpuLayers > 0 && plan.GpuBeatsCpu;
        string placement = !gpu ? CpuOnly
            : $"{plan.GpuLayers}/{plan.LayerCount} layers on the GPU" + (plan.IsMoe ? $", experts {plan.ExpertModeText}" : "");
        return new PlanSummary
        {
            ModelId = Gguf.GgufFile.ModelName(path),
            ModelLine = $"{c.Name} ({c.Architecture}), {c.LayerCount} layers" +
                        (c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "") + $", file {G(inventory.FileBytes)}",
            InventoryLine = $"attention {G(attn)}, dense ffn {G(ffn)}, router+norms {G(moe)}, experts {G(inventory.TotalExpertBytes)}" +
                            (c.IsMoe ? $" ({inventory.ExpertBytes.Max() / 1024} KiB each)" : "") +
                            $", embeddings {G(inventory.EmbeddingBytes)}, head {G(inventory.HeadTensorBytes)}",
            HardwareLine = hw.GpuAvailable ? $"{hw.Adapter}, {hw.DescribeVram()}; {hw.DescribeRam()}" : $"no GPU, {hw.DescribeRam()}",
            Device = gpu ? hw.Adapter : CpuOnly,
            Placement = placement,
            Vram = gpu ? $"{G1(plan.TotalBytes)} of {G1(plan.AvailableBytes)} usable" : "none",
            Ram = $"{G1(plan.RamBytes)}; {G1(hw.RamAvailable)} free",
            ContextSize = plan.ContextSize,
            EstimatedTokensPerSecond = gpu ? plan.EstimatedTokensPerSecond : plan.EstimatedCpuTokensPerSecond,
            EstimatedCpuTokensPerSecond = plan.EstimatedCpuTokensPerSecond,
            // The speculative estimate is of the plan's side: none when a GPU plan loses to the CPU.
            EstimatedSpeculativeTokensPerSecond = gpu || plan.GpuLayers == 0 ? plan.Speculation?.TokensPerSecond ?? 0 : 0,
            Calibrated = hw.Cost.Calibrated,
            SsdUncalibrated = hw.Cost.Calibrated && !hw.Cost.SsdCalibrated,
            Fit = Recommender.FitOf(plan),
            LargerThanFreeRam = inventory.FileBytes > hw.RamAvailable,
            Notes = plan.Notes,
            PlanText = plan.Describe(),
        };
    }

    /// <summary>What <c>dllm plan</c> prints: the model, inventory and hardware lines, the calibration notes
    /// (<paramref name="calibrateCommand"/> is the command that would calibrate) and the plan.</summary>
    public IEnumerable<string> Lines(string calibrateCommand)
    {
        yield return "Model: " + ModelLine;
        yield return "Inventory: " + InventoryLine;
        yield return "Hardware: " + HardwareLine;
        if (!Calibrated)
        {
            yield return $"Note: the cost model is not calibrated for this machine (fitted defaults); run `{calibrateCommand}`";
        }
        else if (SsdUncalibrated)
        {
            yield return $"Note: the SSD holding the model is not calibrated (default rates); run `{calibrateCommand}`";
        }
        if (LargerThanFreeRam)
        {
            yield return "Note: the file is larger than free RAM: cold parts are read from the SSD on demand";
        }
        yield return PlanText;
    }
}
