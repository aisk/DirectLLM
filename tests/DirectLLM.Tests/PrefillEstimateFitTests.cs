using System.Globalization;
using System.Text;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The prefill estimate (<see cref="PlacementSolver.PrefillOf"/>, <see cref="PrefillConstants.Fitted"/>)
/// against ctxbench segments: the runs of 2026-12-24 (<see cref="Points"/>), half of them fitted, and the older ones
/// the constants were first fitted to: RX 6800, the measured cost model (<see cref="Measured"/>), each run's
/// context, prefill batch, super-batch, attention kernel and expert slots. A first segment from position 0 is estimated
/// with the expert cache empty (ctxbench loads without hot experts). Runs:
/// <list type="bullet">
/// <item><c>d22</c>: today's defaults (the copy queue and route-ahead) on a clean card, the clean-card baseline of
/// 2026-12-22 (ctxbench <c>--text docs --speculative off --decode 64 --points 2K,8K,16K,32K,64K</c>, the median of 3
/// runs after a warm-up), with the 35B MoE models also at forced batches (<c>prefill-batch=N</c>); <c>mtp</c>: the
/// same defaults with the MTP head on the CPU.</item>
/// <item><c>p2</c>: master with the tiled kernel and super-batches, a clean card (artifacts gate-p2, 2026-12-21; the
/// runs after a warm-up, so the experts come from the page cache). Previous defaults: no copy queue, no
/// route-ahead.</item>
/// <item><c>tile</c>: Qwen3-8B with attn-tile auto and off (docs/design.md, "Attention").</item>
/// <item><c>base</c>, <c>sweep</c>, <c>p1</c>: master before the tiled kernel (grouped attention) and the copy queue, another program
/// holding 4.4 GiB of VRAM (artifacts baseline, sweep-p1, after-p1). The memory governor dropped and grew expert
/// cache pages during the MoE runs; their slots are the load's times the pages left. First segments that read the
/// experts from the SSD are left out. <c>bench</c>: the bench prompt of the same sweep.</item>
/// </list>
/// Tolerance: <see cref="CleanTolerance"/> on a clean card and for dense models, <see cref="SharedTolerance"/> for
/// the MoE runs on the shared card.</summary>
[Trait("Category", "Model")]
public class PrefillEstimateFitTests(ITestOutputHelper output)
{
    public const double CleanTolerance = 0.15, SharedTolerance = 0.25, SpreadTolerance = 0.2;

    private const string Q8 = "Qwen3-8B-Q4_K_M", Q30 = "Qwen3-30B-A3B-Q4_K_M", Q35 = "Qwen3.5-35B-A3B-Q4_K_M",
        Q4 = "Qwen4-35B-A3B-Q4_K_M", Q9 = "Qwen3.5-9B-Q4_K_M";

    private const TiledAttentionMode Tiled = TiledAttentionMode.Auto, Grouped = TiledAttentionMode.Off;

    /// <summary>One ctxbench segment: the run's plan inputs, the segment and its measured prefill tok/s.
    /// <paramref name="CopyQueue"/>: the run had today's schedule (expert uploads on the copy queue, route-ahead in
    /// super-batches); the earlier runs had neither.</summary>
    internal sealed record Segment(string Run, string Model, int Context, int Batch, int SuperBatch,
        TiledAttentionMode Attention, int Slots, int Position, int Tokens, double Measured, bool CpuMtp = false,
        bool CopyQueue = false)
    {
        public bool Shared => !Run.StartsWith("p2", StringComparison.Ordinal) && !Run.StartsWith("tile", StringComparison.Ordinal) &&
                              !Run.StartsWith("mtp", StringComparison.Ordinal) && !Run.StartsWith("d22", StringComparison.Ordinal) &&
                              !Run.StartsWith("h22", StringComparison.Ordinal) &&
                              Model != Q8;

        /// <summary>The run "p2 q4 b512" (batch-major 512, measured once) ran its segments after the first 12-16% faster
        /// than the estimate, the sweep's batch-major 512 of the same model at 16K (shared card) 14% slower: batch-major
        /// small batches spread that much between runs.</summary>
        /// <remarks>The constants now follow the kernels of 2026-12-24 (<see cref="Points"/>), so the runs of older
        /// ones are a looser check: Qwen4's of the day before the copy queue and its smallest cache come out up to 23%
        /// high, a dense one of the sweep 17%.</remarks>
        public double Tolerance => Shared || Model == Q4 && (Run.StartsWith("p2", StringComparison.Ordinal) ||
                Run.StartsWith("h22", StringComparison.Ordinal)) ? SharedTolerance
            : Run.StartsWith("sweep", StringComparison.Ordinal) || Run.StartsWith("h22", StringComparison.Ordinal) ? SpreadTolerance : CleanTolerance;
    }

    internal static readonly Segment[] Segments =
    [
        new("tile q8 (design.md)", Q8, 33128, 512, 0, Tiled, 0, 0, 2048, 1043),
        new("tile q8 (design.md)", Q8, 33128, 512, 0, Tiled, 0, 2048, 6144, 821),
        new("tile q8 (design.md)", Q8, 33128, 512, 0, Tiled, 0, 8192, 24576, 383),
        new("tile off q8 (design.md)", Q8, 33128, 512, 0, Grouped, 0, 0, 2048, 970),
        new("tile off q8 (design.md)", Q8, 33128, 512, 0, Grouped, 0, 2048, 6144, 584),
        new("tile off q8 (design.md)", Q8, 33128, 512, 0, Grouped, 0, 8192, 24576, 216),
        new("p2 q30 sb off", Q30, 16600, 2048, 0, Tiled, 4068, 0, 2048, 815),
        new("p2 q30 sb off", Q30, 16600, 2048, 0, Tiled, 4068, 2048, 14272, 595),
        new("p2 q30 sb 4096", Q30, 16600, 2048, 4096, Tiled, 4063, 0, 2048, 815),
        new("p2 q30 sb 4096", Q30, 16600, 2048, 4096, Tiled, 4063, 2048, 14272, 623),
        new("p2 q30 b512 sb 4096", Q30, 16600, 512, 4096, Tiled, 4170, 0, 2048, 704),
        new("p2 q30 b512 sb 4096", Q30, 16600, 512, 4096, Tiled, 4170, 2048, 14272, 568),
        new("p2 q35 sb off", Q35, 16600, 2048, 0, Tiled, 5735, 0, 2048, 747),
        new("p2 q35 sb off", Q35, 16600, 2048, 0, Tiled, 5735, 2048, 14272, 1039),
        new("p2 q35 sb 4096", Q35, 16600, 2048, 4096, Tiled, 5727, 0, 2048, 756),
        new("p2 q35 sb 4096", Q35, 16600, 2048, 4096, Tiled, 5727, 2048, 14272, 1178),
        new("p2 q35 b512 sb 4096", Q35, 16600, 512, 4096, Tiled, 5945, 0, 2048, 677),
        new("p2 q35 b512 sb 4096", Q35, 16600, 512, 4096, Tiled, 5945, 2048, 14272, 1025),
        new("p2 q4 sb off", Q4, 65824, 1024, 0, Tiled, 3317, 0, 2048, 541),
        new("p2 q4 sb off", Q4, 65824, 1024, 0, Tiled, 3317, 2048, 14272, 740),
        new("p2 q4 sb off", Q4, 65824, 1024, 0, Tiled, 3317, 16320, 49088, 672),
        new("p2 q4 sb 4096", Q4, 65824, 1024, 4096, Tiled, 3285, 0, 2048, 676),
        new("p2 q4 sb 4096", Q4, 65824, 1024, 4096, Tiled, 3285, 2048, 14272, 1146),
        new("p2 q4 sb 4096", Q4, 65824, 1024, 4096, Tiled, 3285, 16320, 49088, 1095),
        new("p2 q4 b512", Q4, 65896, 512, 0, Tiled, 3400, 0, 2048, 411),
        new("p2 q4 b512", Q4, 65896, 512, 0, Tiled, 3400, 2048, 1984, 561),
        new("p2 q4 b512", Q4, 65896, 512, 0, Tiled, 3400, 4032, 12224, 550),
        new("p2 q4 b512", Q4, 65896, 512, 0, Tiled, 3400, 16256, 49088, 491),
        new("p2 q4 b512 sb 4096", Q4, 65896, 512, 4096, Tiled, 3362, 0, 2048, 653),
        new("p2 q4 b512 sb 4096", Q4, 65896, 512, 4096, Tiled, 3362, 2048, 1984, 924),
        new("p2 q4 b512 sb 4096", Q4, 65896, 512, 4096, Tiled, 3362, 4032, 12224, 1111),
        new("p2 q4 b512 sb 4096", Q4, 65896, 512, 4096, Tiled, 3362, 16256, 49088, 1044),
        new("p2 q4 sb 8192", Q4, 65824, 1024, 8192, Tiled, 3241, 0, 2048, 663),
        new("p2 q4 sb 8192", Q4, 65824, 1024, 8192, Tiled, 3241, 2048, 14272, 1148),
        new("p2 q4 sb 8192", Q4, 65824, 1024, 8192, Tiled, 3241, 16320, 49088, 1100),
        new("base q8", Q8, 33128, 512, 0, Grouped, 0, 0, 2048, 1010),
        new("base q8", Q8, 33128, 512, 0, Grouped, 0, 2048, 6080, 577),
        new("base q8", Q8, 33128, 512, 0, Grouped, 0, 8128, 8128, 324),
        new("base q8", Q8, 33128, 512, 0, Grouped, 0, 16256, 16320, 182),
        new("sweep q8 b128", Q8, 16600, 128, 0, Grouped, 0, 0, 4096, 815),
        new("sweep q8 b128", Q8, 16600, 128, 0, Grouped, 0, 4096, 12224, 360),
        new("sweep q8 b256", Q8, 16600, 256, 0, Grouped, 0, 0, 4096, 850),
        new("sweep q8 b256", Q8, 16600, 256, 0, Grouped, 0, 4096, 12224, 368),
        new("sweep q8 b512", Q8, 16600, 512, 0, Grouped, 0, 0, 4096, 879),
        new("sweep q8 b512", Q8, 16600, 512, 0, Grouped, 0, 4096, 12224, 373),
        new("sweep q8 b1024", Q8, 16600, 1024, 0, Grouped, 0, 0, 4096, 885),
        new("sweep q8 b1024", Q8, 16600, 1024, 0, Grouped, 0, 4096, 12224, 374),
        new("sweep q8 b2048", Q8, 16600, 2048, 0, Grouped, 0, 0, 4096, 782),
        new("sweep q8 b2048", Q8, 16600, 2048, 0, Grouped, 0, 4096, 12224, 374),
        new("sweep q8 b4096", Q8, 16600, 4096, 0, Grouped, 0, 0, 4096, 884),
        new("sweep q8 b4096", Q8, 16600, 4096, 0, Grouped, 0, 4096, 12224, 371),
        new("p1 q30", Q30, 33128, 1024, 0, Grouped, 2328, 8128, 8128, 307),
        new("p1 q30", Q30, 33128, 1024, 0, Grouped, 1996, 16256, 16320, 189),
        new("p1 q35", Q35, 33128, 1024, 0, Grouped, 4039, 8128, 8128, 566),
        new("p1 q35", Q35, 33128, 1024, 0, Grouped, 3534, 16256, 16320, 462),
        new("p1 q4", Q4, 65968, 1024, 0, Grouped, 2182, 8128, 8128, 614),
        new("p1 q4", Q4, 65968, 1024, 0, Grouped, 1870, 16256, 16320, 623),
        new("p1 q4", Q4, 65968, 1024, 0, Grouped, 1558, 32576, 32704, 590),
        new("sweep qwen3-30 b128", Q30, 16600, 128, 0, Grouped, 2456, 4096, 12224, 176),
        new("sweep qwen3-30 b256", Q30, 16600, 256, 0, Grouped, 2448, 4096, 12224, 249),
        new("sweep qwen3-30 b512", Q30, 16600, 512, 0, Grouped, 2432, 4096, 12224, 313),
        new("sweep qwen3-30 b1024", Q30, 16600, 1024, 0, Grouped, 2399, 4096, 12224, 364),
        new("sweep qwen3-30 b2048", Q30, 16600, 2048, 0, Grouped, 2333, 4096, 12224, 409),
        new("sweep qwen3-30 b4096", Q30, 16600, 4096, 0, Grouped, 2067, 4096, 12224, 421),
        new("sweep qwen3.5- b128", Q35, 16600, 128, 0, Grouped, 3255, 4096, 12224, 179),
        new("sweep qwen3.5- b256", Q35, 16600, 256, 0, Grouped, 3241, 4096, 12224, 258),
        new("sweep qwen3.5- b512", Q35, 16600, 512, 0, Grouped, 3209, 4096, 12224, 387),
        new("sweep qwen3.5- b1024", Q35, 16600, 1024, 0, Grouped, 3540, 4096, 12224, 614),
        new("sweep qwen3.5- b2048", Q35, 16600, 2048, 0, Grouped, 3400, 4096, 12224, 803),
        new("sweep qwen3.5- b4096", Q35, 16600, 4096, 0, Grouped, 3134, 4096, 12224, 964),
        new("sweep qwen4-35 b128", Q4, 16600, 128, 0, Grouped, 1756, 4096, 12224, 170),
        new("sweep qwen4-35 b256", Q4, 16600, 256, 0, Grouped, 1742, 4096, 12224, 237),
        new("sweep qwen4-35 b512", Q4, 16600, 512, 0, Grouped, 1713, 4096, 12224, 362),
        new("sweep qwen4-35 b1024", Q4, 16600, 1024, 0, Grouped, 1929, 4096, 12224, 638),
        new("sweep qwen4-35 b2048", Q4, 16600, 2048, 0, Grouped, 2048, 4096, 12224, 887),
        new("sweep qwen4-35 b4096", Q4, 16600, 4096, 0, Grouped, 1746, 4096, 12224, 1090),
        // The bench prompt (bench.ps1 -Mode chat: a fresh process per run, so the expert cache starts empty), batch 512.
        new("bench q8", Q8, 16600, 512, 0, Grouped, 0, 0, 486, 1057),
        new("bench q30", Q30, 16600, 512, 0, Grouped, 2432, 0, 486, 289),
        new("bench q35", Q35, 16600, 512, 0, Grouped, 3209, 0, 486, 225),
        new("bench q4", Q4, 16600, 512, 0, Grouped, 1713, 0, 497, 246),
        // One 127K segment of Qwen4-35B-A3B; slots: the mean over the run (the KV took
        // three pages of the cache as it grew, the governor dropped one).
        new("p1 q4 127K", Q4, 130128, 512, 0, Grouped, 1650, 0, 130048, 381),
        new("p1 q4 127K", Q4, 130128, 2048, 0, Grouped, 1490, 0, 130048, 711),
        // The MTP head on the CPU (debug key mtp-device=cpu), filling only its KV, on a clean card, today's defaults
        // (2026-12-22; the median of 5 runs at 16K and 64K).
        new("mtp q4 cpu head", Q4, 65752, 1024, 4096, Tiled, 3282, 0, 16384, 971, CpuMtp: true, CopyQueue: true),
        new("mtp q4 cpu head", Q4, 65752, 1024, 4096, Tiled, 3282, 16384, 49088, 1030, CpuMtp: true, CopyQueue: true),
        new("mtp q4 cpu head 127K", Q4, 130128, 1024, 4096, Tiled, 3255, 0, 130048, 874, CpuMtp: true, CopyQueue: true),
        // The clean-card baseline of today's defaults (2026-12-22): segments 0-2K, 2K-8K, 8K-16K, 16K-32K, 32K-64K (each
        // after 64 decoded tokens); the Qwen3 models' context stops at 32K (trained for 40960).
        new("d22 q8", Q8, 33128, 512, 0, Tiled, 0, 0, 2048, 1086, CopyQueue: true),
        new("d22 q8", Q8, 33128, 512, 0, Tiled, 0, 2112, 6080, 819, CopyQueue: true),
        new("d22 q8", Q8, 33128, 512, 0, Tiled, 0, 8256, 8128, 536, CopyQueue: true),
        new("d22 q8", Q8, 33128, 512, 0, Tiled, 0, 16448, 16320, 333, CopyQueue: true),
        new("d22 q30", Q30, 33128, 2048, 4096, Tiled, 4055, 0, 2048, 895, CopyQueue: true),
        new("d22 q30", Q30, 33128, 2048, 4096, Tiled, 4055, 2112, 6080, 951, CopyQueue: true),
        new("d22 q30", Q30, 33128, 2048, 4096, Tiled, 4055, 8256, 8128, 535, CopyQueue: true),
        new("d22 q30", Q30, 33128, 2048, 4096, Tiled, 4055, 16448, 16320, 298, CopyQueue: true),
        new("d22 q35", Q35, 65968, 2048, 4096, Tiled, 5711, 0, 2048, 767, CopyQueue: true),
        new("d22 q35", Q35, 65968, 2048, 4096, Tiled, 5711, 2112, 6080, 1524, CopyQueue: true),
        new("d22 q35", Q35, 65968, 2048, 4096, Tiled, 5711, 8256, 8128, 1262, CopyQueue: true),
        new("d22 q35", Q35, 65968, 2048, 4096, Tiled, 5711, 16448, 16320, 863, CopyQueue: true),
        new("d22 q35", Q35, 65968, 2048, 4096, Tiled, 5711, 32832, 32704, 524, CopyQueue: true),
        new("d22 q35 b1024", Q35, 65968, 1024, 4096, Tiled, 5857, 0, 2048, 805, CopyQueue: true),
        new("d22 q35 b1024", Q35, 65968, 1024, 4096, Tiled, 5857, 2112, 6080, 1478, CopyQueue: true),
        new("d22 q35 b1024", Q35, 65968, 1024, 4096, Tiled, 5857, 8256, 8128, 1178, CopyQueue: true),
        new("d22 q35 b1024", Q35, 65968, 1024, 4096, Tiled, 5857, 16448, 16320, 820, CopyQueue: true),
        new("d22 q35 b1024", Q35, 65968, 1024, 4096, Tiled, 5857, 32832, 32704, 509, CopyQueue: true),
        new("d22 q35 b4096", Q35, 65968, 4096, 0, Tiled, 5411, 0, 2048, 764, CopyQueue: true),
        new("d22 q35 b4096", Q35, 65968, 4096, 0, Tiled, 5411, 2112, 6080, 1473, CopyQueue: true),
        new("d22 q35 b4096", Q35, 65968, 4096, 0, Tiled, 5411, 8256, 8128, 1249, CopyQueue: true),
        new("d22 q35 b4096", Q35, 65968, 4096, 0, Tiled, 5411, 16448, 16320, 857, CopyQueue: true),
        new("d22 q35 b4096", Q35, 65968, 4096, 0, Tiled, 5411, 32832, 32704, 519, CopyQueue: true),
        new("d22 q4", Q4, 65968, 1024, 4096, Tiled, 3282, 0, 2048, 776, CopyQueue: true),
        new("d22 q4", Q4, 65968, 1024, 4096, Tiled, 3282, 2112, 6080, 1394, CopyQueue: true),
        new("d22 q4", Q4, 65968, 1024, 4096, Tiled, 3282, 8256, 8128, 1479, CopyQueue: true),
        new("d22 q4", Q4, 65968, 1024, 4096, Tiled, 3282, 16448, 16320, 1444, CopyQueue: true),
        new("d22 q4", Q4, 65968, 1024, 4096, Tiled, 3282, 32832, 32704, 1381, CopyQueue: true),
        new("d22 q4 b2048", Q4, 65968, 2048, 4096, Tiled, 3114, 0, 2048, 703, CopyQueue: true),
        new("d22 q4 b2048", Q4, 65968, 2048, 4096, Tiled, 3114, 2112, 6080, 1353, CopyQueue: true),
        new("d22 q4 b2048", Q4, 65968, 2048, 4096, Tiled, 3114, 8256, 8128, 1567, CopyQueue: true),
        new("d22 q4 b2048", Q4, 65968, 2048, 4096, Tiled, 3114, 16448, 16320, 1532, CopyQueue: true),
        new("d22 q4 b2048", Q4, 65968, 2048, 4096, Tiled, 3114, 32832, 32704, 1453, CopyQueue: true),
        new("d22 q4 b4096", Q4, 65968, 4096, 0, Tiled, 2806, 0, 2048, 702, CopyQueue: true),
        new("d22 q4 b4096", Q4, 65968, 4096, 0, Tiled, 2806, 2112, 6080, 1232, CopyQueue: true),
        new("d22 q4 b4096", Q4, 65968, 4096, 0, Tiled, 2806, 8256, 8128, 1371, CopyQueue: true),
        new("d22 q4 b4096", Q4, 65968, 4096, 0, Tiled, 2806, 16448, 16320, 1362, CopyQueue: true),
        new("d22 q4 b4096", Q4, 65968, 4096, 0, Tiled, 2806, 32832, 32704, 1288, CopyQueue: true),
        // Small expert caches (hog-vram=0 to 12G, 2026-12-22): ctxbench --points 1K,3800 (after 64 decoded tokens
        // for Qwen3-30B-A3B, 32 for Qwen4-35B-A3B and the rows marked so below), one run each (two repeats of Qwen3-30B-A3B at 12G and 512 within
        // 1%), each at the plan's super-batch (0: off; a cache of per-layer partitions keeps none) and the run's
        // slots; "d" rows prefill a single batch from position 0 (the distinct experts of a batch).
        new("h22 q30 12G b128 d", Q30, 4096, 128, 0, Tiled, 209, 0, 128, 100, CopyQueue: true),
        new("h22 q30 12G b256 d", Q30, 4096, 256, 0, Tiled, 199, 0, 256, 180, CopyQueue: true),
        new("h22 q30 12G b512 d", Q30, 4096, 512, 0, Tiled, 172, 0, 512, 302, CopyQueue: true),
        new("h22 q30 12G b1024 d", Q30, 4096, 1024, 0, Tiled, 139, 0, 1024, 471, CopyQueue: true),
        new("h22 q30 12G b256", Q30, 4096, 256, 0, Tiled, 199, 0, 1024, 169, CopyQueue: true),
        new("h22 q30 12G b256", Q30, 4096, 256, 0, Tiled, 199, 1088, 2712, 170, CopyQueue: true),
        new("h22 q30 12G b512", Q30, 4096, 512, 0, Tiled, 172, 0, 1024, 286, CopyQueue: true),
        new("h22 q30 12G b512", Q30, 4096, 512, 0, Tiled, 172, 1088, 2712, 263, CopyQueue: true),
        new("h22 q30 12G b1024", Q30, 4096, 1024, 0, Tiled, 139, 0, 1024, 464, CopyQueue: true),
        new("h22 q30 12G b1024", Q30, 4096, 1024, 0, Tiled, 139, 1088, 2712, 410, CopyQueue: true),
        new("h22 q30 11G b512", Q30, 4096, 512, 4096, Tiled, 538, 0, 1024, 349, CopyQueue: true),
        new("h22 q30 11G b512", Q30, 4096, 512, 4096, Tiled, 538, 1088, 2712, 324, CopyQueue: true),
        new("h22 q30 11G b1024", Q30, 4096, 1024, 4096, Tiled, 498, 0, 1024, 539, CopyQueue: true),
        new("h22 q30 11G b1024", Q30, 4096, 1024, 4096, Tiled, 498, 1088, 2712, 498, CopyQueue: true),
        new("h22 q30 10G b512 sb off", Q30, 4096, 512, 0, Tiled, 857, 0, 1024, 346, CopyQueue: true),
        new("h22 q30 10G b512 sb off", Q30, 4096, 512, 0, Tiled, 857, 1088, 2712, 377, CopyQueue: true),
        new("h22 q30 10G b1024 sb off", Q30, 4096, 1024, 0, Tiled, 817, 0, 1024, 550, CopyQueue: true),
        new("h22 q30 10G b1024 sb off", Q30, 4096, 1024, 0, Tiled, 817, 1088, 2712, 588, CopyQueue: true),
        new("h22 q30 10G b512", Q30, 4096, 512, 4096, Tiled, 846, 0, 1024, 544, CopyQueue: true),
        new("h22 q30 10G b512", Q30, 4096, 512, 4096, Tiled, 846, 1088, 2712, 1103, CopyQueue: true),
        new("h22 q30 10G b1024", Q30, 4096, 1024, 4096, Tiled, 806, 0, 1024, 507, CopyQueue: true),
        new("h22 q30 10G b1024", Q30, 4096, 1024, 4096, Tiled, 806, 1088, 2712, 1196, CopyQueue: true),
        new("h22 q30 10G b2048", Q30, 4096, 2048, 4096, Tiled, 725, 0, 1024, 541, CopyQueue: true),
        new("h22 q30 10G b2048", Q30, 4096, 2048, 4096, Tiled, 725, 1088, 2712, 675, CopyQueue: true),
        new("h22 q30 9G b512", Q30, 4096, 512, 4096, Tiled, 1154, 0, 1024, 561, CopyQueue: true),
        new("h22 q30 9G b512", Q30, 4096, 512, 4096, Tiled, 1154, 1088, 2712, 1113, CopyQueue: true),
        new("h22 q30 8G b512", Q30, 4096, 512, 4096, Tiled, 1476, 0, 1024, 553, CopyQueue: true),
        new("h22 q30 8G b512", Q30, 4096, 512, 4096, Tiled, 1476, 1088, 2712, 1098, CopyQueue: true),
        new("h22 q30 8G b1024", Q30, 4096, 1024, 4096, Tiled, 1435, 0, 1024, 552, CopyQueue: true),
        new("h22 q30 8G b1024", Q30, 4096, 1024, 4096, Tiled, 1435, 1088, 2712, 1274, CopyQueue: true),
        new("h22 q30 8G b2048", Q30, 4096, 2048, 4096, Tiled, 1353, 0, 1024, 552, CopyQueue: true),
        new("h22 q30 8G b2048", Q30, 4096, 2048, 4096, Tiled, 1353, 1088, 2712, 1189, CopyQueue: true),
        new("h22 q30 8G b512 sb off", Q30, 4096, 512, 0, Tiled, 1487, 0, 1024, 366, CopyQueue: true),
        new("h22 q30 8G b512 sb off", Q30, 4096, 512, 0, Tiled, 1487, 1088, 2712, 438, CopyQueue: true),
        new("h22 q30 4G b512", Q30, 4096, 512, 4096, Tiled, 2880, 0, 1024, 548, CopyQueue: true),
        new("h22 q30 4G b512", Q30, 4096, 512, 4096, Tiled, 2880, 1088, 2712, 1119, CopyQueue: true),
        new("h22 q30 4G b2048", Q30, 4096, 2048, 4096, Tiled, 2758, 0, 1024, 550, CopyQueue: true),
        new("h22 q30 4G b2048", Q30, 4096, 2048, 4096, Tiled, 2758, 1088, 2712, 1322, CopyQueue: true),
        new("h22 q30 4G b2048 d", Q30, 8192, 2048, 4096, Tiled, 2757, 0, 2048, 895, CopyQueue: true),
        new("h22 q30 4G b1024 d", Q30, 8192, 1024, 4096, Tiled, 2838, 0, 4096, 1295, CopyQueue: true),
        // The same at 32 decoded tokens (each a second run of its plan; the first, from the SSD, left out).
        new("h22 q30 0 b2048", Q30, 4096, 2048, 4096, Tiled, 4049, 0, 1024, 508, CopyQueue: true),
        new("h22 q30 0 b2048", Q30, 4096, 2048, 4096, Tiled, 4049, 1056, 2744, 1338, CopyQueue: true),
        new("h22 q30 2G b512", Q30, 4096, 512, 4096, Tiled, 3526, 0, 1024, 556, CopyQueue: true),
        new("h22 q30 2G b512", Q30, 4096, 512, 4096, Tiled, 3526, 1056, 2744, 1118, CopyQueue: true),
        new("h22 q30 6G b512", Q30, 4096, 512, 4096, Tiled, 2180, 0, 1024, 555, CopyQueue: true),
        new("h22 q30 6G b512", Q30, 4096, 512, 4096, Tiled, 2180, 1056, 2744, 1124, CopyQueue: true),
        new("h22 q35 6G b512", Q35, 8192, 512, 4096, Tiled, 2740, 0, 1024, 413, CopyQueue: true),
        new("h22 q35 6G b512", Q35, 8192, 512, 4096, Tiled, 2740, 1056, 2744, 1192, CopyQueue: true),
        new("h22 q35 6G b1024", Q35, 8192, 1024, 4096, Tiled, 2659, 0, 1024, 435, CopyQueue: true),
        new("h22 q35 6G b1024", Q35, 8192, 1024, 4096, Tiled, 2659, 1056, 2744, 1271, CopyQueue: true),
        new("h22 q35 10G b512", Q35, 8192, 512, 0, Tiled, 592, 0, 1024, 291, CopyQueue: true),
        new("h22 q35 10G b512", Q35, 8192, 512, 0, Tiled, 592, 1056, 2744, 301, CopyQueue: true),
        new("h22 q4 4G b1024", Q4, 8192, 1024, 4096, Tiled, 2023, 0, 1024, 442, CopyQueue: true),
        new("h22 q4 4G b1024", Q4, 8192, 1024, 4096, Tiled, 2023, 1056, 2744, 1038, CopyQueue: true),
        new("h22 q4 10G b256", Q4, 8192, 256, 0, Tiled, 159, 1056, 2744, 140, CopyQueue: true),
        new("h22 q4 10G b512", Q4, 8192, 512, 0, Tiled, 121, 0, 1024, 258, CopyQueue: true),
        new("h22 q4 10G b512", Q4, 8192, 512, 0, Tiled, 121, 1056, 2744, 251, CopyQueue: true),
        new("h22 q4 9G b512", Q4, 8192, 512, 0, Tiled, 426, 0, 1024, 293, CopyQueue: true),
        new("h22 q4 9G b512", Q4, 8192, 512, 0, Tiled, 426, 1056, 2744, 299, CopyQueue: true),
        new("h22 q4 9G b1024", Q4, 8192, 1024, 0, Tiled, 349, 0, 1024, 434, CopyQueue: true),
        new("h22 q4 9G b1024", Q4, 8192, 1024, 0, Tiled, 349, 1056, 2744, 437, CopyQueue: true),
        new("h22 q4 8G b512", Q4, 8192, 512, 0, Tiled, 744, 0, 1024, 288, CopyQueue: true),
        new("h22 q4 8G b512", Q4, 8192, 512, 0, Tiled, 744, 1056, 2744, 338, CopyQueue: true),
        new("h22 q4 8G b1024", Q4, 8192, 1024, 0, Tiled, 667, 0, 1024, 439, CopyQueue: true),
        new("h22 q4 8G b1024", Q4, 8192, 1024, 0, Tiled, 667, 1056, 2744, 509, CopyQueue: true),
        new("h22 q4 6G b512", Q4, 8192, 512, 4096, Tiled, 1403, 0, 1024, 462, CopyQueue: true),
        new("h22 q4 6G b512", Q4, 8192, 512, 4096, Tiled, 1403, 1056, 2744, 1075, CopyQueue: true),
        new("h22 q4 6G b1024", Q4, 8192, 1024, 4096, Tiled, 1330, 0, 1024, 440, CopyQueue: true),
        new("h22 q4 6G b1024", Q4, 8192, 1024, 4096, Tiled, 1330, 1056, 2744, 1082, CopyQueue: true),
        new("h22 q4 6G b2048", Q4, 8192, 2048, 4096, Tiled, 1184, 0, 1024, 433, CopyQueue: true),
        new("h22 q4 6G b2048", Q4, 8192, 2048, 4096, Tiled, 1184, 1056, 2744, 997, CopyQueue: true),
    ];

    /// <summary>Tolerance of <see cref="Points"/>.</summary>
    public const double PointTolerance = 0.16;

    /// <summary>The cost model of the calibration the <see cref="Points"/> ran with (RX 6800, Ryzen 7 5700X,
    /// 2026-12-24).</summary>
    private static readonly CostModel PointCost = new()
    {
        VramBandwidth = 406.26e9, CpuBandwidth = 36.09e9, UploadBandwidth = 10.988e9, CopyBandwidth = 14.12e9,
        CpuPrefillFlops = 414.26e9, CpuExpertFlops = 512.64e9, GpuGemmFlops = 8.8717e12, SyncSeconds = 56.1e-6,
        SubmitSeconds = 10.07e-6, DispatchSeconds = 3.71e-6, CpuCallSeconds = 65.1e-6, Calibrated = true, Key = "test",
    };

    /// <summary>One segment of the 2026-12-24 runs with the program's own plan. <paramref name="Slots"/>: the run's
    /// expert slots; <paramref name="Batch"/>: its prefill batch where the plan of the whole card has another;
    /// <paramref name="CpuExperts"/>: experts=cpu with prefill-miss=cpu; <paramref name="PrefillSlots"/>: experts=cpu
    /// with its prefill slots; <paramref name="Fitted"/>: the constants were fitted to it, else it is a check;
    /// <paramref name="CpuMtp"/>: a run with speculation, whose draft head prefills on the CPU.</summary>
    internal sealed record Point(string Case, string Model, int Context, int Slots, int Position, int Tokens,
        double Measured, int Batch = 0, bool CpuExperts = false, bool PrefillSlots = false, bool Fitted = false,
        bool CpuMtp = false);

    /// <summary>ctxbench on a clean card, medians of 2-3 interleaved runs: the defaults, <c>copies</c>
    /// (decode-readback=copies), <c>6G</c> and <c>3G</c> (--vram-limit), <c>cpux</c> and <c>slots</c> (experts=cpu).
    /// <c>old 12-23</c>: two Qwen4 segments of a build of the day before. <c>agents</c>: single runs of 2027-01-02 at the
    /// contexts of auto:agents; the attention share of Qwen3.5-9B was fitted to its three, the other constants were chosen before; of the 35B models only the runs that started
    /// with the file in the page cache.</summary>
    internal static readonly Point[] Points =
    [
        new("normal", Q30, 784, 4240, 0, 512, 314, Fitted: true),
        new("normal", Q30, 16792, 4055, 0, 2048, 894),
        new("normal", Q30, 16792, 4055, 2176, 14208, 684, Fitted: true),
        new("copies", Q30, 2456, 4111, 640, 1408, 1659),
        new("6G", Q30, 8480, 1329, 0, 512, 312, Batch: 1024),
        new("6G", Q30, 8480, 1329, 576, 1472, 950, Batch: 1024),
        new("6G", Q30, 8480, 1329, 2112, 6080, 989, Batch: 1024, Fitted: true),
        new("3G", Q30, 4096, 447, 0, 512, 306, Batch: 512),
        new("3G", Q30, 4096, 447, 576, 1472, 350, Batch: 512, Fitted: true),
        new("cpux", Q30, 2264, 0, 0, 512, 84.6, CpuExperts: true, Fitted: true),
        new("cpux", Q30, 2264, 0, 576, 1472, 99, CpuExperts: true, Fitted: true),
        new("slots", Q30, 2264, 0, 576, 1472, 1482, PrefillSlots: true),
        new("normal", Q8, 784, 0, 0, 512, 1122, Fitted: true),
        new("normal", Q8, 16792, 0, 0, 2048, 1108, Fitted: true),
        new("normal", Q8, 16792, 0, 2176, 14208, 639, Fitted: true),
        new("normal", Q9, 784, 0, 0, 512, 1030, Fitted: true),
        new("normal", Q9, 16792, 0, 0, 2048, 1176, Fitted: true),
        new("normal", Q9, 16792, 0, 2176, 14208, 977),
        new("normal", Q35, 784, 5905, 0, 512, 299),
        new("normal", Q35, 16792, 5715, 0, 2048, 829, Fitted: true),
        new("normal", Q35, 16792, 5715, 2176, 14208, 1385),
        new("copies", Q35, 2456, 5735, 640, 1408, 1416),
        new("6G", Q35, 8480, 1356, 0, 512, 281, Batch: 1024, Fitted: true),
        new("6G", Q35, 8480, 1356, 576, 1472, 797, Batch: 1024, Fitted: true),
        new("6G", Q35, 8480, 1356, 2112, 6080, 1309, Batch: 1024),
        new("cpux", Q35, 2264, 0, 0, 512, 116.2, CpuExperts: true),
        new("cpux", Q35, 2264, 0, 576, 1472, 156.3, CpuExperts: true),
        new("slots", Q35, 2264, 0, 576, 1472, 1343, PrefillSlots: true),
        new("normal", Q4, 784, 3403, 0, 512, 285),
        new("old 12-23", Q4, 16600, 3159, 0, 2048, 730),
        new("old 12-23", Q4, 16600, 3159, 2112, 14272, 1551),
        new("agents", Q9, 184320, 0, 0, 32768, 812, Fitted: true),
        new("agents", Q9, 184320, 0, 32896, 98176, 329, Fitted: true),
        new("agents", Q9, 184320, 0, 131200, 51072, 193, Fitted: true),
        new("agents", Q35, 180224, 5762, 0, 16384, 1382),
        new("agents", Q4, 262144, 3285, 0, 16384, 1064, CpuMtp: true),
    ];

    internal static double Estimate(Point s, PrefillConstants k)
    {
        ModelInventory inv = Inventory(s.Model);
        HardwareInfo hw = Machine(15.2, 24, PointCost) with { DmlAttentionUnsupported = null };
        // The runs read the experts through the page cache (the CPU runs touched about 14 GB in 4 s, on a SATA SSD).
        var d = new DebugOptions
        {
            ExpertCopyQueue = true, RouteAhead = true, MaxExpertSlots = s.Slots, ExpertSource = ExpertSource.Mmap,
        };
        if (s.CpuExperts || s.PrefillSlots)
        {
            d = d with { ExpertMode = ExpertMode.Cpu, PrefillMissPolicy = s.CpuExperts ? ExpertMissPolicy.Cpu : d.PrefillMissPolicy };
        }
        var o = new PlanOptions { ContextSize = s.Context, Debug = d, Mtp = s.CpuMtp };
        o = o with { MaxBatch = s.Batch > 0 ? s.Batch : PlacementSolver.ChooseBatch(inv, hw, o) };
        PlacementPlan p = PlacementSolver.Solve(inv, hw, o);
        p = s.CpuMtp ? p with { MtpBytes = 0 } : p;
        return PlacementSolver.PrefillOf(inv, p, o, k)
            .TokensPerSecond(s.Tokens, s.Position, cold: s.Position == 0);
    }

    [SkippableFact]
    public void EstimateIsWithinToleranceOfThePoints()
    {
        var table = new StringBuilder("| Case | Model | Segment | Measured | Estimate | Error | |\n|---|---|---|---|---|---|---|\n");
        var failed = new List<string>();
        var errors = new List<(bool Fitted, double Error)>();
        foreach (Point s in Points)
        {
            double est = Estimate(s, PrefillConstants.Fitted), err = est / s.Measured - 1;
            string row = string.Create(CultureInfo.InvariantCulture,
                $"| {s.Case} | {s.Model} | {s.Position}+{s.Tokens} | {s.Measured:F0} | {est:F0} | {Math.Round(err * 100):+0;-0;0}% | {(s.Fitted ? "fitted" : "check")} |");
            table.AppendLine(row);
            errors.Add((s.Fitted, err));
            if (Math.Abs(err) > PointTolerance)
            {
                failed.Add(row);
            }
        }
        foreach (var half in errors.GroupBy(e => e.Fitted))
        {
            table.AppendLine(CultureInfo.InvariantCulture,
                $"{(half.Key ? "fitted" : "check")}: rms {Math.Sqrt(half.Average(e => e.Error * e.Error)):P1}, mean {half.Average(e => e.Error):P1}");
        }
        output.WriteLine(table.ToString());
        Assert.True(failed.Count == 0, $"{failed.Count} point(s) outside the tolerance:\n" + string.Join("\n", failed));
    }

    private static readonly Dictionary<string, ModelInventory> Inventories = new();

    private static ModelInventory Inventory(string model)
    {
        lock (Inventories)
        {
            if (!Inventories.TryGetValue(model, out ModelInventory? inv))
            {
                string path = TestModels.All.First(p => Path.GetFileNameWithoutExtension(p) == model);
                TestModels.Require(path);
                using var f = Gguf.GgufFile.Open(path);
                Inventories[model] = inv = ModelInventory.FromGguf(f);
            }
            return inv;
        }
    }

    /// <summary>The estimate of a segment with <paramref name="k"/>: the plan of the run's inputs on the RX 6800's 15.2 GiB
    /// budget, its expert slots capped at the run's.</summary>
    internal static double Estimate(Segment s, PrefillConstants k) =>
        Estimator(s, k).TokensPerSecond(s.Tokens, s.Position, cold: s.Position == 0);

    internal static PrefillEstimator Estimator(Segment s, PrefillConstants k)
    {
        (ModelInventory inv, PlacementPlan p, PlanOptions o) = PlanOf(s);
        return PlacementSolver.PrefillOf(inv, p, o, k);
    }

    private static readonly Dictionary<Segment, (ModelInventory, PlacementPlan, PlanOptions)> Plans = new();

    /// <summary>The plan of a segment's run (cached: the constants change only the estimate).</summary>
    internal static (ModelInventory Inventory, PlacementPlan Plan, PlanOptions Options) PlanOf(Segment s)
    {
        lock (Plans)
        {
            if (Plans.TryGetValue(s, out var cached))
            {
                return cached;
            }
        }
        ModelInventory inv = Inventory(s.Model);
        HardwareInfo hw = Machine(15.2, 32, Measured) with { DmlAttentionUnsupported = null };
        var o = new PlanOptions
        {
            Mtp = s.CpuMtp,
            ContextSize = s.Context,
            MaxBatch = s.Batch,
            Debug = new DebugOptions
            {
                SuperBatchTokens = s.SuperBatch, TiledAttention = s.Attention, MaxExpertSlots = s.Slots,
                ExpertCopyQueue = s.CopyQueue, RouteAhead = s.CopyQueue,
            },
        };
        PlacementPlan p = PlacementSolver.Solve(inv, hw, o);
        p = s.CpuMtp ? p with { MtpBytes = 0 } : p;
        lock (Plans)
        {
            Plans[s] = (inv, p, o);
        }
        return (inv, p, o);
    }

    [SkippableFact]
    public void EstimateIsWithinToleranceOfTheMeasuredSegments()
    {
        var table = new StringBuilder("| Run | Segment | Measured | Estimate | Error |\n|---|---|---|---|---|\n");
        var failed = new List<string>();
        foreach (Segment s in Segments)
        {
            double est = Estimate(s, PrefillConstants.Fitted), err = est / s.Measured - 1;
            string row = string.Create(CultureInfo.InvariantCulture,
                $"| {s.Run} | {s.Position}+{s.Tokens}{(s.Position == 0 ? " (cold)" : "")} | {s.Measured:F0} | {est:F0} | {Math.Round(err * 100):+0;-0;0}% |");
            table.AppendLine(row);
            if (Math.Abs(err) > s.Tolerance)
            {
                failed.Add(row);
            }
        }
        output.WriteLine(table.ToString());
        Assert.True(failed.Count == 0, $"{failed.Count} segment(s) outside the tolerance:\n" + string.Join("\n", failed));
    }
}
