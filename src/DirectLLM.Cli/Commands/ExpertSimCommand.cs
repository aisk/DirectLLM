using System.CommandLine;
using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev expert-sim</c>: replays a routing trace (debug key route-trace) through VRAM expert cache
/// policies (<see cref="ExpertCacheSim"/>) at one or more slot counts and prints, per policy, the hit rate per phase
/// next to the trace's own, the CPU-path layers, misses and background uploads per decode step, the cold phase after
/// each prompt and a step-time estimate; <c>--detail</c> adds the per-layer misses and the routing weights of the
/// misses.</summary>
internal static class ExpertSimCommand
{
    public static Command Create()
    {
        var trace = new Option<string>("--trace") { Description = "Routing trace file (--debug route-trace=PATH)", Required = true };
        var policy = new Option<string>("--policy")
        {
            Description = "Policies, comma-separated: lru (the engine's eviction; the engine runs lru+admit), lru-np (scan hits not promoted), crf[:halflife[:prefill weight]] " +
                          "(llama.cpp's ClassLRU), hot[:halflife[:prefill weight]] (ds4), belady (the bound), each optionally +admit[:halflife[:prompt weight]] (the engine's admission, default " +
                          $"{ExpertAdmission.DefaultHalfLife}:{ExpertAdmission.DefaultPromptWeight}); " +
                          $"all = {ExpertPolicySpec.All}",
            DefaultValueFactory = _ => "lru",
        };
        var slots = new Option<string?>("--slots") { Description = "Cache slots, comma-separated (default: the trace's, with its page drops)" };
        var perLayer = new Option<string>("--per-layer")
        {
            Description = "With --slots: per-layer LRU partitions (auto: the engine's rule)",
            DefaultValueFactory = _ => "auto",
        };
        var uploads = new Option<string>("--uploads")
        {
            Description = "Background uploads: modeled (as the engine starts them, committed a layer later) or recorded " +
                          "(the trace's commits; lru at the trace's slots only: must reproduce the engine's decisions exactly)",
            DefaultValueFactory = _ => "modeled",
        };
        var lag = new Option<int>("--upload-lag") { Description = "MoE layers until a modeled upload is committed", DefaultValueFactory = _ => 1 };
        var perLayerUploads = new Option<int?>("--uploads-per-layer") { Description = "Background uploads per layer and row (default: the trace's)" };
        var stop = new Option<int?>("--uploads-stop") { Description = "No upload after this many decode steps after a prompt (default: the trace's; 0: none)" };
        var window = new Option<string?>("--window") { Description = "Decode steps after each prompt to measure, e.g. 128-255 (default: all)" };
        var msMiss = new Option<double>("--ms-miss") { Description = "Estimate: ms per CPU miss", DefaultValueFactory = _ => 0.18 };
        var msLayer = new Option<double>("--ms-cpu-layer") { Description = "Estimate: ms per CPU-path layer", DefaultValueFactory = _ => 0 };
        var msUpload = new Option<double>("--ms-upload") { Description = "Estimate: ms per background upload", DefaultValueFactory = _ => 0 };
        var detail = new Option<bool>("--detail") { Description = "Per-layer decode misses and the routing weights of the misses, per run" };
        var cmd = new Command("expert-sim", "Replay a routing trace through expert cache policies: hit rates, misses, uploads")
        {
            trace, policy, slots, perLayer, uploads, lag, perLayerUploads, stop, window, msMiss, msLayer, msUpload, detail,
        };
        cmd.SetAction(r =>
        {
            RouteTraceReader t = RouteTraceReader.Read(r.GetValue(trace)!);
            RouteTraceHeader h = t.Header;
            Console.WriteLine($"{h.Name} ({h.Architecture}, {h.File}): {h.Layers} layers x {h.Experts} experts, top-{h.K}; " +
                              $"traced {h.Time.ToLocalTime():yyyy-MM-dd HH:mm}, {t.Events.Count} records{(t.Truncated ? " (cut short)" : "")}");
            foreach (RouteCacheEvent c in t.Events.OfType<RouteCacheEvent>())
            {
                string mode = c.Mode switch { 0 => "cpu", 1 => "resident", _ => "cache" };
                Console.WriteLine($"  experts {mode}: {c.Slots} slots{(c.Partitions > 0 ? $" in {c.Partitions} per-layer partitions" : "")}, " +
                                  $"{c.GpuLayers} GPU layers, decode-miss {Miss(c.DecodeMiss)}, verify-miss {Miss(c.VerifyMiss)}, " +
                                  $"{c.UploadsPerLayer} upload(s) per layer{(c.UploadsStop > 0 ? $", none after decode step {c.UploadsStop}" : "")}");
            }
            var steps = t.Events.OfType<RouteStepEvent>().GroupBy(s => s.Phase)
                .Select(g => $"{g.Count()} {g.Key.ToString().ToLowerInvariant()} ({g.Sum(s => (long)s.Tokens)} tokens)");
            Console.WriteLine($"  steps: {string.Join(", ", steps)}");

            var specs = ExpertPolicySpec.ParseList(r.GetValue(policy)!);
            int?[] slotList = r.GetValue(slots) is { } sl
                ? sl.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                    .Select(x => (int?)int.Parse(x, CultureInfo.InvariantCulture)).ToArray()
                : [null];
            bool? layerOpt = r.GetValue(perLayer) switch
            {
                "on" => true,
                "off" => false,
                "auto" => null,
                var v => throw new ArgumentException($"--per-layer {v}: auto, on or off"),
            };
            SimUploads up = r.GetValue(uploads) switch
            {
                "modeled" => SimUploads.Modeled,
                "recorded" => SimUploads.Recorded,
                var v => throw new ArgumentException($"--uploads {v}: modeled or recorded"),
            };
            (int, int)? win = null;
            if (r.GetValue(window) is { } w)
            {
                string[] p = w.Split('-');
                win = (int.Parse(p[0], CultureInfo.InvariantCulture),
                    p.Length > 1 && p[1] != "" ? int.Parse(p[1], CultureInfo.InvariantCulture) : int.MaxValue);
            }
            var results = new List<(ExpertSimResult Result, ExpertCacheSimOptions Options)>();
            foreach (int? n in slotList)
            {
                foreach (ExpertPolicySpec spec in specs)
                {
                    var o = new ExpertCacheSimOptions
                    {
                        Policy = spec,
                        Slots = n,
                        PerLayer = layerOpt,
                        Uploads = up,
                        UploadLag = Math.Max(1, r.GetValue(lag)),
                        UploadsPerLayer = r.GetValue(perLayerUploads),
                        UploadsStop = r.GetValue(stop),
                        Window = win,
                        MsPerMiss = r.GetValue(msMiss),
                        MsPerCpuLayer = r.GetValue(msLayer),
                        MsPerUpload = r.GetValue(msUpload),
                    };
                    results.Add((ExpertCacheSim.Run(t, o), o));
                }
            }

            ExpertSimResult first = results[0].Result;
            if (first.EngineStats is { } es)
            {
                Console.WriteLine($"  trace hits {first.TraceHits}, engine statistics {es.Hits}: " +
                                  (first.TraceHits == es.Hits ? "equal" : "DIFFERENT"));
            }
            Console.WriteLine();
            Console.WriteLine("| Policy | Slots | Decode hits | Traced | Verify hits | Traced | Prefill hits | Traced | CPU layers/step | Misses/step | Uploads/step | Cold steps | Est. ms/step | Same decisions |");
            Console.WriteLine("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
            foreach ((ExpertSimResult res, ExpertCacheSimOptions o) in results)
            {
                string same = res.Compared == 0 ? "-" : $"{res.Compared - res.Mismatches}/{res.Compared}";
                Console.WriteLine($"| {res.Policy.Text} | {res.Slots}{(res.Partitions > 0 ? "/L" : "")} | {Pct(res.Decode.HitRate, res.Decode.Distinct)} | " +
                                  $"{Pct(res.Decode.RecordedHitRate, res.Decode.RecordedDistinct)} | {Pct(res.Verify.HitRate, res.Verify.Distinct)} | " +
                                  $"{Pct(res.Verify.RecordedHitRate, res.Verify.RecordedDistinct)} | {Pct(res.Prefill.HitRate, res.Prefill.Distinct)} | " +
                                  $"{Pct(res.Prefill.RecordedHitRate, res.Prefill.RecordedDistinct)} | {res.CpuLayersPerStep:F2} | " +
                                  $"{res.MissesPerStep:F2} | {res.UploadsPerStep:F2} | {(res.Replies > 0 ? res.ColdSteps.ToString("F1", CultureInfo.InvariantCulture) : "-")} | " +
                                  $"{res.EstimatedMs(o):F2} | {same} |");
            }
            foreach ((ExpertSimResult res, _) in results)
            {
                if (res.Mismatches > 0)
                {
                    Console.WriteLine($"{res.Policy.Text} at {res.Slots} slots: first different decision at {res.FirstMismatch}");
                }
            }
            if (!r.GetValue(detail))
            {
                return;
            }
            foreach ((ExpertSimResult res, _) in results)
            {
                Console.WriteLine();
                Console.WriteLine($"{res.Policy.Text}, {res.Slots} slots: decode {res.DecodeSteps} steps, {res.Decode.Batches + res.Verify.Batches} layer batches");
                var layers = Enumerable.Range(0, res.LayerMisses.Length).Where(l => res.LayerDistinct[l] > 0)
                    .Select(l => (Layer: l, Rate: (double)res.LayerMisses[l] / res.LayerDistinct[l])).ToList();
                if (layers.Count > 0)
                {
                    Console.WriteLine("  decode miss rate per layer: " +
                                      string.Join(" ", layers.Select(x => $"{x.Layer}:{x.Rate * 100:F0}")));
                    double mean = layers.Average(x => x.Rate);
                    Console.WriteLine($"  mean {mean * 100:F1}%, min {layers.Min(x => x.Rate) * 100:F1}%, max {layers.Max(x => x.Rate) * 100:F1}%");
                }
                if (res.PredictedBatches > 0)
                {
                    Console.WriteLine($"  warmer: {(double)res.Predicted / res.PredictedBatches:F1} experts predicted per layer, " +
                                      $"{100.0 * res.PredictedRoutedHits / Math.Max(1, res.PredictedRouted):F1}% of the routed experts " +
                                      $"and {100.0 * res.PredictedMissHits / Math.Max(1, res.PredictedMisses):F1}% of the CPU misses " +
                                      $"({res.PredictedMisses}) among them");
                }
                long misses = res.MissWeights.Sum();
                if (misses > 0)
                {
                    var labels = new List<string>();
                    double lo = 0;
                    for (int i = 0; i < res.MissWeights.Length; i++)
                    {
                        double hi = i < ExpertSimResult.MissWeightBounds.Length ? ExpertSimResult.MissWeightBounds[i] : 1;
                        string close = i < ExpertSimResult.MissWeightBounds.Length ? ")" : "]";
                        labels.Add($"[{lo:0.##},{hi:0.##}{close}: {100.0 * res.MissWeights[i] / misses:F1}%");
                        lo = hi;
                    }
                    Console.WriteLine($"  routing weight of the decode misses: {string.Join(", ", labels)}");
                    long cpuLayers = res.Decode.CpuLayers + res.Verify.CpuLayers;
                    Console.WriteLine("  CPU-path layers whose misses all weigh under " + string.Join(", ",
                        ExpertSimResult.SkipThresholds.Select((th, i) =>
                            $"{th:0.##}: {100.0 * res.SkippableLayers[i] / Math.Max(1, cpuLayers):F1}%")));
                }
            }
        });
        return cmd;
    }

    private static string Miss(byte policy) => policy == (byte)ExpertMissPolicy.Upload ? "upload" : "cpu";

    private static string Pct(double rate, long n) =>
        n == 0 || double.IsNaN(rate) ? "-" : (rate * 100).ToString("F2", CultureInfo.InvariantCulture) + "%";
}
