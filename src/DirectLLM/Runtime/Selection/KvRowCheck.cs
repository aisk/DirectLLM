using System.Diagnostics;
using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime.Selection;

/// <summary>An attention kernel as a load runs it.</summary>
internal enum KvAttentionForm
{
    Tiled,
    Grouped,
    PerHead,

    /// <summary>The grouped kernel over the selected keys of Qwen4's QSA layers.</summary>
    SparseGrouped,

    SparsePerHead,
}

/// <summary>The attention kernels of a load with quantized KV rows. The selectors check theirs over fp16 rows, and a
/// driver may compile one variant wrongly and its neighbours right, so such a load runs only variants that gave the
/// right result on this adapter and driver over its own row format, head dim, GQA group, wave size and window: a tile
/// shape that does not is passed over for the next, then for the grouped kernel, then for the per-head one. Results
/// are kept in the adapter's <see cref="KernelFile"/>, under the row format; fp16 loads neither run nor read
/// them.</summary>
internal static class KvRowCheck
{
    private const string Version = "kv rows 1";

    private static readonly string[] ShaderFiles = ["attn_tile.hlsl", "attn_group.hlsl", "attn.hlsl", "attn_combine.hlsl", "fwht.hlsl"];

    /// <summary>Largest relative error over all outputs. The kernels measure up to 2e-6, and one wrong row of some
    /// hundred shows from an error of 2e-4 of its own.</summary>
    public const double Tolerance = 1e-5;

    /// <summary>That of the per-head kernels, after which nothing is left to run.</summary>
    public const double LastTolerance = 1e-4;

    public static string SelectorId(KvFormats kv) => $"kv-rows/{kv.Id}";

    /// <summary><paramref name="paths"/> (<see cref="KernelPaths.WithKv"/> applied) with the attention kernels that passed,
    /// and whether the sparse attention may run grouped. <paramref name="wrong"/> says why a form gives a wrong result under
    /// the paths, or null. Throws when a per-head kernel the model needs is wrong.</summary>
    public static (KernelPaths Paths, bool SparseGrouped) Choose(KernelPaths paths, DeviceCaps caps, ModelConfig c,
        Func<KvAttentionForm, KernelPaths, string?> wrong, Action<string>? log)
    {
        int heads = c.HeadCount, kv = c.HeadCountKv, hd = c.HeadDim;
        bool Passes(KvAttentionForm form, KernelPaths p, string next)
        {
            if (wrong(form, p) is not { } why)
            {
                return true;
            }
            log?.Invoke($"warning: GPU: an attention kernel over {paths.Kv.Id} KV rows is not used on this adapter and driver ({why}); {next}");
            return false;
        }
        if (paths.TiledAttention is TiledAttentionMode.Auto or TiledAttentionMode.On && AttnTileConfig.Covers(heads, kv, hd))
        {
            AttnTileShape[] shapes = [.. Enum.GetValues<AttnTileShape>().Prepend(paths.AttnTileShape)
                .Where(s => !AttnTileConfig.NeedsDot2(s) || AttnTileConfig.SupportsDot2(caps))
                .DistinctBy(s => AttnTileConfig.For(hd, heads / kv, s))];
            int i = Array.FindIndex(shapes, s => Passes(KvAttentionForm.Tiled, paths with { AttnTileShape = s },
                s == shapes[^1] ? "no tile shape is left" : "trying the next tile shape"));
            paths = i >= 0 ? paths with { AttnTileShape = shapes[i] } : paths with { TiledAttention = TiledAttentionMode.Off };
        }
        // Batches too small to tile take the grouped kernel: without it every batch runs per head.
        if (PrefillAttention.Grouped(heads, kv, hd, paths.TiledAttention) &&
            !Passes(KvAttentionForm.Grouped, paths, "every batch runs per query head, which is slower"))
        {
            paths = paths with { TiledAttention = TiledAttentionMode.PerHead };
        }
        if (!PrefillAttention.Grouped(heads, kv, hd, paths.TiledAttention))
        {
            Need(KvAttentionForm.PerHead);
        }
        bool sparseGrouped = true;
        if (c.Qwen4 is { } qwen4 && Enumerable.Range(0, qwen4.CompressRatios.Length).Any(qwen4.IsQsa))
        {
            sparseGrouped = GpuKernels.GroupedShape(heads, kv, hd) &&
                Passes(KvAttentionForm.SparseGrouped, paths, "sparse attention runs per query head, which is slower");
            if (!sparseGrouped)
            {
                Need(KvAttentionForm.SparsePerHead);
            }
        }
        return (paths, sparseGrouped);

        void Need(KvAttentionForm form)
        {
            if (wrong(form, paths) is { } why)
            {
                throw new InvalidOperationException($"no attention kernel gives right results over {paths.Kv.Id} KV rows on this adapter and driver ({why}); load with fp16 rows");
            }
        }
    }

    /// <summary><see cref="Choose(KernelPaths, DeviceCaps, ModelConfig, Func{KvAttentionForm, KernelPaths, string?}, Action{string}?)"/>
    /// by results stored for the adapter, else by running the kernels on <paramref name="device"/>.</summary>
    public static (KernelPaths Paths, bool SparseGrouped) Choose(GpuDevice device, KernelPaths paths, ModelConfig c,
        string? directory, Action<string>? log)
    {
        string key = KernelStore.KeyFor(device), id = SelectorId(paths.Kv);
        string stamp = KernelSelectors.Stamp(Version, ShaderFiles, device.Compiler.ExpandedSource);
        SelectorRecord? stored = KernelStore.Read(key, directory)?.Selector(id) is { } r && r.Stamp == stamp ? r : null;
        var fresh = new List<CandidateRecord>();
        long start = Stopwatch.GetTimestamp();
        (KernelPaths, bool) chosen = Choose(paths, device.Caps, c, Wrong, log);
        if (fresh.Count > 0)
        {
            log?.Invoke(string.Create(CultureInfo.InvariantCulture,
                $"GPU: checked {fresh.Count} attention kernels over {paths.Kv.Id} KV rows in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms"));
            Store(key, directory, id, stamp, fresh);
        }
        return chosen;

        string? Wrong(KvAttentionForm form, KernelPaths p)
        {
            foreach (int window in c.SlidingLayers is null || form >= KvAttentionForm.SparseGrouped ? new[] { 0 } : [0, CheckWindow])
            {
                string name = Name(form, p, c, window);
                if ((stored?.Candidate(name) ?? fresh.Find(x => x.Name == name)) is not { } result)
                {
                    try
                    {
                        result = Run(device, form, p, c, window, name);
                    }
                    catch (Exception e) when (e is not (DeviceRemovedException or OutOfMemoryException or OperationCanceledException) && !IsLast(form))
                    {
                        device.DiscardPendingWork();
                        return $"{name}: {e.Message}"; // not kept: the next load tries it again
                    }
                    fresh.Add(result);
                }
                if (result.Status == CandidateStatus.Rejected)
                {
                    return result.Reason ?? name;
                }
            }
            return null;
        }
    }

    /// <summary>The variant of a kernel: what its compile depends on besides the row format.</summary>
    private static string Name(KvAttentionForm form, KernelPaths p, ModelConfig c, int window)
    {
        int g = c.HeadCount / c.HeadCountKv;
        string wave = p.AttentionWave is { } pin ? $"{pin} lanes" : p.WaveReduction.ToString();
        string variant = form switch
        {
            KvAttentionForm.Tiled => $"{AttnTileConfig.For(c.HeadDim, g, p.AttnTileShape)}, {wave}",
            KvAttentionForm.Grouped or KvAttentionForm.SparseGrouped => $"{p.WaveReduction}, {wave}",
            _ => "unpinned",
        };
        return $"{form} {c.HeadDim}x{g}{(window > 0 ? " window" : "")}: {variant}";
    }

    private static bool IsLast(KvAttentionForm form) => form is KvAttentionForm.PerHead or KvAttentionForm.SparsePerHead;

    private const int CheckWindow = 64;

    /// <summary>A batch longer than a query tile after 100 keys, over two KV heads (their number is a constant of the
    /// kernels, not a define): every tile size sees full and cut tiles of queries and keys. Every other query has
    /// scores of some tens, the rest of about one.</summary>
    private static CandidateRecord Run(GpuDevice device, KvAttentionForm form, KernelPaths p, ModelConfig c, int window, string name)
    {
        int g = c.HeadCount / c.HeadCountKv, kv = Math.Min(2, c.HeadCountKv);
        int n = form == KvAttentionForm.Tiled ? Math.Max(37, AttnTileConfig.For(c.HeadDim, g, p.AttnTileShape).TQ + 5) : 37;
        var kernels = new GpuKernels(device, p with
        {
            TiledAttention = form switch
            {
                KvAttentionForm.Tiled => TiledAttentionMode.On,
                KvAttentionForm.PerHead => TiledAttentionMode.PerHead,
                _ => TiledAttentionMode.Off,
            },
        }) { SparseGroupAttention = form == KvAttentionForm.SparseGrouped };
        using var attention = new AttentionCase(device, n, 100, kv * g, kv, c.HeadDim, new Random(83), slotsPerHead: 8,
            amplitude: 16f, rows: p.Kv) { Window = window, Sparse = form >= KvAttentionForm.SparseGrouped };
        CheckResult r = attention.Check(kernels, attention.Expected(), IsLast(form) ? LastTolerance : Tolerance, name);
        return new CandidateRecord
        {
            Name = name, Status = r.Passed ? CandidateStatus.Checked : CandidateStatus.Rejected, Reason = r.Reason,
            Error = double.IsFinite(r.Error) ? r.Error : null, MeasuredUtc = DateTime.UtcNow,
        };
    }

    /// <summary>Adds the results to the adapter's file, unless another process or a calibration holds it: the next load
    /// then checks again.</summary>
    private static void Store(string key, string? directory, string id, string stamp, List<CandidateRecord> fresh)
    {
        using IDisposable? held = KernelStore.Lock(key, directory);
        if (held is null)
        {
            return;
        }
        KernelFile file = KernelStore.Read(key, directory) ?? new KernelFile { Key = key };
        if (file.Selector(id) is not { } rec || rec.Stamp != stamp)
        {
            file.Selectors[id] = rec = new SelectorRecord { Stamp = stamp, State = SelectorState.Checked };
        }
        rec.Candidates.RemoveAll(c => fresh.Exists(f => f.Name == c.Name));
        rec.Candidates.AddRange(fresh);
        rec.MeasuredUtc = DateTime.UtcNow;
        KernelStore.Save(file, directory);
    }
}
