using System.Diagnostics;
using System.Globalization;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Runtime.Selection;

/// <summary>A kernel over quantized KV rows as a load runs it.</summary>
internal enum KvAttentionForm
{
    /// <summary>kv_pack.hlsl, which stores the rows, K's and V's.</summary>
    Pack,

    Tiled,
    Grouped,
    PerHead,

    /// <summary>The grouped kernel over the selected keys of Qwen4's QSA layers.</summary>
    SparseGrouped,

    SparsePerHead,
}

/// <summary>The attention kernels of a load with quantized KV rows, and the kernel that stores them. The selectors check theirs over fp16 rows, and a
/// driver may compile one variant wrongly and its neighbours right, so such a load runs only variants that gave the
/// right result on this adapter and driver over its own row format, head dim, GQA group, wave size and window: a tile
/// shape that does not is passed over for the next, then for the grouped kernel, then for the per-head one. Results
/// are kept in the adapter's <see cref="KernelFile"/>, under the row format; fp16 loads neither run nor read
/// them.</summary>
internal static class KvRowCheck
{
    private const string Version = "kv rows 1";

    private static readonly string[] ShaderFiles = ["attn_tile.hlsl", "attn_group.hlsl", "attn.hlsl", "attn_combine.hlsl", "fwht.hlsl", "kv_pack.hlsl"];

    /// <summary>Largest relative L2 error of all outputs together. The kernels measure up to 2e-6 (RX 6800 and WARP), and one
    /// wrong row of some hundred shows from an error of 2e-4 of its own.</summary>
    public const double Tolerance = 1e-5;

    /// <summary>That of the per-head kernels, after which nothing is left to run.</summary>
    public const double LastTolerance = 1e-4;

    /// <summary>That of the stored rows against the CPU's. A value at a tie may take the next step (3e-4 for one of the
    /// check's), and HLSL's division, which is not correctly rounded, the next fp16 scale (1e-4 a head).</summary>
    public const double PackTolerance = 1e-3;

    public static string SelectorId(KvFormats kv) => $"kv-rows/{kv.Id}";

    /// <summary><paramref name="paths"/> (<see cref="KernelPaths.WithKv"/> applied) with the attention kernels that passed,
    /// and whether the sparse attention may run grouped. <paramref name="wrong"/> says why a form gives a wrong result under
    /// the paths, or null. Throws when a per-head kernel the model needs is wrong, or the one that stores the
    /// rows.</summary>
    public static (KernelPaths Paths, bool SparseGrouped) Choose(KernelPaths paths, DeviceCaps caps, ModelConfig c,
        Func<KvAttentionForm, KernelPaths, string?> wrong, Action<string>? log)
    {
        int heads = c.HeadCount, kv = c.HeadCountKv, hd = c.HeadDim;
        TiledAttentionMode planned = paths.TiledAttention;
        bool Passes(KvAttentionForm form, KernelPaths p, string next)
        {
            if (wrong(form, p) is not { } why)
            {
                return true;
            }
            log?.Invoke($"warning: GPU: an attention kernel over {paths.Kv.Id} KV rows is not used on this adapter and driver ({why}); {next}");
            return false;
        }
        Need(KvAttentionForm.Pack);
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
        if (paths.TiledAttention != planned || !sparseGrouped && GpuKernels.GroupedShape(heads, kv, hd))
        {
            log?.Invoke("warning: plan: it priced the faster attention kernel; an auto context and the VRAM given to the KV cache may be too large for the speeds it aims at");
        }
        return (paths, sparseGrouped);

        void Need(KvAttentionForm form)
        {
            if (wrong(form, paths) is { } why)
            {
                throw new InvalidOperationException($"{paths.Kv.Id} KV rows do not work on this adapter and driver ({why}); load with fp16 rows, or have them checked again after dllm calibrate --reset");
            }
        }
    }

    /// <summary><see cref="Choose(KernelPaths, DeviceCaps, ModelConfig, Func{KvAttentionForm, KernelPaths, string?}, Action{string}?)"/>
    /// by results stored for the adapter, else by running the kernels on <paramref name="device"/>.</summary>
    public static (KernelPaths Paths, bool SparseGrouped) Choose(GpuDevice device, KernelPaths paths, ModelConfig c,
        string? directory, Action<string>? log)
    {
        using var results = new KvCheckResults(KernelStore.KeyFor(device), directory, SelectorId(paths.Kv),
            KernelSelectors.Stamp(Version, ShaderFiles, device.Compiler.ExpandedSource), device, log);
        using var cases = new Cases(device, paths.Kv, c);
        long start = Stopwatch.GetTimestamp();
        (KernelPaths, bool) chosen = Choose(paths, device.Caps, c, (form, p) =>
            Variants(cases, form, p, c).Select(v => results.Check(v.Name, v.Run, IsLast(form))).FirstOrDefault(why => why is not null), log);
        if (results.Ran > 0)
        {
            log?.Invoke(string.Create(CultureInfo.InvariantCulture,
                $"GPU: checked {results.Ran} kernels over {paths.Kv.Id} KV rows in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms"));
        }
        return chosen;
    }

    /// <summary>No other kernel can take the place of the form's.</summary>
    private static bool IsLast(KvAttentionForm form) =>
        form is KvAttentionForm.Pack or KvAttentionForm.PerHead or KvAttentionForm.SparsePerHead;

    /// <summary>The variants of a form the model runs, named by what their compile depends on besides the row
    /// format.</summary>
    private static IEnumerable<(string Name, Func<CheckResult> Run)> Variants(Cases cases, KvAttentionForm form, KernelPaths p, ModelConfig c)
    {
        int hd = c.HeadDim, g = c.HeadCount / c.HeadCountKv;
        if (form == KvAttentionForm.Pack)
        {
            foreach (KvFormat f in new[] { p.Kv.K, p.Kv.V }.Where(f => f.Coding == KvCoding.Q8).DistinctBy(f => f.RotationBlock(hd)))
            {
                string pack = $"{form} {hd}: rotation {f.RotationBlock(hd)}";
                yield return (pack, () => cases.Pack(f, pack));
            }
            yield break;
        }
        string wave = p.AttentionWave is { } pin ? $"{pin} lanes" : p.WaveReduction.ToString();
        string variant = form switch
        {
            KvAttentionForm.Tiled => $"{AttnTileConfig.For(hd, g, p.AttnTileShape)}, {wave}",
            KvAttentionForm.Grouped or KvAttentionForm.SparseGrouped => $"{p.WaveReduction}, {wave}",
            _ => "unpinned",
        };
        foreach (int window in c.SlidingLayers is null || form >= KvAttentionForm.SparseGrouped ? new[] { 0 } : [0, CheckWindow])
        {
            string name = $"{form} {hd}x{g}{(window > 0 ? " window" : "")}: {variant}";
            yield return (name, () => cases.Attention(form, p, window, name));
        }
    }

    private const int CheckWindow = 64;

    /// <summary>The data of the checks, made once: most kernels run the same batch.</summary>
    private sealed class Cases(GpuDevice device, KvFormats kv, ModelConfig c) : IDisposable
    {
        private readonly Dictionary<(int N, int Window, bool Large), (AttentionCase Case, double[] Expected)> _cases = [];

        /// <summary>A batch longer than a query tile after 500 keys, over two KV heads (their number is a constant of the
        /// kernels, not a define): several chunks of keys, and full and cut tiles of queries and keys. Every other query has
        /// scores of some tens, the rest of about one. Dot products of fp16 pairs also get queries of thousands over small
        /// keys, which a driver that forms the products in fp16 takes near its range.</summary>
        public CheckResult Attention(KvAttentionForm form, KernelPaths p, int window, string name)
        {
            AttnTileConfig tile = AttnTileConfig.For(c.HeadDim, c.HeadCount / c.HeadCountKv, p.AttnTileShape);
            int n = form == KvAttentionForm.Tiled ? Math.Max(37, tile.TQ + 5) : 37;
            var kernels = new GpuKernels(device, p with
            {
                TiledAttention = form switch
                {
                    KvAttentionForm.Tiled => TiledAttentionMode.On,
                    KvAttentionForm.PerHead => TiledAttentionMode.PerHead,
                    _ => TiledAttentionMode.Off,
                },
            }) { SparseGroupAttention = form == KvAttentionForm.SparseGrouped };
            CheckResult r = Run(large: false);
            return r.Passed && form == KvAttentionForm.Tiled && tile.Dot2 && window == 0 ? r.And(Run(large: true)) : r;

            CheckResult Run(bool large)
            {
                if (!_cases.TryGetValue((n, window, large), out var x))
                {
                    int heads = Math.Min(2, c.HeadCountKv);
                    var made = new AttentionCase(device, n, large ? 100 : 500, heads * (c.HeadCount / c.HeadCountKv), heads, c.HeadDim,
                        new Random(83), slotsPerHead: 8, amplitude: large ? 1.5e4f : 16f, rows: kv, keyScale: large ? 2e-4f : 1f) { Window = window };
                    _cases[(n, window, large)] = x = (made, made.Expected());
                }
                x.Case.Sparse = form >= KvAttentionForm.SparseGrouped;
                return x.Case.Check(kernels, x.Expected, IsLast(form) ? LastTolerance : Tolerance, large ? $"{name}, large queries," : name);
            }
        }

        /// <summary>Random heads, one with outliers, one of zeros and one with a NaN, stored from slot 3 on, against
        /// <see cref="KvRows.PackScalar"/>'s rows; the slots around them stay as they were.</summary>
        public unsafe CheckResult Pack(KvFormat f, string name)
        {
            const int n = 24, heads = 2, pos0 = 3, slots = pos0 + n + 1;
            const byte untouched = 0x5A;
            int hd = c.HeadDim, headBytes = f.HeadBytes(hd);
            float[] x = CheckData.Floats(n * heads * hd, new Random(84));
            x[hd + 5] = 60;
            x.AsSpan(2 * hd, hd).Clear();
            x[3 * hd + 9] = float.NaN;
            (float[] values, ushort[] half) = CheckData.ToHalf(x);
            var before = new byte[slots * heads * headBytes];
            before.AsSpan().Fill(untouched);
            byte[] want = [.. before];
            fixed (float* px = values)
            fixed (byte* pw = want)
            {
                for (int i = 0; i < n * heads; i++)
                {
                    KvRows.PackScalar(px + i * hd, pw + (pos0 * heads + i) * headBytes, hd, f);
                }
            }
            byte[] got;
            using (GpuBuffer rows = CheckData.Buffer<ushort>(device, half, "check-kv-half"), cache = CheckData.Buffer<byte>(device, before, "check-kv-rows"))
            {
                new GpuKernels(device, KernelPaths.Defaults(device.Caps).WithKv(kv)).PackKvRows(f, rows, cache, n, pos0, heads, hd);
                device.Flush("kv row check");
                got = device.Readback<byte>(cache, before.Length);
            }
            double off = 0, all = 0;
            for (int i = 0; i < slots * heads; i++)
            {
                Span<byte> a = got.AsSpan(i * headBytes, headBytes), b = want.AsSpan(i * headBytes, headBytes);
                int head = i - pos0 * heads;
                if (head < 0 || head >= n * heads || head is 2 or 3)
                {
                    // Nothing, zeros, or a scale that is not finite over zeros, whatever its bits.
                    bool nan = head == 3 && !Half.IsFinite(BitConverter.ToHalf(a)) && a[2..].IndexOfAnyExcept((byte)0) < 0;
                    if (!nan && (head == 3 || !a.SequenceEqual(b)))
                    {
                        return new CheckResult(false, double.NaN, $"wrong result: {name}: the {(head == 2 ? "zeros" : head == 3 ? "NaN" : "rows around")} are not as the CPU has them");
                    }
                    continue;
                }
                if (a[2] != 0 || a[3] != 0)
                {
                    return new CheckResult(false, double.NaN, $"wrong result: {name}: the scale's padding is written");
                }
                float sa = Fp16.ToFloat(BitConverter.ToUInt16(a)), sb = Fp16.ToFloat(BitConverter.ToUInt16(b));
                for (int j = f.ValueOffset(hd); j < headBytes; j++)
                {
                    double y = (double)sb * (sbyte)b[j], d = (double)sa * (sbyte)a[j] - y;
                    off += d * d;
                    all += y * y;
                }
            }
            return CheckResult.Within(Math.Sqrt(off / all), PackTolerance, name);
        }

        public void Dispose()
        {
            foreach ((AttentionCase x, _) in _cases.Values)
            {
                x.Dispose();
            }
        }
    }
}

/// <summary>The results of checks that are no selector's, kept in the adapter's <see cref="KernelFile"/> under
/// <paramref name="id"/>, with the calibration's crash guard (<see cref="KernelFile.Trying"/>). A check whose process
/// ended, or whose device was lost, while it ran does not run again where another kernel can take its place: it stands
/// as refused. Where none can, it runs once more, as a closed app leaves the mark too and another program may cost the
/// device, and is refused after <see cref="KernelCalibration.MaxCrashes"/> in a row.</summary>
internal sealed class KvCheckResults(string key, string? directory, string id, string stamp, GpuDevice? device, Action<string>? log) : IDisposable
{
    /// <summary>A calibration in another process may hold the file; the checks then run unguarded and are not kept, but what
    /// the file refuses stays refused.</summary>
    private static readonly TimeSpan s_wait = TimeSpan.FromSeconds(2);

    private SelectorRecord? _results = KernelStore.Read(key, directory)?.Selector(id) is { } r && r.Stamp == stamp ? r : null;
    private KernelFile? _file;
    private IDisposable? _held;

    /// <summary>Checks run, not read.</summary>
    public int Ran { get; private set; }

    /// <summary>Why <paramref name="name"/> must not run, or null: by its stored result, else by <paramref name="run"/>.
    /// <paramref name="last"/>: no other kernel can take its place.</summary>
    public string? Check(string name, Func<CheckResult> run, bool last)
    {
        if (!Settled(_results?.Candidate(name)) && _file is null)
        {
            Open();
        }
        CandidateRecord r = _results!.Get(name);
        if (Settled(r))
        {
            return r.Status == CandidateStatus.Checked ? null : r.Reason ?? name;
        }
        if (r.Crashes > 0 && !last)
        {
            return $"{name}: an earlier check of it ended the process or lost the device (crash guard; dllm calibrate --reset clears it)";
        }
        Ran++;
        Mark(TryingMarker.ForThisProcess(id, name));
        try
        {
            CheckResult result = run();
            (r.Status, r.Reason) = (result.Passed ? CandidateStatus.Checked : CandidateStatus.Rejected, result.Passed ? null : result.Reason ?? name);
            r.Error = double.IsFinite(result.Error) ? result.Error : null;
            r.Crashes = 0;
            return r.Reason;
        }
        catch (Exception e) when (e is not (OutOfMemoryException or OperationCanceledException))
        {
            if (e is DeviceRemovedException || device?.IsLost == true)
            {
                r.Reason = $"{name}: the device was lost during its check: {e.Message}";
                if (++r.Crashes >= KernelCalibration.MaxCrashes)
                {
                    r.Status = CandidateStatus.Blacklisted;
                }
                throw;
            }
            device?.DiscardPendingWork();
            r.Crashes = 0;
            return $"{name}: {e.Message}"; // no result: the next load tries it again
        }
        finally
        {
            r.MeasuredUtc = DateTime.UtcNow;
            Mark(null);
        }
    }

    private static bool Settled(CandidateRecord? r) =>
        r?.Status is CandidateStatus.Checked or CandidateStatus.Rejected or CandidateStatus.Blacklisted;

    /// <summary>Takes the file for the rest of the checks and counts a crash a dead process left marked. What crashed
    /// stays so when the kernels' sources change.</summary>
    private void Open()
    {
        _held = KernelStore.Lock(key, directory, s_wait);
        _file = (_held is null ? KernelStore.Read(key, directory) : KernelStore.Load(key, directory)) ?? new KernelFile { Key = key };
        if (_file.Selector(id) is not { } rec || rec.Stamp != stamp)
        {
            _file.Selectors[id] = rec = new SelectorRecord
            {
                Stamp = stamp, State = SelectorState.Checked,
                Candidates = [.. (_file.Selector(id)?.Candidates ?? []).Where(c => c.Crashes > 0 || c.Status == CandidateStatus.Blacklisted)],
            };
        }
        _results = rec;
        if (_held is null)
        {
            log?.Invoke("GPU: a calibration holds the adapter's results; the checks of the KV rows are not kept");
            return;
        }
        AppDomain.CurrentDomain.ProcessExit += OnExit;
        Console.CancelKeyPress += OnExit;
    }

    private void Mark(TryingMarker? marker)
    {
        lock (_file!)
        {
            _file.Trying = marker;
        }
        if (_held is not null)
        {
            KernelStore.Save(_file, directory);
        }
    }

    /// <summary>An ordinary end of the process is not a crash.</summary>
    private void OnExit(object? sender, EventArgs e)
    {
        if (_file?.Trying is not null)
        {
            try
            {
                Mark(null);
            }
            catch (InvalidOperationException)
            {
                // A result was added while this thread wrote: the mark stays.
            }
        }
    }

    public void Dispose()
    {
        if (_held is not null)
        {
            AppDomain.CurrentDomain.ProcessExit -= OnExit;
            Console.CancelKeyPress -= OnExit;
            _held.Dispose();
            _held = null;
        }
    }
}
