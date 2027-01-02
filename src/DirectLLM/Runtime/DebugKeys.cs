using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>The debug keys: one table (name, values, default, effect) that fills <see cref="DebugOptions"/> from
/// <c>key=value</c> assignments. <c>dllm --debug key=value</c> (repeatable) and <c>DLLM_DEBUG=key=value,key=value</c>
/// go through it (the flag wins), <c>dllm dev keys</c> prints it, and docs/reference.md copies it. A key forces a
/// mechanism the planner or a measured default otherwise chooses; users state goals with the load options instead.
/// A boolean key given without a value means on.</summary>
internal static class DebugKeys
{
    /// <summary>One key: its values as text, its default, what it does, and how it sets <see cref="DebugOptions"/>.</summary>
    public sealed record Key(string Name, string Values, string Default, string Effect)
    {
        internal Func<DebugOptions, string, DebugOptions> Apply { get; init; } = (t, _) => t;

        /// <summary>Whether the key may be given without a value (it then means on).</summary>
        internal bool IsFlag { get; init; }

        /// <summary>Whether the value keeps its case (a path); other values are lowercased.</summary>
        internal bool KeepCase { get; init; }
    }

    /// <summary>The governor's default thresholds, which the memory keys' help text quotes (declared before
    /// <see cref="All"/>, which reads it).</summary>
    private static readonly MemoryPolicy Policy = new();

    /// <summary>Every key, in the order the documentation lists them.</summary>
    public static IReadOnlyList<Key> All { get; } =
    [
        new("gpu-layers", "auto / N", "auto", "layers on the GPU, from the first (0: CPU only); auto = as many as fit")
            { Apply = (t, v) => t with { GpuLayers = Auto(v) ? null : Int(v, 0) } },
        new("hog-vram", "size", "0", "occupy this much VRAM before planning and loading, to simulate a smaller card (it really holds the memory, so Windows demotes as on that card; --vram-limit only plans)")
            { Apply = (t, v) => t with { VramHog = Size(v) } },
        new("experts", "auto / resident / cache / cpu", "auto", "where the MoE experts of GPU layers live")
            { Apply = (t, v) => t with { ExpertMode = Choice<ExpertMode?>(v, ("auto", null), ("resident", ExpertMode.Resident), ("cache", ExpertMode.Cache), ("cpu", ExpertMode.Cpu)) } },
        new("expert-slots", "N", "0", "cap on VRAM expert cache slots (0 = as many as fit)")
            { Apply = (t, v) => t with { MaxExpertSlots = Int(v, 0) } },
        new("decode-miss", "cpu / upload", "cpu", "expert cache misses in decode: compute on the CPU or upload")
            { Apply = (t, v) => t with { DecodeMissPolicy = Miss(v) } },
        new("verify-miss", "cpu / upload", "cpu", "expert cache misses of a speculative verify batch (2-4 decode rows) with decode-miss=cpu: compute on the CPU as a plain step does, or upload")
            { Apply = (t, v) => t with { VerifyMissPolicy = Miss(v) } },
        new("decode-bound", "off / hit / hit-nowait / nosync", "off", "a measurement of Cache-mode decode (the output is wrong): hit takes every routed expert as cached (read from cache slots, no CPU experts) but still reads each MoE layer's routing back and waits for it; hit-nowait submits the readback and the experts apart as hit does but does not wait; nosync also skips the readback")
            { Apply = (t, v) => t with { DecodeBound = Choice(v, ("off", Gpu.DecodeBound.Off), ("hit", Gpu.DecodeBound.Hit), ("hit-nowait", Gpu.DecodeBound.HitNoWait), ("nosync", Gpu.DecodeBound.NoSync)) } },
        new("decode-uploads", "N", "1", "background uploads a Cache-mode decode layer with CPU misses starts per row (the highest routing weights first; 0: none, the cache only changes in prefill)")
            { Apply = (t, v) => t with { DecodeUploads = Int(v, 0) } },
        new("decode-admit", "on / off / halflife[:prompt weight]", "on", $"admission of a Cache-mode decode's background uploads: a miss is uploaded only when its use count, decayed with a half-life of this many decode tokens (prompt tokens count at the prompt weight), exceeds the count of the expert it would evict; on = {ExpertAdmission.DefaultHalfLife.ToString(CultureInfo.InvariantCulture)}:{ExpertAdmission.DefaultPromptWeight.ToString(CultureInfo.InvariantCulture)}; off: every background upload the budget allows starts")
            { Apply = (t, v) => Admit(t, v) },
        new("decode-uploads-stop", "N", "0", "no background upload starts after the first N decode steps after a prompt (0: no stop), to measure what the uploads cost decode against the same steps with them")
            { Apply = (t, v) => t with { DecodeUploadsStop = Int(v, 0) } },
        new("decode-readback", "auto / copies / direct", "auto", "how a Cache-mode decode layer's routing reaches the CPU: copies into a readback buffer, or written by the slot map's shader into system memory (direct; a load whose driver refuses the buffer or whose check fails says so and copies, and so does a session one of whose readbacks does not arrive); auto: the calibration's choice; short for kernel=decode-readback:...")
            { Apply = (t, v) => ForceOrClear(t, Selection.DecodeReadbackSelector.SelectorId, Auto(v) ? null : v) },
        new("route-trace", "off / path", "off", "write every MoE layer's routing (ids, decode weights, phase, the expert cache's hit / CPU / upload decisions and its uploads) to this file, for dllm dev expert-sim (format: RouteTrace in src/DirectLLM/Model/RouteTrace.cs); resident-expert decode, whose routing never leaves the GPU, and decode-bound runs are not recorded")
            { Apply = (t, v) => t with { RouteTrace = v == "off" ? null : v }, KeepCase = true },
        new("qsa-trace", "off / path", "off", "append how decode reuses the pools Qwen4's sparse attention selects (GPU layers) to this CSV file when the model is released; use it with --speculative off")
            { Apply = (t, v) => t with { Attention = t.Attention with { QsaTrace = v == "off" ? null : v } }, KeepCase = true },
        new("prefill-miss", "cpu / upload", "upload", "expert cache misses in prefill")
            { Apply = (t, v) => t with { PrefillMissPolicy = Miss(v) } },
        new("mtp-device", "auto / cpu", "auto", "the MTP draft head: on the GPU when the plan has room next to a trunk all on the GPU, else none there with --speculative auto (auto), or on the CPU")
            { Apply = (t, v) => t with { GpuMtp = Choice(v, ("auto", true), ("cpu", false)) } },
        new("spec-probe", "N", SpeculationController.DefaultProbeInterval.ToString(CultureInfo.InvariantCulture), "--speculative auto: plain decode steps between two speculative probes while plain decoding measures faster, doubled after each probe that loses up to 4 times as many and reset at each reply (while speculation does, a plain probe every 8 times as many steps); 0 = speculate on every step")
            { Apply = (t, v) => t with { SpeculativeProbe = Int(v, 0) } },
        new("expert-source", "auto / mmap / arena", "auto", "host copy of the experts: the mmap (page cache) or a RAM arena over unbuffered SSD reads; auto uses the arena when the experts do not fit comfortably in free RAM")
            { Apply = (t, v) => t with { ExpertSource = Choice(v, ("auto", ExpertSource.Auto), ("mmap", ExpertSource.Mmap), ("arena", ExpertSource.Arena)) } },
        new("expert-arena", "size", "auto", "size of the RAM expert arena (selects the arena; simulates a machine with less RAM)")
            { Apply = (t, v) => t with { ExpertArena = Auto(v) ? 0 : Size(v) } },
        new("expert-lru", "auto / layer / global", "auto", "per-layer or global LRU partitions of the VRAM expert cache")
            { Apply = (t, v) => t with { ExpertPerLayer = Choice<bool?>(v, ("auto", null), ("layer", true), ("global", false)) } },
        new("ssd-prefetch", "auto / on / off", "auto", "read the next layer's predicted experts from the SSD into the arena ahead of decode; auto: on SSDs calibrated at 2 GB/s or more")
            { Apply = (t, v) => t with { Prefetch = Choice(v, ("auto", PrefetchMode.Auto), ("on", PrefetchMode.On), ("off", PrefetchMode.Off)) } },
        new("cpu-warm", "on / off", "on", "CPU decode: idle threads warm the CPU caches with the next step's weights and predicted experts")
            { Apply = (t, v) => t with { Cpu = t.Cpu with { IdlePrefetch = Bool(v) } }, IsFlag = true },
        new("cpu-pin", "on / off", "on", "CPU-only models: bind the CPU workers to physical cores (worker i to core i, the caller to core 0 for a forward pass) when there are no more threads than performance cores; off: the scheduler places them")
            { Apply = (t, v) => t with { Cpu = t.Cpu with { PinCores = Bool(v) } }, IsFlag = true },
        new("dml-attention-min-keys", "auto / N", "auto", $"smallest key count (pos0 + n) of a prefill batch that uses DirectML attention where the attn-prefill kernel path chose it (kernel=attn-prefill:dml forces it); auto: {PerAdapter(AdapterDefaults.Fallback.DmlAttentionMinKeys)}")
            { Apply = (t, v) => t with { DmlAttentionMinKeys = Auto(v) ? null : Int(v, 1) } },
        new("attn-tile", "auto / on / off / per-head", "auto", $"the tiled attention kernel (attn_tile.hlsl: one thread group per KV head, key chunk and tile of query tokens, so the tile's query rows share each K/V tile) for head dim 64, 128 or 256 and 1 to 16 query heads per KV head; auto for batches of at least {PrefillAttention.TiledMinRows} tokens over {PrefillAttention.TiledMinKeys} keys where the grouped kernel covers the shape, of {PrefillAttention.TiledMinRowsPerHeadShapes} tokens elsewhere, and either is enough for {PrefillAttention.TiledWideGroup} query heads per KV head; on for every batch, decode included; off: the grouped kernel (attn_group.hlsl) where it covers the shape, else the per-head one (attn.hlsl); per-head: attn.hlsl always (QSA's sparse layers keep the grouped one)")
            { Apply = (t, v) => t with { TiledAttention = Choice(v, ("auto", TiledAttentionMode.Auto), ("on", TiledAttentionMode.On), ("off", TiledAttentionMode.Off), ("per-head", TiledAttentionMode.PerHead)) } },
        new("prefill-stream", "auto / on / off", "auto", "prefill of a partial offload's CPU layers on the GPU, streaming their weights; auto when the cost model says it pays")
            { Apply = (t, v) => t with { PrefillStream = Choice(v, ("auto", PrefillStreamMode.Auto), ("on", PrefillStreamMode.On), ("off", PrefillStreamMode.Off)) } },
        new("prefill-stream-min-tokens", "N", "0", "stream exactly the prefill batches of at least N tokens instead of the cost decision (0 = the cost decision)")
            { Apply = (t, v) => t with { PrefillStreamMinTokens = Int(v, 0) } },
        new("prefill-batch", "auto / N", "auto", "tokens per prefill batch; auto: the GPU plan picks the largest of 512, 256 and 128 that costs no GPU layer and at most 2% of the decode estimate (with experts uploaded per batch: of 128 to 4096, the one with the shortest estimated 20K-token turn that costs at most 3%), the CPU uses 256")
            { Apply = (t, v) => t with { PrefillBatch = Auto(v) ? null : Int(v, 1) } },
        new("super-batch", "off / auto / N", "auto", $"prefill of long prompts layer by layer over up to N tokens in prefill batches (a MoE layer keeps the experts of the earlier batches in its cache for the later ones, so each expert is uploaded about once per N tokens; kernels and scratch stay at one batch); only when every layer is on the GPU; auto: {DebugOptions.AutoSuperBatchTokens} for a MoE model with a VRAM expert cache whose VRAM the sub-batches' hidden states take (at most {(int)(PlacementSolver.AutoSuperBatchCacheShare * 100)}% of it), else off")
            { Apply = (t, v) => t with { SuperBatchTokens = Auto(v) ? null : v == "off" ? 0 : Int(v, 1) } },
        new("route-ahead", "on / off", "on", "in a super-batch, a layer's first MoE block records the layer's other token mixers right after submitting its routing, so the GPU runs them while the CPU resolves and uploads the experts")
            { Apply = (t, v) => t with { RouteAhead = Bool(v) } },
        new("prefill-pass-experts", "N", GpuMoeOptions.DefaultPrefillPassExperts.ToString(CultureInfo.InvariantCulture), "a prefill layer that uploads experts records and submits its expert GEMMs after the cached ones and after every N uploaded ones, so the GPU computes while the CPU copies the next: fewer per pass start it earlier, more per pass mean fewer submissions and dispatches; 0 = one pass after the last upload")
            { Apply = (t, v) => t with { PrefillPassExperts = Int(v, 0) } },
        new("upload-threads", "auto / first touch[:mapped]", "auto", $"CPU threads (at most --threads) that copy a prefill layer's uploaded experts into staging: the first number when a tenth of their pages or more are not mapped yet (page faults, which more threads hide), the second when they are (bound by DRAM, where more threads are slower; without it the first); auto: {UploadThreads.Auto.FirstTouch}:{UploadThreads.Auto.Mapped}")
            { Apply = (t, v) => t with { UploadThreads = Auto(v) ? null : Threads(v) } },
        new("copy-queue", "auto / on / off", "auto", "a prefill layer's expert uploads run on a D3D12 copy queue, concurrently with the compute queue's kernels, instead of in line with them; auto: the adapter's row in AdapterDefaults (src/DirectLLM/Gpu/AdapterDefaults.cs), else on for a discrete GPU and off for an integrated or software one")
            { Apply = (t, v) => t with { ExpertCopyQueue = Auto(v) ? null : Bool(v) } },
        new("decode-copies", "queue / inline", "queue", "with the copy queue on: the GPU copies of a Cache-mode decode's background uploads run on it, detached from the decode kernels (queue), or in line with them on the compute queue (inline)")
            { Apply = (t, v) => t with { DecodeCopyQueue = Choice(v, ("queue", true), ("inline", false)) } },
        new("gpu-frames", "auto / N", "auto", $"GPU command allocators in flight (at least 2); auto: {GpuDevice.DefaultFramesInFlight}")
            { Apply = (t, v) => t with { GpuFrames = Auto(v) ? null : Int(v, 2) } },
        new("gpu-frame-spin-us", "auto / N", "auto", $"microseconds to spin on a frame fence before blocking; auto: {PerAdapter(AdapterDefaults.Fallback.FrameSpinMicroseconds)}")
            { Apply = (t, v) => t with { GpuFrameSpinMicroseconds = Auto(v) ? null : Int(v, 0) } },
        new("gpu-layers-per-submit", "auto / N", "auto", $"layers recorded per GPU submission for batches under 16 tokens; auto: {PerAdapter(AdapterDefaults.Fallback.LayersPerSubmit)}, on GPUs calibrated under {SubmissionLimits.ReferenceVramBandwidth / 1e9:0} GB/s fewer, so one submission reads for at most {SubmissionLimits.DecodeSeconds * 1e3:0} ms")
            { Apply = (t, v) => t with { GpuLayersPerSubmit = Auto(v) ? null : Int(v, 1) } },
        new("gpu-attention-budget", "auto / N", "auto", $"query-key pairs (summed over heads) per attention submission of a prefill batch; auto: {Gpu.GpuKernels.DefaultAttentionWorkBudget} (about 20 ms on the RX 6800), scaled down by the calibrated GEMM rate on GPUs slower than {SubmissionLimits.ReferenceGemmFlops / 1e12:0} TFLOP/s")
            { Apply = (t, v) => t with { GpuAttentionBudget = Auto(v) ? null : Int(v, 1024) } },
        new("gpu-compute-units", "auto / N", "auto", $"compute units (AMD CUs, NVIDIA SMs, Intel Xe cores) the GEMM tile choice assumes; auto: {PerAdapter(AdapterDefaults.Fallback.ComputeUnits)}")
            { Apply = (t, v) => t with { GpuComputeUnits = Auto(v) ? null : Int(v, 1) } },
        new("kernel", "selector:candidate / default", "measured", $"force a kernel path (repeatable, one per selector; a candidate the device cannot run is an error naming the feature; a selector pattern ending in * forces every selector it matches, e.g. gemm-*:fp32 for the fp32 dequant GEMMs of every int8 weight class), or default: the built-in choices, without measurements or adapter rows, for every selector not forced. Otherwise each selector takes the calibration's measured choice, then the adapter's AdapterDefaults row, then the hardware class's prior. Selectors: {Selection.KernelSelectors.Listing()}")
            { Apply = (t, v) => v == "default" ? t with { KernelDefaults = true } : t with { Kernels = [.. t.Kernels, .. Selection.KernelSelectors.Parse(v)] } },
        new("calibration", "auto / off / quick / full", "auto", "first-use calibration before a load of dllm run, serve and plan and the app: auto measures the cost model, checks the safe and prior kernel candidates against CPU references and times the others within calibration-budget (what does not fit continues at the next load); quick stops after the checks; full times every selector without a budget; off measures nothing (cached results are still used)")
            { Apply = (t, v) => t with { Calibration = Choice(v, ("auto", CalibrationMode.Auto), ("off", CalibrationMode.Off), ("quick", CalibrationMode.Quick), ("full", CalibrationMode.Full)) } },
        new("calibration-budget", "seconds", Selection.KernelCalibration.DefaultBudgetSeconds.ToString(CultureInfo.InvariantCulture), "wall clock the calibration's timed kernel comparisons may take per load (0: none, the priors stay until a load with budget or dllm calibrate)")
            { Apply = (t, v) => t with { CalibrationBudget = Seconds(v) } },
        new("dml-gemm-outputs", "on / off", "on", "where the dml-gemm or dml-gemm-q4 kernel path chose DirectML: also the output projections (attn_output, ffn_down, ssm_out), whose large activations may overflow DirectML's fp16 GEMM on some models; off keeps them on the own GEMM (and their Q4_0 weights widened to Q8_0)")
            { Apply = (t, v) => t with { DmlGemmOutputs = Bool(v) }, IsFlag = true },
        new("profile", "off / cpu / queue / all", "off", "dllm run and dev ctxbench: section timing after the reply (ctxbench: per fill point); all adds per-kernel GPU regions (their barriers serialize the GPU); queue adds how long the GPU's compute queue was busy and idle, and which submission or copy it waited for, without serializing the GPU")
            { Apply = (t, v) => t with { Profile = Flag(v) is { } on ? (on ? ProfileMode.All : ProfileMode.Off) : Choice(v, ("cpu", ProfileMode.Cpu), ("queue", ProfileMode.Queue), ("all", ProfileMode.All)) }, IsFlag = true },
        new("trace", "on / off", "off", "dllm run: print the hidden-state checksums of every block")
            { Apply = (t, v) => t with { Trace = Bool(v) }, IsFlag = true },
        new("kv-sim", "off / k / v / kv / k-rot / v-rot / kv-rot / k-rot-b32 / v-rot-b32 / kv-rot-b32", "off", "simulate an int8 KV cache on the GPU: the K and/or V rows a step writes are replaced by what int8 with one fp16 scale per row and KV head gives back, -rot after a Walsh-Hadamard rotation (K over the head, V over blocks of 64), -b32 with a scale per 32 values; to measure its quality against fp16 (dllm dev kvq)")
            { Apply = (t, v) => t with { KvSimulation = Choice(v, ("off", KvSimulation.None), ("k", KvSimulation.K), ("v", KvSimulation.V), ("kv", KvSimulation.K | KvSimulation.V), ("k-rot", KvSimulation.K | KvSimulation.Rotate), ("v-rot", KvSimulation.V | KvSimulation.Rotate), ("kv-rot", KvSimulation.K | KvSimulation.V | KvSimulation.Rotate), ("k-rot-b32", KvSimulation.K | KvSimulation.Rotate | KvSimulation.Block32), ("v-rot-b32", KvSimulation.V | KvSimulation.Rotate | KvSimulation.Block32), ("kv-rot-b32", KvSimulation.K | KvSimulation.V | KvSimulation.Rotate | KvSimulation.Block32)) } },
        new("show-top", "N", "0", "dllm run -p: print the top N candidates after the prompt")
            { Apply = (t, v) => t with { ShowTop = Int(v, 0) } },
        new("memory-governor", "on / off", "on", "the memory governor's actions at step boundaries (drops expert-cache pages found in system memory and grows them back once VRAM is free; shrinks and grows the RAM expert arena with free RAM); reporting stays on")
            { Apply = (t, v) => t with { MemoryGovernor = Bool(v) }, IsFlag = true },
        new("memory-rebuild", "on / off", "off", $"when the expert cache cannot absorb VRAM pressure (dense weights or KV in system memory for {Policy.RebuildSamples} samples), rebuild the model with fewer GPU layers at the next turn, moving every session's KV and recurrent state; rebuild with more once VRAM has been free for {(int)Policy.RebuildQuiet.TotalMinutes} minutes ({Gib(Policy.RebuildMargin)} GiB dead band)")
            { Apply = (t, v) => t with { MemoryRebuild = Bool(v) }, IsFlag = true },
        new("prefix-cache", "on / off", "on", "the prefix cache: a conversation a request would replace in the KV cache is parked in RAM and restored when a request continues it (its budget: --prefix-cache); off parks nothing whatever the budget (prefix-hold is separate)")
            { Apply = (t, v) => t with { PrefixCache = Bool(v) }, IsFlag = true },
        new("prefix-anchors", "on / off", "on", "the prefix cache's anchors: copies of a hybrid model's recurrent states at the end of the system block, every 4096 tokens and where a divergence was seen, so another conversation on the same prefix resumes there instead of at 0")
            { Apply = (t, v) => t with { PrefixAnchors = Bool(v) }, IsFlag = true },
        new("prefix-hold", "on / off", "on", "hold a long conversation in VRAM while a short request runs beside it in a temporary KV; off parks it in RAM whatever its size. Off by default in the measurement commands (dev ctxbench, parity, kvq, prefix-swap)")
            { Apply = (t, v) => t with { PrefixHold = Bool(v) }, IsFlag = true },
        new("prefix-disk", "on / off", "on", "the prefix cache's disk tier: long prefixes kept on disk across restarts (its budget: --prefix-cache-disk, its folder: --prefix-cache-dir); off reads and writes nothing whatever the budget")
            { Apply = (t, v) => t with { PrefixDisk = Bool(v) }, IsFlag = true },
        new("prefix-disk-write", "T1+T2+T3+T4+T5+T6", "all", "the disk tier's write triggers, joined by +: T1 a system prompt, T2 a prefix seen twice, T3 a parked conversation that a request returned to, T4 one evicted from RAM, T5 the conversations at unload, T6 one a request replaces that fits neither VRAM nor the RAM budget")
            { Apply = (t, v) => t with { PrefixDiskWrite = PrefixCache.DiskTriggersParser.Parse(v) } },
        new("prefix-disk-cap", "auto / size", "auto", "the most the disk tier writes in a day (UTC), for tests and development: wins over --prefix-cache-disk-writes and holds for system prompts too (0 writes nothing); auto leaves it to the option")
            { Apply = (t, v) => t with { PrefixDiskCap = Auto(v) ? null : Size(v) } },
        new("ram-reserve", "size", $"{Gib(Policy.RamReserve)}G", $"RAM the memory governor leaves to other programs: the RAM expert arena gives slots back while less is available (for two samples, or that little commit headroom) and grows again with {Gib(Policy.RamGrowMargin)} GiB more free")
            { Apply = (t, v) => t with { RamReserve = Size(v) } },
        new("vram-budget-share", "auto / share", "auto", "the share of the free DXGI budget the plan may fill, from 0.5 to 1 (auto = 0.95 where the physically free VRAM and demoted memory can be read, else 0.92); the other bounds stay. A smaller share leaves more to programs that start after the load. A load above 0.92 whose weights Windows puts in system memory is planned once more with 0.92")
            { Apply = (t, v) => t with { VramBudgetShare = Auto(v) ? null : Share(v) } },
        new("kmt", "on / off", "on", "read D3DKMTQueryStatistics (undocumented; used only after its layout check passes)")
            { Apply = (t, v) => t with { Kmt = Bool(v) }, IsFlag = true },
    ];

    /// <summary><paramref name="debug"/> with one <c>key=value</c> assignment applied. Throws
    /// <see cref="ArgumentException"/> for an unknown key or a value the key does not take.</summary>
    public static DebugOptions Apply(DebugOptions debug, string assignment)
    {
        int eq = assignment.IndexOf('=');
        string name = (eq < 0 ? assignment : assignment[..eq]).Trim().ToLowerInvariant();
        string? value = eq < 0 ? null : assignment[(eq + 1)..].Trim();
        Key key = All.FirstOrDefault(k => k.Name == name)
                  ?? throw new ArgumentException($"unknown debug key '{name}' (dllm dev keys lists them)");
        if (value is null or "")
        {
            if (!key.IsFlag)
            {
                throw new ArgumentException($"debug key {key.Name} needs a value: {key.Name}={key.Values.Replace(" / ", "|")}");
            }
            value = "on";
        }
        try
        {
            return key.Apply(debug, key.KeepCase && !value.Equals("off", StringComparison.OrdinalIgnoreCase)
                ? value
                : value.ToLowerInvariant());
        }
        catch (FormatException e)
        {
            throw new ArgumentException($"debug key {key.Name}: {e.Message}; expected {key.Values}");
        }
    }

    /// <summary><paramref name="debug"/> (default: a new one) with every assignment applied in order (a later one
    /// wins).</summary>
    public static DebugOptions Apply(IEnumerable<string> assignments, DebugOptions? debug = null)
    {
        DebugOptions t = debug ?? new DebugOptions();
        foreach (string a in assignments)
        {
            t = Apply(t, a);
        }
        return t;
    }

    /// <summary>The assignments of a <c>DLLM_DEBUG</c> value: comma-separated <c>key=value</c> pairs.</summary>
    public static IEnumerable<string> Split(string? list) =>
        (list ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    private static ulong Gib(ulong bytes) => bytes >> 30;

    private static bool Auto(string v) => v == "auto";

    /// <summary>The help text of a key whose auto value comes from <see cref="AdapterDefaults"/>.</summary>
    private static string PerAdapter(long fallback) => string.Create(CultureInfo.InvariantCulture,
        $"the adapter's row in AdapterDefaults (src/DirectLLM/Gpu/AdapterDefaults.cs), else {fallback}");

    private static bool? Flag(string v) => v switch
    {
        "on" or "true" or "1" or "yes" => true,
        "off" or "false" or "0" or "no" => false,
        _ => null,
    };

    private static bool Bool(string v) => Flag(v) ?? throw new FormatException($"'{v}' is not on or off");

    private static int Int(string v, int min) =>
        int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) && n >= min
            ? n
            : throw new FormatException($"'{v}' is not a whole number of at least {min}");

    private static UploadThreads Threads(string v)
    {
        string[] p = v.Split(':');
        return p.Length <= 2
            ? new UploadThreads(Int(p[0], 1), Int(p[^1], 1))
            : throw new FormatException($"'{v}' is not a number of threads or two of them (first touch:mapped)");
    }

    private static double Seconds(string v) =>
        double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out double s) && s >= 0 && double.IsFinite(s)
            ? s
            : throw new FormatException($"'{v}' is not a number of seconds (0 or more)");

    private static double Share(string v) =>
        double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out double s) && s is >= 0.5 and <= 1
            ? s
            : throw new FormatException($"'{v}' is not a share from 0.5 to 1");

    private static long Size(string v)
    {
        try
        {
            return ByteSize.Parse(v);
        }
        catch (ArgumentException e)
        {
            throw new FormatException(e.Message);
        }
    }

    private static DebugOptions Admit(DebugOptions t, string v)
    {
        if (Flag(v) is { } on)
        {
            return t with
            {
                DecodeAdmitHalfLife = on ? ExpertAdmission.DefaultHalfLife : 0,
                DecodeAdmitPromptWeight = ExpertAdmission.DefaultPromptWeight,
            };
        }
        string[] p = v.Split(':');
        if (p.Length > 2 || !double.TryParse(p[0], NumberStyles.Float, CultureInfo.InvariantCulture, out double h) ||
            !(h > 0) || !double.IsFinite(h))
        {
            throw new FormatException($"'{v}' is not on, off or a half-life in decode tokens (more than 0)[:prompt weight]");
        }
        double w = ExpertAdmission.DefaultPromptWeight;
        if (p.Length > 1 && (!double.TryParse(p[1], NumberStyles.Float, CultureInfo.InvariantCulture, out w) || w < 0 ||
                             !double.IsFinite(w)))
        {
            throw new FormatException($"'{p[1]}' is not a prompt weight (0 or more)");
        }
        return t with { DecodeAdmitHalfLife = h, DecodeAdmitPromptWeight = w };
    }

    /// <summary><paramref name="selector"/> forced to <paramref name="candidate"/>, or left to its measured choice (null).
    /// A candidate it does not have is a <see cref="FormatException"/>, which <see cref="Apply"/> reports as an
    /// <see cref="ArgumentException"/> with the key.</summary>
    private static DebugOptions ForceOrClear(DebugOptions t, string selector, string? candidate) => t with
    {
        Kernels = [.. t.Kernels.Where(k => k.Selector != selector),
            .. candidate is null ? [] : Selection.KernelSelectors.Parse($"{selector}:{candidate}")],
    };

    private static ExpertMissPolicy Miss(string v) => Choice(v, ("cpu", ExpertMissPolicy.Cpu), ("upload", ExpertMissPolicy.Upload));

    private static T Choice<T>(string v, params (string Name, T Value)[] choices)
    {
        foreach ((string name, T value) in choices)
        {
            if (name == v)
            {
                return value;
            }
        }
        throw new FormatException($"'{v}' is not one of {string.Join(", ", choices.Select(c => c.Name))}");
    }
}
