using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The Gated DeltaNet body on the GPU (see <see cref="CpuDeltaNetBody"/> for the math): the q|k|v|z and
/// beta|alpha projections of the input, the causal conv (gdn_conv.hlsl), the L2 norms and gates (gdn_prep.hlsl), the
/// delta rule over the session's VRAM state (gdn_recurrent.hlsl), the gated RMSNorm (gdn_norm_gate.hlsl) and ssm_out
/// into the output. Qwen3.5 wraps it in <see cref="GpuPreNormAttention"/>, Qwen4 (sigmoid output gate) in
/// <see cref="GpuHyperConnectionAttention"/>.</summary>
internal sealed class GpuDeltaNetBody : IGpuAttentionBody
{
    private readonly GpuBackend _b;
    private readonly LinearAttentionConfig _lc;
    private readonly GpuBufferRange _taps, _params, _ssmNorm;
    private readonly GpuBuffer _qkvz, _conv, _ba, _gb, _core;
    private readonly GpuWeight _wQkv, _wZ, _wBeta, _wAlpha, _wOut;
    private readonly bool _fusedQkvz, _fusedBa, _sigmoidGate;

    /// <summary>q|k|v and z, beta and alpha stacked by rows (<see cref="StacksQkvz"/>, <see cref="StacksBa"/>):
    /// matvec batches run the stack in the fused layout, larger batches the separate parts (_wQkv, _wZ, _wBeta,
    /// _wAlpha are views of it), so a GEMM keeps its tiles and its bits.</summary>
    private readonly GpuWeight? _stackQkvz, _stackBa;
    private readonly long _extraStateFloats;

    public int Layer { get; }

    /// <param name="sigmoidGate">The output gate: sigmoid(z) (Qwen4) instead of silu(z) (Qwen3.5).</param>
    /// <param name="extraStateFloats">VRAM floats the layer's state keeps after the DeltaNet state for a wrapper part
    /// (Qwen4's n-gram conv history, <see cref="GpuDeltaNetStateLayer.Extra"/>).</param>
    public GpuDeltaNetBody(GpuBackend backend, GgufFile f, int layer, bool sigmoidGate = false,
        long extraStateFloats = 0)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        _lc = c.Linear ?? throw new ArgumentException("Not a hybrid model", nameof(backend));
        LinearAttentionConfig lc = _lc;
        CheckShapes(lc);
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, channels = lc.ConvChannels, hv = lc.ValueHeads;
        _sigmoidGate = sigmoidGate;
        _extraStateFloats = extraStateFloats;
        if (f.FindTensor(p + "attn_qkv_gate.weight") is not null)
        {
            _fusedQkvz = true;
            _wQkv = GpuWeight.Upload(backend, f, p + "attn_qkv_gate.weight", nEmbd, channels + lc.ValueDim);
        }
        else if (StacksQkvz(f, nEmbd, p))
        {
            // Separate q|k|v and z of one type (Qwen3.5 GGUFs): stacked into the fused layout, one matmul for both.
            GpuWeight stack = GpuWeight.UploadRows(backend, f, p + "attn_qkv+gate", nEmbd,
                [p + "attn_qkv.weight", p + "attn_gate.weight"], [channels, lc.ValueDim]);
            _stackQkvz = stack;
            _wQkv = stack.RowRange(0, channels);
            _wZ = stack.RowRange(channels, lc.ValueDim);
        }
        else
        {
            _wQkv = GpuWeight.Upload(backend, f, p + "attn_qkv.weight", nEmbd, channels);
            _wZ = GpuWeight.Upload(backend, f, p + "attn_gate.weight", nEmbd, lc.ValueDim);
        }
        if (f.FindTensor(p + "ssm_beta_alpha.weight") is not null)
        {
            _fusedBa = true;
            _wBeta = GpuWeight.Upload(backend, f, p + "ssm_beta_alpha.weight", nEmbd, 2 * hv);
        }
        else if (StacksBa(f, nEmbd, p))
        {
            GpuWeight stack = GpuWeight.UploadRows(backend, f, p + "ssm_beta+alpha", nEmbd,
                [p + "ssm_beta.weight", p + "ssm_alpha.weight"], [hv, hv]);
            _stackBa = stack;
            _wBeta = stack.RowRange(0, hv);
            _wAlpha = stack.RowRange(hv, hv);
        }
        else
        {
            _wBeta = GpuWeight.Upload(backend, f, p + "ssm_beta.weight", nEmbd, hv);
            _wAlpha = GpuWeight.Upload(backend, f, p + "ssm_alpha.weight", nEmbd, hv);
        }
        _taps = backend.UploadVectors(f, p + "ssm_conv1d", lc.ConvKernel * channels, p + "ssm_conv1d.weight");
        _params = backend.UploadVectors(f, p + "ssm_dt_a", hv, p + "ssm_dt.bias", p + "ssm_a");
        _ssmNorm = backend.UploadVectors(f, p + "ssm_norm", lc.HeadDim, p + "ssm_norm.weight");
        _wOut = GpuWeight.Upload(backend, f, p + "ssm_out.weight", lc.ValueDim, nEmbd);
        _qkvz = backend.Scratch[ScratchNames.Qkvz];
        _conv = backend.Scratch[ConvScratch];
        _ba = backend.Scratch[BaScratch];
        _gb = backend.Scratch[GbScratch];
        _core = backend.Scratch[CoreScratch];
    }

    /// <summary>Whether a layer's separate attn_qkv and attn_gate are stacked into one matrix (same type), so decode
    /// runs one matvec for both instead of two. Each output row is computed as before (bit for bit in decode); a
    /// prefill GEMM may pick another split-K for the taller matrix.</summary>
    private static bool StacksQkvz(GgufFile f, int nEmbd, string p) =>
        GpuWeight.CanStackRows(f, nEmbd, p + "attn_qkv.weight", p + "attn_gate.weight");

    /// <summary>Whether ssm_beta and ssm_alpha are stacked into the fused [beta | alpha] layout.</summary>
    private static bool StacksBa(GgufFile f, int nEmbd, string p) =>
        GpuWeight.CanStackRows(f, nEmbd, p + "ssm_beta.weight", p + "ssm_alpha.weight");

    private const string ConvScratch = "gdn-conv", BaScratch = "gdn-ba", GbScratch = "gdn-gb", CoreScratch = "gdn-core";

    /// <summary>Scratch: the q|k|v|z projection (<see cref="ScratchNames.Qkvz"/>, shared with the gated attention's
    /// [q | gate]), the conv output, the beta/alpha projection, the gates and the delta rule's output.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c)
    {
        LinearAttentionConfig lc = c.Linear!;
        return
        [
            ScratchBuffer.PerToken(ScratchNames.Qkvz, lc.ConvChannels + lc.ValueDim),
            ScratchBuffer.PerToken(ConvScratch, lc.ConvChannels),
            ScratchBuffer.PerToken(BaScratch, 2 * lc.ValueHeads),
            ScratchBuffer.PerToken(GbScratch, 2 * lc.ValueHeads),
            ScratchBuffer.PerToken(CoreScratch, lc.ValueDim),
        ];
    }

    /// <summary>Throws when the GPU kernels do not cover the layer's shapes.</summary>
    public static void CheckShapes(LinearAttentionConfig lc)
    {
        if (lc.ConvKernel is < 2 or > 8 || lc.HeadDim < 16 || lc.HeadDim > 1024 ||
            !System.Numerics.BitOperations.IsPow2(lc.HeadDim) || lc.ValueHeads % lc.KeyHeads != 0)
        {
            throw new NotSupportedException(
                $"GPU Gated DeltaNet supports conv kernels of 2-8 taps and power-of-two head dims from 16 to 1024 " +
                $"(conv {lc.ConvKernel}, head dim {lc.HeadDim}, heads {lc.KeyHeads}/{lc.ValueHeads})");
        }
    }

    /// <summary>The body's manifest: its weights in upload order (the fused q|k|v|z or q|k|v and z projections, the
    /// fused or split beta/alpha, conv taps, dt/a, norm, ssm_out) and its decode kernels (the projections, conv,
    /// prep, recurrent, norm-gate, out).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        LinearAttentionConfig lc = c.Linear!;
        string p = $"blk.{layer}.";
        var weights = new List<WeightSpec>();
        int nEmbd = c.EmbeddingLength;
        bool stackQkvz = f.FindTensor(p + "attn_qkv_gate.weight") is null && StacksQkvz(f, nEmbd, p);
        bool stackBa = f.FindTensor(p + "ssm_beta_alpha.weight") is null && StacksBa(f, nEmbd, p);
        if (stackQkvz)
        {
            weights.Add(WeightSpec.StackedMatrix(f, p + "attn_qkv.weight", p + "attn_gate.weight"));
        }
        foreach (string n in new[] { "attn_qkv_gate", "attn_qkv", "attn_gate" })
        {
            if (!stackQkvz && f.FindTensor(p + n + ".weight") is not null)
            {
                weights.Add(WeightSpec.Matrix(f, p + n + ".weight"));
            }
        }
        if (stackBa)
        {
            weights.Add(WeightSpec.StackedMatrix(f, p + "ssm_beta.weight", p + "ssm_alpha.weight"));
        }
        foreach (string n in new[] { "ssm_beta_alpha", "ssm_beta", "ssm_alpha" })
        {
            if (!stackBa && f.FindTensor(p + n + ".weight") is not null)
            {
                weights.Add(WeightSpec.Matrix(f, p + n + ".weight"));
            }
        }
        int projections = weights.Count;
        weights.Add(WeightSpec.Vectors(lc.ConvKernel * lc.ConvChannels, p + "ssm_conv1d.weight"));
        weights.Add(WeightSpec.Vectors(lc.ValueHeads, p + "ssm_dt.bias", p + "ssm_a"));
        weights.Add(WeightSpec.Vectors(lc.HeadDim, p + "ssm_norm.weight"));
        weights.Add(WeightSpec.Matrix(f, p + "ssm_out.weight"));
        return BlockManifest.Of(projections + 5, weights, () => CheckShapes(lc));
    }

    /// <summary>VRAM of one session's state: the recurrent state with its checkpoints and the wrapper part's
    /// <paramref name="extraStateFloats"/>.</summary>
    public static ulong SessionBytes(ModelConfig c, long extraStateFloats = 0) =>
        GpuDeltaNetStateLayer.TotalBytesFor(c.Linear!, extraStateFloats);

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.CheckKvBudget(GpuDeltaNetStateLayer.TotalBytesFor(_lc, _extraStateFloats));
        return new GpuDeltaNetStateLayer(_b, Layer, capacity, _lc, _extraStateFloats);
    }

    /// <summary>Checks that the state holds exactly the tokens before the batch and opens it for the update.</summary>
    public void Begin(int n, in BlockContext ctx)
    {
        var st = (GpuDeltaNetStateLayer)ctx.Kv[Layer];
        if (st.Position != ctx.Pos0)
        {
            throw new InvalidOperationException(
                $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
        }
        st.BeginUpdate(n);
    }

    /// <summary>Records the layer for <paramref name="n"/> tokens of <paramref name="input"/> over the session's state
    /// (opened by <see cref="Begin"/>).</summary>
    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        var st = (GpuDeltaNetStateLayer)ctx.Kv[Layer];
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        LinearAttentionConfig lc = _lc;
        GpuKernels k = b.Kernels;
        int channels = lc.ConvChannels, valueDim = lc.ValueDim, hv = lc.ValueHeads;
        int xStride, zStride, zOffset;
        GpuBuffer qkvz = _qkvz, ba = _ba;
        bool matvec = n <= GpuKernels.MatVecMaxRows;
        bool fusedQkvz = _fusedQkvz || (matvec && _stackQkvz is not null);
        bool fusedBa = _fusedBa || (matvec && _stackBa is not null);
        (fusedQkvz && !_fusedQkvz ? _stackQkvz!.Value : _wQkv).MatMul(k, input, n, qkvz);
        if (fusedQkvz)
        {
            xStride = zStride = channels + valueDim;
            zOffset = channels;
        }
        else
        {
            zOffset = n * channels;
            _wZ.MatMul(k, input, n, qkvz.Slice((ulong)zOffset * 4));
            xStride = channels;
            zStride = valueDim;
        }
        (fusedBa && !_fusedBa ? _stackBa!.Value : _wBeta).MatMul(k, input, n, ba);
        if (!fusedBa)
        {
            _wAlpha.MatMul(k, input, n, ba.Slice((ulong)n * (ulong)hv * 4));
        }
        int[] rows = st.SpeculationRows(n);
        if (rows.Length == 0)
        {
            k.GdnConv(qkvz, xStride, _taps, st.Conv, _conv, n, channels, lc.ConvKernel);
            k.GdnPrep(ba, fusedBa, _params, _conv, _gb, n, lc.KeyHeads, hv, lc.HeadDim, channels, c.RmsEps);
            k.GdnRecurrent(_conv, _gb, st.State, _core, n, lc.KeyHeads, hv, lc.HeadDim, channels);
        }
        else
        {
            RecordSpeculative(st, rows, qkvz, xStride, n, fusedBa);
        }
        k.GdnNormGate(qkvz, zStride, zOffset, _ssmNorm, _core, n, hv, lc.HeadDim, c.RmsEps, sigmoid: _sigmoidGate);
        _wOut.MatMul(k, _core, n, output.Range, accumulate);
    }

    /// <summary>The conv and the delta rule of a speculative batch: in parts that end after each of
    /// <paramref name="rows"/>, the conv history and the delta state copied into that row's speculation slot after
    /// each part (the conv and the recurrence are token by token, so the parts compute exactly what one dispatch
    /// would).</summary>
    private void RecordSpeculative(GpuDeltaNetStateLayer st, int[] rows, GpuBuffer qkvz, int xStride, int n,
        bool fusedBa)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        LinearAttentionConfig lc = _lc;
        GpuKernels k = b.Kernels;
        int channels = lc.ConvChannels, valueDim = lc.ValueDim, hv = lc.ValueHeads;
        var slots = rows.Select(st.StepSlot).ToArray();
        int start = 0;
        for (int i = 0; i <= rows.Length; i++)
        {
            int end = i < rows.Length ? rows[i] + 1 : n;
            k.GdnConv(qkvz.Slice((ulong)start * (ulong)xStride * 4), xStride, _taps, st.Conv,
                _conv.Slice((ulong)start * (ulong)channels * 4), end - start, channels, lc.ConvKernel);
            if (i < rows.Length)
            {
                b.Device.Copy(st.SlotConv(slots[i]), st.Conv);
            }
            start = end;
        }
        k.GdnPrep(_ba, fusedBa, _params, _conv, _gb, n, lc.KeyHeads, hv, lc.HeadDim, channels, c.RmsEps);
        start = 0;
        for (int i = 0; i <= rows.Length; i++)
        {
            int end = i < rows.Length ? rows[i] + 1 : n;
            k.GdnRecurrent(_conv.Slice((ulong)start * (ulong)channels * 4), _gb.Slice((ulong)start * (ulong)hv * 4),
                st.State, _core.Slice((ulong)start * (ulong)valueDim * 4), end - start, lc.KeyHeads, hv, lc.HeadDim,
                channels, betaOffset: n * hv);
            if (i < rows.Length)
            {
                b.Device.Copy(st.SlotState(slots[i]), st.State);
            }
            start = end;
        }
    }

    /// <summary>Advances the state past the batch. Prompt batches leave a checkpoint behind (KvCache.Truncate can
    /// return to it); decode steps do not.</summary>
    public void End(int n, in BlockContext ctx) =>
        ((GpuDeltaNetStateLayer)ctx.Kv[Layer]).Advance(n, checkpoint: ctx.Checkpoint, keep: ctx.KeepCheckpoint);

    public void Dispose()
    {
    }
}
