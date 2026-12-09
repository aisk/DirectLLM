using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The Gated DeltaNet body on the GPU (see <see cref="CpuDeltaNetBlock"/> for the math): the q|k|v|z and
/// beta|alpha projections of the input, the causal conv (gdn_conv.hlsl), the L2 norms and gates (gdn_prep.hlsl), the
/// delta rule over the session's VRAM state (gdn_recurrent.hlsl), the gated RMSNorm (gdn_norm_gate.hlsl) and ssm_out
/// into the output. Qwen3.5 wraps it in <see cref="GpuPreNormAttention"/>, Qwen4 (sigmoid output gate) in
/// <see cref="GpuHyperConnectionAttention"/>.</summary>
public sealed class GpuDeltaNetBody : IGpuAttentionBody
{
    private readonly GpuBackend _b;
    private readonly LinearAttentionConfig _lc;
    private readonly GpuBufferRange _taps, _params, _ssmNorm;
    private readonly GpuWeight _wQkv, _wZ, _wBeta, _wAlpha, _wOut;
    private readonly bool _fusedQkvz, _fusedBa, _sigmoidGate;
    private readonly long _extraStateFloats;
    private readonly int _extraHostInts;

    public int Layer { get; }

    /// <param name="sigmoidGate">The output gate: sigmoid(z) (Qwen4) instead of silu(z) (Qwen3.5).</param>
    /// <param name="extraStateFloats">VRAM floats the layer's state keeps after the DeltaNet state for a wrapper part
    /// (Qwen4's n-gram conv history, <see cref="GpuDeltaNetStateLayer.Extra"/>).</param>
    /// <param name="extraHostInts">Host ints the state keeps for it (<see cref="GpuDeltaNetStateLayer.Host"/>).</param>
    public GpuDeltaNetBody(GpuBackend backend, GgufFile f, int layer, bool sigmoidGate = false,
        long extraStateFloats = 0, int extraHostInts = 0)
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
        _extraHostInts = extraHostInts;
        if (f.FindTensor(p + "attn_qkv_gate.weight") is not null)
        {
            _fusedQkvz = true;
            _wQkv = GpuWeight.Upload(backend, f, p + "attn_qkv_gate.weight", nEmbd, channels + lc.ValueDim);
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
        else
        {
            _wBeta = GpuWeight.Upload(backend, f, p + "ssm_beta.weight", nEmbd, hv);
            _wAlpha = GpuWeight.Upload(backend, f, p + "ssm_alpha.weight", nEmbd, hv);
        }
        _taps = backend.UploadVectors(f, p + "ssm_conv1d", lc.ConvKernel * channels, p + "ssm_conv1d.weight");
        _params = backend.UploadVectors(f, p + "ssm_dt_a", hv, p + "ssm_dt.bias", p + "ssm_a");
        _ssmNorm = backend.UploadVectors(f, p + "ssm_norm", lc.HeadDim, p + "ssm_norm.weight");
        _wOut = GpuWeight.Upload(backend, f, p + "ssm_out.weight", lc.ValueDim, nEmbd);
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

    /// <summary>Weight-arena requests of this body in upload order (raw bytes).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        LinearAttentionConfig lc = c.Linear!;
        string p = $"blk.{layer}.";
        foreach (string n in new[] { "attn_qkv_gate", "attn_qkv", "attn_gate", "ssm_beta_alpha", "ssm_beta", "ssm_alpha" })
        {
            if (f.FindTensor(p + n + ".weight") is { } t)
            {
                yield return (ulong)t.ByteSize;
            }
        }
        yield return (ulong)lc.ConvKernel * (ulong)lc.ConvChannels * 4;
        yield return (ulong)lc.ValueHeads * 8;
        yield return (ulong)lc.HeadDim * 4;
        yield return (ulong)f.GetTensor(p + "ssm_out.weight").ByteSize;
    }

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.CheckKvBudget(GpuDeltaNetStateLayer.TotalBytesFor(_lc, _extraStateFloats));
        return new GpuDeltaNetStateLayer(_b, Layer, capacity, _lc, _extraStateFloats, _extraHostInts);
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
        st.BeginUpdate();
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
        GpuBuffer qkvz = b.Qkvz!, ba = b.Ba!;
        _wQkv.MatMul(k, input, n, qkvz);
        if (_fusedQkvz)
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
        _wBeta.MatMul(k, input, n, ba);
        if (!_fusedBa)
        {
            _wAlpha.MatMul(k, input, n, ba.Slice((ulong)n * (ulong)hv * 4));
        }
        k.GdnConv(qkvz, xStride, _taps, st.Conv, b.Conv!, n, channels, lc.ConvKernel);
        k.GdnPrep(ba, _fusedBa, _params, b.Conv!, b.Gb!, n, lc.KeyHeads, hv, lc.HeadDim, channels, c.RmsEps);
        k.GdnRecurrent(b.Conv!, b.Gb!, st.State, b.Core!, n, lc.KeyHeads, hv, lc.HeadDim, channels);
        k.GdnNormGate(qkvz, zStride, zOffset, _ssmNorm, b.Core!, n, hv, lc.HeadDim, c.RmsEps, sigmoid: _sigmoidGate);
        _wOut.MatMul(k, b.Core!, n, output.Range, accumulate);
    }

    /// <summary>Advances the state past the batch. Prompt batches leave a checkpoint behind (KvCache.Truncate can
    /// return to it); decode steps do not.</summary>
    public void End(int n, in BlockContext ctx) =>
        ((GpuDeltaNetStateLayer)ctx.Kv[Layer]).Advance(n, checkpoint: ctx.Checkpoint);

    public void Dispose()
    {
    }
}
