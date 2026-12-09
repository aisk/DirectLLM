using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Qwen3.5's Gated DeltaNet on the GPU (see <see cref="CpuDeltaNetBlock"/> for the math): rms norm, the
/// q|k|v|z and beta|alpha projections, the causal conv (gdn_conv.hlsl), the L2 norms and gates (gdn_prep.hlsl),
/// the delta rule over the session's VRAM state (gdn_recurrent.hlsl), the gated RMSNorm (gdn_norm_gate.hlsl) and
/// ssm_out with the residual add. Records only; the hidden state stays on the GPU.</summary>
public sealed class GpuDeltaNetBlock : IAttentionBlock
{
    private readonly GpuBackend _b;
    private readonly LinearAttentionConfig _lc;
    private readonly GpuBufferRange _attnNorm, _taps, _params, _ssmNorm;
    private readonly GpuWeight _wQkv, _wZ, _wBeta, _wAlpha, _wOut;
    private readonly bool _fusedQkvz, _fusedBa, _qwen4;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "gpu";

    /// <param name="qwen4">Qwen4's variant: no attn_norm (the hyper-connection mixer leaves the input in
    /// <see cref="GpuBackend.Norm"/>), a sigmoid output gate, and the output written to <see cref="GpuBackend.Y"/>
    /// instead of added to the hidden state (see <see cref="Record"/>).</param>
    public GpuDeltaNetBlock(GpuBackend backend, GgufFile f, int layer, bool qwen4 = false)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        _lc = c.Linear ?? throw new ArgumentException("Not a hybrid model", nameof(backend));
        LinearAttentionConfig lc = _lc;
        CheckShapes(lc);
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, channels = lc.ConvChannels, hv = lc.ValueHeads;
        _qwen4 = qwen4;
        if (!qwen4)
        {
            _attnNorm = backend.UploadVectors(f, p + "attn_norm", nEmbd, p + "attn_norm.weight");
        }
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

    /// <summary>Weight-arena requests of this block in upload order (raw bytes).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        LinearAttentionConfig lc = c.Linear!;
        string p = $"blk.{layer}.";
        if (!c.IsQwen4)
        {
            yield return (ulong)c.EmbeddingLength * 4;
        }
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
        _b.CheckKvBudget(GpuDeltaNetStateLayer.TotalBytesFor(_lc));
        return new GpuDeltaNetStateLayer(_b, Layer, capacity, _lc);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        var st = (GpuDeltaNetStateLayer)ctx.Kv[Layer];
        int n = hidden.NTokens;
        if (st.Position != ctx.Pos0)
        {
            throw new InvalidOperationException(
                $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
        }
        _b.EnsureOnGpu(hidden);
        st.BeginUpdate();
        Record(n, st.Conv, st.State, _b.Hidden);
        hidden.MarkOnDevice(_b);
        // Prompt batches leave a checkpoint behind (KvCache.Truncate can return to it); decode steps do not.
        st.Advance(n, checkpoint: ctx.Checkpoint);
    }

    /// <summary>Records the layer for <paramref name="n"/> tokens over the given state. Qwen3.5: normalizes
    /// <see cref="GpuBackend.Hidden"/> and adds the output into <paramref name="output"/> (the hidden state). Qwen4:
    /// reads the mixed input from <see cref="GpuBackend.Norm"/> and writes the output to <paramref name="output"/>.</summary>
    internal void Record(int n, GpuBufferRange convState, GpuBufferRange state, GpuBufferRange output)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        LinearAttentionConfig lc = _lc;
        GpuKernels k = b.Kernels;
        int channels = lc.ConvChannels, valueDim = lc.ValueDim, hv = lc.ValueHeads;
        if (!_qwen4)
        {
            k.RmsNorm(b.Hidden, _attnNorm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        }
        int xStride, zStride, zOffset;
        GpuBuffer qkvz = b.Qkvz!, ba = b.Ba!;
        _wQkv.MatMul(k, b.Norm, n, qkvz);
        if (_fusedQkvz)
        {
            xStride = zStride = channels + valueDim;
            zOffset = channels;
        }
        else
        {
            zOffset = n * channels;
            _wZ.MatMul(k, b.Norm, n, qkvz.Slice((ulong)zOffset * 4));
            xStride = channels;
            zStride = valueDim;
        }
        _wBeta.MatMul(k, b.Norm, n, ba);
        if (!_fusedBa)
        {
            _wAlpha.MatMul(k, b.Norm, n, ba.Slice((ulong)n * (ulong)hv * 4));
        }
        k.GdnConv(qkvz, xStride, _taps, convState, b.Conv!, n, channels, lc.ConvKernel);
        k.GdnPrep(ba, _fusedBa, _params, b.Conv!, b.Gb!, n, lc.KeyHeads, hv, lc.HeadDim, channels, c.RmsEps);
        k.GdnRecurrent(b.Conv!, b.Gb!, state, b.Core!, n, lc.KeyHeads, hv, lc.HeadDim, channels);
        k.GdnNormGate(qkvz, zStride, zOffset, _ssmNorm, b.Core!, n, hv, lc.HeadDim, c.RmsEps, sigmoid: _qwen4);
        _wOut.MatMul(k, b.Core!, n, output, accumulate: !_qwen4);
    }

    public void Dispose()
    {
    }
}
