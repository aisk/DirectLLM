using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The gated full-attention body on the GPU (see <see cref="CpuGatedAttention"/>): [q | gate] per head from
/// one projection of the input, QK RMSNorm, partial NEOX RoPE and the KV store (gated_qk_norm_rope.hlsl), the
/// shared attention kernels (own or DirectML) at head dim 64-256, then attn * sigmoid(gate) (sigmoid_gate.hlsl) and
/// the output projection into the output. The KV cache lives in VRAM.
///
/// Qwen3.5 runs it dense under <see cref="GpuPreNormAttention"/>. Qwen4 runs it under
/// <see cref="GpuHyperConnectionAttention"/> with QSA as its key selector (<see cref="GpuQsaIndexer"/>): the same
/// projections and gate, the indexer's keys stored next to K/V, and past the dense range each token attends only to the
/// cells it selected (attn.hlsl SPARSE).</summary>
internal sealed class GpuGatedAttention : IGpuAttentionBody
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _qkNorm;
    private readonly GpuWeight _wq, _wk, _wv, _wo;

    /// <summary>[q | gate], k and v stacked by rows when they share a type: a one-token step projects them in one
    /// matvec, each row as before, and the prologue reads K and V from the stack; other batches use the parts.</summary>
    private readonly GpuWeight? _stack;
    private readonly GpuQsaIndexer? _qsa;
    private readonly GpuBuffer _qg;

    public int Layer { get; }

    /// <summary>Uploads the projections, then creates the key selector (<paramref name="qsa"/>; null: dense
    /// attention over a <see cref="GpuKvLayer"/>), in the order of <c>ArenaRequests</c>.</summary>
    public GpuGatedAttention(GpuBackend backend, GgufFile f, int layer, Func<GpuQsaIndexer>? qsa = null)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        CheckShapes(c);
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength;
        _qkNorm = backend.UploadVectors(f, p + "attn_qk_norm", c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight");
        if (Stacks(f, c, p))
        {
            GpuWeight stack = GpuWeight.UploadRows(backend, f, p + "attn_q+k+v", nEmbd,
                [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"], [2 * c.QDim, c.KvDim, c.KvDim]);
            _stack = stack;
            _wq = stack.RowRange(0, 2 * c.QDim);
            _wk = stack.RowRange(2 * c.QDim, c.KvDim);
            _wv = stack.RowRange(2 * c.QDim + c.KvDim, c.KvDim);
        }
        else
        {
            _wq = GpuWeight.Upload(backend, f, p + "attn_q.weight", nEmbd, 2 * c.QDim);
            _wk = GpuWeight.Upload(backend, f, p + "attn_k.weight", nEmbd, c.KvDim);
            _wv = GpuWeight.Upload(backend, f, p + "attn_v.weight", nEmbd, c.KvDim);
        }
        _wo = GpuWeight.Upload(backend, f, p + "attn_output.weight", c.QDim, nEmbd);
        _qsa = qsa?.Invoke();
        _qg = backend.Scratch[ScratchNames.Qkvz];
    }

    private static bool Stacks(GgufFile f, ModelConfig c, string p) =>
        GpuWeight.CanStackRows(f, c.EmbeddingLength, p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight");

    /// <summary>Throws when the GPU attention kernels do not cover the head dim (64, 128 or 256).</summary>
    public static void CheckShapes(ModelConfig c)
    {
        if (c.HeadDim is not (64 or 128 or 256))
        {
            throw new NotSupportedException($"GPU attention supports head_dim 64, 128 or 256, not {c.HeadDim}");
        }
        c.Kv.Require(c.HeadDim);
    }

    /// <summary>The body's manifest without its key selector: its weights in upload order and its decode kernels
    /// (q, k, v, gated_qk_norm_rope, attention split and combine, sigmoid gate, o).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        bool stack = Stacks(f, c, p);
        WeightSpec[] qkv = stack
            ? [WeightSpec.StackedMatrix(f, p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight")]
            : [WeightSpec.Matrix(f, p + "attn_q.weight"), WeightSpec.Matrix(f, p + "attn_k.weight"), WeightSpec.Matrix(f, p + "attn_v.weight")];
        return BlockManifest.Of((stack ? 6 : 8) + GpuKernels.KvDecodeKernels(c),
        [
            WeightSpec.Vectors(c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight"),
            .. qkv,
            WeightSpec.Matrix(f, p + "attn_output.weight"),
        ], () => CheckShapes(c));
    }

    /// <summary>Scratch: the attention buffers (<see cref="GpuDenseAttention.Scratch"/>) and the [q | gate] projection
    /// (<see cref="ScratchNames.Qkvz"/>, shared with the Gated DeltaNet).</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
        GpuDenseAttention.Scratch(c).Append(ScratchBuffer.PerToken(ScratchNames.Qkvz, 2 * c.QDim + 2 * c.KvDim));

    /// <summary>VRAM of one session's state: the KV cache, with the indexer keys under a QSA key selector.</summary>
    public static ulong SessionBytes(ModelConfig c, int contextSize, bool qsa) =>
        qsa ? GpuQsaKvLayer.BytesFor(c, contextSize) : GpuDenseAttention.SessionBytes(c, contextSize);

    public IKvLayer CreateKvLayer(int capacity)
    {
        if (_qsa is not null)
        {
            return _qsa.CreateKvLayer(capacity);
        }
        _b.RopeTable(capacity);
        return new GpuKvLayer(_b.Device, Layer, capacity, _b.Config.KRowBytes, _b.Config.VRowBytes, _b);
    }

    private GpuKvLayer KvOf(in BlockContext ctx) =>
        _qsa is null ? (GpuKvLayer)ctx.Kv[Layer] : ((GpuQsaKvLayer)ctx.Kv[Layer]).Kv;

    public void Begin(int n, in BlockContext ctx)
    {
        GpuKvLayer kv = KvOf(ctx);
        if (ctx.Pos0 + n > kv.Allocated)
        {
            throw new InvalidOperationException($"KV cache of {kv.Allocated} positions: {ctx.Pos0 + n} needed (KvCache.Reserve grows it)");
        }
    }

    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        GpuKernels k = b.Kernels;
        GpuKvLayer kv = KvOf(ctx);
        int pos0 = ctx.Pos0;
        GpuBuffer qg = _qg;
        GpuBufferRange rope = b.RopeTable(ctx, n, kv.Capacity);
        GpuBufferRange kIn = b.K, vIn = b.V;
        if (n == 1 && _stack is { } stack)
        {
            // [q | gate | k | v] of the one token: the prologue reads all three from the stack.
            stack.MatMul(k, input, 1, qg);
            kIn = qg.Slice((ulong)(2 * c.QDim) * 4);
            vIn = qg.Slice((ulong)(2 * c.QDim + c.KvDim) * 4);
        }
        else
        {
            _wq.MatMul(k, input, n, qg);
            _wk.MatMul(k, input, n, b.K);
            _wv.MatMul(k, input, n, b.V);
        }
        k.GatedQkNormRope(qg, b.Q, kIn, vIn, _qkNorm, rope, kv.K, kv.V, n, pos0, c.HeadCount, c.HeadCountKv,
            c.HeadDim, c.RopeDims, c.RmsEps);
        if (_qsa is not null && _qsa.Select(input, n, pos0, (GpuQsaKvLayer)ctx.Kv[Layer], rope))
        {
            k.SparseAttention(b.Q, kv.K, kv.V, _qsa.Selection, _qsa.SelectionCount, _qsa.SelectionStride, b.Att,
                b.Partials, b.AttentionSlots, n, c.HeadCount, c.HeadCountKv, c.HeadDim, kv.Allocated);
        }
        else
        {
            k.Attention(b.Q, kv.K, kv.V, b.Att, b.Partials, b.AttentionSlots, n, pos0, c.HeadCount, c.HeadCountKv,
                c.HeadDim);
        }
        k.SigmoidGate(qg, b.Att, n, c.QDim, c.HeadDim);
        _wo.MatMul(k, b.Att, n, output.Range, accumulate);
    }

    public void Dispose() => _qsa?.Dispose();
}
