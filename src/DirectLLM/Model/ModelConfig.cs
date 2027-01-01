using DirectLLM.Gguf;

namespace DirectLLM.Model;

/// <summary>Hyperparameters of a model of any family, read from GGUF metadata: the common ones
/// (<see cref="ReadCommon"/>) and what its architecture adds.</summary>
internal sealed record ModelConfig
{
    public required string Architecture { get; init; }
    public required string Name { get; init; }
    /// <summary>Trunk layers: the ones a forward pass runs (block_count - nextn_predict_layers).</summary>
    public required int LayerCount { get; init; }

    /// <summary>nextn_predict_layers: multi-token-prediction (MTP) layers stored after the trunk, as blocks
    /// blk.{LayerCount}.. with their own nextn.* tensors (eh_proj, enorm, hnorm, ...). The forward pass does not run
    /// them; the per-layer kinds (<see cref="LinearAttentionConfig.IsRecurrent"/>, <see cref="Qwen4Config.IsQsa"/>)
    /// cover them, so their blocks can be built at their own index.</summary>
    public int NextnLayers { get; init; }

    /// <summary>Every block in the file: the trunk and the MTP layers.</summary>
    public int BlockCount => LayerCount + NextnLayers;
    public required int ContextLength { get; init; }
    public required int EmbeddingLength { get; init; }
    public required int FeedForwardLength { get; init; }
    public required int HeadCount { get; init; }
    public required int HeadCountKv { get; init; }
    public required int HeadDim { get; init; }
    public required int ValueDim { get; init; }
    public required float RmsEps { get; init; }
    public required float RopeFreqBase { get; init; }
    public required int RopeDims { get; init; }

    /// <summary>Interleaved M-RoPE sections (<c>rope.dimension_sections</c>, Qwen3.5 and Qwen4: [11, 11, 10, 0]):
    /// rotary pair i turns by the temporal, height or width position as i % 3 says, within 3 x its section. Only
    /// image tokens have distinct positions; for text all three are the token's position, which is plain RoPE.
    /// Null when the model has no sections.</summary>
    public int[]? RopeSections { get; init; }

    public required int VocabSize { get; init; }
    public int ExpertCount { get; init; }
    public int ExpertUsedCount { get; init; }
    public int ExpertFeedForwardLength { get; init; }

    public bool IsMoe => ExpertCount > 0;

    /// <summary>Qwen3.5 MoE: rows of the shared expert (ffn_*_shexp, gated per token by
    /// sigmoid(ffn_gate_inp_shexp . x)) run besides the routed experts; 0 = none.</summary>
    public int SharedExpertFeedForwardLength { get; init; }

    public bool HasSharedExpert => SharedExpertFeedForwardLength > 0;

    /// <summary>Qwen3.5: Gated DeltaNet layers (see <see cref="Linear"/>) between gated full-attention layers.</summary>
    public LinearAttentionConfig? Linear { get; init; }

    /// <summary>Qwen4 (qwen4exp): hyper-connections, QSA and the PLE n-gram embedding on top of the Qwen3.5 hybrid.</summary>
    public Qwen4Config? Qwen4 { get; init; }

    /// <summary>Floats per token of the hidden state: n_embd, or hc x n_embd for Qwen4's multi-stream residual.</summary>
    public int HiddenWidth => EmbeddingLength * (Qwen4?.HcCount ?? 1);

    /// <summary>Name of the norm before the FFN: ffn_norm (Qwen3) or post_attention_norm (Qwen3.5; Qwen4 has none, its
    /// mixer gives the FFN input); set by the architecture.</summary>
    public string FfnNormName { get; init; } = "ffn_norm.weight";

    /// <summary>The family rotates only <see cref="RopeDims"/> of <see cref="HeadDim"/> (partial RoPE); set by the
    /// architecture.</summary>
    public bool PartialRope { get; init; }

    /// <summary>How the dense attention block (<c>CpuDenseAttention</c>, <c>GpuDenseAttention</c>) projects and rotates Q and K:
    /// Qwen3's by default; set by the architecture for the other dense families.</summary>
    public AttentionStyle Attention { get; init; } = AttentionStyle.Qwen3;

    /// <summary>Per-pair RoPE frequency divisors (<c>rope_freqs.weight</c>, Llama 3's long-context scaling): pair i
    /// turns by theta_i / factor_i. Null: none.</summary>
    public float[]? RopeFreqFactors { get; init; }

    /// <summary>Positions a sliding-window layer attends to, the query's own included (<c>attention.sliding_window</c>):
    /// the query at position p reads the keys (p - SlidingWindow, p]. 0: no layer has a window.</summary>
    public int SlidingWindow { get; init; }

    /// <summary>The layers with the sliding window; the others attend to every earlier position. Null: none.</summary>
    public bool[]? SlidingLayers { get; init; }

    /// <summary>The layers that rotate Q and K; the others have no position encoding. Null: all.</summary>
    public bool[]? RopeLayers { get; init; }

    /// <summary>The attention window of <paramref name="layer"/> (<see cref="SlidingWindow"/>), 0 for none.</summary>
    public int WindowOf(int layer) => SlidingLayers?[layer] == true ? SlidingWindow : 0;

    /// <summary>Whether <paramref name="layer"/> rotates Q and K.</summary>
    public bool HasRope(int layer) => RopeLayers?[layer] != false;

    /// <summary>Epsilon of an RMSNorm on each block's output before it joins the residual
    /// (<see cref="AttentionPostNorm"/>, <see cref="FfnPostNorm"/>). Null: the blocks add their output as it is.</summary>
    public float? PostNormEps { get; init; }

    /// <summary>The norms <see cref="PostNormEps"/> belongs to, without their <c>blk.N.</c> prefix.</summary>
    public const string AttentionPostNorm = "post_attention_norm.weight", FfnPostNorm = "post_ffw_norm.weight";

    /// <summary>The logits are multiplied by this (<c>logit_scale</c>), before <see cref="LogitSoftcap"/>.</summary>
    public float LogitScale { get; init; } = 1f;

    /// <summary>Bound c of the logits, c · tanh(x / c) (<c>final_logit_softcapping</c>). 0: none.</summary>
    public float LogitSoftcap { get; init; }

    /// <summary>The fields every family shares, read under the "<paramref name="arch"/>." prefix. The architecture
    /// (<c>Runtime/Architectures</c>) adds its own on top and then calls <see cref="Validated"/>.</summary>
    public static ModelConfig ReadCommon(GgufFile f, string arch)
    {
        string p = arch + ".";
        int nEmbd = f.GetInt32(p + "embedding_length");
        int nHead = f.GetInt32(p + "attention.head_count");
        int headDim = f.GetInt32OrDefault(p + "attention.key_length", nEmbd / nHead);
        int expertCount = f.GetInt32OrDefault(p + "expert_count", 0);
        int expertUsed = f.GetInt32OrDefault(p + "expert_used_count", 0);
        int nFf = f.GetInt32OrDefault(p + "feed_forward_length", 0);
        int vocab = f.GetArrayOrDefault<string>("tokenizer.ggml.tokens")?.Length
            ?? checked((int)f.GetTensor("token_embd.weight").Ne(1));
        // Multi-token-prediction layers (the nextn blocks) follow the trunk; the forward pass does not run them.
        int nextn = f.GetInt32OrDefault(p + "nextn_predict_layers", 0);
        int layers = f.GetInt32(p + "block_count") - nextn;
        return new ModelConfig
        {
            Architecture = arch,
            Name = f.GetStringOrDefault("general.name", GgufFile.ModelName(f.Path))!,
            LayerCount = layers,
            NextnLayers = nextn,
            ContextLength = f.GetInt32OrDefault(p + "context_length", 4096),
            EmbeddingLength = nEmbd,
            FeedForwardLength = nFf,
            HeadCount = nHead,
            HeadCountKv = f.GetInt32OrDefault(p + "attention.head_count_kv", nHead),
            HeadDim = headDim,
            ValueDim = f.GetInt32OrDefault(p + "attention.value_length", headDim),
            RmsEps = f.GetFloatOrDefault(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            RopeFreqBase = f.GetFloatOrDefault(p + "rope.freq_base", 10000f),
            RopeDims = f.GetInt32OrDefault(p + "rope.dimension_count", headDim),
            RopeSections = f.GetArrayOrDefault<int>(p + "rope.dimension_sections") is { Length: >= 3 } sections ? sections : null,
            VocabSize = vocab,
            ExpertCount = expertCount,
            ExpertUsedCount = expertUsed,
            ExpertFeedForwardLength = expertCount > 0
                ? f.GetInt32OrDefault(p + "expert_feed_forward_length", expertUsed > 0 ? nFf / expertUsed : 0)
                : 0,
            SharedExpertFeedForwardLength = expertCount > 0
                ? f.GetInt32OrDefault(p + "expert_shared_feed_forward_length",
                    f.FindTensor("blk.0.ffn_up_shexp.weight") is { } shexp ? checked((int)shexp.Ne(1)) : 0)
                : 0,
        };
    }

    /// <summary>This config after the shape checks the engine relies on (throws when one fails).</summary>
    public ModelConfig Validated()
    {
        if (HeadCount % HeadCountKv != 0)
        {
            throw new InvalidDataException($"head_count {HeadCount} is not a multiple of head_count_kv {HeadCountKv}");
        }
        if (HeadDim != ValueDim)
        {
            throw new NotSupportedException($"key_length {HeadDim} != value_length {ValueDim} is not supported");
        }
        if (RopeDims != HeadDim && !(PartialRope && RopeDims > 0 && RopeDims <= HeadDim && RopeDims % 2 == 0))
        {
            throw new NotSupportedException($"Partial RoPE ({RopeDims} of {HeadDim}) is not supported");
        }
        if (SlidingLayers is { } sliding)
        {
            if (sliding.Length != BlockCount)
            {
                throw new InvalidDataException($"sliding_window_pattern has {sliding.Length} layers, the model has {BlockCount}");
            }
            if (SlidingWindow <= 0)
            {
                throw new InvalidDataException($"sliding_window {SlidingWindow} must be positive");
            }
            if (NextnLayers > 0)
            {
                // No family has both, and nothing runs a draft layer (its KV, its rows of the cost model) with a window.
                throw new NotSupportedException("A sliding window with multi-token-prediction layers is not supported");
            }
        }
        if (NextnLayers > 0 && (LogitScale != 1f || LogitSoftcap != 0f))
        {
            // The draft head's projection does not transform its logits.
            throw new NotSupportedException("A logit scale or soft cap with multi-token-prediction layers is not supported");
        }
        if (IsMoe && (ExpertUsedCount <= 0 || ExpertUsedCount > ExpertCount || ExpertFeedForwardLength <= 0))
        {
            throw new InvalidDataException("Invalid MoE expert counts");
        }
        return this;
    }

    public int QDim => HeadCount * HeadDim;
    public int KvDim => HeadCountKv * HeadDim;

    /// <summary>The formats of the KV cache's rows. Not read from the file: a setting of the load. Internal, like the
    /// sizes below, so that <see cref="object.ToString"/> (dllm inspect) prints only what the file says.</summary>
    internal KvFormats Kv { get; init; } = KvFormats.F16;

    /// <summary>Bytes of a K row and of a V row of the cache, and of both.</summary>
    internal int KRowBytes => HeadCountKv * Kv.K.HeadBytes(HeadDim);
    internal int VRowBytes => HeadCountKv * Kv.V.HeadBytes(HeadDim);
    internal int KvRowBytes => KRowBytes + VRowBytes;
}

/// <summary>The variant of the dense attention prologue a family uses. <see cref="QkNorm"/>: per-head RMSNorm of Q and
/// K (attn_q_norm, attn_k_norm; Qwen3). <see cref="Bias"/>: attn_q/k/v.bias added after the projections (Qwen2).
/// <see cref="Interleaved"/>: RoPE turns adjacent pairs (2i, 2i+1), ggml's NORM mode (Llama, Granite), instead of
/// NEOX's (i, i + d/2). <see cref="QueryScale"/>: Q is multiplied by it after RoPE, so the 1/sqrt(head_dim) the
/// attention kernels apply becomes the family's own scale (Granite's attention.scale). <see cref="SeparateGate"/>: the
/// attention's output is multiplied by sigmoid(attn_gate · input) before the output projection (Muse Glimmer).</summary>
internal sealed record AttentionStyle(bool QkNorm, bool Bias, bool Interleaved, float QueryScale = 1f,
    bool SeparateGate = false)
{
    public static AttentionStyle Qwen3 { get; } = new(QkNorm: true, Bias: false, Interleaved: false);
}
