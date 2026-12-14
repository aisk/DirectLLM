using DirectLLM.Gguf;

namespace DirectLLM.Model;

/// <summary>Hyperparameters of a Qwen3 dense, Qwen3 MoE, Qwen3.5 dense or Qwen3.5 MoE (hybrid) or Qwen4 (qwen4exp) model,
/// read from GGUF metadata.</summary>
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

    /// <summary>How the dense attention block (<c>CpuAttnBlock</c>, <c>GpuAttnBlock</c>) projects and rotates Q and K:
    /// Qwen3's by default; set by the architecture for the other dense families.</summary>
    public AttentionStyle Attention { get; init; } = AttentionStyle.Qwen3;

    /// <summary>Per-pair RoPE frequency divisors (<c>rope_freqs.weight</c>, Llama 3's long-context scaling): pair i
    /// turns by theta_i / factor_i. Null: none.</summary>
    public float[]? RopeFreqFactors { get; init; }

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
        if (IsMoe && (ExpertUsedCount <= 0 || ExpertUsedCount > ExpertCount || ExpertFeedForwardLength <= 0))
        {
            throw new InvalidDataException("Invalid MoE expert counts");
        }
        return this;
    }

    public int QDim => HeadCount * HeadDim;
    public int KvDim => HeadCountKv * HeadDim;
}

/// <summary>The variant of the dense attention prologue a family uses. <see cref="QkNorm"/>: per-head RMSNorm of Q and
/// K (attn_q_norm, attn_k_norm; Qwen3). <see cref="Bias"/>: attn_q/k/v.bias added after the projections (Qwen2).
/// <see cref="Interleaved"/>: RoPE turns adjacent pairs (2i, 2i+1), ggml's NORM mode (Llama, Granite), instead of
/// NEOX's (i, i + d/2). <see cref="QueryScale"/>: Q is multiplied by it after RoPE, so the 1/sqrt(head_dim) the
/// attention kernels apply becomes the family's own scale (Granite's attention.scale).</summary>
internal sealed record AttentionStyle(bool QkNorm, bool Bias, bool Interleaved, float QueryScale = 1f)
{
    public static AttentionStyle Qwen3 { get; } = new(QkNorm: true, Bias: false, Interleaved: false);

    /// <summary>The prologue Qwen3's prefill stream records (<c>GpuLayerStream</c> carries no biases).</summary>
    public bool IsQwen3 => this == Qwen3;
}
