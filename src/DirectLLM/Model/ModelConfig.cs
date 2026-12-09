using DirectLLM.Gguf;

namespace DirectLLM.Model;

/// <summary>Hyperparameters of a Qwen3 dense, Qwen3 MoE, Qwen3.5 dense or Qwen3.5 MoE (hybrid) or Qwen4 (qwen4exp) model,
/// read from GGUF metadata.</summary>
public sealed record ModelConfig
{
    public required string Architecture { get; init; }
    public required string Name { get; init; }
    public required int LayerCount { get; init; }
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

    /// <summary>A hybrid model: some layers keep a recurrent state instead of (only) a KV cache.</summary>
    public bool IsHybrid => Linear is not null;

    /// <summary>Qwen4 (qwen4exp): hyper-connections, QSA and the PLE n-gram embedding on top of the Qwen3.5 hybrid.</summary>
    public Qwen4Config? Qwen4 { get; init; }

    public bool IsQwen4 => Qwen4 is not null;

    /// <summary>Floats per token of the hidden state: n_embd, or hc x n_embd for Qwen4's multi-stream residual.</summary>
    public int HiddenWidth => EmbeddingLength * (Qwen4?.HcCount ?? 1);

    /// <summary>Name of the norm before the FFN: ffn_norm (Qwen3) or post_attention_norm (Qwen3.5).</summary>
    public string FfnNormName => IsHybrid ? "post_attention_norm.weight" : "ffn_norm.weight";

    public static readonly string[] SupportedArchitectures = ["qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen4exp"];

    public static ModelConfig FromGguf(GgufFile f)
    {
        string arch = f.GetString("general.architecture");
        if (Array.IndexOf(SupportedArchitectures, arch) < 0)
        {
            throw new NotSupportedException($"Architecture '{arch}' is not supported (supported: {string.Join(", ", SupportedArchitectures)})");
        }
        string p = arch + ".";
        int nEmbd = f.GetInt32(p + "embedding_length");
        int nHead = f.GetInt32(p + "attention.head_count");
        int headDim = f.GetInt32OrDefault(p + "attention.key_length", nEmbd / nHead);
        int expertCount = f.GetInt32OrDefault(p + "expert_count", 0);
        int expertUsed = f.GetInt32OrDefault(p + "expert_used_count", 0);
        int nFf = f.GetInt32OrDefault(p + "feed_forward_length", 0);
        int vocab = f.GetArrayOrDefault<string>("tokenizer.ggml.tokens")?.Length
            ?? checked((int)f.GetTensor("token_embd.weight").Ne(1));
        // Multi-token-prediction layers (Qwen3.5's nextn block) follow the trunk; they are not run.
        int layers = f.GetInt32(p + "block_count") - f.GetInt32OrDefault(p + "nextn_predict_layers", 0);
        var cfg = new ModelConfig
        {
            Architecture = arch,
            Name = f.GetStringOrDefault("general.name", System.IO.Path.GetFileNameWithoutExtension(f.Path))!,
            LayerCount = layers,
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
            Linear = arch is "qwen35" or "qwen35moe" or "qwen4exp" ? LinearAttentionConfig.FromGguf(f, arch, layers) : null,
            Qwen4 = arch == "qwen4exp" ? Qwen4Config.FromGguf(f, arch, layers) : null,
        };
        cfg.Validate();
        return cfg;
    }

    private void Validate()
    {
        if (HeadCount % HeadCountKv != 0)
        {
            throw new InvalidDataException($"head_count {HeadCount} is not a multiple of head_count_kv {HeadCountKv}");
        }
        if (HeadDim != ValueDim)
        {
            throw new NotSupportedException($"key_length {HeadDim} != value_length {ValueDim} is not supported");
        }
        if (RopeDims != HeadDim && !(IsHybrid && RopeDims > 0 && RopeDims <= HeadDim && RopeDims % 2 == 0))
        {
            throw new NotSupportedException($"Partial RoPE ({RopeDims} of {HeadDim}) is not supported");
        }
        if (IsMoe && (ExpertUsedCount <= 0 || ExpertUsedCount > ExpertCount || ExpertFeedForwardLength <= 0))
        {
            throw new InvalidDataException("Invalid MoE expert counts");
        }
    }

    public int QDim => HeadCount * HeadDim;
    public int KvDim => HeadCountKv * HeadDim;
}
