using DirectLLM.Gguf;

namespace DirectLLM.Vision;

/// <summary>The hyperparameters of a Qwen3-VL vision tower (llama.cpp's <c>qwen3vl_merger</c> projector, which the
/// Qwen3.5 and Qwen4 mmproj GGUFs use), read from the mmproj's <c>clip.*</c> keys.</summary>
internal sealed record VisionConfig
{
    public const string ProjectorType = "qwen3vl_merger";

    /// <summary>ViT width.</summary>
    public required int Width { get; init; }
    public required int Layers { get; init; }
    public required int Heads { get; init; }
    public int HeadDim => Width / Heads;
    public required int FeedForward { get; init; }
    public required int PatchSize { get; init; }

    /// <summary>Merge factor per side: 2x2 patches become one LLM token.</summary>
    public required int MergeSize { get; init; }

    /// <summary>The merger's output width, the language model's n_embd.</summary>
    public required int ProjectionDim { get; init; }

    /// <summary>Side of the learned position-embedding grid (48 for 2304 rows).</summary>
    public required int PositionGrid { get; init; }
    public required float Eps { get; init; }
    public required float[] Mean { get; init; }
    public required float[] Std { get; init; }

    /// <summary>Pixel limits the mmproj states (llama.cpp's <c>clip.vision.image_min_pixels</c> / <c>max_pixels</c>),
    /// or 0 when absent.</summary>
    public long MinPixels { get; init; }
    public long MaxPixels { get; init; }

    /// <summary>Pixels per side of one merged token (patch x merge: 32).</summary>
    public int Factor => PatchSize * MergeSize;

    /// <summary>Elements of one patch vector: 3 channels x patch x patch.</summary>
    public int PatchElements => 3 * PatchSize * PatchSize;

    /// <summary>Reads and checks the clip keys; throws <see cref="NotSupportedException"/> for another projector, a
    /// file without a vision encoder or deepstack layers.</summary>
    public static VisionConfig FromGguf(GgufFile f)
    {
        string arch = f.GetStringOrDefault("general.architecture") ?? "";
        if (arch != "clip")
        {
            throw new NotSupportedException($"{Path.GetFileName(f.Path)} is not an mmproj file (general.architecture '{arch}', expected 'clip')");
        }
        string projector = f.GetStringOrDefault("clip.vision.projector_type") ?? f.GetStringOrDefault("clip.projector_type") ?? "";
        if (projector != ProjectorType)
        {
            throw new NotSupportedException($"vision projector '{projector}' is not supported (only {ProjectorType}: Qwen3.5 and Qwen4)");
        }
        if (!f.GetBoolOrDefault("clip.has_vision_encoder", false))
        {
            throw new NotSupportedException($"{Path.GetFileName(f.Path)} has no vision encoder");
        }
        if (f.GetArrayOrDefault<bool>("clip.vision.is_deepstack_layers") is { } deep && deep.Any(d => d))
        {
            throw new NotSupportedException("deepstack vision layers (Qwen3-VL) are not supported");
        }
        GgufTensor pos = f.GetTensor("v.position_embd.weight");
        int grid = (int)Math.Round(Math.Sqrt(pos.Ne(1)));
        var c = new VisionConfig
        {
            Width = f.GetInt32("clip.vision.embedding_length"),
            Layers = f.GetInt32("clip.vision.block_count"),
            Heads = f.GetInt32("clip.vision.attention.head_count"),
            FeedForward = f.GetInt32("clip.vision.feed_forward_length"),
            PatchSize = f.GetInt32("clip.vision.patch_size"),
            MergeSize = f.GetInt32OrDefault("clip.vision.spatial_merge_size", 2),
            ProjectionDim = f.GetInt32("clip.vision.projection_dim"),
            PositionGrid = grid,
            Eps = f.GetFloatOrDefault("clip.vision.attention.layer_norm_epsilon", 1e-6f),
            Mean = f.GetArrayOrDefault<float>("clip.vision.image_mean") ?? [0.5f, 0.5f, 0.5f],
            Std = f.GetArrayOrDefault<float>("clip.vision.image_std") ?? [0.5f, 0.5f, 0.5f],
            MinPixels = f.Has("clip.vision.image_min_pixels") ? f.GetInt64("clip.vision.image_min_pixels") : 0,
            MaxPixels = f.Has("clip.vision.image_max_pixels") ? f.GetInt64("clip.vision.image_max_pixels") : 0,
        };
        if (c.MergeSize != 2)
        {
            throw new NotSupportedException($"spatial_merge_size {c.MergeSize} (the merger takes 2x2 patches)");
        }
        if (c.Heads <= 0 || c.Width % c.Heads != 0 || c.HeadDim % 4 != 0)
        {
            throw new InvalidDataException($"vision width {c.Width} with {c.Heads} heads");
        }
        if (grid * grid != pos.Ne(1) || pos.Ne(0) != c.Width)
        {
            throw new InvalidDataException($"v.position_embd.weight {pos}: expected [{c.Width}, square]");
        }
        if (c.Mean.Length != 3 || c.Std.Length != 3)
        {
            throw new InvalidDataException("image_mean / image_std need 3 values");
        }
        return c;
    }
}
