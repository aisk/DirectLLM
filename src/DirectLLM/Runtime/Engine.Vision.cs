using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Tokenizer;
using DirectLLM.Vision;

namespace DirectLLM.Runtime;

/// <summary>Image input: the vision tower of an mmproj GGUF, the prompt's image tokens and an encoder cache.</summary>
public sealed partial class Engine
{
    private VisionModel? _vision;
    private CpuVisionEncoder? _visionEncoder;
    private CpuThreadPool? _visionPool;
    private readonly object _visionLock = new();
    private readonly LinkedList<(ulong Key, float[] Rows)> _imageCache = new();

    /// <summary>Encoded images kept for reuse (a chat resends its images with every turn).</summary>
    private const int ImageCacheEntries = 8;

    /// <summary>The vision tower (<see cref="EngineOptions.Mmproj"/>), or null when the engine takes no images.</summary>
    public VisionModel? Vision => _vision;

    /// <summary>The mmproj file in use, or null.</summary>
    public string? MmprojPath => _vision?.File.Path;

    /// <summary>The tokens of an image are at most this many (see <see cref="EngineOptions.ImageTokens"/>).</summary>
    public ImageTokenLimits ImageTokens => Options.ImageTokens;

    /// <summary>The mmproj an engine with <paramref name="options"/> loads for the model at <paramref name="modelPath"/>:
    /// <see cref="EngineOptions.Mmproj"/>, or the one found next to the model; null for none.</summary>
    internal static string? ResolveMmproj(string modelPath, EngineOptions options, ChatTemplateKind kind, ModelConfig config, Action<string> log)
    {
        string? path = options.Mmproj;
        if (path == EngineOptions.NoMmproj)
        {
            return null;
        }
        if (!ChatTemplate.SupportsImages(kind))
        {
            return path is null ? null
                : throw new NotSupportedException($"{config.Architecture} takes no image input (only Qwen3.5 and Qwen4 do)");
        }
        return path ?? FindMmproj(modelPath, config, log);
    }

    /// <summary>The vision encoder's host memory for the planner (<see cref="ModelInventory.VisionBytes"/>), 0 when
    /// <paramref name="mmproj"/> is null or unreadable (the load reports that).</summary>
    internal static ulong VisionPlanBytes(string? mmproj, EngineOptions options, int threads)
    {
        if (mmproj is null)
        {
            return 0;
        }
        try
        {
            using GgufFile f = GgufFile.Open(mmproj);
            return VisionModel.PlanBytes(f, options.ImageTokens, threads);
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return 0;
        }
    }

    /// <summary>Loads the vision tower <paramref name="path"/> (<see cref="ResolveMmproj"/>), if any.</summary>
    private void LoadVision(string? path)
    {
        if (path is null)
        {
            return;
        }
        VisionModel vision = VisionModel.Load(path);
        if (vision.Config.ProjectionDim != Config.EmbeddingLength)
        {
            vision.Dispose();
            throw new InvalidDataException(
                $"{Path.GetFileName(path)} projects to {vision.Config.ProjectionDim}, the model's n_embd is {Config.EmbeddingLength}");
        }
        _vision = vision;
        _log($"vision: {Path.GetFileName(path)} ({vision.Config.Layers} blocks of {vision.Config.Width})");
    }

    /// <summary>The one <c>mmproj*.gguf</c> in the model's directory whose projection fits the model, or null.</summary>
    private static string? FindMmproj(string modelPath, ModelConfig config, Action<string> log)
    {
        if (Path.GetDirectoryName(Path.GetFullPath(modelPath)) is not { } dir)
        {
            return null;
        }
        var fits = new List<string>();
        foreach (string candidate in Directory.EnumerateFiles(dir, "mmproj*.gguf"))
        {
            try
            {
                using GgufFile f = GgufFile.Open(candidate);
                if (f.GetStringOrDefault("general.architecture") == "clip"
                    && f.GetInt32OrDefault("clip.vision.projection_dim", 0) == config.EmbeddingLength)
                {
                    fits.Add(candidate);
                }
            }
            catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException)
            {
            }
        }
        if (fits.Count > 1)
        {
            log($"vision: {fits.Count} mmproj files fit the model in {dir}; pass one with --mmproj");
            return null;
        }
        return fits.Count == 1 ? fits[0] : null;
    }

    /// <summary>Tokenizes a rendered conversation (<see cref="ChatTemplate.RenderSegments"/>) like
    /// <see cref="ChatTemplate.Tokenize"/>, except that each image becomes its <c>&lt;|image_pad|&gt;</c> tokens, one
    /// per merged 32 x 32 patch of the resized image, with a <see cref="MediaSpan"/> that encodes it on first use.</summary>
    public Prompt TokenizePrompt(IEnumerable<ChatSegment> segments)
    {
        var ids = new List<int>();
        var spans = new List<MediaSpan>();
        foreach (ChatSegment s in segments)
        {
            if (s.Image is not { } image)
            {
                ids.AddRange(Tokenizer.Encode(s.Text, parseSpecial: s.IsTag));
                continue;
            }
            VisionModel vision = _vision ?? throw new NotSupportedException(
                ChatTemplate.SupportsImages(ChatTemplateKind)
                    ? "The model has no vision encoder: load its mmproj GGUF (--mmproj)"
                    : $"{Config.Architecture} takes no image input");
            List<int> pad = Tokenizer.Encode(ChatTemplate.ImagePad, parseSpecial: true);
            if (pad.Count != 1)
            {
                throw new InvalidDataException($"{ChatTemplate.ImagePad} is not one token of the vocabulary");
            }
            (int w, int h) = ImagePreprocessor.TargetSize(image.Width, image.Height, vision.Config, ImageTokens);
            int gw = w / vision.Config.Factor, gh = h / vision.Config.Factor;
            ulong key = ImageKey(image, w, h);
            spans.Add(new MediaSpan(ids.Count, gw, gh, key, () => EncodeImage(image, key)));
            ids.AddRange(Enumerable.Repeat(pad[0], gw * gh));
        }
        return new Prompt(ids, new PromptMedia(spans));
    }

    /// <summary>The media key of an image at a resized size: the content hash mixed with the size (other token
    /// limits give other embeddings), never 0.</summary>
    private static ulong ImageKey(ImageData image, int w, int h)
    {
        ulong key = (image.Hash ^ ((ulong)(uint)w << 32 | (uint)h)) * 0x9E3779B97F4A7C15UL;
        return key == 0 ? 1 : key;
    }

    /// <summary>The image's embeddings [tokens x n_embd]: from the cache, or preprocessed and encoded (on the CPU).</summary>
    private float[] EncodeImage(ImageData image, ulong key)
    {
        lock (_visionLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            for (LinkedListNode<(ulong Key, float[] Rows)>? n = _imageCache.First; n is not null; n = n.Next)
            {
                if (n.Value.Key == key)
                {
                    _imageCache.Remove(n);
                    _imageCache.AddFirst(n);
                    return n.Value.Rows;
                }
            }
            VisionModel vision = _vision!;
            PreprocessedImage pre = ImagePreprocessor.Preprocess(image, vision.Config, ImageTokens);
            _visionPool ??= new CpuThreadPool(Threads);
            _visionEncoder ??= new CpuVisionEncoder(vision);
            float[] rows = _visionEncoder.Encode(pre, _visionPool);
            _imageCache.AddFirst((key, rows));
            while (_imageCache.Count > ImageCacheEntries)
            {
                _imageCache.RemoveLast();
            }
            return rows;
        }
    }

    private void DisposeVision()
    {
        lock (_visionLock)
        {
            _imageCache.Clear();
            _visionEncoder?.Dispose();
            _visionEncoder = null;
            _visionPool?.Dispose();
            _visionPool = null;
            _vision?.Dispose();
            _vision = null;
        }
    }
}
