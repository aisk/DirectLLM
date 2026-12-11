using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Tokenizer;
using DirectLLM.Vision;

namespace DirectLLM.Runtime;

/// <summary>Image input: the vision tower of an mmproj GGUF, the prompt's image tokens and an encoder cache.</summary>
public sealed partial class Engine
{
    private VisionModel? _vision;
    private CpuVisionEncoder? _visionEncoder;
    private GpuVisionEncoder? _gpuVision;
    private GpuBackend? _gpuVisionBackend;
    private readonly object _visionLock = new();
    private readonly LinkedList<(ulong Key, float[] Rows)> _imageCache = new();

    /// <summary>Encoded images kept for reuse (a chat resends its images with every turn).</summary>
    private const int ImageCacheEntries = 8;

    /// <summary>The vision tower (<see cref="EngineOptions.Mmproj"/>), or null when the engine takes no images.</summary>
    public VisionModel? Vision => _vision;

    /// <summary>The mmproj file in use, or null.</summary>
    public string? MmprojPath => _vision?.File.Path;

    /// <summary>Where images are encoded: <see cref="ComputeDevice.Gpu"/> when the plan put the encoder there
    /// (<see cref="PlacementPlan.VisionOnGpu"/>) and it was built, else <see cref="ComputeDevice.Cpu"/>.</summary>
    public ComputeDevice VisionDevice => _gpuVision is not null ? ComputeDevice.Gpu : ComputeDevice.Cpu;

    /// <summary>The tokens of an image are at most this many (see <see cref="EngineOptions.ImageTokens"/>).</summary>
    public ImageTokenLimits ImageTokens => Options.ImageTokens;

    /// <summary>The mmproj an engine with <paramref name="options"/> loads for the model at <paramref name="modelPath"/>:
    /// <see cref="EngineOptions.Mmproj"/>, or the one found next to the model; null for none.</summary>
    internal static string? ResolveMmproj(string modelPath, EngineOptions options, IChatTemplate template, ModelConfig config, Action<string> log)
    {
        string? path = options.Mmproj;
        if (path == EngineOptions.NoMmproj)
        {
            return null;
        }
        if (!template.SupportsImages)
        {
            return path is null ? null
                : throw new VisionUnavailableException(VisionUnavailableReason.TextOnlyModel,
                    $"{config.Architecture} takes no image input (only Qwen3.5 and Qwen4 do)");
        }
        return path ?? FindMmproj(modelPath, config, log);
    }

    /// <summary><paramref name="build"/> with the vision encoder's memory for the planner: its host memory
    /// (<see cref="ModelInventory.VisionBytes"/>) and its VRAM on the GPU (<see cref="ModelInventory.VisionVramBytes"/>);
    /// both 0 when <paramref name="mmproj"/> is null or unreadable (the load reports that).</summary>
    internal static ModelBuilder.Options WithVision(ModelBuilder.Options build, string? mmproj, EngineOptions options)
    {
        if (mmproj is null)
        {
            return build with { VisionBytes = 0, VisionVramBytes = 0 };
        }
        try
        {
            using GgufFile f = GgufFile.Open(mmproj);
            return build with
            {
                VisionBytes = VisionModel.PlanBytes(f, options.ImageTokens, build.Threads),
                VisionVramBytes = GpuVisionEncoder.VramBytes(f, options.ImageTokens),
            };
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException
                                      or NotSupportedException or KeyNotFoundException)
        {
            return build with { VisionBytes = 0, VisionVramBytes = 0 };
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
            throw new VisionUnavailableException(VisionUnavailableReason.InvalidMmproj,
                $"{Path.GetFileName(path)} projects to {vision.Config.ProjectionDim}, the model's n_embd is {Config.EmbeddingLength}");
        }
        _vision = vision;
        BuildGpuVision();
        _log($"vision: {Path.GetFileName(path)} ({vision.Config.Layers} blocks of {vision.Config.Width}, " +
             $"on the {(_gpuVision is null ? "CPU" : "GPU")})");
    }

    /// <summary>Builds the GPU encoder on the model's GPU backend when the plan put it there
    /// (<see cref="PlacementPlan.VisionOnGpu"/>); if that fails, images are encoded on the CPU (logged).</summary>
    private void BuildGpuVision()
    {
        lock (_visionLock)
        {
            DisposeGpuVision();
            if (_vision is not { } vision || Placement?.VisionOnGpu != true || FindGpu() is not { } gpu)
            {
                return;
            }
            try
            {
                _gpuVision = new GpuVisionEncoder(vision, gpu.Device, ImageTokens, gpu.Kernels.ComputeUnits);
                _gpuVisionBackend = gpu;
            }
            catch (Exception e) when (e is OutOfVideoMemoryException or NotSupportedException)
            {
                _log($"warning: the vision encoder runs on the CPU ({e.Message})");
            }
        }
    }

    /// <summary>Releases the GPU encoder (before the model's device goes away: device loss, dispose).</summary>
    private void DisposeGpuVision()
    {
        lock (_visionLock)
        {
            _gpuVision?.Dispose();
            _gpuVision = null;
            _gpuVisionBackend = null;
        }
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
            log($"vision: {fits.Count} mmproj files fit the model in {dir}; none is loaded unless one is chosen");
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
            VisionModel vision = _vision ?? throw (Template.SupportsImages
                ? new VisionUnavailableException(VisionUnavailableReason.NeedsMmproj,
                    "The model has no vision encoder: load its mmproj GGUF with it")
                : new VisionUnavailableException(VisionUnavailableReason.TextOnlyModel,
                    $"{Config.Architecture} takes no image input"));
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

    /// <summary>The image's embeddings [tokens x n_embd]: from the cache, or preprocessed and encoded (on the GPU when
    /// <see cref="VisionDevice"/> is, else on the CPU). Runs on the forward pass's thread, under the gate, so the GPU
    /// encoder records into the backend's device like any layer.</summary>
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
            // The model's CPU workers: idle here, since this runs inside the forward pass before the layers do.
            CpuThreadPool pool = CpuPool;
            PreprocessedImage pre = ImagePreprocessor.Preprocess(image, vision.Config, ImageTokens, pool);
            float[] rows;
            if (_gpuVision is { } gpu && _gpuVisionBackend is { } backend)
            {
                rows = gpu.Encode(pre, backend.Submit, pool);
            }
            else
            {
                _visionEncoder ??= new CpuVisionEncoder(vision);
                rows = _visionEncoder.Encode(pre, pool);
            }
            _imageCache.AddFirst((key, rows));
            while (_imageCache.Count > ImageCacheEntries)
            {
                _imageCache.RemoveLast();
            }
            return rows;
        }
    }

    /// <summary>The CPU worker pool of the model (every build has a <see cref="CpuBackend"/>, GPU builds for their
    /// CPU layers and experts); the vision encoder shares it instead of starting threads of its own.</summary>
    private CpuThreadPool CpuPool => Model.Owned.OfType<CpuBackend>().First().Pool;

    private void DisposeVision()
    {
        lock (_visionLock)
        {
            DisposeGpuVision();
            _imageCache.Clear();
            _visionEncoder?.Dispose();
            _visionEncoder = null;
            _vision?.Dispose();
            _vision = null;
        }
    }
}
