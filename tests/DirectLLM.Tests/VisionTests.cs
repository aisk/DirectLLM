using System.Diagnostics;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Vision;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Image decoding and Qwen3-VL preprocessing, no model needed.</summary>
public class ImagePreprocessTests
{
    [Fact]
    public void DecodesGeneratedPngs()
    {
        ImageData hello = ImageData.Load(TestModels.DataFile("vision_hello.png"));
        Assert.Equal((480, 128), (hello.Width, hello.Height));
        // gen_vision_images.py: white background, the H's first stem at x 24..31, y 36..91.
        Assert.Equal([255, 255, 255], hello.Rgb.AsSpan(0, 3).ToArray());
        int at = (40 * 480 + 26) * 3;
        Assert.Equal([0, 0, 0], hello.Rgb.AsSpan(at, 3).ToArray());

        ImageData shapes = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        Assert.Equal((320, 224), (shapes.Width, shapes.Height));
        Assert.Equal([220, 30, 30], shapes.Rgb.AsSpan((112 * 320 + 85) * 3, 3).ToArray());
        Assert.Equal([30, 60, 220], shapes.Rgb.AsSpan((112 * 320 + 230) * 3, 3).ToArray());
        Assert.NotEqual(hello.Hash, shapes.Hash);
        Assert.Equal(hello.Hash, ImageData.Load(TestModels.DataFile("vision_hello.png")).Hash);
    }

    [Fact]
    public void PngAndJpegRoundTrip()
    {
        ImageData shapes = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        ImageData png = ImageData.Decode(shapes.EncodePng());
        Assert.Equal(shapes.Rgb, png.Rgb);
        ImageData jpeg = ImageData.Decode(shapes.EncodeJpeg());
        Assert.Equal((shapes.Width, shapes.Height), (jpeg.Width, jpeg.Height));
        // Lossy, but the disc and the square keep their colours.
        int at = (112 * 320 + 85) * 3;
        Assert.InRange(jpeg.Rgb[at], 200, 240);
        Assert.InRange(jpeg.Rgb[at + 2], 10, 60);
    }

    [Fact]
    public void RejectsWhatIsNotAnImage()
    {
        Assert.Throws<InvalidDataException>(() => ImageData.Decode([1, 2, 3, 4]));
        Assert.Throws<InvalidDataException>(() => ImageData.Decode([]));
        Assert.Throws<InvalidDataException>(() => ImageData.FromRgb(0, 1, []));
    }

    /// <summary>transformers' smart_resize as llama.cpp computes it (factor 32).</summary>
    [Theory]
    [InlineData(480, 128, 8, 2116, 480, 128)]       // already aligned, within the limits
    [InlineData(480, 128, 256, 2116, 992, 288)]      // scaled up to at least 256 tokens (31 x 9)
    [InlineData(320, 224, 8, 2116, 320, 224)]
    [InlineData(200, 300, 8, 2116, 192, 288)]        // 6.25 rounds to 6 (half to even does not apply), 9.375 to 9
    [InlineData(4000, 3000, 8, 2116, 1696, 1248)]    // scaled down to at most 2116 tokens
    [InlineData(16, 16, 8, 2116, 96, 96)]            // tiny: up to 8 tokens
    [InlineData(48, 32, 8, 2116, 128, 96)]
    public void TargetSizeMatchesSmartResize(int w, int h, int minTokens, int maxTokens, int tw, int th)
    {
        (int W, int H) size = ImagePreprocessor.TargetSize(w, h, 32, minTokens * 1024L, maxTokens * 1024L);
        Assert.Equal((tw, th), size);
        Assert.Equal(0, size.W % 32);
        Assert.Equal(0, size.H % 32);
    }

    [Fact]
    public void ResizeKeepsFlatColoursAndSizes()
    {
        byte[] gray = Enumerable.Repeat((byte)77, 10 * 7 * 3).ToArray();
        byte[] up = ImagePreprocessor.Resize(gray, 10, 7, 33, 19);
        Assert.Equal(33 * 19 * 3, up.Length);
        Assert.All(up, b => Assert.Equal(77, b));
        byte[] down = ImagePreprocessor.Resize(gray, 10, 7, 3, 2);
        Assert.All(down, b => Assert.Equal(77, b));
    }
}

/// <summary>The Qwen3-VL encoder against llama.cpp's mtmd: llama-mtmd-cli dumps its image embeddings
/// (MTMD_DEBUG_EMBEDDINGS) for the same image and token limits, and every token must agree.</summary>
[Trait("Category", "Model")]
public class VisionEncoderParityTests(ITestOutputHelper output)
{
    internal static readonly ImageTokenLimits TestLimits = new() { MinTokens = 256, MaxTokens = 2116 };

    private static readonly object ReferenceLock = new();

    /// <summary>The mtmd embeddings of <paramref name="image"/>: [tokens][n_embd], generated once per input and cached
    /// in the temp directory.</summary>
    internal static (int Tokens, int Embd, float[] Data) Reference(string model, string mmproj, string image, ImageTokenLimits limits)
    {
        lock (ReferenceLock)
        {
            string cli = TestModels.RequireTool("llama-mtmd-cli.exe");
            string dir = Path.Combine(Path.GetTempPath(), "dllm-vision");
            Directory.CreateDirectory(dir);
            var mm = new FileInfo(mmproj);
            ulong hash = ImageData.Load(image).Hash;
            string file = Path.Combine(dir, $"{Path.GetFileNameWithoutExtension(mmproj)}-{mm.Length:x}-{hash:x16}-" +
                $"{limits.MinTokens}-{limits.MaxTokens}.bin");
            if (!File.Exists(file))
            {
                var psi = new ProcessStartInfo(cli)
                {
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                };
                psi.Environment["MTMD_DEBUG_EMBEDDINGS"] = file + ".tmp";
                foreach (string a in new[]
                {
                    "-m", model, "--mmproj", mmproj, "--image", image, "-p", "Describe the image.", "-n", "1", "--temp", "0",
                    "--image-min-tokens", limits.MinTokens.ToString(), "--image-max-tokens", limits.MaxTokens.ToString(),
                })
                {
                    psi.ArgumentList.Add(a);
                }
                using Process p = Process.Start(psi)!;
                Task<string> err = p.StandardError.ReadToEndAsync();
                p.StandardOutput.ReadToEnd();
                p.WaitForExit();
                Assert.True(p.ExitCode == 0 && File.Exists(file + ".tmp"), $"llama-mtmd-cli failed: {err.Result}");
                File.Move(file + ".tmp", file, overwrite: true);
            }
            byte[] bytes = File.ReadAllBytes(file);
            int tokens = BitConverter.ToInt32(bytes, 0), embd = BitConverter.ToInt32(bytes, 4);
            float[] data = new float[(long)tokens * embd];
            Buffer.BlockCopy(bytes, 8, data, 0, data.Length * 4);
            return (tokens, embd, data);
        }
    }

    /// <summary>The per-token cosine similarities with the reference rows: (mean, median, min).</summary>
    internal static (double Mean, double Median, double Min) Compare(float[] a, float[] b, int tokens, int embd)
    {
        double[] cos = new double[tokens];
        for (int t = 0; t < tokens; t++)
        {
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < embd; i++)
            {
                double x = a[(long)t * embd + i], y = b[(long)t * embd + i];
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            cos[t] = dot / Math.Sqrt(na * nb);
        }
        Array.Sort(cos);
        return (cos.Average(), cos[tokens / 2], cos[0]);
    }

    /// <summary>Most tokens agree to 4 digits of cosine; a few low-detail tokens (flat background) are sensitive to
    /// rounding and vary as much between mtmd's own flash and plain attention paths (min cosine 0.71 between the
    /// two on a 768 x 768 image), so the test bounds the mean and the median, not the minimum.</summary>
    [SkippableTheory]
    [InlineData("vision_hello.png")]
    [InlineData("vision_shapes.png")]
    [InlineData("vision_stripes.png")]
    public void CpuEncoderMatchesMtmd(string name)
    {
        string model = TestModels.Require(TestModels.Qwen35_08B);
        string mmproj = TestModels.Require(TestModels.Qwen35_08BMmproj);
        string image = TestModels.DataFile(name);
        (int tokens, int embd, float[] reference) = Reference(model, mmproj, image, TestLimits);

        using VisionModel vision = VisionModel.Load(mmproj);
        PreprocessedImage pre = ImagePreprocessor.Preprocess(ImageData.Load(image), vision.Config, TestLimits);
        Assert.Equal(tokens, pre.TokenCount);
        Assert.Equal(embd, vision.Config.ProjectionDim);
        using var pool = new CpuThreadPool(CpuThreadPool.DefaultThreads);
        using var encoder = new CpuVisionEncoder(vision);
        var sw = Stopwatch.StartNew();
        float[] ours = encoder.Encode(pre, pool);
        long ms = sw.ElapsedMilliseconds;
        (double mean, double median, double min) = Compare(ours, reference, tokens, embd);
        output.WriteLine($"{name}: {pre.Width}x{pre.Height}, {tokens} tokens, {ms} ms; cosine mean {mean:F5}, median {median:F5}, min {min:F4}");
        Assert.True(mean > 0.993, $"mean cosine {mean}");
        Assert.True(median > 0.999, $"median cosine {median}");
    }
}

/// <summary>The GPU encoder against the CPU one (the same graph over the GEMM and the vision kernels) and against
/// mtmd, on the Qwen3.5-0.8B mmprojs; and the encode time of a 1024 x 1024 image on both.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuVisionEncoderTests(GpuFixture gpu, ITestOutputHelper output)
{
    /// <summary>The device's default kernel paths with its compute units, as a load without a calibration runs them.</summary>
    private static KernelPaths VisionPaths(GpuDevice device) =>
        KernelPaths.Defaults(device.Caps) with { ComputeUnits = device.Defaults.ComputeUnits };

    /// <summary>Both paths round the activations of Q8_0 matrices to Q8_0 (as ggml does) but sum in a different
    /// order, so a few tokens drift; the F16 mmproj has no such step and its two paths agree to fp32 noise.</summary>
    [SkippableTheory]
    [InlineData("vision_hello.png", false)]
    [InlineData("vision_shapes.png", false)]
    [InlineData("vision_stripes.png", false)]
    [InlineData("vision_shapes.png", true)]
    public void GpuEncoderMatchesTheCpuAndMtmd(string name, bool f16)
    {
        GpuDevice device = gpu.Require();
        string model = TestModels.Require(TestModels.Qwen35_08B);
        string mmproj = TestModels.Require(f16 ? TestModels.Qwen35_08BMmprojF16 : TestModels.Qwen35_08BMmproj);
        string image = TestModels.DataFile(name);
        ImageTokenLimits limits = VisionEncoderParityTests.TestLimits;

        using VisionModel vision = VisionModel.Load(mmproj);
        PreprocessedImage pre = ImagePreprocessor.Preprocess(ImageData.Load(image), vision.Config, limits);
        float[] cpu;
        using (var pool = new CpuThreadPool(CpuThreadPool.DefaultThreads))
        using (var encoder = new CpuVisionEncoder(vision))
        {
            cpu = encoder.Encode(pre, pool);
        }
        using var gpuEncoder = new GpuVisionEncoder(vision, device, limits, VisionPaths(device));
        float[] ours = gpuEncoder.Encode(pre);
        var sw = Stopwatch.StartNew();
        float[] again = gpuEncoder.Encode(pre);
        long ms = sw.ElapsedMilliseconds;
        Assert.Equal(ours, again);
        int tokens = pre.TokenCount, embd = vision.Config.ProjectionDim;
        Assert.All(ours, v => Assert.True(float.IsFinite(v)));
        (double mean, double median, double min) = VisionEncoderParityTests.Compare(ours, cpu, tokens, embd);
        output.WriteLine($"{name} ({(f16 ? "F16" : "Q8_0")}): {tokens} tokens, {ms} ms; vs CPU cosine mean {mean:F5}, median {median:F5}, min {min:F4}");
        (double Mean, double Median, double Min)? mtmd = null;
        if (TestModels.LlamaBin is { } bin && File.Exists(Path.Combine(bin, "llama-mtmd-cli.exe")))
        {
            (int refTokens, _, float[] reference) = VisionEncoderParityTests.Reference(model, mmproj, image, limits);
            Assert.Equal(tokens, refTokens);
            mtmd = VisionEncoderParityTests.Compare(ours, reference, tokens, embd);
            output.WriteLine($"  vs mtmd cosine mean {mtmd.Value.Mean:F5}, median {mtmd.Value.Median:F5}, min {mtmd.Value.Min:F4}");
            (double cm, double cmed, double cmin) = VisionEncoderParityTests.Compare(cpu, reference, tokens, embd);
            output.WriteLine($"  (CPU vs mtmd cosine mean {cm:F5}, median {cmed:F5}, min {cmin:F4})");
        }
        Assert.True(mean > (f16 ? 0.9999 : 0.997), $"mean cosine vs CPU {mean}");
        Assert.True(median > (f16 ? 0.99995 : 0.9995), $"median cosine vs CPU {median}");
        if (mtmd is { } m)
        {
            Assert.True(m.Mean > 0.993, $"mean cosine vs mtmd {m.Mean}");
            Assert.True(m.Median > 0.999, $"median cosine vs mtmd {m.Median}");
        }
    }

    /// <summary>Encode time of a 1024 x 1024 image (1024 tokens, 4096 patches) on the CPU and the GPU, for the
    /// Qwen3.5-0.8B and Qwen4-35B-A3B mmprojs present.</summary>
    [SkippableFact]
    public void EncodeTimes()
    {
        GpuDevice device = gpu.Require();
        string[] mmprojs = new[] { TestModels.Qwen35_08BMmproj, TestModels.Qwen35_08BMmprojF16, TestModels.Qwen4Mmproj }
            .Where(File.Exists).ToArray();
        Skip.If(mmprojs.Length == 0, "no mmproj found");
        var rng = new Random(1);
        byte[] rgb = new byte[1024 * 1024 * 3];
        for (int y = 0; y < 1024; y++)
        {
            for (int x = 0; x < 1024; x++)
            {
                int i = (y * 1024 + x) * 3;
                rgb[i] = (byte)(x / 4);
                rgb[i + 1] = (byte)(y / 4);
                rgb[i + 2] = (byte)rng.Next(256);
            }
        }
        ImageData image = ImageData.FromRgb(1024, 1024, rgb);
        var limits = new ImageTokenLimits();
        using var pool = new CpuThreadPool(CpuThreadPool.DefaultThreads);
        foreach (string mmproj in mmprojs)
        {
            using VisionModel vision = VisionModel.Load(mmproj);
            PreprocessedImage pre = ImagePreprocessor.Preprocess(image, vision.Config, limits);
            Assert.Equal(1024, pre.TokenCount);
            using var cpuEncoder = new CpuVisionEncoder(vision);
            var sw = Stopwatch.StartNew();
            float[] cpu = cpuEncoder.Encode(pre, pool);
            long cpuMs = sw.ElapsedMilliseconds;
            using var gpuEncoder = new GpuVisionEncoder(vision, device, limits, VisionPaths(device));
            gpuEncoder.Encode(pre); // compiles the kernels
            sw.Restart();
            float[] ours = gpuEncoder.Encode(pre);
            long gpuMs = sw.ElapsedMilliseconds;
            (double mean, _, double min) = VisionEncoderParityTests.Compare(ours, cpu, pre.TokenCount, vision.Config.ProjectionDim);
            output.WriteLine($"{Path.GetFileName(mmproj)}: 1024x1024, {pre.TokenCount} tokens: CPU {cpuMs} ms, GPU {gpuMs} ms " +
                             $"({gpuEncoder.AllocatedBytes >> 20} MiB VRAM); cosine mean {mean:F5}, min {min:F4}");
            Assert.True(mean > 0.995, $"mean cosine vs CPU {mean}");
        }
    }
}
