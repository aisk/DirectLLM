using System.Security.Cryptography;

namespace DirectLLM.Vision;

/// <summary>An image as 8-bit RGB pixels, row-major and interleaved ([height][width][3]), and a hash of them that
/// keys the encoder's cache and the session's prefix reuse. Decoding uses the Windows Imaging Component (PNG, JPEG,
/// BMP, GIF, TIFF, WebP where the codec is installed): the first frame, alpha dropped (as llama.cpp's stb_image load
/// does), no EXIF rotation.</summary>
public sealed class ImageData
{
    /// <summary>Largest width or height accepted (llama.cpp's resampler limit).</summary>
    public const int MaxSide = 65536;

    public int Width { get; }
    public int Height { get; }

    /// <summary>[Height][Width][3] RGB bytes.</summary>
    public byte[] Rgb { get; }

    /// <summary>A 64-bit hash of the size and pixels (the first 8 bytes of their SHA-256); never 0.</summary>
    public ulong Hash { get; }

    private ImageData(int width, int height, byte[] rgb)
    {
        Width = width;
        Height = height;
        Rgb = rgb;
        Hash = ComputeHash(width, height, rgb);
    }

    /// <summary>An image from raw RGB bytes ([height][width][3], copied).</summary>
    public static ImageData FromRgb(int width, int height, ReadOnlySpan<byte> rgb)
    {
        CheckSize(width, height);
        if (rgb.Length != (long)width * height * 3)
        {
            throw new ArgumentException($"expected {(long)width * height * 3} bytes of RGB, got {rgb.Length}", nameof(rgb));
        }
        return new ImageData(width, height, rgb.ToArray());
    }

    /// <summary>Decodes an image file.</summary>
    public static ImageData Load(string path)
    {
        byte[] bytes;
        try
        {
            bytes = File.ReadAllBytes(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            throw new InvalidDataException($"cannot read image {path}: {e.Message}", e);
        }
        try
        {
            return Decode(bytes);
        }
        catch (InvalidDataException e)
        {
            throw new InvalidDataException($"{path}: {e.Message}", e);
        }
    }

    /// <summary>Decodes an encoded image (PNG, JPEG, ...); throws <see cref="InvalidDataException"/> when WIC cannot.</summary>
    public static ImageData Decode(byte[] encoded)
    {
        if (encoded.Length == 0)
        {
            throw new InvalidDataException("empty image");
        }
        (int w, int h, byte[] rgb) = Wic.Decode(encoded, MaxSide);
        return new ImageData(w, h, rgb);
    }

    /// <summary>Encodes as PNG.</summary>
    public byte[] EncodePng() => Wic.Encode(Width, Height, Rgb, Wic.ContainerPng);

    /// <summary>Encodes as JPEG (WIC's default quality).</summary>
    public byte[] EncodeJpeg() => Wic.Encode(Width, Height, Rgb, Wic.ContainerJpeg);

    private static void CheckSize(int width, int height)
    {
        if (width <= 0 || height <= 0 || width > MaxSide || height > MaxSide)
        {
            throw new InvalidDataException($"image size {width}x{height} is out of range (1 to {MaxSide})");
        }
    }

    private static ulong ComputeHash(int width, int height, byte[] rgb)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> size = stackalloc byte[8];
        BitConverter.TryWriteBytes(size, width);
        BitConverter.TryWriteBytes(size[4..], height);
        sha.AppendData(size);
        sha.AppendData(rgb);
        Span<byte> digest = stackalloc byte[32];
        sha.GetHashAndReset(digest);
        ulong h = BitConverter.ToUInt64(digest);
        return h == 0 ? 1 : h;
    }
}
