using Windows.Graphics.Imaging;
using Windows.Storage.Streams;

namespace DirectLLM.App.Platform;

/// <summary>Turns a pasted bitmap into PNG file bytes, the form the conversation store keeps.</summary>
internal static class ImageClipboard
{
    public static async Task<byte[]> ToPngAsync(IRandomAccessStream bitmap)
    {
        BitmapDecoder decoder = await BitmapDecoder.CreateAsync(bitmap);
        using SoftwareBitmap pixels = await decoder.GetSoftwareBitmapAsync(BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
        using var output = new InMemoryRandomAccessStream();
        BitmapEncoder encoder = await BitmapEncoder.CreateAsync(BitmapEncoder.PngEncoderId, output);
        encoder.SetSoftwareBitmap(pixels);
        await encoder.FlushAsync();
        var bytes = new byte[output.Size];
        output.Seek(0);
        using var reader = new DataReader(output);
        await reader.LoadAsync((uint)output.Size);
        reader.ReadBytes(bytes);
        return bytes;
    }
}
