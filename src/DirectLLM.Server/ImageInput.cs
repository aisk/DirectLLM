using DirectLLM.Vision;

namespace DirectLLM.Server;

/// <summary>Reads the images of a request: <c>data:</c> URLs always; local file paths (<c>file://</c> URLs or
/// absolute paths) and http(s) URLs only when the server allows them (<see cref="DirectLlmServerOptions.ImageFiles"/>,
/// <see cref="DirectLlmServerOptions.ImageUrls"/>). Every failure is a 400.</summary>
internal sealed class ImageInput(bool files, bool urls, long maxBytes)
{
    /// <summary>Data URLs only (the parsers' default).</summary>
    public static readonly ImageInput DataOnly = new(false, false, 32L << 20);

    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(30) };

    public static ImageInput For(DirectLlmServerOptions o) =>
        new(o.ImageFiles ?? DirectLlmServer.IsLoopback(o.Host), o.ImageUrls, Math.Max(o.MaxRequestBodyBytes, 32L << 20));

    /// <summary>The image at <paramref name="url"/>, decoded.</summary>
    public ImageData Load(string url, string param)
    {
        try
        {
            return ImageData.Decode(Bytes(url.Trim(), param));
        }
        catch (InvalidDataException e)
        {
            throw ApiException.BadRequest($"{param}: {e.Message}", param);
        }
    }

    /// <summary>A base64 image of an Anthropic <c>source</c> (<c>{"type": "base64", "data"}</c>).</summary>
    public static ImageData Base64(string data, string param)
    {
        try
        {
            return ImageData.Decode(Convert.FromBase64String(data));
        }
        catch (FormatException)
        {
            throw ApiException.BadRequest($"{param}: the image data is not base64", param);
        }
        catch (InvalidDataException e)
        {
            throw ApiException.BadRequest($"{param}: {e.Message}", param);
        }
    }

    private byte[] Bytes(string url, string param)
    {
        if (url.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            int comma = url.IndexOf(',');
            if (comma < 0 || !url.AsSpan(5, comma - 5).EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
            {
                throw ApiException.BadRequest($"{param}: a data URL image must be base64 (data:image/png;base64,...)", param);
            }
            try
            {
                return Convert.FromBase64String(url[(comma + 1)..]);
            }
            catch (FormatException)
            {
                throw ApiException.BadRequest($"{param}: the data URL is not valid base64", param);
            }
        }
        if (url.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || url.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            if (!urls)
            {
                throw ApiException.BadRequest($"{param}: the server does not fetch image URLs (dllm serve --image-urls); send a data: URL", param);
            }
            try
            {
                // The request parsers are synchronous: a synchronous send, not a blocked task.
                using var request = new HttpRequestMessage(HttpMethod.Get, url);
                using HttpResponseMessage r = Http.Send(request, HttpCompletionOption.ResponseHeadersRead);
                r.EnsureSuccessStatusCode();
                if (r.Content.Headers.ContentLength > maxBytes)
                {
                    throw ApiException.BadRequest($"{param}: the image is larger than {maxBytes} bytes", param);
                }
                using Stream s = r.Content.ReadAsStream();
                using var ms = new MemoryStream();
                byte[] buffer = new byte[81920];
                int read;
                while ((read = s.Read(buffer)) > 0)
                {
                    if (ms.Length + read > maxBytes)
                    {
                        throw ApiException.BadRequest($"{param}: the image is larger than {maxBytes} bytes", param);
                    }
                    ms.Write(buffer, 0, read);
                }
                return ms.ToArray();
            }
            catch (Exception e) when (e is HttpRequestException or TaskCanceledException or IOException)
            {
                throw ApiException.BadRequest($"{param}: fetching the image failed: {e.Message}", param);
            }
        }
        string path = url.StartsWith("file://", StringComparison.OrdinalIgnoreCase) && Uri.TryCreate(url, UriKind.Absolute, out Uri? u)
            ? u.LocalPath
            : url;
        if (!Path.IsPathFullyQualified(path))
        {
            throw ApiException.BadRequest($"{param}: expected a data: URL{(files ? ", an absolute file path" : "")}{(urls ? " or an http(s) URL" : "")}", param);
        }
        if (!files)
        {
            throw ApiException.BadRequest($"{param}: the server does not read image files (dllm serve --image-files); send a data: URL", param);
        }
        try
        {
            var info = new FileInfo(path);
            if (info.Exists && info.Length > maxBytes)
            {
                throw ApiException.BadRequest($"{param}: the image is larger than {maxBytes} bytes", param);
            }
            return File.ReadAllBytes(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            throw ApiException.BadRequest($"{param}: {e.Message}", param);
        }
    }
}
