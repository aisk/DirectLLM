using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace DirectLLM.Models;

/// <summary>One file of a Hugging Face repository listing. <see cref="Sha256"/> is the LFS object id (the SHA-256 of
/// the content) and null for files stored in git itself.</summary>
public sealed record HfFile(string Path, long Size, string? Sha256);

/// <summary>An HTTP error from the Hugging Face endpoint, with the status and the server's message.</summary>
public sealed class HuggingFaceException(HttpStatusCode status, string message) : Exception(message)
{
    public HttpStatusCode Status { get; } = status;
}

/// <summary>A small Hugging Face Hub client: the file list of a repository at a revision, the commit a revision names,
/// and file downloads through <c>/resolve/</c> with HTTP ranges.
///
/// The endpoint is <c>https://huggingface.co</c> unless the caller passes another (a mirror) or the
/// <c>HF_ENDPOINT</c> environment variable names one, as for Hugging Face's own tools. A token (gated repositories) is
/// sent as a bearer header to the endpoint host only: redirects are followed here, not by <see cref="HttpClient"/>,
/// so the header never reaches the CDN a download is redirected to. Requests carry the user agent
/// <c>DirectLLM/&lt;version&gt;</c> and nothing else about the user.</summary>
public sealed class HuggingFaceClient : IDisposable
{
    public const string DefaultEndpoint = "https://huggingface.co";

    /// <summary>The environment variable that sets the default endpoint (Hugging Face's convention).</summary>
    public const string EndpointVariable = "HF_ENDPOINT";

    /// <summary>The environment variable read for a token when none is given (Hugging Face's convention).</summary>
    public const string TokenVariable = "HF_TOKEN";

    private const int MaxRedirects = 10;

    private readonly HttpClient _http;

    /// <param name="endpoint">The Hub or a mirror; null: <c>HF_ENDPOINT</c>, else <see cref="DefaultEndpoint"/>.</param>
    /// <param name="token">A token for gated repositories, or null.</param>
    /// <param name="handler">The HTTP handler (tests); it must not follow redirects. Null: a
    /// <see cref="SocketsHttpHandler"/> without automatic redirects.</param>
    public HuggingFaceClient(string? endpoint = null, string? token = null, HttpMessageHandler? handler = null)
    {
        Endpoint = new Uri((endpoint ?? ResolveEndpoint()).TrimEnd('/') + "/");
        Token = string.IsNullOrEmpty(token) ? null : token;
        _http = new HttpClient(handler ?? new SocketsHttpHandler
        {
            AllowAutoRedirect = false,
            AutomaticDecompression = DecompressionMethods.None,
            ConnectTimeout = TimeSpan.FromSeconds(30),
        }, disposeHandler: true)
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };
        _http.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("DirectLLM", Version));
    }

    /// <summary>A client of <paramref name="endpoint"/> (null: <c>HF_ENDPOINT</c>, else <see cref="DefaultEndpoint"/>)
    /// with <paramref name="token"/>, else the <c>HF_TOKEN</c> environment variable: what the CLI and the app use.</summary>
    public static HuggingFaceClient FromEnvironment(string? endpoint = null, string? token = null) =>
        new(endpoint, string.IsNullOrEmpty(token) ? Environment.GetEnvironmentVariable(TokenVariable) : token);

    /// <summary><c>HF_ENDPOINT</c> when set, else <see cref="DefaultEndpoint"/>.</summary>
    public static string ResolveEndpoint() => ResolveEndpoint(Environment.GetEnvironmentVariable(EndpointVariable));

    /// <summary><paramref name="variable"/> (the value of <c>HF_ENDPOINT</c>) when set, else <see cref="DefaultEndpoint"/>.</summary>
    internal static string ResolveEndpoint(string? variable) => variable is { Length: > 0 } ? variable : DefaultEndpoint;

    /// <summary>The version in the user agent: <see cref="BuildInfo.Version"/> (no build metadata).</summary>
    public static string Version => BuildInfo.Version;

    public Uri Endpoint { get; }

    public string? Token { get; }

    /// <summary>The files of <paramref name="repo"/> (<c>owner/name</c>) at <paramref name="revision"/> (a branch,
    /// tag or commit), recursively, following the listing's pages.</summary>
    public async Task<IReadOnlyList<HfFile>> ListFilesAsync(string repo, string revision = "main",
        CancellationToken ct = default)
    {
        var files = new List<HfFile>();
        Uri? next = new(Endpoint, $"api/models/{RepoPath(repo)}/tree/{Uri.EscapeDataString(revision)}?recursive=1");
        while (next is not null)
        {
            using HttpResponseMessage response = await SendAsync(next, null, ct).ConfigureAwait(false);
            await EnsureSuccessAsync(response, $"listing {repo}@{revision}", ct).ConfigureAwait(false);
            TreeEntry[] entries = await JsonSerializer.DeserializeAsync(
                    await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false), HfJson.Default.TreeEntryArray, ct)
                .ConfigureAwait(false) ?? [];
            files.AddRange(entries.Where(e => e.Type == "file")
                .Select(e => new HfFile(e.Path, e.Lfs?.Size ?? e.Size, e.Lfs?.Oid)));
            next = NextPage(response);
        }
        return files;
    }

    /// <summary>The commit <paramref name="revision"/> names now and the repository's licence tag (null when it has
    /// none).</summary>
    public async Task<(string Commit, string? License)> GetRevisionAsync(string repo, string revision = "main",
        CancellationToken ct = default)
    {
        using HttpResponseMessage response = await SendAsync(
            new Uri(Endpoint, $"api/models/{RepoPath(repo)}/revision/{Uri.EscapeDataString(revision)}"), null, ct)
            .ConfigureAwait(false);
        await EnsureSuccessAsync(response, $"resolving {repo}@{revision}", ct).ConfigureAwait(false);
        RevisionInfo info = await JsonSerializer.DeserializeAsync(
                await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false), HfJson.Default.RevisionInfo, ct)
            .ConfigureAwait(false) ?? throw new InvalidDataException("empty revision response");
        string commit = info.Sha ?? throw new InvalidDataException($"{repo}@{revision}: the response names no commit");
        string? license = info.Tags?.FirstOrDefault(t => t.StartsWith("license:", StringComparison.Ordinal))?["license:".Length..];
        return (commit, license);
    }

    /// <summary>The download URL of <paramref name="path"/> in <paramref name="repo"/> at
    /// <paramref name="revision"/>.</summary>
    public Uri ResolveUrl(string repo, string revision, string path) =>
        new(Endpoint, $"{RepoPath(repo)}/resolve/{Uri.EscapeDataString(revision)}/" +
                      string.Join('/', path.Split('/').Select(Uri.EscapeDataString)));

    /// <summary>Requests <paramref name="path"/> from byte <paramref name="from"/> (to <paramref name="to"/>
    /// inclusive, or to the end), following redirects; returns the final response with its headers read and the body
    /// not yet (the caller disposes it). Errors are not thrown here: the caller looks at the status (206, 200 when a
    /// server ignores the range, 416 past the end).</summary>
    public Task<HttpResponseMessage> GetFileAsync(string repo, string revision, string path, long from, long? to = null,
        CancellationToken ct = default)
    {
        var range = from > 0 || to is not null ? new RangeHeaderValue(from, to) : null;
        return SendAsync(ResolveUrl(repo, revision, path), range, ct);
    }

    /// <summary>Bytes [<paramref name="from"/>, <paramref name="from"/> + <paramref name="length"/>) of a file (fewer
    /// at its end).</summary>
    public async Task<byte[]> ReadRangeAsync(string repo, string revision, string path, long from, int length,
        CancellationToken ct = default)
    {
        using HttpResponseMessage response = await GetFileAsync(repo, revision, path, from, from + length - 1, ct)
            .ConfigureAwait(false);
        await EnsureSuccessAsync(response, $"reading {repo}/{path}", ct).ConfigureAwait(false);
        byte[] all = await response.Content.ReadAsByteArrayAsync(ct).ConfigureAwait(false);
        if (response.StatusCode == HttpStatusCode.PartialContent)
        {
            return all;
        }
        // 200: the server sent the whole file from byte 0.
        return all.Length <= from ? [] : all.AsSpan((int)from, (int)Math.Min(length, all.Length - from)).ToArray();
    }

    /// <summary>Sends a GET, following up to <see cref="MaxRedirects"/> redirects itself: the token goes only to the
    /// endpoint's host; the range goes everywhere.</summary>
    internal async Task<HttpResponseMessage> SendAsync(Uri uri, RangeHeaderValue? range, CancellationToken ct)
    {
        for (int hop = 0; ; hop++)
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, uri);
            request.Headers.Range = range;
            if (Token is not null && string.Equals(uri.Host, Endpoint.Host, StringComparison.OrdinalIgnoreCase) &&
                uri.Port == Endpoint.Port)
            {
                request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", Token);
            }
            HttpResponseMessage response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
                .ConfigureAwait(false);
            int status = (int)response.StatusCode;
            if (status is 301 or 302 or 303 or 307 or 308 && response.Headers.Location is { } location)
            {
                if (hop >= MaxRedirects)
                {
                    response.Dispose();
                    throw new HuggingFaceException(response.StatusCode, $"too many redirects from {uri}");
                }
                uri = location.IsAbsoluteUri ? location : new Uri(uri, location);
                response.Dispose();
                continue;
            }
            return response;
        }
    }

    /// <summary>Throws a <see cref="HuggingFaceException"/> with the Hub's error message for a failed response,
    /// naming the token when the repository is gated or private.</summary>
    internal async Task EnsureSuccessAsync(HttpResponseMessage response, string what, CancellationToken ct)
    {
        if (response.IsSuccessStatusCode)
        {
            return;
        }
        string message = response.Headers.TryGetValues("X-Error-Message", out IEnumerable<string>? values)
            ? string.Join(" ", values)
            : "";
        if (message.Length == 0)
        {
            try
            {
                string body = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                message = body.Length > 300 ? body[..300] : body;
            }
            catch (HttpRequestException)
            {
            }
        }
        string hint = response.StatusCode is HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden
            ? Token is null
                ? $" (gated or private repository? pass a token with --token or {TokenVariable})"
                : " (the token has no access to this repository)"
            : "";
        throw new HuggingFaceException(response.StatusCode,
            $"{what}: HTTP {(int)response.StatusCode} {response.ReasonPhrase}{(message.Length > 0 ? $": {message.Trim()}" : "")}{hint}");
    }

    private static string RepoPath(string repo)
    {
        string[] parts = repo.Split('/');
        if (parts.Length != 2 || parts.Any(p => p.Length == 0))
        {
            throw new ArgumentException($"'{repo}' is not a repository name (owner/name)", nameof(repo));
        }
        return $"{Uri.EscapeDataString(parts[0])}/{Uri.EscapeDataString(parts[1])}";
    }

    /// <summary>The <c>rel="next"</c> target of the Link header (the listing's next page), or null.</summary>
    private static Uri? NextPage(HttpResponseMessage response)
    {
        if (!response.Headers.TryGetValues("Link", out IEnumerable<string>? links))
        {
            return null;
        }
        foreach (string part in links.SelectMany(l => l.Split(',')))
        {
            string p = part.Trim();
            int open = p.IndexOf('<'), close = p.IndexOf('>');
            if (open >= 0 && close > open && p.Contains("rel=\"next\"", StringComparison.Ordinal))
            {
                return new Uri(p[(open + 1)..close]);
            }
        }
        return null;
    }

    public void Dispose() => _http.Dispose();

    internal sealed record TreeEntry(
        [property: JsonPropertyName("type")] string Type,
        [property: JsonPropertyName("path")] string Path,
        [property: JsonPropertyName("size")] long Size,
        [property: JsonPropertyName("lfs")] LfsInfo? Lfs);

    internal sealed record LfsInfo(
        [property: JsonPropertyName("oid")] string Oid,
        [property: JsonPropertyName("size")] long Size);

    internal sealed record RevisionInfo(
        [property: JsonPropertyName("sha")] string? Sha,
        [property: JsonPropertyName("tags")] string[]? Tags);
}

[JsonSerializable(typeof(HuggingFaceClient.TreeEntry[]), TypeInfoPropertyName = "TreeEntryArray")]
[JsonSerializable(typeof(HuggingFaceClient.RevisionInfo))]
internal sealed partial class HfJson : JsonSerializerContext;
