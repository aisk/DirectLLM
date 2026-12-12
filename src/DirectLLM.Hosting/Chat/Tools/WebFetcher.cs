using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text;

namespace DirectLLM.Hosting.Chat.Tools;

/// <summary>A fetch the tool refuses (a local or private address, a scheme other than http(s), too many redirects):
/// the model is told why.</summary>
public sealed class FetchRefusedException(string message) : Exception(message);

/// <summary>The read-only web fetch of the <c>fetch_url</c> tool (docs/decisions.md, "fetch_url network rules"):
/// HTTP(S) GET only,
/// no cookies, no credentials, no proxy. The connection goes only to addresses checked after DNS resolution (a
/// <see cref="SocketsHttpHandler.ConnectCallback"/>, so DNS rebinding cannot swap them), and redirects are followed by
/// hand and checked again. Loopback, private, carrier-grade NAT, link-local, unique-local, multicast and reserved
/// addresses are refused. At most <see cref="MaxBytes"/> are read and <see cref="Timeout"/> spent; HTML becomes plain
/// text.</summary>
public sealed class WebFetcher : IDisposable
{
    public const int DefaultMaxBytes = 2 * 1024 * 1024;
    public const int MaxRedirects = 5;

    private readonly HttpClient _client;
    private readonly Func<IPAddress, bool> _allow;

    /// <param name="allowAddress">Which addresses may be contacted (null: <see cref="IsPublic"/>); tests widen it to
    /// reach their local server.</param>
    public WebFetcher(Func<IPAddress, bool>? allowAddress = null, int maxBytes = DefaultMaxBytes, TimeSpan? timeout = null)
    {
        _allow = allowAddress ?? IsPublic;
        MaxBytes = maxBytes;
        Timeout = timeout ?? TimeSpan.FromSeconds(15);
        var handler = new SocketsHttpHandler
        {
            AllowAutoRedirect = false,
            UseProxy = false,
            UseCookies = false,
            Credentials = null,
            AutomaticDecompression = DecompressionMethods.All,
            ConnectTimeout = Timeout,
            PooledConnectionLifetime = TimeSpan.FromMinutes(2),
            ConnectCallback = ConnectAsync,
        };
        _client = new HttpClient(handler) { Timeout = System.Threading.Timeout.InfiniteTimeSpan };
        _client.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("DirectLLM", BuildInfo.Version));
        _client.DefaultRequestHeaders.Accept.ParseAdd("text/html,application/xhtml+xml,text/plain,application/json,*/*;q=0.5");
    }

    /// <summary>The fetcher the app's tools share.</summary>
    public static WebFetcher Default => s_default.Value;

    private static readonly Lazy<WebFetcher> s_default = new(() => new WebFetcher());

    public int MaxBytes { get; }
    public TimeSpan Timeout { get; }

    /// <summary>GETs <paramref name="url"/> and returns its final address and its text (HTML reduced to text). Throws
    /// <see cref="FetchRefusedException"/> for what the rules refuse, <see cref="HttpRequestException"/> for network
    /// errors and <see cref="TimeoutException"/> when it takes longer than <see cref="Timeout"/>.</summary>
    public async Task<(Uri Url, string Text)> FetchAsync(string url, CancellationToken ct)
    {
        if (!Uri.TryCreate(url.Trim(), UriKind.Absolute, out Uri? uri))
        {
            throw new FetchRefusedException($"'{url}' is not an absolute URL");
        }
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(Timeout);
        try
        {
            for (int redirects = 0; ; redirects++)
            {
                CheckScheme(uri);
                using var request = new HttpRequestMessage(HttpMethod.Get, uri);
                using HttpResponseMessage response = await SendAsync(request, timeout.Token).ConfigureAwait(false);
                int status = (int)response.StatusCode;
                if (status is 301 or 302 or 303 or 307 or 308 && response.Headers.Location is { } location)
                {
                    if (redirects == MaxRedirects)
                    {
                        throw new FetchRefusedException($"More than {MaxRedirects} redirects");
                    }
                    uri = location.IsAbsoluteUri ? location : new Uri(uri, location);
                    continue;
                }
                string text = await ReadTextAsync(response, timeout.Token).ConfigureAwait(false);
                if (!response.IsSuccessStatusCode)
                {
                    text = $"HTTP {status} {response.ReasonPhrase}\n\n{text}".TrimEnd();
                }
                return (uri, text);
            }
        }
        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
        {
            throw new TimeoutException($"The page did not load within {Timeout.TotalSeconds:0} s");
        }
    }

    private async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        try
        {
            return await _client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        }
        catch (HttpRequestException e) when (Refusal(e) is { } refused)
        {
            throw refused;
        }
    }

    private static FetchRefusedException? Refusal(Exception? e)
    {
        for (; e is not null; e = e.InnerException)
        {
            if (e is FetchRefusedException r)
            {
                return r;
            }
        }
        return null;
    }

    private static void CheckScheme(Uri uri)
    {
        if (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps)
        {
            throw new FetchRefusedException($"Only http and https URLs are fetched, not {uri.Scheme}");
        }
        if (uri.UserInfo.Length > 0)
        {
            throw new FetchRefusedException("URLs with a user name or password are not fetched");
        }
    }

    /// <summary>Resolves the host, refuses it when any of its addresses is not allowed, and connects to the checked
    /// addresses only.</summary>
    private async ValueTask<Stream> ConnectAsync(SocketsHttpConnectionContext context, CancellationToken ct)
    {
        string host = context.DnsEndPoint.Host;
        IPAddress[] addresses = IPAddress.TryParse(host.Trim('[', ']'), out IPAddress? literal)
            ? [literal]
            : await Dns.GetHostAddressesAsync(host, ct).ConfigureAwait(false);
        if (addresses.Length == 0)
        {
            throw new FetchRefusedException($"{host} has no address");
        }
        if (addresses.FirstOrDefault(a => !_allow(a)) is { } refused)
        {
            throw new FetchRefusedException($"{host} is a local or private address ({refused}): only public sites are fetched");
        }
        var socket = new Socket(SocketType.Stream, ProtocolType.Tcp) { NoDelay = true };
        try
        {
            await socket.ConnectAsync(addresses, context.DnsEndPoint.Port, ct).ConfigureAwait(false);
            return new NetworkStream(socket, ownsSocket: true);
        }
        catch
        {
            socket.Dispose();
            throw;
        }
    }

    /// <summary>True for an address on the public Internet: not loopback, private (RFC 1918), carrier-grade NAT,
    /// link-local (the cloud metadata address included), unique-local, site-local, multicast, unspecified or reserved
    /// (an IPv4-mapped or NAT64 IPv6 address is judged by its IPv4 address).</summary>
    public static bool IsPublic(IPAddress address)
    {
        if (address.IsIPv4MappedToIPv6)
        {
            address = address.MapToIPv4();
        }
        if (address.AddressFamily == AddressFamily.InterNetworkV6)
        {
            byte[] b6 = address.GetAddressBytes();
            // NAT64 (64:ff9b::/96): the IPv4 address in the last four bytes.
            if (b6[0] == 0x00 && b6[1] == 0x64 && b6[2] == 0xff && b6[3] == 0x9b && b6[4..12].All(x => x == 0))
            {
                return IsPublic(new IPAddress(b6[12..]));
            }
            return !(IPAddress.IsLoopback(address) || address.Equals(IPAddress.IPv6None) || address.IsIPv6LinkLocal ||
                     address.IsIPv6SiteLocal || address.IsIPv6Multicast || (b6[0] & 0xfe) == 0xfc ||
                     b6[..15].All(x => x == 0));
        }
        byte[] b = address.GetAddressBytes();
        return !(b[0] is 0 or 10 or 127 or >= 224 ||
                 (b[0] == 100 && b[1] is >= 64 and < 128) ||
                 (b[0] == 169 && b[1] == 254) ||
                 (b[0] == 172 && b[1] is >= 16 and < 32) ||
                 (b[0] == 192 && b[1] == 168) ||
                 (b[0] == 192 && b[1] == 0 && b[2] == 0) ||
                 (b[0] == 198 && b[1] is 18 or 19));
    }

    /// <summary>The body as text, at most <see cref="MaxBytes"/> of it: HTML reduced to text, other text as it is,
    /// anything else named but not shown.</summary>
    private async Task<string> ReadTextAsync(HttpResponseMessage response, CancellationToken ct)
    {
        string mediaType = response.Content.Headers.ContentType?.MediaType?.ToLowerInvariant() ?? "";
        bool html = mediaType is "text/html" or "application/xhtml+xml";
        bool text = html || mediaType.Length == 0 || mediaType.StartsWith("text/", StringComparison.Ordinal) ||
                    mediaType.EndsWith("json", StringComparison.Ordinal) || mediaType.EndsWith("xml", StringComparison.Ordinal) ||
                    mediaType is "application/javascript";
        long? length = response.Content.Headers.ContentLength;
        if (!text)
        {
            return length is { } n ? $"Not text ({mediaType}, {n:N0} bytes)" : $"Not text ({mediaType})";
        }
        await using Stream stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var buffer = new MemoryStream();
        byte[] chunk = new byte[64 * 1024];
        bool cut = false;
        while (true)
        {
            int read = await stream.ReadAsync(chunk, ct).ConfigureAwait(false);
            if (read == 0)
            {
                break;
            }
            int keep = (int)Math.Min(read, MaxBytes - buffer.Length);
            buffer.Write(chunk, 0, keep);
            if (buffer.Length >= MaxBytes)
            {
                cut = true;
                break;
            }
        }
        Encoding encoding = Encoding.UTF8;
        if (response.Content.Headers.ContentType?.CharSet is { Length: > 0 } charset)
        {
            try
            {
                encoding = Encoding.GetEncoding(charset.Trim('"'));
            }
            catch (ArgumentException)
            {
            }
        }
        string body = encoding.GetString(buffer.GetBuffer(), 0, (int)buffer.Length);
        if (html || (mediaType.Length == 0 && body.TrimStart().StartsWith('<')))
        {
            body = HtmlText.ToText(body);
        }
        return cut ? body + $"\n[only the first {MaxBytes:N0} bytes of the page were read]" : body;
    }

    public void Dispose() => _client.Dispose();
}
