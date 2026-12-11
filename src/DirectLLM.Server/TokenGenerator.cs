using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server;

/// <summary>Where a request's tokens come from: the model's session (<see cref="SessionGenerator"/>), or a test's
/// script (<see cref="DirectLlmServer.Generator"/>).</summary>
internal interface ITokenGenerator
{
    BpeTokenizer Tokenizer { get; }

    /// <summary>The statistics of the last <see cref="GenerateAsync"/>.</summary>
    GenerationStats LastStats { get; }

    /// <summary>Forgets the cached prompt (cache_prompt false).</summary>
    void Clear();

    IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions options,
        CancellationToken ct);
}

/// <summary>Generation on the loaded model's session.</summary>
internal sealed class SessionGenerator(Session session) : ITokenGenerator
{
    public BpeTokenizer Tokenizer => session.Engine.Tokenizer;
    public GenerationStats LastStats => session.LastStats;
    public void Clear() => session.Clear();

    public IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions options,
        CancellationToken ct) => session.GenerateAsync(prompt, sampling, options, ct);
}
