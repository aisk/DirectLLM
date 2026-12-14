using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Hosting.Chat;

/// <summary>Where a chat turn's tokens come from: the model's session (<see cref="SessionGenerator"/>), or a test's
/// script (the server tests' <c>ScriptedGenerator</c>).</summary>
internal interface ITokenGenerator
{
    BpeTokenizer Tokenizer { get; }

    /// <summary>The statistics of the last <see cref="GenerateAsync"/>.</summary>
    GenerationStats LastStats { get; }

    /// <summary>Forgets the cached prompt (cache_prompt false, /clear).</summary>
    void Clear();

    IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions options,
        CancellationToken ct);
}

/// <summary>Generation on a session: the loaded model's (the server and the app), or the CLI's.</summary>
internal sealed class SessionGenerator(Session session) : ITokenGenerator
{
    public BpeTokenizer Tokenizer => session.Engine.Tokenizer;
    public GenerationStats LastStats => session.LastStats;
    public void Clear() => session.Clear();

    public IAsyncEnumerable<TokenPiece> GenerateAsync(IReadOnlyList<int> prompt, SamplingOptions sampling, GenerationOptions options,
        CancellationToken ct) => session.GenerateAsync(prompt, sampling, options, ct);
}
