using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

public sealed record EngineOptions
{
    /// <summary>KV cache capacity per session, in tokens (clamped to the model's training context).</summary>
    public int ContextSize { get; init; } = 4096;

    /// <summary>CPU worker threads; 0 = physical cores.</summary>
    public int Threads { get; init; }

    /// <summary>Tokens per forward step during prefill.</summary>
    public int BatchSize { get; init; } = 256;

    /// <summary>Receives warnings (e.g. a chat template that does not look like ChatML). Defaults to stderr.</summary>
    public Action<string>? Log { get; init; }
}

/// <summary>A loaded model: the memory-mapped GGUF, its tokenizer and the forward driver.
/// Sessions (each with its own KV cache) are created from it; one session runs at a time.</summary>
public sealed class Engine : IDisposable
{
    public GgufFile File { get; }
    public ModelConfig Config { get; }
    public BpeTokenizer Tokenizer { get; }
    public Transformer Model { get; }
    public EngineOptions Options { get; }
    public string? ChatTemplateSource { get; }
    public bool ChatTemplateIsChatMl { get; }
    public int ContextSize { get; }
    public int Threads { get; }

    private Engine(string path, EngineOptions options)
    {
        Options = options;
        Action<string> log = options.Log ?? (s => Console.Error.WriteLine(s));
        File = GgufFile.Open(path);
        try
        {
            Config = ModelConfig.FromGguf(File);
            Tokenizer = BpeTokenizer.FromGguf(File);
            ChatTemplateSource = File.GetStringOrDefault("tokenizer.chat_template");
            ChatTemplateIsChatMl = ChatTemplate.LooksLikeChatMl(ChatTemplateSource);
            if (!ChatTemplateIsChatMl)
            {
                log("warning: tokenizer.chat_template does not look like ChatML; chat uses ChatML anyway");
            }
            ContextSize = Math.Clamp(options.ContextSize, 16, Config.ContextLength);
            Threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
            Model = CpuModel.Create(File, Config, Threads, options.BatchSize);
        }
        catch
        {
            File.Dispose();
            throw;
        }
    }

    public static Engine Load(string path, EngineOptions? options = null) => new(path, options ?? new EngineOptions());

    public Session CreateSession() => new(this);

    public void Dispose()
    {
        Model?.Dispose();
        File.Dispose();
    }
}
