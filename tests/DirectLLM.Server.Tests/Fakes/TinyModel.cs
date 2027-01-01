using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Server.Tests.Fakes;

/// <summary>A tiny Qwen3 GGUF written by the tests themselves, so the server tests need no downloaded model: a
/// byte-level vocabulary (the 256 bytes, no merges) plus Qwen3's chat and tool tags, and one F32 layer of random
/// weights. Its engine gives the server a real tokenizer, chat template, presets and context; what it generates comes
/// from <see cref="ScriptedGenerator"/>, not from these weights.</summary>
internal static class TinyModel
{
    /// <summary>The special tokens after the 256 bytes, with their llama.cpp token types (3 control, 4 user-defined).</summary>
    private static readonly (string Text, int Type)[] Specials =
    [
        ("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3),
        ("<think>", 4), ("</think>", 4), ("<tool_call>", 4), ("</tool_call>", 4), ("<tool_response>", 4), ("</tool_response>", 4),
    ];

    /// <summary>Muse Glimmer's message marks, for <see cref="MuseTokens"/>.</summary>
    private static readonly (string Text, int Type)[] MuseSpecials =
        [("<|begin_of_text|>", 3), ("<|start|>", 3), ("<|message|>", 3), ("<|eom|>", 3), ("<|eot|>", 3)];

    private const int Embd = 64, Heads = 2, HeadDim = 32, Ff = 64;

    /// <summary>The context the engines are loaded with.</summary>
    public const int Context = 2048;

    /// <summary>A Qwen3 template (JSON tool calls).</summary>
    public static Engine Qwen3 => s_qwen3.Value;

    /// <summary>A Qwen3 model shipped with Qwen3.5's template flavour (the generation prompt opens the think block;
    /// XML tool calls).</summary>
    public static Engine Qwen35Flavour => s_qwen35.Value;

    /// <summary>The Qwen3 model with Muse Glimmer's message marks in its vocabulary: turns are built with that
    /// template given (<see cref="ChatTurnBuilder.Build"/>).</summary>
    public static Engine MuseTokens => s_muse.Value;

    private static readonly Lazy<Engine> s_muse = new(() =>
    {
        Engine engine = Load("tiny-qwen3-muse-tokens", "{# <|im_start|> <|im_end|> #}", context: 8192, specials: [.. Specials, .. MuseSpecials]);
        engine.Tokenizer.AddEog("<|eot|>");
        return engine;
    });

    private static readonly Lazy<Engine> s_qwen3 = new(() => Load("tiny-qwen3", "{# <|im_start|> <|im_end|> #}"));

    private static readonly Lazy<Engine> s_qwen35 = new(() =>
        Load("tiny-qwen3-qwen35-template", "{# <|im_start|> <|im_end|> enable_thinking is defined and enable_thinking is true #}"));

    /// <summary>Writes the model (once per content) and loads it on the CPU. The engine lives for the test process.</summary>
    private static Engine Load(string name, string template, int context = Context, (string Text, int Type)[]? specials = null,
        int headDim = HeadDim)
    {
        byte[] bytes = Build(name, template, Math.Max(4096, context), specials ?? Specials, headDim);
        string dir = Path.Combine(Path.GetTempPath(), "dllm-server-tests");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, $"{name}-{Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes))[..12]}.gguf");
        if (!File.Exists(path))
        {
            string tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            File.WriteAllBytes(tmp, bytes);
            try
            {
                File.Move(tmp, path);
            }
            catch (IOException) when (File.Exists(path))
            {
                File.Delete(tmp); // another test process wrote the same file
            }
        }
        return Engine.Load(path, new EngineOptions { Context = context, Device = ComputeDevice.Cpu, Log = _ => { } });
    }

    /// <summary>A new engine over the Qwen3 file, the caller's to dispose (a <see cref="Hosting.EngineHost"/>'s
    /// loader).</summary>
    public static Engine LoadQwen3() =>
        Engine.Load(Qwen3.File.Path, new EngineOptions { Context = Context, Device = ComputeDevice.Cpu, Log = _ => { } });

    /// <summary>The Qwen3 model trained (so to speak) for 131072 tokens and loaded with that context: room for a
    /// recorded agent prompt, which this vocabulary spells in about one token a byte.</summary>
    public static Engine Qwen3LongContext => s_long.Value;

    private const int LongContext = 131072;

    private static readonly Lazy<Engine> s_long = new(() => Load("tiny-qwen3-long", "{# <|im_start|> <|im_end|> #}", LongContext));

    /// <summary>A new engine over the file of <see cref="Qwen35Flavour"/>, the caller's to dispose.</summary>
    public static Engine LoadQwen35Flavour() =>
        Engine.Load(Qwen35Flavour.File.Path, new EngineOptions { Context = Context, Device = ComputeDevice.Cpu, Log = _ => { } });

    /// <summary>The Qwen3 model with heads of 64 values, the smallest the KV type q8 takes.</summary>
    public static Engine Qwen3HeadDim64 => s_wide.Value;

    private static readonly Lazy<Engine> s_wide = new(() => Load("tiny-qwen3-hd64", "{# <|im_start|> <|im_end|> #}", headDim: 64));

    /// <summary>A new engine over the file of <see cref="Qwen3HeadDim64"/>, the caller's to dispose.</summary>
    public static Engine LoadQwen3HeadDim64(KvType kv) =>
        Engine.Load(Qwen3HeadDim64.File.Path, new EngineOptions { Context = Context, Device = ComputeDevice.Cpu, KvType = kv, Log = _ => { } });

    private static byte[] Build(string name, string template, int contextLength, (string Text, int Type)[] specials, int headDim)
    {
        var tokens = new List<string>();
        var types = new List<int>();
        for (int b = 0; b < 256; b++)
        {
            tokens.Add(ByteLevel.Encode((byte)b).ToString());
            types.Add(1);
        }
        foreach ((string text, int type) in specials)
        {
            tokens.Add(text);
            types.Add(type);
        }
        int vocab = tokens.Count;
        int imEnd = tokens.IndexOf("<|im_end|>"), endOfText = tokens.IndexOf("<|endoftext|>");

        var w = new GgufBuilder("qwen3", name);
        w.Add("qwen3.block_count", 1);
        w.Add("qwen3.context_length", contextLength);
        w.Add("qwen3.embedding_length", Embd);
        w.Add("qwen3.feed_forward_length", Ff);
        w.Add("qwen3.attention.head_count", Heads);
        w.Add("qwen3.attention.head_count_kv", Heads);
        w.Add("qwen3.attention.key_length", headDim);
        w.Add("qwen3.attention.value_length", headDim);
        w.Add("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
        w.Add("qwen3.rope.freq_base", 1000000f);
        w.Add("tokenizer.ggml.model", "gpt2");
        w.Add("tokenizer.ggml.pre", "qwen2");
        w.Add("tokenizer.ggml.tokens", tokens.ToArray());
        w.Add("tokenizer.ggml.token_type", types.ToArray());
        w.Add("tokenizer.ggml.merges", Array.Empty<string>());
        w.Add("tokenizer.ggml.eos_token_id", imEnd);
        w.Add("tokenizer.ggml.padding_token_id", endOfText);
        w.Add("tokenizer.ggml.add_bos_token", false);
        w.Add("tokenizer.chat_template", template);

        var rng = new Random(1);
        void Random(string tensor, long[] dims) => w.F32(tensor, dims, _ => (float)(rng.NextDouble() - 0.5) * 0.2f);
        void Ones(string tensor, long[] dims) => w.F32(tensor, dims, _ => 1f);
        Random("token_embd.weight", [Embd, vocab]);
        Ones("output_norm.weight", [Embd]);
        Random("output.weight", [Embd, vocab]);
        Ones("blk.0.attn_norm.weight", [Embd]);
        Random("blk.0.attn_q.weight", [Embd, Heads * headDim]);
        Random("blk.0.attn_k.weight", [Embd, Heads * headDim]);
        Random("blk.0.attn_v.weight", [Embd, Heads * headDim]);
        Random("blk.0.attn_output.weight", [Heads * headDim, Embd]);
        Ones("blk.0.attn_q_norm.weight", [headDim]);
        Ones("blk.0.attn_k_norm.weight", [headDim]);
        Ones("blk.0.ffn_norm.weight", [Embd]);
        Random("blk.0.ffn_gate.weight", [Embd, Ff]);
        Random("blk.0.ffn_up.weight", [Embd, Ff]);
        Random("blk.0.ffn_down.weight", [Ff, Embd]);
        return w.ToArray();
    }
}
