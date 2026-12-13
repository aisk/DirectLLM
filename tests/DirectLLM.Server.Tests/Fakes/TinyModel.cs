using System.Text;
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

    private const int Embd = 64, Heads = 2, HeadDim = 32, Ff = 64;

    /// <summary>The context the engines are loaded with.</summary>
    public const int Context = 2048;

    /// <summary>A Qwen3 template (JSON tool calls).</summary>
    public static Engine Qwen3 => s_qwen3.Value;

    /// <summary>A Qwen3 model shipped with Qwen3.5's template flavour (the generation prompt opens the think block;
    /// XML tool calls).</summary>
    public static Engine Qwen35Flavour => s_qwen35.Value;

    private static readonly Lazy<Engine> s_qwen3 = new(() => Load("tiny-qwen3", "{# <|im_start|> <|im_end|> #}"));

    private static readonly Lazy<Engine> s_qwen35 = new(() =>
        Load("tiny-qwen3-qwen35-template", "{# <|im_start|> <|im_end|> enable_thinking is defined and enable_thinking is true #}"));

    /// <summary>Writes the model (once per content) and loads it on the CPU. The engine lives for the test process.</summary>
    private static Engine Load(string name, string template, int context = Context)
    {
        byte[] bytes = Build(name, template, Math.Max(4096, context));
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

    private static byte[] Build(string name, string template, int contextLength)
    {
        var tokens = new List<string>();
        var types = new List<int>();
        for (int b = 0; b < 256; b++)
        {
            tokens.Add(ByteLevel.Encode((byte)b).ToString());
            types.Add(1);
        }
        foreach ((string text, int type) in Specials)
        {
            tokens.Add(text);
            types.Add(type);
        }
        int vocab = tokens.Count;
        int imEnd = tokens.IndexOf("<|im_end|>"), endOfText = tokens.IndexOf("<|endoftext|>");

        var w = new GgufWriter();
        w.String("general.architecture", "qwen3");
        w.String("general.name", name);
        w.UInt32("qwen3.block_count", 1);
        w.UInt32("qwen3.context_length", (uint)contextLength);
        w.UInt32("qwen3.embedding_length", Embd);
        w.UInt32("qwen3.feed_forward_length", Ff);
        w.UInt32("qwen3.attention.head_count", Heads);
        w.UInt32("qwen3.attention.head_count_kv", Heads);
        w.UInt32("qwen3.attention.key_length", HeadDim);
        w.UInt32("qwen3.attention.value_length", HeadDim);
        w.Float32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
        w.Float32("qwen3.rope.freq_base", 1000000f);
        w.String("tokenizer.ggml.model", "gpt2");
        w.String("tokenizer.ggml.pre", "qwen2");
        w.Strings("tokenizer.ggml.tokens", tokens);
        w.Int32s("tokenizer.ggml.token_type", types);
        w.Strings("tokenizer.ggml.merges", []);
        w.UInt32("tokenizer.ggml.eos_token_id", (uint)imEnd);
        w.UInt32("tokenizer.ggml.padding_token_id", (uint)endOfText);
        w.Bool("tokenizer.ggml.add_bos_token", false);
        w.String("tokenizer.chat_template", template);

        var rng = new Random(1);
        float[] Random(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() - 0.5) * 0.2f).ToArray();
        float[] Ones(int n) => Enumerable.Repeat(1f, n).ToArray();
        w.Tensor("token_embd.weight", [Embd, vocab], Random(Embd * vocab));
        w.Tensor("output_norm.weight", [Embd], Ones(Embd));
        w.Tensor("output.weight", [Embd, vocab], Random(Embd * vocab));
        w.Tensor("blk.0.attn_norm.weight", [Embd], Ones(Embd));
        w.Tensor("blk.0.attn_q.weight", [Embd, Heads * HeadDim], Random(Embd * Heads * HeadDim));
        w.Tensor("blk.0.attn_k.weight", [Embd, Heads * HeadDim], Random(Embd * Heads * HeadDim));
        w.Tensor("blk.0.attn_v.weight", [Embd, Heads * HeadDim], Random(Embd * Heads * HeadDim));
        w.Tensor("blk.0.attn_output.weight", [Heads * HeadDim, Embd], Random(Heads * HeadDim * Embd));
        w.Tensor("blk.0.attn_q_norm.weight", [HeadDim], Ones(HeadDim));
        w.Tensor("blk.0.attn_k_norm.weight", [HeadDim], Ones(HeadDim));
        w.Tensor("blk.0.ffn_norm.weight", [Embd], Ones(Embd));
        w.Tensor("blk.0.ffn_gate.weight", [Embd, Ff], Random(Embd * Ff));
        w.Tensor("blk.0.ffn_up.weight", [Embd, Ff], Random(Embd * Ff));
        w.Tensor("blk.0.ffn_down.weight", [Ff, Embd], Random(Ff * Embd));
        return w.ToArray();
    }

    /// <summary>A minimal GGUF v3 writer: scalar, string and array metadata, F32 tensors.</summary>
    private sealed class GgufWriter
    {
        private const int Alignment = 32;
        private readonly MemoryStream _kv = new();
        private readonly BinaryWriter _k;
        private int _kvCount;
        private readonly List<(string Name, long[] Dims, float[] Data)> _tensors = [];

        public GgufWriter() => _k = new BinaryWriter(_kv, Encoding.UTF8);

        private void Key(string key, int type)
        {
            Str(_k, key);
            _k.Write(type);
            _kvCount++;
        }

        private static void Str(BinaryWriter w, string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            w.Write((ulong)b.Length);
            w.Write(b);
        }

        public void String(string key, string value)
        {
            Key(key, 8);
            Str(_k, value);
        }

        public void UInt32(string key, uint value)
        {
            Key(key, 4);
            _k.Write(value);
        }

        public void Float32(string key, float value)
        {
            Key(key, 6);
            _k.Write(value);
        }

        public void Bool(string key, bool value)
        {
            Key(key, 7);
            _k.Write((byte)(value ? 1 : 0));
        }

        public void Strings(string key, IReadOnlyList<string> values)
        {
            Key(key, 9);
            _k.Write(8);
            _k.Write((ulong)values.Count);
            foreach (string v in values)
            {
                Str(_k, v);
            }
        }

        public void Int32s(string key, IReadOnlyList<int> values)
        {
            Key(key, 9);
            _k.Write(5);
            _k.Write((ulong)values.Count);
            foreach (int v in values)
            {
                _k.Write(v);
            }
        }

        public void Tensor(string name, long[] dims, float[] data) => _tensors.Add((name, dims, data));

        private static long Align(long v) => (v + Alignment - 1) / Alignment * Alignment;

        public byte[] ToArray()
        {
            var ms = new MemoryStream();
            var w = new BinaryWriter(ms, Encoding.UTF8);
            w.Write(0x46554747u);
            w.Write(3u);
            w.Write((ulong)_tensors.Count);
            w.Write((ulong)_kvCount);
            _k.Flush();
            w.Write(_kv.ToArray());
            long offset = 0;
            foreach ((string name, long[] dims, float[] data) in _tensors)
            {
                Str(w, name);
                w.Write((uint)dims.Length);
                foreach (long d in dims)
                {
                    w.Write((ulong)d);
                }
                w.Write(0); // F32
                w.Write((ulong)offset);
                offset = Align(offset + data.Length * 4L);
            }
            w.Flush();
            ms.SetLength(Align(ms.Length));
            ms.Position = ms.Length;
            long start = ms.Position;
            offset = 0;
            foreach ((_, _, float[] data) in _tensors)
            {
                ms.Position = start + offset;
                foreach (float f in data)
                {
                    w.Write(f);
                }
                w.Flush();
                offset = Align(offset + data.Length * 4L);
            }
            ms.SetLength(start + offset);
            return ms.ToArray();
        }
    }
}
