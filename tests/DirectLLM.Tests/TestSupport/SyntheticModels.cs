using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Quant;
using DirectLLM.Tokenizer;

namespace DirectLLM.TestSupport;

/// <summary>Tiny GGUF models with random weights that the tests write themselves, for the tests that need a model of
/// some shape but not trained weights: the expert store and cache, the per-type kernels, loading and decoding each
/// family. No download, no Python and no script: the first test that asks for one writes it (in well under a second)
/// to <see cref="Directory"/>, so a fresh clone and CI have them too.
///
/// Every model has n_embd 256 and 64-wide heads (the GPU kernels' row granularity is 256 for the K and IQ types), a
/// byte-level vocabulary of the 256 GPT-2 byte tokens and the chat templates' special tokens (no merges: text
/// encodes byte by byte), and weights from <see cref="QuantRandom.Weights"/>: valid blocks of every type, fixed
/// seeds, so a file is the same on every machine. The outputs are meaningless text.</summary>
internal static class SyntheticModels
{
    public const int Embd = 256;
    public const int HeadDim = 64;
    public const int Heads = 4;
    public const int KvHeads = 2;

    /// <summary>Qwen3 dense (<c>qwen3</c>): 2 layers, FF 512, Q8_0 matrices, the output head tied to the
    /// embedding.</summary>
    public static string Qwen3 => Get("synthetic-qwen3.gguf", () => Dense("qwen3", 2, 512, _ => GgmlType.Q8_0, 1));

    /// <summary>Qwen3 dense with every matrix of its own type, cycling through every type the CPU dequantizes
    /// (<see cref="QuantMixTypes"/>, so a new type lands here by itself): F32, F16, BF16, the legacy, K and IQ
    /// quants and MXFP4. FF 256, so every matrix is 256 wide; ceil(types / 7) layers.</summary>
    public static string Qwen3QuantMix => Get("synthetic-qwen3-quantmix.gguf", () =>
        Dense("qwen3", (QuantMixTypes.Count + 6) / 7, 256, slot => QuantMixTypes[slot % QuantMixTypes.Count], 2));

    /// <summary>Qwen3 dense in BF16 wherever a float tensor can be: the matrices, the token embedding (and so the tied
    /// output head) and the norms; 2 layers, FF 512.</summary>
    public static string Qwen3Bf16 => Get("synthetic-qwen3-bf16.gguf", Qwen3Bf16File);

    /// <summary><see cref="Qwen3Bf16"/> with every BF16 tensor widened to F32: the same values exactly.</summary>
    public static string Qwen3Bf16AsF32 => Get("synthetic-qwen3-bf16-as-f32.gguf",
        () => Qwen3Bf16File().Retype(GgmlType.F32, (_, t) => t == GgmlType.BF16));

    private static GgufBuilder Qwen3Bf16File() =>
        Dense("qwen3", 2, 512, _ => GgmlType.BF16, 9, embedding: GgmlType.BF16).Retype(GgmlType.BF16, (_, _) => true);

    /// <summary>Qwen2 (<c>qwen2</c>): q/k/v biases, no QK norm, a separate output head.</summary>
    public static string Qwen2 => Get("synthetic-qwen2.gguf", () => Dense("qwen2", 2, 512, _ => GgmlType.Q8_0, 3));

    /// <summary>Llama 3 (<c>llama</c>): interleaved RoPE with rope_freqs factors, the llama-bpe pre-tokenizer with
    /// BOS.</summary>
    public static string Llama => Get("synthetic-llama.gguf", () => Dense("llama", 2, 512, _ => GgmlType.Q8_0, 4));

    /// <summary>Granite 4 (<c>granite</c>): Llama's graph with attention.scale 1/64. Trained for 256K, for the tests of
    /// long automatic contexts.</summary>
    public static string Granite => Get("synthetic-granite.gguf", () => Dense("granite", 2, 512, _ => GgmlType.Q8_0, 5));

    /// <summary>Qwen3 dense in the shape the GPU's grouped attention kernel takes (attn_group.hlsl: head_dim 128, 4
    /// query heads per KV head): 8 heads over 2 KV heads of 128, 2 layers, FF 512, Q8_0.</summary>
    public static string Qwen3Grouped => Get("synthetic-qwen3-grouped.gguf", () => Qwen3Groups(4));

    /// <summary><see cref="Qwen3Grouped"/> with 8 query heads per KV head.</summary>
    public static string Qwen3GroupsOf8 => Get("synthetic-qwen3-grouped8.gguf", () => Qwen3Groups(8));

    /// <summary><see cref="Qwen3Grouped"/> with 16 query heads per KV head.</summary>
    public static string Qwen3GroupsOf16 => Get("synthetic-qwen3-grouped16.gguf", () => Qwen3Groups(16));

    private static GgufBuilder Qwen3Groups(int group) =>
        Dense("qwen3", 2, 512, _ => GgmlType.Q8_0, 8, heads: group * KvHeads, headDim: 128);

    /// <summary>Qwen3 MoE (<c>qwen3moe</c>), shaped like Qwen3-30B-A3B in small: <see cref="MoeLayers"/> layers of
    /// <see cref="MoeExperts"/> experts, top-8, expert FF 256; Q4_K gate/up experts and Q6_K (odd layers) or Q4_K
    /// (even layers) down experts, as the Q4_K_M file alternates them; Q8_0 attention, F32 router.</summary>
    public static string Qwen3Moe => Get("synthetic-qwen3moe.gguf", () => Qwen3MoeFile(MoeExperts));

    /// <summary><see cref="Qwen3Moe"/> with 4 layers of 8 experts, all of them used: no rounding flips a route, so two devices stay as
    /// near as on a dense model.</summary>
    public static string Qwen3MoeEvery => Get("synthetic-qwen3moe-every.gguf", () => Qwen3MoeFile(8, layers: 4));

    /// <summary>Qwen3.5 MoE (<c>qwen35moe</c>), shaped like Qwen3.5-35B-A3B in small: 4 layers (3 Gated DeltaNet, 1
    /// gated full attention with partial M-RoPE), 32 experts top-4 with Q4_K gate/up and Q5_K down, a Q8_0 shared
    /// expert with its sigmoid gate, post_attention_norm before the FFN.</summary>
    public static string Qwen35Moe => Get("synthetic-qwen35moe.gguf", () => Qwen35MoeFile(32));

    /// <summary><see cref="Qwen35Moe"/> with 4 experts, all of them used (<see cref="Qwen3MoeEvery"/>).</summary>
    public static string Qwen35MoeEvery => Get("synthetic-qwen35moe-every.gguf", () => Qwen35MoeFile(4));

    /// <summary>A model with its weights widened to F32, the same values: the CPU rounds the activations of quantized
    /// matrices to int8, which moves the logits of a random model by 2e-2 to 0.25, and those of these not.</summary>
    public static string Widened(string model) => Get($"synthetic-{model}-widened.gguf", () => (model switch
    {
        "qwen3" => Dense("qwen3", 2, 512, _ => GgmlType.Q8_0, 1),
        "granite" => Dense("granite", 2, 512, _ => GgmlType.Q8_0, 5),
        "qwen3-grouped" => Dense("qwen3", 2, 512, _ => GgmlType.Q8_0, 8, heads: 8, headDim: 128),
        "qwen3moe-every" => Qwen3MoeFile(8, layers: 4),
        "qwen35moe-every" => Qwen35MoeFile(4),
        _ => throw new ArgumentException(model),
    }).Retype(GgmlType.F32, (_, t) => t != GgmlType.F32));

    /// <summary>Muse Glimmer (<c>muse-glimmer</c>), Q4_K matrices: 8 layers, every fourth full and without RoPE, the
    /// others with a window of <see cref="MuseWindow"/>; FF 512. See <see cref="MuseFile"/> for the scales.</summary>
    public static string MuseGlimmer => Get("synthetic-muse-glimmer.gguf",
        () => MuseFile(8, Heads, HeadDim, MuseWindow, 12));

    /// <summary>Muse Glimmer in the real model's attention shape: 32 heads of 128 over 2 KV heads, 4 layers, a window
    /// of <see cref="MuseGroupedWindow"/>.</summary>
    public static string MuseGlimmerGrouped => Get("synthetic-muse-glimmer-grouped.gguf",
        () => MuseFile(4, 32, 128, MuseGroupedWindow, 11));

    /// <summary><see cref="MuseGlimmer"/> and <see cref="MuseGlimmerGrouped"/> with the same weights in F32: no engine
    /// rounds the activations to int8 there, so what is left between two of them is far smaller.</summary>
    public static string MuseGlimmerF32 => Get("synthetic-muse-glimmer-f32.gguf",
        () => MuseFile(8, Heads, HeadDim, MuseWindow, 12, floats: true));

    public static string MuseGlimmerGroupedF32 => Get("synthetic-muse-glimmer-grouped-f32.gguf",
        () => MuseFile(4, 32, 128, MuseGroupedWindow, 11, floats: true));

    public const int MuseWindow = 16;
    public const int MuseGroupedWindow = 48;

    /// <summary>Layers of one of the four Muse Glimmer models, by its name in <see cref="All"/>.</summary>
    public static int MuseLayers(string model) => model.StartsWith("muse-glimmer-grouped", StringComparison.Ordinal) ? 4 : 8;

    public const int MoeLayers = 8;
    public const int MoeExperts = 64;

    /// <summary>Scale of attn_norm: the random q and k projections are large, and at full scale the attention
    /// softmax of the families without QK norm is so sharp that rounding flips it on some rows.</summary>
    private const float AttnNormScale = 0.1f;

    /// <summary>The types of <see cref="Qwen3QuantMix"/>: every known type the CPU dequantizes, in enum order.</summary>
    public static IReadOnlyList<GgmlType> QuantMixTypes { get; } =
        Enum.GetValues<GgmlType>().Where(t => GgmlTypeInfo.IsKnown(t) && Dequant.IsSupported(t)).ToArray();

    /// <summary>Where the files are written: a folder per test process under %TEMP%\dllm-synthetic
    /// (DLLM_SYNTHETIC_DIR overrides the parent), deleted when the process exits.</summary>
    public static string Directory => s_directory.Value;

    /// <summary>Every synthetic model, by name, for the tests that cover them all.</summary>
    public static IReadOnlyDictionary<string, Func<string>> All { get; } = new Dictionary<string, Func<string>>
    {
        ["qwen3"] = () => Qwen3,
        ["qwen3-quantmix"] = () => Qwen3QuantMix,
        ["qwen3-bf16"] = () => Qwen3Bf16,
        ["qwen2"] = () => Qwen2,
        ["llama"] = () => Llama,
        ["granite"] = () => Granite,
        ["qwen3-grouped"] = () => Qwen3Grouped,
        ["qwen3moe"] = () => Qwen3Moe,
        ["qwen35moe"] = () => Qwen35Moe,
        ["muse-glimmer"] = () => MuseGlimmer,
        ["muse-glimmer-grouped"] = () => MuseGlimmerGrouped,
        ["muse-glimmer-f32"] = () => MuseGlimmerF32,
        ["muse-glimmer-grouped-f32"] = () => MuseGlimmerGroupedF32,
    };

    private static readonly Lazy<string> s_directory = new(CreateDirectory);
    private static readonly ConcurrentDictionary<string, Lazy<string>> s_files = new();

    private static string Get(string name, Func<GgufBuilder> build) =>
        s_files.GetOrAdd(name, n => new Lazy<string>(() => Write(n, build))).Value;

    private static string Write(string name, Func<GgufBuilder> build)
    {
        string path = Path.Combine(Directory, name);
        build().Write(path);
        return path;
    }

    /// <summary>This process's folder. Each test process writes its own files (a second at most), so test runs of
    /// different builds, such as two worktrees at once, never share a file; the folders of processes that have exited
    /// are deleted.</summary>
    private static string CreateDirectory()
    {
        string parent = Environment.GetEnvironmentVariable("DLLM_SYNTHETIC_DIR") is { Length: > 0 } dir
            ? dir
            : Path.Combine(Path.GetTempPath(), "dllm-synthetic");
        System.IO.Directory.CreateDirectory(parent);
        foreach (string old in System.IO.Directory.EnumerateDirectories(parent))
        {
            if (!IsAlive(Path.GetFileName(old)))
            {
                TryDelete(old);
            }
        }
        using Process self = Process.GetCurrentProcess();
        string path = Path.Combine(parent, FolderName(self));
        System.IO.Directory.CreateDirectory(path);
        // A model still mapped at exit stays: the next run deletes it.
        AppDomain.CurrentDomain.ProcessExit += (_, _) => TryDelete(path);
        return path;
    }

    private static void TryDelete(string folder)
    {
        try
        {
            System.IO.Directory.Delete(folder, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    /// <summary>pid-starttime, so a reused pid does not keep a dead process's folder.</summary>
    private static string FolderName(Process p) => $"{p.Id}-{p.StartTime.ToUniversalTime().Ticks}";

    private static bool IsAlive(string folder)
    {
        int dash = folder.IndexOf('-');
        if (dash < 0 || !int.TryParse(folder.AsSpan(0, dash), out int pid))
        {
            return false;
        }
        try
        {
            using Process p = Process.GetProcessById(pid);
            return FolderName(p) == folder;
        }
        catch (ArgumentException)
        {
            return false; // exited
        }
        catch (InvalidOperationException)
        {
            return false;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return true; // not ours to inspect: leave it
        }
    }

    // ------------------------------------------------------------------ families

    /// <summary>A dense model of <paramref name="arch"/>: <paramref name="layers"/> layers of FF <paramref name="ff"/>,
    /// matrix j of layer l (q, k, v, output, gate, up, down) of type <paramref name="type"/>(7 l + j).</summary>
    private static GgufBuilder Dense(string arch, int layers, int ff, Func<int, GgmlType> type, int seed,
        int heads = Heads, int headDim = HeadDim, GgmlType embedding = GgmlType.Q8_0)
    {
        var rng = new Random(seed);
        var b = new GgufBuilder(arch, $"Synthetic {arch}");
        string tokenizerPre = arch switch
        {
            "llama" => "llama-bpe",
            "granite" => "granite-docling",
            _ => "qwen2",
        };
        Common(b, arch, layers, heads * headDim, headDim, context: arch == "granite" ? 262144 : 4096);
        b.Add($"{arch}.feed_forward_length", ff);
        if (arch == "granite")
        {
            b.Add($"{arch}.attention.scale", 1f / 64);
        }
        Vocabulary(b, tokenizerPre, addBos: arch is "llama" or "granite");
        int vocab = b.VocabSize;
        b.Tensor("token_embd.weight", embedding, Embd, vocab, rng);
        b.Norm("output_norm.weight", Embd, rng);
        if (arch != "qwen3")
        {
            b.Tensor("output.weight", GgmlType.Q6_K, Embd, vocab, rng);
        }
        if (arch == "llama")
        {
            // Llama 3's factors: 1 for the high frequencies, up to 8 for the low ones.
            b.F32("rope_freqs.weight", [headDim / 2], i => i < headDim / 4 ? 1f : 1f + 7f * (i - headDim / 4) / (headDim / 4));
        }
        int qd = heads * headDim, kvd = KvHeads * headDim;
        for (int l = 0; l < layers; l++)
        {
            string p = $"blk.{l}.";
            b.Norm(p + "attn_norm.weight", Embd, rng, AttnNormScale);
            b.Tensor(p + "attn_q.weight", type(7 * l), Embd, qd, rng);
            b.Tensor(p + "attn_k.weight", type(7 * l + 1), Embd, kvd, rng);
            b.Tensor(p + "attn_v.weight", type(7 * l + 2), Embd, kvd, rng);
            b.Tensor(p + "attn_output.weight", type(7 * l + 3), qd, Embd, rng);
            if (arch == "qwen3")
            {
                b.Norm(p + "attn_q_norm.weight", headDim, rng);
                b.Norm(p + "attn_k_norm.weight", headDim, rng);
            }
            if (arch == "qwen2")
            {
                b.F32(p + "attn_q.bias", [qd], _ => (float)(rng.NextDouble() - 0.5));
                b.F32(p + "attn_k.bias", [kvd], _ => (float)(rng.NextDouble() - 0.5));
                b.F32(p + "attn_v.bias", [kvd], _ => (float)(rng.NextDouble() - 0.5));
            }
            b.Norm(p + "ffn_norm.weight", Embd, rng);
            b.Tensor(p + "ffn_gate.weight", type(7 * l + 4), Embd, ff, rng);
            b.Tensor(p + "ffn_up.weight", type(7 * l + 5), Embd, ff, rng);
            b.Tensor(p + "ffn_down.weight", type(7 * l + 6), ff, Embd, rng);
        }
        return b;
    }

    /// <summary>A Muse Glimmer model whose scales put the family's numbers where they matter:
    /// <list type="bullet">
    /// <item>the embedding rows' mean square is near the 1e-5 epsilon of their norm;</item>
    /// <item>layer 0's small attn_q and attn_k do the same to the 1e-5 epsilon of the QK norms;</item>
    /// <item>attn_norm scales only the gate (Q and K are normed again, and the post norm takes V's scale out):
    /// <see cref="AttnNormScale"/> gives gates of a few units;</item>
    /// <item>layer 1's gate has equal rows and a large scale, so it is open or closed for a whole token, and closed ones
    /// leave the post norm an input near its 1e-8 epsilon; layer 2's small ffn_norm does the same to the FFN's;</item>
    /// <item>the post norms are small: with random weights each layer amplifies a change of its input, and at full scale
    /// llama.cpp against itself (flash attention on and off) is at a mean KL of 7e-3 and 95% top-1; so it is under 1e-3
    /// and 99%;</item>
    /// <item>attn_q_norm is the converter's constant, attn_k_norm 1;</item>
    /// <item>logit_scale takes the largest logits to 15 to 19 of the soft cap's 20.</item>
    /// </list></summary>
    private static GgufBuilder MuseFile(int layers, int heads, int headDim, int window, int seed, bool floats = false)
    {
        const string arch = "muse-glimmer";
        const int ff = 512;
        const float postNorm = 0.05f;
        var rng = new Random(seed);
        var b = new GgufBuilder(arch, "Synthetic Muse Glimmer");
        Common(b, arch, layers, heads * headDim, headDim, ropeBase: 500_000f, eps: 1e-5f);
        b.Add($"{arch}.feed_forward_length", ff);
        b.Add($"{arch}.rope.freq_base_swa", 500_000f);
        b.Add($"{arch}.attention.sliding_window", window);
        b.Add($"{arch}.attention.sliding_window_pattern", Enumerable.Range(0, layers).Select(l => l % 4 != 3).ToArray());
        b.Add($"{arch}.final_logit_softcapping", 20f);
        b.Add($"{arch}.logit_scale", 0.33f);
        Vocabulary(b, "qwen2", addBos: false);
        int vocab = b.VocabSize, qd = heads * headDim, kvd = KvHeads * headDim;
        void Q4K(string name, int cols, int rows, byte[] data) => b.Raw(name, [cols, rows], floats ? GgmlType.F32 : GgmlType.Q4_K,
            floats ? MemoryMarshal.AsBytes<float>(Dequant.Row(GgmlType.Q4_K, data, cols * rows)).ToArray() : data);
        void Matrix(string name, int cols, int rows, float scale = 1f) =>
            Q4K(name, cols, rows, QuantRandom.CenteredQ4K(cols, rows, rng, scale));
        Matrix("token_embd.weight", Embd, vocab, 4e-3f);
        b.Norm("output_norm.weight", Embd, rng);
        Matrix("output.weight", Embd, vocab);
        for (int l = 0; l < layers; l++)
        {
            string p = $"blk.{l}.";
            b.Norm(p + "attn_norm.weight", Embd, rng, l == 1 ? 3f : AttnNormScale);
            float qk = l == 0 ? 0.02f : 1f;
            Matrix(p + "attn_q.weight", Embd, qd, qk);
            Matrix(p + "attn_k.weight", Embd, kvd, qk);
            Matrix(p + "attn_v.weight", Embd, kvd);
            if (l == 1)
            {
                byte[] row = QuantRandom.CenteredQ4K(Embd, 1, rng);
                Q4K(p + "attn_gate.weight", Embd, qd, Enumerable.Repeat(row, qd).SelectMany(r => r).ToArray());
            }
            else
            {
                Matrix(p + "attn_gate.weight", Embd, qd);
            }
            Matrix(p + "attn_output.weight", qd, Embd);
            b.F32(p + "attn_q_norm.weight", [headDim], _ => 3.87f);
            b.F32(p + "attn_k_norm.weight", [headDim], _ => 1f);
            b.Norm(p + "post_attention_norm.weight", Embd, rng, postNorm);
            b.Norm(p + "ffn_norm.weight", Embd, rng, l == 2 ? 2.5e-4f : 1f);
            Matrix(p + "ffn_gate.weight", Embd, ff);
            Matrix(p + "ffn_up.weight", Embd, ff);
            Matrix(p + "ffn_down.weight", ff, Embd);
            b.Norm(p + "post_ffw_norm.weight", Embd, rng, postNorm);
        }
        return b;
    }

    private static GgufBuilder Qwen3MoeFile(int experts, int layers = MoeLayers)
    {
        const string arch = "qwen3moe";
        const int ff = 256;
        var rng = new Random(6);
        var b = new GgufBuilder(arch, "Synthetic Qwen3 MoE");
        Common(b, arch, layers, Heads * HeadDim);
        b.Add($"{arch}.feed_forward_length", 768);
        b.Add($"{arch}.expert_count", experts);
        b.Add($"{arch}.expert_used_count", 8);
        b.Add($"{arch}.expert_feed_forward_length", ff);
        Vocabulary(b, "qwen2", addBos: false);
        b.Tensor("token_embd.weight", GgmlType.Q8_0, Embd, b.VocabSize, rng);
        b.Norm("output_norm.weight", Embd, rng);
        b.Tensor("output.weight", GgmlType.Q6_K, Embd, b.VocabSize, rng);
        int qd = Heads * HeadDim, kvd = KvHeads * HeadDim;
        for (int l = 0; l < layers; l++)
        {
            string p = $"blk.{l}.";
            b.Norm(p + "attn_norm.weight", Embd, rng, AttnNormScale);
            b.Tensor(p + "attn_q.weight", GgmlType.Q8_0, Embd, qd, rng);
            b.Tensor(p + "attn_k.weight", GgmlType.Q8_0, Embd, kvd, rng);
            b.Tensor(p + "attn_v.weight", GgmlType.Q8_0, Embd, kvd, rng);
            b.Tensor(p + "attn_output.weight", GgmlType.Q8_0, qd, Embd, rng);
            b.Norm(p + "attn_q_norm.weight", HeadDim, rng);
            b.Norm(p + "attn_k_norm.weight", HeadDim, rng);
            b.Norm(p + "ffn_norm.weight", Embd, rng);
            Experts(b, p, experts, ff, GgmlType.Q4_K, l % 2 == 1 ? GgmlType.Q6_K : GgmlType.Q4_K, rng);
        }
        return b;
    }

    private static GgufBuilder Qwen35MoeFile(int experts)
    {
        const string arch = "qwen35moe";
        const int layers = 4, ff = 256, shff = 256;
        const int ssmState = 32, ssmGroups = 4, ssmRank = 8, ssmInner = ssmRank * ssmState, convKernel = 4;
        const int channels = 2 * ssmGroups * ssmState + ssmInner;
        var rng = new Random(7);
        var b = new GgufBuilder(arch, "Synthetic Qwen3.5 MoE");
        Common(b, arch, layers, Heads * HeadDim);
        b.Add($"{arch}.rope.dimension_count", HeadDim / 4);
        b.Add($"{arch}.rope.dimension_sections", new[] { 3, 3, 2, 0 });
        b.Add($"{arch}.expert_count", experts);
        b.Add($"{arch}.expert_used_count", 4);
        b.Add($"{arch}.expert_feed_forward_length", ff);
        b.Add($"{arch}.expert_shared_feed_forward_length", shff);
        b.Add($"{arch}.ssm.conv_kernel", convKernel);
        b.Add($"{arch}.ssm.state_size", ssmState);
        b.Add($"{arch}.ssm.group_count", ssmGroups);
        b.Add($"{arch}.ssm.time_step_rank", ssmRank);
        b.Add($"{arch}.ssm.inner_size", ssmInner);
        b.Add($"{arch}.full_attention_interval", 4);
        Vocabulary(b, "qwen35", addBos: false);
        b.Tensor("token_embd.weight", GgmlType.Q8_0, Embd, b.VocabSize, rng);
        b.Norm("output_norm.weight", Embd, rng);
        b.Tensor("output.weight", GgmlType.Q6_K, Embd, b.VocabSize, rng);
        int qd = Heads * HeadDim, kvd = KvHeads * HeadDim;
        for (int l = 0; l < layers; l++)
        {
            string p = $"blk.{l}.";
            b.Norm(p + "attn_norm.weight", Embd, rng, AttnNormScale);
            if ((l + 1) % 4 != 0)
            {
                b.Tensor(p + "attn_qkv.weight", GgmlType.Q8_0, Embd, channels, rng);
                b.Tensor(p + "attn_gate.weight", GgmlType.Q8_0, Embd, ssmInner, rng);
                b.Tensor(p + "ssm_alpha.weight", GgmlType.Q8_0, Embd, ssmRank, rng);
                b.Tensor(p + "ssm_beta.weight", GgmlType.Q8_0, Embd, ssmRank, rng);
                b.F32(p + "ssm_a", [ssmRank], _ => -MathF.Exp((float)(rng.NextDouble() - 0.5)));
                b.F32(p + "ssm_dt.bias", [ssmRank], _ => 1f + (float)(rng.NextDouble() - 0.5) * 0.2f);
                b.F32(p + "ssm_conv1d.weight", [convKernel, channels], _ => (float)(rng.NextDouble() - 0.5) * 0.4f);
                b.Norm(p + "ssm_norm.weight", ssmState, rng);
                b.Tensor(p + "ssm_out.weight", GgmlType.Q8_0, ssmInner, Embd, rng);
            }
            else
            {
                b.Tensor(p + "attn_q.weight", GgmlType.Q8_0, Embd, 2 * qd, rng);
                b.Tensor(p + "attn_k.weight", GgmlType.Q8_0, Embd, kvd, rng);
                b.Tensor(p + "attn_v.weight", GgmlType.Q8_0, Embd, kvd, rng);
                b.Tensor(p + "attn_output.weight", GgmlType.Q8_0, qd, Embd, rng);
                b.Norm(p + "attn_q_norm.weight", HeadDim, rng);
                b.Norm(p + "attn_k_norm.weight", HeadDim, rng);
            }
            b.Norm(p + "post_attention_norm.weight", Embd, rng);
            Experts(b, p, experts, ff, GgmlType.Q4_K, GgmlType.Q5_K, rng);
            b.Tensor(p + "ffn_gate_shexp.weight", GgmlType.Q8_0, Embd, shff, rng);
            b.Tensor(p + "ffn_up_shexp.weight", GgmlType.Q8_0, Embd, shff, rng);
            b.Tensor(p + "ffn_down_shexp.weight", GgmlType.Q8_0, shff, Embd, rng);
            b.F32(p + "ffn_gate_inp_shexp.weight", [Embd], _ => (float)(rng.NextDouble() - 0.5) * 0.2f);
        }
        return b;
    }

    /// <summary>The routed experts of one layer: the F32 router and the stacked gate, up and down matrices.</summary>
    private static void Experts(GgufBuilder b, string p, int experts, int ff, GgmlType gateUp, GgmlType down, Random rng)
    {
        b.F32(p + "ffn_gate_inp.weight", [Embd, experts], _ => (float)(rng.NextDouble() * 2 - 1));
        b.Stacked(p + "ffn_gate_exps.weight", gateUp, Embd, ff, experts, rng);
        b.Stacked(p + "ffn_up_exps.weight", gateUp, Embd, ff, experts, rng);
        b.Stacked(p + "ffn_down_exps.weight", down, ff, Embd, experts, rng);
    }

    /// <summary>The keys every family reads (<see cref="Model.ModelConfig.ReadCommon"/>).</summary>
    private static void Common(GgufBuilder b, string arch, int layers, int qd, int headDim = HeadDim,
        float ropeBase = 1_000_000f, float eps = 1e-6f, int context = 4096)
    {
        b.Add($"{arch}.block_count", layers);
        b.Add($"{arch}.context_length", context);
        b.Add($"{arch}.embedding_length", Embd);
        b.Add($"{arch}.attention.head_count", qd / headDim);
        b.Add($"{arch}.attention.head_count_kv", KvHeads);
        b.Add($"{arch}.attention.key_length", headDim);
        b.Add($"{arch}.attention.value_length", headDim);
        b.Add($"{arch}.rope.freq_base", ropeBase);
        b.Add($"{arch}.attention.layer_norm_rms_epsilon", eps);
    }

    /// <summary>The special tokens after the 256 byte tokens: the ones the chat templates write, and the ends of
    /// generation the tokenizer knows.</summary>
    public static IReadOnlyList<string> SpecialTokens { get; } =
    [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
        "<|start_of_role|>", "<|end_of_role|>",
    ];

    /// <summary>A gpt2 byte-level vocabulary: the 256 byte tokens (normal) and <see cref="SpecialTokens"/>
    /// (control, or user-defined for the think and tool tags), no merges.</summary>
    private static void Vocabulary(GgufBuilder b, string pre, bool addBos)
    {
        var tokens = new List<string>();
        var types = new List<int>();
        for (int i = 0; i < 256; i++)
        {
            tokens.Add(ByteLevel.Encode((byte)i).ToString());
            types.Add((int)TokenType.Normal);
        }
        foreach (string s in SpecialTokens)
        {
            tokens.Add(s);
            // As in Qwen3's vocabulary: the think and tool tags are user-defined (shown in text), the rest control.
            types.Add((int)(s.StartsWith("<|", StringComparison.Ordinal) ? TokenType.Control : TokenType.UserDefined));
        }
        int Id(string s) => tokens.IndexOf(s);
        b.Add("tokenizer.ggml.model", "gpt2");
        b.Add("tokenizer.ggml.pre", pre);
        b.Add("tokenizer.ggml.tokens", tokens.ToArray());
        b.Add("tokenizer.ggml.token_type", types.ToArray());
        b.Add("tokenizer.ggml.merges", Array.Empty<string>());
        bool llama = pre == "llama-bpe";
        b.Add("tokenizer.ggml.bos_token_id", Id(llama ? "<|begin_of_text|>" : "<|endoftext|>"));
        b.Add("tokenizer.ggml.eos_token_id", Id(llama ? "<|eot_id|>" : pre == "granite-docling" ? "<|end_of_text|>" : "<|im_end|>"));
        b.Add("tokenizer.ggml.padding_token_id", Id("<|endoftext|>"));
        b.Add("tokenizer.ggml.add_bos_token", addBos);
        b.VocabSize = tokens.Count;
    }
}

/// <summary>The members of <see cref="GgufBuilder"/> that make quantized weights (<see cref="QuantRandom"/>,
/// <see cref="Dequant"/>); the rest, which the server tests' tiny model links too, is in GgufBuilder.cs.</summary>
internal sealed partial class GgufBuilder
{
    /// <summary>A <paramref name="rows"/> x <paramref name="cols"/> matrix of random valid blocks.</summary>
    public void Tensor(string name, GgmlType type, int cols, int rows, Random rng) =>
        _tensors.Add((name, [cols, rows], type, QuantRandom.Weights(type, cols, rows, rng)));

    /// <summary><paramref name="count"/> matrices stacked along the third dimension (the routed experts).</summary>
    public void Stacked(string name, GgmlType type, int cols, int rows, int count, Random rng) =>
        _tensors.Add((name, [cols, rows, count], type, QuantRandom.Weights(type, cols, rows * count, rng)));

    /// <summary>Every tensor the CPU dequantizes for which <paramref name="select"/> holds stored as
    /// <paramref name="type"/> (F32 or BF16; to BF16 with round-to-nearest-even), the others as they are.</summary>
    public GgufBuilder Retype(GgmlType type, Func<string, GgmlType, bool> select)
    {
        if (type is not (GgmlType.F32 or GgmlType.BF16))
        {
            throw new ArgumentOutOfRangeException(nameof(type));
        }
        var b = new GgufBuilder();
        b._metadata.AddRange(_metadata);
        b.VocabSize = VocabSize;
        foreach ((string name, long[] dims, GgmlType t, byte[] data) in _tensors)
        {
            if (!Dequant.IsSupported(t) || t == type || !select(name, t))
            {
                b._tensors.Add((name, dims, t, data));
                continue;
            }
            float[] v = Widen(t, data, checked((int)dims.Aggregate(1L, (a, d) => a * d)));
            byte[] bytes = type == GgmlType.F32 ? new byte[v.Length * 4] : new byte[v.Length * 2];
            for (int i = 0; i < v.Length; i++)
            {
                if (type == GgmlType.F32)
                {
                    BitConverter.TryWriteBytes(bytes.AsSpan(i * 4), v[i]);
                }
                else
                {
                    uint bits = BitConverter.SingleToUInt32Bits(v[i]);
                    BitConverter.TryWriteBytes(bytes.AsSpan(i * 2), (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16));
                }
            }
            b._tensors.Add((name, dims, type, bytes));
        }
        return b;
    }

    private static unsafe float[] Widen(GgmlType type, byte[] data, int n)
    {
        var v = new float[n];
        fixed (byte* src = data)
        fixed (float* dst = v)
        {
            Dequant.Row(type, src, dst, v.Length);
        }
        return v;
    }
}
